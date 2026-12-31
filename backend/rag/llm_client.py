from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx


@dataclass
class LLMResponse:
    content: str = ""
    thinking: str = ""
    raw: dict[str, Any] = field(default_factory=dict)
    model: str = ""
    finish_reason: str | None = None


def _split_think(text: str) -> tuple[str, str]:
    # Returns (thinking, answer)
    if "<think>" not in text:
        return "", text
    thinking_parts: list[str] = []
    answer_parts: list[str] = []
    rest = text
    while "<think>" in rest:
        before, _, after = rest.partition("<think>")
        if before:
            answer_parts.append(before)
        think, sep, remainder = after.partition("</think>")
        if sep:
            thinking_parts.append(think.strip())
            rest = remainder
        else:
            # unclosed think tag; treat remainder as thinking
            thinking_parts.append(think.strip())
            rest = ""
            break
    if rest:
        answer_parts.append(rest)
    return "\n".join([p for p in thinking_parts if p]).strip(), "".join(answer_parts).strip()


class LlamaCppClient:
    def __init__(self, base_url: str | None = None, timeout: float = 120.0, enabled: bool | None = None):
        env_base = os.environ.get("BRIEFCASE_LLM_BASE_URL")
        self.base_url = (base_url or env_base or "http://127.0.0.1:8081").rstrip("/")
        self.timeout = timeout
        # Enabled when a local llama-server URL is configured. Callers may override.
        env_enabled = os.environ.get("BRIEFCASE_LLM_ENABLED")
        if enabled is not None:
            self.enabled = bool(enabled)
        elif env_enabled is not None:
            self.enabled = env_enabled.lower() not in {"0","false","no"}
        else:
            self.enabled = True

    async def is_available(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                r = await client.get(f"{self.base_url}/health")
                if r.status_code < 500:
                    return True
        except Exception:
            pass
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                r = await client.get(f"{self.base_url}/v1/models")
                return r.status_code < 500
        except Exception:
            return False

    def _endpoint(self) -> str:
        return f"{self.base_url}/v1/chat/completions"

    @staticmethod
    def _should_retry_without_thinking_control(status_code: int, body: str) -> bool:
        if status_code != 400:
            return False
        text = (body or "").lower()
        if "exceed_context_size" in text or "exceeds the available context size" in text:
            return False
        return any(
            marker in text
            for marker in (
                "chat_template_kwargs",
                "enable_thinking",
                "chat_template",
                "unknown field",
                "unrecognized",
            )
        )

    @staticmethod
    def _request_error_text(status_code: int, body: str) -> str:
        detail = (body or "").strip()
        try:
            payload = json.loads(detail)
            if isinstance(payload, dict):
                error = payload.get("error")
                if isinstance(error, dict):
                    detail = str(error.get("message") or detail)
                elif isinstance(error, str):
                    detail = error
        except Exception:
            pass
        if len(detail) > 600:
            detail = detail[:600].rstrip() + "..."
        return f"Local model request failed ({status_code}): {detail}" if detail else f"Local model request failed ({status_code})"

    @staticmethod
    def _request_error(resp: httpx.Response, body: str) -> RuntimeError:
        detail = (body or "").strip()
        if not detail:
            detail = resp.reason_phrase
        return RuntimeError(LlamaCppClient._request_error_text(resp.status_code, detail))

    def _build_payload(self, *, messages: list[dict[str, str]], model: str, temperature: float, max_tokens: int,
                       enable_thinking: bool, stream: bool, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        }
        if extra:
            payload.update(extra)
        return payload

    def _fallback_messages(self, messages: list[dict[str, str]], enable_thinking: bool) -> list[dict[str, str]]:
        # Fallback for servers/templates that ignore chat_template_kwargs.
        suffix = "/think" if enable_thinking else "/no_think"
        if not messages:
            return [{"role": "user", "content": suffix}]
        out = [dict(m) for m in messages]
        for i in range(len(out) - 1, -1, -1):
            if out[i].get("role") == "user":
                out[i]["content"] = out[i].get("content", "") + f"\n{suffix}"
                return out
        out.append({"role": "user", "content": suffix})
        return out

    async def chat_completion(self, *, messages: list[dict[str, str]], model: str = "local-model", temperature: float = 0.2,
                              max_tokens: int = 1024, enable_thinking: bool = False, extra: dict[str, Any] | None = None) -> LLMResponse:
        if not self.enabled:
            raise RuntimeError("Local LLM is disabled")
        payload = self._build_payload(messages=messages, model=model, temperature=temperature, max_tokens=max_tokens,
                                      enable_thinking=enable_thinking, stream=False, extra=extra)
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(self._endpoint(), json=payload)
            used_fallback = False
            if resp.status_code >= 400:
                body = resp.text
                if not self._should_retry_without_thinking_control(resp.status_code, body):
                    raise self._request_error(resp, body)
                # fallback: retry without chat_template_kwargs and with /think suffix
                payload2 = dict(payload)
                payload2.pop("chat_template_kwargs", None)
                payload2["messages"] = self._fallback_messages(messages, enable_thinking)
                resp = await client.post(self._endpoint(), json=payload2)
                if resp.status_code >= 400:
                    raise self._request_error(resp, resp.text)
                used_fallback = True
            data = resp.json()
        data.setdefault("_briefcase", {})["thinking_fallback"] = used_fallback
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        # some servers return reasoning fields
        reasoning = msg.get("reasoning_content") or msg.get("thinking") or ""
        parsed_think, answer = _split_think(content)
        if not reasoning:
            reasoning = parsed_think
        else:
            answer = content if not parsed_think else answer
        return LLMResponse(content=answer, thinking=reasoning, raw=data, model=data.get("model", model), finish_reason=choice.get("finish_reason"))

    async def stream_chat_completion(self, *, messages: list[dict[str, str]], model: str = "local-model", temperature: float = 0.2,
                                     max_tokens: int = 1024, enable_thinking: bool = False, extra: dict[str, Any] | None = None) -> AsyncIterator[dict[str, Any]]:
        if not self.enabled:
            yield {"type": "error", "status_code": 503, "body": "LLM disabled"}
            return
        payload = self._build_payload(messages=messages, model=model, temperature=temperature, max_tokens=max_tokens,
                                      enable_thinking=enable_thinking, stream=True, extra=extra)
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream("POST", self._endpoint(), json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="ignore")
                    if not self._should_retry_without_thinking_control(resp.status_code, body):
                        yield {"type": "error", "status_code": resp.status_code, "body": body}
                        return
                    # fallback: retry without chat_template_kwargs and with /think suffix
                    payload2 = dict(payload)
                    payload2.pop("chat_template_kwargs", None)
                    payload2["messages"] = self._fallback_messages(messages, enable_thinking)
                    async with client.stream("POST", self._endpoint(), json=payload2) as resp2:
                        if resp2.status_code >= 400:
                            body2 = (await resp2.aread()).decode("utf-8", errors="ignore")
                            yield {"type": "error", "status_code": resp2.status_code, "body": body2 or body}
                            return
                        async for ev in self._iter_sse_chat(resp2, thinking_fallback=True):
                            yield ev
                        return
                async for ev in self._iter_sse_chat(resp, thinking_fallback=False):
                    yield ev

    async def _iter_sse_chat(self, resp, *, thinking_fallback: bool) -> AsyncIterator[dict[str, Any]]:
        in_think = False
        buf = ""
        finish_reason = ""
        async for line in resp.aiter_lines():
            if not line:
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[len("data:"):].strip()
            if data_str == "[DONE]":
                if buf:
                    if in_think:
                        yield {"type": "thinking", "text": buf}
                    else:
                        yield {"type": "token", "text": buf}
                    buf = ""
                yield {"type": "done", "meta": {"thinking_fallback": thinking_fallback, "finish_reason": finish_reason}}
                return
            try:
                evt = json.loads(data_str)
            except Exception:
                continue
            choice = (evt.get("choices") or [{}])[0]
            if choice.get("finish_reason"):
                finish_reason = str(choice.get("finish_reason"))
            delta = choice.get("delta") or {}
            text = delta.get("content") or ""
            reasoning = delta.get("reasoning_content") or delta.get("thinking") or ""
            if reasoning:
                yield {"type": "thinking", "text": reasoning}
            if not text:
                continue
            buf += text
            while buf:
                if not in_think:
                    idx = buf.find("<think>")
                    if idx == -1:
                        keep = 0
                        for k in range(min(len(buf), 6), 0, -1):
                            if "<think>".startswith(buf[-k:]):
                                keep = k
                                break
                        emit = buf[:-keep] if keep else buf
                        if emit:
                            yield {"type": "token", "text": emit}
                        buf = buf[-keep:] if keep else ""
                        break
                    else:
                        if idx > 0:
                            yield {"type": "token", "text": buf[:idx]}
                        buf = buf[idx + len("<think>"):]
                        in_think = True
                else:
                    end = buf.find("</think>")
                    if end == -1:
                        keep = 0
                        for k in range(min(len(buf), 7), 0, -1):
                            if "</think>".startswith(buf[-k:]):
                                keep = k
                                break
                        emit = buf[:-keep] if keep else buf
                        if emit:
                            yield {"type": "thinking", "text": emit}
                        buf = buf[-keep:] if keep else ""
                        break
                    else:
                        if end > 0:
                            yield {"type": "thinking", "text": buf[:end]}
                        buf = buf[end + len("</think>"):]
                        in_think = False
        if buf:
            if in_think:
                yield {"type": "thinking", "text": buf}
            else:
                yield {"type": "token", "text": buf}
            buf = ""
        yield {"type": "done", "meta": {"thinking_fallback": thinking_fallback, "finish_reason": finish_reason}}

    async def stream_chat(self, *, messages: list[dict[str, str]], model: str = "local-model", temperature: float = 0.2,
                          max_tokens: int = 1024, enable_thinking: bool = False, extra: dict[str, Any] | None = None) -> AsyncIterator[dict[str, Any]]:
        async for ev in self.stream_chat_completion(messages=messages, model=model, temperature=temperature, max_tokens=max_tokens, enable_thinking=enable_thinking, extra=extra):
            yield ev


