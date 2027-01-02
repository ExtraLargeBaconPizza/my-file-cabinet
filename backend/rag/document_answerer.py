from __future__ import annotations

import asyncio
import json
import re
from typing import Any, AsyncIterator, Callable

from backend.rag.events import RagEvent
from backend.rag.grounding import compute_answer_confidence, dedupe_citations, trim_citations
from backend.rag.llm_client import LlamaCppClient
from backend.rag.prompts import build_system_prompt, grounded_refusal
from backend.rag.retriever import reranker_backend
from backend.rag.thinking import level_enables_thinking, max_tokens_for_level
from backend.storage.sqlite_store import get_connection


async def _verify_document_answer(
    svc,
    *,
    question: str,
    answer: str,
    hits: list[Any],
    citations: list[dict[str, Any]],
) -> tuple[Any, str, list[dict[str, Any]]]:
    outcome = await svc.verifier.verify(question=question, answer=answer, chunks=hits, citations=citations)
    final_answer = answer.strip()
    final_citations = trim_citations(final_answer, citations, hits, question=question)
    return outcome, final_answer, final_citations


def _citations_from_hits(hits: list[Any], limit: int) -> list[dict[str, Any]]:
    citations = [
        {
            "file_id": h.file_id,
            "file_path": h.file_path,
            "page_number": h.page_number,
            "chunk_id": h.chunk_id,
            "section_header": h.section_header,
            "snippet": h.text[:220],
            "chunk_text": h.text,
            "bbox_json": getattr(h, "bbox_json", "[]"),
            "score": h.rerank_score,
        }
        for h in hits
    ]
    return dedupe_citations(citations)[:limit]


_FILLER_OPENER_RE = re.compile(
    r"^\s*(?:based on|according to|from)\s+(?:the\s+)?(?:provided\s+|available\s+|connected\s+)?"
    r"(?:evidence|documents?|sources?|context)\s*(?:[,:;.\n]\s*|\s+)",
    re.IGNORECASE,
)
_FILLER_OPENER_MAX = 96
_FILLER_OPENER_PREFIXES = tuple(
    f"{start} {article}{qualifier}{noun}"
    for start in ("based on", "according to", "from")
    for article in ("", "the ")
    for qualifier in ("", "provided ", "available ", "connected ")
    for noun in ("evidence", "document", "documents", "source", "sources", "context")
)


class _LeadingFillerFilter:
    """Stream a response while dropping a leading evidence-framing opener."""

    def __init__(self) -> None:
        self._pending = ""
        self._resolved = False

    def feed(self, text: str) -> str:
        if self._resolved:
            return text
        self._pending += text
        return self._resolve(final=False)

    def flush(self) -> str:
        if self._resolved:
            return ""
        return self._resolve(final=True)

    def _resolve(self, *, final: bool) -> str:
        pending = self._pending
        if not pending:
            if final:
                self._resolved = True
            return ""
        match = _FILLER_OPENER_RE.match(pending)
        if match:
            if final or match.end() < len(pending):
                rest = pending[match.end():].lstrip()
                self._pending = ""
                self._resolved = True
                if rest and rest[0].isalpha():
                    rest = rest[0].upper() + rest[1:]
                return rest
            return ""
        normalized = pending.lstrip().lower()
        still_possible = any(prefix.startswith(normalized) for prefix in _FILLER_OPENER_PREFIXES)
        if final or len(pending) > _FILLER_OPENER_MAX or not still_possible:
            self._pending = ""
            self._resolved = True
            return pending
        return ""


async def _finalize_document_answer(
    svc,
    *,
    question: str,
    answer: str,
    hits: list[Any],
    citations: list[dict[str, Any]],
    best_rerank: float | None,
    rerank_threshold: float | None,
) -> tuple[str, list[dict[str, Any]], list[RagEvent]]:
    original_citation_count = len(citations)
    outcome, final_answer, final_citations = await svc._verify_document_answer(
        question=question, answer=answer, hits=hits, citations=citations
    )
    events: list[RagEvent] = []
    if svc.verifier.mode != "off":
        events.append(RagEvent("verification", outcome.telemetry()))
    if final_citations != citations:
        events.append(RagEvent("citations", {"citations": final_citations}))
    events.append(RagEvent("confidence", compute_answer_confidence(
        route="document",
        outcome=outcome,
        best_rerank_score=best_rerank,
        rerank_threshold=rerank_threshold,
        supporting_citations=len(final_citations),
        total_citations=original_citation_count,
        answer=final_answer,
        question=question,
    )))
    return final_answer, final_citations, events


def _connected_folder_paths(svc) -> list[str]:
    try:
        conn = get_connection(svc.sqlite_path) if svc.sqlite_path else get_connection()
        try:
            rows = conn.execute("SELECT path FROM watched_folders WHERE enabled=1 ORDER BY path").fetchall()
            return [str(row["path"]) for row in rows]
        finally:
            conn.close()
    except Exception:
        return []


def _refusal_answer(svc) -> str:
    if not svc._connected_folder_paths():
        return "No folders are connected yet. Add a folder in Settings, then ask a question about your files."
    return grounded_refusal()


def _meta_answer(svc, meta_kind: str) -> str:
    paths = svc._connected_folder_paths()
    if meta_kind == "greeting":
        return "Hello. Ask a question about your connected files, and I'll answer from those files with citations."
    if meta_kind == "thanks":
        return "You're welcome. Ask another question about your connected files whenever you're ready."
    if meta_kind == "farewell":
        return "Goodbye. Your files stay local on this device."
    if meta_kind == "ack":
        return "Okay. Ask another question about your connected files whenever you're ready."
    if meta_kind == "connected_sources":
        if not paths:
            return "No folders are connected yet. Add a folder in Settings to start asking questions about your files."
        return (
            "Connected folders on this PC:\n"
            + "\n".join(f"- {path}" for path in paths)
            + "\n\nAsk a question about the files in these folders. I answer from those files only and cite the sources I use."
        )
    if meta_kind == "social":
        return "I'm here. Ask a question about your connected files and I'll answer from those files with citations."
    help_text = (
        "I answer questions using only the files in your connected folders. "
        "I search indexed content, cite the sources I use, and tell you when the files do not contain enough reliable evidence. "
        "This app runs locally on your PC."
    )
    if paths:
        help_text += "\n\nConnected folders:\n" + "\n".join(f"- {path}" for path in paths)
    else:
        help_text += "\n\nNo folders are connected yet. Add a folder in Settings to get started."
    return help_text


async def _stream_meta(
    svc,
    message: str,
    preset,
    *,
    session_id: int | None,
    meta_kind: str = "",
    cancel_check: Callable[[], bool] = lambda: False,
) -> AsyncIterator[RagEvent]:
    """Answer only social/app-state turns without invoking the LLM."""
    if hasattr(svc.context_manager, "ensure_session"):
        sid = await asyncio.to_thread(svc.context_manager.ensure_session, session_id)
    else:
        ctx = await svc.context_manager.build_prompt_messages(
            system_prompt="",
            user_message=message,
            session_id=session_id,
            n_ctx=svc._n_ctx(),
            evidence_hits=[],
        )
        sid = ctx.session_id
    if cancel_check():
        yield RagEvent("done", {"ok": False, "cancelled": True, "citations": [], "session_id": sid, "meta": True})
        return
    answer = await asyncio.to_thread(svc._meta_answer, meta_kind)
    yield RagEvent("token", {"text": answer})
    await asyncio.to_thread(svc.context_manager.persist_turn, session_id=sid, user_message=message, assistant_message=answer, citations=[])
    yield RagEvent("done", {"ok": True, "citations": [], "session_id": sid, "meta": True, "meta_kind": meta_kind})


def _retrieval_payload(
    query: str,
    hits: list[Any],
    *,
    refused: bool,
    best_rerank_score: float | None,
    threshold: float | None,
    limit: int = 12,
    reranker: str = "fallback",
    thinking_level: str = "",
) -> dict[str, Any]:
    file_paths: list[str] = []
    chunk_ids: list[str] = []
    for hit in hits[:limit]:
        chunk_id = str(getattr(hit, "chunk_id", "") or "")
        if chunk_id:
            chunk_ids.append(chunk_id)
        path = str(getattr(hit, "file_path", "") or "")
        if path and path not in file_paths:
            file_paths.append(path)
    payload = {
        "query": query,
        "reranker_backend": reranker or "fallback",
        "chunk_ids": chunk_ids,
        "file_paths": file_paths,
        "refused": bool(refused),
        "best_rerank_score": round(float(best_rerank_score), 4) if isinstance(best_rerank_score, (int, float)) else None,
        "threshold": round(float(threshold), 4) if isinstance(threshold, (int, float)) else None,
    }
    if thinking_level:
        payload["thinking_level"] = thinking_level
    return payload


async def _search_alternates(svc, message: str, cancel_check: Callable[[], bool]) -> list[str]:
    original = str(message or "").strip()
    if not original or not getattr(svc.llm, "enabled", False):
        return []
    system = (
        "Generate up to two alternative search queries for retrieving evidence from local documents "
        "for the user's question. Use synonyms, alternate phrasings, and related terms; keep names, "
        "dates, numbers, and identifiers exactly as written. Return a JSON array of plain strings only; "
        "return [] if the question is already a precise keyword search."
    )
    user = f"Question: {original}\nJSON:"
    try:
        if cancel_check():
            return []
        resp = await svc.llm.chat_completion(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.3,
            max_tokens=120,
            enable_thinking=False,
        )
    except Exception:
        return []
    text = str(getattr(resp, "content", "") or "")
    items: list[str] = []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            items = [str(item) for item in parsed if isinstance(item, str)]
    except Exception:
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, list):
                    items = [str(item) for item in parsed if isinstance(item, str)]
            except Exception:
                items = []
    alternates: list[str] = []
    for item in items:
        candidate = re.sub(r"\s+", " ", item).strip().strip("\"'")
        if (
            candidate
            and candidate.lower() != original.lower()
            and candidate.lower() not in {alt.lower() for alt in alternates}
            and len(candidate) <= 240
        ):
            alternates.append(candidate)
    return alternates[:2]


async def _deep_document_retrieval(svc, message: str, retrieval_query: str, filters: dict[str, Any], preset, cancel_check: Callable[[], bool]) -> dict[str, Any]:
    primary = await asyncio.to_thread(
        svc.retriever.retrieve,
        retrieval_query,
        filters=filters,
        preset=preset,
        top_k=16,
        candidate_k=80,
        neighbor_limit=4,
    )
    merged: dict[str, Any] = {}
    for chunk in primary.get("chunks", []) or []:
        merged[str(chunk.chunk_id)] = chunk
    threshold = primary.get("threshold")
    for alternate in await svc._search_alternates(message, cancel_check):
        if cancel_check():
            break
        try:
            alt_result = await asyncio.to_thread(
                svc.retriever.retrieve,
                alternate,
                filters=filters,
                preset=preset,
                top_k=8,
                candidate_k=45,
                neighbor_limit=2,
            )
        except Exception:
            continue
        for chunk in alt_result.get("chunks", []) or []:
            key = str(chunk.chunk_id)
            existing = merged.get(key)
            if existing is None or float(getattr(chunk, "rerank_score", 0.0) or 0.0) > float(getattr(existing, "rerank_score", 0.0) or 0.0):
                merged[key] = chunk
    chunks = sorted(
        merged.values(),
        key=lambda c: float(getattr(c, "rerank_score", 0.0) or 0.0),
        reverse=True,
    )[:16]
    best = max((float(getattr(c, "rerank_score", 0.0) or 0.0) for c in chunks), default=0.0)
    refused = (not chunks) or (isinstance(threshold, (int, float)) and threshold > 0 and best < float(threshold))
    return {
        "chunks": chunks,
        "refused": refused,
        "best_rerank_score": best,
        "threshold": threshold if threshold is not None else getattr(preset, "refusal_threshold", 0.18),
    }


async def _summarization_retrieval(
    svc,
    message: str,
    retrieval_query: str,
    filters: dict[str, Any],
    preset,
    *,
    deep: bool = False,
) -> dict[str, Any]:
    from backend.rag.answer_policy import extract_requested_topics

    topics = extract_requested_topics(message)
    queries = [retrieval_query or message]
    for topic in topics:
        if topic not in queries:
            queries.append(topic)
    merged: dict[str, Any] = {}
    results: list[dict[str, Any]] = []
    top_k = 16 if not deep else 20
    for query in queries[:6]:
        res = await asyncio.to_thread(
            svc.retriever.retrieve,
            query,
            filters=filters,
            preset=preset,
            top_k=top_k,
            candidate_k=60,
            neighbor_limit=4,
        )
        results.append(res)
        for chunk in res.get("chunks", []) or []:
            cid = str(getattr(chunk, "chunk_id", "") or "")
            score = float(getattr(chunk, "rerank_score", 0.0) or 0.0)
            existing = merged.get(cid)
            if existing is None or score > float(getattr(existing, "rerank_score", 0.0) or 0.0):
                merged[cid] = chunk
    chunks = sorted(
        merged.values(),
        key=lambda chunk: float(getattr(chunk, "rerank_score", 0.0) or 0.0),
        reverse=True,
    )[:top_k]
    best = max((float(getattr(chunk, "rerank_score", 0.0) or 0.0) for chunk in chunks), default=0.0)
    threshold = results[0].get("threshold") if results else getattr(preset, "refusal_threshold", 0.18)
    if threshold is None:
        threshold = getattr(preset, "refusal_threshold", 0.18)
    refused = (not chunks) or (isinstance(threshold, (int, float)) and threshold > 0 and best < float(threshold))
    return {
        "chunks": chunks,
        "refused": refused,
        "best_rerank_score": best,
        "threshold": threshold,
    }


async def _stream_document_refusal(
    svc,
    *,
    message: str,
    preset,
    session_id: int | None,
    hits: list[Any],
    citations: list[dict[str, Any]],
    best_rerank: float | None,
    rerank_threshold: float | None,
    done_extra: dict[str, Any] | None = None,
) -> AsyncIterator[RagEvent]:
    answer = await asyncio.to_thread(svc._refusal_answer)
    checked_citations = trim_citations(answer, citations, hits, question=message)
    yield RagEvent("token", {"text": answer})
    yield RagEvent("citations", {"citations": checked_citations})
    yield RagEvent("confidence", compute_answer_confidence(
        route="document",
        outcome=None,
        best_rerank_score=best_rerank,
        rerank_threshold=rerank_threshold,
        supporting_citations=len(checked_citations),
        total_citations=len(citations),
        answer=answer,
        refused=True,
        question=message,
    ))
    # persist no bulky chunks
    ctx = await svc.context_manager.build_prompt_messages(system_prompt=build_system_prompt(preset), user_message=message, session_id=session_id, n_ctx=svc._n_ctx(), evidence_hits=[])
    await asyncio.to_thread(svc.context_manager.persist_turn, session_id=ctx.session_id, user_message=message, assistant_message=answer, citations=checked_citations)
    done = {"ok": True, "refused": True, "citations": checked_citations, "session_id": ctx.session_id}
    if done_extra:
        done.update(done_extra)
    yield RagEvent("done", done)


async def _stream_context_answer(
    svc,
    *,
    message: str,
    preset,
    session_id: int | None,
    ctx,
    hits: list[Any],
    citations: list[dict[str, Any]],
    best_rerank: float | None,
    rerank_threshold: float | None,
    cancel_check: Callable[[], bool],
    deep: bool,
    first_max_tokens: int,
    first_enable_thinking: bool,
    disabled_answer: str,
    failure_status: str,
    first_done_status: str | None = None,
    thinking_fallback_status: str | None = None,
    done_extra: dict[str, Any] | None = None,
) -> AsyncIterator[RagEvent]:
    extra = dict(done_extra or {})
    if ctx.summary_updated:
        yield RagEvent("status", {"message": "Updated running case brief to keep this conversation fast."})
    if ctx.overflow_reduced:
        yield RagEvent("status", {"message": "Large evidence was compacted to fit the active context window."})
    if not svc.llm.enabled:
        answer = disabled_answer
        yield RagEvent("token", {"text": answer})
        yield RagEvent("confidence", compute_answer_confidence(
            route="document",
            outcome=None,
            best_rerank_score=best_rerank,
            rerank_threshold=rerank_threshold,
            supporting_citations=len(citations),
            total_citations=len(citations),
            answer=answer,
            question=message,
        ))
        await asyncio.to_thread(svc.context_manager.persist_turn, session_id=ctx.session_id, user_message=message, assistant_message=answer, citations=citations)
        yield RagEvent("done", {"ok": True, "citations": citations, **extra, "session_id": ctx.session_id})
        return
    temperature = 0.0 if deep else preset.temperature
    answer_parts: list[str] = []
    thinking_chars = 0
    finish_reason = ""
    was_cancelled = False
    filler = _LeadingFillerFilter()
    try:
        async for ev in svc.llm.stream_chat(
            messages=ctx.messages,
            temperature=temperature,
            max_tokens=first_max_tokens,
            enable_thinking=first_enable_thinking,
        ):
            if cancel_check():
                was_cancelled = True
                break
            if ev["type"] == "error":
                raise RuntimeError(LlamaCppClient._request_error_text(ev.get("status_code", 400), str(ev.get("body") or "")))
            if ev["type"] == "token":
                emit = filler.feed(ev["text"])
                if emit:
                    answer_parts.append(emit)
                    yield RagEvent("token", {"text": emit})
            elif ev["type"] == "thinking":
                thinking_chars += len(str(ev.get("text") or ""))
                yield RagEvent("thinking", {"text": ev["text"]})
            elif ev["type"] == "done":
                finish_reason = str((ev.get("meta") or {}).get("finish_reason") or ev.get("finish_reason") or "")
                if first_done_status:
                    yield RagEvent("status", {"message": first_done_status})
                elif thinking_fallback_status and ev.get("meta", {}).get("thinking_fallback"):
                    yield RagEvent("status", {"message": thinking_fallback_status})
    except Exception as e:
        yield RagEvent("status", {"message": failure_status})
        yield RagEvent("done", {"ok": False, "citations": [], **extra, "session_id": ctx.session_id, "error": str(e)})
        return
    if was_cancelled:
        yield RagEvent("done", {"ok": False, "cancelled": True, "citations": citations, **extra, "session_id": ctx.session_id})
        return
    tail = filler.flush()
    if tail:
        answer_parts.append(tail)
        yield RagEvent("token", {"text": tail})
    answer = "".join(answer_parts).strip()
    empty_answer = not bool(answer)
    if empty_answer:
        answer = grounded_refusal()
    answer, citations, final_events = await svc._finalize_document_answer(
        question=message,
        answer=answer,
        hits=hits,
        citations=citations,
        best_rerank=best_rerank,
        rerank_threshold=rerank_threshold,
    )
    if cancel_check():
        yield RagEvent("done", {"ok": False, "cancelled": True, "citations": citations, **extra, "session_id": ctx.session_id})
        return
    for event in final_events:
        yield event
    await asyncio.to_thread(svc.context_manager.persist_turn, session_id=ctx.session_id, user_message=message, assistant_message=answer, citations=citations)
    yield RagEvent("done", {
        "ok": True,
        "citations": citations,
        **extra,
        "session_id": ctx.session_id,
        "finish_reason": finish_reason,
        "thinking_chars": thinking_chars,
        "empty_answer": empty_answer,
    })


async def _stream_direct_lookup(svc, message: str, preset, filters: dict[str, Any], *, session_id: int | None, cancel_check: Callable[[], bool] = lambda: False, thinking_level: str = "off", effort: str = "standard", resolved_query: str | None = None) -> AsyncIterator[RagEvent]:
    from backend.rag.answer_policy import detect_question_shape, is_summarization_question

    deep = str(effort or "").strip().lower() == "deep"
    summarizing = is_summarization_question(message) or detect_question_shape(message) == "summarization"
    yield RagEvent("status", {"message": "Searching local documents..."})
    retrieval_query = resolved_query or await svc._rewrite_followup_query(message, session_id, cancel_check)
    if deep:
        yield RagEvent("status", {"message": "Searching more broadly with alternative queries..."})
        result = await svc._deep_document_retrieval(retrieval_query, retrieval_query, filters, preset, cancel_check)
    elif summarizing:
        result = await svc._summarization_retrieval(message, retrieval_query, filters, preset, deep=False)
    else:
        result = await asyncio.to_thread(svc.retriever.retrieve, retrieval_query, filters=filters, preset=preset, top_k=8, candidate_k=45, neighbor_limit=2)
    if cancel_check():
        yield RagEvent("done", {"ok": False, "cancelled": True, "citations": [], "session_id": session_id})
        return
    hits = result.get("chunks", [])
    named_paths = _named_document_paths(retrieval_query, hits) | _named_document_paths(message, hits)
    if named_paths:
        scoped_result = await asyncio.to_thread(
            svc.retriever.retrieve_document_chunks,
            retrieval_query,
            sorted(named_paths),
            filters=filters,
            preset=preset,
            top_k=16 if (deep or summarizing) else 8,
        )
        if scoped_result.get("chunks"):
            result = scoped_result
            hits = scoped_result["chunks"]
    hits = _scope_hits_to_named_document(retrieval_query, hits)
    citations = svc._citations_from_hits(hits, 16 if (deep or summarizing) else 8)
    best_rerank = result.get("best_rerank_score")
    if best_rerank is None and hits:
        best_rerank = max(float(getattr(h, "rerank_score", 0.0) or 0.0) for h in hits)
    rerank_threshold = result.get("threshold", getattr(preset, "refusal_threshold", 0.18))
    effective_level = "full" if deep else "off"
    enable_thinking = level_enables_thinking(effective_level)
    answer_limit = max_tokens_for_level(effective_level, standard=1024)
    yield RagEvent("retrieval", svc._retrieval_payload(
        retrieval_query,
        hits,
        refused=bool(result.get("refused") or not hits),
        best_rerank_score=best_rerank,
        threshold=rerank_threshold,
        limit=16 if (deep or summarizing) else 12,
        reranker=reranker_backend(getattr(svc.retriever, "reranker", None)),
        thinking_level=effective_level,
    ))
    if result.get("refused") or not hits:
        async for event in svc._stream_document_refusal(
            message=message,
            preset=preset,
            session_id=session_id,
            hits=hits,
            citations=citations,
            best_rerank=best_rerank,
            rerank_threshold=rerank_threshold,
        ):
            yield event
        return
    yield RagEvent("citations", {"citations": citations})
    sys = build_system_prompt(preset, question=message)
    used_hits = hits[:16 if (deep or summarizing) else 12]
    ctx = await svc.context_manager.build_prompt_messages(system_prompt=sys, user_message=message, session_id=session_id, n_ctx=svc._n_ctx(), evidence_hits=used_hits)
    if cancel_check():
        yield RagEvent("done", {"ok": False, "cancelled": True, "citations": citations, "session_id": ctx.session_id})
        return
    async for event in svc._stream_context_answer(
        message=message,
        preset=preset,
        session_id=session_id,
        ctx=ctx,
        hits=used_hits,
        citations=citations,
        best_rerank=best_rerank,
        rerank_threshold=rerank_threshold,
        cancel_check=cancel_check,
        deep=deep,
        first_max_tokens=answer_limit,
        first_enable_thinking=enable_thinking,
        disabled_answer="Top matching local evidence:\n" + "\n".join(f"- {c['snippet']}" for c in citations[:3]),
        failure_status="The local model failed to answer.",
        thinking_fallback_status="Thinking control fallback used for model compatibility.",
    ):
        yield event


async def _stream_multihop(svc, message: str, preset, filters: dict[str, Any], subqueries: list[str], *, session_id: int | None, cancel_check: Callable[[], bool] = lambda: False, thinking_level: str = "full", effort: str = "standard", resolved_query: str | None = None) -> AsyncIterator[RagEvent]:
    deep = str(effort or "").strip().lower() == "deep"
    effective_level = "full" if deep or thinking_level not in {"brief", "full"} else thinking_level
    yield RagEvent("status", {"message": "Decomposing query and running multihop retrieval..."})
    if subqueries:
        yield RagEvent("status", {"message": f"Searching {min(len(subqueries),4)} sub-questions in parallel..."})
    retrieval_query = resolved_query or await svc._rewrite_followup_query(message, session_id, cancel_check)
    result = await svc.agent.run(query=retrieval_query, filters=filters, preset=preset, seed_subqueries=subqueries, deep=deep)
    if cancel_check():
        yield RagEvent("done", {"ok": False, "cancelled": True, "citations": [], "session_id": session_id})
        return
    hits = result.get("chunks", [])
    citations = svc._citations_from_hits(hits, 12)
    best_rerank = max((float(getattr(h, "rerank_score", 0.0) or 0.0) for h in hits), default=0.0)
    threshold_for = getattr(svc.retriever, "refusal_threshold", None)
    rerank_threshold = (
        threshold_for(preset, retrieval_query, [str(getattr(h, "text", "") or "") for h in hits])
        if callable(threshold_for)
        else getattr(preset, "refusal_threshold", 0.18)
    )
    refused = (not hits) or best_rerank < rerank_threshold
    yield RagEvent("retrieval", svc._retrieval_payload(
        retrieval_query,
        hits,
        refused=refused,
        best_rerank_score=best_rerank,
        threshold=rerank_threshold,
        limit=12,
        reranker=reranker_backend(getattr(svc.retriever, "reranker", None)),
        thinking_level=effective_level,
    ))
    done_extra = {"subqueries": result.get("subqueries", [])}
    if refused:
        async for event in svc._stream_document_refusal(
            message=message,
            preset=preset,
            session_id=session_id,
            hits=hits,
            citations=citations,
            best_rerank=best_rerank,
            rerank_threshold=rerank_threshold,
            done_extra=done_extra,
        ):
            yield event
        return
    yield RagEvent("status", {"message": f"Retrieved {len(citations)} evidence chunks; synthesizing with thinking enabled..."})
    yield RagEvent("citations", {"citations": citations})
    sys = build_system_prompt(preset, question=message) + "\nFor multihop questions: resolve intermediate entities step by step across the evidence, reason across documents, flag contradictions, and cite every claim."
    used_hits = hits[:12]
    ctx = await svc.context_manager.build_prompt_messages(system_prompt=sys, user_message=message, session_id=session_id, n_ctx=svc._n_ctx(), evidence_hits=used_hits)
    if cancel_check():
        yield RagEvent("done", {"ok": False, "cancelled": True, "citations": citations, "session_id": ctx.session_id})
        return
    async for event in svc._stream_context_answer(
        message=message,
        preset=preset,
        session_id=session_id,
        ctx=ctx,
        hits=used_hits,
        citations=citations,
        best_rerank=best_rerank,
        rerank_threshold=rerank_threshold,
        cancel_check=cancel_check,
        deep=deep,
        first_max_tokens=3600,
        first_enable_thinking=True,
        disabled_answer="I found relevant sources but the local model server is not configured for synthesis.",
        failure_status="The local model failed to finish the answer.",
        first_done_status="Synthesis complete.",
        done_extra=done_extra,
    ):
        yield event


_DOC_QUOTE_EXT_RE = re.compile(r"\.(?:pdf|docx?|txt|csv|tsv|xlsx?|jsonl?|ndjson|geojson|eml|md)\b", re.IGNORECASE)


def _named_document_paths(query: str, hits: list[Any]) -> set[str]:
    phrases = re.findall(r'"([^"]+)"', query or "") + re.findall(r"'([^']+)'", query or "")
    doc_phrases = [
        raw.strip().lower()
        for raw in phrases
        if len(raw.strip()) >= 8 and (_DOC_QUOTE_EXT_RE.search(raw.strip()) or "_" in raw.strip())
    ]
    for phrase in doc_phrases:
        matched_paths: set[str] = set()
        for h in hits:
            text = str(getattr(h, "text", "") or "").lower()
            raw_fpath = str(getattr(h, "file_path", "") or "")
            if phrase in text or phrase in raw_fpath.lower():
                matched_paths.add(raw_fpath)
        if matched_paths:
            return matched_paths
    return set()


def _scope_hits_to_named_document(query: str, hits: list[Any]) -> list[Any]:
    if not hits:
        return hits
    matched_paths = _named_document_paths(query, hits)
    if matched_paths:
        matched_lower = {p.lower() for p in matched_paths}
        scoped = [h for h in hits if str(getattr(h, "file_path", "") or "").lower() in matched_lower]
        if scoped:
            return scoped
    return hits
