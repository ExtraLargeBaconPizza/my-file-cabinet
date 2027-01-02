from __future__ import annotations

import asyncio
import math
import re
from dataclasses import dataclass, field
from typing import Any

from backend.storage.sqlite_store import (
    add_chat_message,
    get_chat_session_summary,
    get_chat_turn_pair_ids,
    get_connection,
    get_or_create_chat_session,
    get_setting,
    list_chat_messages,
    replace_chat_turn,
    upsert_chat_session_summary,
)


MAX_EVIDENCE_TOKENS = 32768
THINKING_RESERVE_TOKENS = 2400


def estimate_tokens(text: str) -> int:
    # Cheap local heuristic: ~4 chars/token with a floor for short strings.
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def _msg_text(msg: dict[str, Any]) -> str:
    return f"{msg.get('role','')}: {msg.get('content','')}"


@dataclass
class ContextBudget:
    n_ctx: int
    zone_a_tokens: int
    zone_b_tokens: int
    zone_c_tokens: int
    zone_d_tokens: int


@dataclass
class BuiltContext:
    messages: list[dict[str, str]]
    session_id: int
    summary_text: str = ""
    summary_updated: bool = False
    pruned_history_messages: int = 0
    evidence_text: str = ""
    overflow_reduced: bool = False
    stats: dict[str, Any] = field(default_factory=dict)


class ContextManager:
    def __init__(self, *, sqlite_path=None, llm=None):
        self.sqlite_path = sqlite_path
        self.llm = llm
        self.replace_message_id: int | None = None

    def _budget(self, n_ctx: int) -> ContextBudget:
        n_ctx = max(2048, int(n_ctx or 8192))
        # Keep the pinned system/citation rules intact even on small contexts.
        zone_a = min(max(384, int(n_ctx * 0.06)), 1200, max(256, int(n_ctx * 0.25)))
        zone_b = max(256, int(n_ctx * 0.15))
        zone_c = max(384, int(n_ctx * 0.22))
        zone_d = max(512, n_ctx - zone_a - zone_b - zone_c - int(n_ctx * 0.10))
        return ContextBudget(n_ctx=n_ctx, zone_a_tokens=zone_a, zone_b_tokens=zone_b, zone_c_tokens=zone_c, zone_d_tokens=zone_d)

    def _trim_to_tokens(self, text: str, max_tokens: int) -> str:
        if estimate_tokens(text) <= max_tokens:
            return text
        # character-based trim approximation
        max_chars = max(0, max_tokens * 4)
        if max_chars <= 0:
            return ""
        suffix = "\n[...trimmed for context window...]"
        keep = max(0, max_chars - len(suffix))
        return text[:keep].rstrip() + suffix

    def _format_evidence(self, hits: list[Any], max_tokens: int, *, query: str = "") -> tuple[str, bool]:
        if not hits:
            return "", False
        parts: list[str] = []
        used = 0
        overflow = False
        for i, h in enumerate(hits, start=1):
            txt = str(getattr(h, "text", "") or "")
            fid = getattr(h, "file_id", None)
            page = getattr(h, "page_number", None)
            chunk_id = getattr(h, "chunk_id", "")
            header = (
                f"[{i}] citation=[[cite:{fid}:{page}:{chunk_id}]] "
                f"file_id={fid} page={page} chunk_id={chunk_id} "
                f"path={getattr(h,'file_path','')} section={getattr(h,'section_header','')}\n"
            )
            block = header + txt.strip() + "\n"
            bt = estimate_tokens(block)
            if used + bt <= max_tokens:
                parts.append(block)
                used += bt
                continue
            # Overflow handler: compact this hit and the remaining hits without duplicating them.
            overflow = True
            remaining = max_tokens - used
            if remaining > 120:
                compact = self._compact_hit(h, remaining, query=query)
                if compact:
                    parts.append(compact)
                    used += estimate_tokens(compact)
            for hh in hits[i:]:
                if used >= max_tokens - 60:
                    break
                compact = self._compact_hit(hh, min(160, max_tokens - used), query=query)
                if not compact:
                    continue
                parts.append(compact)
                used += estimate_tokens(compact)
            break
        return "\n".join(parts).strip(), overflow

    @staticmethod
    def _sentence_parts(text: str) -> list[str]:
        return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\s*;\s+", text) if part.strip()]

    def _compact_hit(self, hit: Any, max_tokens: int, *, query: str = "") -> str:
        txt = re.sub(r"\s+", " ", str(getattr(hit, "text", "") or "")).strip()
        if not txt:
            return ""
        meta = (
            f"[compact] file_id={getattr(hit,'file_id',None)} page={getattr(hit,'page_number',None)} "
            f"chunk_id={getattr(hit,'chunk_id','')} section={getattr(hit,'section_header','')}"
        )
        text_budget_chars = max(80, (max(1, max_tokens) - 35) * 4)
        if len(txt) <= text_budget_chars:
            return meta + "\n" + txt
        parts = self._sentence_parts(txt)
        if len(parts) <= 1:
            return meta + "\n" + txt[:text_budget_chars].rstrip() + "..."
        q_tokens = {tok for tok in re.findall(r"[a-z0-9]+", query.lower()) if len(tok) > 2}
        if not q_tokens:
            q_tokens = {tok for tok in re.findall(r"[a-z0-9]+", txt.lower()) if len(tok) > 4}
        scored: list[tuple[int, int]] = []
        for idx, part in enumerate(parts):
            tokens = set(re.findall(r"[a-z0-9]+", part.lower()))
            scored.append((-len(tokens & q_tokens), idx))
        picked: list[int] = []
        used_chars = 0
        for _overlap, idx in sorted(scored):
            part_len = len(parts[idx]) + 1
            if picked and used_chars + part_len > text_budget_chars:
                continue
            picked.append(idx)
            used_chars += part_len
            if used_chars >= text_budget_chars:
                break
        snippet = " ".join(parts[idx] for idx in sorted(picked))
        if len(snippet) > text_budget_chars:
            snippet = snippet[:text_budget_chars].rstrip()
        if len(picked) < len(parts):
            snippet = snippet.rstrip() + "..."
        return meta + "\n" + snippet

    def _load_prompt_state(self, *, session_id: int | None) -> tuple[int, list[dict[str, Any]], str]:
        conn = get_connection(self.sqlite_path) if self.sqlite_path else get_connection()
        try:
            session = get_or_create_chat_session(conn, session_id)
            sid = int(session["id"])
            history = list_chat_messages(conn, sid)
            if self.replace_message_id is not None:
                excluded = get_chat_turn_pair_ids(conn, sid, int(self.replace_message_id))
                if excluded:
                    history = [row for row in history if int(row.get("id") or 0) not in excluded]
            user_profile = str(get_setting(conn, "user_profile", "") or "").strip()
            return sid, history, user_profile
        finally:
            conn.close()

    def _load_summary(self, session_id: int) -> dict[str, Any] | None:
        conn = get_connection(self.sqlite_path) if self.sqlite_path else get_connection()
        try:
            return get_chat_session_summary(conn, session_id)
        finally:
            conn.close()

    def _save_summary(self, session_id: int, summary_text: str, summarized_message_count: int) -> None:
        conn = get_connection(self.sqlite_path) if self.sqlite_path else get_connection()
        try:
            upsert_chat_session_summary(
                conn,
                session_id=session_id,
                summary_text=summary_text,
                summarized_message_count=summarized_message_count,
            )
        finally:
            conn.close()

    def ensure_session(self, session_id: int | None) -> int:
        conn = get_connection(self.sqlite_path) if self.sqlite_path else get_connection()
        try:
            session = get_or_create_chat_session(conn, session_id)
            return int(session["id"])
        finally:
            conn.close()

    async def maybe_update_summary(self, *, session_id: int, messages: list[dict[str, Any]], force: bool = False) -> tuple[str, bool]:
        # Trigger after more than 6 user/assistant turns (12 messages) or when build() flags 30% context pressure.
        message_count = len([m for m in messages if m.get("role") in ("user", "assistant")])
        threshold_turns = message_count > 12
        if not (force or threshold_turns):
            existing = await asyncio.to_thread(self._load_summary, session_id)
            return (existing.get("summary_text", "") if existing else ""), False

        existing = await asyncio.to_thread(self._load_summary, session_id) or {}
        summarized_count = int(existing.get("summarized_message_count") or 0)
        # Keep last 4 messages verbatim; summarize older delta.
        cutoff = max(0, len(messages) - 4)
        if cutoff <= summarized_count:
            return str(existing.get("summary_text") or ""), False
        older = messages[summarized_count:cutoff]
        if not older:
            return str(existing.get("summary_text") or ""), False

        prev = str(existing.get("summary_text") or "").strip()
        new_summary = await self._summarize_messages(prev, older)
        await asyncio.to_thread(self._save_summary, session_id, new_summary, cutoff)
        return new_summary, True

    async def _summarize_messages(self, previous_summary: str, messages: list[dict[str, Any]]) -> str:
        transcript = "\n".join(f"- {m.get('role')}: {str(m.get('content','')).strip()}" for m in messages)
        prompt = (
            "Update this Running Case Brief for a local business assistant. "
            "Return plain text with sections: Key entities; Resolved facts; User constraints; Cited doc IDs. "
            "Be factual and compact. Do not include raw document chunks.\n\n"
            f"Previous brief:\n{previous_summary or '(none)'}\n\nNew conversation turns:\n{transcript}\n\nUpdated brief:"
        )
        if self.llm is not None and getattr(self.llm, "enabled", False):
            try:
                resp = await self.llm.chat_completion(
                    messages=[{"role": "system", "content": "You summarize conversations into compact case briefs."}, {"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=350,
                    enable_thinking=False,
                )
                text = (resp.content or "").strip()
                if text:
                    return text
            except Exception:
                pass
        # Deterministic fallback summary
        ents = []
        cited = []
        facts = []
        for m in messages:
            content = str(m.get("content", "")).strip()
            if not content:
                continue
            if m.get("role") == "user":
                facts.append(f"User asked: {content[:160]}")
            else:
                facts.append(f"Assistant answered: {content[:160]}")
            for cid in re.findall(r"\[\[cite:([^\]]+)\]\]", content):
                cited.append(cid)
            for e in re.findall(r"\b[A-Z][A-Za-z0-9&_.-]{2,}\b", content):
                if len(ents) < 12 and e not in ents:
                    ents.append(e)
        brief = [
            "Key entities: " + (", ".join(ents) if ents else "(none)"),
            "Resolved facts: " + (" | ".join(facts[-6:]) if facts else "(none)"),
            "User constraints: (see recent turns)",
            "Cited doc IDs: " + (", ".join(sorted(set(cited))[:12]) if cited else "(none)"),
        ]
        if previous_summary:
            brief.insert(0, "Previous brief (compressed): " + re.sub(r"\s+", " ", previous_summary)[:300])
        return "\n".join(brief)

    async def build_prompt_messages(
        self,
        *,
        system_prompt: str,
        user_message: str,
        session_id: int | None,
        n_ctx: int,
        evidence_hits: list[Any] | None = None,
    ) -> BuiltContext:
        sid, history, user_profile = await asyncio.to_thread(
            self._load_prompt_state,
            session_id=session_id,
        )
        budget = self._budget(n_ctx)

        # Zone A
        zone_a = system_prompt.strip()
        if user_profile:
            zone_a += f"\n\nUser profile/context:\n{user_profile}"
        zone_a = self._trim_to_tokens(zone_a, budget.zone_a_tokens)

        # Zone B (rolling summary)
        hist_tokens = sum(estimate_tokens(_msg_text(m)) for m in history)
        force_summary = hist_tokens > int(n_ctx * 0.30)
        summary_text, summary_updated = await self.maybe_update_summary(
            session_id=sid,
            messages=history,
            force=force_summary,
        )
        zone_b = self._trim_to_tokens(summary_text, budget.zone_b_tokens) if summary_text else ""

        # Zone C (recent verbatim 2-4 pairs = 4-8 messages)
        recent = history[-8:]
        # keep last 4 messages minimum, but trim if too large
        zone_c_msgs: list[dict[str, str]] = []
        kept: list[dict[str, Any]] = []
        for m in reversed(recent):
            candidate = [m] + kept
            toks = sum(estimate_tokens(_msg_text(x)) for x in candidate)
            if toks > budget.zone_c_tokens and kept:
                break
            kept = candidate
            if len(kept) >= 8:
                break
        for m in kept:
            zone_c_msgs.append({"role": str(m.get("role", "user")), "content": str(m.get("content", ""))})
        pruned = max(0, len(history) - len(kept))

        # Zone D (ephemeral evidence for active turn only). Space reserved for
        # a summary or recent turns but not used goes to evidence so whole
        # chunks fit in a single-question conversation.
        brief_prefix = "Running case brief (older conversation summary):\n"
        used_tokens = (
            estimate_tokens(zone_a)
            + (estimate_tokens(brief_prefix + zone_b) if zone_b else 0)
            + sum(estimate_tokens(_msg_text(m)) for m in zone_c_msgs)
        )
        response_reserve = max(int(budget.n_ctx * 0.10), min(THINKING_RESERVE_TOKENS, int(budget.n_ctx * 0.25)))
        zone_d_budget = min(MAX_EVIDENCE_TOKENS, max(0, budget.n_ctx - used_tokens - response_reserve))
        evidence_text, overflow = self._format_evidence(evidence_hits or [], zone_d_budget, query=user_message)
        zone_d = evidence_text

        messages: list[dict[str, str]] = [{"role": "system", "content": zone_a}]
        if zone_b:
            messages.append({"role": "system", "content": brief_prefix + zone_b})
        messages.extend(zone_c_msgs)
        # active turn with ephemeral evidence
        user_content = user_message
        if zone_d:
            user_content = f"Question:\n{user_message}\n\nEvidence (ephemeral for this turn only):\n{zone_d}\n\nAnswer with inline citations when using evidence."
        messages.append({"role": "user", "content": user_content})

        stats = {
            "n_ctx": budget.n_ctx,
            "zone_tokens": {"A": estimate_tokens(zone_a), "B": estimate_tokens(zone_b), "C": sum(estimate_tokens(m['content']) for m in zone_c_msgs), "D": estimate_tokens(zone_d)},
            "history_messages": len(history),
            "recent_messages_kept": len(zone_c_msgs),
        }
        return BuiltContext(
            messages=messages,
            session_id=sid,
            summary_text=zone_b,
            summary_updated=summary_updated,
            pruned_history_messages=pruned,
            evidence_text=zone_d,
            overflow_reduced=overflow,
            stats=stats,
        )

    def persist_turn(
        self,
        *,
        session_id: int,
        user_message: str,
        assistant_message: str,
        citations: list[dict[str, Any]] | None = None,
        assistant_metadata: dict[str, Any] | None = None,
    ) -> None:
        conn = get_connection(self.sqlite_path) if self.sqlite_path else get_connection()
        try:
            replaced = False
            if self.replace_message_id is not None:
                replaced = replace_chat_turn(
                    conn,
                    session_id=session_id,
                    assistant_message_id=int(self.replace_message_id),
                    user_message=user_message,
                    assistant_message=assistant_message,
                    citations=citations or [],
                    metadata=assistant_metadata,
                )
            if not replaced:
                add_chat_message(conn, session_id=session_id, role="user", content=user_message, citations=None)
                add_chat_message(
                    conn,
                    session_id=session_id,
                    role="assistant",
                    content=assistant_message,
                    citations=citations or [],
                    metadata=assistant_metadata,
                )
        finally:
            conn.close()
