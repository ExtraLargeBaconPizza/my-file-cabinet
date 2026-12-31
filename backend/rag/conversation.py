from __future__ import annotations

import asyncio
import re
from typing import Any, Callable

from backend.storage.sqlite_store import (
    get_chat_session,
    get_connection,
    list_chat_messages,
    update_chat_session_title,
)


def _load_title_state(svc, session_id: int, user_message: str) -> tuple[str, str] | None:
    conn = get_connection(svc.sqlite_path) if svc.sqlite_path else get_connection()
    try:
        session = get_chat_session(conn, session_id)
        if not session:
            return None
        existing = str(session.get("title") or "").strip()
        messages = list_chat_messages(conn, session_id)
        lines = []
        for row in messages[-6:]:
            content = re.sub(r"\s+", " ", str(row.get("content") or "")).strip()[:400]
            if content:
                lines.append(f"{row.get('role')}: {content}")
        fallback_line = "user: " + re.sub(r"\s+", " ", user_message).strip()[:400]
        transcript = "\n".join(lines) or fallback_line
        return existing, transcript
    finally:
        conn.close()


def _save_title(svc, session_id: int, title: str) -> None:
    conn = get_connection(svc.sqlite_path) if svc.sqlite_path else get_connection()
    try:
        update_chat_session_title(conn, session_id, title)
    finally:
        conn.close()


def _load_followup_messages(svc, session_id: int) -> list[dict[str, Any]]:
    conn = get_connection(svc.sqlite_path) if svc.sqlite_path else get_connection()
    try:
        return list_chat_messages(conn, int(session_id), limit=8)
    finally:
        conn.close()


async def ensure_chat_title(svc, session_id: int, user_message: str) -> str | None:
    state = await asyncio.to_thread(_load_title_state, svc, session_id, user_message)
    if state is None:
        return None
    existing, transcript = state
    title = ""
    if svc.llm.enabled:
        try:
            resp = await svc.llm.chat_completion(
                messages=[
                    {"role": "system", "content": "You create short, descriptive chat titles."},
                    {
                        "role": "user",
                        "content": (
                            "Update the title of this conversation to a concise 2 to 6 word title. "
                            "Keep it stable if the topic is the same, but refine it when the topic changes. "
                            "Return only the title, without quotes or ending punctuation.\n\n"
                            f"Current title: {existing or '(none)'}\n"
                            f"Recent conversation:\n{transcript}\n\nTitle:"
                        ),
                    },
                ],
                temperature=0.2,
                max_tokens=24,
                enable_thinking=False,
            )
            candidate = (resp.content or "").strip()
            candidate = candidate.splitlines()[0].strip() if candidate else ""
            candidate = re.sub(r"^(title|chat title)\s*:\s*", "", candidate, flags=re.IGNORECASE)
            candidate = candidate.strip(" \"'`“”‘’.,;:!?-")
            if candidate:
                title = re.sub(r"\s+", " ", candidate)[:80].strip()
        except Exception:
            title = ""
    if not title:
        if existing and existing != "New chat":
            return existing
        words = re.sub(r"\s+", " ", user_message.strip()).split()
        title = " ".join(words[:6])[:60].strip().rstrip(".,;:!?")
    if not title:
        title = "New chat"
    if title != existing:
        await asyncio.to_thread(_save_title, svc, session_id, title)
    return title


async def _rewrite_followup_query(svc, message: str, session_id: int | None, cancel_check: Callable[[], bool]) -> str:
    """Resolve conversational follow-ups into a standalone retrieval query."""
    original = str(message or "").strip()
    if not original or session_id is None or not getattr(svc.llm, "enabled", False):
        return original
    if _is_standalone_query(original):
        return original
    try:
        rows = await asyncio.to_thread(_load_followup_messages, svc, session_id)
    except Exception:
        return original
    if not rows:
        return original
    history_lines = []
    for row in rows[-6:]:
        role = str(row.get("role") or "user")
        content = re.sub(r"\s+", " ", str(row.get("content") or "")).strip()[:700]
        if content:
            history_lines.append(f"{role}: {content}")
    if not history_lines:
        return original
    transcript = "\n".join(history_lines)
    system = (
        "Rewrite the latest user question into one standalone search query for retrieving evidence from local documents. "
        "Resolve pronouns and references using the conversation history. Preserve names, dates, numbers, identifiers, and quoted text. "
        "If the question is already standalone, return it unchanged. Return only the query text—no quotes, bullets, or explanation."
    )
    user = f"Conversation:\n{transcript}\n\nLatest user question:\n{original}\n\nStandalone retrieval query:"
    try:
        if cancel_check():
            return original
        resp = await svc.llm.chat_completion(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.0,
            max_tokens=90,
            enable_thinking=False,
        )
    except Exception:
        return original
    candidate = str(getattr(resp, "content", "") or "").strip()
    candidate = candidate.splitlines()[0].strip() if candidate else ""
    candidate = re.sub(r"^(?:standalone\s+)?(?:retrieval\s+)?query\s*:\s*", "", candidate, flags=re.IGNORECASE)
    candidate = candidate.strip(" \"'`“”‘’")
    if not candidate or len(candidate) > 320:
        return original
    return candidate


_FOLLOWUP_OPENER_RE = re.compile(
    r"^(?:and|but|so|also|then|or|plus|what about|how about|what else|anything else|why|else|more|"
    r"continue|go on|next|same|instead|explain more|tell me more|elaborate)\b",
    re.IGNORECASE,
)
_ANAPHORA_RE = re.compile(
    r"\b(?:it|its|it's|they|them|their|theirs|he|him|his|she|her|hers|this|that|these|those|"
    r"the same|such|former|latter|above|previous|previously|earlier|aforementioned|mentioned|"
    r"(?:the|this|that|first|second|third|last|next|other|another|each)\s+one)\b",
    re.IGNORECASE,
)


def _is_standalone_query(message: str) -> bool:
    """Return True when a question does not depend on earlier turns for meaning."""
    text = re.sub(r"\s+", " ", str(message or "")).strip()
    if not text:
        return False
    if len(re.findall(r"[a-z0-9]+", text.lower())) < 5:
        return False
    if _FOLLOWUP_OPENER_RE.match(text):
        return False
    return not _ANAPHORA_RE.search(text)
