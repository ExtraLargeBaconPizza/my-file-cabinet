from __future__ import annotations

import asyncio
import re
from typing import Any, Callable

from backend.storage.sqlite_store import (
    get_chat_session,
    get_chat_turn_pair_ids,
    get_connection,
    list_chat_messages,
    list_recent_chat_messages,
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
        rows = list_recent_chat_messages(conn, int(session_id), limit=8)
        context_manager = getattr(svc, "context_manager", None)
        replace_id = getattr(context_manager, "replace_message_id", None) if context_manager is not None else None
        if replace_id is not None:
            excluded = get_chat_turn_pair_ids(conn, int(session_id), int(replace_id))
            if excluded:
                rows = [row for row in rows if int(row.get("id") or 0) not in excluded]
        return rows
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


def _clean_context_text(value: Any, limit: int) -> str:
    text = re.sub(r"\[\[cite:[^\]]+\]\]", " ", str(value or ""))
    return re.sub(r"\s+", " ", text).strip()[:limit]


def _split_latest_exchange(rows: list[dict[str, Any]]) -> tuple[dict[str, str] | None, list[dict[str, Any]]]:
    latest_user_index = None
    for index in range(len(rows) - 1, -1, -1):
        if str(rows[index].get("role") or "") == "user":
            latest_user_index = index
            break
    if latest_user_index is None:
        return None, rows
    latest_rows = rows[latest_user_index:]
    question = _clean_context_text(latest_rows[0].get("content"), 700)
    answer = ""
    for row in reversed(latest_rows):
        if str(row.get("role") or "") == "assistant":
            answer = _clean_context_text(row.get("content"), 1200)
            if answer:
                break
    if not question and not answer:
        return None, rows
    return {"question": question, "answer": answer}, rows[:latest_user_index]


def _fallback_followup_query(original: str, rows: list[dict[str, Any]]) -> str:
    latest, _ = _split_latest_exchange(rows)
    if not latest:
        return original
    question = str(latest.get("question") or "").strip()
    if not question or question.lower() == original.lower():
        return original
    return f"{question} — {original}".strip()[:320]


def _followup_prompt_sections(rows: list[dict[str, Any]]) -> tuple[str, str] | None:
    latest, older = _split_latest_exchange(rows)
    if not latest:
        return None
    latest_lines = []
    if latest.get("question"):
        latest_lines.append(f"User: {latest['question']}")
    if latest.get("answer"):
        latest_lines.append(f"Assistant: {latest['answer']}")
    if not latest_lines:
        return None
    latest_block = "Most recent exchange (highest priority):\n" + "\n".join(latest_lines)
    older_lines = []
    for row in older[-4:]:
        role = str(row.get("role") or "user")
        content = _clean_context_text(row.get("content"), 350)
        if content:
            older_lines.append(f"{role}: {content}")
    older_block = "\n".join(older_lines) if older_lines else "(none)"
    return latest_block, older_block


async def _rewrite_followup_query(svc, message: str, session_id: int | None, cancel_check: Callable[[], bool]) -> str:
    """Resolve conversational follow-ups into a standalone retrieval query."""
    original = str(message or "").strip()
    if not original or session_id is None:
        return original
    if _is_standalone_query(original):
        return original
    try:
        rows = await asyncio.to_thread(_load_followup_messages, svc, session_id)
    except Exception:
        return original
    if not rows:
        return original
    fallback = _fallback_followup_query(original, rows)
    if not getattr(svc.llm, "enabled", False):
        return fallback
    sections = _followup_prompt_sections(rows)
    if sections is None:
        return fallback
    latest_block, older_block = sections
    system = (
        "Rewrite the latest user question into one standalone search query for retrieving evidence from local documents. "
        "Resolve pronouns and references such as 'this', 'that', 'it', 'they', or 'the second one' against the most recent exchange first "
        "(the immediately preceding user question and assistant answer). Only use earlier turns if the most recent exchange does not resolve the reference. "
        "Make the resolved subject explicit in the query and preserve exact names, dates, numbers, identifiers, and quoted text. "
        "If the question is already standalone, return it unchanged. Return only the query text—no quotes, bullets, or explanation."
    )
    user = (
        f"{latest_block}\n\n"
        f"Earlier conversation (secondary; use only if needed):\n{older_block}\n\n"
        f"Latest user question:\n{original}\n\nStandalone retrieval query:"
    )
    try:
        if cancel_check():
            return fallback
        resp = await svc.llm.chat_completion(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.0,
            max_tokens=90,
            enable_thinking=False,
        )
    except Exception:
        return fallback
    candidate = str(getattr(resp, "content", "") or "").strip()
    candidate = candidate.splitlines()[0].strip() if candidate else ""
    candidate = re.sub(r"^(?:standalone\s+)?(?:retrieval\s+)?query\s*:\s*", "", candidate, flags=re.IGNORECASE)
    candidate = candidate.strip(" \"'`“”‘’")
    if not candidate or len(candidate) > 320 or candidate.lower() == original.lower():
        return fallback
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
_STRONG_ANAPHORA_RE = re.compile(
    r"\b(?:the same|former|latter|above|previous|previously|aforementioned|mentioned|"
    r"(?:the|this|that|first|second|third|last|next|other|another|each)\s+one|"
    r"one of (?:them|those|these|the))\b",
    re.IGNORECASE,
)
_EXPLICIT_SUBJECT_RE = re.compile(
    r"['\"`]|\d|\b[A-Z]{2,}\b|\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b"
)


def _is_standalone_query(message: str) -> bool:
    """Return True when a question does not depend on earlier turns for meaning.

    Weak pronouns such as "it" or "their" can refer to a subject introduced in
    the same question (for example "Among patients prescribed lisinopril ...,
    how many ... prescribed it ... their earliest reading"). Only treat those
    as external references when the question lacks its own explicit subject.
    """
    text = re.sub(r"\s+", " ", str(message or "")).strip()
    if not text:
        return False
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) < 5:
        return False
    if _FOLLOWUP_OPENER_RE.match(text):
        return False
    if _STRONG_ANAPHORA_RE.search(text):
        return False
    if _ANAPHORA_RE.search(text):
        if len(tokens) < 10 or not _EXPLICIT_SUBJECT_RE.search(text[1:]):
            return False
    return True
