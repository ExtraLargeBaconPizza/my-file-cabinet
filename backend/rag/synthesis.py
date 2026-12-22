from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_FILLER = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "for", "to", "from", "by", "as",
    "is", "are", "was", "were", "be", "what", "which", "who", "whom", "whose", "where", "when",
    "why", "how", "this", "that", "these", "those", "it", "its", "with", "about", "me",
    "please", "give", "provide", "tell", "summarize", "summary", "recap", "overview", "describe",
    "discussion", "discussed", "meeting", "document", "documents", "file", "files", "source",
    "sources", "covered", "walk", "through", "whole", "entire", "entirety", "full", "briefly",
}


def summary_model_key(sqlite_path=None) -> str:
    try:
        from backend.storage.sqlite_store import get_connection, get_setting

        conn = get_connection(sqlite_path) if sqlite_path else get_connection()
        try:
            active = str(get_setting(conn, "active_model_path", "") or "").strip()
        finally:
            conn.close()
        if active:
            return Path(active).name
    except Exception:
        pass
    return "local-llm"


def select_target_document_paths(
    message: str,
    hits: list[Any],
    named_paths: set[str] | None = None,
    *,
    max_docs: int = 2,
) -> list[str]:
    if named_paths:
        return sorted(str(p) for p in named_paths if p)[:max_docs]
    if not hits:
        return []
    ordered = sorted(
        [h for h in hits if str(getattr(h, "file_path", "") or "").strip()],
        key=lambda h: (
            float(getattr(h, "rerank_score", 0.0) or 0.0),
            float(getattr(h, "score", 0.0) or 0.0),
        ),
        reverse=True,
    )
    if not ordered:
        return []
    counts: dict[str, int] = {}
    best_scores: dict[str, float] = {}
    first_order: dict[str, int] = {}
    for idx, hit in enumerate(ordered[:12]):
        path = str(getattr(hit, "file_path", ""))
        counts[path] = counts.get(path, 0) + 1
        score = float(getattr(hit, "rerank_score", 0.0) or 0.0)
        best_scores[path] = max(best_scores.get(path, 0.0), score)
        first_order.setdefault(path, idx)
    ranked = sorted(
        counts,
        key=lambda p: (-counts[p], -best_scores.get(p, 0.0), first_order.get(p, 99)),
    )
    if re.search(r"\b(all|every|each)\s+(?:of\s+the\s+)?(?:files?|documents?|sources?|docs?)\b", str(message or ""), re.IGNORECASE):
        return ranked[:max(max_docs, 1)]
    top_path = ranked[0]
    selected = [top_path]
    top_score = best_scores.get(top_path, 0.0)
    for other in ranked[1:]:
        if len(selected) >= max_docs:
            break
        if counts[other] >= max(2, counts[top_path]) and best_scores.get(other, 0.0) >= top_score * 0.8:
            selected.append(other)
    return selected


def question_content_tokens(question: str) -> set[str]:
    return {
        tok for tok in re.findall(r"[a-z0-9]+", str(question or "").lower())
        if len(tok) >= 3 and tok not in _FILLER
    }


def is_whole_document_request(question: str) -> bool:
    q = str(question or "").lower()
    return bool(re.search(
        r"\b(whole|entire|full|complete|overall|everything|all\s+(?:of\s+)?(?:the\s+)?(?:meeting|discussion|document|file|report|topics?))\b",
        q,
    ))


def source_header(chunk: Any) -> str:
    return (
        f"[SOURCE file_id={getattr(chunk, 'file_id', 0)} page={getattr(chunk, 'page_number', 0)} "
        f"chunk_id={getattr(chunk, 'chunk_id', '')} path={getattr(chunk, 'file_path', '')} "
        f"section={getattr(chunk, 'section_header', '')}]"
    )


def format_source_chunks(chunks: list[Any]) -> str:
    parts = []
    for chunk in chunks:
        parts.append(f"{source_header(chunk)}\n{str(getattr(chunk, 'text', '') or '').strip()}")
    return "\n\n".join(parts)


def section_map_prompt(question: str, section_header: str, chunks: list[Any]) -> tuple[str, str]:
    system = (
        "You summarize one section of a local document for a larger grounded synthesis. "
        "Use ONLY the provided text. Preserve names, dates, numbers, definitions, decisions, and speaker attributions. "
        "Write concise factual bullet points. Include exact inline citations in the form [[cite:FILE_ID:PAGE:CHUNK_ID]] "
        "using the values from the SOURCE headers. Do not invent any fact or citation."
    )
    user = (
        f"Overall question: {question}\n"
        f"Section: {section_header or '(untitled)'}\n\n"
        f"Section sources:\n{format_source_chunks(chunks)}\n\n"
        "Section digest:"
    )
    return system, user
