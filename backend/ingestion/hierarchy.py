from __future__ import annotations

from typing import Any

TARGET_SECTION_CHARS = 12000
MAX_SECTION_CHUNKS = 8


def build_document_sections(
    drafts: list[Any],
    *,
    target_chars: int = TARGET_SECTION_CHARS,
    max_chunks: int = MAX_SECTION_CHUNKS,
) -> list[dict[str, Any]]:
    """Build a deterministic ordered hierarchy from chunk drafts.

    Explicit section headers start sections. Headerless documents (for example
    transcripts) are grouped into bounded ordinal windows so map-reduce work
    remains bounded and source ordering is preserved.
    """
    if not drafts:
        return []
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    def start(header: str, ordinal: int, draft: Any) -> dict[str, Any]:
        return {
            "section_index": len(sections),
            "section_header": str(header or ""),
            "page_start": int(getattr(draft, "page_number", 0) or 0),
            "page_end": int(getattr(draft, "page_number", 0) or 0),
            "chunk_start_ordinal": int(ordinal),
            "chunk_end_ordinal": int(ordinal),
            "chunk_ids": [],
            "char_count": 0,
        }

    def flush() -> None:
        nonlocal current
        if current is not None and current["chunk_ids"]:
            sections.append(current)
        current = None

    for ordinal, draft in enumerate(drafts):
        header = str(getattr(draft, "section_header", "") or "").strip()
        text = str(getattr(draft, "text", "") or "")
        page = int(getattr(draft, "page_number", 0) or 0)
        if current is None:
            current = start(header, ordinal, draft)
        elif header and header != current["section_header"]:
            flush()
            current = start(header, ordinal, draft)
        elif not header and current["section_header"]:
            flush()
            current = start("", ordinal, draft)
        elif (current["char_count"] + len(text) > target_chars or len(current["chunk_ids"]) >= max_chunks):
            flush()
            current = start(header, ordinal, draft)
        current["chunk_ids"].append(str(getattr(draft, "chunk_id", "") or ""))
        current["chunk_end_ordinal"] = int(ordinal)
        current["page_end"] = page or current.get("page_end") or 0
        current["char_count"] = int(current["char_count"]) + len(text)
    flush()
    return sections


def store_document_sections(conn: Any, file_id: int, *, content_hash: str, drafts: list[Any]) -> int:
    from backend.storage.sqlite_store import replace_document_sections

    sections = build_document_sections(drafts)
    replace_document_sections(conn, int(file_id), content_hash=str(content_hash or ""), sections=sections, commit=False)
    return len(sections)
