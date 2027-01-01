from __future__ import annotations

import hashlib
import inspect
import json
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.storage.lancedb_store import LANCEDB_WRITE_LOCK, connect_lancedb, open_chunks_table, table_to_pandas


@dataclass
class ChunkDraft:
    chunk_id: str
    file_id: int
    file_path: str
    folder_tag: str
    file_type: str
    page_number: int
    bbox_json: str
    section_header: str
    effective_date: str
    entities_json: str
    text: str
    vector: list[float]


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _hard_wrap_text(text: str, max_chars: int) -> list[str]:
    remaining = str(text or "").strip()
    chunks: list[str] = []
    while remaining:
        if len(remaining) <= max_chars:
            chunks.append(remaining)
            break
        cut = remaining.rfind(" ", 0, max_chars + 1)
        if cut < max_chars // 2:
            cut = max_chars
        piece = remaining[:cut].strip()
        if piece:
            chunks.append(piece)
        remaining = remaining[cut:].lstrip()
    return chunks


def _split_oversized_text(text: str, max_tokens: int) -> list[str]:
    text = str(text or "").strip()
    if not text:
        return []
    if _approx_tokens(text) <= max_tokens * 1.3:
        return [text]
    max_chars = max(400, int(max_tokens * 4))

    def accumulate(parts: list[str], joiner: str) -> list[str]:
        out: list[str] = []
        buf = ""
        for part in parts:
            part = part.strip()
            if not part:
                continue
            pieces = _hard_wrap_text(part, max_chars) if len(part) > max_chars else [part]
            for piece in pieces:
                if buf and len(buf) + len(joiner) + len(piece) > max_chars:
                    out.append(buf.strip())
                    buf = piece
                else:
                    buf = f"{buf}{joiner}{piece}" if buf else piece
        if buf.strip():
            out.append(buf.strip())
        return out

    sentences = [part for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    if len(sentences) > 1:
        return accumulate(sentences, " ")
    lines = [part for part in text.splitlines() if part.strip()]
    if len(lines) > 1:
        return accumulate(lines, "\n")
    return _hard_wrap_text(text, max_chars)


_TRANSCRIPT_SPEAKER_RE = re.compile(r"^([A-Z][A-Za-z0-9.'’\- ]{1,60}?)\s*:\s+(.+)$")
_TRANSCRIPT_HEADER_LABELS = {"topics", "topic", "agenda", "date", "attendees", "meeting", "meeting transcript"}


def _transcript_turns(text: str) -> tuple[list[str], list[str]]:
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    header: list[str] = []
    turns: list[str] = []
    first_speaker_seen = False
    for line in lines:
        match = _TRANSCRIPT_SPEAKER_RE.match(line)
        label = re.sub(r"[^a-z ]+", " ", (match.group(1) if match else "").lower()).strip()
        is_speaker = bool(match) and label not in _TRANSCRIPT_HEADER_LABELS
        if not first_speaker_seen and not is_speaker:
            header.append(line)
            continue
        first_speaker_seen = True
        turns.append(line)
    return header, turns


def split_transcript_blocks(
    text: str,
    *,
    max_tokens: int = 750,
    overlap_turns: int = 1,
) -> list[str]:
    header, turns = _transcript_turns(text)
    if len(turns) < 4:
        return []
    speaker_counts: dict[str, int] = {}
    for turn in turns:
        match = _TRANSCRIPT_SPEAKER_RE.match(turn)
        if not match:
            continue
        label = match.group(1).strip().lower()
        speaker_counts[label] = speaker_counts.get(label, 0) + 1
    has_transcript_header = any("transcript" in line.lower() or "topics:" in line.lower() for line in header)
    if not has_transcript_header and max(speaker_counts.values(), default=0) < 2:
        return []
    header_text = "\n".join(header[:4])
    units: list[str] = []
    for turn in turns:
        if _approx_tokens(turn) > max_tokens:
            units.extend(_split_oversized_text(turn, max_tokens))
        else:
            units.append(turn)
    if not units:
        return []
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    header_tokens = _approx_tokens(header_text) if header_text else 0
    budget = max(20, max_tokens - header_tokens)
    for unit in units:
        unit_tokens = _approx_tokens(unit)
        if current and current_tokens + unit_tokens > budget:
            chunks.append("\n".join(current))
            overlap = current[-max(0, overlap_turns):] if overlap_turns > 0 else []
            current = list(overlap)
            current_tokens = sum(_approx_tokens(item) for item in current)
        current.append(unit)
        current_tokens += unit_tokens
    if current:
        chunks.append("\n".join(current))
    return [f"{header_text}\n{chunk}" if header_text else chunk for chunk in chunks]


def split_text_blocks(text: str, max_tokens: int = 750, overlap_tokens: int = 100) -> list[str]:
    text = text.strip()
    if not text:
        return []
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    cur: list[str] = []
    cur_tokens = 0
    for para in paras:
        pt = _approx_tokens(para)
        is_table = "|" in para and "---" in para
        if cur and (cur_tokens + pt > max_tokens) and not is_table:
            chunk = "\n\n".join(cur).strip()
            chunks.append(chunk)
            tail: list[str] = []
            tail_tokens = 0
            for p2 in reversed(cur):
                t2 = _approx_tokens(p2)
                if tail_tokens + t2 > overlap_tokens:
                    break
                tail.insert(0, p2)
                tail_tokens += t2
            cur = tail + [para]
            cur_tokens = sum(_approx_tokens(x) for x in cur)
        else:
            cur.append(para)
            cur_tokens += pt
    if cur:
        chunks.append("\n\n".join(cur).strip())
    out: list[str] = []
    for chunk in chunks:
        out.extend(_split_oversized_text(chunk, max_tokens))
    return out


ENTITY_PATTERNS = {
    "date": re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b", re.IGNORECASE),
    "money": re.compile(r"\$\s?\d{1,3}(?:,\d{3})*(?:\.\d{2})?\b"),
    "id": re.compile(r"\b(?:Case|Policy|Invoice|Permit|Claim|Acct|Account|ID|PO|Ref)[\s#:.-]*[A-Z0-9-]{3,}\b", re.IGNORECASE),
    "med_code": re.compile(r"\b(?:ICD-10(?:-CM)?|CPT|HCPCS)?\s*[A-TV-Z][0-9][0-9A-TV-Z](?:\.[A-Z0-9]{1,4})?\b"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b"),
}


def extract_entities(text: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    seen = set()
    for etype, pat in ENTITY_PATTERNS.items():
        for m in pat.finditer(text):
            val = m.group(0).strip()
            key = (etype, val.lower())
            if key in seen:
                continue
            seen.add(key)
            found.append({"entity_type": etype, "entity_value": val, "confidence": 0.8, "metadata": {"source": "regex"}})
    for m in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b", text):
        val = m.group(1).strip()
        if len(val) < 5:
            continue
        low = val.lower()
        if low in {"the", "this", "that", "patient", "invoice", "case"}:
            continue
        key = ("person_or_org", low)
        if key in seen:
            continue
        seen.add(key)
        found.append({"entity_type": "person_or_org", "entity_value": val, "confidence": 0.45, "metadata": {"source": "heuristic"}})
    return found[:100]


class LocalEmbedder:
    def __init__(self, dim: int = 1024):
        self.dim = dim

    def version(self) -> str:
        return "hash:v3"

    def embed_texts(self, texts: list[str], *, progress_cb=None) -> list[list[float]]:
        vecs: list[list[float]] = []
        total = len(texts)
        for index, text in enumerate(texts, start=1):
            v = [0.0] * self.dim
            tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
            if not tokens:
                vecs.append(v)
            else:
                for tok in tokens[:2000]:
                    digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
                    idx = int.from_bytes(digest, "big") % self.dim
                    v[idx] += 1.0
                norm = sum(x*x for x in v) ** 0.5 or 1.0
                vecs.append([x / norm for x in v])
            if progress_cb is not None:
                try:
                    progress_cb(index, total)
                except Exception:
                    pass
        return vecs


def chunk_embedding_text(*, file_path: str, section_header: str, text: str) -> str:
    """Embed filename/section context with the chunk without changing citation text."""
    name = Path(str(file_path or "")).name
    header = str(section_header or "").strip()
    prefix = " > ".join(part for part in (name, header) if part)
    return f"{prefix}\n{text}" if prefix else str(text or "")


def _embedding_text_for_draft(draft: ChunkDraft) -> str:
    return chunk_embedding_text(file_path=draft.file_path, section_header=draft.section_header, text=draft.text)


def _embed_with_progress(embedder: Any, texts: list[str], progress_cb) -> list[list[float]]:
    if progress_cb is None:
        return embedder.embed_texts(texts)
    try:
        params = inspect.signature(embedder.embed_texts).parameters
        accepts_progress = "progress_cb" in params or any(
            item.kind == inspect.Parameter.VAR_KEYWORD for item in params.values()
        )
    except Exception:
        accepts_progress = False
    if accepts_progress:
        return embedder.embed_texts(texts, progress_cb=progress_cb)
    vectors = embedder.embed_texts(texts)
    try:
        progress_cb(len(texts), len(texts))
    except Exception:
        pass
    return vectors


def chunk_parse_blocks(*, file_id: int, file_path: str, folder_tag: str, file_type: str, blocks: list[Any], embedder: LocalEmbedder | None = None, embed: bool = True, effective_date: str = "", embedding_progress_cb=None) -> tuple[list[ChunkDraft], list[dict[str, Any]]]:
    embedder = embedder or LocalEmbedder()
    drafts: list[ChunkDraft] = []
    entities: list[dict[str, Any]] = []
    chunk_index = 0
    for block in blocks:
        pieces = split_transcript_blocks(block.text)
        if not pieces:
            pieces = split_text_blocks(block.text)
        for piece in pieces:
            digest = hashlib.sha1(f"{chunk_index}\0{piece}".encode("utf-8")).hexdigest()[:10]
            chunk_id = f"{file_id}:{chunk_index}:{digest}"
            chunk_index += 1
            block_entities = extract_entities(piece)
            for e in block_entities:
                entities.append({**e, "source_chunk_id": chunk_id})
            drafts.append(
                ChunkDraft(
                    chunk_id=chunk_id,
                    file_id=file_id,
                    file_path=file_path,
                    folder_tag=folder_tag,
                    file_type=file_type,
                    page_number=int(getattr(block, "page_number", 0) or 0),
                    bbox_json=str(getattr(block, "bbox_json", "[]") or "[]"),
                    section_header=str(getattr(block, "section_header", "") or ""),
                    effective_date=str(effective_date or ""),
                    entities_json=json.dumps(block_entities, ensure_ascii=False),
                    text=piece,
                    vector=[],
                )
            )
    if embed and drafts:
        if embedding_progress_cb is not None:
            try:
                embedding_progress_cb(0, len(drafts))
            except Exception:
                pass
        vectors = _embed_with_progress(
            embedder,
            [_embedding_text_for_draft(d) for d in drafts],
            embedding_progress_cb,
        )
        for d, v in zip(drafts, vectors):
            d.vector = v
    return drafts, entities




def _quoted_sql_values(values: list[str]) -> str:
    return ",".join("'" + str(value).replace("'", "''") + "'" for value in values)


def _upsert_rows_unlocked(table, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    try:
        table.merge_insert("chunk_id").when_matched_update_all().when_not_matched_insert_all().execute(rows)
        return
    except Exception:
        ids = [str(row.get("chunk_id") or "") for row in rows if row.get("chunk_id")]
        if ids:
            try:
                table.delete("chunk_id IN (" + _quoted_sql_values(ids) + ")")
            except Exception:
                pass
        table.add(rows)


def upsert_chunks_to_lancedb(drafts: list[ChunkDraft], lancedb_dir: Path | None = None, *, batch_size: int = 1000) -> int:
    if not drafts:
        return 0
    with LANCEDB_WRITE_LOCK:
        table = open_chunks_table(lancedb_dir) if lancedb_dir else open_chunks_table()
        rows = [d.__dict__ for d in drafts]
        step = max(1, int(batch_size))
        for start in range(0, len(rows), step):
            _upsert_rows_unlocked(table, rows[start:start + step])
        return len(rows)


def replace_chunks_for_files(
    replacements: dict[int, list[ChunkDraft]],
    lancedb_dir: Path | None = None,
    *,
    batch_size: int = 1000,
) -> dict[str, int]:
    """Upsert new chunks first, then delete chunks that are stale for each file."""
    normalized = {int(file_id): list(drafts or []) for file_id, drafts in (replacements or {}).items()}
    if not normalized:
        return {"added": 0, "deleted": 0}
    added = sum(len(drafts) for drafts in normalized.values())
    deleted = 0
    with LANCEDB_WRITE_LOCK:
        table = open_chunks_table(lancedb_dir) if lancedb_dir else open_chunks_table()
        rows = [d.__dict__ for drafts in normalized.values() for d in drafts]
        step = max(1, int(batch_size))
        for start in range(0, len(rows), step):
            _upsert_rows_unlocked(table, rows[start:start + step])
        for file_id, drafts in normalized.items():
            new_ids = [str(d.chunk_id) for d in drafts if str(getattr(d, "chunk_id", "") or "")]
            if new_ids:
                predicate = f"file_id = {file_id} AND chunk_id NOT IN ({_quoted_sql_values(new_ids)})"
            else:
                predicate = f"file_id = {file_id}"
            try:
                deleted += int(table.count_rows(filter=predicate))
            except Exception:
                pass
            table.delete(predicate)
    return {"added": added, "deleted": deleted}


def replace_chunks_for_file(file_id: int, drafts: list[ChunkDraft], lancedb_dir: Path | None = None) -> dict[str, int]:
    return replace_chunks_for_files({int(file_id): list(drafts or [])}, lancedb_dir)


class ChunkWriteBatcher:
    """Collects chunk replacements for a multi-file ingestion batch."""

    def __init__(self, lancedb_dir: Path | None = None, *, max_files: int = 64, max_drafts: int = 2000, max_seconds: float = 2.0, embedder: Any = None):
        self.lancedb_dir = lancedb_dir
        self.max_files = max(1, int(max_files))
        self.max_drafts = max(1, int(max_drafts))
        self.max_seconds = max(0.1, float(max_seconds))
        self.embedder = embedder
        self._replacements: dict[int, list[ChunkDraft]] = {}
        self._files = 0
        self._started_at = time.monotonic()
        self._lock = threading.Lock()

    def pending_file_ids(self) -> list[int]:
        with self._lock:
            return sorted(self._replacements)

    def stage_delete(self, file_id: int) -> None:
        with self._lock:
            self._replacements.setdefault(int(file_id), [])

    def stage_drafts(self, drafts: list[ChunkDraft]) -> None:
        with self._lock:
            self._files += 1
            for draft in drafts:
                self._replacements.setdefault(int(draft.file_id), []).append(draft)

    def _draft_count_locked(self) -> int:
        return sum(len(drafts) for drafts in self._replacements.values())

    def should_flush(self) -> bool:
        with self._lock:
            if self._files >= self.max_files or self._draft_count_locked() >= self.max_drafts:
                return True
            return (time.monotonic() - self._started_at) >= self.max_seconds

    def flush(self) -> dict[str, int]:
        with self._lock:
            if not self._replacements:
                self._files = 0
                self._started_at = time.monotonic()
                return {"deleted": 0, "added": 0}
            replacements = {file_id: list(drafts) for file_id, drafts in self._replacements.items()}
            all_drafts = [draft for drafts in replacements.values() for draft in drafts]
            missing = [draft for draft in all_drafts if not draft.vector]
            if missing:
                if self.embedder is None:
                    from backend.ingestion.embeddings import resolve_embedder

                    self.embedder = resolve_embedder()
                vectors = self.embedder.embed_texts([_embedding_text_for_draft(draft) for draft in missing])
                for draft, vector in zip(missing, vectors):
                    draft.vector = vector
            result = replace_chunks_for_files(replacements, self.lancedb_dir)
            self._replacements = {}
            self._files = 0
            self._started_at = time.monotonic()
            return result


def _path_within(path: str, prefix: str) -> bool:
    import os
    try:
        p = Path(sys_prefix_strip(str(path)))
        r = Path(sys_prefix_strip(str(prefix)))
        try:
            p = p.resolve()
        except Exception:
            p = p.absolute()
        try:
            r = r.resolve()
        except Exception:
            r = r.absolute()
        ps = os.path.normcase(str(p))
        rs = os.path.normcase(str(r)).rstrip("\\/")
        return ps == rs or ps.startswith(rs + os.sep)
    except Exception:
        return False


def sys_prefix_strip(path: str) -> str:
    if path.startswith("\\\\?\\"):
        return path[4:]
    return path


def _delete_chunks_for_files_unlocked(
    file_ids: list[int],
    lancedb_dir: Path | None = None,
    *,
    file_path_prefix: str | None = None,
) -> int:
    ids = {int(fid) for fid in (file_ids or [])}
    if not ids and not file_path_prefix:
        return 0
    db = connect_lancedb(lancedb_dir) if lancedb_dir else connect_lancedb()
    try:
        if "chunks" not in db.table_names():
            return 0
        table = db.open_table("chunks")
    except Exception:
        return 0
    if ids and not file_path_prefix:
        predicate = " OR ".join(f"file_id = {fid}" for fid in sorted(ids))
        try:
            removed = int(table.count_rows(filter=predicate))
            if removed == 0:
                return 0
            try:
                table.delete(predicate)
                return removed
            except Exception:
                pass
        except Exception:
            pass
    try:
        df = table_to_pandas(table)
    except Exception:
        # empty/missing readable table; nothing to delete
        return 0
    if df.empty:
        return 0
    mask = None
    if "file_id" in df.columns and ids:
        mask = df["file_id"].isin(ids)
    if file_path_prefix and "file_path" in df.columns:
        path_mask = df["file_path"].map(lambda value: _path_within(str(value), str(file_path_prefix)))
        mask = path_mask if mask is None else (mask | path_mask)
    if mask is None:
        return 0
    removed = int(mask.sum())
    if removed == 0:
        return 0
    keep = df[~mask].copy()
    # Rebuild table to guarantee deletion across LanceDB versions.
    db.drop_table("chunks")
    from backend.storage.lancedb_store import ChunkRecord, ensure_chunks_indexes
    if keep.empty:
        table = db.create_table("chunks", schema=ChunkRecord)
    else:
        keep_records = keep.to_dict(orient="records")
        table = db.create_table("chunks", data=keep_records, mode="overwrite")
    try:
        ensure_chunks_indexes(table)
    except Exception:
        pass
    return removed


def delete_chunks_for_files(
    file_ids: list[int],
    lancedb_dir: Path | None = None,
    *,
    file_path_prefix: str | None = None,
) -> int:
    with LANCEDB_WRITE_LOCK:
        return _delete_chunks_for_files_unlocked(file_ids, lancedb_dir, file_path_prefix=file_path_prefix)


def delete_chunks_for_file(file_id: int, lancedb_dir: Path | None = None) -> None:
    delete_chunks_for_files([int(file_id)], lancedb_dir)
