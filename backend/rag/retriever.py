from __future__ import annotations

import calendar
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.config import BIN_DIR, MODELS_DIR
from backend.ingestion.embeddings import resolve_embedder
from backend.ingestion.indexer import LocalEmbedder
from backend.rag.llama_reranker import load_llama_reranker
from backend.rag.onnx_reranker import any_mostly_non_latin, load_onnx_cross_encoder
from backend.rag.prompts import DomainPreset
from backend.storage.lancedb_store import open_chunks_table, table_to_pandas
from backend.storage.sqlite_store import get_connection


_CHUNK_METADATA_COLUMNS = [
    "chunk_id", "file_id", "file_path", "folder_tag", "file_type", "page_number",
    "bbox_json", "section_header", "effective_date", "entities_json", "text",
]


@dataclass
class RetrievedChunk:
    chunk_id: str
    file_id: int
    file_path: str
    folder_tag: str
    file_type: str
    page_number: int
    section_header: str
    effective_date: str
    entities_json: str
    text: str
    bbox_json: str = "[]"
    score: float = 0.0
    vector_score: float = 0.0
    bm25_score: float = 0.0
    rerank_score: float = 0.0
    source: str = "hybrid"


def _rrf(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)


def _dedupe_candidate_texts(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for candidate in candidates:
        key = re.sub(r"\s+", " ", str(candidate.get("text") or "")).strip().casefold()
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        unique.append(candidate)
    return unique


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def parse_date_range(value: Any) -> tuple[str | None, str | None]:
    if not value:
        return None, None
    if isinstance(value, dict):
        start = value.get("start") or value.get("from") or value.get("start_date")
        end = value.get("end") or value.get("to") or value.get("end_date")
        return (str(start) if start else None), (str(end) if end else None)
    if isinstance(value, (list, tuple)):
        start = value[0] if len(value) > 0 else None
        end = value[1] if len(value) > 1 else None
        return (str(start) if start else None), (str(end) if end else None)
    if not isinstance(value, str):
        return None, None
    text = value.strip()
    dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text)
    if dates:
        return dates[0], dates[1] if len(dates) > 1 else dates[0]
    months = re.findall(r"\b(\d{4})-(\d{2})\b", text)
    if months:
        def _month_bounds(ym: tuple[str, str], end: bool) -> str:
            year, month = int(ym[0]), int(ym[1])
            month = min(max(month, 1), 12)
            day = calendar.monthrange(year, month)[1] if end else 1
            return f"{year:04d}-{month:02d}-{day:02d}"
        start = _month_bounds(months[0], end=False)
        end = _month_bounds(months[1] if len(months) > 1 else months[0], end=True)
        return start, end
    years = re.findall(r"\b((?:19|20)\d{2})\b", text)
    if years:
        start_year = years[0]
        end_year = years[1] if len(years) > 1 else years[0]
        return f"{start_year}-01-01", f"{end_year}-12-31"
    return None, None


_RERANK_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on", "for",
    "from", "by", "with", "and", "or", "what", "which", "who", "when", "where", "why",
    "how", "did", "does", "do", "at", "as", "it", "its", "that", "this", "has", "have",
    "had", "will", "would", "should", "can", "could", "about", "there", "their",
}


class LocalReranker:
    def score(self, query: str, texts: list[str]) -> list[float]:
        ql = query.lower()
        q_all = set(re.findall(r"[a-z0-9]+", ql))
        q_content = {t for t in q_all if t not in _RERANK_STOPWORDS}
        identifiers = {t for t in q_all if any(c.isdigit() for c in t)}
        id_phrases = {m.group(0).lower() for m in re.finditer(r"\b[A-Z]{2,}[A-Z0-9-]*\d[A-Z0-9-]*\b", query)}
        id_phrases.update(m.group(0).lower() for m in re.finditer(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", query))
        id_phrases.update(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", ql))
        filenames = {
            Path(m.group(0)).name.lower()
            for m in re.finditer(
                r"\b[\w.-]+\.(?:pdf|docx?|xlsx?|csv|tsv|jsonl?|ndjson|txt|md|eml|msg|pptx?)\b",
                query,
                re.IGNORECASE,
            )
        }
        quoted = [p for p in re.findall(r'"([^"]+)"', query) + re.findall(r"'([^']+)'", query) if len(p.strip()) > 2]
        long_numbers = re.findall(r"\b\d[\d-]{3,}\b", ql)
        scores: list[float] = []
        for t in texts:
            tl = t.lower()
            toks = _tokenize(t)
            if not q_all or not toks:
                scores.append(0.0)
                continue
            overlap = len(q_content & toks) / max(1, len(q_content)) if q_content else 0.0
            id_bonus = sum(0.35 for ident in identifiers if ident in toks)
            exact_id_bonus = sum(0.25 for phrase in id_phrases if phrase and phrase in tl)
            filename_bonus = sum(0.5 for name in filenames if name and name in tl)
            quote_bonus = 0.35 if any(phrase.strip().lower() in tl for phrase in quoted) else 0.0
            number_bonus = 0.15 if any(n in tl for n in long_numbers) else 0.0
            scores.append(min(1.0, overlap + id_bonus + exact_id_bonus + filename_bonus + quote_bonus + number_bonus))
        return scores


_QUOTED_PHRASE_RE = re.compile(
    r'"([^"\n]{3,200})"'
    r"|\u201c([^\u201d\n]{3,200})\u201d"
    r"|(?<![A-Za-z0-9])'([^'\n]{3,200})'(?![A-Za-z0-9])"
)
_SPACE_RE = re.compile(r"\s+")
QUOTED_PHRASE_FLOOR = 0.8


def quoted_phrases(query: str) -> list[str]:
    phrases: list[str] = []
    for groups in _QUOTED_PHRASE_RE.findall(str(query or "")):
        raw = (groups[0] or groups[1] or groups[2] or "").strip()
        phrase = _SPACE_RE.sub(" ", raw).lower().strip(" .,;:!?")
        if len(phrase) >= 3 and phrase not in phrases:
            phrases.append(phrase)
    return phrases[:8]


_QUOTED_LABEL_RE = re.compile(
    r"(?im)^\s*(?:subject|title|document|case|matter|file|filename|name)\s*[:#-]\s*(.{0,300})$"
)


def _row_head_text(row: dict[str, Any]) -> str:
    parts = [str(row.get("file_path") or ""), str(row.get("section_header") or "")]
    text = str(row.get("text") or "")
    for match in _QUOTED_LABEL_RE.finditer(text[:4000]):
        parts.append(match.group(1))
    stripped = text.strip()
    if stripped:
        first_line = stripped.splitlines()[0]
        if len(first_line) <= 200:
            parts.append(first_line)
    return _SPACE_RE.sub(" ", " ".join(parts).lower())


def _apply_quoted_phrase_boost(query: str, rows: list[dict[str, Any]]) -> None:
    """Lift chunks whose heading names a phrase the question quoted verbatim.

    A cross-encoder scores meaning, so a chunk that is mostly a list of email
    addresses under a quoted subject line can score near zero even though it is
    the exact document asked for. Only headings and labels count, so a related
    document that merely mentions the phrase in its body is not lifted.
    """
    phrases = quoted_phrases(query)
    if not phrases:
        return
    for row in rows:
        if float(row.get("rerank_score", 0.0) or 0.0) >= QUOTED_PHRASE_FLOOR:
            continue
        head = _row_head_text(row)
        if any(phrase in head for phrase in phrases):
            row["rerank_score"] = QUOTED_PHRASE_FLOOR


_SPEAKER_QUERY_RE = re.compile(
    r"\b(?i:what|how)\s+(?i:did|does|do|was|were|is|are)\s+"
    r"([A-Z][A-Za-z.'\u2019\-]+(?:\s+[A-Z][A-Za-z.'\u2019\-]+){0,3})"
    r"|\b(?i:according to)\s+([A-Z][A-Za-z.'\u2019\-]+(?:\s+[A-Z][A-Za-z.'\u2019\-]+){0,3})"
)


def queried_speaker(query: str) -> str:
    match = _SPEAKER_QUERY_RE.search(str(query or ""))
    if not match:
        return ""
    name = (match.group(1) or match.group(2) or "").strip()
    if name.lower() in {"the", "this", "that", "they", "it"}:
        return ""
    return name


def _apply_speaker_topic_boost(query: str, rows: list[dict[str, Any]]) -> None:
    speaker = queried_speaker(query)
    if not speaker or not rows:
        return
    speaker_lower = speaker.lower()
    speaker_tokens = _tokenize(speaker_lower)
    query_tokens = {token for token in _tokenize(query) if token not in _RERANK_STOPWORDS} - speaker_tokens
    if not query_tokens:
        return
    for row in rows:
        text = str(row.get("text") or "")
        if not text:
            continue
        lowered = text.lower()
        if not re.search(rf"(?im)^\s*{re.escape(speaker_lower)}\s*:", lowered) and not re.search(
            rf"(?i){re.escape(speaker_lower)}\s*:", lowered[:500]
        ):
            continue
        if not (query_tokens & _tokenize(lowered)):
            continue
        row["rerank_score"] = min(1.0, float(row.get("rerank_score", 0.0) or 0.0) + 0.08)


def _sibling_tokenizer(model_path: Path) -> Path | None:
    for candidate in (model_path.with_name(f"{model_path.stem}-tokenizer.json"), model_path.parent / "tokenizer.json"):
        if candidate.is_file():
            return candidate
    return None


def _existing_file(local_path: Any, filename: str) -> Path | None:
    if local_path and Path(str(local_path)).is_file():
        return Path(str(local_path))
    if not filename:
        return None
    for base in (MODELS_DIR, BIN_DIR):
        candidate = base / filename
        if candidate.is_file():
            return candidate
    return None


class CrossEncoderReranker:
    """Rerank candidates with the cross-encoder chosen for the hardware tier.

    The engine, model and tokenizer come from the model catalog entry for the
    detected tier. Until the files are present the built-in lexical scorer is
    used, and they are checked again on each call so a model downloaded after
    launch is used without a restart.
    """

    def __init__(self, *, model_path: Path | None = None, tokenizer_path: Path | None = None, fallback: LocalReranker | None = None):
        self.fallback = fallback or LocalReranker()
        self._explicit_model_path = Path(model_path) if model_path is not None else None
        self._explicit_tokenizer_path = Path(tokenizer_path) if tokenizer_path is not None else None
        self._load_lock = threading.RLock()
        self._model: Any = None
        self._failed_path: Path | None = None
        self._runtime_failures = 0
        self.backend = "fallback"
        self.model_name: str | None = None
        self.model_path: Path | None = None
        self.max_length = 512
        self.languages: tuple[str, ...] = ()
        self.refusal_threshold: float | None = None
        self.last_error: str | None = None
        self.ensure_loaded()

    @staticmethod
    def _catalog_entry() -> dict[str, Any]:
        try:
            from backend.hardware.planner import cached_hardware_plan

            entry = (cached_hardware_plan() or {}).get("reranker")
        except Exception:
            return {}
        return entry if isinstance(entry, dict) else {}

    def _resolve(self) -> dict[str, Any] | None:
        if self._explicit_model_path is not None:
            model = self._explicit_model_path if self._explicit_model_path.is_file() else None
            tokenizer = None
            if self._explicit_tokenizer_path is not None and self._explicit_tokenizer_path.is_file():
                tokenizer = self._explicit_tokenizer_path
            elif model is not None:
                tokenizer = _sibling_tokenizer(model)
            return {"model": model, "tokenizer": tokenizer, "max_length": 512, "languages": (), "name": None, "engine": "onnx"}
        env_model = os.environ.get("FILECABINET_RERANKER_MODEL") or os.environ.get("BRIEFCASE_RERANKER_MODEL")
        if env_model:
            model = Path(env_model)
            env_tokenizer = os.environ.get("BRIEFCASE_RERANKER_TOKENIZER")
            tokenizer = Path(env_tokenizer) if env_tokenizer else _sibling_tokenizer(model)
            return {
                "model": model if model.is_file() else None,
                "tokenizer": tokenizer if tokenizer is not None and tokenizer.is_file() else None,
                "max_length": 512,
                "languages": (),
                "name": model.stem,
                "engine": "onnx",
            }
        entry = self._catalog_entry()
        filename = str(entry.get("filename") or "")
        tokenizer_filename = str(entry.get("tokenizer_filename") or "")
        if not filename:
            return None
        tokenizer = _existing_file(entry.get("tokenizer_local_path"), tokenizer_filename) if tokenizer_filename else None
        try:
            max_length = int(entry.get("max_length") or 512)
        except Exception:
            max_length = 512
        return {
            "model": _existing_file(entry.get("local_path"), filename),
            "tokenizer": tokenizer,
            "max_length": max_length,
            "threshold": entry.get("refusal_threshold"),
            "languages": tuple(str(lang) for lang in (entry.get("languages") or ())),
            "name": str(entry.get("name") or Path(filename).stem),
            "engine": str(entry.get("engine") or "onnx"),
            "score_transform": str(entry.get("score_transform") or "sigmoid"),
        }

    def ensure_loaded(self) -> bool:
        with self._load_lock:
            if self._model is not None:
                return True
            resolved = self._resolve()
            if not resolved:
                return False
            model_path = resolved.get("model")
            tokenizer_path = resolved.get("tokenizer")
            engine = str(resolved.get("engine") or "onnx")
            if model_path is None or self._failed_path == model_path:
                return False
            if engine != "llama_rerank" and tokenizer_path is None:
                return False
            max_length = int(resolved.get("max_length") or (2048 if engine == "llama_rerank" else 512))
            try:
                if engine == "llama_rerank":
                    self._model = load_llama_reranker(
                        model_path,
                        model_name=str(resolved.get("name") or ""),
                        score_transform=str(resolved.get("score_transform") or "sigmoid"),
                        n_ctx=max_length,
                    )
                else:
                    self._model = load_onnx_cross_encoder(
                        model_path,
                        tokenizer_path,
                        max_length=max_length,
                        model_name=str(resolved.get("name") or ""),
                    )
            except Exception as e:
                self._failed_path = model_path
                self.last_error = f"{type(e).__name__}: {e}"[:300]
                return False
            self.backend = "llama_rerank" if engine == "llama_rerank" else "onnx"
            self.model_path = model_path
            self.model_name = str(resolved.get("name") or model_path.stem)
            self.max_length = max_length
            self.languages = tuple(resolved.get("languages") or ())
            try:
                self.refusal_threshold = float(resolved["threshold"]) if resolved.get("threshold") is not None else None
            except (TypeError, ValueError):
                self.refusal_threshold = None
            self.last_error = None
            return True

    @property
    def english_only(self) -> bool:
        return self.languages == ("en",)

    def uses_lexical(self, query: str, texts: list[str]) -> bool:
        """Return True when a call will be scored by the lexical fallback."""
        if self._model is None:
            self.ensure_loaded()
        return self._model is None or (self.english_only and any_mostly_non_latin(query, texts))

    def _release(self, error: str) -> None:
        model = self._model
        shutdown = getattr(model, "shutdown", None)
        if callable(shutdown):
            try:
                shutdown()
            except Exception:
                pass
        self._model = None
        self.backend = "fallback"
        self.last_error = error[:300]
        self._runtime_failures += 1
        if getattr(model, "backend", "") == "llama_rerank" and self._runtime_failures <= 1:
            return
        self._failed_path = self.model_path

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        if self._model is None:
            self.ensure_loaded()
        model = self._model
        if model is not None and not self.uses_lexical(query, texts):
            try:
                scores = model.score(query, texts)
                self._runtime_failures = 0
                return scores
            except Exception as e:
                self._release(f"{type(e).__name__}: {e}")
        return self.fallback.score(query, texts)


_DEFAULT_RERANKER: CrossEncoderReranker | None = None
_DEFAULT_RERANKER_LOCK = threading.Lock()


def default_reranker() -> CrossEncoderReranker:
    """Return the process-wide reranker so its session is not rebuilt per chat request."""
    global _DEFAULT_RERANKER
    with _DEFAULT_RERANKER_LOCK:
        if _DEFAULT_RERANKER is None:
            _DEFAULT_RERANKER = CrossEncoderReranker()
        return _DEFAULT_RERANKER


def shutdown_default_reranker() -> None:
    global _DEFAULT_RERANKER
    with _DEFAULT_RERANKER_LOCK:
        active = _DEFAULT_RERANKER
        _DEFAULT_RERANKER = None
    model = getattr(active, "_model", None) if active is not None else None
    shutdown = getattr(model, "shutdown", None)
    if callable(shutdown):
        try:
            shutdown()
        except Exception:
            pass


def reranker_backend(reranker: Any) -> str:
    return str(getattr(reranker, "backend", "") or "fallback")


def refusal_threshold_for(reranker: Any, preset: DomainPreset | None, query: str, texts: list[str]) -> float:
    """Return the refusal threshold on the scale of the scorer that ranks these texts.

    Cross-encoder scores are not comparable with the lexical scorer's scores, so
    the model catalog carries its own threshold for each reranker model.
    """
    model_threshold = getattr(reranker, "refusal_threshold", None)
    lexical = reranker_backend(reranker) == "fallback"
    if not lexical and callable(getattr(reranker, "uses_lexical", None)):
        lexical = bool(reranker.uses_lexical(query, texts))
    if lexical or model_threshold is None:
        return preset.refusal_threshold if preset else 0.18
    return float(model_threshold)


def reranker_status(reranker: Any = None) -> dict[str, Any]:
    active = reranker if reranker is not None else default_reranker()
    ensure_loaded = getattr(active, "ensure_loaded", None)
    if callable(ensure_loaded):
        try:
            ensure_loaded()
        except Exception as e:
            active.last_error = f"{type(e).__name__}: {e}"[:300]
    loaded = reranker_backend(active) != "fallback"
    return {
        "backend": reranker_backend(active),
        "available": loaded,
        "degraded": not loaded,
        "warning": (
            "A search ranking model is not loaded; using the built-in keyword ranker, so results may be less precise."
            if not loaded
            else None
        ),
        "model_name": getattr(active, "model_name", None),
        "model_path": str(getattr(active, "model_path", None) or "") or None,
        "max_length": getattr(active, "max_length", None),
        "refusal_threshold": getattr(active, "refusal_threshold", None),
        "languages": list(getattr(active, "languages", ()) or ()),
        "error": getattr(active, "last_error", None),
    }


class HybridRetriever:
    def __init__(self, *, lancedb_dir: Path | None = None, sqlite_path: Path | None = None, embedder: LocalEmbedder | None = None, reranker: Any = None):
        self.lancedb_dir = lancedb_dir
        self.sqlite_path = sqlite_path
        self.embedder = embedder or resolve_embedder(role="query")
        self.reranker = reranker or default_reranker()

    def _entity_boost_ids(self, query: str) -> dict[str, float]:
        # simple heuristic: tokens that look like IDs/names; lookup in sqlite entity_links
        candidates = set(re.findall(r"\b[A-Z]{2,}[A-Z0-9-]*\d[A-Z0-9-]*\b", query))
        candidates.update(re.findall(r"\b(?:Case|Invoice|Policy|Permit|Claim|ID)\s*[#:-]?\s*[A-Z0-9-]+\b", query, re.IGNORECASE))
        candidates.update(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", query))
        if not candidates:
            return {}
        conn = get_connection(self.sqlite_path) if self.sqlite_path else get_connection()
        try:
            boosts: dict[str, float] = {}
            for term in candidates:
                rows = conn.execute(
                    "SELECT source_chunk_id FROM entity_links WHERE lower(entity_value) LIKE ? LIMIT 200",
                    (f"%{term.lower()}%",),
                ).fetchall()
                for r in rows:
                    cid = str(r["source_chunk_id"])
                    boosts[cid] = boosts.get(cid, 0.0) + 0.05
            return boosts
        finally:
            conn.close()

    def _passes_filters(self, row: dict[str, Any], filters: dict[str, Any]) -> bool:
        header = str(row.get("section_header") or "")
        if header.startswith("Table Schema:"):
            return False
        if not filters:
            return True
        ft = filters.get("file_type")
        if ft and str(row.get("file_type", "")).lower() != str(ft).lower().lstrip('.'):
            return False
        folder = filters.get("folder")
        if folder:
            ftags = str(row.get("folder_tag", "")).lower()
            fpath = str(row.get("file_path", "")).lower()
            needle = str(folder).lower()
            if needle not in ftags and needle not in fpath:
                return False
        dataset_root = filters.get("dataset_root")
        if dataset_root:
            root = str(dataset_root).replace("\\", "/").rstrip("/").lower()
            fpath = str(row.get("file_path", "")).replace("\\", "/").lower()
            if root and not (fpath == root or fpath.startswith(root + "/")):
                return False
        start, end = parse_date_range(filters.get("date_range"))
        if start or end:
            eff = str(row.get("effective_date") or "")
            if not eff:
                return False
            if start and eff < start:
                return False
            if end and eff > end:
                return False
        return True

    @staticmethod
    def _sql_literal(value: str) -> str:
        return "'" + str(value).replace("'", "''") + "'"

    def _filter_where(self, filters: dict[str, Any] | None) -> str:
        """Build a best-effort LanceDB predicate so filters run before top-k."""
        if not filters:
            return ""
        clauses: list[str] = []
        ft = filters.get("file_type")
        if ft:
            normalized = str(ft).strip().lower().lstrip(".")
            if normalized:
                clauses.append(f"file_type = {self._sql_literal(normalized)}")
        folder = filters.get("folder")
        if folder:
            needle = self._sql_literal(f"%{str(folder).strip().lower()}%")
            clauses.append(f"(lower(folder_tag) LIKE {needle} OR lower(file_path) LIKE {needle})")
        dataset_root = filters.get("dataset_root")
        if dataset_root:
            root = str(dataset_root).replace("\\", "/").rstrip("/").lower()
            if root:
                needle = self._sql_literal(f"{root}%")
                clauses.append(f"replace(lower(file_path), '\\\\', '/') LIKE {needle}")
        start, end = parse_date_range(filters.get("date_range"))
        if start or end:
            date_clauses = ["effective_date IS NOT NULL", "effective_date <> ''"]
            if start:
                date_clauses.append(f"effective_date >= {self._sql_literal(start)}")
            if end:
                date_clauses.append(f"effective_date <= {self._sql_literal(end)}")
            clauses.append("(" + " AND ".join(date_clauses) + ")")
        return " AND ".join(clauses)

    def _vector_search(self, query: str, limit: int, where: str = "") -> list[dict[str, Any]]:
        table = open_chunks_table(self.lancedb_dir) if self.lancedb_dir else open_chunks_table()
        qvec = self.embedder.embed_texts([query])[0]
        try:
            search = table.search(qvec)
            if where:
                search = search.where(where)
            rows = search.limit(limit).to_list()
            return rows
        except Exception:
            # Fallback: manual cosine over all rows (small local datasets/tests)
            try:
                df = table_to_pandas(table)
                rows = df.to_dict(orient="records")
            except Exception:
                return []

            def cos(a, b):
                dot = sum(x * y for x, y in zip(a, b))
                norm_a = sum(x * x for x in a) ** 0.5
                norm_b = sum(x * x for x in b) ** 0.5
                return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

            scored = []
            for r in rows:
                v = r.get("vector") or []
                if isinstance(v, list) and len(v) == len(qvec):
                    r["_distance"] = 1 - cos(qvec, v)
                    scored.append(r)
            scored.sort(key=lambda x: x.get("_distance", 999))
            return scored[:limit]

    def _fts_search(self, query: str, limit: int, where: str = "") -> list[dict[str, Any]]:
        table = open_chunks_table(self.lancedb_dir) if self.lancedb_dir else open_chunks_table()
        try:
            search = table.search(query, query_type="fts")
            if where:
                search = search.where(where)
            rows = search.limit(limit).to_list()
            return rows
        except Exception:
            # fallback lexical scoring over the full table, ignoring common stopwords
            try:
                df = table_to_pandas(table, columns=_CHUNK_METADATA_COLUMNS)
                rows = df.to_dict(orient="records")
            except Exception:
                return []
            q = _tokenize(query) - _RERANK_STOPWORDS
            if not q:
                q = _tokenize(query)
            scored = []
            for r in rows:
                searchable = f"{r.get('file_path', '')} {r.get('section_header', '')} {r.get('text', '')}"
                toks = _tokenize(searchable) - _RERANK_STOPWORDS
                overlap = len(q & toks)
                if overlap > 0:
                    r["_bm25"] = float(overlap)
                    scored.append(r)
            scored.sort(key=lambda x: x.get("_bm25", 0), reverse=True)
            return scored[:limit]

    @staticmethod
    def _rows_to_chunks(rows: list[dict[str, Any]]) -> list[RetrievedChunk]:
        return [RetrievedChunk(
            chunk_id=str(r.get("chunk_id")),
            file_id=int(r.get("file_id", 0) or 0),
            file_path=str(r.get("file_path", "")),
            folder_tag=str(r.get("folder_tag", "")),
            file_type=str(r.get("file_type", "")),
            page_number=int(r.get("page_number", 0) or 0),
            section_header=str(r.get("section_header", "")),
            effective_date=str(r.get("effective_date", "")),
            entities_json=str(r.get("entities_json", "[]")),
            text=str(r.get("text", "")),
            bbox_json=str(r.get("bbox_json", "[]")),
            score=float(r.get("score", 0.0)),
            vector_score=float(r.get("vector_score", 0.0)),
            bm25_score=float(r.get("bm25_score", 0.0)),
            rerank_score=float(r.get("rerank_score", 0.0)),
            source=str(r.get("source", "hybrid")),
        ) for r in rows]

    def fetch_document_rows(self, file_paths: list[str], *, limit_per_path: int = 200) -> list[dict[str, Any]]:
        table = open_chunks_table(self.lancedb_dir) if self.lancedb_dir else open_chunks_table()
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for path in file_paths:
            if not path:
                continue
            escaped = str(path).replace("'", "''")
            try:
                found = table.search().where(f"file_path = '{escaped}'").limit(limit_per_path).to_pandas().to_dict(orient="records")
            except Exception:
                found = []
            if not found:
                try:
                    needle = Path(str(path)).name.replace("'", "''")
                    found = table.search().where(f"file_path LIKE '%{needle}%'").limit(limit_per_path).to_pandas().to_dict(orient="records")
                except Exception:
                    found = []
            if not found:
                try:
                    needle = Path(str(path)).name.lower()
                    df = table_to_pandas(table, columns=_CHUNK_METADATA_COLUMNS)
                    found = df[df["file_path"].fillna("").str.lower().str.endswith(needle)].head(limit_per_path).to_dict(orient="records")
                except Exception:
                    found = []
            for row in found:
                cid = str(row.get("chunk_id") or "")
                if cid and cid not in seen:
                    seen.add(cid)
                    rows.append(row)
        return rows

    def retrieve_document_chunks(
        self,
        query: str,
        file_paths: list[str],
        *,
        filters: dict[str, Any] | None = None,
        preset: DomainPreset | None = None,
        top_k: int = 16,
    ) -> dict[str, Any]:
        """Retrieve and rerank all chunks of specific named documents.

        Used when a question quotes/named a contract or file so relevant
        clause chunks are not dropped because they were outside the global
        top candidate window.
        """
        filters = filters or {}
        rows = [r for r in self.fetch_document_rows(file_paths) if self._passes_filters(r, filters)]
        if not rows:
            return {"chunks": [], "refused": True, "reason": "named_document_not_found", "best_rerank_score": 0.0, "threshold": self.refusal_threshold(preset, query)}
        texts = [f"{c.get('file_path', '')}\n{c.get('text', '')}" for c in rows]
        rerank_scores = self.reranker.score(query, texts)
        for row, score in zip(rows, rerank_scores):
            row["rerank_score"] = float(score)
            row.setdefault("score", float(score))
            row["source"] = "document_scope"
        _apply_quoted_phrase_boost(query, rows)
        _apply_speaker_topic_boost(query, rows)
        rows.sort(key=lambda x: (x.get("rerank_score", 0.0), x.get("score", 0.0)), reverse=True)
        top = rows[:top_k]
        chunks = self._rows_to_chunks(top)
        best = float(top[0].get("rerank_score", 0.0)) if top else 0.0
        threshold = refusal_threshold_for(self.reranker, preset, query, texts)
        return {
            "chunks": chunks,
            "refused": False,
            "best_rerank_score": best,
            "threshold": threshold,
        }

    def refusal_threshold(self, preset: DomainPreset | None, query: str = "", texts: list[str] | None = None) -> float:
        return refusal_threshold_for(self.reranker, preset, query, texts or [])

    @staticmethod
    def _mmr_select(candidates: list[dict[str, Any]], top_k: int, *, lambda_: float = 0.85) -> list[dict[str, Any]]:
        if len(candidates) <= top_k:
            return list(candidates)
        max_rel = max((float(c.get("rerank_score", 0.0) or 0.0) for c in candidates), default=0.0) or 1.0
        remaining = list(candidates)
        selected: list[dict[str, Any]] = []
        selected_tokens: list[set[str]] = []
        while remaining and len(selected) < top_k:
            best_idx = 0
            best_value = -1e9
            for idx, cand in enumerate(remaining):
                rel = float(cand.get("rerank_score", 0.0) or 0.0) / max_rel
                if selected_tokens:
                    toks = _tokenize(str(cand.get("text", ""))[:2000])
                    similarity = max((len(toks & prev) / max(1, len(toks | prev)) for prev in selected_tokens), default=0.0)
                else:
                    similarity = 0.0
                value = lambda_ * rel - (1.0 - lambda_) * similarity
                if value > best_value:
                    best_value = value
                    best_idx = idx
            picked = remaining.pop(best_idx)
            selected.append(picked)
            selected_tokens.append(_tokenize(str(picked.get("text", ""))[:2000]))
        return selected

    @staticmethod
    def _chunk_ordinal(row: dict[str, Any]) -> int | None:
        parts = str(row.get("chunk_id") or "").split(":")
        if len(parts) >= 2 and parts[1].isdigit():
            return int(parts[1])
        return None

    def _expand_neighbors(self, top: list[dict[str, Any]], *, extra_limit: int = 4) -> list[dict[str, Any]]:
        """Append adjacent chunks for the top few files so context survives splits."""
        if not top or extra_limit <= 0:
            return top
        seed_paths: list[str] = []
        for row in top[:4]:
            path = str(row.get("file_path") or "")
            if path and path not in seed_paths:
                seed_paths.append(path)
        if not seed_paths:
            return top
        try:
            rows = self.fetch_document_rows(seed_paths, limit_per_path=500)
        except Exception:
            return top
        by_path: dict[str, dict[int, dict[str, Any]]] = {}
        for row in rows:
            ordinal = self._chunk_ordinal(row)
            if ordinal is None:
                continue
            by_path.setdefault(str(row.get("file_path") or ""), {})[ordinal] = row
        seen_ids = {str(c.get("chunk_id") or "") for c in top}
        expanded = list(top)
        added = 0
        for row in top:
            if added >= extra_limit:
                break
            ordinal = self._chunk_ordinal(row)
            if ordinal is None:
                continue
            siblings = by_path.get(str(row.get("file_path") or ""), {})
            for neighbor_ordinal in (ordinal - 1, ordinal + 1):
                if added >= extra_limit:
                    break
                neighbor = siblings.get(neighbor_ordinal)
                if not neighbor:
                    continue
                cid = str(neighbor.get("chunk_id") or "")
                if not cid or cid in seen_ids:
                    continue
                seen_ids.add(cid)
                base_score = float(row.get("rerank_score", 0.0) or 0.0)
                neighbor = {
                    **neighbor,
                    "rerank_score": base_score * (0.65 if neighbor_ordinal < ordinal else 0.6),
                    "score": float(neighbor.get("score", 0.0) or 0.0),
                    "vector_score": 0.0,
                    "bm25_score": 0.0,
                    "source": "neighbor",
                }
                expanded.append(neighbor)
                added += 1
        return expanded

    def retrieve(self, query: str, *, filters: dict[str, Any] | None = None, preset: DomainPreset | None = None, top_k: int = 8, candidate_k: int = 35, neighbor_limit: int = 2) -> dict[str, Any]:
        filters = filters or {}
        preset_weights = (preset.vector_weight, preset.bm25_weight) if preset else (0.5, 0.5)
        where = self._filter_where(filters)
        v_rows = self._vector_search(query, candidate_k, where=where)
        b_rows = self._fts_search(query, candidate_k, where=where)
        # normalize/filter and RRF fuse
        fused: dict[str, dict[str, Any]] = {}
        def add_rows(rows: list[dict[str, Any]], kind: str):
            for rank, row in enumerate(rows, start=1):
                if not self._passes_filters(row, filters):
                    continue
                cid = str(row.get("chunk_id"))
                if not cid:
                    continue
                entry = fused.setdefault(cid, {**row, "vector_score": 0.0, "bm25_score": 0.0, "score": 0.0, "source": "hybrid"})
                if kind == "vector":
                    entry["vector_score"] += _rrf(rank) * preset_weights[0]
                else:
                    entry["bm25_score"] += _rrf(rank) * preset_weights[1]
                entry["score"] = entry["vector_score"] + entry["bm25_score"]
        add_rows(v_rows, "vector")
        add_rows(b_rows, "bm25")

        boosts = self._entity_boost_ids(query)
        max_base_score = max((float(entry.get("score", 0.0) or 0.0) for entry in fused.values()), default=0.0)
        for cid, entry in fused.items():
            if cid in boosts:
                delta = max_base_score * min(0.25, 0.05 * float(boosts[cid]))
                entry["score"] = float(entry.get("score", 0.0) or 0.0) + delta
                entry["entity_boost"] = delta

        candidates = list(fused.values())
        candidates.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        candidates = _dedupe_candidate_texts(candidates)[:candidate_k]
        if not candidates:
            return {"chunks": [], "refused": True, "reason": "no_candidates"}

        # rerank with file path context so filename/identifier matches are not lost
        texts = [f"{c.get('file_path', '')}\n{c.get('text', '')}" for c in candidates]
        rerank_scores = self.reranker.score(query, texts)
        for c, s in zip(candidates, rerank_scores):
            c["rerank_score"] = float(s)
        _apply_quoted_phrase_boost(query, candidates)
        _apply_speaker_topic_boost(query, candidates)
        candidates.sort(key=lambda x: (x.get("rerank_score", 0.0), x.get("score", 0.0)), reverse=True)
        threshold = refusal_threshold_for(self.reranker, preset, query, texts)
        best = float(candidates[0]["rerank_score"]) if candidates else 0.0
        refused = best < threshold
        top = self._mmr_select(candidates, max(1, top_k))
        if not refused:
            top = self._expand_neighbors(top, extra_limit=neighbor_limit)
        chunks = self._rows_to_chunks(top)
        return {"chunks": chunks, "refused": refused, "best_rerank_score": best, "threshold": threshold, "filter_pushdown": bool(where)}
