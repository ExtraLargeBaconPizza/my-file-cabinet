from __future__ import annotations

import calendar
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.config import BIN_DIR, MODELS_DIR
from backend.ingestion.embeddings import resolve_embedder
from backend.ingestion.indexer import LocalEmbedder
from backend.rag.prompts import DomainPreset
from backend.storage.lancedb_store import open_chunks_table
from backend.storage.sqlite_store import get_connection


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


class LocalReranker:
    def score(self, query: str, texts: list[str]) -> list[float]:
        q = _tokenize(query)
        scores = []
        for t in texts:
            toks = _tokenize(t)
            if not q or not toks:
                scores.append(0.0)
                continue
            overlap = len(q & toks) / max(1, len(q))
            phrase_bonus = 0.1 if any(w in t.lower() for w in list(q)[:3]) else 0.0
            scores.append(min(1.0, overlap + phrase_bonus))
        return scores


class CrossEncoderReranker:
    def __init__(self, *, model_name: str = "bge-reranker-v2-m3", model_path: Path | None = None, fallback: LocalReranker | None = None):
        self.model_name = model_name
        self.model_path = Path(model_path) if model_path else None
        self.fallback = fallback or LocalReranker()
        self._model = None
        self._attempted = False
        self.backend = "fallback"
        self._load_model()

    def _resolve_model_path(self) -> Path | None:
        if self.model_path is not None:
            return self.model_path
        env_path = os.environ.get("FILECABINET_RERANKER_MODEL") or os.environ.get("BRIEFCASE_RERANKER_MODEL")
        if env_path:
            return Path(env_path)
        for base in (MODELS_DIR, BIN_DIR):
            candidates = [base / self.model_name, base / f"{self.model_name}.onnx", base / f"{self.model_name}.gguf"]
            for candidate in candidates:
                if candidate.exists():
                    return candidate
        return None

    def _load_model(self) -> None:
        if self._attempted:
            return
        self._attempted = True
        path = self._resolve_model_path()
        if path is None or not path.exists():
            return
        try:
            from sentence_transformers import CrossEncoder  # type: ignore

            self._model = CrossEncoder(str(path))
            self.backend = "cross_encoder"
        except Exception:
            self._model = None
            self.backend = "fallback"

    def score(self, query: str, texts: list[str]) -> list[float]:
        if self._model is not None and texts:
            try:
                raw_scores = self._model.predict([(query, text) for text in texts])
                scores: list[float] = []
                for value in raw_scores:
                    try:
                        logit = float(value)
                        scores.append(1.0 / (1.0 + math.exp(-logit)))
                    except Exception:
                        scores.append(0.0)
                return scores
            except Exception:
                self._model = None
                self.backend = "fallback"
        return self.fallback.score(query, texts)


class HybridRetriever:
    def __init__(self, *, lancedb_dir: Path | None = None, sqlite_path: Path | None = None, embedder: LocalEmbedder | None = None, reranker: Any = None):
        self.lancedb_dir = lancedb_dir
        self.sqlite_path = sqlite_path
        self.embedder = embedder or resolve_embedder()
        self.reranker = reranker or CrossEncoderReranker()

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
        start, end = parse_date_range(filters.get("date_range"))
        eff = str(row.get("effective_date") or "")
        if start and eff and eff < start:
            return False
        if end and eff and eff > end:
            return False
        return True

    def _vector_search(self, query: str, limit: int) -> list[dict[str, Any]]:
        table = open_chunks_table(self.lancedb_dir) if self.lancedb_dir else open_chunks_table()
        qvec = self.embedder.embed_texts([query])[0]
        try:
            rows = table.search(qvec).limit(limit).to_list()
            return rows
        except Exception:
            # Fallback: manual cosine over all rows (small local datasets/tests)
            try:
                df = table.to_pandas()
                rows = df.to_dict(orient="records")
            except Exception:
                return []
            def cos(a,b):
                return sum(x*y for x,y in zip(a,b))
            scored = []
            for r in rows:
                v = r.get("vector") or []
                if isinstance(v, list) and len(v) == len(qvec):
                    r["_distance"] = 1 - cos(qvec, v)
                    scored.append(r)
            scored.sort(key=lambda x: x.get("_distance", 999))
            return scored[:limit]

    def _fts_search(self, query: str, limit: int) -> list[dict[str, Any]]:
        table = open_chunks_table(self.lancedb_dir) if self.lancedb_dir else open_chunks_table()
        try:
            rows = table.search(query, query_type="fts").limit(limit).to_list()
            return rows
        except Exception:
            # fallback lexical scoring
            try:
                df = table.to_pandas()
                rows = df.to_dict(orient="records")
            except Exception:
                return []
            q = _tokenize(query)
            scored = []
            for r in rows:
                toks = _tokenize(str(r.get("text", "")))
                overlap = len(q & toks)
                if overlap > 0:
                    r["_bm25"] = float(overlap)
                    scored.append(r)
            scored.sort(key=lambda x: x.get("_bm25", 0), reverse=True)
            return scored[:limit]

    def retrieve(self, query: str, *, filters: dict[str, Any] | None = None, preset: DomainPreset | None = None, top_k: int = 8, candidate_k: int = 35) -> dict[str, Any]:
        filters = filters or {}
        preset_weights = (preset.vector_weight, preset.bm25_weight) if preset else (0.5, 0.5)
        v_rows = self._vector_search(query, candidate_k)
        b_rows = self._fts_search(query, candidate_k)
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
        for cid, entry in fused.items():
            if cid in boosts:
                entry["score"] += boosts[cid]
                entry["entity_boost"] = boosts[cid]

        candidates = list(fused.values())
        candidates.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        candidates = candidates[:candidate_k]
        if not candidates:
            return {"chunks": [], "refused": True, "reason": "no_candidates"}

        # rerank (include file path so underscore-separated names like oak_slab.json match)
        texts = [f"{c.get('file_path', '')}\n{c.get('text', '')}" for c in candidates]
        rerank_scores = self.reranker.score(query, texts)
        for c, s in zip(candidates, rerank_scores):
            c["rerank_score"] = float(s)
        candidates.sort(key=lambda x: (x.get("rerank_score", 0.0), x.get("score", 0.0)), reverse=True)
        top = candidates[:top_k]
        threshold = preset.refusal_threshold if preset else 0.18
        best = top[0]["rerank_score"] if top else 0.0
        refused = best < threshold
        chunks = [RetrievedChunk(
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
        ) for r in top]
        return {"chunks": chunks, "refused": refused, "best_rerank_score": best, "threshold": threshold}
