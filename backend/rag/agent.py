from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from backend.rag.llm_client import LlamaCppClient
from backend.rag.retriever import HybridRetriever


def _extract_json_array(text: str) -> list[str]:
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return [str(x) for x in obj if str(x).strip()]
        if isinstance(obj, dict) and isinstance(obj.get("subqueries"), list):
            return [str(x) for x in obj["subqueries"] if str(x).strip()]
    except Exception:
        pass
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                return [str(x) for x in arr if str(x).strip()]
        except Exception:
            return []
    return []


def _dedupe_citations(chunks: list[Any]) -> list[dict[str, Any]]:
    seen = set()
    out = []
    for c in chunks:
        key = (getattr(c, "file_id", None), getattr(c, "page_number", None), getattr(c, "chunk_id", None))
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "file_id": c.file_id,
            "page_number": c.page_number,
            "chunk_id": c.chunk_id,
            "file_path": c.file_path,
            "section_header": c.section_header,
            "chunk_text": getattr(c, "text", ""),
            "bbox_json": getattr(c, "bbox_json", "[]"),
        })
    return out


class AgenticMultihop:
    def __init__(self, retriever: HybridRetriever, llm_client: LlamaCppClient):
        self.retriever = retriever
        self.llm = llm_client

    async def decompose(self, query: str) -> list[str]:
        prompt = (
            "Decompose the question into 2-4 targeted sub-queries for document retrieval. "
            "Return JSON array only.\n"
            f"Question: {query}"
        )
        resp = await self.llm.chat_completion(
            messages=[{"role": "system", "content": "Return JSON array of subqueries only."}, {"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=180,
            enable_thinking=False,
        )
        subs = _extract_json_array(resp.content)
        subs = [s.strip() for s in subs if s.strip()]
        if not subs:
            subs = [query]
        # ensure original query included for recall
        if query not in subs:
            subs.insert(0, query)
        return subs[:4]

    async def search_subqueries(self, subqueries: list[str], *, filters: dict[str, Any], preset) -> list[Any]:
        async def one(q: str):
            return await asyncio.to_thread(self.retriever.retrieve, q, filters=filters, preset=preset, top_k=5, candidate_k=25)
        results = await asyncio.gather(*[one(q) for q in subqueries])
        chunks = []
        for r in results:
            chunks.extend(r.get("chunks", []))
        # dedupe by chunk_id keep best score
        best = {}
        for c in chunks:
            prev = best.get(c.chunk_id)
            if prev is None or c.rerank_score > prev.rerank_score:
                best[c.chunk_id] = c
        merged = list(best.values())
        merged.sort(key=lambda x: (x.rerank_score, x.score), reverse=True)
        return merged[:8]

    async def missing_evidence_followups(self, query: str, chunks: list[Any]) -> list[str]:
        context = "\n\n".join([f"[{c.chunk_id}] {c.file_path} p.{c.page_number}\n{c.text[:700]}" for c in chunks[:6]])
        prompt = (
            "Given the question and evidence, list missing referenced documents/IDs to search next (e.g. Addendum B, Invoice 402). "
            "Return JSON array of up to 2 follow-up search queries. If none, return [].\n"
            f"Question: {query}\nEvidence:\n{context}"
        )
        resp = await self.llm.chat_completion(
            messages=[{"role": "system", "content": "Return JSON array only."}, {"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=120,
            enable_thinking=False,
        )
        return _extract_json_array(resp.content)[:2]

    async def synthesize(self, query: str, chunks: list[Any], *, preset, temperature: float | None = None) -> dict[str, Any]:
        from backend.rag.prompts import build_system_prompt
        context = "\n\n".join([
            f"SOURCE chunk_id={c.chunk_id} file_id={c.file_id} page={c.page_number} path={c.file_path}\n{c.text}"
            for c in chunks[:8]
        ])
        sys = build_system_prompt(preset)
        user = (
            f"Question: {query}\n\n"
            f"Evidence:\n{context}\n\n"
            "Answer using only evidence. Include inline citations in format [[cite:FILE_ID:PAGE:CHUNK_ID]]."
        )
        resp = await self.llm.chat_completion(
            messages=[{"role": "system", "content": sys}, {"role": "user", "content": user}],
            temperature=preset.temperature if temperature is None else temperature,
            max_tokens=900,
            enable_thinking=True,
        )
        return {"answer": resp.content, "thinking": resp.thinking, "citations": _dedupe_citations(chunks[:8])}

    async def run(self, query: str, *, filters: dict[str, Any], preset, seed_subqueries: list[str] | None = None) -> dict[str, Any]:
        hops = 0
        subqueries = list(seed_subqueries) if seed_subqueries else await self.decompose(query)
        if not subqueries:
            subqueries = [query]
        all_chunks: list[Any] = []
        seen_chunk_ids = set()
        followups: list[str] = []
        # Hop 1: parallel subquery searches
        hops += 1
        first = await self.search_subqueries(subqueries, filters=filters, preset=preset)
        for c in first:
            if c.chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(c.chunk_id); all_chunks.append(c)
        # Hop 2: targeted follow-ups if needed
        if hops < 3:
            followups = await self.missing_evidence_followups(query, all_chunks)
            if followups:
                hops += 1
                more = await self.search_subqueries(followups[:2], filters=filters, preset=preset)
                for c in more:
                    if c.chunk_id not in seen_chunk_ids:
                        seen_chunk_ids.add(c.chunk_id); all_chunks.append(c)
        # Hop 3 (optional): one more targeted pass if still obviously missing and we found nothing new
        if hops < 3 and not all_chunks:
            hops += 1
            retry = await self.search_subqueries([query], filters=filters, preset=preset)
            for c in retry:
                if c.chunk_id not in seen_chunk_ids:
                    seen_chunk_ids.add(c.chunk_id); all_chunks.append(c)

        all_chunks.sort(key=lambda x: (x.rerank_score, x.score), reverse=True)
        top = all_chunks[:8]
        return {
            "hops": hops,
            "subqueries": subqueries,
            "followups": followups,
            "chunks": top,
            "citations": _dedupe_citations(top),
        }
