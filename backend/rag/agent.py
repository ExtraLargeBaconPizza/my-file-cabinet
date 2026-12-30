from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from backend.rag.llm_client import LlamaCppClient
from backend.rag.retriever import HybridRetriever


def _coerce_query_list(items: Any) -> list[str]:
    out: list[str] = []
    if not isinstance(items, list):
        return out
    for item in items:
        value = ""
        if isinstance(item, str):
            value = item
        elif isinstance(item, dict):
            for key in ("subquery", "query", "question", "text"):
                if item.get(key):
                    value = str(item.get(key))
                    break
        else:
            value = str(item)
        value = value.strip()
        if value and value not in out:
            out.append(value)
    return out


def _extract_json_array(text: str) -> list[str]:
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return _coerce_query_list(obj)
        if isinstance(obj, dict):
            for key in ("subqueries", "queries"):
                if isinstance(obj.get(key), list):
                    return _coerce_query_list(obj[key])
    except Exception:
        pass
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                return _coerce_query_list(arr)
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


_BRIDGE_RELATIONS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b((?:spouse|partner|wife|husband|child|children|mother|father|parent|sibling|grandmother|grandfather)\s+of)\b",
        r"\b((?:owner|founder|co-founder|employer|employee|manager|director|president|ceo|head|leader|manufacturer|distributor|supplier|vendor|successor|predecessor|producer|author|creator|composer|inventor|developer|publisher)\s+of)\b",
        r"\b((?:headquartered|located|based|born|raised|residing)\s+in)\b",
        r"\b((?:award|prize|title)\s+(?:won|received|given)\s+by)\b",
    )
]
_POSSESSIVE_RELATION_RE = re.compile(
    r"\b([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,3})'s\s+"
    r"(?:[a-z][\w'-]*\s+){0,2}"
    r"(spouse|partner|wife|husband|mother|father|parent|employer|employee|manager|director|president|ceo|"
    r"owner|founder|company|business|organization|successor|predecessor|supplier|vendor)\b",
    re.IGNORECASE,
)
_RELATION_SYNONYMS: dict[str, tuple[str, ...]] = {
    "spouse of": ("spouse of", "partner of", "wife of", "husband of"),
    "partner of": ("partner of", "spouse of"),
    "wife of": ("wife of", "spouse of"),
    "husband of": ("husband of", "spouse of"),
    "grandmother of": ("grandmother of", "mother of", "grandmother"),
    "grandfather of": ("grandfather of", "father of", "grandfather"),
    "grandparent of": ("grandparent of", "mother of", "father of"),
    "parent of": ("parent of", "mother of", "father of"),
    "mother of": ("mother of", "parent of"),
    "father of": ("father of", "parent of"),
    "employer of": ("employer of", "works for", "employed by", "company"),
    "headquartered in": ("headquarters", "headquartered in", "located in", "based in"),
    "located in": ("located in", "headquarters", "based in"),
    "owner of": ("owner of", "owned by", "ownership of"),
}
_INTERMEDIATE_ENTITY_RE = re.compile(r"\b([A-Z][a-zA-Z'’-]+(?:\s+[A-Z][a-zA-Z'’-]+){1,3})\b")
_ENTITY_SKIP = {
    "The", "This", "That", "These", "Those", "However", "Therefore", "According", "Based",
    "Question", "Answer", "Evidence", "Source", "Note", "Yes", "No", "Title", "From", "After",
}


def _extract_relation(query: str) -> str:
    for pattern in _BRIDGE_RELATIONS:
        m = pattern.search(query or "")
        if m:
            return re.sub(r"\s+", " ", m.group(1)).strip().lower()
    m = re.search(r"\b(?:headquartered|headquarters|based|located)\b", query or "", re.IGNORECASE)
    if m:
        return "headquartered in"
    m = _POSSESSIVE_RELATION_RE.search(query or "")
    if m:
        return f"{m.group(2).strip().lower()} of"
    return ""


def _bridge_followup_queries(query: str, chunks: list[Any]) -> list[str]:
    relation = _extract_relation(query)
    if not relation:
        return []
    query_lower = (query or "").lower()
    entities: list[str] = []
    ordered_chunks = sorted(
        chunks,
        key=lambda c: float(getattr(c, "rerank_score", 0.0) or 0.0),
        reverse=True,
    )[:8]
    for chunk in ordered_chunks:
        text = str(getattr(chunk, "text", "") or "")
        for m in _INTERMEDIATE_ENTITY_RE.finditer(text):
            phrase = m.group(1).strip()
            words = phrase.split()
            while words and words[0] in _ENTITY_SKIP:
                words = words[1:]
            if len(words) < 2:
                continue
            candidate = " ".join(words)
            low = candidate.lower()
            if low in query_lower or candidate in entities:
                continue
            # Skip title labels / generic document nouns.
            if low in {"title", "source", "question", "answer", "evidence"}:
                continue
            entities.append(candidate)
            if len(entities) >= 4:
                break
        if len(entities) >= 4:
            break
    relation_variants = list(_RELATION_SYNONYMS.get(relation, (relation,)))
    if relation not in relation_variants:
        relation_variants.insert(0, relation)
    queries: list[str] = []
    for entity in entities:
        base_rel = relation[:-3].strip() if relation.endswith(" of") else relation
        candidates = [f"{variant} {entity}".strip() for variant in relation_variants]
        if relation.endswith(" of"):
            candidates.append(f"{entity} {base_rel}".strip())
        if relation in {"located in", "headquartered in"}:
            candidates.extend([
                f"{entity} located in",
                f"where is {entity} located",
                f"{entity} headquarters location",
            ])
        for candidate in candidates:
            candidate = re.sub(r"\s+", " ", candidate)
            if candidate and candidate.lower() not in query_lower and candidate not in queries:
                queries.append(candidate)
            if len(queries) >= 6:
                break
        if len(queries) >= 6:
            break
    return queries[:4]


class AgenticMultihop:
    def __init__(self, retriever: HybridRetriever, llm_client: LlamaCppClient):
        self.retriever = retriever
        self.llm = llm_client

    async def decompose(self, query: str) -> list[str]:
        prompt = (
            "Decompose the question into 2-4 targeted sub-queries for document retrieval. "
            "Return a JSON array of plain strings only (not objects). "
            "Include one query per bridge hop; for relational questions consider alternative relationship paths.\n"
            f"Question: {query}"
        )
        resp = await self.llm.chat_completion(
            messages=[{"role": "system", "content": "Return JSON array of subqueries only."}, {"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=220,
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

    async def search_subqueries(self, subqueries: list[str], *, filters: dict[str, Any], preset, top_k: int = 6, candidate_k: int = 35) -> list[Any]:
        async def one(q: str):
            q = str(q or "").strip()
            if not q:
                return {"chunks": []}
            return await asyncio.to_thread(self.retriever.retrieve, q, filters=filters, preset=preset, top_k=top_k, candidate_k=candidate_k)
        results = await asyncio.gather(*[one(q) for q in subqueries])
        merged_by_id: dict[str, Any] = {}
        for r in results:
            for c in r.get("chunks", []):
                prev = merged_by_id.get(c.chunk_id)
                if prev is None or c.rerank_score > prev.rerank_score:
                    merged_by_id[c.chunk_id] = c
        merged = sorted(merged_by_id.values(), key=lambda x: (x.rerank_score, x.score), reverse=True)
        selected: list[Any] = []
        seen: set[str] = set()
        # Preserve the top evidence from every sub-query so bridge/branch evidence is not lost.
        for r in results:
            for c in (r.get("chunks", []) or [])[:2]:
                if c.chunk_id not in seen:
                    seen.add(c.chunk_id)
                    selected.append(c)
        for c in merged:
            if c.chunk_id not in seen:
                seen.add(c.chunk_id)
                selected.append(c)
            if len(selected) >= 12:
                break
        return selected[:12]

    async def missing_evidence_followups(self, query: str, chunks: list[Any]) -> list[str]:
        ordered_chunks = sorted(
            chunks,
            key=lambda c: float(getattr(c, "rerank_score", 0.0) or 0.0),
            reverse=True,
        )[:8]
        context = "\n\n".join([f"[{c.chunk_id}] {c.file_path} p.{c.page_number}\n{c.text[:700]}" for c in ordered_chunks])
        prompt = (
            "Given the question and evidence, list up to 2 concise follow-up retrieval queries needed to resolve "
            "missing intermediate entities or bridge facts. For example, if the evidence mentions an entity X "
            "but not the relationship asked about (such as X's role, affiliation, owner, or successor), query that relationship with X. "
            "If an intermediate entity has a well-known abbreviation or acronym, include a query using that abbreviation. "
            "Also include queries for referenced documents or identifiers that are missing. Return a JSON array only; if no further "
            "retrieval is needed, return [].\n"
            f"Question: {query}\nEvidence:\n{context}"
        )
        resp = await self.llm.chat_completion(
            messages=[{"role": "system", "content": "Return JSON array of retrieval queries only."}, {"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=150,
            enable_thinking=False,
        )
        return _extract_json_array(resp.content)[:2]

    async def synthesize(self, query: str, chunks: list[Any], *, preset, temperature: float | None = None) -> dict[str, Any]:
        from backend.rag.prompts import build_system_prompt
        context = "\n\n".join([
            f"SOURCE chunk_id={c.chunk_id} file_id={c.file_id} page={c.page_number} path={c.file_path}\n{c.text}"
            for c in chunks[:12]
        ])
        sys = build_system_prompt(preset)
        user = (
            f"Question: {query}\n\n"
            f"Evidence:\n{context}\n\n"
            "Answer using only evidence. Include inline citations in format [[cite:FILE_ID:PAGE:CHUNK_ID]]; copy the exact chunk_id from SOURCE headers (it may contain colons)."
        )
        resp = await self.llm.chat_completion(
            messages=[{"role": "system", "content": sys}, {"role": "user", "content": user}],
            temperature=preset.temperature if temperature is None else temperature,
            max_tokens=1600,
            enable_thinking=True,
        )
        return {"answer": resp.content, "thinking": resp.thinking, "citations": _dedupe_citations(chunks[:12])}

    async def run(self, query: str, *, filters: dict[str, Any], preset, seed_subqueries: list[str] | None = None, deep: bool = False) -> dict[str, Any]:
        hop_top_k = 8 if deep else 6
        hop_candidate_k = 60 if deep else 35
        hops = 0
        seed = [str(s).strip() for s in (seed_subqueries or []) if str(s).strip()]
        decomposed = await self.decompose(query)
        subqueries: list[str] = []
        for candidate in seed + decomposed:
            if candidate and candidate not in subqueries:
                subqueries.append(candidate)
        if query not in subqueries:
            subqueries.insert(0, query)
        # Add a generic parents query for kinship questions so both lines are searched.
        kinship_queries: list[str] = []
        if re.search(r"\b(?:grandmother|grandfather|grandparent|parent)\b", query or "", re.IGNORECASE):
            m = re.search(r"\b(?:grandmother|grandfather|grandparent|parent)\s+of\s+(.+?)[?]?$", query or "", re.IGNORECASE)
            if m:
                subject = m.group(1).strip().strip('"\'')
                if subject:
                    kinship_queries.append(f"parents of {subject}")
                    kinship_queries.append(f"mother of {subject}'s father")
        if kinship_queries:
            for kq in reversed(kinship_queries):
                if kq.lower() not in [s.lower() for s in subqueries]:
                    subqueries.insert(1, kq)
        subqueries = subqueries[:4]
        if not subqueries:
            subqueries = [query]
        all_chunks: list[Any] = []
        hop_groups: list[list[Any]] = []
        seen_chunk_ids = set()
        followups: list[str] = []
        # Hop 1: parallel subquery searches
        hops += 1
        first = await self.search_subqueries(subqueries, filters=filters, preset=preset, top_k=hop_top_k, candidate_k=hop_candidate_k)
        hop_groups.append(list(first))
        for c in first:
            if c.chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(c.chunk_id); all_chunks.append(c)
        # Hop 2: targeted follow-ups if needed
        if hops < 3:
            llm_followups = await self.missing_evidence_followups(query, all_chunks)
            deterministic_followups = _bridge_followup_queries(query, all_chunks)
            merged_followups: list[str] = []
            ordered_followups = (
                deterministic_followups[:2]
                + llm_followups[:2]
                + deterministic_followups[2:]
                + llm_followups[2:]
            )
            for candidate in ordered_followups:
                candidate = str(candidate or "").strip()
                if candidate and candidate not in merged_followups and candidate.lower() != query.strip().lower():
                    merged_followups.append(candidate)
            followups = merged_followups[:4]
            if followups:
                hops += 1
                more = await self.search_subqueries(followups[:4], filters=filters, preset=preset, top_k=hop_top_k, candidate_k=hop_candidate_k)
                hop_groups.append(list(more))
                for c in more:
                    if c.chunk_id not in seen_chunk_ids:
                        seen_chunk_ids.add(c.chunk_id); all_chunks.append(c)
        # Hop 3 (optional): one more targeted pass if still obviously missing and we found nothing new
        if hops < 3 and not all_chunks:
            hops += 1
            retry = await self.search_subqueries([query], filters=filters, preset=preset, top_k=hop_top_k, candidate_k=hop_candidate_k)
            hop_groups.append(list(retry))
            for c in retry:
                if c.chunk_id not in seen_chunk_ids:
                    seen_chunk_ids.add(c.chunk_id); all_chunks.append(c)

        all_chunks.sort(key=lambda x: (x.rerank_score, x.score), reverse=True)
        selected: list[Any] = []
        selected_ids: set[str] = set()
        for group in hop_groups:
            for chunk in group[:3]:
                if chunk.chunk_id not in selected_ids:
                    selected_ids.add(chunk.chunk_id)
                    selected.append(chunk)
        for chunk in all_chunks:
            if len(selected) >= 12:
                break
            if chunk.chunk_id not in selected_ids:
                selected_ids.add(chunk.chunk_id)
                selected.append(chunk)
        top = selected[:12]
        return {
            "hops": hops,
            "subqueries": subqueries,
            "followups": followups,
            "chunks": top,
            "citations": _dedupe_citations(top),
        }
