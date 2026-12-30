from __future__ import annotations

import asyncio

from backend.rag.agent import AgenticMultihop
from backend.rag.prompts import get_domain_preset


class FakeRetriever:
    def __init__(self):
        self.calls = []
    def retrieve(self, query, *, filters=None, preset=None, top_k=8, candidate_k=35, neighbor_limit=2):
        self.calls.append(query)
        # return a chunk containing a reference only on first query to trigger followup logic
        class C:
            pass
        c = C()
        c.chunk_id = f"chunk-{len(self.calls)}"
        c.file_id = len(self.calls)
        c.file_path = f"C:/docs/file{len(self.calls)}.pdf"
        c.folder_tag = "docs"
        c.file_type = "pdf"
        c.page_number = 1
        c.section_header = "Section"
        c.effective_date = ""
        c.entities_json = "[]"
        c.bbox_json = '[{"page":1,"l":0,"t":0,"r":10,"b":10}]'
        c.text = "See Addendum B for details." if len(self.calls) == 1 else "Addendum B states the termination notice is 30 days."
        c.score = 0.9
        c.vector_score = 0.5
        c.bm25_score = 0.4
        c.rerank_score = 0.9
        c.source = "hybrid"
        return {"chunks": [c], "refused": False, "best_rerank_score": 0.9, "threshold": 0.1}


class FakeLLM:
    async def chat_completion(self, messages, **kwargs):
        prompt = messages[-1]["content"]
        class R: thinking=""; content="[]"
        if "Decompose the question" in prompt:
            R.content = '["vendor agreement termination", "addendum termination notice"]'
        elif "missing referenced documents" in prompt.lower():
            R.content = '["Addendum B termination notice"]'
        elif "Answer using only evidence" in prompt:
            R.content = "Termination is 30 days. [[cite:2:1:chunk-2]]"
        else:
            R.content = "[]"
        return R()


def test_multihop_caps_hops_and_dedupes():
    retriever = FakeRetriever()
    llm = FakeLLM()
    agent = AgenticMultihop(retriever, llm)
    preset = get_domain_preset("legal_compliance")
    res = asyncio.run(agent.run("Compare termination clauses", filters={}, preset=preset))
    assert res["hops"] <= 3
    # citations deduped
    keys = [(c["file_id"], c["page_number"], c["chunk_id"]) for c in res["citations"]]
    assert len(keys) == len(set(keys))
    assert all(c["chunk_text"] and c["bbox_json"] for c in res["citations"])
    assert len(retriever.calls) <= 6  # bounded by subqueries/followups


def test_extract_json_array_accepts_dict_query_objects():
    from backend.rag.agent import _extract_json_array

    parsed = _extract_json_array('[{"subquery": "What administrative entity owns X?"}, {"query": "Where is Y?"}]')
    assert parsed == ["What administrative entity owns X?", "Where is Y?"]


def test_bridge_followup_queries_anchor_to_entity_and_synonyms():
    from types import SimpleNamespace
    from backend.rag.agent import _bridge_followup_queries

    chunks = [
        SimpleNamespace(text="Title: Green (Steve Hillage album)\n\nGreen is the fourth studio album by Steve Hillage."),
    ]
    queries = _bridge_followup_queries("Who is the spouse of the Green performer?", chunks)
    assert queries
    assert any("Steve Hillage" in q for q in queries)
    assert any("partner" in q.lower() for q in queries)
