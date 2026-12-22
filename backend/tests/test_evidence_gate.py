from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from backend.rag.evidence_gate import evaluate_evidence_gate
from backend.rag.prompts import get_domain_preset
from backend.rag.service import RAGService


def _parse_sse(chunks: list[str]) -> list[tuple[str, dict]]:
    events = []
    for chunk in chunks:
        event = "message"
        data = ""
        for line in chunk.strip().splitlines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data += line.split(":", 1)[1].strip()
        events.append((event, json.loads(data) if data else {}))
    return events


def _chunk(text: str, *, file_id: int = 1, page: int = 1, chunk_id: str = "1:0:c0"):
    return SimpleNamespace(
        chunk_id=chunk_id,
        file_id=file_id,
        file_path="C:/docs/a.txt",
        folder_tag="docs",
        file_type="txt",
        page_number=page,
        section_header="",
        effective_date="",
        entities_json="[]",
        text=text,
        bbox_json="[]",
        score=0.9,
        vector_score=0.0,
        bm25_score=0.0,
        rerank_score=0.9,
        source="hybrid",
    )


class _GateLLM:
    def __init__(self, *, sufficient: bool = False, missing: str = "requested fact absent", answer: str = ""):
        self.enabled = True
        self.sufficient = sufficient
        self.missing = missing
        self.answer = answer
        self.chat_calls = 0
        self.stream_calls = 0

    async def chat_completion(self, **kwargs):
        self.chat_calls += 1
        content = json.dumps({"sufficient": self.sufficient, "missing": self.missing})
        return SimpleNamespace(content=content, thinking="", model="fake")

    async def stream_chat(self, **kwargs):
        self.stream_calls += 1
        yield {"type": "token", "text": self.answer or "Answer [[cite:1:1:1:0:c0]]"}
        yield {"type": "done", "meta": {}}


class _FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []

    def retrieve(self, query, **kwargs):
        self.calls.append(query)
        return {"chunks": list(self.chunks), "refused": False, "best_rerank_score": 0.9, "threshold": 0.18}


class _FakeContext:
    def __init__(self):
        self.persisted = []

    async def build_prompt_messages(self, **kwargs):
        return SimpleNamespace(session_id=9, summary_updated=False, overflow_reduced=False, messages=[])

    def build_synthesis_messages(self, **kwargs):
        raise AssertionError("not used")

    def persist_turn(self, **kwargs):
        self.persisted.append(kwargs)


def test_gate_refuses_missing_identifier_without_llm():
    llm = _GateLLM(sufficient=True)
    gate = asyncio.run(evaluate_evidence_gate(
        question="What is the permit status for job number 440551485?",
        chunks=[_chunk("status=ISSUED for job 111111111")],
        llm=llm,
    ))
    assert gate.sufficient is False
    assert gate.stage == "deterministic"
    assert any("missing_identifier" in r for r in gate.reasons)
    assert llm.chat_calls == 0


def test_gate_refuses_missing_quoted_clause_term():
    gate = asyncio.run(evaluate_evidence_gate(
        question='In the contract, does it contain a clause about "Renewal Term"?',
        chunks=[_chunk("The agreement covers payment terms and termination notice.")],
        llm=_GateLLM(sufficient=True),
    ))
    assert gate.sufficient is False
    assert gate.stage == "deterministic"
    assert any("missing_quoted_term" in r for r in gate.reasons)


def test_gate_skips_llm_for_clear_grounded_fact():
    llm = _GateLLM(sufficient=False)
    gate = asyncio.run(evaluate_evidence_gate(
        question="What was revenue in 2019?",
        chunks=[_chunk("Revenue was $41.8 million in 2019.")],
        llm=llm,
    ))
    assert gate.sufficient is True
    assert gate.stage == "deterministic"
    assert llm.chat_calls == 0


def test_gate_uses_llm_sufficiency_for_unanswerable_relation():
    llm = _GateLLM(sufficient=False, missing="evidence does not reverse the region relationship")
    gate = asyncio.run(evaluate_evidence_gate(
        question="What is France a region of?",
        chunks=[_chunk("Normandy is a region in France.")],
        llm=llm,
        use_llm=True,
    ))
    assert gate.stage == "llm"
    assert gate.sufficient is False
    assert llm.chat_calls == 1
    assert "llm_missing" in " ".join(gate.reasons)


def test_service_gate_refusal_skips_generation_and_persists_refusal():
    llm = _GateLLM(sufficient=False, missing="no answer support")
    svc = RAGService(llm=llm)
    svc.retriever = _FakeRetriever([_chunk("status ISSUED for job 111111111")])
    svc.context_manager = _FakeContext()

    async def run():
        return [ev async for ev in svc._stream_direct_lookup(
            "What is the permit status for job number 440551485?",
            get_domain_preset("general_business"),
            {},
            session_id=None,
        )]

    events = _parse_sse(asyncio.run(run()))
    gate_event = next(data for name, data in events if name == "evidence_gate")
    done = next(data for name, data in events if name == "done")
    token = next(data for name, data in events if name == "token")
    assert gate_event["decision"] == "refuse"
    assert done["refused"] is True
    assert done["evidence_gate"]["decision"] == "refuse"
    assert "couldn't find reliable information" in token["text"]
    assert llm.stream_calls == 0
    assert len(svc.context_manager.persisted) == 1
    assert svc.context_manager.persisted[0]["citations"] == []
