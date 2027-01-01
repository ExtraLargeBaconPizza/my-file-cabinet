from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from backend.rag.grounding import (
    AnswerVerifier,
    VerificationOutcome,
    VerificationResult,
    _llm_evidence_chunks,
    compute_answer_confidence,
    grounded_refusal,
    is_refusal_answer,
    trim_citations,
    verify_deterministic,
    verify_with_llm,
)
from backend.rag.prompts import get_domain_preset
from backend.rag.service import RAGService


def _chunk(chunk_id: str, text: str, *, file_id: int = 1, page: int = 1, path: str = "C:/docs/a.pdf"):
    return SimpleNamespace(
        chunk_id=chunk_id,
        file_id=file_id,
        file_path=path,
        folder_tag="docs",
        file_type="pdf",
        page_number=page,
        section_header="Section",
        effective_date="",
        entities_json="[]",
        text=text,
        bbox_json="[]",
        score=0.9,
        vector_score=0.5,
        bm25_score=0.4,
        rerank_score=0.9,
        source="hybrid",
    )


def _citation(chunk_id: str, text: str, *, file_id: int = 1, page: int = 1, path: str = "C:/docs/a.pdf"):
    return {
        "file_id": file_id,
        "file_path": path,
        "page_number": page,
        "chunk_id": chunk_id,
        "section_header": "Section",
        "snippet": text[:220],
        "chunk_text": text,
        "bbox_json": "[]",
        "score": 0.9,
    }


def _parse_sse(chunks: list[str]) -> list[tuple[str, dict]]:
    events = []
    for chunk in chunks:
        if hasattr(chunk, "to_sse"):
            chunk = chunk.to_sse()
        event = "message"
        data = ""
        for line in chunk.strip().splitlines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data += line.split(":", 1)[1].strip()
        events.append((event, json.loads(data) if data else {}))
    return events


def test_deterministic_verifier_passes_grounded_answer():
    chunks = [_chunk("c1", "Revenue was $41.8 million in 2019.")]
    res = verify_deterministic(
        "What was revenue in 2019?",
        "Revenue was $41.8 million in 2019. [[cite:1:1:c1]]",
        chunks,
    )
    assert res.verdict == "pass"
    assert res.supporting_chunk_ids == ["c1"]


def test_deterministic_verifier_fails_fabricated_number_and_date():
    chunks = [_chunk("c1", "Revenue was $41.8 million on 2019-01-15.")]
    bad_num = verify_deterministic("What was revenue?", "Revenue was $99 million.", chunks)
    assert bad_num.verdict == "fail"
    assert any("unsupported_number" in r for r in bad_num.reasons)
    bad_date = verify_deterministic("When was it reported?", "It was reported on 2020-01-15.", chunks)
    assert bad_date.verdict == "fail"
    assert any("unsupported_date" in r for r in bad_date.reasons)


def test_deterministic_verifier_accepts_varied_date_spacing_and_order():
    spaced = [_chunk("c1", "( in thousands ) | december 31 , 2017 | december 31 , 2016\nshares | 339235 | 338240")]
    res = verify_deterministic(
        "What were the amounts?",
        "On December 31, 2017 and 31 December 2016 the amounts were 339235 and 338240. [[cite:1:1:c1]]",
        spaced,
    )
    assert not any("unsupported_date" in reason for reason in res.reasons)


def test_deterministic_verifier_accepts_multi_item_totals_shown_in_answer():
    chunks = [
        _chunk(
            "c1",
            "(in millions) | 2019 | 2018 | 2017\n"
            "operating income | 300 | 200 | 100",
        )
    ]
    answer = (
        "The values are 300, 200, and 100 million; "
        "the total is 300 + 200 + 100 = 600 million. [[cite:1:1:c1]]"
    )
    res = verify_deterministic("What is the total?", answer, chunks)
    assert not any("unsupported_number" in reason for reason in res.reasons)


def test_deterministic_verifier_handles_table_scale_units_and_derived_ratios():
    chunks = [
        _chunk(
            "c1",
            "company | payments volume ( billions ) | total transactions ( billions )\n"
            "american express | 637 | 5.0",
        )
    ]
    answer = (
        "Payment volume is $637 billion and total transactions are 5.0 billion. "
        "The average payment volume per transaction is $127.4 billion. [[cite:1:1:c1]]"
    )
    res = verify_deterministic("What is the average payment volume per transaction?", answer, chunks)
    assert res.verdict == "pass", res.reasons

    bad = "Payment volume is $737 billion. [[cite:1:1:c1]]"
    bad_res = verify_deterministic("What is the payment volume?", bad, chunks)
    assert bad_res.verdict == "fail"
    assert any("unsupported_number" in r for r in bad_res.reasons)


def test_deterministic_verifier_rejects_invented_scale_without_evidence_unit_hint():
    chunks = [_chunk("c1", "The recorded value was 41.8.")]
    res = verify_deterministic("What was the recorded value?", "The recorded value was 41.8 million.", chunks)
    assert res.verdict == "fail"
    assert any("unsupported_number" in r for r in res.reasons)


def test_deterministic_verifier_accepts_simple_arithmetic_derivation():
    chunks = [_chunk("c1", "Costs were 120 and 80.")]
    res = verify_deterministic("What is the combined total?", "The combined total is 200.", chunks)
    assert res.verdict == "pass"


def test_deterministic_verifier_checks_emails_ids_and_citations():
    chunks = [_chunk("c1", "Contact jane@example.com about Policy-12345.")]
    bad_email = verify_deterministic("Who is the contact?", "Contact bob@example.com.", chunks)
    assert bad_email.verdict == "fail"
    assert any("unsupported_email" in r for r in bad_email.reasons)
    bad_cite = verify_deterministic("Who is the contact?", "Contact jane@example.com. [[cite:1:1:missing]]", chunks)
    assert bad_cite.verdict == "escalate"
    assert any("cited_chunk_not_found" in r for r in bad_cite.reasons)
    assert bad_cite.supporting_chunk_ids == ["c1"]


def test_deterministic_verifier_checks_arithmetic_constants_and_year_spans():
    chunks = [_chunk("c1", "Notional value was 36197 and fair value was 1189.")]
    answer = (
        "Percentage = (36197 / 1189) x 100 = 3044.36%. "
        "The percentage is computed by dividing and multiplying by 100. [[cite:1:1:c1]]"
    )
    res = verify_deterministic("What percent of fair value was the notional value?", answer, chunks)
    assert res.verdict == "pass", res.reasons

    span_chunks = [
        _chunk(
            "c1",
            "Operating income in 2015 was 10, in 2016 was 20, in 2017 was 30, "
            "in 2018 was 40, and in 2019 was 50.",
        )
    ]
    span_answer = "The average operating income over 5 years is 30. [[cite:1:1:c1]]"
    span_res = verify_deterministic("What is the average operating income from 2015 to 2019?", span_answer, span_chunks)
    assert span_res.verdict == "pass", span_res.reasons


def test_deterministic_verifier_escalates_missing_entity_and_polar_mismatch():
    chunks = [_chunk("c1", "Jane Smith leads the account team in Denver.")]
    entity = verify_deterministic("Who leads the account team?", "Bob Jones leads the account team.", chunks)
    assert entity.verdict == "escalate"
    assert any("entity_not_in_evidence" in r for r in entity.reasons)

    chunks2 = [_chunk("c1", "Employees receive 15 vacation days.")]
    polar = verify_deterministic("Is remote work allowed for all staff?", "Yes.", chunks2)
    assert polar.verdict == "escalate"
    assert "polar_evidence_mismatch" in polar.reasons


def test_deterministic_verifier_passes_refusal_and_flags_list_items():
    chunks = [_chunk("c1", "Approved vendors include Acme and Beta.")]
    refusal = verify_deterministic("List all approved vendors.", grounded_refusal(), chunks)
    assert refusal.verdict == "pass"
    bad_list = verify_deterministic(
        "List all approved vendors.",
        "- Acme\n- Gamma Corp\n- Delta Systems",
        chunks,
    )
    assert bad_list.verdict == "escalate"
    assert any("unsupported_list_item" in r for r in bad_list.reasons)


def test_trailing_caveat_is_not_treated_as_refusal():
    answer = (
        "The grandmother of Philippe II, Duke of Orleans, is Madame de Montespan "
        "[[cite:1:1:c1]]. If the question refers to a different Philippe, the "
        "evidence does not provide information about his grandmother."
    )
    assert is_refusal_answer(answer) is False
    chunks = [_chunk("c1", "Madame de Montespan was the grandmother of Philippe II.")]
    citations = [_citation("c1", chunks[0].text)]
    trimmed = trim_citations(answer, citations, chunks)
    assert [c["chunk_id"] for c in trimmed] == ["c1"]
    confidence = compute_answer_confidence(
        outcome=None,
        best_rerank_score=0.833,
        rerank_threshold=0.18,
        supporting_citations=len(trimmed),
        total_citations=1,
        answer=answer,
    )
    assert confidence["abstained"] is False
    assert confidence["signals"]["supporting_citations"] == 1

    # True refusals remain refusals.
    assert is_refusal_answer(grounded_refusal()) is True
    assert is_refusal_answer("I don't know.") is True
    assert is_refusal_answer("The evidence does not mention his grandmother.") is True
    assert is_refusal_answer("No such clause found.") is True


def test_polar_no_answer_and_classification_label_are_not_refusals():
    polar_answer = "No, the contract does not contain a clause about reverse engineering. [[cite:1:1:c1]]"
    polar_question = "Does the contract contain a clause about reverse engineering?"
    assert is_refusal_answer(polar_answer, question=polar_question) is False
    chunks = [_chunk("c1", "The agreement covers hosting services only.")]
    citations = [_citation("c1", chunks[0].text)]
    trimmed = trim_citations(polar_answer, citations, chunks, question=polar_question)
    assert [c["chunk_id"] for c in trimmed] == ["c1"]
    confidence = compute_answer_confidence(
        outcome=None,
        best_rerank_score=0.8,
        rerank_threshold=0.18,
        supporting_citations=1,
        total_citations=1,
        answer=polar_answer,
        question=polar_question,
    )
    assert confidence["abstained"] is False

    label_answer = (
        "NotMentioned: the document does not mention reverse engineering or that clause."
    )
    label_question = (
        "Classify the following statement as Entailment, Contradiction, or NotMentioned: "
        "the receiving party shall not reverse engineer."
    )
    assert is_refusal_answer(label_answer, question=label_question) is False


def test_identifier_and_possessive_entity_checks_do_not_false_positive():
    chunks = [_chunk("c1", "Philippe II's grandmother was Marie de' Medici.")]
    answer = "The note refers to Philippe II's grandmother, Marie de' Medici."
    res = verify_deterministic("Who was Philippe II's grandmother?", answer, chunks)
    assert res.verdict == "pass", res.reasons
    bad = "Contact Policy-12345 for details. [[cite:1:1:c1]]"
    bad_res = verify_deterministic("Who is the contact?", bad, chunks)
    assert bad_res.verdict == "fail"
    assert any("unsupported_id" in r for r in bad_res.reasons)


def test_trailing_caveat_does_not_skip_claim_verification():
    chunks = [_chunk("c1", "Revenue was $41.8 million in 2019.")]
    answer = (
        "Revenue was $99 million in 2019. [[cite:1:1:c1]] "
        "The evidence does not provide further context."
    )
    res = verify_deterministic("What was revenue in 2019?", answer, chunks)
    assert res.verdict == "fail"
    assert any("unsupported_number" in r for r in res.reasons)


def test_trim_citations_keeps_cited_supporting_and_refusal_sources():
    chunks = [
        _chunk("c1", "Revenue was $41.8 million in 2019."),
        _chunk("c2", "Revenue was $41.8 million in 2019, as reported.", file_id=2, path="C:/docs/b.pdf"),
        _chunk("c3", "Vacation days are 15.", file_id=3, path="C:/docs/c.pdf"),
    ]
    citations = [
        _citation("c1", chunks[0].text),
        _citation("c2", chunks[1].text, file_id=2, path="C:/docs/b.pdf"),
        _citation("c3", chunks[2].text, file_id=3, path="C:/docs/c.pdf"),
    ]
    answer = "Revenue was $41.8 million in 2019. [[cite:1:1:c1]]"
    trimmed = trim_citations(answer, citations, chunks)
    assert [c["chunk_id"] for c in trimmed] == ["c1", "c2"]
    assert len(trimmed) <= 4
    refusal_trimmed = trim_citations(grounded_refusal(), citations, chunks)
    assert [c["chunk_id"] for c in refusal_trimmed] == ["c1", "c2"]


def test_trim_citations_dedupes_identical_content_and_same_file_page():
    text = "Rollo and the Normans agreed to swear fealty to King Charles III of West Francia."
    chunks = [
        _chunk("c1", text, file_id=1, path="C:/docs/squad2_a.txt"),
        _chunk("c2", text, file_id=2, path="C:/docs/squad2_b.txt"),
        _chunk("c3", "A different chunk on the same page.", file_id=1, path="C:/docs/squad2_a.txt"),
        _chunk("c4", "Rollo swore fealty to King Charles III as recorded.", file_id=3, page=2, path="C:/docs/squad2_c.txt"),
    ]
    citations = [
        _citation("c1", chunks[0].text, file_id=1, path="C:/docs/squad2_a.txt"),
        _citation("c2", chunks[1].text, file_id=2, path="C:/docs/squad2_b.txt"),
        _citation("c3", chunks[2].text, file_id=1, path="C:/docs/squad2_a.txt"),
        _citation("c4", chunks[3].text, file_id=3, page=2, path="C:/docs/squad2_c.txt"),
    ]
    answer = "Rollo swore fealty to King Charles III. [[cite:1:1:c1]]"
    trimmed = trim_citations(answer, citations, chunks)
    assert [c["chunk_id"] for c in trimmed] == ["c1", "c4"]


def test_confidence_scores_and_signals():
    passed = VerificationOutcome(
        answer="Revenue was $41.8 million.",
        mode="enforce",
        stage="deterministic",
        deterministic=VerificationResult(verdict="pass"),
    )
    high = compute_answer_confidence(
        outcome=passed,
        best_rerank_score=0.9,
        rerank_threshold=0.2,
        supporting_citations=2,
        total_citations=2,
        answer="Revenue was $41.8 million.",
    )
    assert high["level"] == "high"
    assert high["score"] >= 75
    assert high["signals"]["verification"] == "pass"
    assert high["signals"]["supporting_citations"] == 2

    shadow = VerificationOutcome(
        answer="Revenue was $99 million.",
        mode="shadow",
        stage="deterministic",
        deterministic=VerificationResult(verdict="fail", reasons=["unsupported_number:99000000"]),
        escalated=True,
        reasons=["unsupported_number:99000000"],
    )
    medium = compute_answer_confidence(
        outcome=shadow,
        best_rerank_score=0.9,
        rerank_threshold=0.2,
        supporting_citations=1,
        total_citations=2,
        answer="Revenue was $99 million.",
    )
    assert medium["level"] == "medium"
    assert medium["score"] <= 70
    assert "unsupported_number:99000000" in medium["signals"]["reasons"]

    refused = compute_answer_confidence(
        outcome=None,
        best_rerank_score=0.35,
        rerank_threshold=0.2,
        supporting_citations=0,
        total_citations=0,
        answer=grounded_refusal(),
        refused=True,
    )
    assert refused["abstained"] is True
    assert refused["level"] == "low"
    assert refused["score"] <= 20

    sql = compute_answer_confidence(route="sql", sql_rows=3, supporting_citations=1, total_citations=1, answer="SQL result")
    assert sql["level"] == "medium"
    assert sql["score"] <= 70
    assert sql["signals"]["route"] == "sql"
    sql_empty = compute_answer_confidence(route="sql", sql_rows=0, supporting_citations=1, total_citations=1, answer="No matching rows")
    assert sql_empty["abstained"] is True
    assert sql_empty["level"] == "low"


class _FakeVerifyLLM:
    enabled = True

    def __init__(self, response: str = '{"verdict":"unsupported","reason":"missing"}', *, delay: float = 0.0):
        self.response = response
        self.delay = delay
        self.calls = 0
        self.messages = []

    async def chat_completion(self, *, messages, **kwargs):
        self.calls += 1
        self.messages.append(messages)
        if self.delay:
            await asyncio.sleep(self.delay)

        class R:
            content = self.response

        return R()


def test_answer_verifier_llm_only_on_failure_and_never_revises():
    chunks = [_chunk("c1", "Revenue was $41.8 million in 2019.")]
    good_llm = _FakeVerifyLLM()
    verifier = AnswerVerifier(good_llm, mode="enforce")
    outcome = asyncio.run(verifier.verify(question="What was revenue?", answer="Revenue was $41.8 million in 2019.", chunks=chunks))
    assert outcome.answer == "Revenue was $41.8 million in 2019."
    assert outcome.stage == "deterministic"
    assert good_llm.calls == 0

    bad_llm = _FakeVerifyLLM()
    verifier2 = AnswerVerifier(bad_llm, mode="enforce")
    outcome2 = asyncio.run(verifier2.verify(question="What was revenue?", answer="Revenue was $99 million.", chunks=chunks))
    assert bad_llm.calls == 1
    assert outcome2.answer == "Revenue was $99 million."
    assert outcome2.telemetry()["llm_verdict"] == "unsupported"

    corrected_llm = _FakeVerifyLLM(
        '{"verdict":"unsupported","reason":"fixed"}'
    )
    verifier3 = AnswerVerifier(corrected_llm, mode="enforce")
    outcome3 = asyncio.run(verifier3.verify(question="What was revenue?", answer="Revenue was $99 million.", chunks=chunks))
    assert outcome3.answer == "Revenue was $99 million."

    quote_only_llm = _FakeVerifyLLM(
        '{"verdict":"unsupported","reason":"format"}'
    )
    verifier4 = AnswerVerifier(quote_only_llm, mode="enforce")
    outcome4 = asyncio.run(
        verifier4.verify(question="What was revenue?", answer="Revenue was $99 million. [[cite:1:1:c1]]", chunks=chunks)
    )
    assert outcome4.answer == "Revenue was $99 million. [[cite:1:1:c1]]"


def test_answer_verifier_shadow_off_and_timeout_fallback():
    chunks = [_chunk("c1", "Revenue was $41.8 million in 2019.")]
    llm = _FakeVerifyLLM()
    shadow = AnswerVerifier(llm, mode="shadow")
    outcome = asyncio.run(shadow.verify(question="What was revenue?", answer="Revenue was $99 million.", chunks=chunks))
    assert outcome.answer == "Revenue was $99 million."
    assert outcome.escalated is True
    assert llm.calls == 0

    off = AnswerVerifier(llm, mode="off")
    off_outcome = asyncio.run(off.verify(question="What was revenue?", answer="Revenue was $99 million.", chunks=chunks))
    assert off_outcome.stage == "skipped"
    assert llm.calls == 0

    slow = _FakeVerifyLLM(delay=1.0)
    timeout_verifier = AnswerVerifier(slow, mode="enforce", llm_timeout_s=0.05)
    timeout_outcome = asyncio.run(
        timeout_verifier.verify(question="What was revenue?", answer="Revenue was $99 million.", chunks=chunks)
    )
    assert timeout_outcome.stage == "deterministic_fallback"
    assert timeout_outcome.answer == "Revenue was $99 million."


def test_verify_with_llm_parses_json():
    chunks = [_chunk("c1", "Revenue was $41.8 million in 2019.")]
    llm = _FakeVerifyLLM('{"verdict":"supported","reason":"ok"}')
    result = asyncio.run(verify_with_llm("What was revenue?", "Revenue was $41.8 million.", chunks, llm))
    assert result.verdict == "supported"
    assert not hasattr(result, "corrected_answer")


class _FakeStreamLLM:
    enabled = True

    def __init__(self, token_chunks: list[str], verification_json: str = '{"verdict":"unsupported","reason":"bad"}', *, delay: float = 0.0):
        self.token_chunks = token_chunks
        self.verification_json = verification_json
        self.delay = delay
        self.chat_calls = 0
        self.messages = []

    async def chat_completion(self, *, messages, **kwargs):
        self.chat_calls += 1
        self.messages.append(messages)
        if self.delay:
            await asyncio.sleep(self.delay)

        class R:
            content = self.verification_json

        return R()

    async def stream_chat(self, *, messages, **kwargs):
        for text in self.token_chunks:
            yield {"type": "token", "text": text}
        yield {"type": "done"}


class _FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []

    def retrieve(self, query, *, filters=None, preset=None, top_k=8, candidate_k=35, neighbor_limit=2):
        self.calls.append(query)
        return {"chunks": list(self.chunks), "refused": False, "best_rerank_score": 0.9, "threshold": 0.1}


class _FakeContextManager:
    def __init__(self):
        self.persisted = []

    async def build_prompt_messages(self, **kwargs):
        return SimpleNamespace(session_id=1, summary_updated=False, overflow_reduced=False, messages=kwargs.get("evidence_hits") and [])

    def persist_turn(self, **kwargs):
        self.persisted.append(kwargs)


def _make_service(llm, chunks, verifier):
    svc = RAGService(llm=llm, verifier=verifier)
    svc.retriever = _FakeRetriever(chunks)
    svc.context_manager = _FakeContextManager()
    svc._n_ctx = lambda: 8192
    return svc


def test_service_streams_verification_without_revision_and_persists_original_answer():
    hit = _chunk("c1", "Revenue was $41.8 million in 2019.")
    llm = _FakeStreamLLM(["Revenue was ", "$99 million in 2019. [[cite:1:1:c1]]"])
    svc = _make_service(llm, [hit], AnswerVerifier(llm, mode="enforce"))
    preset = get_domain_preset("accounting_finance")

    async def collect():
        return [chunk async for chunk in svc._stream_direct_lookup("What was revenue in 2019?", preset, {}, session_id=None)]

    events = _parse_sse(asyncio.run(collect()))
    names = [name for name, _ in events]
    assert "verification" in names
    assert "revision" not in names
    verification = next(data for name, data in events if name == "verification")
    assert verification["llm_verdict"] == "unsupported"
    confidence = next(data for name, data in events if name == "confidence")
    assert confidence["signals"]["supporting_citations"] == 1
    done = next(data for name, data in events if name == "done")
    assert [c["chunk_id"] for c in done["citations"]] == ["c1"]
    assert "$99 million" in svc.context_manager.persisted[-1]["assistant_message"]
    assert [c["chunk_id"] for c in svc.context_manager.persisted[-1]["citations"]] == ["c1"]
    assert llm.chat_calls == 1


def test_service_skips_llm_verifier_for_grounded_answer_and_trims_citations():
    hits = [
        _chunk("c1", "Revenue was $41.8 million in 2019."),
        _chunk("c2", "Vacation days are 15.", file_id=2, path="C:/docs/b.pdf"),
    ]
    llm = _FakeStreamLLM(["Revenue was ", "$41.8 million in 2019. [[cite:1:1:c1]]"])
    svc = _make_service(llm, hits, AnswerVerifier(llm, mode="enforce"))
    preset = get_domain_preset("accounting_finance")

    async def collect():
        return [chunk async for chunk in svc._stream_direct_lookup("What was revenue in 2019?", preset, {}, session_id=None)]

    events = _parse_sse(asyncio.run(collect()))
    names = [name for name, _ in events]
    retrieval = next(data for name, data in events if name == "retrieval")
    assert retrieval["refused"] is False
    assert retrieval["chunk_ids"]
    assert "verification" in names
    assert "revision" not in names
    verification = next(data for name, data in events if name == "verification")
    assert verification["verdict"] == "pass"
    confidence = next(data for name, data in events if name == "confidence")
    assert confidence["level"] in {"high", "medium"}
    assert isinstance(confidence["score"], int)
    assert confidence["signals"]["supporting_citations"] == 1
    done = next(data for name, data in events if name == "done")
    assert [c["chunk_id"] for c in done["citations"]] == ["c1"]
    assert llm.chat_calls == 0
    assert svc.context_manager.persisted[-1]["assistant_message"].startswith("Revenue was $41.8 million")


def test_service_shadow_mode_records_verification_only():
    hit = _chunk("c1", "Revenue was $41.8 million in 2019.")
    llm = _FakeStreamLLM(["Revenue was ", "$99 million in 2019. [[cite:1:1:c1]]"])
    svc = _make_service(llm, [hit], AnswerVerifier(llm, mode="shadow"))
    preset = get_domain_preset("accounting_finance")

    async def collect():
        return [chunk async for chunk in svc._stream_direct_lookup("What was revenue in 2019?", preset, {}, session_id=None)]

    events = _parse_sse(asyncio.run(collect()))
    names = [name for name, _ in events]
    assert "verification" in names
    assert "revision" not in names
    verification = next(data for name, data in events if name == "verification")
    assert verification["escalated"] is True
    assert llm.chat_calls == 0
    assert "$99 million" in svc.context_manager.persisted[-1]["assistant_message"]


def test_llm_verifier_evidence_prioritizes_cited_and_overlapping_chunks():
    distractor = _chunk("d1", "Unrelated voyage revenue discussion. " * 80, path="C:/docs/distract.txt")
    relevant = _chunk("c2", "The Duchy of Normandy began in 911 by treaty with King Charles III of West Francia.", path="C:/docs/normans.txt")
    chunks = [distractor, relevant]
    answer = "The Duchy of Normandy began in 911. [[cite:1:1:c2]]"
    selected = _llm_evidence_chunks("When was the Duchy of Normandy founded?", answer, chunks)
    assert selected[0].chunk_id == "c2"
    assert any(c.chunk_id == "c2" for c in selected)

    # Wrong-but-existing citation still sends the overlapping retrieved chunk to the verifier.
    wrong = _chunk("c1", "The Normans were famed for their martial spirit.")
    chunks2 = [wrong, relevant]
    answer2 = "The Duchy of Normandy began in 911. [[cite:1:1:c1]]"
    selected2 = _llm_evidence_chunks("When was the Duchy of Normandy founded?", answer2, chunks2)
    assert [c.chunk_id for c in selected2][:2] == ["c1", "c2"]


class _CapturingVerifyLLM:
    enabled = True

    def __init__(self, response: str):
        self.response = response
        self.messages = []

    async def chat_completion(self, *, messages, **kwargs):
        self.messages.append(messages)
        class R:
            content = self.response
        return R()


def test_answer_verifier_passes_cited_chunk_to_llm_even_after_many_hits():
    hits = [_chunk(f"d{i}", "Unrelated long text. " * 100, path=f"C:/docs/d{i}.txt") for i in range(10)]
    cited = _chunk("c1", "The Duchy of Normandy began in 911.", path="C:/docs/normans.txt")
    hits.append(cited)
    llm = _CapturingVerifyLLM('{"verdict":"supported","reason":"ok"}')
    verifier = AnswerVerifier(llm, mode="enforce")
    outcome = asyncio.run(verifier.verify(
        question="When was the Duchy of Normandy founded?",
        answer="The Duchy of Normandy began in 911 under King Charles III of West Francia. [[cite:1:1:c1]]",
        chunks=hits,
    ))
    assert outcome.answer.startswith("The Duchy of Normandy began in 911")
    assert llm.messages, "LLM verifier should have been called"
    user_prompt = llm.messages[0][-1]["content"]
    assert "The Duchy of Normandy began in 911" in user_prompt


def test_answer_verifier_soft_escalation_preserves_answer():
    chunks = [_chunk("c1", "NDA text mentions confidentiality but no reverse engineering clause.")]
    answer = "NotMentioned: the suppliers indemnify the distributor for tax liabilities."
    llm = _CapturingVerifyLLM('{"verdict":"unsupported","reason":"uncertain"}')
    verifier = AnswerVerifier(llm, mode="enforce")
    outcome = asyncio.run(verifier.verify(
        question="Classify as Entailment, Contradiction, or NotMentioned: reverse engineering.",
        answer=answer,
        chunks=chunks,
    ))
    assert outcome.answer == answer
    assert "NotMentioned" in outcome.answer
    assert outcome.answer != grounded_refusal()


def test_deterministic_verifier_checks_claim_against_its_own_citation():
    chunks = [
        _chunk("c1", "Revenue was $41.8 million in 2019."),
        _chunk("c2", "Expenses were $99 million in 2020.", file_id=2, path="C:/docs/b.pdf"),
    ]
    answer = (
        "Expenses were $99 million in 2020. [[cite:1:1:c1]] "
        "Revenue was $41.8 million in 2019. [[cite:2:1:c2]]"
    )
    res = verify_deterministic("What were revenue and expenses?", answer, chunks)
    assert res.verdict == "fail"
    assert any(r.startswith("claim_citation_mismatch:unsupported_number") for r in res.reasons)


def test_answer_verifier_does_not_replace_answer_with_llm_correction():
    chunks = [_chunk("c1", "Jane Smith leads the account team in Denver.")]
    answer = "Jane Smith leads the account team in Denver, and Bob Jones approves the budget. [[cite:1:1:c1]]"
    det = verify_deterministic("Who leads the account team?", answer, chunks)
    assert det.verdict == "escalate", det.reasons
    llm = _FakeVerifyLLM(
        '{"verdict":"unsupported","reason":"extra claim"}'
    )
    outcome = asyncio.run(
        AnswerVerifier(llm, mode="enforce").verify(question="Who leads the account team?", answer=answer, chunks=chunks)
    )
    assert outcome.answer == answer
    assert "Bob Jones" in outcome.answer
    assert outcome.answer != "Jane Smith leads the account team in Denver."


def test_answer_verifier_does_not_replace_hard_failure_even_if_llm_says_supported():
    chunks = [_chunk("c1", "Revenue was $41.8 million in 2019.")]
    llm = _FakeVerifyLLM('{"verdict":"supported","reason":"ok"}')
    answer = "Revenue was $99 million in 2019. [[cite:1:1:c1]]"
    outcome = asyncio.run(
        AnswerVerifier(llm, mode="enforce").verify(
            question="What was revenue?",
            answer=answer,
            chunks=chunks,
        )
    )
    assert outcome.answer == answer
    assert outcome.llm_verdict == "supported"


def test_empty_answer_fails_verification_without_revision():
    chunks = [_chunk("c1", "Revenue was 41.8 million.")]
    det = verify_deterministic("What was revenue?", "", chunks)
    assert det.verdict == "fail"
    assert "empty_answer" in det.reasons
    verifier = AnswerVerifier(_CapturingVerifyLLM('{"verdict":"supported"}'), mode="enforce")
    outcome = asyncio.run(verifier.verify(question="What was revenue?", answer="", chunks=chunks))
    assert outcome.answer == ""


def test_question_fidelity_keeps_general_period_check_only():
    period_chunks = [_chunk("c1", "The Normans gave their name to Normandy in the 10th and 11th centuries.")]
    period = verify_deterministic(
        "Who gave their name to Normandy in the 1000's and 1100's?",
        "The Normans gave their name to Normandy in the 10th and 11th centuries. [[cite:1:1:c1]]",
        period_chunks,
    )
    assert period.verdict == "fail"
    assert "period_mismatch" in period.reasons

    from backend.rag.grounding import _question_fidelity_failures

    modern_chunks = [_chunk("c1", "The Norman dynasty had a major impact on medieval Europe.")]
    assert _question_fidelity_failures(
        "What type of major impact did the Norman dynasty have on modern Europe?",
        "The Norman dynasty had a major political impact on medieval Europe. [[cite:1:1:c1]]",
        modern_chunks[0].text,
        "open",
    ) == []


def test_refusal_detection_handles_adverbs():
    assert is_refusal_answer("The contract does not explicitly contain a clause about notice periods.")
    assert is_refusal_answer("The document does not specifically mention that term.")
    assert is_refusal_answer("The provided documents do not contain information regarding the topic.")
    assert is_refusal_answer("The sources do not mention that requirement.")
    assert is_refusal_answer("No such clause found.")
    assert is_refusal_answer("France is not described as a region of another entity in the provided evidence.")
    assert is_refusal_answer("France is a country, and the evidence provided does not describe France as a region of another entity.")
    assert is_refusal_answer("France is not a region of another entity, and no passage states that it is.")
    assert is_refusal_answer("The documents discuss several topics, but none address the requested detail.")
    assert is_refusal_answer("Yes, the contract includes an automatic renewal clause.") is False
    assert is_refusal_answer("No, the notice period is thirty days, not sixty.") is False


def test_summarization_number_mismatch_escalates_not_hard_fails():
    chunks = [_chunk("c1", "The meeting discussed production costs around twelve point five euros.")]
    answer = "The team discussed production costs of 12.5 euros and a selling price of 25 euros."
    res = verify_deterministic("Summarize the meeting discussion about costs.", answer, chunks)
    assert res.verdict != "fail"


def test_service_does_not_retry_empty_answer():
    class EmptyLLM:
        enabled = True

        def __init__(self):
            self.calls = []

        async def stream_chat(self, *, messages, **kwargs):
            self.calls.append(kwargs)
            yield {"type": "thinking", "text": "reasoning only"}
            yield {"type": "done", "meta": {"finish_reason": "length"}}

        async def chat_completion(self, *, messages, **kwargs):
            class R:
                content = '{"verdict":"unsupported","reason":"empty"}'
            return R()

    hit = _chunk("c1", "Revenue was $41.8 million in 2019.")
    llm = EmptyLLM()
    svc = _make_service(llm, [hit], AnswerVerifier(llm, mode="enforce"))
    preset = get_domain_preset("accounting_finance")

    async def collect():
        return [chunk async for chunk in svc._stream_direct_lookup("What was revenue in 2019?", preset, {}, session_id=None)]

    events = _parse_sse(asyncio.run(collect()))
    done = next(data for name, data in events if name == "done")
    assert done["ok"] is True
    assert len(llm.calls) == 1
    assert is_refusal_answer(svc.context_manager.persisted[-1]["assistant_message"])
