# Accuracy & Hallucination Improvement Plan

Status: implemented; full 175-case rerun `20261219T102328Z` completed (81.14% gold accuracy, 14.86% hallucination, 95.43% intent accuracy, 86.21% citation precision), regression fixes applied 2026-12-19 (full rerun after fixes pending).
Baseline before verification changes: run `20261219T051145Z` (175 cases) — 80.00% gold accuracy, 16.57% hallucination, 31.36% citation precision, 94.86% intent accuracy, 9.76s mean TTFT.

Product changes are general-purpose. The benchmark is a regression guard, not the design target.

## Phase 0 — Offline calibration (not yet executed)
- Prototype/calibrate the deterministic verifier against stored answers/chunks in `data/eval/reports/20261219T051145Z_cases.jsonl`.
- Tune threshold escalation (target ≤25%) with high recall on failed answers and low escalation on correct answers.

## Phase 1 — Two-stage answer verification (implemented)
- `backend/rag/grounding.py`: deterministic claim extraction/verification (unit/scale-aware numbers, currency, percentages, dates, emails/IDs, named entities, list items, polar questions, sentence support, simple arithmetic derivations) with `pass` / `escalate` / `fail`. Evidence table scale hints (e.g. millions/billions header) are honored, and derived rates compare base values when the evidence carries the unit hint.
- Post-rerun regression fixes: stance-based refusal detection ignores trailing caveats and treats polar “Yes/No, …” and classification-label answers as substantive; missing/unmatched citation chunk IDs fall back to retrieved evidence and escalate instead of hard-failing; arithmetic constants (0/1/2/100) and inclusive year spans are allowed in quantitative contexts; arithmetic-explanation sentences are skipped in sentence-support checks; LLM verifier prompt treats formatting/unit/quote/citation-tag differences as supported/correctable; content-equivalent corrected answers do not trigger a revision.
- Gated LLM verifier only on `escalate`/`fail`: `chat_completion`, `thinking=False`, `temperature=0`, structured JSON `supported|unsupported|uncertain` plus optional corrected answer validated by the deterministic stage; timeout fallback.
- Skip LLM verification for conversational, refused, cancelled, and SQL-backed tabular turns.
- Inline revision after streaming: service emits `verification` telemetry, when replaced `revision {text, citations?}`, and a `confidence {level, score, abstained, signals}` event before `done`; persists only the final revised answer/citations.
- Confidence is a heuristic 0–100 score derived from rerank score vs threshold, verifier verdict/escalation, supporting citations, and revision/SQL signals (not model logprobs).
- Frontend (`src/App.tsx`) handles `verification`, `revision`, and `confidence`; shows a “Revised after evidence check” badge and a High/Medium/Low confidence pill whose tooltip includes the numeric score and signal breakdown.
- Config (`app_config.json` via `backend/config.py`): `verification_mode=off|shadow|enforce`, `verification_llm_timeout_s`, `verification_max_evidence_chars`.
  - `shadow` runs deterministic verification/telemetry only (no LLM call, no revision).

## Phase 2 — General answer-policy layer (implemented)
- `backend/rag/answer_policy.py`: question-shape detection (binary/polar, enumeration, constrained classification, quantitative, attribution/verbatim identifier, summarization, open) and shape policy composition.
- `backend/rag/prompts.py`: removed benchmark-flavored rules; policies are corpus-independent:
  - direct support only; exact entity/date/period/attribute matching (no nearby-fact substitution);
  - assertion vs denial vs silence for polar questions; mixed/silent evidence → say not established;
  - user-supplied classification labels/definitions parsed at runtime;
  - exhaustive enumeration with deterministic list-item support checks;
  - deterministic numeric reasoning support (verifier accepts only evidence values or simple arithmetic derivations);
  - verbatim identifiers/metadata (emails, IDs, dates, filenames, speakers, clauses).

## Phase 3 — General routing, retrieval, citations (implemented)
- `backend/rag/router.py`: general quantitative/aggregation/percentage-comparison cues route to `TABULAR_ANALYTICS` when numbers are present; heuristic override regex generalized.
- `backend/rag/agent.py`: deterministic bridge-entity follow-up seeds plus LLM follow-ups; preserves evidence from each hop when selecting final chunks; bounded hops and parallel subqueries.
- `backend/rag/retriever.py`: improved exact filename/ID matching in reranker; direct lookup candidate depth modestly raised (`candidate_k=45`).
- Citation precision/recall: `grounding.trim_citations` keeps explicit cited chunks plus up to 2 strongly supporting retrieved chunks (number/entity/token overlap; cap 4 total) and retains up to 2 top checked sources for refusal/abstained answers; service emits updated citations when trimmed/changed.

## Phase 4 — Evaluation hygiene and telemetry (implemented in runner; dataset repairs pending)
- `data/eval/run_benchmark.py`: applies `revision` events to graded answers; records verification telemetry; adds verifier metrics (trigger rate, revisions, prevented hallucinations, false corrections, added latency); adds `--verification-mode off|shadow|enforce`.
- Regression metric fixes: pre-revision answers use the same semantic/LLM-judge grading when enabled, false corrections require pre-correct→final-incorrect (correct→correct refusals and quote-only edits excluded), and reports add answered-only source-doc hit rate, source-doc recall mean, and citation precision including zero-citation answered cases.
- Dataset repairs (BioASQ ungrounded lists, RGB contradictory passages, CUAD ambiguity, QMSum semantic scoring) remain separate from product logic and still need to be applied in `build_eval_suite.py`; report repaired vs original scores separately.
- Generalization evaluation (unseen documents, renamed entities, rotated values, arbitrary label sets, unanswerable variants) remains recommended before release.

## Phase 5 — Validation
- Unit/integration tests: `backend/tests/test_grounding.py`, `backend/tests/test_answer_policy.py`, service SSE verification/revision flow, router/retriever/prompt regression tests.
- Commands:
  - `.\backend\.venv\Scripts\python -m pytest backend/tests -q`
  - `npm run build`
- Not yet run: targeted weak-domain benchmark runs and the full 175-case suite.

## Targets (after calibration + full rerun)
- Hallucination rate <10%, gold accuracy ≥84%, abstention false-answer rate toward <30%, citation precision >50%, intent accuracy >96%, escalation ≤25%.
- TTFT unchanged on non-escalated answers; extra time limited to one short verifier call on escalated answers.
