# Source-Grounded (NotebookLM-Style) Reliability Plan

Status: partially implemented (2026-12-19). Phases 0–4 are substantially implemented; Phase 5 is partial.

Implemented in this pass:
- Grounded-only routing with deterministic `META` replies, app-state answers, no-folders refusal, multihop refusal threshold, and retrieval telemetry/eval metrics.
- Semantic embedding tier policy with explicit hash fallback status; follow-up query rewriting; filter pushdown; missing-date handling; normalized boosts; MMR/neighbor expansion; deterministic chunk IDs and section-aware embeddings; context budget/compaction fixes; summary trigger fix.
- Claim-scoped hard-fact citation checks; conservative correction policy; benchmark-specific near-miss regex removal; SQL confidence lowered from fixed high.
- Typed DuckDB columns with original header mapping and safe fallback; CSV sniffing; content-addressed extraction cache; VLM MIME detection; SQL reader-function blocking, table allowlists, timeout, and truncation reporting.
- Connected Files inventory API + browser; source opens directly in viewer; non-blocking chat during indexing; chat-priority yielding; watchdog compatibility fixes; diagnostics retrieval status.

Remaining: bundled reranker and dynamic vector-dimension profiles; broader Docling/PDF-table/figure VLM extraction; markdown/export/bbox/multi-sheet/history-metadata source UX polish; calibrated full benchmark reruns with independent judging and offline packaging validation.

## Product contract

- **Single experience:** normal chat over one connected file library. No general assistant, mode switching, handoff, or workspace UI.
- **Evidence-required by default:** every content request goes through retrieval. If evidence is insufficient, refuse clearly instead of answering from general model knowledge.
- **No general assistant path:** only explicit app-help or social turns (greetings, thanks, "what files are connected?", "how do citations work?") may skip retrieval, and those use fixed copy or app-state data, not general generation.
- **NotebookLM-style sources:** connected file browser, grounded chat, clickable citations with source inspection.
- **No mode/workspace/handoff implementation:** no `mode` columns, no handoff endpoints/UI, no General Assistant service, no workspace tables.

## Current reliability baseline

Latest report (`data/eval/reports/20261219T124424Z_summary.md`): Qwen3-14B Q4, `hash:v3` embeddings, `balanced` mode, verification `enforce`.

- Gold-answer accuracy: 77.71%
- Hallucination rate: 17.14%
- Negative-question accuracy: 33.33%
- Abstention false-answer rate: 61.11%
- Citation precision: 57.00%
- Verifier: 5 false corrections vs 2 prevented hallucinations
- Packaged builds still run verification in `shadow` (`app_config.json`)

Primary causes: hash-embedding default, weak abstention behavior, permissive citation checking, limited follow-up understanding, and untyped tabular ingestion.

---

# Development plan

| Phase | Outcome | Depends on |
|---|---|---|
| 0 | Lock the grounded contract and baseline evaluation | — |
| 1 | Stronger retrieval, query understanding, and context handling | 0 |
| 2 | Reliable citations, verification, confidence, and abstention | 1 |
| 3 | Ingestion, table, and SQL fidelity | 0–1 |
| 4 | Notebook-style source UX and non-blocking chat | 1–2 |
| 5 | Evaluation hardening, resource safety, and offline release | 1–4 |

---

## Phase 0 — Lock the grounded contract and measurement baseline

**Goal:** Make every later change measurable against the single source-grounded mode.

### Work
- Define the request policy in code and tests:
  - `META` — greetings, thanks, connected-folder status, app help. Fixed replies or app-state answers only.
  - `GROUNDED` — everything else. Requires retrieval, citations, or an explicit insufficient-evidence response.
  - Remove the current general-purpose `CONVERSATIONAL` LLM path (`_stream_conversational`) for non-meta requests.
  - Default unknown/ambiguous requests to grounded lookup, not general answering.
- Define refusal behavior:
  - No files connected -> tell the user to add a folder.
  - Files connected but no evidence -> say the files do not contain enough reliable information; suggest rephrasing or checking indexing.
  - Never emit an uncited factual answer.
- Freeze baseline outputs and add release gates:
  - No regression in gold-answer accuracy or source-doc hit rate.
  - Improve retrieval recall and citation support before claiming a quality win.
  - Verification enforcement in packaged builds only if prevented hallucinations exceed false corrections.
  - Every advertised file format has an ingestion fixture.
- Add tests that explicitly assert the app does not provide general answers when evidence is absent.

**Key files:** `backend/rag/router.py`, `backend/rag/service.py`, `backend/rag/prompts.py`, `data/eval/run_benchmark.py`, new tests under `backend/tests/`.

**Acceptance:** asking an off-topic or ungrounded question returns a refusal or app-help response, never a general-knowledge answer; the existing benchmark runs under the grounded contract and records the same baseline metrics.

---

## Phase 1 — Retrieval, query understanding, and context reliability

**Goal:** Ensure the right evidence is found for direct, follow-up, and multi-document questions.

### Work
- **Semantic retrieval by default**
  - Bundle a compact CPU embedding model and cross-encoder reranker for lower hardware tiers.
  - Use Qwen3 embeddings and a GPU reranker on capable hardware.
  - Move `balanced` mode from hash embeddings to semantic retrieval.
  - Keep hash embeddings only as an explicit degraded fallback with a visible warning; never silently run hash as the default.
  - Introduce embedding profile/version/dimension handling; trigger background re-embedding on change.
- **Query understanding**
  - Rewrite follow-up questions into standalone retrieval queries using recent conversation turns.
  - Use the original question as a recall fallback.
  - Replace benchmark-shaped routing/bridge regexes with general query decomposition and relation/entity handling.
- **Retrieval correctness**
  - Push folder, file-type, and date filters into vector and FTS searches.
  - Populate `effective_date`; missing dates must not match date filters.
  - Normalize entity boosts against RRF scores.
  - Fix named-document scoping that currently depends on the document already appearing in the initial hits.
  - Apply calibrated refusal thresholds consistently, including multi-hop synthesis.
- **Chunking and citations**
  - Add filename/section context to chunk embeddings.
  - Use token-aware chunking with overlap; preserve tables; cover oversized headings/tables safely.
  - Add parent/neighbor expansion and MMR diversity.
  - Use deterministic, content-stable chunk IDs so citations survive reindexing.
  - Build vector indexes after bulk ingestion, not only when the table is first created.
- **Context assembly**
  - Use a real tokenizer or reliable token estimate.
  - Guarantee Zone A keeps citation/grounding rules.
  - Replace prefix truncation with genuine evidence compaction; do not emit a compacted hit twice.
  - Make the summary trigger match the intended turn/token budget.
- **Evaluation**
  - Add retrieval metrics: recall@k, nDCG, gold-chunk recall, source-doc hit rate.
  - Add follow-up and multi-document cases; compare semantic retrieval against the hash baseline.

**Key files:** `backend/ingestion/modes.py`, `embeddings.py`, `indexer.py`, `setup_components.py`, `backend/hardware/probe.py`, `backend/storage/lancedb_store.py`, `backend/rag/retriever.py`, `service.py`, `router.py`, `agent.py`, `context_manager.py`, `data/eval/run_benchmark.py`.

**Acceptance:** semantic retrieval beats the hash baseline on retrieval and gold-answer metrics without increasing hallucination or lowering citation precision; follow-up questions such as "what about the second one?" retrieve from conversation context; re-embedding and index rebuilds are safe and observable.

---

## Phase 2 — Grounding, verification, confidence, and abstention

**Goal:** Make every supported claim traceable to the cited evidence and make refusal reliable.

### Work
- **Claim-level verification**
  - Verify each factual claim against its specific cited chunk, not the union of all cited chunks.
  - Prefer a bundled local NLI/cross-encoder model for claim support; use the same LLM verifier only as a conservative secondary check.
  - Remove benchmark-shaped regex near-miss checks.
  - Accept an automatic correction only when the original claim is unsupported and the replacement is supported by cited evidence.
  - On uncertainty, keep the original response and lower confidence or abstain; never replace a supported answer with a worse one.
- **Abstention and confidence**
  - Calibrate retrieval thresholds and confidence scores using negative, ambiguous, and low-evidence examples.
  - Remove fixed confidence values such as SQL returning 90 for any non-empty result.
  - Ensure `abstained` responses show a clear insufficient-evidence state, not a confident answer.
  - Persist confidence, revision, and verification state so chat history reloads correctly.
- **Citation hygiene**
  - Require inline citations on factual claims.
  - Trim citations to chunks that actually support the answer.
  - Verify citation IDs resolve to real workspace chunks and files.
- **Verification modes**
  - Keep `shadow` as the packaged default until the benchmark gate passes.
  - Promote to `enforce` only if prevented hallucinations exceed false corrections and gold accuracy does not regress.

**Key files:** `backend/rag/grounding.py`, `backend/rag/answer_policy.py`, `backend/rag/prompts.py`, `backend/rag/service.py`, `app_config.json`, `data/eval/run_benchmark.py`, grounding tests.

**Acceptance:** negative-question accuracy and abstention false-answer rate improve materially over baseline; citation-claim support is measured and improves; verifier false corrections are lower than prevented hallucinations before enforcement is enabled; unsupported claims are not presented as confident answers.

---

## Phase 3 — Ingestion, tables, and SQL fidelity

**Goal:** Make the sources themselves trustworthy enough for grounded answers.

### Work
- **Format fidelity**
  - Bundle Docling and reliable fallbacks in setup; align watched-folder filtering with actually reachable parsers.
  - Return explicit warnings for unsupported formats instead of indexing raw binary text.
  - Fix multipart HTML-only email bodies, attachment metadata/virtual paths, CSV encoding/delimiter sniffing, and correct VLM MIME handling.
  - Add per-file size/page/time limits; bound spreadsheet/JSON memory use.
- **Tables and SQL**
  - Preserve original column headers and typed DuckDB columns (numeric/date/boolean with safe fallback).
  - Load structured tables from PDF/Office documents where feasible.
  - Restrict SQL to indexed tables and allowlisted functions; add timeout and enforced row limits.
  - Generate concise natural-language answers from SQL results with row/cell/file citations instead of raw first-10-row output.
  - Select relevant schema cards from the single library with better ranking, not only lexical guesses.
- **OCR and visual documents**
  - Compute real OCR confidence where available.
  - Use the local VLM for low-confidence scanned pages, figures, charts, and slide visuals; store page/region metadata for citation.
  - Make charts/figures citable by page/region rather than silently dropping them.
- **Source extraction reliability**
  - Key extraction cache by content hash/pipeline version, not filename.
  - Ensure extraction warnings are visible and do not mark files as fully indexed when only partial text was captured.
  - Rewrite/re-run ingestion consistently when extraction or embedding versions change.

**Key files:** `backend/ingestion/filters.py`, `formats.py`, `service.py`, `parsers/docling_parser.py`, `tabular_parser.py`, `json_parser.py`, `container_parser.py`, `ocr.py`, `vlm.py`, `extraction_cache.py`, `backend/rag/sql_tool.py`, `backend/storage/duckdb_store.py`, `backend/setup_components.py`.

**Acceptance:** every advertised format has a happy-path and failure-path fixture; spreadsheet totals/filters work on real ingested workbooks; charts/figures can be retrieved and inspected when VLM support is enabled; malformed or oversized files fail safely with clear warnings.

---

## Phase 4 — Notebook-style source UX and non-blocking chat

**Goal:** Make grounding visible and easy to inspect without adding modes.

### Work
- **Grounded chat surface**
  - Keep one chat surface. Empty state says "Ask a question about your connected files" and avoids general-assistant prompts.
  - Remove all general-looking conversational copy.
  - Remove the composer/indexing block: users can chat while indexing runs.
  - Add a minimal chat-priority coordinator so ingestion yields VLM/GPU-embedding work while chat is active; CPU parsing/OCR may continue.
- **Connected Files library**
  - Add a source browser listing all connected folders and indexed files with search, status, counts, and previews.
  - Make sources reachable without first receiving a citation.
  - Add `GET /api/files/inventory` or equivalent source-listing endpoint.
- **Citation inspection**
  - Render answers as markdown with clickable inline citations.
  - Highlight the cited chunk/text; use `bbox_json` for PDF/image region overlays where available.
  - Support PDF page navigation, image preview, multi-sheet spreadsheet preview, and "reveal in folder."
  - Make the source pane resizable and keyboard-accessible.
- **Answer actions and history**
  - Copy, regenerate, and export; show abstention, verification, and confidence states clearly.
  - Restore citations, confidence, revision, and route metadata when reopening a conversation.
  - Add source list/evidence view for each answer.
- **Accessibility**
  - Focus-trapped dialogs, Escape handling, live-region announcements for streaming/errors/abstention, and keyboard shortcuts.

**Key files:** `src/App.tsx`, `src/lib/api.ts`, new components under `src/components/chat/`, `files/`, `layout/`, `backend/api/chat.py`, `backend/api/files.py`, `backend/ingestion/manager.py`, `backend/inference/llama_server.py`.

**Acceptance:** a user can browse sources, ask a question, open the exact cited evidence with highlighting, chat while indexing, and reopen history with citations and confidence intact; no general-assistant prompts or mode controls exist.

---

## Phase 5 — Evaluation hardening, resource safety, and offline release

**Goal:** Make reliability continuous and the installation turnkey.

### Work
- **Decision-grade evaluation**
  - Add repeated-run variance reporting, per-domain metrics, negative/unanswerable cases, multi-turn follow-ups, long documents, tables, OCR, and visual cases.
  - Separate retrieval quality, answer quality, citation support, abstention, and verifier metrics.
  - Avoid grading semantic answers solely with the answering model; add human spot-checks or an independent development-only judge.
  - Track semantic-vs-hash and verification `shadow`-vs-`enforce` comparisons.
- **Local diagnostics**
  - Surface retrieval fallback status, index health, embedding profile, model status, latency, error rates, and ingestion warnings in the app.
  - Export diagnostics locally; no external telemetry.
- **Resource hardening**
  - Budget VRAM across chat, embedding, reranker, and VLM processes.
  - Serialize/batch heavy work; unload idle models; fix watchdog telemetry and failure recovery.
  - Add request timeouts, cancellation checks, bounded retries, and clean error recovery.
  - Measure and tune TTFT/total response time and memory usage on large corpora.
- **Offline packaging**
  - Bundle required Python dependencies, Docling/semantic models, and setup assets; remove runtime `pip install` from the user path.
  - Validate a clean offline install: onboarding, folder add, indexing, grounded chat, citation viewing, and re-embedding.
  - Update `AGENTS.md`, `README.md`, setup docs, and migration notes.

**Acceptance:** clean offline installation works end-to-end; evaluation suites show no regression against the release gates; diagnostics expose degraded modes; there is no external network dependency or telemetry.

---

## Reliability release gates

Every phase must pass:

1. **Grounded-only contract tests:** no uncited factual answers; off-topic requests refuse rather than use general knowledge.
2. **Retrieval non-regression:** semantic stack beats hash baseline on retrieval metrics without hurting source hit rate.
3. **Citation and abstention improvement:** claim-level citation support and negative-question performance improve over the recorded baseline.
4. **Verifier safety:** enforcement only when prevented hallucinations exceed false corrections.
5. **Ingestion fidelity:** every advertised format has a fixture and explicit failure behavior.
6. **Offline check:** no cloud calls, no runtime package installs, and a clean offline build passes the end-to-end flow.

**Out of scope:** General Assistant, modes, handoff, workspaces, multiple notebooks, audio overview generation, web browsing, and cloud APIs.
