# Accuracy & Performance Wins Implementation Plan

Date: 2026-12-22
Baseline (full_eval_clarification): 200 cases, gold-answer accuracy 68.0%, answerable accuracy 70.22%, hallucination 18.5%, intent accuracy 93.5%, refusal 27.0%, over-abstention 24.72%.

## Decisions
- Remove Docling entirely; use bundled extractors only.
- Remove all dataset-clarification UI/events/code; ambiguous collections auto-pick the top-ranked collection.
- No watched-folder overlap detection/UI.
- Add a visible Retry button on failed chat answers; no auto-retry; transient failures are not persisted.
- Hierarchy outline is deterministic at ingestion; reusable LLM section summaries run in a bounded cached post-index enrichment stage; final synthesis/map-reduce runs per question.
- Evidence-sufficiency gate runs before generation; verifier remains telemetry-only (Phase 13: no answer rewriting).

## Phase 1: Remove Docling; bundled document/table extraction
- Delete `backend/ingestion/parsers/docling_parser.py`.
- Add `backend/ingestion/parsers/document_parser.py` (`DocumentParser`) using bundled deps:
  - PDF: PyMuPDF page text/bboxes + `find_tables()`, existing OCR fallback for empty/low-quality pages, warnings/pages preserved.
  - DOCX: python-docx paragraphs and tables.
  - HTML/MHT: stdlib HTMLParser text and tables.
  - MD/TXT: heading-aware parsing.
  - PPTX/ODT/RTF: stdlib best-effort with warnings.
- Add shared table extraction (`backend/ingestion/parsers/table_extract.py`): Markdown/pipe tables, HTML tables, PDF tables, DOCX tables; convert to table dicts reusing TabularParser profiling/types; emit schema cards; strict validity thresholds; caps/dedup; page/source metadata.
- Wire into ParserRegistry; bump `EXTRACTOR_VERSION`; update `src/lib/constants.ts` label; clean Docling references/tests/docs.
- Tests: markdown/PDF/DOCX/HTML tables, PDF OCR fallback, no Docling imports.

## Phase 2: Remove clarification; auto-pick top-ranked collection
- Backend `RAGService`: remove `_collection_candidate`, `_stream_tabular_clarification`, clarification event/done payload, ambiguity branch; ambiguous -> `chosen = ranked[0]`, reason `top_ranked_auto`; keep deterministic ranking and explicit `filters.dataset_id`.
- Remove clarification session-scope wiring (`_save_session_scope`, `_load_session_scope`, `_session_dataset_id` load/injection); keep `scope_json` DB column compatible but unused.
- Remove clarification-only catalog helpers if dead; keep collection labels.
- `backend/api/chat.py`: stop collecting/persisting clarification metadata.
- `data/eval/run_benchmark.py`: remove clarification capture/scoring fields.
- Frontend: remove clarification rendering/props/types/event handling from `ChatMessageList.tsx`, `useChatController.ts`, `App.tsx`, `lib/chat.ts`, `lib/api.ts`.
- Rewrite `test_collection_clarification.py` to auto-pick behavior.

## Phase 3: Retry button for failed chat answers
- Backend: transient failures emit `done {ok:false, error, retryable:true}` and are not persisted; refusals remain normal answers. Remove fallback-error persistence in direct lookup/multihop catch paths.
- Frontend: `ChatMessage` gets `error`/`failed`; failed assistant bubble shows Retry; retry replaces failed bubble and reruns same question/filters without duplicating user message; no auto retry; stopped/cancelled distinct; normal refusals have no Retry.
- Tests: failure not persisted, retryable done shape, retry controller behavior, `npm run build`.

## Phase 4: GeoJSON + exact record lookup
- `JsonParser._geojson_features`: emit tabular feature rows (properties flattened + compact geometry columns) + schema card instead of text-only blocks; add `.geojson` to JSON classification in `formats.py`.
- Extend router/tabular matching/entity resolver: pure numeric IDs (>=4 digits), alphanumeric IDs, UUIDs, names with embedded digits, quoted values; prioritize ID/code/key columns; bounded parameterized read-only DuckDB value probes returning exact stored values/row IDs/related columns; require explicit table/file/column or identifier cues.
- Dataset auto-selection picks correct GeoJSON/Synthea/other collection when multiple in same folder.
- Tests: GeoJSON ingest/DuckDB/UNIQUEID route, NYC/Toronto job lookups, Synthea UUID/name lookups, numeric ID extraction, no over-promotion.

## Phase 5: Hierarchy + synthesis/map-reduce
- SQLite tables `document_sections`, `document_summaries`; deterministic outline built at ingestion from blocks/chunks (headers, page ranges, chunk ordinal ranges; headerless fallback windows); content-hash keyed; cleanup on purge/reindex/delete.
- Bounded cached background summary enrichment after indexing using local LLM, yielding to chat via inference/GPU coordination; caps per doc, skips short/schema chunks, resumable/retryable; never blocks chat.
- Retriever full-document ordered fetch + synthesis context budget helper.
- New synthesis branch for summarization/broad-overview questions (route intent remains DIRECT_LOOKUP): select target docs from named files/filters or dominant retrieval clusters; topic summaries select matching sections + neighbors; whole-doc covers all sections; single pass if fits, else map-reduce with cached section summaries/online chunk maps; preserve raw source chunk IDs/citations; `max_tokens` ~2000-3000; status events/cancel/persistence; fallback direct lookup when no docs.
- Tests: outline fallback/windows, full fetch order, unquoted target selection, single-pass and map-reduce, cached summary reuse, cleanup/invalidation.

## Phase 6: Evidence-sufficiency gate
- New `backend/rag/evidence_gate.py`; runs after retrieval before generation for direct lookup/multihop.
- Deterministic checks: required identifiers/quoted terms present; requested qualifier/scope/relation supported; named-document full-context check for clause existence.
- Ambiguous/risky cases: bounded local LLM sufficiency check thinking=False temp 0 JSON sufficient/insufficient over top evidence.
- Insufficient -> grounded refusal before generation, emitted as normal refusal with telemetry; no rewriting/caveats of generated answers.
- Tests: quoted clause, qualifier mismatch, relation absent, clear pass without LLM call, insufficient refusal before generation.

## Phase 7: Eval, docs, commits
- Update `run_benchmark.py` telemetry (gate decision/reason, synthesis path/coverage; no clarification fields).
- Run pytest, npm build, targeted evals, then full `--rebuild-stores --run-name full_eval_perf_wins`.
- Update `AGENTS.md` per phase; clean docling/clarification references.
- One focused commit per phase with Summary / Why / Approach.

## Non-goals
Docling, clarification UI/events, watched-folder overlap UI/handling, multimodal ingestion, reranker/embedding tuning, speculative decoding, NotebookLM-style UX.


## Post-Eval Scope Revision
Full-eval iterations showed the hierarchical synthesis, evidence gate, and extracted-table machinery added ~2.6k lines and latency with limited/negative accuracy impact. Those systems were removed after v3 eval; retained wins: retry UI, clarification removal + auto-pick, lean bundled parser, and GeoJSON/record lookup. Final slim build is validated by the test suite and a fresh full eval.
