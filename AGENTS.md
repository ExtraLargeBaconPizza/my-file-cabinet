# AGENTS.md

## Project
MyFileCabiNet: turnkey, privacy-first, local-only desktop RAG application for small business professionals.
- 100% local on Windows 10/11 (x64) first, with cross-platform code hygiene for macOS/Linux builds
- No cloud APIs, no external telemetry
- Free and fully unlocked: no billing, licensing, revenue gates, or dual-edition toggles
- Tauri v2 desktop shell + Python FastAPI sidecar + local llama.cpp inference

## Commit & Change Summary Policy (mandatory)
- After each completed change, the coding agent must create a focused git commit for that change, merge the completed change into `main` (fast-forward/no-ff as appropriate), and push `main` to `origin` (never force-push; report push failures). Do not leave completed work only on a side branch.
- Stage only the files belonging to that change; never include secrets, generated temp artifacts, or unrelated pre-existing edits.
- Every commit message and change summary must include:
  - **Summary**: what changed.
  - **Why**: the problem, failure mode, or requirement that motivated the change.
  - **Approach**: why this approach was chosen, including key tradeoffs or alternatives rejected.
- Keep commits small and logically grouped; if a task spans multiple distinct changes, split it into separate commits after each one.
- Run the relevant tests/lint/build for the touched area before committing when practical.
- **Evaluation policy**: never run the full benchmark/evaluation suite unless the user explicitly asks for an evaluation run. Implementation and evaluation are separately controlled: use unit tests and targeted checks during implementation, and do not automatically run `data/eval/run_benchmark.py` (including `--rebuild-stores`). When an evaluation run is explicitly requested, the local LLM judge is enabled by default for eligible failed semantic/long-answer cases; use `--no-llm-judge` to disable it for that run.

## Monorepo Layout
- /src-tauri/ - Tauri v2 (Rust) desktop app; manages backend sidecar lifecycle.
- /src/ - React + TypeScript + Tailwind frontend (Vite).
- /backend/ - Python 3.11+ FastAPI sidecar.
  - /backend/storage/ - SQLite (state.db), LanceDB (lancedb_data/), DuckDB (	abular.duckdb) initialization and access.
  - /backend/hardware/ - Cross-platform hardware probing with Windows WMI adapter, safe VRAM budget, model tier selection, runtime watchdog.
  - /backend/inference/ - llama-server supervised process manager (Windows Job Object + POSIX process-group fallback), GPU job mutex.
  - /backend/ingestion/ - Watcher, parsers, chunking/entity indexing, ingestion orchestration.
  - /backend/rag/ - Intent router, hybrid retrieval/reranking, multihop agent, SQL tool, prompts, context manager, RAG orchestration.
  - /backend/api/ - FastAPI routes.
  - /backend/tests/ - pytest tests.
- /bin/llama/ - Local llama-server binaries/DLLs and optional pre-staged model artifacts.
- /AGENTS.md - This file (source of truth for architecture/process).

## Phase 1 Scope (implemented)
1. **Storage layer**
   - SQLite state.db schema: watched_folders, ile_inventory, entity_links, pp_settings, chat_sessions, chat_messages.
   - LanceDB embedded hybrid store with chunk table fields:
     chunk_id, file_id, file_path, folder_tag, file_type, page_number, bbox_json, section_header, effective_date, entities_json, text, vector.
     Vector index + Tantivy FTS (BM25) on 	ext.
   - DuckDB 	abular.duckdb for spreadsheets/tabular JSON.

2. **Windows hardware probing & model selection**
   - Detect CPU cores, AVX2/AVX-512, total/available RAM via psutil.
   - Detect NVIDIA GPUs via pynvml (VRAM total/free, CUDA capability).
   - Detect AMD/Intel/other GPUs via WMI Win32_VideoController.
   - Probe llama.cpp devices via llama-server.exe --list-devices when available.
   - Detect if target GPU drives active Windows display (WDDM) via WMI.
   - Deterministic Safe VRAM budget:
     Safe_VRAM = Total_VRAM - OS_Display_Reserve(1.75GB if display GPU else 0.5GB) - CoResident_Reserve - Compute_Buffer(0.6GB).
     CPU-only fallback budgets max 60% of available system RAM.
   - Automatic model tier selector (Tier 1/2/3) + on-demand VLM slot (never concurrent with main LLM on <24GB GPUs).
   - Model catalog JSON with GGUF filenames, HF repo IDs, byte sizes, and local pre-staged model support.

3. **llama.cpp inference supervisor**
   - Supervises llama-server.exe as Windows child process bound to a Job Object with KILL_ON_JOB_CLOSE (no orphaned VRAM hogs).
   - Launch flags: -ngl 999 -fa on -ctk q8_0 -ctv q8_0 --parallel 1; adds --fit off when supported; when fully GPU-offloaded and supported, adds --load-mode none to keep the memory-mapped GGUF from staying resident in host RAM (avoids ~8GB host working-set overhead); adds --no-mmap when host RAM is tight vs VRAM.
   - Pre-launch VRAM/context sizing: computes Weights + KV_Cache(n_ctx,q8_0) + Compute_Buffer and picks 
_ctx from {8192,16384,32768,65536} to fit Safe_VRAM.
   - Parses startup logs to assert offloaded N/N layers.
   - GPU Job Mutex: async coordinator that pauses heavy GPU ingestion tasks (OCR/VLM) while user chat prompt is running.
   - API endpoints: GET /api/system/hardware, GET /api/system/models/status.

4. **Frontend shell**
   - React + TS + Tailwind UI inside Tauri with Sidebar + Main Workspace + "Offline & Private" status pill, connected to FastAPI sidecar.

## Phase 2 Scope (implemented)
1. **Windows live folder watcher & incremental sync (/backend/ingestion/)**
   - watchdog recursive monitoring for user-selected folders (Windows long-path normalization).
   - Per-file debounce queue (default 3s) and ignored temp/lock files (~$*, *.tmp, Thumbs.db, desktop.ini).
   - Windows file-lock guard with exponential backoff retries before parsing.
   - SHA-256 incremental sync on startup scan and file events:
     - created/modified -> re-ingest only changed file, atomically purge old derived rows/chunks by ile_id, then upsert new data
     - deleted/moved -> purge chunks (LanceDB), tabular rows/tables (DuckDB), entity links/inventory rows (SQLite)
   - Live progress events over SSE (/api/ingestion/events) with 	otal, processed, current_file, and warnings.

2. **Format-specific parsers (/backend/ingestion/parsers/)**
   - document_parser.py: bundled .pdf/.docx/.pptx/.html/.mht/.md/.txt/.rtf/.odt extraction (PyMuPDF + OCR fallback, python-docx, stdlib HTML/XML) with table extraction into DuckDB/schema cards. Preserves section/header blocks and page numbers where available. Flags low-quality/empty scanned PDF text with warning + ocr_confidence.
   - 	abular_parser.py: .xlsx/.xls/.ods/.csv/.tsv/.parquet loaded into DuckDB per sheet/table (	bl_{file_id}_{sheet}) with sanitized column names; creates schema-card blocks (columns/types/row count/sample rows/ranges) for LanceDB.
   - json_parser.py: uniform JSON arrays / .jsonl / .ndjson -> DuckDB + schema cards; nested JSON -> flattened key-path prose blocks preserving parent context.
   - image_parser.py: EXIF extraction + fast OCR first; if sparse OCR (<30 chars) queues/calls optional VLM caption callback (intended to be mutex-guarded by caller) and indexes caption/tags/metadata.
   - container_parser.py: .eml, Outlook .msg, .mbox, best-effort .pst notice; extracts headers/body/attachments and recursively ingests attachments. Archives .zip/.7z/.tar/.gz/.tgz with zip-bomb/size guards and virtual paths.
   - udio_parser.py: modular .mp3/.wav/.m4a/.mp4 transcription via local aster-whisper when installed (timestamped transcript chunks); graceful warning when unavailable.

3. **Chunking & lightweight entity indexing (/backend/ingestion/indexer.py)**
   - Structure-aware chunking (~500-800 token target, overlap) preserving section headers/page metadata and keeping table-like markdown blocks intact where possible.
   - Lightweight entity extraction via regex (+ optional GLiNER hook path, CPU-first design) for people/org hints, IDs, dates, money, emails/phones, med/code-like tokens.
   - Local deterministic embedding fallback for tests/dev; chunks upserted to LanceDB and entities linked in SQLite.

4. **API endpoints (Phase 2)**
   - POST /api/folders (add/watch folder + trigger scan)
   - DELETE /api/folders/{id} (remove watched folder)
   - GET /api/folders (list watched folders)
   - GET /api/ingestion/status (progress snapshot)
   - GET /api/ingestion/warnings (warnings list)
   - GET /api/ingestion/events (SSE progress stream)

## Phase 3 Scope (implemented)
1. **Dynamic thinking + llama.cpp client (/backend/rag/llm_client.py)**
   - Async streaming HTTP client for local llama-server.exe /v1/chat/completions.
   - Per-request thinking control via chat_template_kwargs.enable_thinking with /think + /no_think fallback.
   - Parses <think>...</think> blocks into separate 	hinking vs answer tokens/content.

2. **Intent router (/backend/rag/router.py)**
   - Heuristic + structured LLM classification into CONVERSATIONAL, DIRECT_LOOKUP, MULTIHOP_REASONING, TABULAR_ANALYTICS.
   - Extracts metadata filters (folder/date range/file type/entity hints) and sets per-path thinking mode.

3. **Hybrid retrieval + reranking (/backend/rag/retriever.py)**
   - Dense + BM25 hybrid search over LanceDB fused with RRF, metadata pre-filtering, and SQLite entity-boosting.
   - Top candidate reranking via local cross-encoder-style heuristic reranker (pluggable) and top-6/8 selection.
   - Strict grounding guardrail: low top-rerank score returns explicit refusal.

4. **Multihop agent (/backend/rag/agent.py)**
   - Decomposes complex queries (2-4 subqueries), runs parallel retrieval, evaluates missing refs, performs bounded follow-up hops (max 3), dedupes citations, synthesizes with thinking enabled.

5. **Safe DuckDB SQL tool (/backend/rag/sql_tool.py)**
   - Read-only SQL validator (SELECT/WITH only; blocks mutating/attach/copy/etc and multi-statements/comments).
   - Executes against DuckDB in read-only mode with row cap; LLM SQL generation + one self-correction retry.
   - Returns exact rows/columns plus SQL for citation/verification.

6. **Domain presets + citations (/backend/rag/prompts.py, /backend/rag/service.py, /backend/api/chat.py)**
   - 6 presets: legal_compliance, healthcare, government_compliance, ccounting_finance, 
eal_estate_trades, general_business (distinct temps/rules/disclaimer where applicable).
   - Inline citation tag format: [[cite:FILE_ID:PAGE:CHUNK_ID]].
   - Streaming chat endpoint POST /api/chat emits SSE status/route/token/thinking/citations/sql/done events.

## Phase 4 Scope (implemented)
1. **4-zone context manager & conversation self-optimization (/backend/rag/context_manager.py)**
   - Budgets prompt assembly against active 
_ctx:
     - Zone A (~5%): pinned domain system instructions + user profile.
     - Zone B (~15%): rolling "Running Case Brief" summary (key entities, resolved facts, constraints, cited doc IDs), triggered when history exceeds 6 turns or 30% context.
     - Zone C (~20-25%): recent verbatim turns (last 2-4 pairs).
     - Zone D (~50-55%): ephemeral per-turn RAG evidence injection only.
   - Raw RAG chunks are not persisted in chat history; only user/assistant messages + citation IDs/metadata are stored.
   - Overflow handler compacts large evidence (map-reduce style deterministic compaction) to fit Zone D.

2. **Runtime VRAM & spillover watchdog (/backend/hardware/watchdog.py)**
   - Polls GPU/system memory and llama-server eval speed every 3 seconds.
   - Detects spillover/WDDM pressure signals (VRAM >= 92% or eval tok/s drops >55% below tier baseline).
   - Emits structured alerts via GET /api/system/alerts and SSE GET /api/system/alerts/events.
   - One-click optimize action (POST /api/system/alerts/optimize) pauses heavy ingestion signal and restarts llama-server one context step lower when running.

3. **Turnkey non-technical frontend UX (/src/)**
   - 3-step onboarding wizard (system check in plain English, purpose selection, folder connect + ingestion health panel).
   - Chat workspace with live progress pills and clickable citations.
   - Right-hand split-pane source viewer for cited PDF/text/table/image previews.
   - Settings drawer: connected folders, domain mode, clear chat cache, system health + optimize action.
   - Tauri folder picker integration (with browser prompt fallback in web dev).

4. **Tauri sidecar lifecycle + packaging docs**
   - Tauri Rust app starts backend sidecar (myfilecabinet-backend) on launch and kills it on exit; dev fallback spawns python -m uvicorn backend.main:app with platform-aware virtualenv paths.
   - Added README.md with Windows/macOS/Linux build/test/packaging notes.

## Phase 5 Scope (implemented)
1. **Ollama-inspired monochrome design system (/src/)**
   - Dark monochrome default palette (`#000000`/`#0A0A0A` surfaces, `#EDEDED` text, `#262626` hairline borders, `#737373` muted metadata).
   - Clean sans-serif prose/headers paired with monospace for paths, sizes, speeds, ETA, hardware specs, and metrics.
   - Hairline progress bars, flat bordered buttons, and vertically/horizontally centered `max-w-lg` wizard layout with fade transitions.

2. **Dedicated full-screen onboarding (/src/components/onboarding/)** (now 3 steps; workspace picker removed in Phase 9)
   - Welcome & hardware detection with `/api/system/hardware` probe summary, recommended tier explanation, and offline status.
   - Model download & verification with auto-start recommended GGUF download, live SSE progress, SHA-256 verification, Continue, and "Skip for now".
  - Multi-folder picker via native Tauri dialog, file-count badges, removal, live ingestion progress, Finish Setup, and "Skip for now".

3. **Settings drawer (/src/components/settings/)**
   - Watched folder management with error retry/recovery, system health/optimize, cache clearing, and appearance/theme controls.

4. **Backend streaming and model APIs (/backend/)**
   - `backend/inference/downloader.py`: async chunked httpx downloader with Range resume, live speed/ETA/percent tracking, SHA-256 verification, and SSE event stream.
   - `backend/inference/manager.py`: active model selection/registration and persisted metadata from downloaded/pre-staged models.
   - `backend/ingestion/watcher.py`: multi-folder progress tracker + `IngestionProgressTracker` emitting per-folder/file counts; folder file-count helpers.
   - Batch folder ingestion endpoint and aggregated ingestion progress SSE stream.

## Phase 6 Scope (implemented)
- **MyFileCabiNet identity** across package metadata, Tauri config/window titles, UI headers, README, and docs.
- **Free, unlocked application**: no licensing checks, revenue attestation, billing screens, or dual-edition build toggles.
- **Cross-platform hardening**: dynamic `llama-server` binary resolution (`llama-server.exe` on Windows vs `llama-server` on Unix), `pathlib.Path` filesystem usage, Windows Job Object adapter behind `sys.platform == "win32"`, and POSIX process-group/`start_new_session` fallbacks for macOS/Linux.
- **Watcher resilience**: exponential-backoff retries for file-lock contention plus multi-folder batch ingestion progress.
- **Direct citation metadata**: citations include `file_path`, `page_number`, `chunk_text`, and `bbox_json` for the split-pane viewer.

## Phase 7 Scope (implemented)
- **Ingestion controller** (`/backend/ingestion/controller.py`): thread-safe state machine (`idle`, `indexing`, `paused`, `cancelled`, `error`) with `pause()` (finishes active file then suspends), `resume()`, `cancel()` (clears queue and returns to `idle`), per-file progress with `percent`/`eta_seconds`/`active_folder`, and SSE progress publishing. Watched-folder scans run through this controller.
- **Folder cascade purge** (`/backend/storage/purger.py`): `DELETE /api/folders/{folder_id}` (and `POST /api/folders/remove`) stops the folder watcher/debouncer/queued items, removes chunks from LanceDB, drops `tbl_{file_id}_*` tables and tabular mirrors from DuckDB, then transactionally deletes entity links, inventory rows, and the watched folder entry from SQLite.
- **Live indexing controls UI**: `/src/components/ingestion/IndexingProgress.tsx` (hairline bar, monospace telemetry, Pause/Resume/Cancel), `/src/components/folders/FolderList.tsx` (monospace paths, file-count and status badges, confirmed removal, native Add Folder), and `/src/components/layout/StatusPill.tsx` (global Ready/Indexing/Paused status pill with inline controls and progress popover) wired into onboarding and the main workspace/settings.

## Phase 8 Scope (implemented)
- **Strict business file filtering** (`/backend/ingestion/filters.py`): extension allowlist for documents, spreadsheets, presentations, emails, images, and non-config business JSON/JSONL; denylist for programming code, developer configs, lockfiles, executables, hidden/system files, and Office temp locks.
- **Pruned traversal and watcher gating** (`/backend/ingestion/watcher.py`): `iter_allowed_files()` prunes ignored directories (`node_modules`, `.git`, `.venv`, `dist`, `build`, `target`, etc.) before descent; watcher events, debounced queue, folder counts, and SSE progress only include eligible business documents.
- **Tests** (`/backend/tests/test_filters.py`): allowlist/denylist, ignored directories, temp locks, and traversal pruning coverage.

## Phase 9 Scope (implemented)
- **Question-driven model tuning** (`/backend/rag/router.py`, `/backend/rag/service.py`): the user-selected Workspace setting is removed. `RouteDecision.domain_hint` is classified per question in the existing LLM classification JSON call (new `domain` key), with a deterministic keyword pre-classifier fallback (`_heuristic_domain_hint`) when the model is unavailable, invalid, or omits the field (LLM's valid hint is kept even when heuristic intent overrides fire). Presets in `DOMAIN_PRESETS` remain as an internal tuning table selected from `route.domain_hint` after routing; `route.thinking_enabled` is threaded into the generation/SQL calls instead of duplicated hardcoded flags; the `route` SSE event includes `domain_hint`.
- **Workspace setting removal**: onboarding is a 3-step flow (Welcome → model download → folders; `DomainStep.tsx` deleted), settings drawer has no Workspace section, chat payloads no longer send `domain_profile`, and `/api/system/settings` no longer reads/writes/seeds `domain_profile` or `domain_profiles`. `ChatRequest.domain_profile` was removed (extra JSON keys are ignored for backwards compatibility). `chat_sessions.domain_profile` was later removed in the Phase 25 cleanup.
- **Tests**: `backend/tests/test_rag_router.py` covers heuristic hints, LLM `domain` parsing, invalid-domain fallback, and override hint preservation; `backend/tests/test_question_driven_tuning.py` verifies `answer_stream` resolves the preset from the route hint, reports it, threads `thinking_enabled`, and falls back to `general_business`.
- **Plan and reasoning**: `/data/QUESTION_DRIVEN_TUNING_PLAN.md`.

## Phase 10 Scope (implemented)
- **Two-stage answer verification** (`/backend/rag/grounding.py`): deterministic verifier (`pass`/`escalate`/`fail`) checks answer claims against cited/retrieved evidence (unit-aware numbers/currency/percentages with scale handling from evidence unit hints, arithmetic constants/year spans, simple arithmetic derivations, dates, emails/IDs, named entities, list items, polar evidence alignment, sentence support, citation tags). Missing cited chunk IDs fall back to retrieved hits and escalate instead of discarding evidence. Refusal detection is stance-based (ignores trailing caveats; polar “Yes/No, …” and classification-label answers are substantive). Gated LLM verifier runs only on `escalate`/`fail` with `thinking=False`, `temperature=0`, JSON `supported|unsupported|uncertain`, and timeout fallback. Verification is telemetry/confidence only; it never rewrites, refuses, or replaces generated answers. Citation trimming keeps cited chunks plus up to 2 strongly supporting chunks (cap 4) and up to 2 checked sources on refusals. Modes: `off`, `shadow` (deterministic telemetry only, no LLM call), `enforce` (default in dev; `shadow` in build config). Config keys: `verification_mode`, `verification_llm_timeout_s`, `verification_max_evidence_chars` (env overrides `BRIEFCASE_VERIFICATION_MODE`, `BRIEFCASE_VERIFICATION_TIMEOUT_S`, `BRIEFCASE_VERIFICATION_MAX_EVIDENCE_CHARS`).
- **Verification telemetry + confidence**: `/api/chat` emits `verification` telemetry and a `confidence {level, score, abstained, signals}` event before `done`; the generated answer is persisted unchanged and trimmed citations are stored. Frontend renders a High/Medium/Low confidence pill with the 0–100 score and signal breakdown in its tooltip.
- **General answer-policy layer** (`/backend/rag/answer_policy.py`, `/backend/rag/prompts.py`): question-shape policies (polar, enumeration, constrained classification with runtime-parsed labels, quantitative, attribution/verbatim identifiers, summarization) and corpus-independent evidence-commitment rules; benchmark-flavored prompt rules removed.
- **General retrieval/routing/citation improvements**: quantitative cues route to `TABULAR_ANALYTICS`; multihop adds deterministic bridge-entity follow-up queries and preserves per-hop evidence; reranker boosts exact filenames/IDs; citations are trimmed to supporting chunks.
- **Benchmark/telemetry**: `data/eval/run_benchmark.py` records verifier telemetry, adds verifier metrics (trigger rate, LLM calls, added latency), and supports `--verification-mode off|shadow|enforce`.
- **Plan and tests**: `/data/ACCURACY_HALLUCINATION_IMPROVEMENT_PLAN.md`; `backend/tests/test_grounding.py`, `backend/tests/test_answer_policy.py`, plus router/config regression tests.

## Phase 11 Scope (implemented, source-grounded reliability plan)
- **Grounded-only contract** (`/backend/rag/router.py`, `/backend/rag/service.py`): the general conversational LLM path is removed. `META` handles only fixed social replies and app/connected-folder status from SQLite state; all non-meta requests route to grounded lookup/tabular/multihop. Empty-library questions get an add-folder refusal; multihop respects the reranker threshold; retrieval turns emit a `retrieval` SSE event for evaluation. Plan: `/data/SOURCE_GROUNDED_RELIABILITY_PLAN.md`.
- **Retrieval/context reliability** (`/backend/ingestion/modes.py`, `embeddings.py`, `indexer.py`, `backend/hardware/probe.py`, `backend/rag/retriever.py`, `service.py`, `context_manager.py`): balanced/quality modes use the local semantic embedder for all tiers with explicit hash fallback/degraded status in `embedding_status()`; follow-up questions are rewritten into standalone retrieval queries; metadata filters are pushed into LanceDB searches; missing `effective_date` no longer matches date filters and ingestion stores file-date values; entity boosts are normalized; MMR and adjacent-chunk expansion improve evidence set diversity/continuity; chunk IDs are deterministic content/ordinal hashes and embeddings include filename/section context; Zone A has a floor, overflow compaction avoids duplicate hits, and summary triggers require >12 messages or 30% context. Eval runner records retrieval source hit/recall and `META` intent.
- **Verification/confidence safety** (`/backend/rag/grounding.py`): hard numeric/date/email/ID facts in a cited sentence are checked against the chunks that sentence cites, not the union of all citations. Benchmark-specific near-miss regex rules were removed. Soft escalations are never auto-replaced by same-model LLM corrections; hard deterministic failures refuse even if the verifier claims support; SQL non-empty results now report medium confidence rather than a fixed high score.
- **Ingestion/tabular/SQL fidelity** (`/backend/ingestion/parsers/tabular_parser.py`, `service.py`, `extraction_cache.py`, `vlm.py`, `backend/storage/duckdb_store.py`, `backend/rag/sql_tool.py`, `service.py`): CSV delimiter/encoding sniffing; source headers preserved in `tabular_files.column_headers_json` and schema cards; typed DuckDB columns (`BIGINT`/`DOUBLE`/`BOOLEAN`/`TIMESTAMP`/`VARCHAR`) with legacy all-VARCHAR fallback; content-addressed extraction cache keys independent of filename; VLM MIME detection; SQL blocks table/file reader functions, enforces selected-schema table allowlists, supports execution timeout and truncation reporting.
- **Notebook-style source access + non-blocking chat** (`/backend/api/files.py`, `/backend/inference/chat_priority.py`, `/src/components/files/SourceLibrary.tsx`, `/src/App.tsx`): `GET /api/files/inventory` lists/searches/filters files; a Connected Files browser opens sources directly in the viewer; indexing no longer blocks chat in API or UI; a process-wide chat-priority coordinator makes VLM captions and multi-text embedding batches yield while a chat turn is active. Chat assistant metadata (`route`, `verification`, `confidence`, `refused`) is persisted in `chat_messages.metadata_json` and restored when history is reopened. Watchdog now reads actual GPU/inference shapes and tier names, and diagnostics include retrieval/embedding status.
- **Tests**: `test_grounded_contract.py`, `test_retrieval_reliability.py`, `test_tabular_fidelity.py`, `test_chat_priority.py`, plus updated router, grounding, context, ingestion, files-preview, setup, and SQL tests.
- **Remaining from the reliability plan**: bundled reranker/dynamic vector-dimension profiles, broader visual/document extraction (PDF-table/figure VLM) work, full source-viewer polish (markdown/export/bbox overlays/multi-sheet/history metadata), calibrated benchmark reruns/independent judging, and offline packaging validation.

## Phase 12 Scope (implemented)
- **App shell decomposition** (`/src/App.tsx`, `/src/hooks/`, `/src/components/chat/`, `/src/lib/chat.ts`): `App.tsx` is a slim composition root; backend/ingestion polling and SSE live in `useBackendOverview`, chat/session/streaming state in `useChatController`, citation/confidence/status helpers in `lib/chat.ts`, and the workspace UI is split into `ChatSidebar`, `ChatHeader`, `ChatMessageList`, `ChatComposer`, `ChatNotices`, `CitationText`, and `SourceViewer`.
- **Corpus-general RAG tuning** (`/backend/rag/`): removed eval/data-specific bridge regexes, schema-name tabular hacks, named prompt examples, credential/example-specific answer rules, and benchmark phrase rules; replaced them with general relationship, classification, quantitative, document, and communication rules. Tests assert prompts avoid corpus-specific terms and general bridge questions route to multihop.
- **Index-aware tabular routing and retrieval reliability**: `RAGService` promotes `DIRECT_LOOKUP` to `TABULAR_ANALYTICS` when the question matches indexed DuckDB table/file/sheet/column metadata; schema cards merge full DuckDB column metadata and sample rows, SQL prompts prefer minimal identifier filters and component-column matching for compound values, and generic relationship/relative-clause bridge patterns plus an LLM-META content guard restore routing. LanceDB helpers export full tables (LanceDB 0.20 `to_arrow`/`to_pandas` default limit is 10 rows), FTS health is checked/rebuilt, lexical fallback ignores stopwords, and grounding verifies spaced/month-order dates and multi-operand totals. Content years are no longer turned into file-date filters; `date_range` is kept only for explicit file-metadata date questions.

## Phase 13 Scope (implemented)
- **Answer revision removed**: verification and confidence telemetry remain, but verifier outcomes never replace, refuse, or append caveats to generated answers. The `revision` SSE event, revised-answer metadata/persistence, frontend revised badge/state, LLM `corrected_answer` repair path, and benchmark revision/prevented-hallucination/false-correction metrics were removed. Empty streamed answers still receive an explicit refusal fallback in the service.

## Phase 14 Scope (implemented)
- **Clinic & patient info eval dataset** (`data/eval/clinic_info/`, `data/eval/download_datasets.py`, `data/eval/build_eval_suite.py`): new separate 25-case domain built from MITRE Synthea's latest 100-patient CSV and FHIR R4 sample zips. `docs/clinic_records/` holds cleaned UTF-8 CSV core clinical tables plus cleaned FHIR R4 patient bundles for the top multi-visit patients (`patient_A`/`patient_B` names logged by the builder). Questions cover patient progression, demographics, pathology trends, multi-table treatment/cost joins, and explicit refusal/missing-schema guardrails; `run_benchmark.py` includes `clinic_info` in default domains and uses explicit `expected_intent` when present.
- **FHIR R4 ingestion** (`backend/ingestion/parsers/fhir_parser.py`, `backend/ingestion/service.py`): dedicated Bundle parser detects FHIR JSON before generic JSON parsing, decodes base64 `DocumentReference` clinical notes, produces patient summaries, per-encounter chronology blocks, and unlinked resource summaries, and avoids noisy flattened entry tables. Extraction cache version bumped.
- **Multi-table SQL joins** (`backend/rag/service.py`, `backend/rag/router.py`, `backend/rag/sql_tool.py`): tabular path selects indexed tables inclusively (token-scored up to 24 cards), prompts instruct explicit `JOIN ... ON` clauses with shared patient/encounter/provider/organization/payer identifiers, schema cards include source file paths, and clinical/analytical routing cues route aggregate questions to `TABULAR_ANALYTICS`.
- **Large-block ingestion resilience** (`backend/ingestion/indexer.py`, `backend/ingestion/embeddings.py`): oversized single-paragraph blocks (e.g., FHIR encounter chronologies) are split on sentence/line/word boundaries to the chunk budget; embedding requests recursively split batches and truncate oversized inputs on HTTP 400.
- **Tests**: `backend/tests/test_fhir_parser.py`, `backend/tests/test_embeddings.py`, plus multi-table join and clinical-routing tests in `test_rag_sql.py` / `test_rag_router.py`.

## Phase 15 Scope (implemented)
- **Dataset-scoped tabular catalog** (`backend/storage/tabular_catalog.py`, `backend/storage/duckdb_store.py`, `backend/ingestion/service.py`): `tabular_files` stores canonical `table_name`, `dataset_id`, `dataset_root`, content hash, extractor version, column metadata, and profiles; a `tabular_relationships` table stores inferred same-dataset join hints. Table names are collision-safe, per-file replacement stages new tables and swaps them transactionally, and startup reconciliation drops orphan tables. Column profiles (nulls, distinct counts, sample/top values, ranges) are computed during tabular parsing.
- **Scoped table selection and retrieval** (`backend/rag/service.py`, `backend/rag/retriever.py`): schema cards come from the DuckDB catalog; candidates are filtered by folder/file-type, grouped by dataset, and selected from one coherent dataset without zero-score filler. Ambiguous duplicate-schema datasets are resolved by explicit dataset mentions, entity-matched retrieval hits, or top-ranked auto-pick (clarification flow removed in Phase 17). SQL allowlists only contain the chosen dataset's tables. Retrieval supports `dataset_root` scoping, ignores schema-card chunks as prose evidence, and direct-lookup fallbacks from tabular questions stay scoped to the selected dataset.
- **Safe analytical failure semantics** (`backend/rag/service.py`, `backend/rag/grounding.py`): aggregate/count/average/comparison questions refuse explicitly when SQL is unavailable, invalid, empty, all-NULL, missing requested multi-part values, or unmatched; prose retrieval fallback is reserved for non-analytical lookups.
- **SQL generation reliability** (`backend/rag/sql_tool.py`, `backend/rag/service.py`): shared DuckDB SQL system/schema prompt with types, profiles, and inferred joins, larger SQL token budget, result-problem classification (including all-NULL and all-zero suspicious results), bounded read-only diagnostics (row counts, non-null counts, top filter values), and one diagnostic-guided repair before refusal.
- **Entity/value grounding for compound filters** (`backend/rag/entity_resolver.py`): before SQL generation, resolves route entity names, quoted/named terms, and question concept phrases against entity-like columns in the selected dataset, detects split patient names (first/last), returns exact stored values, row IDs, and related code/category/units fields, applies table-role preferences (diagnoses, medications, encounters, observations), and emits duration-measure hints for start/stop tables. Unresolved concepts produce a missing-attribute vs absent-value guidance note, while column-name matches suppress misleading NO_MATCH hints.
- **Semantic SQL preflight checks** (`backend/rag/sql_tool.py`): rejects duplicate aliases within a SELECT list, identical compared aggregation expressions, and temporal value selection via MIN/MAX/FIRST/LAST/ANY_VALUE instead of the value on the earliest/latest-date row; repairs once, then refuses if still invalid. SQL prompt rules cover row-based latest/earliest values, independent subqueries/conditional aggregation, dedicated entity/observation tables, condition durations from condition start/stop, and missing-attribute NO_MATCH behavior.
- **SQL attempt telemetry** (`backend/rag/service.py`, `data/eval/run_benchmark.py`): SSE emits `sql_attempt` (preflight/execution attempts with problem and rows) and `sql_diagnostics` events; benchmark records `scope`, `sql_queries`, `sql_attempts`, `sql_diagnostics`, and `sql_result` per case. Clinic `clinic_info` clean baseline is now ~96% gold / 95% answerable with patient-name cases 001–005 and complex joins 015/016/018/020 passing.
- **Evaluation isolation** (`data/eval/run_benchmark.py`): isolated runs copy SQLite, DuckDB, and LanceDB into the temporary sandbox; `--rebuild-stores` ingests only the selected evaluation domains into fresh stores.
- **Tests**: `backend/tests/test_tabular_catalog.py`, `backend/tests/test_tabular_scope.py`, `backend/tests/test_entity_resolver.py`, plus SQL repair/refusal/semantic-check coverage in `backend/tests/test_rag_sql.py`.

## Phase 16 Scope (implemented)
- **Collection identity for uncontrolled data** (`backend/storage/tabular_catalog.py`, `backend/rag/service.py`): generic directory names (`docs`, `data`, `exports`, etc.) resolve to a meaningful parent label; collection labels/token sets avoid generic words; duplicate-schema fingerprint/candidate helpers used by the former clarification flow were removed in Phase 17; collection labels/tokens remain for ranking.
- **Ranked collection resolution** (`backend/rag/service.py`): candidates are ranked by distinctive schema match, explicit collection/table/file mentions, join-relevant table matches, and word-boundary entity evidence from retrieval. Strong explicit mentions or decisive value evidence auto-select; clear schema-margin winners auto-select; near-ties auto-pick the top-ranked collection without a clarification UI (clarification flow removed in Phase 17). Weak/scattered capitalized words and substring collisions are ignored.
- **Clarification flow (removed in Phase 17)**: clickable collection clarification UI, `clarification` events/metadata, candidate descriptions, session-scope storage/restore, and duplicate-schema fingerprint helpers were removed; ambiguous tabular questions auto-pick the top-ranked collection and explicit `filters.dataset_id` still selects a collection.
- **Eval handling**: clarification scoring/capture was removed in Phase 17; eval records auto-selected collection scope instead.
- **Tests**: collection auto-selection and explicit dataset filtering are covered by `backend/tests/test_collection_autoselect.py`.

## Phase 17 Scope (implemented)
- **Accuracy/performance wins plan** (`/data/ACCURACY_PERF_WINS_PLAN.md`): after full-eval iterations, low-ROI machinery was removed and only focused accuracy/UX wins were kept.
- **Lean bundled document parsing** (`backend/ingestion/parsers/document_parser.py`, `backend/ingestion/service.py`, `extraction_cache.py`): replaced the legacy optional parser with bundled PDF text/OCR (PyMuPDF + OCR fallback), python-docx, stdlib HTML/MHT/text, and basic PPTX/ODT/RTF fallbacks. No table extraction from documents; extractor cache version `phase-perf-v2`.
- **GeoJSON feature tables + record lookup** (`backend/ingestion/parsers/json_parser.py`, `formats.py`, `backend/rag/service.py`, `entity_resolver.py`): `.geojson` FeatureCollections become DuckDB feature tables with schema cards; UUID/alphanumeric/numeric identifier extraction, quoted-title stripping, record-cue matching, digit-aware candidate columns, classification exclusion, normalized table/file identity, and evidence-capped top-ranked dataset auto-selection.
- **Clarification removal + auto-pick** (`backend/rag/service.py`, `backend/api/chat.py`, `backend/storage/sqlite_store.py`, `src/components/chat/ChatMessageList.tsx`, `src/hooks/useChatController.ts`, `src/lib/*`, `data/eval/run_benchmark.py`): removed collection clarification UI/events/candidates/session-scope code and duplicate-schema fingerprint helpers; ambiguous tabular datasets auto-pick the top-ranked candidate. Explicit `filters.dataset_id` still selects a collection.
- **Retry button for failed chat answers** (`src/components/chat/ChatMessageList.tsx`, `src/hooks/useChatController.ts`, `backend/rag/service.py`, `backend/api/chat.py`): transient model/backend failures emit retryable done events without persisting partial turns; failed assistant bubbles show Retry and reuse the original question/filters in place; cancellations/refusals remain distinct. (Removed in Phase 31.)
- **Removed after eval**: hierarchical summary/synthesis machinery, evidence-sufficiency gate, and extracted-table ingestion/PDF-worker scoring were deleted because they added substantial code/latency with little or negative net accuracy impact. Verification remains telemetry-only (Phase 13).
- **Tests**: `test_geojson_parser.py`, `test_collection_autoselect.py`, `test_retry_failure.py`, `test_dataset_selection.py`, plus updated ingestion, tabular, grounding, and eval tests.
- **Watcher overlap handling intentionally not added**; no filesystem overlap UI/detection in this phase.

## Phase 18 Scope (implemented)
- **ONNX cross-encoder reranker** (`backend/rag/onnx_reranker.py`, `backend/rag/retriever.py`, `backend/requirements.txt`): the previous cross-encoder path depended on `sentence-transformers`, which was never installed, so every query fell back to the lexical `LocalReranker`. `OnnxCrossEncoder` now scores (query, passage) pairs with an ONNX model on the CPU through `onnxruntime`, using `tokenizers` for tokenization and no torch. `CrossEncoderReranker` resolves the model and tokenizer from the hardware tier's catalog entry, re-checks on each call until the files exist so a model downloaded after launch is used without a restart, and does not retry a file that failed to load. `HybridRetriever` shares one process-wide reranker because `RAGService` is built per chat request. `LocalReranker` remains the fallback when the model is missing.
- **Tier-scaled reranker catalog** (`backend/hardware/model_catalog.json`, `backend/hardware/probe.py`): each tier's `reranker` entry names the local file, the file inside the repository (`source_filename`), the tokenizer files, byte sizes, `max_length`, `languages` and `refusal_threshold`. The previous entries pointed at repositories with no ONNX file. All tiers currently use `ms-marco-MiniLM-L6-v2` fp32 (91 MB): the multilingual `bge-reranker-v2-m3` takes 8.3 s per 45 candidates on CPU against 1.1 s, so it is left for a GPU execution provider. Switching a tier is a catalog edit.
- **Reranker download in setup** (`backend/inference/downloader.py`, `backend/setup_components.py`, `src/components/onboarding/ModelDownloadStep.tsx`, `src/lib/api.ts`): setup downloads the tier's reranker model and tokenizer as optional components. A failed optional download is reported in the download snapshot's `warnings` and leaves setup `ready`, and `setup_incomplete()` ignores optional items. The onboarding screen labels the new components and shows a notice when the reranker was skipped.
- **Per-scorer refusal threshold** (`backend/rag/retriever.py`, `backend/rag/service.py`): preset refusal thresholds (0.16 to 0.22) were calibrated on lexical scores and refused correct paraphrase matches once a cross-encoder was active. `refusal_threshold_for()` uses the catalog entry's threshold (0.02) when the cross-encoder ranked the candidates and the preset threshold otherwise, including calls deferred to the lexical scorer for non-Latin text under the English-only model.
- **Telemetry**: the `retrieval` chat event carries `reranker_backend`, and `GET /api/system/diagnostics` reports `retrieval.reranker` (backend, model, threshold, languages, last error).
- **Measurement**: on the 175 non-tabular benchmark questions the cross-encoder ranked a gold document first in 123 of 139 cases against 108 of 136 for the lexical scorer, and refused 17 of the 19 answerable cases where the gold document was not retrieved (previously 3). The full 200-case benchmark (`--rebuild-stores`) moved Gold-Answer Accuracy from 67.00% to 69.00%, hallucination rate from 20.50% to 19.00%, and unanswerable-case accuracy from 50.00% to 59.09%, at about +2.2 s per answer. Details are in `/data/ONNX_RERANKER_PLAN.md`; the overall review and remaining roadmap are in `/data/ACCURACY_PERF_IMPROVEMENT_EVAL.md`.
- **Tests**: `test_onnx_reranker.py`, plus reranker threshold, setup item, optional download, and `source_filename` coverage in `test_rag_retriever.py` and `test_setup_pipeline.py`.

## Phase 19 Scope (implemented)
- **GPU reranker for tiers 2/3** (`backend/rag/llama_reranker.py`, `backend/hardware/model_catalog.json`, `backend/hardware/probe.py`, `backend/rag/retriever.py`, `backend/ingestion/watcher.py`): `LlamaRerankService` supervises `llama-server --rerank --pooling rank` on port 8084 (Job Object as with the other servers, shut down with the auxiliary models) and scores through `/v1/rerank`. Tier 2/3 use Qwen3-Reranker-0.6B Q8_0 GGUF (`ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF`, 639 MB) with `engine: llama_rerank`, `score_transform: identity` (llama.cpp returns probabilities for Qwen3 rerankers and raw logits for bge-style models, which use `sigmoid`), `max_length: 4096` and `refusal_threshold: 0.1`. Tier 1 keeps the CPU ONNX MiniLM. The service retries with halved document length when the server rejects an oversized input, fails fast if the process exits during startup, and the retriever allows one runtime reload before permanent lexical fallback.
- **Retrieval quality fixes** (`backend/rag/retriever.py`, `backend/rag/grounding.py`, `data/eval/run_benchmark.py`): chunks whose heading or label (file name, section header, `Subject:`/`Title:`-style line, first line) contains a phrase quoted in the question get a rerank floor of 0.8; refusal wording patterns add "not described as", "no passage/document ... states/mentions", "none ... address/mention" in product and benchmark.
- **Evidence budget** (`backend/rag/context_manager.py`, `backend/rag/service.py`, `backend/rag/retriever.py`): direct lookups retrieve 8 chunks (was 16), neighbour expansion caps at 2 (was 4), and Zone D receives unused summary/history budget (`n_ctx - used(A-C) - 10%`), so whole chunks fit without compaction.
- **Latency** (`backend/rag/router.py`, `backend/rag/service.py`): the LLM router is skipped for decisive heuristics (`TABULAR_ANALYTICS`, non-question statements), and the follow-up rewrite is skipped for standalone questions (>=5 words, no anaphora or follow-up opener).
- **Threshold measurement**: Qwen3 retrieval sweep on the 175 non-tabular questions ranks a gold document first in 126 of 139 cases (MiniLM 123, lexical 108); at 0.1 no gold-found case is refused and 12 of 19 gold-missed cases are refused.
- **Results**: 262 backend tests and `npm run build` pass. Targeted 50-case run (`iter_reranker_gpu`): explicit_abstention 72%, general_business 36%, all retrieval cases on `llama_rerank` at 0.1, TTFT mean 11.6 s. Full run `full_eval_gpu_reranker` stopped at 95/200 cases: 81.1% gold accuracy vs 77.9% lexical and 78.9% MiniLM on the same cases, TTFT 16.4 s vs 15.3 s. The remaining 105 cases are unmeasured; `explicit_abstention` gaps are model-side near-miss substitutions (see `/data/ACCURACY_PERF_IMPROVEMENT_EVAL.md` Finding 6).
- **Tests**: `test_llama_reranker.py`, plus updated `test_onnx_reranker.py`, `test_rag_retriever.py`, `test_setup_pipeline.py`, `test_grounding.py`, `test_context_manager.py`, `test_rag_router.py`, `test_retrieval_reliability.py`.

## Phase 20 Scope (implemented)
- **Dynamic thinking levels** (`backend/rag/thinking.py`, `backend/rag/router.py`, `backend/rag/service.py`): `RouteDecision.thinking_level` is `off | brief | full` (`thinking_enabled` is kept as a derived bool). Heuristic and LLM routes derive the level from intent, question shape and difficulty cues (comparison/negation, arithmetic with numbers, multi-part questions, multiple named entities, more than 14 words). `MULTIHOP` is `full`; `META`, `TABULAR_ANALYTICS` and non-question statements are `off`; direct lookups are `brief` unless cues make them `full`. After retrieval the direct-lookup path bumps `brief` to `full` when the best rerank score is under 3x the threshold or evidence spans 5+ files. Generation maps levels to `enable_thinking` and `max_tokens` (1024 / 1600 / 2400). The `route` SSE event includes `thinking_level` and `effort`; the `retrieval` event includes the effective `thinking_level`; direct lookups now forward `thinking` SSE tokens (previously only multihop did).
- **Deeper-search retry** (`backend/api/chat.py`, `backend/rag/service.py`, `backend/rag/retriever.py`, `backend/rag/agent.py`, `src/`): `POST /api/chat` accepts `effort: "standard" | "deep"` (default standard). `deep` forces `thinking_level=full`, `temperature=0`, up to 2400 tokens, and a larger retrieval pool (`candidate_k` 80, `top_k` 16, `neighbor_limit` 4; multihop hops 60 candidates / 8 chunks), plus an LLM query-expansion pass (`_search_alternates`) merged into the primary results (`_deep_document_retrieval`). `HybridRetriever.retrieve` gains `neighbor_limit`. The chat UI shows a right-aligned icon-only "Try Again" (tabular) or "Search Again" (document) button on the same metadata row as the confidence and duration labels below the assistant response for low-confidence/abstained answers and when `confidence.signals.verification` is `fail`, `escalated`, `llm_unsupported` or `llm_uncertain`; clicking it appends a new turn with `effort=deep` (`onDeeperSearch`, `needsDeeperSearch`, `ChatMessage.question`). Tabular questions are unchanged. Every `done` event carries `duration_seconds` (persisted in message metadata), and the message row shows that answer time alongside the confidence pill.
- **Refusal wording**: `does not describe/identify/indicate/confirm/refer to` added to the weak refusal patterns in `backend/rag/grounding.py` and `data/eval/run_benchmark.py`.
- **Validation**: 274 backend tests and `npm run build` pass; a live `effort=deep` smoke test returned 16 chunks and 2054 thinking characters. Full 200-case benchmark (`--rebuild-stores --deep-retry-failed`, `full_eval_p20_deep`): Gold-Answer Accuracy 74.00% (MiniLM run 69.00%, lexical baseline 67.00%), answerable accuracy 74.16%, hallucination rate 18.00%, intent routing 87.5%, TTFT mean 18.8 s; per domain legal_compliance 96, multihop_reasoning 96, healthcare 88, real_estate_trades 84, explicit_abstention 76, clinic_info 76, general_business 44, accounting_finance 32. 52 failed cases were retried with `effort=deep` (mean 29.0 s vs 24.8 s): 3 were fixed (`explicit_abstention-014`, `explicit_abstention-018`, `healthcare-013`), raising accuracy to 75.50%; 27 failures were tabular (deep effort does not change the SQL path) and 14 were long-form QMSum summaries graded by the deterministic rubric without `--llm-judge`.
- **Eval runner**: `run_benchmark.py --deep-retry-failed` re-runs initially failed cases with `effort=deep`, stores the deep outcome per case (`deep_retry`), and adds a Deep Retry summary block and Markdown section (fixed count, per-domain, time).
- **Tests**: `test_dynamic_thinking.py`, plus updated router, grounding, question-driven tuning, SQL, tabular-intent, grounded-contract and agent tests.

## Phase 21 Scope (implemented)
- **Document-embedded table ingestion** (`backend/ingestion/parsers/table_extract.py`, `document_parser.py`, `image_parser.py`, `ocr.py`): extraction for plain-text/Markdown pipe tables, HTML/MHT tables, DOCX, PPTX DrawingML, ODT, simple RTF tables, PDF text-layer tables (isolated PyMuPDF worker with `pdf_lines` and `pdf_text` strategies, captions, timeout/partial-output guards, adjacent-page continuation merging), and OCR box-grid reconstruction for scanned PDF pages and table images. Row labels, unit-note headers, year headers, numeric/currency/parenthesis coercion, validation, per-document table caps, and schema-card blocks are handled by the shared extractor.
- **Table provenance and scoping** (`backend/storage/duckdb_store.py`, `tabular_catalog.py`, `ingestion/service.py`): `tabular_files` records `source_kind`, `extraction_method`, `page_number`/`page_end`, `table_index`, `bbox_json`, and `context_text`; document-extracted tables use a per-document `dataset_root`/`dataset_id` while native tabular files remain folder-scoped; catalog cards expose provenance and page-aware SQL citations.
- **Re-indexing on extractor changes** (`backend/storage/sqlite_store.py`, `ingestion/reconciler.py`, `ingestion/extraction_cache.py`): `file_inventory.extractor_version` is persisted and checked with the embedding version so existing libraries re-extract after extractor-version bumps.
- **Selection reliability** (`backend/rag/service.py`): tabular dataset selection requires explicit references, decisive collection mentions, retrieval evidence, or a strong schema score; the `has_cue -> all datasets` fallback and unconditional auto-pick are removed while strong ambiguous tabular libraries still auto-pick the top-ranked dataset. Extracted-table promotion requires stronger evidence, sample-row/year-header signals are capped, and no-match falls back to document retrieval. No relevant dataset is selected for unrelated accounting-style questions.
- **Tests**: `test_document_table_extraction.py` (pipe/HTML/DOCX/PPTX/ODT/RTF/PDF/OCR/image formats, multipage merge, worker fault isolation, per-document ingestion scope), `test_dataset_selection.py` (unrelated-dataset rejection, document table selection by row labels/years, noise rejection), and updated reconciler/reindex coverage.

## Phase 22 Scope (implemented)
- **Evaluation controls and measurement** (`data/eval/run_benchmark.py`, `backend/tests/test_eval_metrics.py`): unjudged semantic cases are tracked separately (`semantic_cases`/`semantic_unjudged_cases`), refusal detection ignores mid-answer “not available” phrasing in cited/substantive answers, and explicit benchmark runs enable the LLM judge by default with `--no-llm-judge` as the opt-out. `AGENTS.md` now requires commits to be merged into `main` and pushed to `origin`, and forbids automatic full benchmark runs unless explicitly requested.
- **Routing guardrails and telemetry** (`backend/rag/answer_policy.py`, `router.py`, `service.py`): definitional questions (“how is X calculated/defined”) route to `DIRECT_LOOKUP` and are not promoted to tabular; route decisions record `route_source` (`heuristic`, `definitional_rule`, `llm`, `table_metadata`, `fallback`) in the route SSE event; benchmark summaries report intent accuracy by route source.
- **Document-table context and row labels** (`ingestion/parsers/table_extract.py`, `storage/duckdb_store.py`, `ingestion/service.py`, `rag/service.py`): text-pipe tables capture the preceding paragraph/caption, stacked header rows are combined, and capped first-column `row_labels_json` are stored, exposed in schema cards, and used in matching. Row labels/context are bounded in SQL prompts.
- **Derived SQL reliability** (`rag/sql_tool.py`, `rag/service.py`): deterministic calculation guidance for percentage/per-unit/period-change/total questions, non-finite result classification, duplicate-row normalization, percent and increase/decrease magnitude formatting, and deep-effort SQL uses model thinking.
- **General-business transcript handling** (`ingestion/indexer.py`, `rag/retriever.py`, `rag/answer_policy.py`, `rag/service.py`): speaker-turn transcript chunking with topic headers/overlap, speaker-topic rerank boost, per-topic summarization retrieval with wider evidence/neighbor budgets, and extract-then-summarize/opinion-focus policies.
- **Tests**: `test_eval_metrics.py`, `test_rag_router.py`, `test_document_table_extraction.py`, `test_rag_sql.py`, `test_ingestion.py`, `test_rag_retriever.py`, `test_answer_policy.py`; implementation validation uses unit tests only and does not run the benchmark automatically.

## Phase 23 Scope (implemented)
- **Per-machine hardware planner replacing tiers** (`backend/hardware/planner.py`, `backend/hardware/probe.py`): removed tier buckets and `select_model_tier`/`embedding_backend_for_tier`. The planner matches detected hardware to the catalog GPU table, computes a safe memory budget, evaluates Qwen models against plan-specific KV-cache data from the catalog, and returns a single `hardware_plan` (device, LLM/quant/context, placement, hybrid MoE split, memory breakdown, residency policy, notes). Context targets are at least 16K for GPUs (32K at 23 GB+; raised from 8K in Phase 24; falling back only when needed); fit math counts weights + KV + recurrent state once against the display/compute-reserved budget. KV precision defaults to `q8_0` with `q4_0` fallback. Apple Silicon unified-memory GPUs are detected and sized from the catalog’s usable unified memory.
- **StudioTV-derived Qwen-only catalog** (`backend/hardware/model_catalog.json`, `backend/hardware/catalog_sync.py`, `backend/hardware/model_roles.json`): generated snapshot with attribution/license metadata (StudioTV, CC BY 4.0), 136 target GPUs (49 GeForce desktop, 19 GeForce laptop, 68 Mac; no Radeon/Intel/other), and 15 curated Qwen models (80 quant variants) with representative 4–8 bit GGUFs under a 60 GiB cap. Qwen4 35B-A3B includes all 4–8 bit variants from the site (including `UD-Q4_K_XL`/`IQ4_NL` and split GGUF files) and its MoE/hybrid metadata; role models (Qwen3 embedding, Qwen3-VL, CPU ONNX/GPU Qwen3 reranker) live in `model_roles.json`. Regenerate with `python -m backend.hardware.catalog_sync`.
- **Qwen4 priority and hybrid MoE** (`backend/hardware/planner.py`, `backend/inference/llama_server.py`, `backend/inference/manager.py`, `backend/setup_components.py`, `backend/inference/downloader.py`): Qwen4 35B-A3B is always the first candidate on any machine with usable GPU memory (including ≥16 GB GeForce and large Macs); the planner picks the best fitting 4–8 bit quant, preferring full GPU residency and otherwise using `--n-cpu-moe N` + `--moe-cache-mib` with RAM checks and SSD-backed lookup-table notes. Setup handles split GGUF parts; manager resolves the planned model and launch flags instead of a persisted tier. Falls back to the next Qwen model only when Qwen4 cannot run feasibly.
- **Residency policy and indexing coordination** (`backend/hardware/planner.py`, `backend/ingestion/embeddings.py`, `backend/ingestion/vlm.py`, `backend/ingestion/watcher.py`, `backend/api/chat.py`, `src/App.tsx`, `src/components/chat/`): below 24 GB usable GPU memory the LLM budget is LLM-only; the CPU ONNX reranker is used, ingestion unloading the chat model and using the GPU for embeddings, query embeddings run on CPU, and chat is blocked in the UI/API while indexing is active. At ≥24 GB with enough leftover memory, embedding and GPU Qwen3 reranker stay resident on the GPU and chat remains available during indexing; otherwise the low-memory policy is applied. The planner supports placement changes for the embedding server and the VLM only suspends the chat model when memory is tight.
- **Plan-aware APIs/UI/docs**: `/api/system/hardware` returns `hardware_plan`; the frontend replaces tier wording with a plain-English plan summary; README/Settings include StudioTV CC BY 4.0 attribution. Tests: `backend/tests/test_hardware_planner.py` plus updated setup/inference/reranker/watchdog/retrieval tests.
- **Plan-aware spillover watchdog** (`backend/hardware/watchdog.py`, `backend/inference/llama_server.py`, `backend/inference/manager.py`): VRAM pressure now compares actual usage with the plan’s expected GPU footprint and suppresses alerts during low-memory indexing; RAM pressure uses available-memory safety margins instead of a raw 92% rule; speed-drop detection parses llama.cpp generation timing into an observed high-water baseline (40% threshold for hybrid MoE, 45% otherwise, skipped during indexing); `optimize_memory()` really pauses indexing, drops GPU auxiliary models on high-memory plans, and reduces context through `InferenceManager.restart_with_context()` while preserving hybrid launch flags (stopping the server at the context floor).

## Phase 24 Scope (implemented)
- **16K minimum GPU context** (`backend/hardware/planner.py`, `backend/hardware/watchdog.py`): `SMALL_CONTEXT_TARGET` raised from 8K to 16K so all GPU plans target at least 16K (32K remains at 23 GB+). On this 16 GB RTX 5060 Ti the plan stays Qwen4 35B-A3B Q5_K_S hybrid at 16K with the same 23 CPU MoE layers; 12 GB and 8 GB GPUs keep selecting Qwen3.5 9B (Q8_0/Q4_K_M) at 16K, and smaller GPUs step down to 4B/2B models as needed. Memory-optimization restarts use the same 16K GPU floor.
- **Eval runner context truth and judge budgeting** (`data/eval/run_benchmark.py`): detects the running llama-server `n_ctx` from `/props` (fallback: inference manager status; `--n-ctx` is fallback only) and records `n_ctx`/`n_ctx_source` in report metadata instead of forcing 32768. The LLM judge trims source excerpts and answers to fit the detected context with an overflow retry, so semantic cases are judged at 16K. This fixes the 32K-vs-8K mismatch that caused clinic SQL `sql_generation_failed` refusals and unjudged general-business cases.
- **Tests**: `test_hardware_planner.py`, `test_watchdog.py`, `test_eval_metrics.py` cover 16K plans for 16/12/8/6/4 GB GPUs, watchdog floor, server context resolution, and judge prompt budgeting.

## Phase 25 Scope (implemented, architecture hardening)
- **Behavior snapshots** (`backend/tests/test_rag_events_contract.py`, `test_ingestion_contract.py`): frozen SSE event name/payload-key signatures and ingestion result/store-count contracts to gate refactors without evaluation runs.
- **Local logging and health** (`backend/logging_config.py`, `backend/health.py`, `backend/config.py`): stdlib logging to stderr plus rotating `<DATA_DIR>/logs/backend.log` (5 MB × 3, `BRIEFCASE_LOG_LEVEL`, default INFO); thread-safe component health snapshots surfaced in `GET /api/system/diagnostics` as `health` (no UI display). Startup, chunk-table health/migration, tabular reconciliation, ingestion/watchdog start, model warm-up/setup, and ingestion error paths now log failures and record component health instead of silently passing; LanceDB repair/prune paths and active-model metadata failures are logged.
- **Runtime lifecycle** (`backend/runtime.py`, `backend/main.py`, manager `get_*` accessors): `AppRuntime` owns ingestion, inference, watchdog, component health, and a bounded expiring `CancelRegistry`; startup/storage preparation and ordered shutdown (`watchdog -> ingestion -> inference`) live in the runtime, `create_app(runtime)` accepts an injected runtime, and compatibility getters return runtime-owned services when a runtime is installed while preserving module-singleton fallbacks.
- **Cancellation and non-blocking session routes** (`backend/api/chat.py`, `backend/tests/test_cancel_registry.py`): chat cancellation uses the runtime `CancelRegistry` (bounded TTL eviction instead of clearing all ids at 256); chat session list/detail/delete handlers are sync `def` endpoints so SQLite work runs in the threadpool.
- **Typed RAG events and SSE adapter** (`backend/rag/events.py`, `backend/rag/sse.py`, `backend/api/chat.py`): `RagEvent` validates event names; `format_sse`/`parse_sse_frame`/`coerce_event` centralize SSE framing; service streaming methods yield `RagEvent` objects, `answer_stream_events()` is the typed public API, and `answer_stream()` remains the SSE-string facade for eval/consumers. `api/chat.py` consumes typed events directly for metadata/persistence/title enrichment without re-parsing SSE chunks.
- **RAG service split** (`backend/rag/tabular_planner.py`, `sql_prompt.py`, `conversation.py`, `document_answerer.py`, `tabular_answerer.py`, `service.py`): pure tabular card loading/matching/selection and SQL prompt/format helpers moved out of `service.py`; follow-up rewrite/title generation, document/meta/multihop streaming, and tabular scope/SQL streaming moved into collaborator modules. `RAGService` is now a ~360-line facade/orchestrator with delegating methods that preserve existing test patch seams (`_stream_*`, `_resolve_tabular_*`, `_rewrite_followup_query`, static helpers); compatibility re-exports were removed in the Phase 25 cleanup.
- **Numbered store migrations** (`backend/storage/migrations.py`, `sqlite_store.py`, `duckdb_store.py`, `runtime.py`): fresh-schema SQLite and DuckDB migrations run from ordered lists tracked in per-store `schema_migrations` tables; `AppRuntime.prepare_storage` runs migrations before health checks, logging fatal migration failures to component health and failing startup rather than continuing half-upgraded. Legacy upgrade paths and LanceDB migration/chunk-format tracking were removed in the Phase 25 cleanup.
- **Crash-safe ingestion** (`backend/ingestion/service.py`, `indexer.py`, `watcher.py`, `storage/lancedb_store.py`): `index_file` derives chunks/embeddings before touching derived stores, replaces DuckDB tables transactionally, upserts LanceDB rows via `merge_insert` before deleting stale chunks per file, and commits entity links plus final inventory status last in one SQLite transaction; batched ingestion embeds upfront, stages per-file replacements, and marks files pending when a batch flush fails. Startup chunk health prunes chunks for files not in `indexed`/`warning` using targeted LanceDB deletes instead of a full-table rewrite; fault-injection tests cover embedding, LanceDB, SQLite finalize, batch flush, and repair paths.
- **Concurrency contract** (`backend/rag/context_manager.py`, `conversation.py`, `document_answerer.py`, `tabular_answerer.py`, `service.py`, `backend/api/system.py`, `ingestion.py`, `backend/storage/lancedb_store.py`): async chat/context paths offload SQLite reads/writes, DuckDB catalog selection, context persistence, title/follow-up loading, and model-download hardware probing through `asyncio.to_thread`; `LANCEDB_WRITE_LOCK` now lives in `lancedb_store` and is shared by indexing, purge, startup repair, and index rebuilds while reads use LanceDB snapshot semantics; the process-wide DuckDB lock is documented for all app connections. Tests: `backend/tests/test_concurrency.py` covers shared-lock exclusion and event-loop responsiveness with slow patched store calls.
- **Embedding profile versioning**: deferred; the active embedder is 1024-dim and embedding/extractor version changes already trigger reindexing via `file_inventory` version columns.
- **Legacy cleanup** (`backend/storage/*`, `backend/rag/*`, `backend/ingestion/*`, `backend/config.py`): removed the files mirror table, `chat_sessions.domain_profile`, DuckDB `catalog_version`, legacy tabular/LanceDB schema-card fallbacks, `legacy_table_name`, `chunk_format_version`, `recreate_chunks_table`, `run_lancedb_migrations`, service compatibility re-exports and `select_tabular_schema_cards` wrapper, SSE string coercion (`coerce_event`/`parse_sse_frame`), router legacy label mappings, filter aliases and `utils.is_ignored_path`, `IngestionManager._broadcast`, and `BRIEFCASE_MODE` env fallback. Tests were updated to import helpers from owning modules and yield typed RagEvent fakes.

## Phase 26 Scope (implemented)
- **Phase-scoped ingestion progress** (`backend/ingestion/controller.py`, `watcher.py`, `manager.py`, `backend/api/ingestion.py`): top-level scans now own a `run_id` and an explicit `discovering` / `scanning` / `processing` / `finalizing` phase with its own frozen total and processed count; scan totals come from a fresh folder count and per-folder corrections only update tracker/folder cards. Scans and changed-file processing are separate labelled phases instead of a 100%-then-0% aggregate, and the run stays active through finalisation. `start_batch`/live events, resumed jobs, and retries do not replace active scan counters: the watcher defers live events while a run is active, waits for in-flight live batches before starting a scan, and retries are not counted as completed files. Snapshots include a monotonic `revision`, stable `active_files` (multiple workers no longer clear/share one filename, and each carries per-file `progress`/`stage`), `elapsed_seconds`, `discovered_files`, `queued_files`, `started_at`, and `updated_at`; progress SSE emits a heartbeat every 2 seconds. File ingestion reports stage/file progress from real substeps (hash bytes, parsing, chunk embedding batches, table/search-index/SQLite writes), and the controller folds active-file fractions into the phase percentage so large files visibly advance the bar instead of sitting at 0%. Pause/resume/cancel return the same merged progress snapshot.
- **Frontend progress consumer and UI** (`src/lib/ingestionProgress.ts`, `src/hooks/useBackendOverview.ts`, `src/components/ingestion/IndexingProgress.tsx`, `StatusPill.tsx`, `FolderList.tsx`, `FolderManager.tsx`, `FoldersStep.tsx`, `OnboardingFlow.tsx`, `SettingsDrawer.tsx`): one shared hook/context consumes progress, merges snapshots only when the backend revision is not older, uses polling only as an SSE-quiet fallback, and passes progress/actions into onboarding instead of opening a second progress stream. The UI shows the current phase label and phase-scoped counts (indeterminate ?Finding files?/?Finishing up?, ?Checking library N of M?, ?Updating files N of M?), only the primary active filename, a continuous activity spinner without a pulsing bar or elapsed timer, no ETA/`0:00`, and a reconnecting notice after missed heartbeats. Progress renders once per surface for multi-folder runs; single-folder standalone work such as rescan/retry renders inline inside that folder row using the snapshot's `single_folder` hint (with an active-folder fallback for older payloads), avoiding a new progress card at the top of the list. `StatusPill` handles `error` states and is non-interactive: the header has no Overview popover and no busy status line beside it. Assistant responses render without a background/outline bubble with right-side spacing; while waiting for the first answer token, the spinner/status text appears in the response area rather than as an empty bubble with a separate status line. Onboarding folders refresh through the shared overview. The sidebar has a header-height collapse/expand rail button aligned with the main header, with New chat below that header bar; when collapsed, the rail keeps icon buttons for New chat, Folders, and Settings; folder management and the Connected files browser live in separate tabs of the `FolderManager` modal opened from the sidebar button below New chat; Settings only contains appearance, text size (Small/Medium/Large/Extra Large, persisted locally), and conversation clearing, FolderList asks for confirmation before rescan/retry, and inline folder work hides the rescan button to avoid duplicate spinners.
- **Tests**: `backend/tests/test_controller.py` and `test_ingestion_progress.py` cover frozen phase totals, phase transitions, revision ordering, stable multi-worker active files, retry non-counting, cancellation, deferred live events, and scan-to-processing integration.

## Phase 27 Scope (implemented)
- **Dense-only model tiers** (`backend/hardware/planner.py`, `backend/hardware/model_catalog.json`, `backend/hardware/catalog_sync.py`): removed MoE/hybrid model selection, Qwen3-14B, and other legacy chat entries. The curated catalog is limited to `qwen3.8-27b`, `qwen3.5-9b`, `qwen3.5-4b`, `qwen3.5-2b`, and `qwen3.5-0.8b`. Automatic selection is dense-only: 24 GB+ uses Qwen3.8-27B; 11–23 GB uses Qwen3.5-9B; 7–10 GB and CPU-only use Qwen3.5-4B with smaller fallbacks.
- **Tier policy and headroom**: every plan reserves extra memory headroom (8% for 8 GB+, 5% below) on top of display/compute reserves and picks the highest quant that fits at the minimum context, then the largest context in the fit ladder up to the tier cap without lowering quant. Context caps: 48 GB+ 256K; 32 GB 64K; 24 GB 64K; 16 GB 64K; 12 GB 32K; 8 GB 32K; 6 GB and below 16K; CPU-only 32K. Unified-memory and CPU-only budgets use live available RAM. Plans expose `memory_headroom_gb`, `context_cap`, predicted `gpu_memory_gb`/`ram_memory_gb`, and notes.
- **Reference tiers**: 48 GB Qwen3.8 Q8_0 256K ≈35.76 GB; 32 GB Qwen3.8 Q6_K 64K ≈24.49 GB; 24 GB Qwen3.8 Q4_K_M 64K ≈18.51 GB; 16 GB Qwen3.5-9B Q8_0 64K ≈9.98 GB; 12 GB Qwen3.5-9B Q6_K 32K ≈7.53 GB; 8 GB Qwen3.5-4B Q8_0 32K ≈4.76 GB; 6 GB Qwen3.5-4B Q5_K_M 16K ≈3.24 GB; 4 GB Qwen3.5-2B Q4_K_M 16K ≈1.31 GB; CPU-only Qwen3.5-4B Q8_0 32K ≈4.76 GB RAM.
- **Legacy removal and downloads**: removed hybrid MoE planner fields, `--n-cpu-moe`/`--moe-cache-mib` launch flags, Qwen4 catalog sync overrides, and legacy chat model entries. Setup downloads the newly selected model; the old local Qwen4 GGUF and active-model registry settings were deleted.
- **Debug-only memory warning**: the sidebar memory-pressure card and alert polling are shown only in the `dev` profile; release builds hide the card and skip alert polling. Backend alert and optimize endpoints remain available for diagnostics.
- **Tests**: updated `test_hardware_planner.py`, `test_watchdog.py`, `test_inference.py`, and `test_setup_pipeline.py`; `npm run build` passes.

## Phase 28 Scope (implemented, tabular catalog integrity fix)
- **Prefix-safe table cleanup** (`backend/ingestion/service.py`): `_file_table_names()` matches `tbl_<file_id>_` with an exact Python prefix instead of SQL `LIKE 'tbl_{id}_%'`, whose unescaped underscores matched unrelated table IDs (`tbl_3_%` matched `tbl_358_*`, `tbl_5_%` matched `tbl_52_*`, `tbl_7_%` matched `tbl_74_*`). Re-ingesting a file no longer drops tables belonging to longer file IDs.
- **Startup table repair** (`backend/storage/tabular_catalog.py`): `reconcile_tabular_catalog()` now detects catalog rows whose physical DuckDB table is missing and rebuilds them from `columns_json` + `tabular_rows` (typed insert with VARCHAR fallback), then regenerates same-dataset relationships. Unrecoverable tables mark their files pending for reindex.
- **Missing-table resilience** (`backend/rag/tabular_planner.py`, `backend/rag/entity_resolver.py`): schema cards fall back to stored column metadata when `PRAGMA table_info` fails, and entity hints skip missing tables instead of emitting a misleading “No stored value or column match” instruction.
- **Tests**: `test_tabular_catalog.py` (prefixed-ID reingest/purge isolation, rebuild from catalog rows, relationship recovery) and `test_entity_resolver.py` (missing-table hint guard and repair recovery).

## Phase 29 Scope (implemented, tabular answer cleanup)
- **Plain-language tabular answers** (`backend/rag/tabular_cleanup.py`, `backend/rag/tabular_answerer.py`): SQL results are formatted through a cleanup pass before the `token` event instead of emitting "SQL result for / Columns / key=value" scaffolding. The deterministic fallback humanizes column labels, formats values, names the source file, and keeps citations readable; when the local LLM is enabled, a no-thinking cleanup call rewrites the result into 1-3 plain sentences (cancel-aware, 30 s timeout). Cleanup output is validated to use only allowed numbers/values, avoid SQL/database wording and refusals, and preserve the exact citation marker; failures fall back to the deterministic formatter.
- **Tests**: `backend/tests/test_tabular_answer_cleanup.py` covers deterministic formatting, LLM cleanup with citation preservation, invented-value rejection, failure/wrong-citation fallback, and the wired `_stream_tabular` token output; `test_rag_sql.py` update covers the extra cleanup call.

## Phase 30 Scope (implemented, model guidance audit hardening)
- **Model/context tiers unchanged after feasibility audit**: reviewed external local-RAG tier recommendations against the catalog and planner math and kept every current tier (6 GB Qwen3.5-4B Q5_K_M 16K, 8 GB Qwen3.5-4B Q8_0 32K, 12 GB Qwen3.5-9B Q6_K 32K, 16 GB Qwen3.5-9B Q8_0 64K, 24 GB Qwen3.8-27B Q4_K_M 64K, 32 GB Qwen3.8-27B Q6_K 64K, 48 GB+ Qwen3.8-27B Q8_0 256K q8_0 KV; CPU-only Qwen3.5-4B Q8_0 32K). Context tightening did not fund a quantization step under the existing display/compute/headroom reserves: 24 GB Qwen3.8 Q5_K_M at 32K needs 20.69 GB vs 19.73 GB safe budget (even 8K needs 19.89); 32 GB Q8_0 at 32K needs 28.32 vs 27.09; 12 GB Q8_0 at 16K needs 9.19 vs 8.69; 6 GB Q6_K at 8K needs 3.47 vs 3.35. Qwen3.8 catalog metadata confirms hybrid attention (KV on 16 of 64 layers + 48 Gated DeltaNet layers, recurrent state 0.14 GB). Tabular prompts were confirmed bounded (`sql_prompt.py` budgets schema cards against `n_ctx`; cleanup receives at most 10 deduped rows).
- **Evidence cap and thinking reserve** (`backend/rag/context_manager.py`): Zone D ephemeral evidence is capped at `MAX_EVIDENCE_TOKENS = 32768` and budgeted as `n_ctx - used_tokens - response_reserve`, where `response_reserve = max(10% of n_ctx, min(2400, 25% of n_ctx))`. This keeps system prompts, conversation history and full-thinking output headroom intact on long multi-turn sessions while removing the previous floor that could over-allocate evidence at large contexts. Tests in `test_context_manager.py` cover 262K evidence saturation and normal evidence with no truncation.
- **Generation tuning and flash-attention guard**: `general_business` preset temperature lowered from 0.3 to 0.2 (all presets now <= 0.2); `test_rag_prompts.py` asserts the cap. `test_inference.py` asserts a default `ServerLaunchConfig` still emits `-fa on` so the tight 6 GB/12 GB compute-buffer margins never regress.
- **Tests**: `test_context_manager.py`, `test_inference.py`, `test_rag_prompts.py`, and `test_question_driven_tuning.py` pass.

## Phase 31 Scope (implemented, answer retry removal)
- **Answer retry removed** (`backend/rag/document_answerer.py`, `backend/rag/service.py`, `backend/api/chat.py`, `src/hooks/useChatController.ts`, `src/components/chat/ChatMessageList.tsx`, `src/App.tsx`): removed the failed-answer Retry button and prompt tracking, the `retryable` done-event flag and "You can retry" wording, and the automatic second-pass generation retry when a first pass returned no answer. Failed assistant replies still show their error message without a retry action; empty generations fall back to the grounded refusal.
- **Tests**: `backend/tests/test_answer_failure.py` (renamed from `test_retry_failure.py`) and `test_rag_events_contract.py` assert failed/empty generations emit non-retryable done events without persisting partial turns, and that an empty generation runs the model once.

## Phase 32 Scope (implemented, p31 latency and tabular/abstention fixes)
- **Direct-lookup latency** (`backend/rag/thinking.py`, `backend/rag/service.py`, `backend/rag/document_answerer.py`): standard `DIRECT_LOOKUP` thinking is always `off`; `effort="deep"` still forces full thinking. Done events for generated document answers include `finish_reason`, `thinking_chars`, and `empty_answer`.
- **Compact single-row SQL cleanup** (`backend/rag/tabular_cleanup.py`, `backend/rag/tabular_answerer.py`): single-row results use a compact single-row cleanup prompt with a 128-token cap; multi-row results keep the 320-token cleanup prompt; both fall back to the deterministic plain-language formatter on failure or validation errors. Tabular done events include `cleanup_seconds`, and eval records also track `finish_reason`, `empty_answer`, `cleanup_seconds`, and estimated thinking tokens.
- **Schema rendering and entity hints** (`backend/rag/sql_prompt.py`, `backend/rag/sql_tool.py`, `backend/rag/tabular_planner.py`, `backend/rag/entity_resolver.py`): compact schema cards and planner cards render the canonical DuckDB column first with the source header as metadata (`c_2019 (VARCHAR, source header "2019")`); generic entity-hint stopwords block words like work/permit/status; related field values are labeled filter context only; zero-return guidance was replaced with `NO_MATCH`; non-unique identifier matches clear row IDs and request descriptive/address disambiguation.
- **Table/dataset selection and promotion** (`backend/rag/tabular_planner.py`, `backend/rag/tabular_answerer.py`): explicit table identity token matching prevents sending unrelated permit tables from one shared dataset, join expansion only follows high-confidence relationships, the broad `has_cue -> all datasets` expansion was removed (single-dataset fallback only when no scored candidates exist), and `match_indexed_tabular_tables` rejects explanatory why/how prose and requires explicit/record/analytical evidence.
- **SQL validation, repair, and formatting** (`backend/rag/sql_tool.py`, `backend/rag/tabular_answerer.py`, `backend/rag/sql_prompt.py`): rejects constant-only SELECTs and numeric-to-VARCHAR casts, retries empty identifier-plus-description queries with identifier-only WHERE filters, retries NO_MATCH once when resolved entity matches exist, no longer accepts empty repair results when the original attempt failed, adds denominator/total-row and multi-period combined-total guidance, and normalizes numeric strings (including magnitude sign and currency/percent formatting).
- **Abstention detection and answer policy** (`backend/rag/grounding.py`, `data/eval/run_benchmark.py`, `backend/rag/answer_policy.py`): plural refusal patterns (`do/did not contain/mention/...`) are recognized in product and eval; common policy adds relation-direction and near-miss attribute rules.
- **Tests**: 412 backend tests and `npm run build` pass; no benchmark run was performed.

## API Contracts (Phase 1/2/3/4/5/6/7/8/9/10/11/13/15/16/18/19/20/21/22/23/24/25/26/27/28/29/30/31/32)
- GET /health -> { "status": "ok" }
- GET /api/system/config -> effective runtime config resolved from project-root `app_config.json` by profile (`dev`/`build`) and OS (`windows`/`macos`/`linux`), plus env overrides.
- GET /api/dev/test-cases -> dev-only eval test cases grouped by domain from `data/eval/*/test_cases.json` (404 unless `test_case_selection` is enabled).
- GET /api/system/hardware -> hardware probe + `hardware_plan` (device match, dense Qwen model/quant/context, memory headroom, predicted VRAM/RAM, residency policy, notes).
- GET /api/system/models/status -> loaded model/server status, active model metadata, download snapshot, context size, offload verification, mutex state.
- GET /api/system/diagnostics -> diagnostics payload (hardware, models, indexing, retrieval, and component `health`).
- POST /api/system/models/download -> start/derive recommended GGUF download (chunked/resume-capable).
- GET /api/system/models/download/status -> current model download progress snapshot.
- GET /api/system/models/download/progress -> SSE download progress (`downloaded_bytes`, `total_bytes`, `speed_mbps`, `eta_seconds`, `percent`, `status`).
- GET /api/system/alerts -> active runtime alerts + watchdog metrics.
- GET /api/system/alerts/events -> 	ext/event-stream alert snapshots.
- POST /api/system/alerts/optimize -> memory optimization/restart action result.
- GET /api/system/settings / POST /api/system/settings -> app settings (onboarding, model source dir, user profile, indexing mode). Workspace/domain profile is no longer a setting; tuning is derived per question by the intent router.
- POST /api/system/cache/clear -> clear chat sessions/messages/summaries and local warning cache.
- GET /api/folders / POST /api/folders / POST /api/folders/batch / DELETE /api/folders/{id} / POST /api/folders/{id}/rescan -> watched folder management (folders include `file_count`; rescan resets errored files and schedules a rescan).
- GET /api/ingestion/status / GET /api/ingestion/warnings / GET /api/ingestion/events / GET /api/ingestion/progress -> ingestion progress, per-folder counts, and warnings. Progress SSE emits revisioned phase-scoped snapshots (`status`, `phase`, `total_files`, `processed_files`, `current_file`, `active_files`, `discovered_files`, `queued_files`, `elapsed_seconds`, `percent`, `active_folder`, `revision`, `run_id`) plus a heartbeat event every 2 seconds while the stream is open.
- POST /api/ingestion/pause / POST /api/ingestion/resume / POST /api/ingestion/cancel -> lifecycle controls for the active indexing batch.
- POST /api/folders/remove body { "path": "..." } -> purge watched folder by path (same cascade as DELETE /api/folders/{id}).
- GET /api/files/content / GET /api/files/preview -> local file content/preview for citation viewer.
- GET /api/files/inventory?query=&folder_id=&status=&limit=&offset= -> connected-file inventory/search used by the Connected Files browser.
- POST /api/chat body { "message": "...", "session_id"?: number, "filters"?: {...}, "request_id"?: "...", "effort"?: "standard"|"deep" } -> text/event-stream with route/scope/retrieval/status/thinking/token/citations/verification/confidence/sql/sql_attempt/sql_diagnostics/sql_result/done events (route includes intent, thinking_enabled, thinking_level, effort, domain_hint, filters, reason, meta_kind; scope reports chosen dataset_id/dataset_root/dataset_label/selection_reason/allowed tables/entity_hints; retrieval carries query/thinking_level/reranker_backend/chunk-file ids/refusal/best rerank/threshold; sql events as before; verification carries mode/stage/verdict/escalated/reasons/llm_verdict; confidence carries level/score/abstained/signals; done carries cancelled when stopped, refused, error on transient failure, finish_reason/thinking_chars/empty_answer on generated document answers, cleanup_seconds on tabular answers, fallback_blocked on analytical SQL refusal; failed turns are not persisted). Chat remains available while indexing is active; ingestion heavy work yields via chat priority.
- POST /api/chat/cancel body { "request_id": "..." } -> cancels an in-flight chat stream, stops upstream llama-server streaming, and skips persisting the partial turn.

## Windows Process Management Rules
- Backend is launched as a Tauri-managed child process (sidecar pattern). No detached orphan processes.
- On Windows, llama-server MUST be assigned to a Win32 Job Object configured with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE.
- On macOS/Linux, llama-server runs in its own POSIX process group/session with `start_new_session=True` so stop kills the entire process group (Linux also sets a parent-death signal via `prctl`).
- Resolve llama-server binary names dynamically: `llama-server.exe` on Windows, `llama-server` on Unix.
- On backend shutdown, stop inference supervisor first (terminate job/process), then close DB handles.
- GPU-heavy jobs (OCR/VLM/embedding ingestion on GPU) must acquire GPU Job Mutex in non-chat mode; chat acquires priority lock and signals ingestion to pause.
- In-flight chat turns set the process-wide chat-priority flag (`backend/inference/chat_priority.py`); VLM captions and multi-text embedding batches wait for chat to become idle, while single-query chat embeddings proceed.

## Dev Commands
### Backend
`powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd ..
.\backend\.venv\Scripts\python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
`

### Frontend
`powershell
npm install
npm run dev
`

### Tauri (Windows)
`powershell
npm install
npm run tauri dev
`

## Tests
`powershell
cd <project-root>
.\backend\.venv\Scripts\python -m pytest backend/tests -q
npm run build
`

## Notes
- Runtime configuration lives in project-root `app_config.json` (`os` overrides + `dev`/`build` profiles; Tauri passes `BRIEFCASE_PROFILE` and `BRIEFCASE_CONFIG`). The legacy `dev_config.json` was removed. In dev, `test_case_selection` enables a chat picker backed by `data/eval/*/test_cases.json` so evaluation questions do not need manual copy/paste. Verification settings: `verification_mode` (`off`/`shadow`/`enforce`), `verification_llm_timeout_s`, `verification_max_evidence_chars`.
- All inference/model execution is local. No cloud APIs.
- The app is a single source-grounded experience: it answers only from connected files (or refuses); social/app-help turns are deterministic `META` replies, never general model answers. There are no user-facing modes, handoff flows, or workspaces.
- Hardware tiers are dense-only and capacity-based: Qwen3.8-27B at 24 GB+, Qwen3.5-9B at 11–23 GB, Qwen3.5-4B at 7–10 GB or CPU-only, with Qwen3.5-2B/0.8B fallbacks. Qwen3-14B and MoE/hybrid selection are not auto-selected. Plans reserve extra headroom and use the largest context that fits up to each tier cap (48 GB+ 256K, 32 GB 64K, 24 GB 64K, 16 GB 64K, 12/8 GB 32K, below 8 GB/CPU 16–32K).
- Balanced indexing uses the local semantic embedder for known hardware tiers; hashed embeddings are an explicit `fast`/degraded fallback surfaced via `embedding_status()`.
- Tabular ingestion stores source headers and typed DuckDB columns when values fit, falling back to VARCHAR per table on malformed/mixed data; SQL execution is limited to the selected schema tables and cannot use file-reader table functions. Synthea-style CSV tables join on shared identifier columns (for example `patients.id`, `encounters.patient`, `encounters.id`, `conditions.encounter`); FHIR R4 bundles are indexed as clean patient-summary/encounter/clinical-note blocks rather than flattened tables.
- Reranking uses the catalog `reranker` entries. Plans without GPU headroom run the ONNX cross-encoder (MiniLM) on the CPU; high-memory plans with enough leftover VRAM run Qwen3-Reranker-0.6B GGUF through `llama-server --rerank` on the GPU (`reranker_backend: llama_rerank`). Until the model files are present, or when a query or passage is mainly non-Latin script under an English-only model, the lexical `LocalReranker` is used. The refusal threshold comes from the catalog entry for cross-encoder scores (MiniLM 0.02, Qwen3 0.1) and from the domain preset for lexical scores; the scales are not interchangeable.
- Eval domains: `explicit_abstention`, `multihop_reasoning`, `real_estate_trades`, `healthcare`, `clinic_info`, `accounting_finance`, `legal_compliance`, `general_business` (25 cases each; `clinic_info` is separate from `healthcare`). Run clean domain baselines with `--rebuild-stores`; isolated mode copies all three runtime stores so eval runs never share tables or mutate user data.
- Tabular datasets are scoped by `dataset_root`/`dataset_id` stored in the DuckDB catalog. Native spreadsheets/CSV/JSON remain directory-scoped; document-extracted tables (`.txt`/`.md`/HTML/DOCX/PPTX/ODT/RTF/PDF/OCR) are scoped to their source document so heterogeneous statements in one folder never merge. Tables from different dataset roots are never mixed in one SQL allowlist; ambiguous collection questions auto-pick the top-ranked collection only when relevance evidence is strong (no clarification UI), otherwise the query falls back to document retrieval, and explicit `filters.dataset_id` selects a collection. Document-table extraction caps are configurable (`BRIEFCASE_MAX_TABLE_ROWS`, `BRIEFCASE_MAX_TABLE_COLUMNS`, `BRIEFCASE_MAX_TABLES_PER_DOC`, `BRIEFCASE_MAX_TABLE_PAGES`, `BRIEFCASE_PDF_TABLE_TIMEOUT_S`). Document-embedded tables are also extracted from low-text/scanned PDF pages and table images when OCR is available.
- The application is free and unlocked; do not add licensing, billing, revenue gates, or payment screens.
- Pre-staged models may be loaded from local folder/USB (e.g. bin/llama/models or user-configured path).
- Phase 2 parser dependencies are optional in some environments (faster-whisper/py7zr); code paths include graceful fallbacks and warnings.
- Phase 3/4 LLM-dependent paths are designed for local llama-server but include fallbacks/mocks in tests.
- Keep this document updated in every phase.
