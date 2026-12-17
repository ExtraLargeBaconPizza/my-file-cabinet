# MyFileCabiNet: Company-Scale Ingestion, Extraction, and GPU Acceleration Plan

## Goals and defaults

- **Target:** company file shares / full drives with tens of thousands to millions of files, mixed formats, frequent incremental changes, and limited VRAM.
- **Constraints:** local-only, no cloud APIs, Windows-first, works without optional models/dependencies, chat remains usable when idle.
- **Default strategy:**
  - Extract text first, run OCR/VLM only where needed.
  - Use CPU parallel workers for text parsing/OCR; use GPU for VLM captioning and optional semantic embeddings.
  - Unload the chat LLM during heavy indexing; disable chat while processing (already started).
  - Keep the existing hashed embedder as a zero-download fallback; add `Qwen3-Embedding-0.6B` as an optional quality embedder.

---

## 1. Scalable ingestion core (do first, biggest impact)

**Problems today:** single worker thread, in-memory queue, synchronous folder counting, full inventory scans for folder stats/reconcile, per-file SQLite/DuckDB opens and commits, no crash resume.

### Changes

- **Persistent job queue in SQLite**
  - Add `ingestion_jobs` keyed by path with state (`queued`, `extracting`, `ocr`, `embedding`, `done`, `error`), priority, attempts, stage, next retry, timestamps.
  - On startup, requeue stale `processing` jobs; allow resume after crash/restart.
- **Bounded stage scheduler**
  - Replace the single sequential loop with stage queues and worker pools:
    - Discovery/reconcile worker
    - CPU extraction pool for text/docs/spreadsheets/email
    - OCR pool (CPU Tesseract or pluggable engine)
    - Single-flight GPU lane for VLM/GPU OCR
    - Embedding lane (batched, optional GPU)
    - Writer/batcher for SQLite/LanceDB/DuckDB
  - Backpressure limits memory and keeps UI responsive.
- **Streaming folder discovery**
  - Rework `iter_allowed_files`/`Reconciler` to stream using `os.scandir` and commit in batches instead of loading all rows/files.
  - `POST /api/folders` and `/batch` should return immediately after registering folders and scheduling scans; remove synchronous `count_folder_files` from the request path.
  - Handle overlapping watched roots, reparse points/symlinks without loops, permission errors as structured warnings, locked files with existing retry backoff.
  - Skip or flag cloud-only placeholders (OneDrive/SharePoint) instead of forcing download, and handle offline/removable drives gracefully.
- **Incremental reconciliation**
  - Stat-based fast path (`size` + `mtime`) before hashing; parallel hash worker pool for changed/new files.
  - Optional content-hash deduplication across duplicate files while keeping path-specific citations.
  - Optimize folder queries: stop loading all `file_inventory` rows on every `/api/folders` poll; use indexed `folder_id`/prefix queries and cached aggregate counts.
- **Batched persistence**
  - SQLite: batched transactions for inventory/entity links; reduce per-file commits.
  - DuckDB: shared per-batch connection; only touch DuckDB when tables exist or may exist.
  - LanceDB: extend existing `ChunkWriteBatcher`; larger row batches, final flush, periodic index/compaction; vector/FTS index refresh after drains.
- **Progress model**
  - Extend `IngestionProgress` with phases: `discovering`, `reconciling`, `extracting`, `ocr`, `captioning`, `embedding`, `writing`, `finishing`.
  - Add bytes processed, counts by type, successes/skipped/warnings/errors, OCR pages/captions, current file/stage, sliding-window ETA.
  - Throttle SSE updates (~5–10 Hz); progress endpoint should use event payloads rather than re-deriving only controller state.
  - Keep pause/resume/cancel; support retry failed and resumable pending work.

**Key files:** `backend/ingestion/watcher.py`, `controller.py`, `manager.py`, `reconciler.py`, `service.py`, `indexer.py`, `backend/storage/sqlite_store.py`, `lancedb_store.py`, `duckdb_store.py`, `backend/api/ingestion.py`.

---

## 2. Format-aware extraction and GPU OCR/VLM

### Problems today

- `DoclingParser` creates a new `DocumentConverter` per file.
- `ImageParser` probes Tesseract per image, uses CPU OCR only, and the VLM hook is never wired.
- Scanned PDFs are not OCR'd; the pypdf fallback only emits placeholders/warnings.
- Parser and model instances are not reused across files.

### Changes

- **Format classifier/router**
  - Extension + MIME/magic sniffing: text-like, PDF, Office, image, scanned PDF, email/archive, tabular, audio, unknown.
  - Cache parser instances and expensive resources per worker (Docling converter, OCR engine probe, VLM client).
- **PDF strategy**
  - Text-layer first: extract with lightweight PDF reader, detect low-text/scanned pages.
  - Route only low-text pages to OCR/VLM; keep page numbers/bboxes/section metadata.
  - Use Docling cached converter for layout/table-heavy documents where installed; allow CPU/GPU device configuration if supported.
- **Images and scans**
  - Wire `vlm_captioner` from ingestion through `ParserRegistry` to `ImageParser`.
  - Fast CPU OCR/tesseract in parallel; for sparse OCR use on-demand GPU VLM captioning (catalog Qwen3-VL 2B/4B) batched across images/pages.
  - Load VLM once per batch, run through GPU job permit, unload when idle or when chat resumes; keep chat LLM suspended during bulk work.
- **Extraction cache**
  - Cache extracted blocks/OCR text/captions keyed by `sha256 + extractor version + OCR/VLM model version`.
  - Allows fast rescans, embedding-model changes without re-OCR, and crash recovery.
- **Structured warnings/errors**
  - Replace plain warning strings with structured records (`path`, `stage`, `code`, `message`, retryable) plus UI summary counts.
- **Limits and guards**
  - Page/image caps, max file size/timeouts per file, zip-bomb limits already present; isolate poison files so one bad file cannot stall a batch.

**Key files:** `backend/ingestion/parsers/*`, `service.py`, new `ingestion/ocr.py` / `ingestion/vlm.py` / `ingestion/extraction_cache.py`, `backend/inference/manager.py`, `llama_server.py`, hardware/watchdog integration.

---

## 3. Optional GPU embeddings and retrieval quality

- **Embedding options**
  - Default: current deterministic CPU hashed embedder (fast, zero download).
  - Optional quality mode: `Qwen3-Embedding-0.6B` Q8_0 GGUF (~650 MB, 1024-dim, matches current LanceDB schema).
  - Larger `Qwen3-Embedding-4B` only as a future tier with explicit schema migration/VRAM budget.
- **Pipeline placement**
  - Decouple extraction/chunking from embedding: write chunk drafts first, then batch-embed after extraction so GPU is used efficiently and isn't shared with OCR/VLM.
  - Batch chunks across files (e.g., 64–256 depending on VRAM), write to LanceDB in bulk.
  - Track embedding model/version per file/chunk; changing models triggers background re-embed, not full re-extraction (uses extraction cache).
- **Lifecycle**
  - Managed embedding server (llama.cpp embeddings endpoint) with explicit VRAM budget, GPU job permit, and unload policy.
  - During bulk indexing: unload chat LLM, run OCR/VLM/embedding in controlled GPU lanes.
  - Query time: keep small embedder resident if safe VRAM allows, otherwise fall back to CPU query embedding or hashed mode; document the tradeoff.
- **Retrieval**
  - Keep hybrid BM25 + vector + reranker; add evaluation corpus tests so semantic mode visibly improves recall without regressions.
  - Versioned `chunks` index or atomic migration so an in-progress re-embed doesn't corrupt the active index.

**Key files:** `backend/ingestion/indexer.py`, `service.py`, `backend/rag/retriever.py`, `backend/inference/manager.py`, `downloader.py`, `backend/api/system.py`, `backend/storage/lancedb_store.py`.

---

## 4. UI/UX and operations

- **Onboarding/folder step**
  - Add folder returns instantly; show "Discovering files..." with live counts instead of blocking on a synchronous folder count.
  - Folder cards show queue/current stage and progress; Overview shows phase-based breakdown and warnings/errors.
  - Add `Retry failed`, `Rescan`, and accurate `Pause/Resume/Cancel`.
- **Chat gating**
  - Already disabled during processing/paused with backend HTTP 409; keep clear messaging and show when chat becomes available.
  - Optional future mode: allow chat on existing index while low-priority background indexing continues (not first pass).
- **Settings**
  - Indexing mode: `Fast` (hash embeddings, CPU OCR), `Balanced` (GPU OCR/VLM, CPU/hash embeddings), `Quality` (GPU VLM + GPU embeddings).
  - Show GPU/model/VRAM status, downloaded optional models, and local-only privacy note.
- **Diagnostics**
  - Local log/export of warnings/errors by stage, folder stats, throughput, skipped/cloud-only files.

**Key files:** `src/components/folders/FolderList.tsx`, `src/components/ingestion/IndexingProgress.tsx`, `src/components/layout/StatusPill.tsx`, `src/App.tsx`, `SettingsDrawer.tsx`, `src/lib/api.ts`.

---

## 5. Hardening, tests, and acceptance criteria

### Tests/benchmarks

- Unit: scheduler state transitions/retries, persistent queue resume, streaming scan, batched writes, extraction cache invalidation, OCR/VLM fallback, GPU unload/reload, progress snapshots.
- Synthetic benchmark suite:
  - 50k small files
  - 2k mixed PDFs (text + scanned)
  - 500 images
  - 500 spreadsheets/emails
  - Measure files/sec, pages/sec, RAM/VRAM, UI responsiveness, pause/cancel/resume, incremental rescan time.
- Integration with fake OCR/VLM/embedding servers for CI; real model tests gated by env/hardware.

### Acceptance criteria

- Adding a 100k-file tree returns immediately and shows progress within ~1s.
- Unchanged rescan uses stat fast path and does not reparse/re-embed.
- Active processing can be paused, resumed, cancelled, and survives app restart without duplicating or losing files.
- Memory/VRAM usage stays bounded; one corrupt/locked file never stalls the queue.
- Scanned PDFs and sparse-OCR images are OCR/VLM-searchable on systems with the optional components; clear structured warnings otherwise.
- Chat is blocked with a clear message during processing and resumes normally afterward.
- GPU chat model is unloaded during bulk work and correctly reloaded on next chat.

---

### Suggested implementation order

1. Phase 1 ingestion core + streaming scan + persistent queue + progress/UX.
2. Phase 2 extraction routing, cached parsers, OCR/VLM wiring, extraction cache.
3. Phase 3 optional GPU embeddings + re-embed/versioning + retrieval evaluation.
4. Phase 4 corporate-filesystem hardening, benchmarks, settings/diagnostics polish.

### Defaults

- Hash embeddings on by default; GPU VLM/OCR on demand; optional GPU embeddings as a quality mode.
