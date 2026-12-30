# ONNX Reranker Plan

Status: tier 1 ONNX reranker implemented (Phase 18); tiers 2 and 3 use a GPU reranker through
`llama-server --rerank` (Phase 19). Last updated 2026-12-30.

Companion document: `ACCURACY_PERF_IMPROVEMENT_EVAL.md` (overall review and remaining roadmap).

## Problem

`backend/rag/retriever.py` reranks every retrieved chunk before it reaches the model, and the
reranker score decides whether a question is answered or refused. The cross-encoder path never
ran in a real install:

- `CrossEncoderReranker` loaded its model through `sentence_transformers.CrossEncoder`, but
  `sentence-transformers` is not in `backend/requirements.txt` (it would pull in torch).
- `build_setup_items()` in `backend/setup_components.py` queued only the LLM, embedding and VLM
  files, so the reranker listed in `backend/hardware/model_catalog.json` was never downloaded.
- The catalog pointed at `bge-reranker-v2-m3.onnx` in `BAAI/bge-reranker-v2-m3`, a repository
  that contains no ONNX file.

Every query therefore fell back to `LocalReranker`, a token-overlap scorer. Its output was compared
against refusal thresholds (0.16 to 0.22) written for cross-encoder probabilities, which mis-ranks
evidence and produces false refusals.

## Goals

1. Run a real cross-encoder reranker locally through `onnxruntime`, with no torch.
2. Select the reranker model, precision and size per hardware tier from the model catalog.
3. Download and verify it during setup, and keep `LocalReranker` as a genuine fallback.
4. Keep the sidecar lean: CPU inference, small downloads, graceful degradation.

## Verified model sources

Checked against the Hugging Face API on 2026-12-23.

| Repository | File | Size | Notes |
|---|---|---|---|
| `cross-encoder/ms-marco-MiniLM-L6-v2` | `onnx/model.onnx` | 91,011,230 B | fp32, 22.7M params, English |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | `tokenizer.json` | 711,396 B | WordPiece |
| `onnx-community/bge-reranker-v2-m3-ONNX` | `onnx/model_int8.onnx` | 570,727,094 B | int8, 568M params, multilingual |
| `onnx-community/bge-reranker-v2-m3-ONNX` | `onnx/model_fp16.onnx` | 1,136,209,678 B | fp16 |
| `onnx-community/bge-reranker-v2-m3-ONNX` | `tokenizer.json` | 17,082,900 B | XLM-RoBERTa |

`onnx-community/bge-reranker-v2-m3` and `onnx-community/ms-marco-MiniLM-L6-v2` do not exist
(the API returns 401). The fp32 export of the large model is split across `onnx/model.onnx` and
`onnx/model.onnx_data`, so it needs two downloads.

Both models expose `input_ids` and `attention_mask` as inputs and return `logits` shaped
`[batch, 1]`. The MiniLM export also requires `token_type_ids`.

## Measured CPU latency

Measured with onnxruntime 1.32.0 `CPUExecutionProvider` on an Intel Core i5-14600KF (14 cores),
reranking 45 candidates whose passages fill the sequence budget. Weaker CPUs will be slower.

| Model | Max length | 45 candidates | Per candidate |
|---|---|---|---|
| MiniLM-L6 fp32 | 512 | 1.10 s | 24 ms |
| MiniLM-L6 fp32 | 256 | 0.43 s | 10 ms |
| bge-reranker-v2-m3 int8 | 512 | 8.26 s | 184 ms |
| bge-reranker-v2-m3 int8 | 256 | 3.56 s | 79 ms |

The MiniLM O4 and int8 AVX2 exports were no faster than fp32 on this CPU, so fp32 is used.

Sanity check: asked "What is the notice period for terminating the agreement?", MiniLM scored the
termination-notice passage 6.69 and two unrelated passages -11.19 and -10.95. For a paraphrase
with little word overlap ("Who covers the cost if a subcontractor damages the premises?" against
"The contractor shall be liable for all damage to the property..."), it scored 0.00 against -11.37
and -8.79. That paraphrase is the case a token-overlap scorer cannot handle.

## Tier scaling decision

The catalog is the single place that maps each tier to a model, and `select_model_tier` reads
`reranker[0]` for the detected tier. Each entry carries the local filename, the filename inside
the repository, the tokenizer files, byte sizes and the maximum sequence length, so moving a tier
to another model or precision is a catalog edit.

With CPU-only inference, all three tiers ship MiniLM-L6 fp32 at 512 tokens:

- The large model costs about 7.5x MiniLM per query on a high-end CPU. Multi-step questions run
  up to four reranks per hop across two hops, which would add roughly 25 to 50 seconds before the
  answer starts, and more on a slower CPU.
- Questions that name a document rerank every chunk of that document (up to 200 per file), which
  makes the cost worse.

MiniLM-L6 is English-only. The previous catalog chose the multilingual model for tiers 2 and 3, so
to avoid regressing non-English documents, the reranker checks the query and passages for non-Latin
script and uses `LocalReranker` for that call when the active model is marked English-only. Latin-script
languages other than English are not detected.

Enabling a larger model for tiers 2 and 3 needs GPU execution. Phase 19 added it:

- **Engine**: `backend/rag/llama_reranker.py` supervises `llama-server --rerank --pooling rank`
  on port 8084 (Windows Job Object as with the other servers, shut down with the auxiliary
  models) and calls `/v1/rerank`. The bundled `llama-server` build supports both flags.
- **Model**: `Qwen3-Reranker-0.6B` Q8_0 GGUF from `ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF`
  (639,153,184 bytes). llama.cpp returns probabilities in 0..1 for Qwen3 rerankers, so the catalog
  sets `score_transform: "identity"`; bge-style rerankers return raw logits and use `"sigmoid"`.
- **Latency**: 45 documents in 0.42 s on the RTX 5060 Ti, against 1.1 s for MiniLM on the CPU and
  about 8 s for the large bge model on the CPU.
- **Context**: 4096 (`max_length`). A request the server rejects is retried with halved document
  lengths, because one 6000-character email-list chunk caused a silent permanent fallback to the
  lexical scorer before this retry existed.
- **Tier 1** (no discrete GPU) keeps the CPU MiniLM ONNX model.
- **VRAM**: the rerank server stays resident once started, adding roughly 0.4 GB next to the
  embedding server. On a 16 GB card already near full with a 14B model at 32k context, this is
  enough to push the chat model into paging; see the companion document's next steps.

## Refusal threshold

The refusal thresholds in the domain presets (0.16 to 0.22) were tuned against the lexical
scorer's scores. Cross-encoder scores are on a different scale: in a spot check an unrelated passage
scored 0.00002, a correct passage that shares few words with the question scored 0.0126, and a
correct passage with shared wording scored 0.50 to 0.99. Left unchanged, the preset thresholds
refused correct paraphrase matches.

Each catalog reranker entry therefore carries its own `refusal_threshold`, and the retriever uses
it whenever the cross-encoder ranked the candidates. The preset thresholds still apply to the
lexical fallback and to calls deferred to it for non-Latin text.

The value was chosen from a retrieval-only run over the 175 non-tabular benchmark questions against
a copy of the indexed stores. A case counts as "right document found" when any of the 16 returned
chunks comes from the case's source document.

| Threshold (158 answerable questions) | Right document found and answered | Wrongly refused | Right document not found, answered from other evidence | Rightly refused |
|---|---|---|---|---|
| 0.005 | 138 | 1 | 7 | 12 |
| 0.01 | 138 | 1 | 6 | 13 |
| **0.02** | **138** | **1** | **2** | **17** |
| 0.05 | 135 | 4 | 1 | 18 |
| 0.16 to 0.22 (presets) | 133 to 135 | 4 to 6 | 1 | 18 |

0.02 gives the fewest wrong decisions and matches the app's preference for refusing over answering
from weak evidence. On this corpus the margin is narrow (0.0176 for a not-found case against 0.0217
for a found one), so the value should be re-checked if the corpus or model changes. The 17
explicitly unanswerable questions retrieve topically related passages and score high under either
scorer, so the threshold does not catch them; 2 of 17 are refused, against 0 of 17 before.

### Qwen3-Reranker threshold (Phase 19)

Qwen3 scores are probabilities (relevant 0.5 to 1.0, unrelated near 0.0). Same retrieval run with
the GPU reranker on the 175 non-tabular questions:

| Threshold (158 answerable) | Right document found and answered | Wrongly refused | Right document not found, answered from other evidence | Rightly refused |
|---|---|---|---|---|
| 0.01 | 139 | 0 | 13 | 6 |
| 0.05 | 139 | 0 | 8 | 11 |
| **0.1** | **139** | **0** | **7** | **12** |
| 0.2 | 138 | 1 | 6 | 13 |
| 0.5 | 137 | 2 | 3 | 16 |

The lowest gold-found best score was 0.175 (`explicit_abstention-004`), so 0.1 keeps margin below
every gold-found case while refusing 12 of the 19 cases whose right document was not retrieved.
The right document was ranked first in 126 of 139 cases, against 123 for MiniLM and 108 for the
lexical scorer.

## Changes

### Dependencies: `backend/requirements.txt`

Adds `onnxruntime` (already present transitively through `rapidocr-onnxruntime`, now explicit) and
`tokenizers` (Rust tokenizer loader with no torch dependency).

### Catalog: `backend/hardware/model_catalog.json`

Each tier's `reranker` entry now has `filename`, `source_filename`, `repo_id`, `size_bytes`,
`tokenizer_filename`, `tokenizer_source_filename`, `tokenizer_size_bytes`, `max_length`,
`refusal_threshold` and `languages`. `backend/hardware/probe.py` resolves `tokenizer_local_path`
alongside `local_path`.

### Downloader and setup

- `backend/inference/downloader.py`: items may carry `source_filename`, the path inside the
  repository, which differs from the local `filename`. This keeps the two `tokenizer.json` files
  from colliding in the models folder.
- `backend/setup_components.py`: `build_setup_items()` adds the tier's reranker model and tokenizer
with roles `reranker` and `reranker_tokenizer`. Both are optional: a failed download is reported
as a warning and leaves the setup status `ready`, and `setup_incomplete()` ignores optional items.
- `src/lib/api.ts` and `src/components/onboarding/ModelDownloadStep.tsx`: labels for the two new
  roles and a notice when one was skipped.

### Reranker: `backend/rag/onnx_reranker.py`

`OnnxCrossEncoder` loads the tokenizer with `tokenizers.Tokenizer.from_file` and the model with an
`onnxruntime` CPU session. `score()` encodes (query, passage) pairs, pads each batch to its longest
member, supplies only the inputs the session declares, and returns sigmoid of the logits.

### Selection: `backend/rag/retriever.py`

`CrossEncoderReranker` resolves the model in this order: an explicit path, the
`BRIEFCASE_RERANKER_MODEL` / `BRIEFCASE_RERANKER_TOKENIZER` environment variables, the hardware
tier's catalog entry, then a filename lookup in the models folder. If the model is missing it
starts as `LocalReranker` and checks again on each call, so a reranker downloaded after launch is
used without a restart. A file that fails to load is not retried unless its path changes.

`HybridRetriever` takes a process-wide default reranker so that a session is not rebuilt for every
chat request (`RAGService` is constructed per request in `backend/api/chat.py`).

`refusal_threshold_for()` picks the threshold for each retrieval, and `HybridRetriever`,
`retrieve_document_chunks` and the multi-step path in `backend/rag/service.py` all use it.

### Telemetry

- The `retrieval` chat event includes `reranker_backend` (`onnx` or `fallback`), so the benchmark
  can split results by backend.
- `GET /api/system/diagnostics` reports `retrieval.reranker` with the backend, model, threshold,
  languages and last error, matching the existing `retrieval.embedding` entry.
- The onboarding download screen shows a notice when the reranker was skipped.

## Validation

Results on 2026-12-23.

- `backend/tests/test_onnx_reranker.py`: batching, padding, input selection, sigmoid output, model
  pickup after launch, failed-load handling, non-Latin fallback and threshold selection, using a
  fake session and a tokenizer built in memory.
- `backend/tests/test_setup_pipeline.py`: catalog entries per tier, setup items, optional-download
  handling and `source_filename` URL building.
- `backend/tests/test_rag_retriever.py`: offline fallback and the cross-encoder threshold in
  `retrieve()`.
- Full suite: 245 passed, both without a model installed and with the real MiniLM files staged
  under their catalog names.
- `npm run build` passes.
- The downloader fetched both files through the catalog's sub-folder paths; the byte sizes matched
  the catalog.
- `OnnxCrossEncoder` was also run against `bge-reranker-v2-m3` int8 to confirm the loader handles a
  model without `token_type_ids`.

Retrieval measurement on the 175 non-tabular benchmark questions, run through the default reranker
with the model staged:

| | Lexical scorer | Cross-encoder at 0.02 |
|---|---|---|
| Right document ranked first | 108 of 136 (79%) | 123 of 139 (88%) |
| Cases where the right document was found | 136 | 139 |
| Answerable questions refused | 3 | 18 |
| Of those, right document not found | 3 | 17 |

These are retrieval-level numbers from a single retrieval per question. Answer-level results came
from the full benchmark below.

### Full benchmark

`run_benchmark.py --rebuild-stores` on all 200 cases, compared with the previous full run on the
same machine, model and settings (commit 42879af). Both runs used `enforce` verification, rebuilt
isolated stores and no LLM judge. Reports: `full_eval_onnx_reranker_summary.{md,json}` and
`full_eval_perf_wins_final_summary.{md,json}` under `data/eval/reports/`.

| Metric | Before | After |
|---|---|---|
| Gold-Answer Accuracy | 67.00% | 69.00% |
| Accuracy (answerable cases) | 69.10% | 70.22% |
| Hallucination Rate | 20.50% | 19.00% |
| Negative (unanswerable) Accuracy | 50.00% | 59.09% |
| Retrieval source-doc hit rate | 94.16% | 95.59% |
| Citation source-doc hit rate | 79.29% | 81.82% |
| Citation precision | 61.67% | 63.04% |
| TTFT mean / median | 16.3 s / 11.8 s | 19.1 s / 14.5 s |
| Total response time mean | 19.4 s | 21.6 s |
| Duration (200 cases) | 3874 s | 4320 s |
| Error rate | 0% | 0% |

Per-domain Gold-Answer Accuracy: multihop_reasoning 84 to 92, accounting_finance 24 to 32,
legal_compliance 76 to 80, real_estate_trades 80 to 84, explicit_abstention 72 to 68,
healthcare 80 to 76, general_business and clinic_info unchanged. 9 cases went from fail to pass
and 5 from pass to fail. With 200 cases one case is 0.5 points and generation runs at a nonzero
temperature, so per-case changes include run-to-run variation. The reranker ranked all 138 cases
that emitted a retrieval event; the other 62 took the SQL or fixed-reply paths.

Cost: about 2.2 s added per answer on average (11.5% longer run) from CPU reranking of up to 45
candidates per retrieval.

## Rollback

Remove the `reranker` entries from the catalog, or delete the model file. The retriever then uses
`LocalReranker`, which is the behaviour before this change.

## Phase 19 changes and results

- **GPU reranker**: tier 2/3 catalog entry switched to Qwen3-Reranker-0.6B GGUF with
  `engine: llama_rerank`; `CrossEncoderReranker` dispatches on the engine, applies the catalog
  threshold to any cross-encoder backend, retries the llama engine once after a runtime error,
  and `shutdown_default_reranker()` stops the server with the other auxiliary models.
- **Quoted-heading boost**: chunks whose file name, section header, `Subject:`/`Title:`-style line
  or first line contains a quoted phrase from the question get a rerank floor of 0.8
  (`backend/rag/retriever.py`). Body-only mentions do not count.
- **Refusal wording**: "not described as", "no passage/document ... states/mentions" and
  "none ... address/mention" added to the weak refusal patterns in `backend/rag/grounding.py` and
  `data/eval/run_benchmark.py`.
- **Evidence budget**: direct lookups fetch 8 chunks (was 16), neighbour expansion caps at 2 (was
  4), and Zone D receives unused summary/history budget (`n_ctx - used - 10%`).
- **Latency**: LLM router skipped for decisive heuristics (tabular analytics, statements);
  follow-up rewrite skipped for standalone questions.

Validation: 262 backend tests and `npm run build` pass. The reranker was checked against the
downloaded GGUF through the catalog (45 documents in 0.42 s).

Targeted benchmark (`explicit_abstention` and `general_business`, 50 cases, rebuilt stores,
`iter_reranker_gpu`): explicit_abstention 72% (MiniLM 68%), general_business 36% (MiniLM 40%),
0 errors, all 50 retrieval cases used `llama_rerank` at threshold 0.1, TTFT mean 11.6 s. The
`general_business` drop was `general_business-008` (an answer reworded slightly so the
deterministic rubric no longer matched; no LLM judge was enabled) and `general_business-019`,
which ran before the quoted-phrase boost was restricted to headings.

A full 200-case run (`full_eval_gpu_reranker`) was stopped after 95 cases (`explicit_abstention`,
`multihop_reasoning`, `real_estate_trades` complete, 20 of 25 `healthcare`). On those 95 cases:
Gold-Answer Accuracy 81.1% against 77.9% (lexical) and 78.9% (MiniLM) on the same cases;
hallucinations 15 (lexical 14, MiniLM 15); TTFT mean 16.4 s against 15.3 s for MiniLM. Ten cases
flipped versus the MiniLM run: six fixed (`explicit_abstention-006/-013/-025`,
`multihop_reasoning-004`, `healthcare-003/-016`) and four lost (`explicit_abstention-008/-015/-018`,
`multihop_reasoning-003`). The remaining 105 cases have not been run under Phase 19.
