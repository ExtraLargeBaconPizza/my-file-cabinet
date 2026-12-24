# Accuracy and Performance Review

Last updated 2026-12-23.

Scope: the retrieval and answer pipeline (`backend/rag/`, `backend/ingestion/`), reviewed against
the goals in `AGENTS.md`: a local-only, offline desktop assistant for small business users that
answers only from connected files.

## Verdict

The architecture fits the use case. Local inference through llama.cpp, hybrid dense plus BM25
retrieval fused with reciprocal rank fusion, a read-only SQL path over DuckDB for tabular data, and
the grounded-only contract are all appropriate. No cloud service is involved and each stage has a
deterministic fallback.

The accuracy losses come from two places where the pipeline silently runs in a degraded mode, and
from how much evidence is squeezed into the context window.

## Findings

### 1. The cross-encoder reranker never ran (highest impact, fixed in Phase 18)

Every query was reranked by `LocalReranker`, a token-overlap scorer, and its score was compared
with refusal thresholds written for cross-encoder probabilities. This mis-ranked evidence and
caused false refusals. A passage that answers the question in different words is the case it could
not handle.

Fixed by the ONNX reranker; see `ONNX_RERANKER_PLAN.md`.

### 2. Semantic search can degrade without the user knowing

Balanced and quality indexing use a local embedding model through llama.cpp. If that model is
missing or fails to start, `resolve_embedder()` in `backend/ingestion/embeddings.py` switches to
`LocalEmbedder`, a hashed bag-of-words embedder. Retrieval then becomes keyword search.

The switch is recorded in `embedding_status()` and shown in diagnostics, but the chat answer gives
no indication. After Phase 18 the same applies to the reranker: its backend is reported in the
`retrieval` event and in diagnostics, but the answer is not marked.

### 3. Evidence is over-fetched and then truncated

A direct lookup retrieves 16 chunks. Evidence gets about half of the context window, which is
roughly 4,000 tokens at the 8,192 default, while 16 chunks of 500 to 750 tokens need 8,000 to
12,000. `ContextManager._format_evidence` therefore compacts most chunks by keeping the sentences
that overlap the question, so the model often sees extracts rather than whole passages. A figure in
a dropped sentence cannot be answered correctly.

### 4. Each turn makes serial model calls

A non-trivial question runs the intent classification, then a follow-up rewrite, then generation.
A multi-step question adds decomposition, a follow-up search and synthesis. Verification in
`enforce` mode adds a call when the deterministic check escalates. Each call pays the prompt
processing cost again before the user sees any text.

### 5. Thresholds and weights are untuned

Hybrid weights and refusal thresholds are set per domain preset and were calibrated against the
lexical scorer's scores, which was the only reranker that ever ran. Cross-encoder scores are
bimodal: an unrelated passage scores close to 0, an on-topic passage with shared wording close to
1, and a correct paraphrase with little shared wording anywhere from 0.01 to 0.5. The same number
therefore means something different under each scorer.

Phase 18 gave the cross-encoder its own threshold (0.02), chosen from a retrieval run over the
benchmark questions. The hybrid weights and the lexical fallback's thresholds are still untuned.

## Results so far

Retrieval-level measurement on the 175 non-tabular benchmark questions (single retrieval per
question, right document matched by file):

| | Before | After Phase 18 |
|---|---|---|
| Right document ranked first | 108 of 136 (79%) | 123 of 139 (88%) |
| Cases where the right document was found | 136 | 139 |
| Answerable questions refused | 3 | 18 |
| Right document not found, answered from other evidence | 19 | 2 |

The reranker now catches most cases where the right document was never retrieved, which previously
went on to be answered from unrelated passages. Answer-level benchmark scores have not been
re-measured yet; see "How to measure".

## Roadmap

| # | Item | Status |
|---|---|---|
| 1 | ONNX reranker with catalog-driven per-tier model selection | Done (Phase 18) |
| 2 | Make retrieval degradation visible and recalibrate per backend | Partly done: reranker backend is reported in the `retrieval` event and diagnostics, and the cross-encoder has its own threshold. No notice in the chat answer yet. |
| 3 | Reduce over-fetch and truncation | Not started |
| 4 | Remove unnecessary serial model calls | Not started |
| 5 | Tune hybrid weights and refusal thresholds per backend | Partly done: cross-encoder threshold measured at 0.02. Hybrid weights and lexical thresholds not tuned. |

### Next steps

1. **Larger reranker for tiers 2 and 3 through a GPU provider.** The multilingual
   `bge-reranker-v2-m3` ranks better than MiniLM and covers non-English documents, but on CPU it
   takes 8.3 s for 45 candidates on a high-end desktop, against 1.1 s for MiniLM. Options:
   - `onnxruntime` DirectML provider. Works on NVIDIA, AMD and Intel GPUs on Windows. It ships as a
     different wheel with the same `onnxruntime` module name, so it must be checked against the
     CPU build that `rapidocr-onnxruntime` relies on.
   - `onnxruntime` CUDA provider. NVIDIA only, and it needs CUDA and cuDNN libraries that match the
     onnxruntime build.
   - `llama-server --rerank` with a GGUF reranker. The bundled `llama-server.exe` supports
     `--rerank`, which would reuse the existing supervised server and its GPU offload. It needs a
     second server process and a VRAM budget.
2. **Re-measure answer-level accuracy.** Run the full benchmark with and without the reranker
   files staged. The retrieval numbers above predict fewer wrong-evidence answers, but that has
   not been confirmed with generated answers.
3. **Show degraded retrieval in the answer.** The `retrieval` event already carries
   `reranker_backend`. Add a chat notice when the reranker or embedder is running in fallback.
4. **Tune the remaining weights.** Compare hybrid weight settings and the lexical fallback's
   thresholds against benchmark retrieval hits, now that the measurement method exists.
5. **Feed fewer, whole chunks.** Try 6 to 8 chunks for direct lookups and compare benchmark
   accuracy with the current 16.
6. **Skip model calls that a heuristic already settles.** Use the intent classification call only
   when the heuristic router has no decision, and the follow-up rewrite only when the question
   refers to earlier turns.
7. **Multilingual reranking.** MiniLM is English-only. Non-Latin queries fall back to the lexical
   scorer; other languages are not detected.

## Measurement method

The retrieval numbers come from a script that copies `data/lancedb_data` and `data/state.db` to a
temporary folder, retrieves each non-tabular benchmark question once with each reranker, and
compares the returned chunks' file names with the case's `source_docs`. It needs the local
embedding server but no chat model, and takes about five minutes.

Run a clean baseline before and after each change that affects answers:

```powershell
.\backend\.venv\Scripts\python data\eval\run_benchmark.py --rebuild-stores
```

The benchmark records retrieval hits and answer outcomes per case. The `retrieval` event carries
`reranker_backend`, so results can be split by `onnx` and `fallback`.
