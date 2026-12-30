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
went on to be answered from unrelated passages.

The full benchmark (`run_benchmark.py --rebuild-stores`, 200 cases) confirms the change at the
answer level: Gold-Answer Accuracy rose from 67.00% to 69.00%, Hallucination Rate fell from 20.50%
to 19.00%, and loop accuracy on unanswerable cases rose from 50.00% to 59.09%. Retrieval source-doc
hit rate rose from 94.16% to 95.59% and citation source-doc hit rate from 79.29% to 81.82%.
Multihop (+8 points), accounting (+8), legal (+4) and real estate (+4) improved; explicit
abstention (-4) and healthcare (-4) slipped. Per answer, the CPU rerank adds about 2.2 s on
average (TTFT mean 16.3 s to 19.1 s; run duration 3874 s to 4320 s). Full tables are in
`ONNX_RERANKER_PLAN.md`.

## Roadmap

| # | Item | Status |
|---|---|---|
| 1 | ONNX reranker with catalog-driven per-tier model selection | Done: tier 1 ONNX MiniLM (Phase 18); tiers 2/3 GPU Qwen3-Reranker-0.6B via `llama-server --rerank` (Phase 19) |
| 2 | Make retrieval degradation visible and recalibrate per backend | Partly done: reranker backend is reported in the `retrieval` event and diagnostics, and every cross-encoder backend has its own measured threshold (MiniLM 0.02, Qwen3 0.1). No notice in the chat answer yet. |
| 3 | Reduce over-fetch and truncation | Done (Phase 19): direct lookups take 8 chunks, neighbour cap 2, Zone D uses unused summary/history budget |
| 4 | Remove unnecessary serial model calls | Partly done (Phase 19): LLM router skipped for decisive heuristics, follow-up rewrite skipped for standalone questions |
| 5 | Tune hybrid weights and refusal thresholds per backend | Partly done: cross-encoder thresholds measured (0.02 MiniLM, 0.1 Qwen3). Hybrid weights and lexical thresholds not tuned. |

### Phase 19 results

Retrieval sweep with Qwen3 on the 175 non-tabular questions: gold document ranked first in 126 of
139 cases (MiniLM 123, lexical 108); at threshold 0.1 no gold-found case is refused and 12 of 19
gold-missed cases are refused.

Benchmark runs: the 50-case targeted run (`explicit_abstention` + `general_business`) scored
54% gold accuracy, the same as MiniLM on those cases (lexical 56%), with explicit_abstention back
at 72%. A full 200-case run stopped after 95 cases; on those 95 it scored 81.1% against 77.9%
lexical and 78.9% MiniLM on the same cases, at TTFT mean 16.4 s against 15.3 s for MiniLM.
Details and per-case flips are in `ONNX_RERANKER_PLAN.md`.

### Phase 20 full benchmark results

Full 200-case run with `--rebuild-stores --deep-retry-failed` (run `full_eval_p20_deep`), compared
with the full runs at the same settings:

| Metric | Lexical (Phase 17) | MiniLM (Phase 18) | Phase 20 standard | Phase 20 + deep retry |
|---|---|---|---|---|
| Gold-Answer Accuracy | 67.00% | 69.00% | 74.00% | 75.50% |
| Accuracy (answerable cases) | 69.10% | 70.22% | 74.16% | — |
| Hallucination Rate | 20.50% | 19.00% | 18.00% | — |
| Intent Routing Accuracy | 87.50% | 87.50% | 87.50% | — |
| TTFT mean | 16.3 s | 19.1 s | 18.8 s | — |
| Run time | 3874 s | 4320 s | 4405 s (+1509 s for 52 deep retries) | 5917 s |

Per-domain Gold-Answer Accuracy: legal_compliance 76 → 80 → 96, multihop_reasoning 84 → 92 → 96,
healthcare 80 → 76 → 88, explicit_abstention 72 → 68 → 76, real_estate_trades 80 → 84 → 84,
general_business 40 → 40 → 44, accounting_finance 24 → 32 → 32, clinic_info 80 → 80 → 76.
Against MiniLM, 14 cases improved and 4 slipped (`explicit_abstention-018` and `healthcare-013`
are recovered by the deep retry; `clinic_info-019` and `-020` remain down).

Deep retry (`effort=deep`, mean 29.0 s vs 24.8 s on the same cases): 52 of 200 cases failed at
standard effort and were re-run; 3 were fixed (`explicit_abstention-014`, `explicit_abstention-018`,
`healthcare-013`, so 3 of 25 non-tabular failures). 27 of the 52 failures were tabular (`effort=deep`
does not change the SQL path), 14 were long-form QMSum summaries graded by the deterministic rubric
without `--llm-judge`, and the rest are the remaining near-miss abstentions and single-case misses
(`real_estate_trades-023`, `healthcare-017`, `accounting_finance-003`, `legal_compliance-016`).

### Next steps

1. **Target the non-retrieval failures.** Deep retry (wider retrieval, query expansion, full
   thinking) only fixed 3 of 52 failures, so most remaining error is not retrieval-limited:
   27 tabular failures (SQL path, untouched by deep effort), 14 long-form QMSum summaries that the
   deterministic rubric rejects without `--llm-judge`, and near-miss abstention cases where the
   model answers a related fact. Improving those means better SQL generation/diagnostics and a
   stronger fact-constraint answer rule, not more search.
2. **Tighten the answer policy for near-miss evidence** (Finding 6). Dynamic thinking plus deep
   retry fixed `explicit_abstention-014` and `-018`; `explicit_abstention` is 76% (19/25). The
   remaining four near-miss cases still answer a nearby fact even when the thinking trace notes the
   mismatch. A pre-answer rule that requires the supporting sentence to satisfy the asked entity,
   period, attribute and relation is the next lever.
3. **Account for auxiliary GPU models in the LLM context budget.** On a 16 GB card with a 14B
   model at 32k context, the resident GPU reranker adds about 0.4 GB and the benchmark showed the
   chat model running slower (TTFT 16.4 s vs 15.3 s for MiniLM on the same cases). Reserving the
   reranker's VRAM in `choose_context_size` would drop the context one step on tight cards.
4. **Show degraded retrieval in the answer.** The `retrieval` event already carries
   `reranker_backend`; add a chat notice when the reranker or embedder is running in fallback.
5. **Tune the remaining weights.** Compare hybrid weight settings and the lexical fallback's
   thresholds against benchmark retrieval hits.
6. **Minimise avoidable answer variance.** Some cases flip with wording alone (a `semantic` case
   failed because the answer paraphrased one word of its quote, with no LLM judge to accept it).

### Finding 6: unanswerable questions about near-miss passages

`explicit_abstention` stays around 68–72%. Seven of the 25 cases are SQuAD 2.0 questions whose
answer is absent while the same article is retrieved:

- 012: asks about "the 1000's and 1100's"; the passage says "the 10th and 11th centuries".
- 015: asks when the Frankish identity emerged; the passage is about the Normans.
- 016: asks about impact on modern Europe; the passage says medieval Europe.
- 018: asks who assimilated the "Roman language"; the passage says Gallo-Romance.
- 019: asks who ruled the "country" of Normandy; the passage says Duchy.
- 014: passive-voice misreading ("was sworn fealty to by X").
- 017: asks about "Christian spirit"; the passage says "Christian piety".

Retrieval cannot catch these: topically relevant passages score 0.2–0.9998 under both
cross-encoders, and the threshold must stay low enough not to refuse real answers. Every failure is
the model answering a nearby statement about a different period, entity, or attribute.

Phase 20 added question-scaled thinking (brief on short factual lookups, full for difficult
questions, bumped to full after weak or scattered retrieval) and a user-triggered deeper-search
retry (`effort=deep`: larger retrieval pool, LLM query expansion, full thinking, deterministic
temperature). With thinking forwarded on direct lookups, `explicit_abstention` moved from 72% to
76% in the full run (19/25); the deep retry recovered `014` (passive-voice reversal) and `018`
(the "Roman language" paraphrase). Four near-miss cases remain (`012`, `016`, `017`, `019`): the
thinking traces explicitly note the mismatch ("the text says 10th and 11th centuries", "the
documents do not explicitly mention the term 'Roman language'") and the model answers the nearby
fact anyway. The remaining lever is a stronger pre-answer rule that requires the supporting
sentence to satisfy every constraint in the question.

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
