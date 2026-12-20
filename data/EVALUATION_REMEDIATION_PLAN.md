# Evaluation Remediation Plan

Status date: 2026-12-19

## Current Findings

Benchmark runner: `data/eval/run_benchmark.py`.
Full-suite reports are written to `data/eval/reports/`.

### Latest full benchmark after verification/citation changes (175/175 cases)

- Run: `20261219T102328Z` (`data/eval/reports/20261219T102328Z_summary.{md,json}` and `_cases.jsonl`)
- Model: Qwen3-14B-Q4_K_M, n_ctx=32768, embedding=`hash:v3`, indexing=`balanced`, verification=`enforce`
- Duration: 2620.46 s
- Results vs previous run `20261219T051145Z`: Gold-Answer Accuracy 80.00% → **81.14%**; Hallucination Rate 16.57% → **14.86%**; Intent Routing Accuracy 94.86% → **95.43%**; Negative Accuracy 33.33% → **44.44%**; Abstention false-answer rate 61.11% → **55.56%**; Over-abstention 7.01% → **6.37%**; Citation Precision 31.36% → **86.21%**; Source-doc Hit Rate 98.29% → 86.86%; TTFT mean 9.76s → 10.18s; Total mean 12.87s → 14.08s.
- Verifier: 163 checked, 39 triggered (23.93%), 38 LLM calls, 10 revisions, 2 prevented hallucinations vs 5 false corrections. Confidence: 158 high / 7 medium / 10 low with gold accuracy 82.28% / 100.00% / 50.00%.
- Regression fixes applied after this run (full rerun pending): stance-based refusal detection for trailing caveats and polar/classification answers; fallback to retrieved evidence for missing cited chunk IDs; arithmetic constants (0/1/2/100) and inclusive year-span derivations; arithmetic-explanation sentence support skip; LLM verifier prompt tolerates format/unit/quote/citation-tag differences and skips content-equivalent corrected answers; citation trimming keeps cited + strong-overlap supporting chunks (cap 4) and up to 2 checked sources on refusals; benchmark false-correction definition now compares pre/final correctness with matching semantic/judge grading and adds answered-only source hit, source recall, and zero-citation-inclusive citation precision metrics.

### Previous full benchmark (175/175 cases)

- Run: `20261219T051145Z` (`data/eval/reports/20261219T051145Z_summary.{md,json}` and `_cases.jsonl`)
- Model: Qwen3-14B-Q4_K_M, n_ctx=32768, embedding=`hash:v3`, indexing=`balanced`
- Duration: 2402.37 s
- Includes: bridge routing to `MULTIHOP_REASONING`, named-document evidence scoping, stronger grounding/accounting/email prompts, CUAD/FinQA/QMSum dataset repairs, semantic LLM grading for QMSum, baseline-subtracted RAM/VRAM monitoring.

| Metric | Value |
| :--- | ---: |
| Gold-Answer Accuracy (%) | 80.00 |
| Effective Answer Accuracy incl. LLM judge (%) | 80.00 |
| LLM Judged Cases / Accuracy (%) | 14 / 64.29 |
| Hallucination Rate (%) | 16.57 |
| Intent Routing Accuracy (%) | 94.86 |
| TTFT mean / median / P90 / P95 (s) | 9.764 / 8.648 / 17.136 / 23.222 |
| Total Response Time mean / median / P90 / P95 (s) | 12.867 / 11.424 / 20.680 / 25.136 |
| Source-doc Hit Rate (%) | 98.29 |
| Citation Precision Mean (%) | 31.36 |
| Negative Accuracy (%) | 33.33 |
| Abstention False-Answer Rate (%) | 61.11 |
| Over-Abstention Rate (%) | 7.01 |
| Error Rate (%) | 0.00 |

| Domain | Gold Acc % | Halluc % | Intent Acc % | Source Hit % | TTFT mean s | Total mean s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `real_estate_trades` | 96.00 | 4.00 | 100.00 | 100.00 | 8.245 | 9.124 |
| `accounting_finance` | 88.00 | 12.00 | 68.00 | 100.00 | 9.272 | 12.749 |
| `multihop_reasoning` | 84.00 | 0.00 | 100.00 | 100.00 | 16.421 | 19.192 |
| `general_business` | 80.00 | 16.00 | 100.00 | 100.00 | 8.898 | 14.766 |
| `legal_compliance` | 76.00 | 20.00 | 100.00 | 100.00 | 9.012 | 11.166 |
| `healthcare` | 72.00 | 28.00 | 100.00 | 100.00 | 10.600 | 14.821 |
| `explicit_abstention` | 64.00 | 36.00 | 96.00 | 88.00 | 5.903 | 8.251 |

Baseline-subtracted resources during run: baseline RAM 10,364 MB / VRAM 1,088 MB; net RAM peak/avg 17,153/16,344 MB; net GPU VRAM peak/avg 11,270/11,225 MB; CPU peak/avg 62.0%/27.0%.

Previous run `20261219T032843Z` (before bridge routing, dataset repairs, semantic QMSum grading and baseline resource tracking): Gold-Answer Accuracy 67.43%, Hallucination Rate 24.00%, Intent Routing Accuracy 81.14%.

Earlier pre-fix observations (deterministic `hash:v3` embeddings, hallucinated filter sanitization, imperative routing, DuckDB SQL repair, reranker/top-16 context, basic prompt rules) showed `real_estate_trades` 25/25, `accounting_finance` 19/25, `healthcare` 19/25, `explicit_abstention` 16/25, `multihop_reasoning` 15/25, `general_business` 9/25, `legal_compliance` 7/25. The final `file_type`/`folder` filter validation fixes and reranker/context changes are included in the 175-case run above.

## Application Fixes

1. **Route bridge/multi-hop questions to the multihop agent** (`backend/rag/router.py`, `backend/rag/agent.py`)
   - Classify multi-step bridge questions such as "Who is the spouse of the Green performer?" and "Who founded the company that distributed UHF?" as `MULTIHOP_REASONING`, not `DIRECT_LOOKUP`.
   - Update LLM router prompt and add heuristic patterns for relative/bridge clauses.
   - Improve `AgenticMultihop`:
     - derive next-hop queries from hop-1 entities (e.g., performer -> "spouse of <performer>");
     - run follow-up retrieval for bridge entities, not only missing document IDs;
     - keep evidence from every hop and avoid dropping bridge chunks during final top-k selection;
     - enable thinking and seed subqueries.
   - Add regression tests for bridge routing, decomposition, and hop evidence retention.

2. **Strengthen answer prompts and grounding** (`backend/rag/prompts.py`, `backend/rag/service.py`)
   - Abstention: stop over-answering SQuAD near-miss questions (`explicit_abstention-012`..`017`). Reject entity/period/attribute substitutions (for example 1000's/1100's vs 10th/11th century; Christian spirit vs martial spirit). If prompt-only changes are insufficient, add a post-generation grounding/verification guard for specific entities/dates/attributes.
   - Yes/no and inconclusive evidence: base yes/no answers on the study's actual conclusion; say the evidence is inconclusive when results are mixed (`healthcare-002`, `009`, `010`).
   - Email headers: for "Who sent..." questions, include the exact sender email address, not only display name (`general_business-020`, `024`).
   - Accounting arithmetic: preserve thinking for calculation questions that fall back from tabular to direct lookup; verify year/value selection, sum requested components, and state the final computed result (`accounting_finance-021`, `023`, `025`).
   - Legal ContractNLI: explicitly define Entailment / Contradiction / NotMentioned classification rules and classify from the retrieved NDA text (`legal_compliance-011`..`019`).

3. **Retrieval/context checks after rerun**
   - Re-evaluate top-16 retrieval and evidence compaction; confirm key evidence is not compacted out.
   - Preserve exact quoted filenames/IDs in retrieval ranking.
   - Keep the working DuckDB SQL path (`real_estate_trades` passes 25/25), including address splitting retry and `NO_MATCH` fallback.

## Evaluation Data / Test Case Fixes

4. **Repair ambiguous or ungrounded benchmark cases** (`data/eval/build_eval_suite.py`, regenerated `test_cases.json`)
   - QMSum summaries: literal `contains` scoring against abstractive gold summaries is not meaningful; switch summary cases to semantic/LLM-judge scoring. Disambiguate duplicate `"Summarize the whole meeting."` cases (`general_business-014`, `015`) whose source meetings differ.
   - CUAD clause questions: ensure the clause label is present in the selected contract and make questions contract-specific; current cases like "Effective Date" / "Governing Law" can match multiple contracts or ask about text not present in the source document.
   - BioASQ: verify every expected answer and acceptable answer is grounded in provided snippets (for example `healthcare-017` expects neostigmine but the document only mentions pyridostigmine).
   - RGB abstention cases: positive and negative passages are both supplied for the same query, allowing a contradictory negative passage (for example Citrus Bowl LSU vs Kentucky). Mark the positive passage as authoritative or adjust source document selection.
   - Add `expected_intent` labels to cases where available; runner falls back to documented heuristics otherwise.

5. **Evaluation harness**
   - `data/eval/run_benchmark.py` replaces ad-hoc temp scripts.
   - Supports reusable domain selection, isolated SQLite state, per-case JSONL, summary JSON, and Markdown report.
   - Reports at minimum:
     - Gold-Answer Accuracy (%)
     - Hallucination Rate (%)
     - Intent Routing Accuracy (%) plus intent confusion matrix
     - TTFT (mean/median/P90/P95)
     - Total Response Time (mean/median/P90/P95)
     - Source-document hit rate and citation precision
     - Abstention false-answer rate / over-abstention rate
     - Throughput estimate, route distribution, error rate
     - Peak/average RAM and VRAM usage during the run
     - Per-domain and per-source-dataset breakdowns
   - Optional `--llm-judge` supports semantic grading for free-form answers; deterministic gold scoring remains the primary metric.

## Recommended Order

1. Full 175-case rerun on latest code using the new runner (clean process, no stale RAM/VRAM use).
2. Fix router + `AgenticMultihop`; retest `multihop_reasoning`.
3. Tighten abstention, yes/no, email, and accounting prompts; retest failure clusters.
4. Repair QMSum/CUAD/BioASQ/RGB test data and add semantic judge scoring.
5. Final full-suite run, update results, and keep the plan current.
