# Multihop Reasoning, Knowledge Graph Options, and Implementation Plans

Status: proposal only (2026-12-20). Nothing in this document is implemented; it captures the analysis and three candidate plans for later evaluation.

## 1. Background findings (current codebase)

### 1.1 What SQL does in the project

Two separate uses:

- **DuckDB tabular SQL (RAG path)** — `backend/rag/sql_tool.py`, orchestrated from `backend/rag/service.py` (`_stream_tabular`, around line 1132).
  - Spreadsheets/CSV/JSON are loaded into DuckDB as `tbl_{file_id}_{sheet}` tables with typed columns (`backend/ingestion/parsers/tabular_parser.py`), plus `tabular_files` / `tabular_rows` metadata.
  - `TABULAR_ANALYTICS` questions select relevant schema cards (table name, file, columns, sample rows), ask the local LLM for one read-only `SELECT`/`WITH` query, validate it, execute it, and format exact columns/rows into the answer.
  - `validate_read_only_sql` (`sql_tool.py:117`) blocks non-SELECT, multiple statements, comments, mutating keywords, file-reader functions (`read_csv`, etc.), and tables outside the selected schema's `allowed_tables`.
  - `DuckDBSQLTool.execute_read_only` (`sql_tool.py:163`) uses a read-only connection, a 20s timeout, and a 200-row cap; it can retry once with the error or on 0 rows.
  - Results are emitted as `sql` / `sql_result` SSE events and formatted into the answer (`service.py:1234-1271`). If generation fails or no schema matches, it falls back to normal document retrieval.
- **SQLite state DB** — `backend/storage/sqlite_store.py`.
  - Internal persistence only (watched folders, file inventory, entity links, settings, chat sessions/messages/summaries, ingestion jobs, extraction cache). It is not queried by the LLM.

### 1.2 Deterministic logic used in multihop

Multihop is a hybrid of LLM steps and hand-coded deterministic rules:

- **Routing** (`backend/rag/router.py:100-114`, `166-167`, `331-332`): regex `_BRIDGE_PATTERNS` detect bridge/kinship/ownership/possession questions and force `MULTIHOP_REASONING` even if the LLM classified otherwise; comparison/contrast/timeline/diff patterns also route to multihop (`router.py:189-190`).
- **Hard-coded kinship expansion** (`backend/rag/agent.py:297-310`): for `grandmother`/`grandfather`/`grandparent`/`parent` questions, deterministically adds `parents of {subject}` and `mother of {subject}'s father` seed subqueries.
- **Deterministic bridge follow-ups** (`agent.py:75-183`, ordered in `327-339`):
  - regex-extracted relation phrases (`_BRIDGE_RELATIONS`) and possessive relation regex (`_POSSESSIVE_RELATION_RE`);
  - hard-coded relation synonym table (`_RELATION_SYNONYMS`);
  - capitalized multiword entity extraction (`_INTERMEDIATE_ENTITY_RE`) with a skip list;
  - query templates such as `{relation} {entity}`, `{entity} located in`, `where is {entity} located`, `{entity} headquarters location`;
  - the first two deterministic follow-ups are placed ahead of the LLM's follow-ups.
- **Deterministic orchestration** (`agent.py:287-370`, `213-241`): max 3 hops, up to 4 subqueries, per-subquery top-2/top-3 evidence preservation, top-12 chunk cap, citation dedupe; refusal when best rerank score < preset `refusal_threshold` (default 0.18) in `service.py:1015-1017`.
- **LLM steps**: sub-query decomposition (`agent.py:191-211`), missing-evidence follow-ups (`243-265`), and final synthesis with thinking enabled (`267-285`).

The deterministic layer is guidance/fallback knowledge, not a persisted fact store.

### 1.3 Is it GraphRAG? No

There is a small, flat entity-mention index, not a knowledge graph:

- **Entity extraction** (`backend/ingestion/indexer.py:85-118`): regex for dates, money, IDs, medical codes, emails, phones, plus heuristic `person_or_org` (capitalized word pairs). Stored per chunk in `entities_json` (LanceDB) and in SQLite `entity_links`.
- **`entity_links` table** (`backend/storage/sqlite_store.py:64-76`, `343-354`): despite the name it stores entity mentions keyed by `source_file_id` / `source_chunk_id`. `target_file_id` is never populated by ingestion; there are no entity-to-entity edges, no relation/triple extraction, no node IDs, no graph traversal, and no community/global summaries.
- **Retrieval usage** (`backend/rag/retriever.py:197-217`): only a scalar boost. Regex-detected ID/date candidates in the query are LIKE-matched against `entity_links.entity_value` and matching chunks get `+0.05`.
- **Multihop** (`backend/rag/agent.py`): iterative agentic RAG — LLM decomposition -> parallel hybrid dense+BM25+rerank retrieval -> deterministic regex follow-ups + LLM missing-evidence follow-ups -> LLM synthesis. Deterministic relation/synonym patterns operate on retrieved chunk text only; nothing is persisted or traversed as a graph.

Summary: the project is **agentic iterative RAG with a lightweight flat entity-mention index**, not GraphRAG.

## 2. Approach comparison

### 2.1 Current approach: iterative hybrid RAG + flat entity index + deterministic bridge rules

**Advantages**
- Cheap and safe at ingest: no LLM calls per document; deterministic, fast, incremental, easy to purge (`indexer.py`, `storage/purger.py`).
- Works on modest hardware and with a small model; follow-up rules, routing regexes, and entity boosts do not depend on extraction quality.
- Verbatim grounding: answers cite original chunk text; no lossy triple extraction or stale precomputed summaries.
- Broad recall: dense + BM25 cover full text, including unanticipated questions and exact quotes/numbers/IDs; SQL path handles tables separately.
- Debuggable: deterministic rules can be unit-tested; failures are usually "missed retrieval" rather than opaque graph errors.

**Disadvantages**
- Multi-hop is brittle: relies on the intermediate entity appearing in top chunks and matching capitalization/regex heuristics; pronouns, aliases, abbreviations, and implicit relations are missed.
- Weak entity resolution: "Acme Corp" vs "Acme Corporation" are not linked; `_entity_boost_ids` is a LIKE match adding `+0.05`, and `entity_links.target_file_id` is unused.
- No corpus-level view: "what are the common themes/risks across all contracts" still ends up as chunk retrieval, limited by context and top-12 chunks.
- Latency/token growth per extra hop; each hop re-retrieves and reranks.
- Deterministic relation knowledge is a curated list; off-list relation types fall back entirely to the LLM's follow-ups, which can also miss.

**Best use cases**
Fact lookup, clause/field extraction, 1-2 document bridge questions with explicitly named entities, email/contract/record Q&A, high-churn folders, low-spec machines, privacy-first default.

### 2.2 GraphRAG / knowledge graph

Variants: full Microsoft-style GraphRAG (LLM extracts entities/relationships/claims, communities, community summaries); LightRAG-style dual-level keyword+graph; or a lighter property graph with query-time traversal.

**Advantages**
- Strong multi-hop relationships: traversing entity->relation->entity edges finds intermediate hops without hoping chunks co-occur in top-k. Handles aliases/entity resolution once built.
- Global synopsis: community summaries answer "main themes across everything" where chunk RAG must sample and cannot fit the corpus.
- Explainability: can show the path and cite edge provenance.
- Query-time token efficiency for repeated relational questions: pull neighbors instead of re-retrieving chunks.
- Can be cached per file (`extraction_cache.py` exists) and built incrementally.

**Disadvantages**
- Ingest cost: local LLM extraction per chunk/sentence is slow on CPU or limited VRAM and re-runs on file edits; competes with chat for the GPU.
- Extraction quality risk: small local models miss or hallucinate relations; errors are baked into the index and cited confidently. Triple verification is needed.
- Entity resolution/merge burden: deduplicating entities, coreference, conflict resolution, incremental deletes cascading to communities/summaries.
- Ontology problem: typed schemas are brittle across legal/healthcare/trades; open extraction leads to entity explosion and normalization work.
- Complexity/footprint: graph storage (SQLite tables or Kuzu/Neo4j), community detection, summary regeneration, migration, tests, packaging. Community summaries lose exact-text grounding and go stale after edits.
- Still not a replacement: exact quotes, numbers, and verbatim identifiers need lexical/dense retrieval, and tables need SQL. Realistic deployments are hybrid Graph + vector + SQL, with significantly more machinery.
- Harder evaluation/debugging; benchmark gains are workload-specific.

**Best use cases**
Investigation/case analysis, ownership and supplier chains, compliance/fraud link analysis, healthcare patient-provider-medication networks, legal parties and obligations across many contracts, and stable large corpora where corpus-wide synthesis and multi-hop relational questions dominate and ingest compute is acceptable.

### 2.3 Middle-ground option: GraphRAG-lite on the existing schema

A property graph in SQLite with entity and relation tables (provenance: `chunk_id`, `file_id`, `page`, confidence), deterministic extractors for structured/typed files plus cached LLM extraction for high-value relation types, entity normalization, bounded query-time traversal (2-3 hops) with fallback to current hybrid retrieval, and no community summaries initially. Preserves citations and fits the local-first, incremental model much better than full GraphRAG.

**Use cases with this project**: same relational questions as GraphRAG, but for smaller personal/business corpora where extraction can stay rule-driven or on-demand per queried document; graph expansion only for documents a question touches, avoiding full-corpus ingest cost.

### 2.4 Recommendation on the approach itself

Full GraphRAG is a poor fit as a default for this app: local model extraction quality and ingest compute are the weak points, community summaries weaken grounding, and it duplicates existing hybrid + agentic + SQL paths. The highest-leverage path is incremental hardening of the current approach (entity normalization/alias resolution, co-occurrence/traversal over `entity_links`, structured-file relation extraction), with GraphRAG-lite only if target workflows are dominated by cross-document relationship questions.

## 3. Three candidate plans

The plans are complementary rather than mutually exclusive. Plan C is a decision gate for A and B.

### Plan A — Harden the current approach (incremental, lowest risk)

**Scope**: improve the existing agentic multihop + flat entity index without adding a graph store.

**Changes**
- Normalize/alias entity values (case, punctuation, legal suffixes, abbreviations) in `entity_links`; keep a canonical key for matching across files.
- Use normalized co-occurrence across chunks/files for query-time neighbor expansion; optionally derive `target_file_id` links.
- Expand deterministic relation/ID/date extraction and templates in `agent.py` / `indexer.py`; improve handling of pronouns/aliases where cheap.
- Keep all existing routes, citations, purge behavior, and low hardware footprint intact.

**Constraints/keeps**: fast deterministic ingest, local-only, incremental purge semantics, no LLM cost at ingest.

**Effort/risk**: low-medium effort, low risk.

**Success criteria**: better bridge/alias recall on existing multihop cases with no regressions in lookup, abstention, or SQL cases.

### Plan B — GraphRAG-lite (SQLite property graph, bounded traversal)

**Scope**: add a lightweight entity/relation graph with provenance; no full GraphRAG community summaries initially.

**Changes**
- New SQLite `entities` / `relations` tables (or extended `entity_links`) with `chunk_id`, `file_id`, `page`, span, confidence, and canonical entity keys + aliases.
- Deterministic extractors for structured/typed files (email headers, forms, spreadsheets) plus cached, opt-in local-LLM relation extraction that yields under chat priority and can run lazily/on-demand per queried document to avoid full-corpus ingest cost.
- Entity resolution/merge and cascade purge on file edits/deletes.
- Query-time graph handling: router seeds entities via hybrid retrieval, then bounded traversal (2 hops) collects neighbor chunks/relations; merge with hybrid hits and rerank; preserve edge provenance in citations; fall back to current multihop on no match/latency.
- Later/optional: per-doc or community summaries only if global questions are validated as worth the staleness and regeneration cost.

**Effort/risk**: medium-high effort, medium risk (extraction noise, ingest compute, stale edges on edits).

**Success criteria**: measurable gains on relational/corpus-global cases at acceptable ingest time and VRAM, with no regressions and clean purge/incremental updates.

### Plan C — Eval harness to compare approaches (decision gate)

**Scope**: use `data/eval/run_benchmark.py` and existing domain suites (including `multihop_reasoning`) plus a targeted bridge/alias/kinship/ownership/global/refusal case set.

**Changes**
- Add a pluggable retrieval-mode switch (current vs entity-index expansion vs graph traversal) and ablations (deterministic rules on/off).
- Metrics: existing `retrieval_source_hit` / `recall`, gold accuracy, LLM judge, verification, plus latency, tokens, hop depth, ingest time, peak GPU/RAM.
- Use isolated state runs (`--isolate-state`); produce comparable reports/artifacts.
- Define adoption thresholds for A/B before implementing them.

**Effort/risk**: low-medium effort, no product risk.

**Success criteria**: clear before/after numbers and adoption criteria for A and B.

### Suggested sequencing

1. **C first** (small, tells us what actually fails and whether graph retrieval is justified).
2. **A second** (cheap wins; likely enough for alias/co-occurrence issues).
3. **B only if C shows** relational/global questions justify graph extraction costs.

## 4. Open questions for later evaluation

- What share of real user questions are true multi-hop relational or corpus-global vs lookup/extraction? The eval suite should reflect that mix.
- On target hardware tiers, what is an acceptable ingest-time and VRAM budget for cached local-LLM relation extraction?
- Do typed ontologies need to be per-industry, or should relation extraction be open-vocabulary with normalization?
- For global questions, is it acceptable to use summary-only evidence, or must every claim trace to a chunk span?
- Should extraction run eagerly on ingest, lazily when a document is first queried, or as a background opt-in setting?
