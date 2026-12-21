# MyFileCabiNet: Benchmark & Evaluation Datasets

This document catalogs open-source, publicly accessible datasets used to evaluate the retrieval, reasoning, and explicit abstention capabilities of **MyFileCabiNet** across all supported domain presets and core architectural modules.

All listed datasets are pre-annotated and cleared for computational research and benchmarking without requiring institutional ethics (IRB) review.

---

## 1. Explicit Abstention & Refusal (Testing "I Don't Know")
*Evaluates whether the system safely refuses to answer when evidence is absent, contradictory, or insufficient, rather than hallucinating.*

| Dataset | Primary Focus | Document Types | Source Link |
| :--- | :--- | :--- | :--- |
| **SQuAD 2.0** | 50,000+ adversarially crafted unanswerable questions designed to measure True Negative / Safe Refusal rates. | Clean Prose (JSON) | [Hugging Face](https://huggingface.co/datasets/rajpurkar/squad_v2) |
| **RGB** | Benchmarks Negative Rejection (refusal when retrieved context is irrelevant) and noise robustness. | Text / Passages | [GitHub](https://github.com/chen700564/RGB) |
| **HaluEval** | 35,000 human/model-annotated hallucinated QA pairs to verify factual consistency detection. | QA Pairs (JSON) | [GitHub](https://github.com/RUCAIBox/HaluEval) |

---

## 2. Multi-Hop Synthesis (Testing `agent.py` Sub-Queries)
*Evaluates whether the iterative agent decomposes complex cross-document queries into sequential retrieval hops ($H \le 3$).*

| Dataset | Primary Focus | Document Types | Source Link |
| :--- | :--- | :--- | :--- |
| **MuSiQue** | Multi-hop questions composed via single-hop steps. Explicitly designed to prevent single-chunk shortcut answering. | Multi-Document Text | [Hugging Face](https://huggingface.co/datasets/dgslibisey/MuSiQue) / [GitHub](https://github.com/stonybrooknlp/musique) |
| **HotpotQA** | Cross-document reasoning with distractor passages to stress-test Cross-Encoder reranker filtering (`bge-reranker-v2-m3`). | Multi-Document Text | [Hugging Face](https://huggingface.co/datasets/hotpotqa/hotpot_qa) / [Official Site](https://hotpotqa.github.io/) |
| **2WikiMultiHopQA** | Multi-hop QA with explicit entity-relationship paths and structured evidence chains. | Text + Entity Triples | [Hugging Face](https://huggingface.co/datasets/xanhho/2WikiMultihopQA) |

---

## 3. Real Estate & Trades
*Evaluates multi-format ingestion, building code compliance, lease abstraction, and inspection checklist parsing.*

| Dataset | Primary Focus | Document Types | Source Link |
| :--- | :--- | :--- | :--- |
| **NYC DOB Permits** | Municipal building permit logs, occupancy classifications, contractor IDs, and expiration tracking. | Tabular (CSV) | [NYC OpenData](https://data.cityofnewyork.us/Housing-Development/DOB-Permit-Issuance/ipu4-2q9a) |
| **Open Toronto Permits** | Active and historical municipal building permits and zoning approval records. | Tabular (CSV / GeoJSON) | [Open Toronto](https://open.toronto.ca/dataset/building-permits-active/) |
| **SEC-EDGAR REIT Leases** | Real commercial leases, rent rolls, and CAM expense sheets filed under Exhibit 10 of REIT Form 10-K/8-K. | Complex PDFs, XLSX | [SEC EDGAR Search](https://www.sec.gov/edgar/searchedgar/companysearch) |
| **InterNACHI Reports** | Full building inspection reports with checklists, electrical/HVAC age tables, and embedded defect images. | Multi-column PDFs + Images | [InterNACHI](https://www.nachi.org/inspection-reports.htm) |

---

## 4. Healthcare
*Evaluates clinical terminology matching, diagnostic abstention, and multi-format medical record ingestion.*

| Dataset | Primary Focus | Document Types | Source Link |
| :--- | :--- | :--- | :--- |
| **PubMedQA** | Clinical research QA containing `yes`, `no`, and `maybe` labels. The `maybe` subset benchmarks abstention on inconclusive data. | Scientific Abstracts (JSON) | [Hugging Face](https://huggingface.co/datasets/qiaojin/PubMedQA) / [Official Site](https://pubmedqa.github.io/) |
| **BioASQ (Task B)** | Real clinical and biomedical questions evaluated against exact passage spans and medical entity codes. | Scientific Papers (JSON) | [Official Site](http://bioasq.org/) |
| **Synthea EHR** | Synthetic electronic health records containing patient clinical histories, medication logs, and encounters. | HL7 FHIR JSON, CSV | [GitHub](https://github.com/synthetichealth/synthea) |

---

## 4b. Clinic & Patient Info
*Evaluates structured multi-table clinical SQL (Synthea CSV tables joined on patient/encounter IDs), FHIR R4 clinical note and chronology RAG, patient progression questions, and clinical safety/missing-field refusals.*

| Dataset | Primary Focus | Document Types | Source Link |
| :--- | :--- | :--- | :--- |
| **Synthea Clinic Records** | 100-patient synthetic clinic sample with cleaned core CSV tables (patients, encounters, conditions, medications, observations, procedures, allergies, careplans, immunizations, providers, organizations, payers, payer_transitions, devices, supplies) plus cleaned FHIR R4 bundles for the top multi-visit patients. | CSV, FHIR R4 JSON Bundles | [Synthea Sample Data](https://synthetichealth.github.io/synthea-sample-data/) / [GitHub](https://github.com/synthetichealth/synthea) |

---

## 5. Accounting & Finance
*Evaluates embedded DuckDB Text-to-SQL tool generation, multi-sheet spreadsheets, and arithmetic precision.*

| Dataset | Primary Focus | Document Types | Source Link |
| :--- | :--- | :--- | :--- |
| **TAT-QA** | Financial reports with narrative text side-by-side with balance sheets. Questions require arithmetic operations over tables. | PDF, XLSX, JSON | [Hugging Face](https://huggingface.co/datasets/next-tat/TAT-QA) / [GitHub](https://github.com/NExTplusplus/TAT-QA) |
| **FinQA** | Form 10-K earnings reports requiring multi-step numerical calculation programs mapped to financial tables. | Financial 10-Ks (JSON) | [GitHub](https://github.com/czyssrs/FinQA) |

---

## 6. Legal & Compliance
*Evaluates clause identification, unanswerable queries, and temporal statutory hierarchy.*

| Dataset | Primary Focus | Document Types | Source Link |
| :--- | :--- | :--- | :--- |
| **CUAD** | 510 commercial legal contracts annotated across 41 clause types. Contains negative queries for missing clauses. | Legal PDFs, TXT, JSON | [Hugging Face](https://huggingface.co/datasets/theatticusproject/cuad) / [Atticus Project](https://www.atticusprojectai.org/cuad) |
| **ContractNLI** | Natural language inference over NDAs (Entailment, Contradiction, Not-Mentioned) to test conflict detection. | Legal Contracts (JSON) | [GitHub](https://github.com/stanfordnlp/contract-nli) / [Stanford NLP](https://stanfordnlp.github.io/contract-nli/) |
| **Open Ottawa Portal** | Municipal bylaws, zoning regulations, and council resolutions (ideal for testing 2015 vs. 2024 amendments). | Municipal PDFs | [Open Ottawa](https://open.ottawa.ca/) |

---

## 7. General Business
*Evaluates operational policy handbooks, email thread tracing, and multi-speaker meetings.*

| Dataset | Primary Focus | Document Types | Source Link |
| :--- | :--- | :--- | :--- |
| **QMSum** | Multi-speaker corporate product meeting transcripts paired with specific factual and summary queries. | Meeting Transcripts (JSON) | [GitHub](https://github.com/Yale-LILY/QMSum) |
| **Enron Email Dataset** | Real corporate email correspondence across internal business departments, threads, and attachments. | `.eml`, `.msg`, Plaintext | [CMU Archive](https://www.cs.cmu.edu/~enron/) |

---

## Test Suite Layout (`data/eval/`)

The evaluation suite is generated by the scripts under `data/eval/`:

- `download_datasets.py` - resumable downloader for all raw datasets into `<domain>/raw/<dataset>/`
- `build_eval_suite.py` - builds ingestion-ready `docs/` and 25 Q&A `test_cases.json` per domain, plus `manifest.json` and `README.md`
- `manifest.json` - dataset source URLs, download status, doc/case counts, and byte sizes
- `README.md` - generated overview and re-run instructions

```text
data/eval/
├── explicit_abstention/{raw,docs,test_cases.json}
├── multihop_reasoning/{raw,docs,test_cases.json}
├── real_estate_trades/{raw,docs,test_cases.json}
├── healthcare/{raw,docs,test_cases.json}
├── accounting_finance/{raw,docs,test_cases.json}
├── legal_compliance/{raw,docs,test_cases.json}
├── general_business/{raw,docs,test_cases.json}
├── document_type/              # standalone format fixtures + document_type_test.md
├── download_datasets.py
├── build_eval_suite.py
├── manifest.json
└── README.md
```

Rebuild or refresh everything from the project root:

```powershell
backend\.venv\Scripts\python.exe data\eval\download_datasets.py
backend\.venv\Scripts\python.exe data\eval\build_eval_suite.py
```