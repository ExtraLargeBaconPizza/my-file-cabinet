# MyFileCabiNet Evaluation Suite

Structured evaluation data generated from the catalog in [`../EVALUATION_DATASETS.md`](../EVALUATION_DATASETS.md).

Each of the eight benchmark domains contains:

- `raw/<dataset>/` - downloaded source files (see `download_datasets.py`)
- `docs/` - ingestion-ready documents used by the benchmark (text, CSV, PDF, EML, GeoJSON)
- `test_cases.json` - 25 Q&A cases with expected answers, evidence, and source references

`document_type/` holds standalone document-type fixtures and the manual question list in `document_type_test.md`.

| Domain | Datasets | Docs | Test cases |
| :--- | :--- | ---: | ---: |
| `explicit_abstention` | SQuAD 2.0, RGB, HaluEval | 13 | 25 |
| `multihop_reasoning` | MuSiQue, HotpotQA, 2WikiMultiHopQA | 244 | 25 |
| `real_estate_trades` | NYC DOB Permits, Open Toronto Permits, SEC-EDGAR REIT Leases, InterNACHI Reports | 19 | 25 |
| `healthcare` | PubMedQA, BioASQ (Task B), Synthea EHR | 27 | 25 |
| `clinic_info` | Synthea Clinic Records | 17 | 25 |
| `accounting_finance` | TAT-QA, FinQA | 25 | 25 |
| `legal_compliance` | CUAD, ContractNLI, Open Ottawa Portal | 27 | 25 |
| `general_business` | QMSum, Enron Email Dataset | 12 | 25 |

## Layout Overview

```text
data/eval/
|-- explicit_abstention/{docs,raw,test_cases.json}
|-- multihop_reasoning/{docs,raw,test_cases.json}
|-- real_estate_trades/{docs,raw,test_cases.json}
|-- healthcare/{docs,raw,test_cases.json}
|-- clinic_info/{docs,raw,test_cases.json}
|-- accounting_finance/{docs,raw,test_cases.json}
|-- legal_compliance/{docs,raw,test_cases.json}
|-- general_business/{docs,raw,test_cases.json}
|-- document_type/                        # standalone document-type fixtures + document_type_test.md
|-- download_datasets.py                  # resumable downloader
|-- build_eval_suite.py                   # builds docs + test cases
|-- run_benchmark.py                      # evaluates cases with metrics/research reports
|-- manifest.json
`-- README.md
```

## Re-running

```powershell
backend\.venv\Scripts\python.exe data\eval\download_datasets.py
backend\.venv\Scripts\python.exe data\eval\build_eval_suite.py
```

Run benchmarks (requires local llama-server; writes JSONL + JSON/Markdown reports under `data/eval/reports/`):

```powershell
backend\.venv\Scripts\python.exe data\eval\run_benchmark.py
backend\.venv\Scripts\python.exe data\eval\run_benchmark.py explicit_abstention accounting_finance --llm-judge
```

Answer verification mode can be overridden with `--verification-mode off|shadow|enforce` (default from `app_config.json`). Reports include verifier trigger rate, LLM calls, verifier-added latency, confidence buckets, answered-only source-doc hit rate, source-doc recall mean, and citation precision including zero-citation answered cases.

The downloader skips already-downloaded files. `build_eval_suite.py` refreshes only the eight domain `docs/` folders and `test_cases.json` files; it does not touch the existing `document_type/` fixtures.

## Notes

- Raw datasets are stored under <domain>/raw/<dataset>/ and are skipped on re-download.
- NYC DOB Permits raw file is a 50,000-row sample (ordered by issuance_date DESC) of the full Socrata dataset.
- SEC EDGAR REIT lease exhibits are Exhibit 10 documents returned by EDGAR full-text search for SIC 6798 (REITs).
- Open Ottawa includes a 1,000-feature sample from the Zoning Bylaw 2008-250 feature service plus consolidated by-law PDFs from ottawa.ca.
- BioASQ Task B is the public Hugging Face mirror (jmhb/BioASQ-taskb); the official participants area requires registration.
- 2WikiMultiHopQA is the Hugging Face mirror (xanhho/2WikiMultihopQA); the linked GitHub repository is no longer available.
- Enron raw archive is complete; docs/ contains 10 representative emails for ingestion and Q&A.
- InterNACHI docs/ contains the downloaded sample inspection report PDFs.
- clinic_info raw/ contains the MITRE Synthea 100-patient CSV and FHIR R4 sample zips; docs/clinic_records/ contains cleaned UTF-8 CSV core clinical tables plus two cleaned FHIR R4 patient bundles for the top multi-visit patients.
