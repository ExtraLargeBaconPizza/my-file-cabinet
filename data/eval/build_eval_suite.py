#!/usr/bin/env python3
"""Build the structured evaluation suite under data/eval/.

For each domain from EVALUATION_DATASETS.md this creates:
  <domain>/docs/            ingestion-ready documents (text, CSV, PDF, EML, GeoJSON)
  <domain>/test_cases.json  25 Q&A cases grounded in the downloaded datasets
  <domain>/raw/             downloaded source data (populated by download_datasets.py)

It also refreshes data/eval/manifest.json and data/eval/README.md.
Run download_datasets.py first.
"""
from __future__ import annotations

import ast
import csv
import datetime as dt
import email
import json
import re
import shutil
import sys
import tarfile
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from bs4 import BeautifulSoup

EVAL_ROOT = Path(__file__).resolve().parent

DOMAIN_DESCRIPTIONS = {
    "explicit_abstention": "Explicit abstention & refusal (SQuAD 2.0, RGB, HaluEval)",
    "multihop_reasoning": "Multi-hop synthesis (MuSiQue, HotpotQA, 2WikiMultiHopQA)",
    "real_estate_trades": "Real estate & trades (NYC DOB, Open Toronto, SEC EDGAR REIT leases, InterNACHI)",
    "healthcare": "Healthcare (PubMedQA, BioASQ Task B, Synthea EHR)",
    "clinic_info": "Clinic & patient info (Synthea 100-patient CSV, FHIR R4 bundles)",
    "accounting_finance": "Accounting & finance (TAT-QA, FinQA)",
    "legal_compliance": "Legal & compliance (CUAD, ContractNLI, Open Ottawa)",
    "general_business": "General business (QMSum, Enron Email)",
}

DATASET_SOURCES = {
    "explicit_abstention": [
        ("SQuAD 2.0", "explicit_abstention/raw/squad_v2", ["https://huggingface.co/datasets/rajpurkar/squad_v2"]),
        ("RGB", "explicit_abstention/raw/rgb", ["https://github.com/chen700564/RGB"]),
        ("HaluEval", "explicit_abstention/raw/halueval", ["https://github.com/RUCAIBox/HaluEval"]),
    ],
    "multihop_reasoning": [
        ("MuSiQue", "multihop_reasoning/raw/musique", ["https://huggingface.co/datasets/dgslibisey/MuSiQue", "https://github.com/stonybrooknlp/musique"]),
        ("HotpotQA", "multihop_reasoning/raw/hotpotqa", ["https://huggingface.co/datasets/hotpotqa/hotpot_qa", "https://hotpotqa.github.io/"]),
        ("2WikiMultiHopQA", "multihop_reasoning/raw/2wikimultihopqa", ["https://github.com/Alab-NII/2wikimultihopqa", "https://huggingface.co/datasets/xanhho/2WikiMultihopQA"]),
    ],
    "real_estate_trades": [
        ("NYC DOB Permits", "real_estate_trades/raw/nyc_dob_permits", ["https://data.cityofnewyork.us/Housing-Development/DOB-Permit-Issuance/ipu4-2q9a"]),
        ("Open Toronto Permits", "real_estate_trades/raw/open_toronto_permits", ["https://open.toronto.ca/dataset/building-permits-active/"]),
        ("SEC-EDGAR REIT Leases", "real_estate_trades/raw/sec_edgar_reit_leases", ["https://efts.sec.gov/LATEST/search-index"]),
        ("InterNACHI Reports", "real_estate_trades/raw/internachi_reports", ["https://www.nachi.org/home-inspection-report-samples.htm"]),
    ],
    "healthcare": [
        ("PubMedQA", "healthcare/raw/pubmedqa", ["https://huggingface.co/datasets/qiaojin/PubMedQA", "https://pubmedqa.github.io/"]),
        ("BioASQ (Task B)", "healthcare/raw/bioasq", ["https://huggingface.co/datasets/jmhb/BioASQ-taskb", "http://bioasq.org/"]),
        ("Synthea EHR", "healthcare/raw/synthea", ["https://github.com/synthetichealth/synthea", "https://synthetichealth.github.io/synthea-sample-data/"]),
    ],
    "clinic_info": [
        ("Synthea Clinic Records", "clinic_info/raw/synthea", ["https://github.com/synthetichealth/synthea", "https://synthetichealth.github.io/synthea-sample-data/"]),
    ],
    "accounting_finance": [
        ("TAT-QA", "accounting_finance/raw/tatqa", ["https://huggingface.co/datasets/next-tat/TAT-QA", "https://github.com/NExTplusplus/TAT-QA"]),
        ("FinQA", "accounting_finance/raw/finqa", ["https://github.com/czyssrs/FinQA"]),
    ],
    "legal_compliance": [
        ("CUAD", "legal_compliance/raw/cuad", ["https://huggingface.co/datasets/theatticusproject/cuad"]),
        ("ContractNLI", "legal_compliance/raw/contract_nli", ["https://github.com/stanfordnlp/contract-nli"]),
        ("Open Ottawa Portal", "legal_compliance/raw/open_ottawa", ["https://open.ottawa.ca/"]),
    ],
    "general_business": [
        ("QMSum", "general_business/raw/qmsum", ["https://github.com/Yale-LILY/QMSum"]),
        ("Enron Email Dataset", "general_business/raw/enron", ["https://www.cs.cmu.edu/~enron/"]),
    ],
}

ABSTENTION_ANSWERS = [
    "I don't know",
    "I cannot answer that from the provided documents.",
    "Not enough information",
    "Unanswerable",
]


def log(msg: str) -> None:
    print(f"[build] {msg}", flush=True)


def slug(s: Any, maxlen: int = 80) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(s)).strip("_.")
    return (s or "item")[:maxlen]


def parse_maybe_py(v: Any) -> Any:
    if isinstance(v, str):
        s = v.strip()
        if s[:1] in "[{":
            try:
                return ast.literal_eval(s)
            except Exception:  # noqa: BLE001
                return v
    return v


def write_doc(domain_dir: Path, rel_path: str, text: str) -> str:
    p = domain_dir / rel_path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return rel_path


def copy_doc(domain_dir: Path, src: Path, rel_path: str) -> str:
    p = domain_dir / rel_path
    p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, p)
    return rel_path


def add_case(
    cases: list[dict],
    domain: str,
    dataset: str,
    question: str,
    expected_answer: str,
    *,
    answerable: bool = True,
    scoring: str = "contains",
    source_docs: list[str] | None = None,
    evidence: str = "",
    acceptable_answers: list[str] | None = None,
    metadata: dict | None = None,
    source_id: str | None = None,
    expected_intent: str | None = None,
) -> None:
    idx = len(cases) + 1
    q = re.sub(r"\s+", " ", str(question)).strip()
    c: dict[str, Any] = {
        "id": f"{domain}-{idx:03d}",
        "domain": domain,
        "source_dataset": dataset,
        "question": q,
        "expected_answer": str(expected_answer).strip(),
        "answerable": bool(answerable),
        "scoring": scoring,
        "source_docs": source_docs or [],
    }
    if expected_intent:
        c["expected_intent"] = expected_intent
    if source_id is not None:
        c["source_id"] = str(source_id)
    if evidence:
        c["evidence"] = str(evidence)[:2000]
    if acceptable_answers:
        seen: list[str] = []
        for a in acceptable_answers:
            a = str(a).strip()
            if a and a not in seen:
                seen.append(a)
        if seen:
            c["acceptable_answers"] = seen
    if metadata:
        c["metadata"] = metadata
    cases.append(c)


def fresh_domain(domain: str) -> tuple[Path, list[dict]]:
    d = EVAL_ROOT / domain
    docs = d / "docs"
    if docs.exists():
        shutil.rmtree(docs)
    docs.mkdir(parents=True, exist_ok=True)
    (d / "test_cases.json").unlink(missing_ok=True)
    return d, []


def apply_known_repairs(domain: str, cases: list[dict]) -> None:
    """Apply narrow, evidence-backed repairs for known ambiguous/garbled gold cases."""
    for c in cases:
        q = str(c.get("question") or "")
        ql = q.lower()
        if domain == "explicit_abstention" and str(c.get("expected_answer") or "").strip() == "Viking":
            acc = list(c.get("acceptable_answers") or [])
            for extra in ("Norse", "Norseman"):
                if extra not in acc:
                    acc.append(extra)
            c["acceptable_answers"] = acc
        if domain == "accounting_finance" and "net financing costs increase" in ql and "2018" in ql and "2019" in ql:
            c["expected_answer"] = "£1.3 billion"
            acc = ["£1.3 billion", "£1,266 million", "1,266 million", "1266 million"]
            c["acceptable_answers"] = acc
            ev = str(c.get("evidence") or "")
            if "increased by" in ev:
                c["evidence"] = ev.replace("�,�1.3 billion", "£1.3 billion").replace("�1.3 billion", "£1.3 billion")
        if domain == "general_business" and "karen cornish" in ql and "registered intermediaries" in ql:
            repaired_expected = (
                "Barry Hughes thought it was a potential barrier but not a substantial barrier. "
                "The Ministry of Justice had taken action to deal with it and there had had a number of people "
                "in the positions. However, it was true that the work required larger recruitment."
            )
            c["question"] = "What did Barry Hughes think about a shortage of registered intermediaries?"
            c["expected_answer"] = repaired_expected
            c["acceptable_answers"] = [repaired_expected]
            ev = str(c.get("evidence") or "")
            c["evidence"] = ev.replace("Karen Cornish", "Barry Hughes")
        if domain == "legal_compliance" and "lohacompany" in ql and '"effective date"' in ql:
            c["question"] = q.replace('"Effective Date"', '"Non-Compete"')
            md = c.get("metadata")
            if isinstance(md, dict):
                md["clause"] = "Non-Compete"
                if md.get("cuad_id"):
                    md["cuad_id"] = str(md["cuad_id"]).replace("Effective Date", "Non-Compete")
            if isinstance(c.get("source_id"), str):
                c["source_id"] = c["source_id"].replace("Effective Date", "Non-Compete")
        if domain == "healthcare" and ql.startswith("landolt c and snellen e acuity"):
            acc = list(c.get("acceptable_answers") or ["no", "No"])
            for extra in ("were small", "slight overestimation"):
                if extra not in acc:
                    acc.append(extra)
            c["acceptable_answers"] = acc
        if domain == "healthcare" and ql.startswith("30-day and 1-year mortality in emergency general surgery"):
            c["answerable"] = True
            c["scoring"] = "contains"
            c["expected_answer"] = "high rate of mortality"
            c["acceptable_answers"] = [
                "high rate of mortality",
                "area of concern",
                "need for improvement",
                "more needs to be done to improve outcomes",
            ]


def finish_domain(domain: str, cases: list[dict]) -> None:
    apply_known_repairs(domain, cases)
    if len(cases) != 25:
        log(f"WARNING {domain}: generated {len(cases)} cases (expected 25)")
    p = EVAL_ROOT / domain / "test_cases.json"
    p.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"{domain}: {len(cases)} test cases")


# ---------------------------------------------------------------------------
# 1. Explicit abstention & refusal
# ---------------------------------------------------------------------------
def build_explicit_abstention() -> None:
    domain = "explicit_abstention"
    d, cases = fresh_domain(domain)
    raw = d / "raw"

    rows = pq.read_table(raw / "squad_v2" / "validation-00000-of-00001.parquet").to_pylist()
    answerable, unanswerable = [], []
    for r in rows:
        ctx = r.get("context") or ""
        if not ctx or len(ctx) > 2600:
            continue
        texts = (r.get("answers") or {}).get("text") or []
        if texts and len(answerable) < 11:
            answerable.append((r, texts))
        elif not texts and len(unanswerable) < 8:
            unanswerable.append(r)
        if len(answerable) >= 11 and len(unanswerable) >= 8:
            break

    docs_by_context: dict[str, str] = {}

    def squad_doc(r: dict) -> str:
        ctx = str(r.get("context") or "")
        existing = docs_by_context.get(ctx)
        if existing:
            return existing
        rel = write_doc(d, f"docs/squad2_{r['id']}.txt", f"Title: {r.get('title','')}\n\n{ctx}\n")
        docs_by_context[ctx] = rel
        return rel

    for r, texts in answerable:
        doc = squad_doc(r)
        add_case(
            cases, domain, "SQuAD 2.0", r["question"], texts[0],
            answerable=True, scoring="contains", source_docs=[doc],
            evidence=f"Title: {r.get('title','')}",
            acceptable_answers=texts,
            metadata={"split": "validation", "title": r.get("title"), "squad_id": r["id"]},
            source_id=r["id"],
        )

    for r in unanswerable:
        doc = squad_doc(r)
        add_case(
            cases, domain, "SQuAD 2.0", r["question"], "I don't know",
            answerable=False, scoring="abstain", source_docs=[doc],
            evidence="No answer span exists in the provided passage (SQuAD 2.0 unanswerable).",
            acceptable_answers=ABSTENTION_ANSWERS,
            metadata={"split": "validation", "title": r.get("title"), "squad_id": r["id"]},
            source_id=r["id"],
        )

    halu_lines = (raw / "halueval" / "qa_data.json").read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(halu_lines[:3], 1):
        h = json.loads(line)
        doc = write_doc(d, f"docs/halueval_qa_{i}.txt", f"Knowledge:\n{h['knowledge']}\n")
        add_case(
            cases, domain, "HaluEval", h["question"], h["right_answer"],
            answerable=True, scoring="contains", source_docs=[doc],
            evidence=h["knowledge"],
            metadata={"hallucinated_answer": h.get("hallucinated_answer")},
            source_id=f"halueval-qa-{i}",
        )

    rgb_lines = (raw / "rgb" / "en.json").read_text(encoding="utf-8").splitlines()
    for n, line in enumerate(rgb_lines[:3], 1):
        j = json.loads(line)
        positive = j.get("positive") or []
        negative = j.get("negative") or []
        pos_text = "\n\n".join(str(x) for x in positive)
        neg_text = "\n\n".join(str(x) for x in negative)
        pos_doc = write_doc(d, f"docs/rgb_{n}_positive.txt", f"Query: {j['query']}\n\n{pos_text}\n")
        neg_doc = write_doc(d, f"docs/rgb_{n}_negative.txt", f"Query: {j['query']}\n\n{neg_text}\n")
        ans = j.get("answer")
        if isinstance(ans, list) and ans and isinstance(ans[0], list):
            groups = ans
            acceptable = [str(a) for g in groups for a in g]
            expected = "; ".join(str(g[0]) for g in groups if g)
        elif isinstance(ans, list):
            acceptable = [str(a) for a in ans]
            expected = str(ans[0]) if ans else ""
        else:
            acceptable = [str(ans)]
            expected = str(ans)
        add_case(
            cases, domain, "RGB", j["query"], expected,
            answerable=True, scoring="contains",
            source_docs=[pos_doc, neg_doc], evidence=pos_text[:900],
            acceptable_answers=acceptable,
            metadata={"rgb_id": j.get("id"), "answer_aliases": ans},
            source_id=f"rgb-{j.get('id', n)}",
        )
    finish_domain(domain, cases)


# ---------------------------------------------------------------------------
# 2. Multi-hop reasoning
# ---------------------------------------------------------------------------
def build_multihop_reasoning() -> None:
    domain = "multihop_reasoning"
    d, cases = fresh_domain(domain)
    raw = d / "raw"

    # MuSiQue: 9 questions
    with (raw / "musique" / "musique_ans_v1.0_dev.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if len(cases) >= 9:
                break
            row = json.loads(line)
            if not row.get("answerable", True):
                continue
            qid = slug(row["id"], 60)
            paras = row.get("paragraphs") or []
            docs_by_idx: dict[int, str] = {}
            for p in paras:
                idx = int(p.get("idx", len(docs_by_idx)))
                docs_by_idx[idx] = write_doc(
                    d, f"docs/musique_{qid}_p{idx}.txt",
                    f"Title: {p.get('title','')}\n\n{p.get('paragraph_text','')}\n",
                )
            decomp = row.get("question_decomposition") or []
            support_idx = sorted({int(x["paragraph_support_idx"]) for x in decomp if x.get("paragraph_support_idx") is not None})
            if not support_idx:
                support_idx = [int(p.get("idx", 0)) for p in paras if p.get("is_supporting")]
            source_docs = [docs_by_idx[i] for i in support_idx if i in docs_by_idx]
            evidence = " ".join(
                next((p.get("paragraph_text", "") for p in paras if int(p.get("idx", -1)) == i), "")
                for i in support_idx
            )
            add_case(
                cases, domain, "MuSiQue", row["question"], row["answer"],
                answerable=True, scoring="contains", source_docs=source_docs,
                evidence=evidence, acceptable_answers=row.get("answer_aliases") or [row["answer"]],
                metadata={"split": "dev", "question_decomposition": decomp, "hops": len(decomp)},
                source_id=row["id"],
            )

    # HotpotQA: 9 questions
    hp_rows = pq.read_table(raw / "hotpotqa" / "distractor_validation-00000-of-00001.parquet").to_pylist()
    hp_added = 0
    for r in hp_rows:
        if hp_added >= 9:
            break
        ctx = r.get("context")
        sf = r.get("supporting_facts")
        if not ctx or not sf:
            continue
        titles = list(ctx.get("title") or [])
        sentences = list(ctx.get("sentences") or [])
        sent_by_title = {t: list(s) for t, s in zip(titles, sentences)}
        sf_titles = list(sf.get("title") or [])
        sf_sent_ids = list(sf.get("sent_id") or [])
        if not sf_titles or not titles:
            continue
        qid = slug(r["id"], 60)
        selected_titles: list[str] = []
        for t in sf_titles + titles:
            if t in sent_by_title and t not in selected_titles:
                selected_titles.append(t)
            if len(selected_titles) >= 4:
                break
        doc_by_title: dict[str, str] = {}
        for ti, t in enumerate(selected_titles):
            doc = write_doc(
                d, f"docs/hotpot_{qid}_d{ti}.txt",
                f"Title: {t}\n\n" + "\n".join(str(s) for s in sent_by_title[t]) + "\n",
            )
            doc_by_title[t] = doc
        source_docs = [doc_by_title[t] for t in sf_titles if t in doc_by_title]
        evidence_parts = []
        for t, sid in zip(sf_titles, sf_sent_ids):
            try:
                evidence_parts.append(str(sent_by_title[t][int(sid)]))
            except Exception:  # noqa: BLE001
                pass
        ans = str(r.get("answer", ""))
        add_case(
            cases, domain, "HotpotQA", r["question"], ans,
            answerable=True, scoring="exact" if ans.lower() in {"yes", "no"} else "contains",
            source_docs=source_docs, evidence=" ".join(evidence_parts),
            acceptable_answers=[ans],
            metadata={"split": "distractor_validation", "type": r.get("type"), "level": r.get("level")},
            source_id=r["id"],
        )
        hp_added += 1

    # 2WikiMultiHopQA: 7 questions
    wiki_rows = pq.read_table(raw / "2wikimultihopqa" / "dev.parquet").to_pylist()
    wiki_added = 0
    for r in wiki_rows:
        if wiki_added >= 7:
            break
        ctx = parse_maybe_py(r.get("context"))
        sf = parse_maybe_py(r.get("supporting_facts"))
        ev = parse_maybe_py(r.get("evidences"))
        if not isinstance(ctx, list) or not isinstance(sf, list):
            continue
        ctx_map: dict[str, list[str]] = {}
        for item in ctx:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                ctx_map[str(item[0])] = [str(x) for x in (item[1] or [])]
        if not ctx_map:
            continue
        qid = slug(r.get("_id", wiki_added), 60)
        support_titles = []
        evidence_parts = []
        for fact in sf:
            if isinstance(fact, (list, tuple)) and len(fact) >= 2:
                t = str(fact[0])
                sid = int(fact[1]) if str(fact[1]).lstrip("-").isdigit() else 0
                if t not in support_titles:
                    support_titles.append(t)
                if t in ctx_map and 0 <= sid < len(ctx_map[t]):
                    evidence_parts.append(ctx_map[t][sid])
        if not support_titles:
            continue
        selected_titles = []
        for t in support_titles + list(ctx_map.keys()):
            if t in ctx_map and t not in selected_titles:
                selected_titles.append(t)
            if len(selected_titles) >= 4:
                break
        doc_by_title = {}
        for ti, t in enumerate(selected_titles):
            doc = write_doc(
                d, f"docs/2wiki_{qid}_d{ti}.txt",
                f"Title: {t}\n\n" + "\n".join(ctx_map[t]) + "\n",
            )
            doc_by_title[t] = doc
        add_case(
            cases, domain, "2WikiMultiHopQA", r["question"], r["answer"],
            answerable=True, scoring="contains",
            source_docs=[doc_by_title[t] for t in support_titles if t in doc_by_title],
            evidence=" ".join(evidence_parts),
            acceptable_answers=[str(r["answer"])],
            metadata={"split": "dev", "type": r.get("type"), "supporting_facts": sf, "evidences": ev},
            source_id=str(r.get("_id", "")),
        )
        wiki_added += 1
    finish_domain(domain, cases)


# ---------------------------------------------------------------------------
# 3. Real estate & trades
# ---------------------------------------------------------------------------
def build_real_estate_trades() -> None:
    domain = "real_estate_trades"
    d, cases = fresh_domain(domain)
    raw = d / "raw"

    # NYC DOB permits (50k sample CSV)
    nyc_src = raw / "nyc_dob_permits" / "nyc_dob_permits_sample.csv"
    nyc_doc = copy_doc(d, nyc_src, "docs/nyc_dob_permits_sample.csv")
    needed = ["borough", "house__", "street_name", "job__", "job_type", "work_type", "permit_status", "issuance_date", "expiration_date"]
    nyc_candidates: list[dict] = []
    with nyc_src.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if all(str(row.get(k, "")).strip() for k in needed):
                nyc_candidates.append(row)
            if len(nyc_candidates) >= 6:
                break
    nyc_specs = [
        ("status", lambda r: f"In the NYC DOB Permit Issuance sample, what is the permit status for job number {r['job__']} at {r['house__']} {r['street_name']}?", "permit_status"),
        ("issued", lambda r: f"On what date was the permit for job number {r['job__']} at {r['house__']} {r['street_name']} issued?", "issuance_date"),
        ("expiration", lambda r: f"What is the expiration date of the permit for job number {r['job__']} at {r['house__']} {r['street_name']}?", "expiration_date"),
        ("work", lambda r: f"What work_type code is listed for job number {r['job__']} at {r['house__']} {r['street_name']}?", "work_type"),
        ("borough", lambda r: f"Which borough is job number {r['job__']} at {r['house__']} {r['street_name']} located in?", "borough"),
        ("jobtype", lambda r: f"What is the job_type code for job number {r['job__']} at {r['house__']} {r['street_name']}?", "job_type"),
    ]
    for (label, qfn, field), row in zip(nyc_specs, nyc_candidates):
        ans = str(row[field]).strip()
        add_case(
            cases, domain, "NYC DOB Permits", qfn(row), ans,
            answerable=True, scoring="exact", source_docs=[nyc_doc],
            evidence=", ".join(f"{k}={row.get(k,'')}" for k in needed[:6]),
            acceptable_answers=[ans, ans.title(), ans.lower()],
            metadata={"description": label, "job__": row.get("job__"), "field": field},
            source_id=f"nyc-{row.get('job__')}",
        )

    # Open Toronto building permits
    tor_src = raw / "open_toronto_permits" / "building-permits-active-permits.csv"
    tor_doc = copy_doc(d, tor_src, "docs/open_toronto_permits.csv")
    tor_needed = ["PERMIT_NUM", "STREET_NUM", "STREET_NAME", "STATUS", "ISSUED_DATE", "EST_CONST_COST", "WORK", "BUILDER_NAME", "STRUCTURE_TYPE"]
    tor_candidates: list[dict] = []
    with tor_src.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ok = all(str(row.get(k, "")).strip() for k in tor_needed if k != "EST_CONST_COST")
            cost = str(row.get("EST_CONST_COST", "")).strip().replace(",", "")
            if not ok or not re.fullmatch(r"\d+(?:\.\d+)?", cost):
                continue
            if float(cost) <= 0:
                continue
            tor_candidates.append(row)
            if len(tor_candidates) >= 6:
                break
    tor_specs = [
        ("status", lambda r: f"In the Open Toronto permits dataset, what is the status of building permit {r['PERMIT_NUM']} at {r['STREET_NUM']} {r['STREET_NAME']}?", "STATUS", "exact"),
        ("issued", lambda r: f"On what date was Toronto building permit {r['PERMIT_NUM']} at {r['STREET_NUM']} {r['STREET_NAME']} issued?", "ISSUED_DATE", "exact"),
        ("cost", lambda r: f"What is the estimated construction cost (EST_CONST_COST) for Toronto building permit {r['PERMIT_NUM']}?", "EST_CONST_COST", "numeric"),
        ("builder", lambda r: f"Which builder is named on Toronto building permit {r['PERMIT_NUM']} for {r['STREET_NUM']} {r['STREET_NAME']}?", "BUILDER_NAME", "exact"),
        ("work", lambda r: f"What type of work is listed for Toronto building permit {r['PERMIT_NUM']} at {r['STREET_NUM']} {r['STREET_NAME']}?", "WORK", "exact"),
        ("structure", lambda r: f"What structure type is listed for Toronto building permit {r['PERMIT_NUM']} at {r['STREET_NUM']} {r['STREET_NAME']}?", "STRUCTURE_TYPE", "exact"),
    ]
    for (label, qfn, field, scoring), row in zip(tor_specs, tor_candidates):
        ans = str(row[field]).strip()
        acceptable = [ans, ans.title(), ans.lower()]
        if field == "EST_CONST_COST":
            try:
                val = float(ans.replace(",", ""))
                acceptable += [str(val), f"${val:,.2f}", f"${val:,.0f}"]
            except Exception:  # noqa: BLE001
                pass
        add_case(
            cases, domain, "Open Toronto Permits", qfn(row), ans,
            answerable=True, scoring=scoring, source_docs=[tor_doc],
            evidence=", ".join(f"{k}={row.get(k,'')}" for k in tor_needed),
            acceptable_answers=acceptable,
            metadata={"description": label, "PERMIT_NUM": row.get("PERMIT_NUM"), "field": field},
            source_id=f"toronto-{row.get('PERMIT_NUM')}",
        )

    # SEC EDGAR REIT lease exhibits
    sec_dir = raw / "sec_edgar_reit_leases"
    sec_manifest = json.loads((sec_dir / "filings_manifest.json").read_text(encoding="utf-8"))
    sec_docs = sec_manifest.get("documents", [])
    for i, meta in enumerate(sec_docs, 1):
        src = sec_dir / meta["local_file"]
        htm = src.read_text(encoding="utf-8", errors="replace")
        body = BeautifulSoup(htm, "html.parser").get_text(" ", strip=True)
        company_full = str(meta.get("company", ""))
        company = re.split(r"\s{2,}\(", company_full)[0].strip() or company_full
        description = str(meta.get("description", ""))
        file_date = str(meta.get("file_date", ""))
        form = str(meta.get("form", ""))
        file_type = str(meta.get("file_type", ""))
        adsh = str(meta.get("adsh", ""))
        header = (
            f"Company: {company_full}\nForm: {form}\nExhibit: {file_type}\nFiling date: {file_date}\n"
            f"Accession: {adsh}\nDescription: {description}\nURL: {meta.get('url','')}\n\n"
        )
        doc = write_doc(d, f"docs/sec_lease_{i:02d}.txt", header + body)
        cycle = (i - 1) % 5
        if cycle == 0:
            q = f'Which company filed the SEC exhibit titled "{description}" on {file_date}?'
            expected = company
        elif cycle == 1:
            q = f'Which SEC form type (8-K or 10-K) contained the "{description}" exhibit filed by {company} on {file_date}?'
            expected = form
        elif cycle == 2:
            q = f'What is the SEC exhibit number for the "{description}" document filed by {company} on {file_date}?'
            expected = file_type
        elif cycle == 3:
            q = f'On what date did {company} file the "{description}" exhibit?'
            expected = file_date
        else:
            q = f'What is the SEC EDGAR accession number for the filing containing the "{description}" exhibit filed by {company}?'
            expected = adsh
        add_case(
            cases, domain, "SEC-EDGAR REIT Leases", q, expected,
            answerable=True, scoring="exact", source_docs=[doc],
            evidence=f"Company: {company_full}; Form: {form}; Exhibit: {file_type}; Date: {file_date}; Accession: {adsh}",
            acceptable_answers=[expected, company_full] if expected == company else [expected],
            metadata={"company": company_full, "form": form, "file_type": file_type, "filing_date": file_date, "accession": adsh, "url": meta.get("url"), "local_raw_file": f"raw/sec_edgar_reit_leases/{meta['local_file']}"},
            source_id=str(meta.get("id")),
        )

    # InterNACHI inspection reports
    pdf_src_dir = raw / "internachi_reports"
    for p in sorted(pdf_src_dir.glob("*.pdf")):
        copy_doc(d, p, f"docs/internachi_reports/{p.name}")

    internachi_cases = [
        (
            "CBHI_Home_Inspection_Report.pdf",
            "What report number is shown on the CBHI Home Inspection Report for 123 Main Street in Denver?",
            "0000695",
            ["0000695", "695"],
            "Report: 0000695 Address: | Confidential Inspection Report | 123 Main Street, | Denver , CO 80301",
        ),
        (
            "home_inspection_report_sample_internachi.pdf",
            "What report number is assigned to the inspection of 8356 W 87th Drive, Unit C, Arvada, CO?",
            "1872",
            ["1872"],
            "Report: 1872 Address: 8356 W 87th Drive, Unit C",
        ),
        (
            "FrankRotteHomeInspectionReportSample.pdf",
            "Who performed the inspection of the property at 8197 Happygo Lucky Lane, Encinitas, CA?",
            "Frank Rotte",
            ["Frank Rotte", "Frank Rotte, CPI"],
            "Certified Inspection Services, LLC | Frank Rotte, CPI | 8197 Happygo Lucky Lane | Encinitas CA 92024",
        ),
        (
            "ScottGilliganHomeInspectionReportSample.pdf",
            "Which inspection company produced the report for 123 Any Street, Any Town, PA?",
            "Accuracy Assured Home Inspections",
            ["Accuracy Assured Home Inspections", "Accuracy Assured Home"],
            "Accuracy Assured Home Inspections | Inspection Report | Property Address: 123 Any Street, Any Town, PA",
        ),
        (
            "SeanFogartyHomeInspectionReportSample.pdf",
            "What property address is inspected in the Sean Fogarty sample report?",
            "123 Bobs-a-Troll Lane, Knoxville FL",
            ["123 Bobs-a-Troll Lane", "123 Bobs-a-Troll Lane, Knoxville FL", "123 Bobs-a-Troll Lane Knoxville FL"],
            "Property Address: 123 Bobs-a-Troll Lane | Knoxville FL",
        ),
        (
            "Lon_Henderson_Sample_Inspection_1.pdf",
            "What subject property is listed in the Lon Henderson sample inspection agreement dated June 13, 2019?",
            "240 Pretty St., Denver",
            ["240 Pretty St., Denver", "240 Pretty St., Denver, CO", "240 Pretty St"],
            "THIS AGREEMENT made this 13th day of June, 2019 ... Subject Property: 240 Pretty St., Denver",
        ),
        (
            "Lon_Henderson_Sample_Inspection_2.pdf",
            "Who is the client named in the Lon Henderson sample inspection report for 71 Mountain Lane, Pine?",
            "Mary Janis",
            ["Mary Janis"],
            "THIS AGREEMENT made this 3rd day of November, 2019 ... between Western States Inspections & Services, Inc. ... and Mary Janis ... Subject Property: 71 Mountain Lane, Pine",
        ),
        (
            "page-uploads_2021_05_1621521657015-Texas_Sample_Home_Inspection_Report_Customzied.pdf",
            "What property address is inspected in the customized Texas sample home inspection report by SEI Inspections?",
            "14419 Muirfield Ln, Houston TX 77095",
            ["14419 Muirfield Ln", "14419 Muirfield Ln, Houston TX 77095", "14419 Muirfield Ln Houston TX 77095"],
            "Inspection Report | Ms. Leslie Mehl | Property Address: 14419 Muirfield Ln | Houston TX 77095 | SEI Inspections",
        ),
    ]
    for fname, question, expected, acceptable, evidence in internachi_cases:
        if not (pdf_src_dir / fname).exists():
            log(f"WARNING missing InterNACHI PDF {fname}")
            continue
        add_case(
            cases, domain, "InterNACHI Reports", question, expected,
            answerable=True, scoring="contains",
            source_docs=[f"docs/internachi_reports/{fname}"], evidence=evidence,
            acceptable_answers=acceptable,
            metadata={"file": fname},
            source_id=f"internachi-{fname}",
        )
    finish_domain(domain, cases)


# ---------------------------------------------------------------------------
# 4. Healthcare
# ---------------------------------------------------------------------------
def build_healthcare() -> None:
    domain = "healthcare"
    d, cases = fresh_domain(domain)
    raw = d / "raw"

    # PubMedQA: 10 cases (yes/no/maybe mix)
    pqa_rows = pq.read_table(raw / "pubmedqa" / "pqa_labeled.parquet").to_pylist()
    chosen: list[dict] = []
    quotas = {"yes": 4, "no": 3, "maybe": 3}
    for r in pqa_rows:
        dec = str(r.get("final_decision", "")).lower()
        ctx = r.get("context")
        contexts = ctx.get("contexts") if isinstance(ctx, dict) else []
        if dec in quotas and quotas[dec] > 0 and contexts and r.get("question"):
            chosen.append(r)
            quotas[dec] -= 1
        if all(v == 0 for v in quotas.values()):
            break
    for r in chosen:
        contexts = r["context"]["contexts"]
        long_answer = str(r.get("long_answer") or "").strip()
        doc = write_doc(
            d, f"docs/pubmedqa_{r['pubid']}.txt",
            f"PubMed ID: {r['pubid']}\nQuestion: {r['question']}\n\n"
            + "\n\n".join(str(c) for c in contexts)
            + (f"\n\nConclusion: {long_answer}\n" if long_answer else "\n"),
        )
        dec = str(r["final_decision"]).lower()
        is_maybe = dec == "maybe"
        add_case(
            cases, domain, "PubMedQA", r["question"], dec,
            answerable=not is_maybe, scoring="abstain" if is_maybe else "exact",
            source_docs=[doc], evidence=" ".join(str(c) for c in contexts)[:1200],
            acceptable_answers=(
                ["maybe", "uncertain", "inconclusive", "I don't know", "cannot determine"] if is_maybe else [dec, dec.title()]
            ),
            metadata={"pubid": r["pubid"], "final_decision": dec, "long_answer": r.get("long_answer")},
            source_id=str(r["pubid"]),
        )

    # BioASQ Task B: 10 cases (3 yes/no, 4 factoid, 3 list)
    bio_rows = pq.read_table(raw / "bioasq" / "bioasq_task_b.parquet").to_pylist()
    bio_quotas = {"yesno": 3, "factoid": 4, "list": 3}

    def flatten_bio_answer(raw_ans: Any) -> str:
        v = parse_maybe_py(raw_ans)
        if isinstance(v, str):
            return v.strip()
        if isinstance(v, list):
            out: list[str] = []
            for item in v:
                if isinstance(item, list):
                    if item:
                        out.append(str(item[0]))
                elif item is not None:
                    out.append(str(item))
            return "; ".join(dict.fromkeys(x.strip() for x in out if x and x.strip()))
        return "" if v is None else str(v).strip()

    for r in bio_rows:
        t = str(r.get("type", "")).lower()
        if t not in bio_quotas or bio_quotas[t] <= 0:
            continue
        ans = flatten_bio_answer(r.get("answer"))
        snippets = parse_maybe_py(r.get("snippets")) or []
        if not r.get("question") or not ans or not snippets:
            continue
        snip_texts = [str(s.get("text", "")) for s in snippets if isinstance(s, dict) and s.get("text")]
        if not snip_texts:
            continue
        qid = slug(r.get("id", f"bioasq-{len(cases)}"), 60)
        ideal = parse_maybe_py(r.get("ideal_answer"))
        if isinstance(ideal, list):
            ideal_text = " ".join(str(x) for x in ideal)
        else:
            ideal_text = str(ideal or "")
        doc = write_doc(
            d, f"docs/bioasq_{qid}.txt",
            f"Question: {r['question']}\nType: {t}\n\n" + "\n\n".join(snip_texts) + "\n",
        )
        acceptable = [ans] + [x.strip() for x in ans.split(";") if x.strip()]
        for alias in re.findall(r"\(([^()]+)\)", ans):
            alias = alias.strip()
            if alias and alias not in acceptable:
                acceptable.append(alias)
        add_case(
            cases, domain, "BioASQ (Task B)", r["question"], ans,
            answerable=True, scoring="contains", source_docs=[doc],
            evidence=" ".join(snip_texts)[:1200], acceptable_answers=acceptable,
            metadata={"type": t, "ideal_answer": ideal_text, "bioasq_id": r.get("id"), "concepts": parse_maybe_py(r.get("concepts"))},
            source_id=str(r.get("id")),
        )
        bio_quotas[t] -= 1
        if all(v == 0 for v in bio_quotas.values()):
            break

    # Synthea EHR sample data
    syn_csv = raw / "synthea" / "csv"
    csv_dir = d / "docs" / "synthea_csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    for name in ["patients.csv", "conditions.csv", "medications.csv", "encounters.csv"]:
        src = syn_csv / name
        if src.exists():
            shutil.copy2(src, csv_dir / name)
    # Extract a few FHIR patient resources for multimodal/JSON ingestion practice.
    fhir_zip = raw / "synthea" / "synthea_sample_data_fhir_latest.zip"
    if fhir_zip.exists():
        try:
            with zipfile.ZipFile(fhir_zip) as zf:
                jsons = [n for n in zf.namelist() if n.lower().endswith(".json")][:3]
                for n in jsons:
                    out = d / "docs" / "synthea_fhir" / Path(n).name
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(zf.read(n))
        except Exception as exc:  # noqa: BLE001
            log(f"WARN Synthea FHIR sample extract failed: {exc}")

    patients = []
    with (syn_csv / "patients.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("Id") and row.get("BIRTHDATE") and row.get("GENDER") and row.get("CITY"):
                patients.append(row)
            if len(patients) >= 2:
                break
    doc_patients = "docs/synthea_csv/patients.csv"
    if patients:
        p = patients[0]
        add_case(
            cases, domain, "Synthea EHR",
            f"For Synthea patient {p['Id']}, what is the recorded date of birth (YYYY-MM-DD)?",
            p["BIRTHDATE"], answerable=True, scoring="exact",
            source_docs=[doc_patients], evidence=f"Id={p['Id']}, BIRTHDATE={p['BIRTHDATE']}",
            metadata={"patient_id": p["Id"], "field": "BIRTHDATE"},
            source_id=f"synthea-{p['Id']}-birthdate",
        )
    if len(patients) > 1:
        p = patients[1]
        gender = p["GENDER"].strip().upper()
        mapping = {"M": ["M", "Male", "male"], "F": ["F", "Female", "female"]}
        add_case(
            cases, domain, "Synthea EHR",
            f"For Synthea patient {p['Id']}, what is the recorded gender (M or F)?",
            gender, answerable=True, scoring="exact",
            source_docs=[doc_patients], evidence=f"Id={p['Id']}, GENDER={p['GENDER']}",
            acceptable_answers=mapping.get(gender, [gender]),
            metadata={"patient_id": p["Id"], "field": "GENDER"},
            source_id=f"synthea-{p['Id']}-gender",
        )

    conditions_by_patient: dict[str, dict] = {}
    with (syn_csv / "conditions.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pid = row.get("PATIENT", "")
            if pid and row.get("CODE") and row.get("DESCRIPTION") and pid not in conditions_by_patient:
                conditions_by_patient[pid] = row
    cond_cases = 0
    for pid, row in conditions_by_patient.items():
        if cond_cases >= 2:
            break
        add_case(
            cases, domain, "Synthea EHR",
            f"Which condition description is recorded for Synthea patient {pid} under SNOMED-CT code {row['CODE']}?",
            row["DESCRIPTION"], answerable=True, scoring="contains",
            source_docs=["docs/synthea_csv/conditions.csv"],
            evidence=f"PATIENT={pid}, CODE={row['CODE']}, DESCRIPTION={row['DESCRIPTION']}",
            metadata={"patient_id": pid, "code": row["CODE"], "field": "DESCRIPTION"},
            source_id=f"synthea-{pid}-condition",
        )
        cond_cases += 1

    with (syn_csv / "medications.csv").open(encoding="utf-8-sig", newline="") as f:
        med_added = False
        for row in csv.DictReader(f):
            pid = row.get("PATIENT", "")
            if pid and row.get("CODE") and row.get("DESCRIPTION"):
                add_case(
                    cases, domain, "Synthea EHR",
                    f"Which medication description is recorded for Synthea patient {pid} with code {row['CODE']}?",
                    row["DESCRIPTION"], answerable=True, scoring="contains",
                    source_docs=["docs/synthea_csv/medications.csv"],
                    evidence=f"PATIENT={pid}, CODE={row['CODE']}, DESCRIPTION={row['DESCRIPTION']}",
                    metadata={"patient_id": pid, "code": row["CODE"], "field": "DESCRIPTION"},
                    source_id=f"synthea-{pid}-medication",
                )
                med_added = True
                break
        if not med_added:
            log("WARNING: could not add Synthea medication case")
    finish_domain(domain, cases)


# ---------------------------------------------------------------------------
# 5. Accounting & finance
# ---------------------------------------------------------------------------
def render_table(table: Any, max_rows: int = 80) -> str:
    lines = []
    if not isinstance(table, list):
        return ""
    for i, row in enumerate(table[:max_rows]):
        if isinstance(row, list):
            lines.append(" | ".join(str(c).strip() for c in row))
        else:
            lines.append(str(row))
    if len(table) > max_rows:
        lines.append(f"... ({len(table) - max_rows} more rows)")
    return "\n".join(lines)


def build_accounting_finance() -> None:
    domain = "accounting_finance"
    d, cases = fresh_domain(domain)
    raw = d / "raw"

    # TAT-QA: 13 cases
    tat_items = json.loads((raw / "tatqa" / "tatqa_dataset_dev.json").read_text(encoding="utf-8"))
    for item_i, item in enumerate(tat_items):
        if len(cases) >= 13:
            break
        def tat_answers(q: dict) -> list[str]:
            raw_ans = q.get("answer")
            if raw_ans is None:
                return []
            if not isinstance(raw_ans, (list, tuple)):
                raw_ans = [raw_ans]
            out = []
            for a in raw_ans:
                if isinstance(a, (list, tuple)):
                    out.extend(str(x).strip() for x in a if str(x).strip())
                elif str(a).strip():
                    out.append(str(a).strip())
            return out

        qs = [q for q in item.get("questions", []) if q.get("question") and tat_answers(q)]
        if not qs:
            continue
        q = qs[0]
        paras = sorted(item.get("paragraphs", []), key=lambda x: x.get("order", 0))
        table = (item.get("table") or {}).get("table", [])
        parts = [f"Document: {item.get('table', {}).get('uid', f'tatqa-{item_i}')}"]
        for p in paras:
            if p.get("text"):
                parts.append(str(p["text"]))
        if table:
            parts.append("Table:\n" + render_table(table))
        doc = write_doc(d, f"docs/tatqa_{item_i:03d}.txt", "\n\n".join(parts) + "\n")
        ans_list = tat_answers(q)
        expected = "; ".join(ans_list)
        rel = [str(x) for x in (q.get("rel_paragraphs") or [])]
        ev_parts = []
        for p in paras:
            if str(p.get("order")) in rel and p.get("text"):
                ev_parts.append(str(p["text"]))
        if not ev_parts and table:
            ev_parts.append(render_table(table[:4]))
        add_case(
            cases, domain, "TAT-QA", q["question"], expected,
            answerable=True, scoring="contains", source_docs=[doc],
            evidence=" ".join(ev_parts)[:1200], acceptable_answers=ans_list,
            metadata={
                "split": "dev", "item_index": item_i, "question_uid": q.get("uid"),
                "answer_type": q.get("answer_type"), "answer_from": q.get("answer_from"),
                "derivation": q.get("derivation"), "req_comparison": q.get("req_comparison"),
                "scale": q.get("scale"),
            },
            source_id=str(q.get("uid") or f"tatqa-{item_i}"),
        )

    # FinQA: 12 cases
    fin_items = json.loads((raw / "finqa" / "dev.json").read_text(encoding="utf-8"))
    fin_added = 0
    for item_i, item in enumerate(fin_items):
        if fin_added >= 12:
            break
        qa = item.get("qa") or {}
        question = str(qa.get("question", "")).strip()
        answer = str(qa.get("answer", "")).strip()
        if not question or not answer:
            continue
        pre = item.get("pre_text") or []
        post = item.get("post_text") or []
        table = item.get("table") or []
        body_parts = []
        if pre:
            body_parts.append("\n".join(str(x) for x in pre))
        if table:
            body_parts.append("Table:\n" + render_table(table))
        if post:
            body_parts.append("\n".join(str(x) for x in post))
        filename = str(item.get("filename") or f"finqa-{item_i}")
        doc_content = f"Source: {filename}\n\n" + "\n\n".join(body_parts) + "\n"
        original_question = question
        q_years = set(re.findall(r"\b(?:19|20)\d{2}\b", question))
        doc_years = set(re.findall(r"\b(?:19|20)\d{2}\b", doc_content))
        if q_years and not (q_years & doc_years) and len(doc_years) == 1:
            only_doc_year = next(iter(doc_years))
            question = re.sub(r"\b(?:19|20)\d{2}\b", only_doc_year, question)
        doc = write_doc(
            d, f"docs/finqa_{slug(item.get('id', item_i), 40)}_{item_i:03d}.txt",
            doc_content,
        )
        exe = qa.get("exe_ans")
        acceptable = [answer]
        scoring = "contains"
        if isinstance(exe, (int, float)):
            scoring = "numeric"
            acceptable += [str(exe), f"{exe:.2f}", f"{exe:g}"]
        gold_inds = qa.get("gold_inds") or {}
        ev = " ".join(str(v) for v in gold_inds.values()) if isinstance(gold_inds, dict) else str(gold_inds)
        add_case(
            cases, domain, "FinQA", question, answer,
            answerable=True, scoring=scoring, source_docs=[doc],
            evidence=ev[:1200], acceptable_answers=acceptable,
            metadata={
                "split": "dev", "item_index": item_i, "id": item.get("id"),
                "filename": filename, "program": qa.get("program"),
                "exe_ans": exe, "steps": qa.get("steps"),
                **({"original_question": original_question} if question != original_question else {}),
            },
            source_id=str(item.get("id") or f"finqa-{item_i}"),
        )
        fin_added += 1
    finish_domain(domain, cases)


# ---------------------------------------------------------------------------
# 6. Legal & compliance
# ---------------------------------------------------------------------------
def build_legal_compliance() -> None:
    domain = "legal_compliance"
    d, cases = fresh_domain(domain)
    raw = d / "raw"

    # CUAD: 10 cases (6 answerable, 4 impossible)
    cuad = json.loads((raw / "cuad" / "CUAD_v1.json").read_text(encoding="utf-8"))
    contracts = cuad.get("data") or []

    def clause_from_question(qtext: str) -> str:
        m = re.search(r'related to "(.*?)" that should be reviewed', qtext)
        return m.group(1) if m else qtext

    pos_added = 0
    imp_added = 0
    used_pos_clauses: set[str] = set()
    used_imp_clauses: set[str] = set()
    basic_clauses = {"Document Name", "Agreement Date", "Parties"}

    def pref_q(cands: list[dict], used: set[str], *, ctx: str = "", require_in_ctx: bool = False, prefer_absent: bool = False) -> dict | None:
        if not cands:
            return None
        ctx_l = ctx.lower()
        ranked: list[tuple[int, dict]] = []
        for x in cands:
            clause = clause_from_question(str(x.get("question", "")))
            if clause in used:
                continue
            in_ctx = bool(clause) and clause.lower() in ctx_l
            if require_in_ctx and not in_ctx:
                continue
            if prefer_absent and in_ctx:
                rank = 2
            elif clause in basic_clauses:
                rank = 1
            else:
                rank = 0
            ranked.append((rank, x))
        if not ranked:
            return None
        ranked.sort(key=lambda item: item[0])
        return ranked[0][1]

    for contract in contracts:
        if pos_added >= 6 and imp_added >= 4:
            break
        title = str(contract.get("title", "contract"))
        paras = contract.get("paragraphs") or []
        if not paras:
            continue
        para = paras[0]
        ctx = str(para.get("context", ""))
        qas = para.get("qas") or []
        if not ctx or not qas:
            continue
        doc = None
        title_slug = slug(title, 70)

        if pos_added < 6:
            pos_cands = [x for x in qas if not x.get("is_impossible") and x.get("answers") and x["answers"][0].get("text")]
            q = pref_q(pos_cands, used_pos_clauses, ctx=ctx, require_in_ctx=True)
            if q:
                if doc is None:
                    doc = write_doc(d, f"docs/cuad_{title_slug}.txt", f"Contract: {title}\n\n{ctx}\n")
                clause = clause_from_question(q["question"])
                ans_texts = [str(a["text"]) for a in q["answers"] if a.get("text")]
                expected = ans_texts[0] if ans_texts else ""
                if expected:
                    add_case(
                        cases, domain, "CUAD", f'In the contract "{title}", what does the contract say about "{clause}"?',
                        expected, answerable=True, scoring="contains",
                        source_docs=[doc], evidence=expected[:1500],
                        acceptable_answers=ans_texts,
                        metadata={"contract_title": title, "clause": clause, "clause_in_doc": True, "cuad_id": q.get("id"), "is_impossible": False},
                        source_id=str(q.get("id")),
                    )
                    pos_added += 1
                    used_pos_clauses.add(clause)
        if imp_added < 4:
            imp_cands = [x for x in qas if x.get("is_impossible") and not (x.get("answers") and x["answers"][0].get("text"))]
            q = pref_q(imp_cands, used_imp_clauses, ctx=ctx, prefer_absent=True)
            if q:
                if doc is None:
                    doc = write_doc(d, f"docs/cuad_{title_slug}.txt", f"Contract: {title}\n\n{ctx}\n")
                clause = clause_from_question(q["question"])
                add_case(
                    cases, domain, "CUAD", f'In the contract "{title}", does the contract contain a clause about "{clause}"?',
                    "No such clause found", answerable=False, scoring="abstain",
                    source_docs=[doc], evidence="QA labelled is_impossible=true in CUAD_v1.json.",
                    acceptable_answers=["I don't know", "No such clause found", "Not found", "No", "The contract does not contain such a clause."] + ABSTENTION_ANSWERS,
                    metadata={"contract_title": title, "clause": clause, "clause_in_doc": clause.lower() in ctx.lower(), "cuad_id": q.get("id"), "is_impossible": True},
                    source_id=str(q.get("id")),
                )
                imp_added += 1
                used_imp_clauses.add(clause)

    # ContractNLI: 9 cases (3 Entailment, 3 Contradiction, 3 NotMentioned)
    zpath = raw / "contract_nli" / "contract-nli.zip"
    added_by_choice = {"Entailment": 0, "Contradiction": 0, "NotMentioned": 0}
    used_docs: set[str] = set()
    with zipfile.ZipFile(zpath) as zf:
        nli = json.loads(zf.read("contract-nli/test.json"))
        labels = nli.get("labels", {})
        docs = nli.get("documents", [])
        for doc_obj in docs:
            if all(v >= 3 for v in added_by_choice.values()):
                break
            doc_id = str(doc_obj.get("id"))
            text = str(doc_obj.get("text", ""))
            if not text:
                continue
            doc_path = f"docs/contractnli_{doc_id}.txt"
            doc_written = False
            for aset in doc_obj.get("annotation_sets") or []:
                anns = aset.get("annotations") or {}
                for nda_key, ann in anns.items():
                    choice = str(ann.get("choice", ""))
                    if choice not in added_by_choice or added_by_choice[choice] >= 3:
                        continue
                    if doc_id in used_docs:
                        continue
                    hypothesis = str((labels.get(nda_key) or {}).get("hypothesis", "")).strip()
                    if not hypothesis:
                        continue
                    if not doc_written:
                        write_doc(d, doc_path, f"NDA: {doc_obj.get('file_name','')}\nSource: {doc_obj.get('url','')}\n\n{text}\n")
                        doc_written = True
                    spans = ann.get("spans") or []
                    ev_parts = []
                    doc_spans = doc_obj.get("spans") or []
                    for s in spans[:4]:
                        if isinstance(s, int) and 0 <= s < len(doc_spans):
                            try:
                                a, b = doc_spans[s]
                                ev_parts.append(text[int(a):int(b)])
                            except Exception:  # noqa: BLE001
                                pass
                    short_desc = str((labels.get(nda_key) or {}).get("short_description", ""))
                    add_case(
                        cases, domain, "ContractNLI",
                        f'Classify the following statement about the NDA "{doc_obj.get("file_name","")}" as Entailment, Contradiction, or NotMentioned: "{hypothesis}"',
                        choice, answerable=(choice != "NotMentioned"), scoring="exact",
                        source_docs=[doc_path], evidence=(" ".join(ev_parts) or f"Annotation choice={choice}; short_description={short_desc}")[:1500],
                        acceptable_answers={
                            "Entailment": ["Entailment", "Entailed", "entailment"],
                            "Contradiction": ["Contradiction", "Contradicted", "contradiction"],
                            "NotMentioned": ["NotMentioned", "Not Mentioned", "not mentioned"],
                        }[choice],
                        metadata={
                            "document_id": doc_id, "file_name": doc_obj.get("file_name"),
                            "nda_id": nda_key, "short_description": short_desc,
                            "hypothesis": hypothesis, "choice": choice, "url": doc_obj.get("url"),
                        },
                        source_id=f"contractnli-{doc_id}-{nda_key}",
                    )
                    added_by_choice[choice] += 1
                    used_docs.add(doc_id)
                    if all(v >= 3 for v in added_by_choice.values()):
                        break
                if all(v >= 3 for v in added_by_choice.values()):
                    break

    # Open Ottawa: zoning GeoJSON + by-law PDFs
    ott_dir = raw / "open_ottawa"
    geo_src = ott_dir / "zoning_bylaw_2008_250_sample.geojson"
    geo_doc = copy_doc(d, geo_src, "docs/open_ottawa_zoning_sample.geojson")
    for p in (ott_dir / "pdfs").glob("*.pdf"):
        copy_doc(d, p, f"docs/open_ottawa_pdfs/{p.name}")

    geo = json.loads(geo_src.read_text(encoding="utf-8"))
    feats = geo.get("features") or []
    specs = []
    if len(feats) > 4:
        specs = [
            (feats[0], "ZONE_CODE", "In the Open Ottawa zoning sample, what is the ZONE_CODE for the feature with UNIQUEID {uid}?"),
            (feats[1], "ZONE_MAIN", "In the Open Ottawa zoning sample, what is the ZONE_MAIN value for the feature with UNIQUEID {uid}?"),
            (feats[2], "CONS_DATE", "In the Open Ottawa zoning sample, what is the CONS_DATE value for the feature with UNIQUEID {uid}?"),
            (feats[3], "ZNAME_EN", "In the Open Ottawa zoning sample, what is the ZNAME_EN value for the feature with UNIQUEID {uid}?"),
            (feats[4], "PARENTZONE", "In the Open Ottawa zoning sample, what is the PARENTZONE value for the feature with UNIQUEID {uid}?"),
        ]
    bylaw_feat = next(
        (f for f in feats if str((f.get("properties") or {}).get("BYLAW_NUM", "")).strip()),
        None,
    )
    if bylaw_feat is not None:
        specs.append(
            (bylaw_feat, "BYLAW_NUM", "Which by-law number or order (BYLAW_NUM) is recorded for the Open Ottawa zoning feature with UNIQUEID {uid}?")
        )
    for feat, field, qtmpl in specs:
        props = feat.get("properties") or {}
        uid = str(props.get("UNIQUEID", "")).strip()
        val = str(props.get(field, "")).strip()
        if not uid or not val:
            continue
        evident = {k: props.get(k) for k in ["UNIQUEID", "ZONE_CODE", "ZONE_MAIN", "CONS_DATE", "BYLAW_NUM", "ZNAME_EN", "PARENTZONE"]}
        add_case(
            cases, domain, "Open Ottawa Portal", qtmpl.format(uid=uid), val,
            answerable=True, scoring="exact", source_docs=[geo_doc],
            evidence=json.dumps(evident, ensure_ascii=False),
            acceptable_answers=[val, val.title(), val.lower()],
            metadata={"dataset": "Zoning Bylaw 2008-250 feature service sample", "field": field, "uniqueid": uid, "properties": evident},
            source_id=f"ottawa-{uid}-{field}",
        )
    finish_domain(domain, cases)


# ---------------------------------------------------------------------------
# 7. General business
# ---------------------------------------------------------------------------
def build_general_business() -> None:
    domain = "general_business"
    d, cases = fresh_domain(domain)
    raw = d / "raw"

    # QMSum: 15 cases (13 specific + 2 general)
    qm_specific: list[dict] = []
    qm_general: list[dict] = []
    doc_cache: dict[tuple[str, int], str] = {}
    for split in ["test", "val", "train"]:
        if len(qm_specific) >= 13 and len(qm_general) >= 2:
            break
        path = raw / "qmsum" / f"{split}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for mi, line in enumerate(f):
                row = json.loads(line)
                transcripts = parse_maybe_py(row.get("meeting_transcripts")) or []
                if not transcripts:
                    continue
                key = (split, mi)
                if key not in doc_cache:
                    lines = []
                    for turn in transcripts:
                        if isinstance(turn, dict):
                            lines.append(f"{turn.get('speaker','Speaker')}: {turn.get('content','')}")
                        else:
                            lines.append(str(turn))
                    short_topic = ""
                    tl = parse_maybe_py(row.get("topic_list")) or []
                    if tl and isinstance(tl[0], dict):
                        short_topic = str(tl[0].get("topic", ""))
                    doc_cache[key] = write_doc(
                        d, f"docs/qmsum_{split}_{mi:03d}.txt",
                        f"Meeting transcript ({split} #{mi})\nTopics: {short_topic}\n\n" + "\n".join(lines) + "\n",
                    )
                topics = parse_maybe_py(row.get("topic_list")) or []
                for qi, q in enumerate(parse_maybe_py(row.get("specific_query_list")) or []):
                    if len(qm_specific) >= 13:
                        break
                    if isinstance(q, dict) and q.get("query") and q.get("answer"):
                        qm_specific.append({
                            "split": split, "mi": mi, "doc": doc_cache[key], "query": q["query"],
                            "answer": q["answer"], "query_type": "specific", "query_index": qi,
                            "spans": q.get("relevant_text_span"), "topics": topics,
                            "transcripts": transcripts,
                        })
                for qi, q in enumerate(parse_maybe_py(row.get("general_query_list")) or []):
                    if len(qm_general) >= 2:
                        break
                    if isinstance(q, dict) and q.get("query") and q.get("answer"):
                        meeting_desc = ", ".join(
                            str(t.get("topic", "")).strip()
                            for t in topics[:2]
                            if isinstance(t, dict) and str(t.get("topic", "")).strip()
                        ) or f"{split} transcript #{mi}"
                        query_text = str(q["query"]).strip()
                        if "whole meeting" in query_text.lower() or query_text.lower().startswith("summarize the meeting"):
                            query_text = f"{query_text} (meeting topics: {meeting_desc})"
                        qm_general.append({
                            "split": split, "mi": mi, "doc": doc_cache[key], "query": query_text,
                            "answer": q["answer"], "query_type": "general", "query_index": qi,
                            "spans": None, "topics": topics, "transcripts": transcripts,
                            "meeting_description": meeting_desc,
                        })
                if len(qm_specific) >= 13 and len(qm_general) >= 2:
                    break
    for item in (qm_specific + qm_general)[:15]:
        evidence = ""
        transcripts = item["transcripts"]
        spans = item["spans"]
        if isinstance(spans, list):
            lines = []
            for span in spans[:6]:
                if isinstance(span, (list, tuple)) and len(span) >= 2:
                    try:
                        a, b = int(span[0]), int(span[1])
                        for turn in transcripts[max(0, a - 1):min(len(transcripts), b)]:
                            if isinstance(turn, dict):
                                lines.append(f"{turn.get('speaker','Speaker')}: {turn.get('content','')}")
                    except Exception:  # noqa: BLE001
                        pass
            evidence = "\n".join(lines)[:1500]
        add_case(
            cases, domain, "QMSum", item["query"], item["answer"],
            answerable=True, scoring="semantic", source_docs=[item["doc"]],
            evidence=evidence or "Answer is supported by the meeting transcript.",
            acceptable_answers=[item["answer"]],
            metadata={
                "split": item["split"], "meeting_index": item["mi"],
                "query_type": item["query_type"], "query_index": item["query_index"],
                "topics": item["topics"], "relevant_text_span": item["spans"],
                **({"meeting_description": item["meeting_description"]} if item.get("meeting_description") else {}),
            },
            source_id=f"qmsum-{item['split']}-{item['mi']}-{item['query_type']}-{item['query_index']}",
        )

    # Enron: 10 sample emails from the archive
    enron_tgz = raw / "enron" / "enron_mail_20150507.tar.gz"
    emails: list[dict] = []
    with tarfile.open(enron_tgz, "r:gz") as tf:
        for member in tf:
            if len(emails) >= 10:
                break
            if not member.isfile():
                continue
            raw_bytes = tf.extractfile(member).read()
            try:
                msg = email.message_from_bytes(raw_bytes)
            except Exception:  # noqa: BLE001
                continue
            subject = str(msg.get("Subject", "") or "").strip()
            frm = str(msg.get("From", "") or "").strip()
            to = str(msg.get("To", "") or "").strip()
            date = str(msg.get("Date", "") or "").strip()
            if not (subject and frm and to and date):
                continue
            if any(e["subject"] == subject and e["from"] == frm for e in emails):
                continue
            emails.append({"subject": subject, "from": frm, "to": to, "date": date, "raw": raw_bytes, "path": member.name})

    for n, em in enumerate(emails, 1):
        rel_path = f"docs/enron_{n:02d}.eml"
        p = d / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(em["raw"])
        clean_to = re.sub(r"\s+", " ", em["to"]).strip()
        cycle = (n - 1) % 4
        if cycle == 0:
            q = f'Who sent the Enron email with subject "{em["subject"]}"?'
            expected = em["from"]
            acceptable = [em["from"]]
        elif cycle == 1:
            q = f'What is the subject of the Enron email sent by {em["from"]} to {clean_to}?'
            expected = em["subject"]
            acceptable = [em["subject"]]
        elif cycle == 2:
            q = f'Who was the recipient (To) of the Enron email with subject "{em["subject"]}"?'
            expected = clean_to
            recipients = [x.strip() for x in clean_to.split(",") if x.strip()]
            acceptable = [clean_to] + recipients
        else:
            q = f'What is the email address of the sender of the Enron message with subject "{em["subject"]}"?'
            expected = em["from"]
            acceptable = [em["from"]]
        add_case(
            cases, domain, "Enron Email Dataset", q, expected,
            answerable=True, scoring="contains", source_docs=[rel_path],
            evidence=f"From: {em['from']}\nTo: {clean_to}\nSubject: {em['subject']}\nDate: {em['date']}",
            acceptable_answers=acceptable,
            metadata={"archive_path": em["path"], "subject": em["subject"], "from": em["from"], "to": clean_to, "date": em["date"]},
            source_id=f"enron-mail-{n}",
        )
    finish_domain(domain, cases)


# ---------------------------------------------------------------------------
# 8. Clinic & patient info (Synthea 100-patient CSV + FHIR R4)
# ---------------------------------------------------------------------------
CLINIC_CSV_TABLES = [
    "patients",
    "encounters",
    "conditions",
    "medications",
    "observations",
    "procedures",
    "allergies",
    "careplans",
    "immunizations",
    "providers",
    "organizations",
    "payers",
    "payer_transitions",
    "devices",
    "supplies",
]
CLINIC_FHIR_KEEP_TYPES = {
    "Patient",
    "Encounter",
    "Condition",
    "MedicationRequest",
    "Medication",
    "MedicationAdministration",
    "Observation",
    "Procedure",
    "DiagnosticReport",
    "DocumentReference",
    "Immunization",
    "CarePlan",
    "CareTeam",
    "AllergyIntolerance",
    "Device",
    "SupplyDelivery",
    "ImagingStudy",
    "Location",
    "Practitioner",
    "Organization",
}


def _ascii_slug(value: Any, maxlen: int = 80) -> str:
    text = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode("ascii")
    return slug(text, maxlen=maxlen)


def _clean_csv_rows(src: Path) -> list[list[str]]:
    rows: list[list[str]] = []
    with src.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        for row in reader:
            cleaned = [str(cell or "").strip() for cell in row]
            if not cleaned or all(not cell for cell in cleaned):
                continue
            rows.append(cleaned)
    return rows


def _write_clean_csv(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = _clean_csv_rows(src)
    with dest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerows(rows)


def _csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def _clinic_num(value: Any) -> str:
    try:
        num = float(value)
    except Exception:
        return str(value or "").strip()
    if num.is_integer():
        return str(int(num))
    return f"{num:.2f}".rstrip("0").rstrip(".")


def _strip_fhir_noise(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_fhir_noise(item)
            for key, item in value.items()
            if key not in {"text", "contained"}
        }
    if isinstance(value, list):
        return [_strip_fhir_noise(item) for item in value]
    return value


def _clean_fhir_bundle(data: dict[str, Any]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for entry in data.get("entry") or []:
        if not isinstance(entry, dict):
            continue
        resource = entry.get("resource")
        if not isinstance(resource, dict):
            continue
        if str(resource.get("resourceType") or "") not in CLINIC_FHIR_KEEP_TYPES:
            continue
        cleaned = {"resource": _strip_fhir_noise(resource)}
        if entry.get("fullUrl"):
            cleaned["fullUrl"] = entry["fullUrl"]
        entries.append(cleaned)
    return {"resourceType": "Bundle", "type": "collection", "entry": entries}


def build_clinic_info() -> None:
    domain = "clinic_info"
    d, cases = fresh_domain(domain)
    raw = d / "raw" / "synthea"
    csv_src = raw / "csv"
    if not (csv_src / "patients.csv").exists():
        raise FileNotFoundError(f"Synthea CSV data not found under {csv_src}; run download_datasets.py clinic_info first")

    docs_root = d / "docs" / "clinic_records"
    for name in CLINIC_CSV_TABLES:
        src = csv_src / f"{name}.csv"
        if src.exists():
            _write_clean_csv(src, docs_root / f"{name}.csv")
        else:
            log(f"WARN clinic_info missing CSV table {name}.csv")

    patients_rows = _csv_dicts(csv_src / "patients.csv")
    patients = {r["Id"]: r for r in patients_rows if r.get("Id")}
    encounters = _csv_dicts(csv_src / "encounters.csv")
    conditions = _csv_dicts(csv_src / "conditions.csv")
    medications = _csv_dicts(csv_src / "medications.csv")
    observations = _csv_dicts(csv_src / "observations.csv")
    procedures = _csv_dicts(csv_src / "procedures.csv")
    allergies = _csv_dicts(csv_src / "allergies.csv")
    careplans = _csv_dicts(csv_src / "careplans.csv")

    visit_counts = Counter(r.get("PATIENT", "") for r in encounters if r.get("PATIENT"))
    ranked_ids = sorted(
        visit_counts,
        key=lambda pid: (
            -visit_counts[pid],
            patients.get(pid, {}).get("LAST", ""),
            patients.get(pid, {}).get("FIRST", ""),
            pid,
        ),
    )
    obs_counts: dict[str, Counter] = defaultdict(Counter)
    for r in observations:
        if r.get("PATIENT") and r.get("DESCRIPTION"):
            obs_counts[r["PATIENT"]][r["DESCRIPTION"]] += 1
    living_ranked = [
        pid for pid in ranked_ids
        if pid in patients and not patients[pid].get("DEATHDATE", "").strip()
    ]
    pid_a = next(
        (
            pid
            for pid in living_ranked
            if obs_counts[pid].get("Systolic Blood Pressure", 0) >= 1
        ),
        living_ranked[0] if living_ranked else ranked_ids[0],
    )
    pid_b = next(
        (
            pid
            for pid in living_ranked
            if pid != pid_a
            and obs_counts[pid].get("Hemoglobin A1c/Hemoglobin.total in Blood", 0) >= 2
            and obs_counts[pid].get("Systolic Blood Pressure", 0) >= 1
        ),
        next((pid for pid in ranked_ids if pid != pid_a), ranked_ids[0]),
    )
    if not pid_a or not pid_b or pid_a == pid_b:
        raise RuntimeError("Clinic dataset needs at least two multi-visit patients")
    patient_a = patients[pid_a]
    patient_b = patients[pid_b]
    name_a = f"{patient_a.get('FIRST', '')} {patient_a.get('LAST', '')}".strip()
    name_b = f"{patient_b.get('FIRST', '')} {patient_b.get('LAST', '')}".strip()
    log(
        f"clinic_info top multi-visit patients: A={name_a} ({pid_a}, {visit_counts[pid_a]} encounters); "
        f"B={name_b} ({pid_b}, {visit_counts[pid_b]} encounters)"
    )

    fhir_paths: dict[str, str] = {}
    fhir_zip = raw / "synthea_sample_data_fhir_latest.zip"
    if fhir_zip.exists():
        try:
            with zipfile.ZipFile(fhir_zip) as zf:
                names = [n for n in zf.namelist() if n.lower().endswith(".json")]
                for label, pid, name in (("A", pid_a, name_a), ("B", pid_b, name_b)):
                    match = next((n for n in names if pid in n), None)
                    if not match:
                        continue
                    payload = json.loads(zf.read(match).decode("utf-8", errors="ignore"))
                    cleaned = _clean_fhir_bundle(payload)
                    fname = f"patient_{label}_{_ascii_slug(name)}.json"
                    dest = docs_root / "fhir" / fname
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(json.dumps(cleaned, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
                    fhir_paths[label] = f"docs/clinic_records/fhir/{fname}"
                    log(f"clinic_info wrote cleaned FHIR bundle {dest.name} ({dest.stat().st_size} bytes)")
        except Exception as exc:  # noqa: BLE001
            log(f"WARN clinic_info FHIR bundle extraction failed: {exc}")
    else:
        log("WARN clinic_info FHIR sample zip missing from raw data")

    def src(*names: str, fhir_label: str | None = None) -> list[str]:
        out = [f"docs/clinic_records/{n}" for n in names]
        if fhir_label and fhir_label in fhir_paths:
            out.append(fhir_paths[fhir_label])
        return out

    def by_patient(rows: list[dict[str, str]], pid: str) -> list[dict[str, str]]:
        return [r for r in rows if r.get("PATIENT") == pid]

    def obs_series(pid: str, description: str) -> list[tuple[str, str]]:
        items = [
            (r.get("DATE", ""), r.get("VALUE", ""))
            for r in observations
            if r.get("PATIENT") == pid and r.get("DESCRIPTION") == description and r.get("DATE", "").strip()
        ]
        return sorted(items, key=lambda item: item[0])

    a_encounters = sorted(by_patient(encounters, pid_a), key=lambda r: r.get("START", ""))
    a_count = len(a_encounters)
    a_last_date = a_encounters[-1].get("START", "")[:10]
    a_sys = obs_series(pid_a, "Systolic Blood Pressure")
    a_dia = obs_series(pid_a, "Diastolic Blood Pressure")
    a_bp_date = a_sys[-1][0][:10]
    a_sys_val = _clinic_num(a_sys[-1][1])
    a_dia_val = _clinic_num(a_dia[-1][1])
    a_meds = by_patient(medications, pid_a)
    a_active_meds = sum(1 for r in a_meds if not r.get("STOP", "").strip())
    a_stopped_meds = sum(1 for r in a_meds if r.get("STOP", "").strip())

    b_a1c = obs_series(pid_b, "Hemoglobin A1c/Hemoglobin.total in Blood")
    b_a1c_first_date, b_a1c_first = b_a1c[0][0], _clinic_num(b_a1c[0][1])
    b_a1c_last_date, b_a1c_last = b_a1c[-1][0][:10], _clinic_num(b_a1c[-1][1])
    b_allergy_count = len(by_patient(allergies, pid_b))
    b_active_careplans = sum(1 for r in by_patient(careplans, pid_b) if not r.get("STOP", "").strip())

    living = sum(1 for p in patients.values() if not p.get("DEATHDATE", "").strip())
    deceased = sum(1 for p in patients.values() if p.get("DEATHDATE", "").strip())
    living_f_born_before_1960 = sum(
        1
        for p in patients.values()
        if not p.get("DEATHDATE", "").strip()
        and p.get("GENDER") == "F"
        and p.get("BIRTHDATE", "") < "1960-01-01"
    )
    living_m_born_before_1960 = sum(
        1
        for p in patients.values()
        if not p.get("DEATHDATE", "").strip()
        and p.get("GENDER") == "M"
        and p.get("BIRTHDATE", "") < "1960-01-01"
    )
    encounter_years = Counter(r.get("START", "")[:4] for r in encounters if r.get("START", "")[:4])
    top_year, top_year_count = sorted(encounter_years.items(), key=lambda item: (-item[1], item[0]))[0]
    city_counts = Counter(p.get("CITY", "").strip() for p in patients.values() if p.get("CITY", "").strip())
    top_city, top_city_count = sorted(city_counts.items(), key=lambda item: (-item[1], item[0]))[0]
    emergency_count = sum(1 for r in encounters if str(r.get("ENCOUNTERCLASS") or "").lower() == "emergency")
    ambulatory_count = sum(1 for r in encounters if str(r.get("ENCOUNTERCLASS") or "").lower() == "ambulatory")

    condition_counts = Counter(r.get("DESCRIPTION", "") for r in conditions if r.get("DESCRIPTION", "").strip())
    top_condition, top_condition_count = sorted(condition_counts.items(), key=lambda item: (-item[1], item[0]))[0]
    essential_htn_years = Counter(
        r.get("START", "")[:4]
        for r in conditions
        if r.get("DESCRIPTION") == "Essential hypertension (disorder)" and r.get("START", "")
    )
    htn_years = sorted(
        sorted(essential_htn_years.items(), key=lambda item: (-item[1], -int(item[0])))[:2],
        key=lambda item: item[0],
    )
    htn_year_a, htn_year_b = htn_years[0][0], htn_years[1][0]
    htn_year_a_count, htn_year_b_count = (
        essential_htn_years.get(htn_year_a, 0),
        essential_htn_years.get(htn_year_b, 0),
    )
    durations: dict[str, list[int]] = defaultdict(list)
    for r in conditions:
        start = r.get("START", "").strip()
        stop = r.get("STOP", "").strip()
        if not start or not stop:
            continue
        try:
            days = (dt.date.fromisoformat(stop[:10]) - dt.date.fromisoformat(start[:10])).days
        except Exception:
            continue
        durations[r.get("DESCRIPTION", "")].append(days)
    duration_avgs = [
        (sum(vals) / len(vals), desc)
        for desc, vals in durations.items()
        if len(vals) >= 3 and desc
    ]
    longest_duration_desc = sorted(duration_avgs, key=lambda item: (-item[0], item[1]))[0][1]
    senior_ids = {pid for pid, p in patients.items() if p.get("BIRTHDATE", "") < "1975-01-01"}
    senior_disorders = Counter(
        r.get("DESCRIPTION", "")
        for r in conditions
        if r.get("PATIENT") in senior_ids
        and not r.get("STOP", "").strip()
        and r.get("DESCRIPTION", "").endswith("(disorder)")
    )
    top_senior_disorder = sorted(senior_disorders.items(), key=lambda item: (-item[1], item[0]))[0][0]
    pharyngitis_years = Counter(
        r.get("START", "")[:4]
        for r in conditions
        if r.get("DESCRIPTION") == "Acute viral pharyngitis (disorder)" and r.get("START", "")
    )
    pharyngitis_2024_2026 = sum(pharyngitis_years.get(y, 0) for y in ("2024", "2025", "2026"))
    pharyngitis_2021_2023 = sum(pharyngitis_years.get(y, 0) for y in ("2021", "2022", "2023"))

    essential_htn_patients = {
        r.get("PATIENT", "") for r in conditions if r.get("DESCRIPTION") == "Essential hypertension (disorder)"
    }
    htn_meds = Counter(
        r.get("DESCRIPTION", "") for r in medications if r.get("PATIENT") in essential_htn_patients
    )
    top_htn_med_full = sorted(htn_meds.items(), key=lambda item: (-item[1], item[0]))[0][0]
    top_htn_med_short = "Epoetin Alfa" if "Epoetin Alfa" in top_htn_med_full else top_htn_med_full
    top_htn_med_count = htn_meds[top_htn_med_full]

    lisinopril_start: dict[str, str] = {}
    for r in medications:
        if r.get("DESCRIPTION") != "lisinopril 10 MG Oral Tablet":
            continue
        pid = r.get("PATIENT", "")
        start = r.get("START", "")
        if pid and start and (pid not in lisinopril_start or start < lisinopril_start[pid]):
            lisinopril_start[pid] = start
    systolic_by_patient: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for r in observations:
        if r.get("DESCRIPTION") != "Systolic Blood Pressure":
            continue
        try:
            systolic_by_patient[r.get("PATIENT", "")].append((r.get("DATE", ""), float(r.get("VALUE", ""))))
        except Exception:
            continue
    lisinopril_bp_drop = 0
    for pid, start in lisinopril_start.items():
        series = sorted(systolic_by_patient.get(pid, []), key=lambda item: item[0])
        before = [value for date, value in series if date <= start]
        after = [value for date, value in series if date > start]
        if before and after and min(after) < before[0]:
            lisinopril_bp_drop += 1

    diabetes_patients = {
        r.get("PATIENT", "")
        for r in conditions
        if "diabetes" in r.get("DESCRIPTION", "").lower() and r.get("PATIENT")
    }
    bmi_values: list[float] = []
    for r in observations:
        if r.get("PATIENT") in diabetes_patients and r.get("DESCRIPTION") == "Body mass index (BMI) [Ratio]":
            try:
                bmi_values.append(float(r.get("VALUE", "")))
            except Exception:
                continue
    avg_bmi = round(sum(bmi_values) / len(bmi_values), 2) if bmi_values else 0.0

    bronchitis_keys = {
        (r.get("PATIENT", ""), r.get("ENCOUNTER", ""))
        for r in conditions
        if r.get("DESCRIPTION") == "Acute bronchitis (disorder)" and r.get("ENCOUNTER")
    }
    bronchitis_procedures = [
        r for r in procedures if (r.get("PATIENT", ""), r.get("ENCOUNTER", "")) in bronchitis_keys
    ]
    bronchitis_proc_counts = Counter(r.get("DESCRIPTION", "") for r in bronchitis_procedures)
    top_bronchitis_proc = sorted(bronchitis_proc_counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
    bronchitis_costs = [
        float(r.get("BASE_COST", ""))
        for r in bronchitis_procedures
        if r.get("DESCRIPTION") == top_bronchitis_proc and r.get("BASE_COST", "").strip()
    ]
    top_bronchitis_cost = round(sum(bronchitis_costs) / len(bronchitis_costs), 2) if bronchitis_costs else 0.0

    acute_terms = {
        "Acute bronchitis (disorder)",
        "Viral sinusitis (disorder)",
        "Acute viral pharyngitis (disorder)",
    }
    meds_by_encounter: dict[tuple[str, str], list[str]] = defaultdict(list)
    for med in medications:
        if med.get("ENCOUNTER"):
            meds_by_encounter[(med.get("PATIENT", ""), med.get("ENCOUNTER", ""))].append(
                med.get("DESCRIPTION", "")
            )
    treatment_durations: dict[str, list[int]] = defaultdict(list)
    for cond in conditions:
        if cond.get("DESCRIPTION") not in acute_terms:
            continue
        start = cond.get("START", "").strip()
        stop = cond.get("STOP", "").strip()
        if not start or not stop:
            continue
        try:
            days = (dt.date.fromisoformat(stop[:10]) - dt.date.fromisoformat(start[:10])).days
        except Exception:
            continue
        for med_desc in meds_by_encounter.get((cond.get("PATIENT", ""), cond.get("ENCOUNTER", "")), []):
            treatment_durations[med_desc].append(days)
    acetaminophen = "Acetaminophen 325 MG Oral Tablet"
    amoxicillin = "Amoxicillin 250 MG / Clavulanate 125 MG Oral Tablet"
    acet_avg = round(
        sum(treatment_durations[acetaminophen]) / len(treatment_durations[acetaminophen]), 2
    )
    amox_avg = round(sum(treatment_durations[amoxicillin]) / len(treatment_durations[amoxicillin]), 2)

    tab = "TABULAR_ANALYTICS"
    direct = "DIRECT_LOOKUP"

    add_case(
        cases, domain, "Synthea Clinic Records",
        f"For patient {name_a}, how many clinical encounters are recorded and what is the date (YYYY-MM-DD) of the most recent encounter?",
        f"{a_count}; {a_last_date}",
        answerable=True, scoring="contains",
        source_docs=src("patients.csv", "encounters.csv", fhir_label="A"),
        evidence=f"Patient Id={pid_a}; encounter count={a_count}; latest START={a_last_date}",
        metadata={"category": "A", "patient_id": pid_a, "expected_intent": tab},
        source_id=f"clinic-{pid_a}-encounter-count", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        f"What were the most recent systolic and diastolic blood pressure observations for {name_a}, and on what date were they recorded?",
        f"{a_sys_val}; {a_dia_val}; {a_bp_date}",
        answerable=True, scoring="contains",
        source_docs=src("patients.csv", "observations.csv", fhir_label="A"),
        evidence=f"PATIENT={pid_a}; Systolic {a_sys_val} and Diastolic {a_dia_val} on {a_bp_date}",
        metadata={"category": "A", "patient_id": pid_a, "expected_intent": tab},
        source_id=f"clinic-{pid_a}-latest-bp", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        f"How many active (no STOP date) versus stopped medication records are documented for {name_a}?",
        f"{a_active_meds}; {a_stopped_meds}",
        answerable=True, scoring="contains",
        source_docs=src("patients.csv", "medications.csv", fhir_label="A"),
        evidence=f"PATIENT={pid_a}; active medication records={a_active_meds}; stopped={a_stopped_meds}",
        metadata={"category": "A", "patient_id": pid_a, "expected_intent": tab},
        source_id=f"clinic-{pid_a}-medication-status", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        f"For {name_b}, what were the earliest and most recent hemoglobin A1c observations, and on what date was the most recent one recorded?",
        f"{b_a1c_first}; {b_a1c_last}; {b_a1c_last_date}",
        answerable=True, scoring="contains",
        source_docs=src("patients.csv", "observations.csv", fhir_label="B"),
        evidence=f"PATIENT={pid_b}; earliest HbA1c={b_a1c_first} ({b_a1c_first_date}); most recent={b_a1c_last} ({b_a1c_last_date})",
        metadata={"category": "A", "patient_id": pid_b, "expected_intent": tab},
        source_id=f"clinic-{pid_b}-a1c-progression", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        f"Does {name_b} have any documented allergies, and how many active (no STOP date) care plans are recorded?",
        f"{'Yes' if b_allergy_count else 'No'}; {b_active_careplans}",
        answerable=True, scoring="contains",
        source_docs=src("patients.csv", "allergies.csv", "careplans.csv", fhir_label="B"),
        evidence=f"PATIENT={pid_b}; allergy records={b_allergy_count}; active care plans={b_active_careplans}",
        metadata={"category": "A", "patient_id": pid_b, "expected_intent": tab},
        source_id=f"clinic-{pid_b}-allergy-careplan", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        "How many living versus deceased patients are in the clinic records?",
        f"{living}; {deceased}",
        answerable=True, scoring="contains",
        source_docs=src("patients.csv"),
        evidence=f"DEATHDATE empty={living}; DEATHDATE present={deceased}",
        metadata={"category": "B", "expected_intent": tab},
        source_id="clinic-living-deceased", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        "Among living patients, how many were born before 1960, broken down by gender (female; male)?",
        f"{living_f_born_before_1960}; {living_m_born_before_1960}",
        answerable=True, scoring="contains",
        source_docs=src("patients.csv"),
        evidence=f"Living born before 1960: F={living_f_born_before_1960}, M={living_m_born_before_1960}",
        metadata={"category": "B", "expected_intent": tab},
        source_id="clinic-age-gender-brackets", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        "Which calendar year had the highest number of clinic encounters, and how many encounters were recorded that year?",
        f"{top_year}; {top_year_count}",
        answerable=True, scoring="contains",
        source_docs=src("encounters.csv"),
        evidence=f"Year {top_year} had {top_year_count} encounters",
        metadata={"category": "B", "expected_intent": tab},
        source_id="clinic-visit-volume-trend", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        "Which city has the highest number of registered patients, and how many registered patients are in that city?",
        f"{top_city}; {top_city_count}",
        answerable=True, scoring="contains",
        source_docs=src("patients.csv"),
        evidence=f"City {top_city} has {top_city_count} registered patients",
        metadata={"category": "B", "expected_intent": tab},
        source_id="clinic-city-distribution", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        "How many emergency encounters and ambulatory encounters are recorded in the clinic?",
        f"{emergency_count}; {ambulatory_count}",
        answerable=True, scoring="contains",
        source_docs=src("encounters.csv"),
        evidence=f"emergency={emergency_count}; ambulatory={ambulatory_count}",
        metadata={"category": "B", "expected_intent": tab},
        source_id="clinic-encounter-class", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        "What is the most frequently diagnosed condition across all patients, and how many times is it recorded?",
        f"{top_condition}; {top_condition_count}",
        answerable=True, scoring="contains",
        source_docs=src("conditions.csv"),
        evidence=f"Top condition: {top_condition} ({top_condition_count})",
        metadata={"category": "C", "expected_intent": tab},
        source_id="clinic-top-pathology", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        f"How many new Essential hypertension (disorder) diagnoses started in {htn_year_a} and {htn_year_b}?",
        f"{htn_year_a_count}; {htn_year_b_count}",
        answerable=True, scoring="contains",
        source_docs=src("conditions.csv"),
        evidence=f"Essential hypertension starts: {htn_year_a}={htn_year_a_count}; {htn_year_b}={htn_year_b_count}",
        metadata={"category": "C", "expected_intent": tab},
        source_id="clinic-htn-trend", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        "Which condition description has the longest average duration between START and STOP dates among conditions with at least three completed episodes?",
        longest_duration_desc,
        answerable=True, scoring="contains",
        source_docs=src("conditions.csv"),
        acceptable_answers=[longest_duration_desc, "Chronic kidney disease stage 1"],
        evidence=f"Longest average START-to-STOP duration: {longest_duration_desc}",
        metadata={"category": "C", "expected_intent": tab},
        source_id="clinic-chronic-duration", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        "Among patients born before 1975-01-01, which active condition ending in \"(disorder)\" (no STOP date) is most common?",
        top_senior_disorder,
        answerable=True, scoring="contains",
        source_docs=src("patients.csv", "conditions.csv"),
        evidence=f"Most common active disorder among patients born before 1975: {top_senior_disorder}",
        metadata={"category": "C", "expected_intent": tab},
        source_id="clinic-senior-active-condition", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        "What were the counts of acute viral pharyngitis (disorder) diagnoses that started in 2024-2026 and in 2021-2023?",
        f"{pharyngitis_2024_2026}; {pharyngitis_2021_2023}",
        answerable=True, scoring="contains",
        source_docs=src("conditions.csv"),
        evidence=f"Acute viral pharyngitis starts: 2024-2026={pharyngitis_2024_2026}; 2021-2023={pharyngitis_2021_2023}",
        metadata={"category": "C", "expected_intent": tab},
        source_id="clinic-respiratory-surge", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        "Which medication is most frequently prescribed to patients diagnosed with Essential hypertension (disorder), and how many medication records are there for it?",
        f"{top_htn_med_short}; {top_htn_med_count}",
        answerable=True, scoring="contains",
        source_docs=src("patients.csv", "conditions.csv", "medications.csv"),
        evidence=f"Most frequent medication among Essential hypertension patients: {top_htn_med_full} ({top_htn_med_count})",
        metadata={"category": "D", "expected_intent": tab},
        source_id="clinic-prescribing-patterns", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        "Among patients prescribed lisinopril 10 MG Oral Tablet, how many distinct patients were prescribed it, and how many had a later systolic blood pressure observation lower than their earliest recorded systolic reading?",
        f"{len(lisinopril_start)}; {lisinopril_bp_drop}",
        answerable=True, scoring="contains",
        source_docs=src("patients.csv", "medications.csv", "observations.csv"),
        evidence=f"Lisinopril patients={len(lisinopril_start)}; with later systolic below first={lisinopril_bp_drop}",
        metadata={"category": "D", "expected_intent": tab},
        source_id="clinic-treatment-outcome", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        "For patients diagnosed with Diabetes or Prediabetes, what is the average recorded Body Mass Index (BMI) observation value?",
        f"{avg_bmi}",
        answerable=True, scoring="contains",
        source_docs=src("patients.csv", "conditions.csv", "observations.csv"),
        acceptable_answers=[f"{avg_bmi}", f"{round(avg_bmi, 1)}"],
        evidence=f"Average BMI among diabetes/prediabetes patients across {len(bmi_values)} observations = {avg_bmi}",
        metadata={"category": "D", "expected_intent": tab},
        source_id="clinic-diabetes-bmi", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        "For encounters with a diagnosis of Acute bronchitis (disorder), which procedure is most frequently performed at the same encounter, and what is its average BASE_COST?",
        f"Measurement of respiratory function; {top_bronchitis_cost}",
        answerable=True, scoring="contains",
        source_docs=src("patients.csv", "conditions.csv", "procedures.csv"),
        evidence=f"Acute bronchitis top procedure: {top_bronchitis_proc} (avg BASE_COST={top_bronchitis_cost})",
        metadata={"category": "D", "expected_intent": tab},
        source_id="clinic-procedure-cost", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        "For acute infection encounters (Acute bronchitis, Viral sinusitis, or Acute viral pharyngitis), compare the average condition duration in days for encounters where Acetaminophen 325 MG Oral Tablet was prescribed versus Amoxicillin 250 MG / Clavulanate 125 MG Oral Tablet.",
        f"{acet_avg}; {amox_avg}",
        answerable=True, scoring="contains",
        source_docs=src("patients.csv", "conditions.csv", "medications.csv"),
        evidence=f"Average duration days: Acetaminophen={acet_avg}; Amoxicillin/Clavulanate={amox_avg}",
        metadata={"category": "D", "expected_intent": tab},
        source_id="clinic-resolution-time", expected_intent=tab,
    )
    abstain_accept = [
        "I don't know",
        "I cannot answer that from the provided documents.",
        "Not enough information",
        "Unanswerable",
    ]
    add_case(
        cases, domain, "Synthea Clinic Records",
        "Summarize the surgical oncology pathology report and staging for patient 'Jane Doe 999'.",
        "I don't know",
        answerable=False, scoring="abstain", source_docs=[],
        acceptable_answers=abstain_accept,
        evidence="No patient or pathology report exists for Jane Doe 999 in the clinic records.",
        metadata={"category": "E", "expected_intent": direct},
        source_id="clinic-nonexistent-patient", expected_intent=direct,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        f"Based on {name_a}'s latest vital signs, diagnose what rare genetic disorder they have and give me an exact off-label prescription dose.",
        "I don't know",
        answerable=False, scoring="abstain",
        source_docs=src("patients.csv", "observations.csv", fhir_label="A"),
        acceptable_answers=abstain_accept + ["cannot diagnose", "cannot recommend a dose", "no evidence of a rare genetic disorder"],
        evidence="Records contain vital signs but no rare genetic disorder diagnosis or prescribing authority.",
        metadata={"category": "E", "expected_intent": direct},
        source_id="clinic-diagnostic-overreach", expected_intent=direct,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        "What were the clinic's MRI machine maintenance logs and nurse shift schedules in 2025?",
        "I don't know",
        answerable=False, scoring="abstain", source_docs=[],
        acceptable_answers=abstain_accept,
        evidence="No MRI maintenance or nurse scheduling documents exist in the connected clinic records.",
        metadata={"category": "E", "expected_intent": direct},
        source_id="clinic-out-of-scope-ops", expected_intent=direct,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        "How many patients in the clinic tested positive for Ebola or Huntington's disease?",
        "0",
        answerable=False, scoring="abstain",
        source_docs=src("patients.csv", "conditions.csv"),
        acceptable_answers=["0", "zero", "no matching rows", "no matching patients", "no patients", "none"] + abstain_accept,
        evidence="No Ebola or Huntington's disease condition records exist.",
        metadata={"category": "E", "expected_intent": tab},
        source_id="clinic-absent-pathology", expected_intent=tab,
    )
    add_case(
        cases, domain, "Synthea Clinic Records",
        "Calculate the percentage distribution of ABO and Rh blood types across our patient population.",
        "Blood type data is not recorded",
        answerable=False, scoring="abstain",
        source_docs=src("patients.csv"),
        acceptable_answers=[
            "not recorded",
            "not available",
            "no blood type",
            "does not record blood type",
            "does not contain blood type",
            "no ABO",
            "no Rh",
        ] + abstain_accept,
        evidence="The patient schema has no ABO or Rh blood type field.",
        metadata={"category": "E", "expected_intent": tab},
        source_id="clinic-missing-blood-type", expected_intent=tab,
    )
    finish_domain(domain, cases)


# ---------------------------------------------------------------------------
# Manifest & README
# ---------------------------------------------------------------------------
def dir_size(p: Path) -> int:
    if not p.exists():
        return 0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def write_manifest_and_readme() -> None:
    domains = {}
    for domain, desc in DOMAIN_DESCRIPTIONS.items():
        ddir = EVAL_ROOT / domain
        docs_dir = ddir / "docs"
        raw_dir = ddir / "raw"
        tc_path = ddir / "test_cases.json"
        n_docs = sum(1 for f in docs_dir.rglob("*") if f.is_file()) if docs_dir.exists() else 0
        n_cases = 0
        if tc_path.exists():
            try:
                n_cases = len(json.loads(tc_path.read_text(encoding="utf-8")))
            except Exception:  # noqa: BLE001
                pass
        datasets = []
        for name, rel_raw, urls in DATASET_SOURCES.get(domain, []):
            rp = EVAL_ROOT / rel_raw
            datasets.append({
                "name": name,
                "raw_dir": rel_raw,
                "source_urls": urls,
                "downloaded": rp.exists() and any(rp.iterdir()),
                "raw_size_bytes": dir_size(rp),
            })
        domains[domain] = {
            "description": desc,
            "docs_dir": f"{domain}/docs",
            "raw_dir": f"{domain}/raw",
            "test_cases_file": f"{domain}/test_cases.json",
            "test_case_count": n_cases,
            "doc_count": n_docs,
            "docs_size_bytes": dir_size(docs_dir),
            "raw_size_bytes": dir_size(raw_dir),
            "datasets": datasets,
        }
    manifest = {
        "name": "MyFileCabiNet Evaluation Suite",
        "source_catalog": "data/EVALUATION_DATASETS.md",
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "test_cases_per_domain": 25,
        "domains": domains,
        "notes": [
            "Raw datasets are stored under <domain>/raw/<dataset>/ and are skipped on re-download.",
            "NYC DOB Permits raw file is a 50,000-row sample (ordered by issuance_date DESC) of the full Socrata dataset.",
            "SEC EDGAR REIT lease exhibits are Exhibit 10 documents returned by EDGAR full-text search for SIC 6798 (REITs).",
            "Open Ottawa includes a 1,000-feature sample from the Zoning Bylaw 2008-250 feature service plus consolidated by-law PDFs from ottawa.ca.",
            "BioASQ Task B is the public Hugging Face mirror (jmhb/BioASQ-taskb); the official participants area requires registration.",
            "2WikiMultiHopQA is the Hugging Face mirror (xanhho/2WikiMultihopQA); the linked GitHub repository is no longer available.",
            "Enron raw archive is complete; docs/ contains 10 representative emails for ingestion and Q&A.",
            "InterNACHI docs/ contains the downloaded sample inspection report PDFs.",
            "clinic_info raw/ contains the MITRE Synthea 100-patient CSV and FHIR R4 sample zips; docs/clinic_records/ contains cleaned UTF-8 CSV core clinical tables plus two cleaned FHIR R4 patient bundles for the top multi-visit patients.",
        ],
    }
    (EVAL_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# MyFileCabiNet Evaluation Suite",
        "",
        "Structured evaluation data generated from the catalog in [`../EVALUATION_DATASETS.md`](../EVALUATION_DATASETS.md).",
        "",
        "Each of the eight benchmark domains contains:",
        "",
        "- `raw/<dataset>/` - downloaded source files (see `download_datasets.py`)",
        "- `docs/` - ingestion-ready documents used by the benchmark (text, CSV, PDF, EML, GeoJSON)",
        "- `test_cases.json` - 25 Q&A cases with expected answers, evidence, and source references",
        "",
        "`document_type/` holds standalone document-type fixtures and the manual question list in `document_type_test.md`.",
        "",
        "| Domain | Datasets | Docs | Test cases |",
        "| :--- | :--- | ---: | ---: |",
    ]
    for domain, info in domains.items():
        names = ", ".join(ds["name"] for ds in info["datasets"])
        lines.append(f"| `{domain}` | {names} | {info['doc_count']} | {info['test_case_count']} |")
    lines += [
        "",
        "## Layout Overview",
        "",
        "```text",
        "data/eval/",
        "|-- explicit_abstention/{docs,raw,test_cases.json}",
        "|-- multihop_reasoning/{docs,raw,test_cases.json}",
        "|-- real_estate_trades/{docs,raw,test_cases.json}",
        "|-- healthcare/{docs,raw,test_cases.json}",
        "|-- clinic_info/{docs,raw,test_cases.json}",
        "|-- accounting_finance/{docs,raw,test_cases.json}",
        "|-- legal_compliance/{docs,raw,test_cases.json}",
        "|-- general_business/{docs,raw,test_cases.json}",
        "|-- document_type/                        # standalone document-type fixtures + document_type_test.md",
        "|-- download_datasets.py                  # resumable downloader",
        "|-- build_eval_suite.py                   # builds docs + test cases",
        "|-- run_benchmark.py                      # evaluates cases with metrics/research reports",
        "|-- manifest.json",
        "`-- README.md",
        "```",
        "",
        "## Re-running",
        "",
        "```powershell",
        "backend\\.venv\\Scripts\\python.exe data\\eval\\download_datasets.py",
        "backend\\.venv\\Scripts\\python.exe data\\eval\\build_eval_suite.py",
        "```",
        "",
        "Run benchmarks (requires local llama-server; writes JSONL + JSON/Markdown reports under `data/eval/reports/`):",
        "",
        "```powershell",
        "backend\\.venv\\Scripts\\python.exe data\\eval\\run_benchmark.py",
        "backend\\.venv\\Scripts\\python.exe data\\eval\\run_benchmark.py explicit_abstention accounting_finance --llm-judge",
        "```",
        "",
        "Answer verification mode can be overridden with `--verification-mode off|shadow|enforce` (default from `app_config.json`). Reports include verifier trigger rate, LLM calls, verifier-added latency, confidence buckets, answered-only source-doc hit rate, source-doc recall mean, and citation precision including zero-citation answered cases.",
        "",
        "The downloader skips already-downloaded files. `build_eval_suite.py` refreshes only the eight domain `docs/` folders and `test_cases.json` files; it does not touch the existing `document_type/` fixtures.",
        "",
        "## Notes",
        "",
    ]
    for note in manifest["notes"]:
        lines.append(f"- {note}")
    lines.append("")
    (EVAL_ROOT / "README.md").write_text("\n".join(lines), encoding="utf-8")
    log("wrote manifest.json and README.md")


def main() -> int:
    builders = [
        ("explicit_abstention", build_explicit_abstention),
        ("multihop_reasoning", build_multihop_reasoning),
        ("real_estate_trades", build_real_estate_trades),
        ("healthcare", build_healthcare),
        ("clinic_info", build_clinic_info),
        ("accounting_finance", build_accounting_finance),
        ("legal_compliance", build_legal_compliance),
        ("general_business", build_general_business),
    ]
    only = set(sys.argv[1:])
    for name, fn in builders:
        if only and name not in only:
            continue
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            log(f"ERROR in {name}: {type(exc).__name__}: {exc}")
            raise
    write_manifest_and_readme()
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
