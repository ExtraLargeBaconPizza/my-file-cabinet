#!/usr/bin/env python3
"""Download the evaluation datasets listed in data/EVALUATION_DATASETS.md.

Raw files are stored per domain under data/eval/<domain>/raw/<dataset>/.
The script is resumable: existing non-empty files are skipped.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlparse

import httpx

EVAL_ROOT = Path(__file__).resolve().parent
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
SEC_UA = "MyFileCabinNet Eval Dataset Downloader eval-datasets@myfilecabi.net"
TIMEOUT = httpx.Timeout(180.0, connect=30.0)


def log(msg: str) -> None:
    print(f"[download] {msg}", flush=True)


def human(n: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024
    return f"{n:.1f} GB"


def download(
    url: str,
    dest: Path,
    *,
    headers: dict | None = None,
    min_size: int = 1,
    retries: int = 3,
    timeout: httpx.Timeout = TIMEOUT,
    check_head_size: bool = False,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_size:
        log(f"skip {dest.relative_to(EVAL_ROOT)} ({human(dest.stat().st_size)})")
        return dest

    hdrs = {"User-Agent": UA, "Accept": "*/*"}
    if headers:
        hdrs.update(headers)

    tmp = dest.with_suffix(dest.suffix + ".part")
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with httpx.Client(follow_redirects=True, timeout=timeout, headers=hdrs) as client:
                existing = tmp.stat().st_size if tmp.exists() else 0
                req_headers = dict(hdrs)
                if existing:
                    req_headers["Range"] = f"bytes={existing}-"
                with client.stream("GET", url, headers=req_headers) as resp:
                    if resp.status_code not in (200, 206):
                        body = resp.read()[:300]
                        raise RuntimeError(f"HTTP {resp.status_code} for {url}: {body!r}")
                    if existing and resp.status_code == 200:
                        existing = 0
                        tmp.unlink(missing_ok=True)
                    mode = "ab" if existing and resp.status_code == 206 else "wb"
                    total = existing + int(resp.headers.get("content-length", "0") or 0)
                    log(f"GET {url} -> {dest.relative_to(EVAL_ROOT)}" + (f" ({human(total)})" if total else ""))
                    done = existing
                    next_report = 0
                    with open(tmp, mode) as f:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            f.write(chunk)
                            done += len(chunk)
                            if done >= next_report:
                                pct = f" {done * 100 / total:.0f}%" if total else ""
                                log(f"  {dest.name}: {human(done)}{pct}")
                                next_report = done + max(total // 5 if total else 50 * 1024 * 1024, 1024 * 1024)
            if tmp.stat().st_size < min_size:
                raise RuntimeError(f"Downloaded file too small ({tmp.stat().st_size} bytes): {url}")
            if dest.exists():
                dest.unlink()
            tmp.replace(dest)
            log(f"saved {dest.relative_to(EVAL_ROOT)} ({human(dest.stat().st_size)})")
            return dest
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            log(f"ERROR attempt {attempt}/{retries} for {url}: {exc}")
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download {url}: {last_exc}")


def download_many(urls: dict[str, str], base: Path, **kwargs) -> None:
    for name, url in urls.items():
        download(url, base / name, **kwargs)


def hf_url(dataset: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{dataset}/resolve/main/{path}"


def gh_raw(repo: str, branch: str, path: str) -> str:
    return f"https://raw.githubusercontent.com/{repo}/{branch}/{path}"


# ---------------------------------------------------------------------------
# 1. Explicit abstention & refusal
# ---------------------------------------------------------------------------
def download_explicit_abstention() -> None:
    base = EVAL_ROOT / "explicit_abstention" / "raw"

    download_many(
        {
            "train-00000-of-00001.parquet": hf_url("rajpurkar/squad_v2", "squad_v2/train-00000-of-00001.parquet"),
            "validation-00000-of-00001.parquet": hf_url("rajpurkar/squad_v2", "squad_v2/validation-00000-of-00001.parquet"),
        },
        base / "squad_v2",
    )

    rgb_files = [
        "en.json", "en_fact.json", "en_int.json", "en_refine.json",
        "zh.json", "zh_fact.json", "zh_int.json", "zh_refine.json",
    ]
    download_many({f: gh_raw("chen700564/RGB", "master", f"data/{f}") for f in rgb_files}, base / "rgb")

    halueval_files = ["qa_data.json", "dialogue_data.json", "general_data.json", "summarization_data.json"]
    download_many(
        {f: gh_raw("RUCAIBox/HaluEval", "main", f"data/{f}") for f in halueval_files},
        base / "halueval",
    )


# ---------------------------------------------------------------------------
# 2. Multi-hop synthesis
# ---------------------------------------------------------------------------
def download_multihop_reasoning() -> None:
    base = EVAL_ROOT / "multihop_reasoning" / "raw"

    download_many(
        {
            "musique_ans_v1.0_dev.jsonl": hf_url("dgslibisey/MuSiQue", "musique_ans_v1.0_dev.jsonl"),
            "musique_ans_v1.0_train.jsonl": hf_url("dgslibisey/MuSiQue", "musique_ans_v1.0_train.jsonl"),
        },
        base / "musique",
    )

    download_many(
        {
            "distractor_train-00000-of-00002.parquet": hf_url("hotpotqa/hotpot_qa", "distractor/train-00000-of-00002.parquet"),
            "distractor_train-00001-of-00002.parquet": hf_url("hotpotqa/hotpot_qa", "distractor/train-00001-of-00002.parquet"),
            "distractor_validation-00000-of-00001.parquet": hf_url("hotpotqa/hotpot_qa", "distractor/validation-00000-of-00001.parquet"),
        },
        base / "hotpotqa",
    )

    download_many(
        {
            "train.parquet": hf_url("xanhho/2WikiMultihopQA", "train.parquet"),
            "dev.parquet": hf_url("xanhho/2WikiMultihopQA", "dev.parquet"),
            "test.parquet": hf_url("xanhho/2WikiMultihopQA", "test.parquet"),
        },
        base / "2wikimultihopqa",
    )


# ---------------------------------------------------------------------------
# 3. Real estate & trades
# ---------------------------------------------------------------------------
def download_nyc_permits(dest: Path) -> None:
    # NYC OpenData has millions of permits; keep a large deterministic sample.
    url = (
        "https://data.cityofnewyork.us/resource/ipu4-2q9a.csv"
        "?$limit=50000&$order=issuance_date%20DESC"
    )
    try:
        download(url, dest, timeout=httpx.Timeout(600.0, connect=30.0), retries=2)
    except Exception as exc:  # noqa: BLE001
        log(f"NYC 50k download failed ({exc}); retrying with 10000 rows")
        url = "https://data.cityofnewyork.us/resource/ipu4-2q9a.csv?$limit=10000"
        download(url, dest, timeout=httpx.Timeout(600.0, connect=30.0), retries=2)
    # Save dataset metadata for provenance.
    meta = dest.parent / "dataset_metadata.json"
    if not meta.exists():
        try:
            r = httpx.get(
                "https://data.cityofnewyork.us/api/views/ipu4-2q9a.json",
                headers={"User-Agent": UA},
                timeout=90,
            )
            r.raise_for_status()
            j = r.json()
            keep = {
                "id": j.get("id"),
                "name": j.get("name"),
                "attribution": j.get("attribution"),
                "rowsUpdatedAt": j.get("rowsUpdatedAt"),
                "columns": [c.get("fieldName") for c in j.get("columns", [])],
                "source_url": "https://data.cityofnewyork.us/Housing-Development/DOB-Permit-Issuance/ipu4-2q9a",
            }
            meta.write_text(json.dumps(keep, indent=2), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            log(f"could not save NYC metadata: {exc}")


def download_toronto_permits(dest: Path) -> None:
    url = (
        "https://ckan0.cf.opendata.inter.prod-toronto.ca/dataset/"
        "108c2bd1-6945-46f6-af92-02f5658ee7f7/resource/"
        "dfce3b7b-4f17-4a9d-9155-5e390a5ffa97/download/building-permits-active-permits.csv"
    )
    download(url, dest)
    meta = dest.parent / "dataset_metadata.json"
    if not meta.exists():
        try:
            r = httpx.get(
                "https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action/package_show",
                params={"id": "108c2bd1-6945-46f6-af92-02f5658ee7f7"},
                headers={"User-Agent": UA},
                timeout=60,
            )
            r.raise_for_status()
            j = r.json().get("result", {})
            keep = {
                "id": j.get("id"),
                "title": j.get("title"),
                "notes": j.get("notes"),
                "source_url": "https://open.toronto.ca/dataset/building-permits-active/",
                "resources": [{k: res.get(k) for k in ("name", "format", "url", "size", "last_modified")} for res in j.get("resources", [])],
            }
            meta.write_text(json.dumps(keep, indent=2), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            log(f"could not save Toronto metadata: {exc}")


def download_sec_reit_leases(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "filings_manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("documents"):
                missing = [d for d in manifest["documents"] if not (out_dir / d["local_file"]).exists()]
                if not missing:
                    log(f"skip SEC lease documents ({len(manifest['documents'])} already present)")
                    return
        except Exception:  # noqa: BLE001
            pass

    headers = {"User-Agent": SEC_UA, "Accept-Encoding": "gzip, deflate"}
    efts = "https://efts.sec.gov/LATEST/search-index"
    queries = [
        {"q": '"lease agreement"', "forms": "8-K", "sics": "6798", "dateRange": "custom", "startdt": "2015-01-01", "enddt": "2026-12-31"},
        {"q": '"lease"', "forms": "8-K", "sics": "6798", "dateRange": "custom", "startdt": "2020-01-01", "enddt": "2026-12-31"},
        {"q": '"lease agreement"', "forms": "10-K", "sics": "6798", "dateRange": "custom", "startdt": "2015-01-01", "enddt": "2026-12-31"},
    ]
    candidates: list[dict] = []
    seen: set[str] = set()
    with httpx.Client(headers=headers, timeout=60.0, follow_redirects=True) as client:
        for params in queries:
            for start in range(0, 200, 10):
                p = dict(params)
                p["from"] = start
                try:
                    r = client.get(efts, params=p)
                    r.raise_for_status()
                    hits = r.json().get("hits", {}).get("hits", [])
                except Exception as exc:  # noqa: BLE001
                    log(f"EFTS query error: {exc}")
                    break
                if not hits:
                    break
                for h in hits:
                    src = h.get("_source", {})
                    file_type = src.get("file_type") or ""
                    desc = src.get("file_description") or ""
                    if not file_type.startswith("EX-10"):
                        continue
                    if "lease" not in desc.lower():
                        continue
                    adsh, _, fname = h["_id"].partition(":")
                    key = h["_id"]
                    if key in seen or not fname:
                        continue
                    seen.add(key)
                    cik = str(src.get("ciks", ["0"])[0])
                    candidates.append(
                        {
                            "id": key,
                            "adsh": adsh,
                            "cik": cik,
                            "filename": fname,
                            "file_date": src.get("file_date"),
                            "company": (src.get("display_names") or [""])[0],
                            "form": src.get("form"),
                            "file_type": file_type,
                            "description": desc,
                            "url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{adsh.replace('-', '')}/{fname}",
                        }
                    )
                if len(candidates) >= 12:
                    break
            if len(candidates) >= 12:
                break

        # Prefer the most recent documents, keeping one per company.
        candidates.sort(key=lambda d: d.get("file_date") or "", reverse=True)
        selected: list[dict] = []
        companies: set[str] = set()
        for c in candidates:
            if c["company"] in companies:
                continue
            companies.add(c["company"])
            selected.append(c)
            if len(selected) >= 8:
                break

        documents = []
        for c in selected:
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", unquote(c["filename"]))
            local = f"{c['file_date']}_{c['cik']}_{safe_name}"
            dest = out_dir / local
            download(c["url"], dest, headers=headers, retries=3, timeout=httpx.Timeout(120.0, connect=30.0))
            c["local_file"] = local
            documents.append(c)
            time.sleep(0.25)

    manifest = {
        "source": "SEC EDGAR full-text search (REIT SIC 6798, Exhibit 10 lease agreements)",
        "source_url": "https://efts.sec.gov/LATEST/search-index",
        "retrieved": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "documents": documents,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"saved SEC manifest with {len(documents)} documents")


def download_internachi_reports(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    page_url = "https://www.nachi.org/home-inspection-report-samples.htm"
    r = httpx.get(page_url, headers={"User-Agent": UA}, timeout=60, follow_redirects=True)
    r.raise_for_status()
    links = sorted(set(re.findall(r'href=["\']([^"\']+\.pdf[^"\']*)["\']', r.text, flags=re.I)))
    links = [l for l in links if "sleep_well" not in l.lower()]
    manifest = {"source_url": page_url, "documents": []}
    for i, link in enumerate(links, 1):
        link = link.replace("&amp;", "&")
        name = unquote(Path(urlparse(link).path).name)
        name = re.sub(r"[^A-Za-z0-9._ -]+", "_", name).strip().replace(" ", "_")
        if not name.lower().endswith(".pdf"):
            name += ".pdf"
        if not name or name == ".pdf":
            name = f"internachi_sample_{i}.pdf"
        dest = out_dir / name
        try:
            download(link, dest, headers={"User-Agent": UA}, retries=2, timeout=httpx.Timeout(300.0, connect=30.0))
            manifest["documents"].append({"local_file": name, "url": link, "title": name.replace("_", " ").removesuffix(".pdf")})
        except Exception as exc:  # noqa: BLE001
            log(f"WARN InterNACHI failed {link}: {exc}")
    (out_dir / "reports_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"saved {len(manifest['documents'])} InterNACHI reports")


def download_real_estate_trades() -> None:
    base = EVAL_ROOT / "real_estate_trades" / "raw"
    download_nyc_permits(base / "nyc_dob_permits" / "nyc_dob_permits_sample.csv")
    download_toronto_permits(base / "open_toronto_permits" / "building-permits-active-permits.csv")
    download_sec_reit_leases(base / "sec_edgar_reit_leases")
    download_internachi_reports(base / "internachi_reports")


# ---------------------------------------------------------------------------
# 4. Healthcare
# ---------------------------------------------------------------------------
def download_healthcare() -> None:
    base = EVAL_ROOT / "healthcare" / "raw"
    download_many(
        {
            "pqa_labeled.parquet": hf_url("qiaojin/PubMedQA", "pqa_labeled/train-00000-of-00001.parquet"),
            "pqa_artificial.parquet": hf_url("qiaojin/PubMedQA", "pqa_artificial/train-00000-of-00001.parquet"),
            "pqa_unlabeled.parquet": hf_url("qiaojin/PubMedQA", "pqa_unlabeled/train-00000-of-00001.parquet"),
        },
        base / "pubmedqa",
    )
    download(
        hf_url("jmhb/BioASQ-taskb", "data/train-00000-of-00001.parquet"),
        base / "bioasq" / "bioasq_task_b.parquet",
    )
    synthea_dir = base / "synthea"
    csv_zip = download(
        "https://synthetichealth.github.io/synthea-sample-data/downloads/latest/synthea_sample_data_csv_latest.zip",
        synthea_dir / "synthea_sample_data_csv_latest.zip",
    )
    download(
        "https://synthetichealth.github.io/synthea-sample-data/downloads/latest/synthea_sample_data_fhir_latest.zip",
        synthea_dir / "synthea_sample_data_fhir_latest.zip",
    )
    extract_dir = synthea_dir / "csv"
    if not extract_dir.exists() or not any(extract_dir.iterdir()):
        extract_dir.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(csv_zip) as zf:
                zf.extractall(extract_dir)
            log(f"extracted Synthea CSV to {extract_dir.relative_to(EVAL_ROOT)}")
        except Exception as exc:  # noqa: BLE001
            log(f"WARN could not extract Synthea CSV zip: {exc}")


# ---------------------------------------------------------------------------
# 4b. Clinic & patient info (Synthea 100-patient CSV + FHIR R4 sample)
# ---------------------------------------------------------------------------
def download_clinic_info() -> None:
    synthea_dir = EVAL_ROOT / "clinic_info" / "raw" / "synthea"
    csv_zip = download(
        "https://synthetichealth.github.io/synthea-sample-data/downloads/latest/synthea_sample_data_csv_latest.zip",
        synthea_dir / "synthea_sample_data_csv_latest.zip",
    )
    download(
        "https://synthetichealth.github.io/synthea-sample-data/downloads/latest/synthea_sample_data_fhir_latest.zip",
        synthea_dir / "synthea_sample_data_fhir_latest.zip",
    )
    extract_dir = synthea_dir / "csv"
    if not extract_dir.exists() or not any(extract_dir.iterdir()):
        extract_dir.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(csv_zip) as zf:
                zf.extractall(extract_dir)
            log(f"extracted Synthea CSV to {extract_dir.relative_to(EVAL_ROOT)}")
        except Exception as exc:  # noqa: BLE001
            log(f"WARN could not extract Synthea CSV zip: {exc}")


# ---------------------------------------------------------------------------
# 5. Accounting & finance
# ---------------------------------------------------------------------------
def download_accounting_finance() -> None:
    base = EVAL_ROOT / "accounting_finance" / "raw"
    download_many(
        {
            "tatqa_dataset_train.json": hf_url("next-tat/TAT-QA", "tatqa_dataset_train.json"),
            "tatqa_dataset_dev.json": hf_url("next-tat/TAT-QA", "tatqa_dataset_dev.json"),
            "tatqa_dataset_test.json": hf_url("next-tat/TAT-QA", "tatqa_dataset_test.json"),
            "tatqa_dataset_test_gold.json": hf_url("next-tat/TAT-QA", "tatqa_dataset_test_gold.json"),
        },
        base / "tatqa",
    )
    download_many(
        {
            "train.json": gh_raw("czyssrs/FinQA", "main", "dataset/train.json"),
            "dev.json": gh_raw("czyssrs/FinQA", "main", "dataset/dev.json"),
            "test.json": gh_raw("czyssrs/FinQA", "main", "dataset/test.json"),
            "private_test.json": gh_raw("czyssrs/FinQA", "main", "dataset/private_test.json"),
        },
        base / "finqa",
    )


# ---------------------------------------------------------------------------
# 6. Legal & compliance
# ---------------------------------------------------------------------------
def download_ottawa(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir = out_dir / "pdfs"
    pdf_dir.mkdir(exist_ok=True)
    page = "https://ottawa.ca/en/living-ottawa/laws-licences-and-permits/laws/laws-z/zoning-law-no-2008-250/zoning-law-2008-250-consolidation"
    selected = {
        "zoning_bylaw_part1_admin_en.pdf": "https://documents.ottawa.ca/sites/documents/files/zoning_bylaw_part1_admin_en.pdf",
        "zoning_bylaw_part1_interpret_en.pdf": "https://documents.ottawa.ca/sites/documents/files/zoning_bylaw_part1_interpret_en.pdf",
        "zoning_bylaw_part1defin_en.pdf": "https://ottawa.ca/sites/default/files/documents/zoning_bylaw_part1defin_en.pdf",
        "zoning_bylaw_part2_section_55_en.pdf": "https://documents.ottawa.ca/sites/documents/files/zoning_bylaw_part2_section%2055_en.pdf",
        "zoning_bylaw_part4_section101_en.pdf": "https://documents.ottawa.ca/sites/documents/files/zoning_bylaw_part4_section101_en.pdf",
        "zoning_bylaw_part6_section_155-156_en.pdf": "https://documents.ottawa.ca/sites/documents/files/zoning_bylaw_part6_section_155-156_en.pdf",
        "zoning_bylaw_part10_section191-192_en.pdf": "https://documents.ottawa.ca/sites/documents/files/zoning_bylaw_part10_section191-192_en.pdf",
        "zoning_bylaw_part13_section211-212_en.pdf": "https://documents.ottawa.ca/sites/documents/files/zoning_bylaw_part13_section211-212_en.pdf",
        "zoning_bylaw_part16_appendc_en.pdf": "https://documents.ottawa.ca/sites/documents/files/documents/zoning_bylaw_part16_appendc_en.pdf",
        "zoning_bylaw_part17_en.pdf": "https://documents.ottawa.ca/sites/default/files/documents/zoning_bylaw_part17_en.pdf",
        "zoning_bylaw_part19_en.pdf": "http://documents.ottawa.ca/sites/documents/files/documents/zoning_bylaw_part19_en.pdf",
    }
    for name, url in selected.items():
        try:
            download(url, pdf_dir / name, headers={"User-Agent": UA}, retries=2)
        except Exception as exc:  # noqa: BLE001
            log(f"WARN Ottawa PDF failed {url}: {exc}")

    # Also pull zoning polygons/attributes from the Open Ottawa ArcGIS Hub feature service.
    geo = out_dir / "zoning_bylaw_2008_250_sample.geojson"
    if not geo.exists():
        try:
            fs = "https://services.arcgis.com/G6F8XLCl5KtAlZ2G/arcgis/rest/services/Zoning_Bylaw_2008_250_colour_update/FeatureServer/0/query"
            r = httpx.get(
                fs,
                params={"where": "1=1", "outFields": "*", "resultRecordCount": 1000, "f": "geojson"},
                headers={"User-Agent": UA},
                timeout=120,
                follow_redirects=True,
            )
            r.raise_for_status()
            geo.write_bytes(r.content)
            log(f"saved {geo.relative_to(EVAL_ROOT)} ({human(len(r.content))})")
        except Exception as exc:  # noqa: BLE001
            log(f"WARN could not save Open Ottawa ArcGIS sample: {exc}")
    meta = {
        "source_url": "https://open.ottawa.ca/",
        "org_id": "G6F8XLCl5KtAlZ2G",
        "consolidation_page": page,
        "arcgis_item": "c3233c719726411b905aaed6db7f05d3",
        "arcgis_service": "https://services.arcgis.com/G6F8XLCl5KtAlZ2G/arcgis/rest/services/Zoning_Bylaw_2008_250_colour_update/FeatureServer",
    }
    (out_dir / "sources_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def download_legal_compliance() -> None:
    base = EVAL_ROOT / "legal_compliance" / "raw"
    download(
        hf_url("theatticusproject/cuad", "CUAD_v1/CUAD_v1.json"),
        base / "cuad" / "CUAD_v1.json",
    )
    download(
        gh_raw("stanfordnlp/contract-nli", "gh-pages", "resources/contract-nli.zip"),
        base / "contract_nli" / "contract-nli.zip",
    )
    download_ottawa(base / "open_ottawa")


# ---------------------------------------------------------------------------
# 7. General business
# ---------------------------------------------------------------------------
def download_general_business() -> None:
    base = EVAL_ROOT / "general_business" / "raw"
    download_many(
        {
            "train.jsonl": gh_raw("Yale-LILY/QMSum", "main", "data/ALL/jsonl/train.jsonl"),
            "val.jsonl": gh_raw("Yale-LILY/QMSum", "main", "data/ALL/jsonl/val.jsonl"),
            "test.jsonl": gh_raw("Yale-LILY/QMSum", "main", "data/ALL/jsonl/test.jsonl"),
        },
        base / "qmsum",
    )
    download(
        "https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz",
        base / "enron" / "enron_mail_20150507.tar.gz",
        timeout=httpx.Timeout(1800.0, connect=30.0),
        retries=3,
    )


def main() -> int:
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    steps = [
        ("explicit_abstention", download_explicit_abstention),
        ("multihop_reasoning", download_multihop_reasoning),
        ("real_estate_trades", download_real_estate_trades),
        ("healthcare", download_healthcare),
        ("clinic_info", download_clinic_info),
        ("accounting_finance", download_accounting_finance),
        ("legal_compliance", download_legal_compliance),
        ("general_business", download_general_business),
    ]
    only = set(sys.argv[1:])
    for name, fn in steps:
        if only and name not in only:
            continue
        log(f"=== {name} ===")
        fn()
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
