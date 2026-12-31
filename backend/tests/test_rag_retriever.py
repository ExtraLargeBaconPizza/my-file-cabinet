from __future__ import annotations

from pathlib import Path

from backend.rag.retriever import CrossEncoderReranker, HybridRetriever, LocalReranker, parse_date_range
from backend.rag.prompts import get_domain_preset
from backend.storage.lancedb_store import init_lancedb
from backend.storage.sqlite_store import init_sqlite
from backend.ingestion.indexer import LocalEmbedder


def _seed_chunks(lancedb_dir: Path, rows):
    db = init_lancedb(lancedb_dir)
    table = db.open_table("chunks")
    table.add(rows)


def test_hybrid_retrieval_metadata_filter_and_refusal(tmp_path: Path):
    lance_dir = tmp_path / "lance"
    sqlite_path = tmp_path / "state.db"
    init_sqlite(sqlite_path)
    init_lancedb(lance_dir)
    embedder = LocalEmbedder(dim=1024)

    rows = []
    texts = [
        ("1:0", 1, "C:/docs/contracts/a.pdf", "contracts", "pdf", 2, "Vendor A indemnifies Client for losses.", "Indemnity"),
        ("2:0", 2, "C:/docs/contracts/b.pdf", "contracts", "pdf", 3, "Vendor B limits liability and excludes indemnity.", "Liability"),
        ("3:0", 3, "C:/docs/hr/policy.md", "hr", "md", 1, "Employees receive 15 vacation days.", "Policy"),
    ]
    vecs = embedder.embed_texts([t[6] for t in texts])
    for (cid, fid, path, folder, ftype, page, text, header), vec in zip(texts, vecs):
        rows.append({
            "chunk_id": cid, "file_id": fid, "file_path": path, "folder_tag": folder, "file_type": ftype,
            "page_number": page, "bbox_json": '[{"page":2,"l":1.0,"t":2.0,"r":3.0,"b":4.0}]', "section_header": header, "effective_date": "",
            "entities_json": "[]", "text": text, "vector": vec,
        })
    _seed_chunks(lance_dir, rows)

    retriever = HybridRetriever(lancedb_dir=lance_dir, sqlite_path=sqlite_path, embedder=embedder, reranker=LocalReranker())
    preset = get_domain_preset("legal_compliance")

    # metadata filter should keep only pdf/contracts
    res = retriever.retrieve("indemnity clause", filters={"file_type": "pdf", "folder": "contracts"}, preset=preset, top_k=5)
    assert res["chunks"]
    assert all(c.file_type == "pdf" for c in res["chunks"])
    assert all("contracts" in c.file_path.lower() or c.folder_tag == "contracts" for c in res["chunks"])
    assert all(c.bbox_json and c.bbox_json != "[]" for c in res["chunks"])

    # low-confidence refusal
    res2 = retriever.retrieve("quantum flux capacitor warranty", filters={}, preset=preset, top_k=5)
    assert res2["refused"] is True
    assert res2["chunks"] == [] or res2["best_rerank_score"] < res2["threshold"]


def test_retriever_accepts_string_date_range_filter(tmp_path: Path):
    lance_dir = tmp_path / "lance"
    sqlite_path = tmp_path / "state.db"
    init_sqlite(sqlite_path)
    init_lancedb(lance_dir)
    embedder = LocalEmbedder(dim=1024)
    texts = [
        ("1:0", 1, "C:/docs/q4.txt", "docs", "txt", 1, "Goodwill impairment charge of $1.9 million in Q4 2019.", "Results", "2019-11-15"),
        ("2:0", 2, "C:/docs/q3.txt", "docs", "txt", 1, "Goodwill impairment charge of $14.7 million in Q3 2018.", "Results", "2018-08-15"),
    ]
    vecs = embedder.embed_texts([t[6] for t in texts])
    rows = []
    for (cid, fid, path, folder, ftype, page, text, header, eff), vec in zip(texts, vecs):
        rows.append({
            "chunk_id": cid, "file_id": fid, "file_path": path, "folder_tag": folder, "file_type": ftype,
            "page_number": page, "bbox_json": "[]", "section_header": header, "effective_date": eff,
            "entities_json": "[]", "text": text, "vector": vec,
        })
    _seed_chunks(lance_dir, rows)
    retriever = HybridRetriever(lancedb_dir=lance_dir, sqlite_path=sqlite_path, embedder=embedder, reranker=LocalReranker())
    res = retriever.retrieve(
        "goodwill impairment charge fourth quarter 2019",
        filters={"date_range": "2019-10-01 to 2019-12-31"},
        preset=get_domain_preset("accounting_finance"),
        top_k=5,
    )
    assert [c.chunk_id for c in res["chunks"]] == ["1:0"]
    assert parse_date_range("2019-10-01 to 2019-12-31") == ("2019-10-01", "2019-12-31")
    assert parse_date_range({"start": "2019-01-01", "end": "2019-12-31"}) == ("2019-01-01", "2019-12-31")
    assert parse_date_range("Q4 2019") == ("2019-01-01", "2019-12-31")


def test_cross_encoder_reranker_has_offline_fallback(tmp_path: Path):
    reranker = CrossEncoderReranker(model_path=tmp_path / "missing-reranker")
    assert reranker.backend == "fallback"
    scores = reranker.score("indemnity clause", ["Vendor indemnity clause", "Vacation policy"])
    assert len(scores) == 2
    assert scores[0] > scores[1]


class _FixedCrossEncoder:
    backend = "onnx"
    refusal_threshold = 0.02
    languages = ("en",)

    def __init__(self, score: float):
        self.value = score

    def uses_lexical(self, query: str, texts: list[str]) -> bool:
        return False

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [self.value] * len(texts)


def test_retrieve_uses_the_cross_encoder_threshold_not_the_lexical_one(tmp_path: Path):
    lance_dir = tmp_path / "lance"
    sqlite_path = tmp_path / "state.db"
    init_sqlite(sqlite_path)
    init_lancedb(lance_dir)
    embedder = LocalEmbedder(dim=1024)
    text = "Vendor A indemnifies Client for losses."
    rows = [{
        "chunk_id": "1:0", "file_id": 1, "file_path": "C:/docs/contracts/a.pdf", "folder_tag": "contracts", "file_type": "pdf",
        "page_number": 2, "bbox_json": "[]", "section_header": "Indemnity", "effective_date": "",
        "entities_json": "[]", "text": text, "vector": embedder.embed_texts([text])[0],
    }]
    _seed_chunks(lance_dir, rows)
    preset = get_domain_preset("legal_compliance")
    common = {"lancedb_dir": lance_dir, "sqlite_path": sqlite_path, "embedder": embedder}

    weak_match = HybridRetriever(reranker=_FixedCrossEncoder(0.03), **common).retrieve("who pays for losses", preset=preset, top_k=5)
    off_topic = HybridRetriever(reranker=_FixedCrossEncoder(0.011), **common).retrieve("who pays for losses", preset=preset, top_k=5)
    lexical = HybridRetriever(reranker=LocalReranker(), **common).retrieve("lunch options", preset=preset, top_k=5)

    assert weak_match["refused"] is False
    assert weak_match["threshold"] == 0.02
    assert weak_match["chunks"][0].rerank_score == 0.03
    assert off_topic["refused"] is True
    assert off_topic["best_rerank_score"] < preset.refusal_threshold
    assert lexical["threshold"] == preset.refusal_threshold


def test_quoted_phrases_extract_double_curly_and_single_quotes():
    from backend.rag.retriever import quoted_phrases

    assert quoted_phrases('what does the contract say about "Renewal Term"?') == ["renewal term"]
    assert quoted_phrases("check \u201cNotice Period\u201d please") == ["notice period"]
    assert quoted_phrases("check 'Notice   Period' please") == ["notice period"]
    assert quoted_phrases("the company's obligation and the client's duty") == []
    assert quoted_phrases('about "ab" only') == []


def test_exact_quoted_phrase_lifts_a_chunk_out_of_a_low_cross_encoder_score(tmp_path: Path):
    lance_dir = tmp_path / "lance"
    sqlite_path = tmp_path / "state.db"
    init_sqlite(sqlite_path)
    init_lancedb(lance_dir)
    embedder = LocalEmbedder(dim=1024)
    rows = []
    texts = [
        ("1:0", 1, "C:/docs/enron_03.eml", "mail", "eml", 1, "From: a@enron.com\nTo: a@enron.com, b@enron.com\nSubject: Winter Ops - KC Hotel Information\nBody", "Subject: Winter Ops - KC Hotel Information"),
        ("2:0", 2, "C:/docs/enron_04.eml", "mail", "eml", 1, "From: b@enron.com\nTo: a@enron.com\nSubject: Winter Ops Meeting\nPlease attend.", "Subject: Winter Ops Meeting"),
        ("3:0", 3, "C:/docs/enron_05.eml", "mail", "eml", 1, "From: c@enron.com\nTo: a@enron.com\nSubject: Draft - Winter Ops Agenda\nBody mentions the Winter Ops - KC Hotel Information meeting.", "Subject: Draft - Winter Ops Agenda"),
    ]
    vecs = embedder.embed_texts([t[6] for t in texts])
    for (cid, fid, path, folder, ftype, page, text, header), vec in zip(texts, vecs):
        rows.append({
            "chunk_id": cid, "file_id": fid, "file_path": path, "folder_tag": folder, "file_type": ftype,
            "page_number": page, "bbox_json": "[]", "section_header": header, "effective_date": "",
            "entities_json": "[]", "text": text, "vector": vec,
        })
    _seed_chunks(lance_dir, rows)
    query = 'Who was the recipient of the email with subject "Winter Ops - KC Hotel Information"?'
    retriever = HybridRetriever(lancedb_dir=lance_dir, sqlite_path=sqlite_path, embedder=embedder, reranker=_FixedCrossEncoder(0.001))

    result = retriever.retrieve(query, preset=get_domain_preset("general_business"), top_k=5)

    assert result["chunks"][0].file_path.endswith("enron_03.eml")
    assert result["chunks"][0].rerank_score == 0.8
    body_only = [c for c in result["chunks"] if c.file_path.endswith("enron_05.eml")]
    assert body_only and all(c.rerank_score == 0.001 for c in body_only)
    assert result["refused"] is False


def test_retrieve_document_chunks_scopes_to_named_document(tmp_path: Path):
    lance_dir = tmp_path / "lance"
    sqlite_path = tmp_path / "state.db"
    init_sqlite(sqlite_path)
    init_lancedb(lance_dir)
    embedder = LocalEmbedder(dim=1024)
    texts = [
        ("1:0", 1, "C:/docs/nda.txt", "docs", "txt", 1, "Preamble and parties.", ""),
        ("1:1", 1, "C:/docs/nda.txt", "docs", "txt", 1, "Recipient shall not reverse engineer any objects.", ""),
        ("2:0", 2, "C:/docs/other.txt", "docs", "txt", 1, "Customer invoice totals and payment schedule.", ""),
    ]
    vecs = embedder.embed_texts([t[6] for t in texts])
    rows = []
    for (cid, fid, path, folder, ftype, page, text, eff), vec in zip(texts, vecs):
        rows.append({
            "chunk_id": cid, "file_id": fid, "file_path": path, "folder_tag": folder, "file_type": ftype,
            "page_number": page, "bbox_json": "[]", "section_header": "", "effective_date": eff,
            "entities_json": "[]", "text": text, "vector": vec,
        })
    _seed_chunks(lance_dir, rows)
    retriever = HybridRetriever(lancedb_dir=lance_dir, sqlite_path=sqlite_path, embedder=embedder, reranker=LocalReranker())
    res = retriever.retrieve_document_chunks(
        "reverse engineer restriction",
        ["C:/docs/nda.txt"],
        preset=get_domain_preset("legal_compliance"),
        top_k=10,
    )
    assert res["refused"] is False
    assert {c.chunk_id for c in res["chunks"]} == {"1:0", "1:1"}
    assert all("nda.txt" in c.file_path for c in res["chunks"])
    assert res["chunks"][0].chunk_id == "1:1"


def test_named_document_paths_detects_quoted_filename():
    from types import SimpleNamespace
    from backend.rag.document_answerer import _named_document_paths

    hits = [SimpleNamespace(file_path="C:/docs/nda.txt", text="Contract: LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT")]
    query = 'In the contract "LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT", does it contain a clause about "Notice Period"?'
    assert _named_document_paths(query, hits) == {"C:/docs/nda.txt"}


def test_queried_speaker_and_speaker_topic_boost():
    from backend.rag.retriever import _apply_speaker_topic_boost, queried_speaker

    query = "What did Barry Hughes think about draft changes to CPS guidance?"
    assert queried_speaker(query) == "Barry Hughes"
    rows = [
        {"text": "Barry Hughes: We would simply take the present public interest factors into account for draft CPS guidance.", "rerank_score": 0.2},
        {"text": "Another witness: We discussed draft changes to CPS guidance.", "rerank_score": 0.25},
    ]
    _apply_speaker_topic_boost(query, rows)
    assert rows[0]["rerank_score"] > 0.2
    assert rows[1]["rerank_score"] == 0.25
