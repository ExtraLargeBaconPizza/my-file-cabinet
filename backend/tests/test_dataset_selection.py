from __future__ import annotations

import asyncio

from backend.rag.prompts import get_domain_preset
from backend.rag.service import RAGService
from backend.rag import tabular_answerer as tabular_answerer_module


class _EmptyRetriever:
    def retrieve(self, *args, **kwargs):
        return {"chunks": [], "refused": True, "best_rerank_score": 0.0, "threshold": 0.18}


def test_scope_selection_rejects_many_noisy_tables_from_another_dataset(monkeypatch):
    strong = {
        "file_id": 1,
        "file_path": "C:/docs/nyc_dob_permits_sample.csv",
        "sheet_name": "nyc_dob_permits_sample",
        "table_name": "tbl_1_nyc_dob_permits_sample",
        "dataset_id": "ds:strong",
        "dataset_root": "C:/docs",
        "dataset_label": "strong",
        "row_count": 100,
        "column_names": ["job", "permit_status", "issuance_date", "street_name"],
        "column_headers": [],
        "profiles": {},
        "sample_rows": [],
        "relationships": [],
    }
    noisy = []
    terms = ["permit", "park", "hill", "avenue", "job"]
    for i in range(30):
        term = terms[i % len(terms)]
        noisy.append({
            "file_id": 100 + i,
            "file_path": f"C:/docs/open_ottawa_pdfs/zoning_bylaw_part{i}.pdf",
            "sheet_name": f"zoning_bylaw_part{i}_p1",
            "table_name": f"tbl_{100 + i}_zoning_bylaw_part{i}",
            "dataset_id": "ds:noisy",
            "dataset_root": "C:/docs/open_ottawa_pdfs",
            "dataset_label": "open_ottawa_pdfs",
            "row_count": 5,
            "column_names": [term],
            "column_headers": [],
            "profiles": {},
            "sample_rows": [],
            "relationships": [],
        })
    cards = [strong] + noisy
    import backend.rag.service as service_module

    monkeypatch.setattr(tabular_answerer_module, "list_indexed_table_cards", lambda **kwargs: [dict(c) for c in cards])
    monkeypatch.setattr(tabular_answerer_module, "find_schema_cards", lambda *args, **kwargs: [])
    svc = RAGService(llm=type("_Disabled", (), {"enabled": False})())
    svc.retriever = _EmptyRetriever()

    scope = asyncio.run(svc._resolve_tabular_scope(
        "On what date was the permit for job number 520368263 at 280 PARK HILL AVENUE issued?",
        get_domain_preset("real_estate_trades"),
        {},
    ))
    assert scope["cards"]
    assert {c["dataset_id"] for c in scope["cards"]} == {"ds:strong"}


def test_scope_selection_rejects_unrelated_tabular_datasets(monkeypatch):
    cards = []
    for i, columns in enumerate(
        [
            ["start", "stop", "patient", "payer", "total_claim_cost"],
            ["permit_number", "permit_type", "structure_type", "status"],
        ]
    ):
        cards.append({
            "file_id": 10 + i,
            "file_path": f"C:/eval/other_{i}/table.csv",
            "sheet_name": f"table_{i}",
            "table_name": f"tbl_{10 + i}_table_{i}",
            "dataset_id": f"ds:other-{i}",
            "dataset_root": f"C:/eval/other_{i}",
            "dataset_label": f"other_{i}",
            "row_count": 100,
            "column_names": columns,
            "column_headers": [],
            "profiles": {},
            "sample_rows": [],
            "relationships": [],
            "source_kind": "native",
        })
    import backend.rag.service as service_module

    monkeypatch.setattr(tabular_answerer_module, "list_indexed_table_cards", lambda **kwargs: [dict(c) for c in cards])
    monkeypatch.setattr(tabular_answerer_module, "find_schema_cards", lambda *args, **kwargs: [])
    svc = RAGService(llm=type("_Disabled", (), {"enabled": False})())
    svc.retriever = _EmptyRetriever()

    scope = asyncio.run(svc._resolve_tabular_scope(
        "How much was the average operating income from 2015 to 2019?",
        get_domain_preset("accounting_finance"),
        {},
    ))
    assert scope["cards"] == []
    assert scope["reason"] == "no_match"


def test_scope_selection_prefers_document_table_matching_row_labels_and_years(tmp_path):
    from pathlib import Path
    from backend.ingestion.indexer import LocalEmbedder
    from backend.ingestion.service import ingest_file
    from backend.rag.retriever import HybridRetriever
    from backend.storage.duckdb_store import init_duckdb
    from backend.storage.lancedb_store import init_lancedb
    from backend.storage.sqlite_store import init_sqlite

    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    lance_dir = tmp_path / "lancedb"
    init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    init_lancedb(lance_dir)
    docs = tmp_path / "finance"
    docs.mkdir()
    first = docs / "statement_a.txt"
    first.write_text(
        "Document: statement A\n\nTable:\n"
        " | 2015 | 2016 | 2017 | 2018 | 2019\n"
        "Operating income | 13000 | 13100 | 13200 | 13300 | 13400\n"
        "Net sales | 39000 | 39100 | 39200 | 39300 | 39400\n",
        encoding="utf-8",
    )
    second = docs / "statement_b.txt"
    second.write_text(
        "Document: statement B\n\nTable:\n"
        " | 2016 | 2017\n"
        "Cost of sales | 100 | 110\n"
        "Operating income | 900 | 950\n",
        encoding="utf-8",
    )
    embedder = LocalEmbedder()
    for path in (first, second):
        result = ingest_file(
            path,
            sqlite_path=sqlite_path,
            duckdb_path=duck_path,
            lancedb_dir=lance_dir,
            watched_roots=[str(docs)],
            embedder=embedder,
        )
        assert result["status"] in {"indexed", "warning"}, result
    svc = RAGService(
        llm=type("_Disabled", (), {"enabled": False})(),
        sqlite_path=sqlite_path,
        duckdb_path=duck_path,
        lancedb_dir=lance_dir,
    )
    svc.retriever = HybridRetriever(
        lancedb_dir=lance_dir,
        sqlite_path=sqlite_path,
        embedder=embedder,
    )
    scope = asyncio.run(svc._resolve_tabular_scope(
        "How much was the average operating income from 2015 to 2019?",
        get_domain_preset("accounting_finance"),
        {},
    ))
    assert scope["cards"]
    assert Path(scope["dataset_root"]).name == "statement_a.txt"


def test_scope_selection_keeps_only_explicitly_named_permit_table(monkeypatch):
    cards = [
        {
            "file_id": 1,
            "file_path": "C:/eval/real_estate/docs/nyc_dob_permits_sample.csv",
            "sheet_name": "nyc_dob_permits_sample",
            "table_name": "tbl_1_nyc_dob_permits_sample",
            "dataset_id": "ds:real-estate-docs",
            "dataset_root": "C:/eval/real_estate/docs",
            "dataset_label": "real_estate",
            "row_count": 100,
            "column_names": ["job__", "permit_status", "issuance_date", "work_type", "borough", "house__", "street_name"],
            "column_headers": [],
            "profiles": {},
            "sample_rows": [],
            "relationships": [{
                "from_table": "tbl_1_nyc_dob_permits_sample",
                "from_column": "permit_type",
                "to_table": "tbl_2_open_toronto_permits",
                "to_column": "permit_type",
                "confidence": 0.65,
            }],
            "source_kind": "native",
        },
        {
            "file_id": 2,
            "file_path": "C:/eval/real_estate/docs/open_toronto_permits.csv",
            "sheet_name": "open_toronto_permits",
            "table_name": "tbl_2_open_toronto_permits",
            "dataset_id": "ds:real-estate-docs",
            "dataset_root": "C:/eval/real_estate/docs",
            "dataset_label": "real_estate",
            "row_count": 100,
            "column_names": ["_id", "permit_num", "status", "issued_date", "work", "structure_type", "builder_name", "street_name"],
            "column_headers": [],
            "profiles": {},
            "sample_rows": [],
            "relationships": [{
                "from_table": "tbl_1_nyc_dob_permits_sample",
                "from_column": "permit_type",
                "to_table": "tbl_2_open_toronto_permits",
                "to_column": "permit_type",
                "confidence": 0.65,
            }],
            "source_kind": "native",
        },
    ]
    monkeypatch.setattr(tabular_answerer_module, "list_indexed_table_cards", lambda **kwargs: [dict(c) for c in cards])
    monkeypatch.setattr(tabular_answerer_module, "find_schema_cards", lambda *args, **kwargs: [])
    svc = RAGService(llm=type("_Disabled", (), {"enabled": False})())
    svc.retriever = _EmptyRetriever()

    scope = asyncio.run(svc._resolve_tabular_scope(
        "In the NYC DOB Permit Issuance sample, what is the permit status for job number 440551485 at 148-36 89TH AVENUE?",
        get_domain_preset("real_estate_trades"),
        {},
    ))
    assert [c["sheet_name"] for c in scope["cards"]] == ["nyc_dob_permits_sample"]

    toronto = asyncio.run(svc._resolve_tabular_scope(
        "What type of work is listed for Toronto building permit 24 175035 BLD at 424 ELLERSLIE?",
        get_domain_preset("real_estate_trades"),
        {},
    ))
    assert [c["sheet_name"] for c in toronto["cards"]] == ["open_toronto_permits"]


def test_record_matching_ignores_numeric_filename_tokens():
    from backend.rag.tabular_planner import _card_record_details

    card = {
        "file_path": "C:/docs/page_36.pdf",
        "sheet_name": "page_36_table_1",
        "table_name": "tbl_1_page_36_table_1",
        "dataset_label": "page_36.pdf",
        "column_names": ["item", "value"],
        "column_headers": [],
    }
    details = _card_record_details("What is the status for job number 440551485?", card)
    assert "36" not in details["meta_hits"]
    assert "36" not in details["col_hits"]
