from __future__ import annotations

import asyncio

from backend.rag.prompts import get_domain_preset
from backend.rag.service import RAGService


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

    monkeypatch.setattr(service_module, "list_indexed_table_cards", lambda **kwargs: [dict(c) for c in cards])
    monkeypatch.setattr(service_module, "find_schema_cards", lambda *args, **kwargs: [])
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

    monkeypatch.setattr(service_module, "list_indexed_table_cards", lambda **kwargs: [dict(c) for c in cards])
    monkeypatch.setattr(service_module, "find_schema_cards", lambda *args, **kwargs: [])
    svc = RAGService(llm=type("_Disabled", (), {"enabled": False})())
    svc.retriever = _EmptyRetriever()

    scope = asyncio.run(svc._resolve_tabular_scope(
        "How much was the average operating income from 2015 to 2019?",
        get_domain_preset("accounting_finance"),
        {},
    ))
    assert scope["cards"] == []
    assert scope["reason"] == "no_match"
