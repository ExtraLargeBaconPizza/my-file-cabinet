from __future__ import annotations

import asyncio
from pathlib import Path

from backend.ingestion.indexer import LocalEmbedder
from backend.ingestion.service import ingest_file
from backend.rag.prompts import get_domain_preset
from backend.rag.retriever import HybridRetriever
from backend.rag.service import RAGService
from backend.rag.tabular_planner import select_tabular_schema_cards
from backend.storage.duckdb_store import init_duckdb
from backend.storage.lancedb_store import init_lancedb
from backend.storage.sqlite_store import init_sqlite


def _setup(tmp_path: Path):
    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    lance_dir = tmp_path / "lancedb"
    init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    init_lancedb(lance_dir)
    return sqlite_path, duck_path, lance_dir


def _ingest_pair(tmp_path: Path, sqlite_path: Path, duck_path: Path, lance_dir: Path, embedder: LocalEmbedder):
    dataset_a = tmp_path / "clinic_a"
    dataset_b = tmp_path / "clinic_b"
    dataset_a.mkdir()
    dataset_b.mkdir()
    for root, first_name, note_text in (
        (dataset_a, "Adelaide981", "Patient Adelaide981 Blick895 encounter summary with 550 encounters."),
        (dataset_b, "Domingo513", "Patient Domingo513 Hayes766 encounter summary with 12 encounters."),
    ):
        (root / "patients.csv").write_text(f"Id,First,Last\np1,{first_name},Blick895\n", encoding="utf-8")
        (root / "encounters.csv").write_text(
            "Id,Patient,Class\ne1,p1,ambulatory\ne2,p1,emergency\n", encoding="utf-8"
        )
        fhir_dir = root / "fhir"
        fhir_dir.mkdir()
        (fhir_dir / "summary.md").write_text(note_text, encoding="utf-8")
        for path in (root / "patients.csv", root / "encounters.csv", fhir_dir / "summary.md"):
            res = ingest_file(
                path,
                sqlite_path=sqlite_path,
                duckdb_path=duck_path,
                lancedb_dir=lance_dir,
                watched_roots=[str(root)],
                embedder=embedder,
            )
            assert res["status"] in {"indexed", "warning"}, res
    return dataset_a, dataset_b


def test_select_tabular_schema_cards_scopes_to_one_dataset_without_filler(tmp_path: Path):
    sqlite_path, duck_path, lance_dir = _setup(tmp_path)
    embedder = LocalEmbedder()
    dataset_a, dataset_b = _ingest_pair(tmp_path, sqlite_path, duck_path, lance_dir, embedder)

    all_cards = select_tabular_schema_cards(
        "How many patients are recorded in patients.csv?",
        duckdb_path=duck_path,
    )
    assert all_cards
    assert len({c["dataset_root"] for c in all_cards}) == 1

    from backend.storage.tabular_catalog import dataset_id_for_root

    chosen_id = dataset_id_for_root(str(dataset_a.resolve()))
    scoped = select_tabular_schema_cards(
        "How many patients are recorded in patients.csv?",
        duckdb_path=duck_path,
        dataset_id=chosen_id,
    )
    assert scoped
    assert {c["dataset_id"] for c in scoped} == {chosen_id}
    assert {Path(c["dataset_root"]).name for c in scoped} == {dataset_a.name}

    # A folder filter restricts candidates before scoring.
    filtered = select_tabular_schema_cards(
        "How many patients are recorded in patients.csv?",
        duckdb_path=duck_path,
        filters={"folder": dataset_b.name},
    )
    assert filtered
    assert {Path(c["dataset_root"]).name for c in filtered} == {dataset_b.name}


def test_resolve_tabular_selection_uses_entity_evidence(tmp_path: Path):
    sqlite_path, duck_path, lance_dir = _setup(tmp_path)
    embedder = LocalEmbedder()
    dataset_a, _dataset_b = _ingest_pair(tmp_path, sqlite_path, duck_path, lance_dir, embedder)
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
    cards, root = asyncio.run(svc._resolve_tabular_selection(
        "For patient Adelaide981 Blick895, how many clinical encounters are recorded?",
        get_domain_preset("general_business"),
        {},
    ))
    assert cards
    assert Path(root).name == dataset_a.name
    assert {Path(c["dataset_root"]).name for c in cards} == {dataset_a.name}


def test_resolve_tabular_selection_auto_picks_ambiguous_datasets(tmp_path: Path):
    sqlite_path, duck_path, lance_dir = _setup(tmp_path)
    embedder = LocalEmbedder()
    dataset_a, dataset_b = _ingest_pair(tmp_path, sqlite_path, duck_path, lance_dir, embedder)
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
    cards, root = asyncio.run(svc._resolve_tabular_selection(
        "How many encounters are recorded?",
        get_domain_preset("general_business"),
        {},
    ))
    assert cards
    assert root is not None
    assert {Path(c["dataset_root"]).name for c in cards} <= {dataset_a.name, dataset_b.name}
    assert len({c["dataset_id"] for c in cards}) == 1


def test_trim_card_columns_keeps_core_and_relevant_columns():
    from backend.rag.tabular_planner import _trim_card_columns

    card = {
        "table_name": "tbl_1_patients",
        "column_names": [
            "id", "first", "last", "city", "state", "birthdate", "deathdate", "gender",
            "address", "zip", "lat", "lon", "passport", "drivers", "prefix", "suffix", "notes",
        ],
        "column_headers": [
            "ID", "First", "Last", "City", "State", "Birthdate", "Deathdate", "Gender",
            "Address", "Zip", "Lat", "Lon", "Passport", "Drivers", "Prefix", "Suffix", "Notes",
        ],
        "column_types": {name: "VARCHAR" for name in [
            "id", "first", "last", "city", "state", "birthdate", "deathdate", "gender",
            "address", "zip", "lat", "lon", "passport", "drivers", "prefix", "suffix", "notes",
        ]},
        "profiles": {},
        "sample_rows": ['{"id": "p1", "city": "Boston", "notes": "noise", "passport": "X"}'],
    }
    trimmed = _trim_card_columns("Which city has the most patients?", card, max_columns=12)
    assert len(trimmed["column_names"]) <= 12
    assert "id" in trimmed["column_names"]
    assert "city" in trimmed["column_names"]
    assert "passport" not in trimmed["column_names"]
    assert "Noise" not in trimmed["sample_rows"][0]
    assert "notes" not in trimmed["sample_rows"][0]
