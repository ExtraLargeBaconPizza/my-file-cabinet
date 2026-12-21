from __future__ import annotations

import asyncio
import json
from pathlib import Path

from backend.ingestion.indexer import LocalEmbedder
from backend.ingestion.service import ingest_file
from backend.rag.prompts import get_domain_preset
from backend.rag.service import RAGService, list_indexed_table_cards
from backend.storage.duckdb_store import init_duckdb
from backend.storage.lancedb_store import init_lancedb
from backend.storage.sqlite_store import init_sqlite
from backend.storage.tabular_catalog import (
    collection_label_for_root,
    collection_label_tokens,
    collection_schema_fingerprint,
    duplicate_collection_map,
)


def _parse_sse(chunks: list[str]) -> list[tuple[str, dict]]:
    events = []
    for chunk in chunks:
        event = "message"
        data = ""
        for line in chunk.strip().splitlines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data += line.split(":", 1)[1].strip()
        events.append((event, json.loads(data) if data else {}))
    return events


def _seed_overlapping_collections(tmp_path: Path):
    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    lance_dir = tmp_path / "lancedb"
    init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    init_lancedb(lance_dir)
    embedder = LocalEmbedder()
    for label, rows in (
        ("clinic_records", "p1,Alice,Smith\np2,Bob,Jones\n"),
        ("health_records", "p3,Carol,White\n"),
    ):
        docs = tmp_path / label / "docs"
        docs.mkdir(parents=True)
        csv_path = docs / "patients.csv"
        csv_path.write_text("Id,First,Last\n" + rows, encoding="utf-8")
        res = ingest_file(
            csv_path,
            sqlite_path=sqlite_path,
            duckdb_path=duck_path,
            lancedb_dir=lance_dir,
            watched_roots=[str(docs)],
            embedder=embedder,
        )
        assert res["status"] in {"indexed", "warning"}, res
    svc = RAGService(
        llm=type("_Disabled", (), {"enabled": False})(),
        sqlite_path=sqlite_path,
        duckdb_path=duck_path,
        lancedb_dir=lance_dir,
    )

    class FakeCtx:
        session_id = 1
        summary_updated = False
        overflow_reduced = False
        messages: list = []

    async def fake_build(**kwargs):
        return FakeCtx()

    svc.context_manager.build_prompt_messages = fake_build
    svc.context_manager.persist_turn = lambda **kwargs: None
    return svc, duck_path


def test_collection_labels_avoid_generic_docs_folder_and_detect_duplicate_schema(tmp_path: Path):
    svc, duck_path = _seed_overlapping_collections(tmp_path)
    cards = list_indexed_table_cards(duckdb_path=duck_path, include_samples=False)
    labels = {c["dataset_label"] for c in cards}
    assert labels == {"clinic_records", "health_records"}
    assert collection_label_for_root(tmp_path / "accounting_finance" / "docs") == "accounting_finance"
    assert collection_label_tokens("clinic_records") == {"clinic"}

    groups = {}
    for card in cards:
        groups.setdefault(card["dataset_id"], []).append(card)
    fps = {collection_schema_fingerprint(group) for group in groups.values()}
    assert len(fps) == 1
    dup_map = duplicate_collection_map(groups)
    assert len(dup_map) == 1
    dup_ds, (canonical_ds, canonical_label) = next(iter(dup_map.items()))
    assert canonical_ds != dup_ds
    assert canonical_label in labels


def test_ambiguous_tabular_question_emits_clarification_without_sql(tmp_path: Path):
    svc, _duck_path = _seed_overlapping_collections(tmp_path)
    preset = get_domain_preset("general_business")

    async def run():
        return [
            ev async for ev in svc._stream_tabular(
                "How many patients are there?",
                preset,
                {},
                session_id=None,
            )
        ]

    events = _parse_sse(asyncio.run(run()))
    names = [name for name, _ in events]
    assert "clarification" in names
    assert "sql" not in names
    clarification = next(data for name, data in events if name == "clarification")
    assert clarification["question"] == "How many patients are there?"
    labels = {c["label"] for c in clarification["candidates"]}
    assert labels == {"clinic_records", "health_records"}
    assert all("same schema as" in c["description"] for c in clarification["candidates"])
    done = next(data for name, data in events if name == "done")
    assert done["clarification"] is True
    assert done["refused"] is False


def test_explicit_collection_mention_and_session_scope_choose_one_collection(tmp_path: Path):
    svc, _duck_path = _seed_overlapping_collections(tmp_path)
    preset = get_domain_preset("general_business")

    explicit = asyncio.run(svc._resolve_tabular_scope(
        "How many patients are in clinic records?",
        preset,
        {},
    ))
    assert explicit["ambiguous"] is False
    assert explicit["cards"]
    assert {c["dataset_label"] for c in explicit["cards"]} == {"clinic_records"}

    # Even without a label mention, a previously chosen collection wins on a
    # follow-up tie instead of asking again.
    chosen_ds = explicit["cards"][0]["dataset_id"]
    followup = asyncio.run(svc._resolve_tabular_scope(
        "How many patients are there?",
        preset,
        {"_session_dataset_id": chosen_ds},
    ))
    assert followup["ambiguous"] is False
    assert {c["dataset_id"] for c in followup["cards"]} == {chosen_ds}

    async def run_with_filter():
        return [
            ev async for ev in svc._stream_tabular(
                "How many patients are there?",
                preset,
                {"dataset_id": chosen_ds},
                session_id=None,
            )
        ]

    events = _parse_sse(asyncio.run(run_with_filter()))
    names = [name for name, _ in events]
    assert "sql" in names
    scope = next(data for name, data in events if name == "scope")
    assert scope["dataset_id"] == chosen_ds
    assert scope["dataset_label"] == "clinic_records"


def test_disambiguation_tokens_prefer_full_address_phrases_not_single_words():
    tokens = dict(RAGService._disambiguation_tokens(
        "On what date was the permit for job number 520368263 at 280 PARK HILL AVENUE issued?"
    ))
    assert "park hill avenue" in tokens
    assert "park" not in tokens
    assert "hill" not in tokens
    assert "avenue" not in tokens
    assert RAGService._phrase_present("280 park hill avenue, bronx", "park hill avenue")
    assert not RAGService._phrase_present("145 ward hill avenue", "park hill avenue")
