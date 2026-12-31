from __future__ import annotations

import json
from pathlib import Path

from backend.ingestion.service import ingest_file, purge_file
from backend.storage.duckdb_store import get_duckdb_connection
from backend.storage.lancedb_store import connect_lancedb
from backend.storage.sqlite_store import get_connection


def _make_xlsx(path: Path) -> None:
    from openpyxl import Workbook

    wb = Workbook()
    ws1 = wb.active
    ws1.title = "Summary"
    ws1.append(["Category", "Amount"])
    ws1.append(["Rent", 1200])
    ws1.append(["Utilities", 300])
    ws2 = wb.create_sheet("Details")
    ws2.append(["Date", "Vendor", "Total"])
    ws2.append(["2026-01-02", "Acme", 100.50])
    ws2.append(["2026-01-03", "Beta", 200.00])
    wb.save(path)


def _make_png(path: Path) -> None:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (300, 100), color="white")
    d = ImageDraw.Draw(img)
    d.text((10, 40), "Receipt TOTAL 42.00", fill="black")
    img.save(path)


def _make_eml(path: Path) -> None:
    content = """From: alice@example.com
To: bob@example.com
Subject: Invoice 123
MIME-Version: 1.0
Content-Type: text/plain

Please see attached invoice 123 for Acme Corp.
"""
    path.write_text(content, encoding="utf-8")


def test_ingest_and_purge_across_stores(tmp_path: Path):
    root = tmp_path / "watched"
    root.mkdir()
    md = root / "note.md"
    md.write_text("# Contract\nThis agreement is between Acme Corp and Bob.\nInvoice INV-1001 due 2026-02-01.", encoding="utf-8")
    xlsx = root / "ledger.xlsx"
    _make_xlsx(xlsx)
    nested = root / "record.json"
    nested.write_text(json.dumps({"Patient": {"Name": "Jane", "Medication": [{"dosage": "50mg"}]}}), encoding="utf-8")
    jsonl = root / "rows.jsonl"
    jsonl.write_text('{"name":"A","amount":10}\n{"name":"B","amount":20}\n', encoding="utf-8")
    png = root / "receipt.png"
    _make_png(png)
    eml = root / "mail.eml"
    _make_eml(eml)

    import zipfile
    zpath = root / "bundle.zip"
    with zipfile.ZipFile(zpath, 'w') as z:
        z.writestr("inside.md", "# Inside\nCase CASE-77 mentioned.")

    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    lance_dir = tmp_path / "lancedb"

    from backend.storage.sqlite_store import init_sqlite
    from backend.storage.duckdb_store import init_duckdb
    from backend.storage.lancedb_store import init_lancedb
    init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    init_lancedb(lance_dir)

    for p in [md, xlsx, nested, jsonl, png, eml, zpath]:
        res = ingest_file(p, sqlite_path=sqlite_path, lancedb_dir=lance_dir, duckdb_path=duck_path, watched_roots=[str(root)])
        assert res["status"] in {"indexed", "warning"}

    conn = get_connection(sqlite_path)
    try:
        n = conn.execute("SELECT COUNT(*) FROM file_inventory").fetchone()[0]
        assert n >= 7
        file_row = conn.execute("SELECT file_id FROM file_inventory WHERE path = ?", (str(md.resolve()),)).fetchone()
        assert file_row is not None
        file_id = int(file_row[0])
        ent_n = conn.execute("SELECT COUNT(*) FROM entity_links WHERE source_file_id = ?", (file_id,)).fetchone()[0]
        assert ent_n >= 1
    finally:
        conn.close()

    dconn = get_duckdb_connection(duck_path)
    try:
        tables = [r[0] for r in dconn.execute("SHOW TABLES").fetchall()]
        assert any(t.startswith("tbl_") for t in tables)
        trows = dconn.execute("SELECT COUNT(*) FROM tabular_files").fetchone()[0]
        assert trows >= 3
    finally:
        dconn.close()

    db = connect_lancedb(lance_dir)
    tbl = db.open_table("chunks")
    df = tbl.to_pandas()
    assert len(df) >= 5
    assert (df["file_path"].astype(str).str.lower().str.contains("note.md")).any()

    md.write_text("# Contract\nThis agreement is between Acme Corp and Bob.\nInvoice INV-1002 due 2026-03-01.", encoding="utf-8")
    res2 = ingest_file(md, sqlite_path=sqlite_path, lancedb_dir=lance_dir, duckdb_path=duck_path, watched_roots=[str(root)])
    assert res2["status"] in {"indexed", "warning"}
    df2 = db.open_table("chunks").to_pandas()
    md_chunks = df2[df2["file_path"].astype(str).str.lower().str.contains("note.md")]
    assert any("INV-1002" in t for t in md_chunks["text"].tolist())
    assert not any("INV-1001" in t for t in md_chunks["text"].tolist())

    del_res = purge_file(xlsx, sqlite_path=sqlite_path, lancedb_dir=lance_dir, duckdb_path=duck_path)
    assert del_res["status"] == "deleted"
    df3 = db.open_table("chunks").to_pandas()
    assert not (df3["file_path"].astype(str).str.lower().str.contains("ledger.xlsx")).any()
    dconn = get_duckdb_connection(duck_path)
    try:
        remaining = dconn.execute("SELECT COUNT(*) FROM tabular_files WHERE file_path = ?", (str(xlsx.resolve()),)).fetchone()[0]
        assert remaining == 0
    finally:
        dconn.close()
    conn = get_connection(sqlite_path)
    try:
        gone = conn.execute("SELECT COUNT(*) FROM file_inventory WHERE path = ?", (str(xlsx.resolve()),)).fetchone()[0]
        assert gone == 0
    finally:
        conn.close()


def test_document_parser_pdf_captures_page_and_bbox(tmp_path: Path):
    import json
    try:
        import pymupdf as fitz
    except Exception:
        import fitz
    from backend.ingestion.parsers.document_parser import DocumentParser

    pdf = tmp_path / "clause.pdf"
    doc = fitz.open()
    page = doc.new_page(width=300, height=200)
    page.insert_text((30, 60), "Clause 4: payment is due in 30 days from invoice receipt.", fontsize=10)
    doc.save(str(pdf))
    doc.close()
    res = DocumentParser().parse(str(pdf))
    assert res.blocks
    page_blocks = [b for b in res.blocks if "payment" in b.text]
    assert page_blocks and page_blocks[0].page_number == 1
    bboxes = json.loads(page_blocks[0].bbox_json)
    assert bboxes and bboxes[0]["page"] == 1 and bboxes[0]["r"] > 0

def test_windows_file_lock_retry(tmp_path: Path, monkeypatch):
    from backend.ingestion import service as ingestion_service

    p = tmp_path / "locked.txt"
    p.write_text("hello", encoding="utf-8")
    real_open = open
    calls = {"n": 0}

    def flaky_open(file, mode='r', *args, **kwargs):
        if str(file) == str(p) and 'rb' in mode:
            calls["n"] += 1
            if calls["n"] < 3:
                raise PermissionError("locked")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", flaky_open)
    ingestion_service.wait_for_file_readable(p, attempts=5, base_delay=0.01, max_delay=0.02)
    assert calls["n"] >= 3


def test_json_nested_parser_groups_many_keys_into_small_number_of_blocks():
    from backend.ingestion.parsers.json_parser import JsonParser
    from backend.ingestion.parsers.base import ParseResult

    data = {f"item_{i}": {"name": f"Item {i}", "value": i, "nested": {"flag": True}} for i in range(400)}
    blocks = JsonParser()._nested_json(data, "large").blocks
    assert len(blocks) < 40
    combined = "\n".join(block.text for block in blocks)
    assert "item_0" in combined and "item_399" in combined


def test_ingest_json_with_mixed_nested_structs_succeeds(tmp_path: Path):
    from backend.storage.duckdb_store import init_duckdb
    from backend.storage.lancedb_store import init_lancedb
    from backend.storage.sqlite_store import init_sqlite

    root = tmp_path / "watched"
    root.mkdir()
    payload = [
        {"name": "first", "value": {"valueString": "yes", "url": "http://example.test/a"}},
        {"name": "second", "value": {"valueCoding": {"system": "s", "code": "c", "display": "d"}, "url": "http://example.test/b"}},
    ]
    path = root / "fhir_like.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    lance_dir = tmp_path / "lancedb"
    init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    init_lancedb(lance_dir)

    res = ingest_file(path, sqlite_path=sqlite_path, lancedb_dir=lance_dir, duckdb_path=duck_path, watched_roots=[str(root)])
    assert res["status"] in {"indexed", "warning"}
    assert "Table data could not be stored" not in str(res.get("warning") or "")

    conn = get_duckdb_connection(duck_path)
    try:
        tables = [r[0] for r in conn.execute("SHOW TABLES").fetchall()]
        target = next(t for t in tables if t.startswith("tbl_"))
        rows = conn.execute(f'SELECT * FROM "{target}"').fetchall()
        assert len(rows) == 2
    finally:
        conn.close()


def test_init_lancedb_does_not_rebuild_existing_indexes(tmp_path: Path, monkeypatch):
    from backend.storage import lancedb_store

    lance_dir = tmp_path / "lance"
    lancedb_store.init_lancedb(lance_dir)

    def fail(*args, **kwargs):
        raise AssertionError("existing indexes should not be rebuilt on startup")

    monkeypatch.setattr(lancedb_store, "_ensure_fts_index", fail)
    monkeypatch.setattr(lancedb_store, "_create_indexes", fail)
    lancedb_store.init_lancedb(lance_dir)


def test_index_file_releases_sqlite_write_lock_during_parse(tmp_path: Path, monkeypatch):
    from backend.ingestion import service as ingestion_service
    from backend.ingestion.parsers.base import ParseBlock, ParseResult
    from backend.storage.duckdb_store import init_duckdb
    from backend.storage.lancedb_store import init_lancedb
    from backend.storage.sqlite_store import init_sqlite, set_setting

    root = tmp_path / "watched"
    root.mkdir()
    path = root / "note.md"
    path.write_text("# Note\ncontent", encoding="utf-8")
    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    lance_dir = tmp_path / "lancedb"
    init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    init_lancedb(lance_dir)

    written = {"ok": False}

    class FakeRegistry:
        def parse(self, parse_path, virtual_path=None):
            other = get_connection(sqlite_path)
            try:
                other.execute("PRAGMA busy_timeout=150;")
                set_setting(other, "lock_probe", "ok")
                written["ok"] = True
            finally:
                other.close()
            return ParseResult(blocks=[ParseBlock(text="# Note\ncontent", section_header="Note")])

    monkeypatch.setattr(ingestion_service, "get_parser_registry", lambda *_: FakeRegistry())
    res = ingest_file(path, sqlite_path=sqlite_path, lancedb_dir=lance_dir, duckdb_path=duck_path, watched_roots=[str(root)])
    assert res["status"] == "indexed"
    assert written["ok"] is True


def test_healthy_check_drops_stale_chunks_without_complex_filter(tmp_path: Path, monkeypatch):
    from backend.ingestion.indexer import ChunkDraft, upsert_chunks_to_lancedb
    from backend.storage import lancedb_store
    from backend.storage.lancedb_store import open_chunks_table

    lance_dir = tmp_path / "lance"
    lancedb_store.init_lancedb(lance_dir)
    drafts = [
        ChunkDraft("keep-1", 1, "C:/docs/a.md", "docs", "md", 1, "[]", "", "", "[]", "keep", [0.0] * 1024),
        ChunkDraft("stale-2", 2, "C:/docs/b.md", "docs", "md", 1, "[]", "", "", "[]", "stale", [0.0] * 1024),
    ]
    upsert_chunks_to_lancedb(drafts, lance_dir)
    monkeypatch.setattr(lancedb_store, "_valid_inventory_ids", lambda: {1})

    assert lancedb_store.ensure_chunks_table_healthy(lance_dir) is True
    remaining = open_chunks_table(lance_dir).to_lance().to_table(columns=["chunk_id"]).column("chunk_id").to_pylist()
    assert remaining == ["keep-1"]


def test_chunk_batcher_flushes_deletes_and_adds_in_one_batch(tmp_path: Path):
    from backend.ingestion.indexer import ChunkDraft, ChunkWriteBatcher, upsert_chunks_to_lancedb
    from backend.storage.lancedb_store import init_lancedb

    lance_dir = tmp_path / "lance"
    init_lancedb(lance_dir)
    old = ChunkDraft("old-1", 1, "C:/docs/a.md", "docs", "md", 1, "[]", "", "", "[]", "old text", [0.0] * 1024)
    keep = ChunkDraft("keep-2", 2, "C:/docs/b.md", "docs", "md", 1, "[]", "", "", "[]", "keep text", [0.0] * 1024)
    upsert_chunks_to_lancedb([old, keep], lance_dir)

    batcher = ChunkWriteBatcher(lance_dir)
    batcher.stage_delete(1)
    new_draft = ChunkDraft("new-1", 1, "C:/docs/a.md", "docs", "md", 1, "[]", "", "", "[]", "new text", [0.0] * 1024)
    batcher.stage_drafts([new_draft])
    result = batcher.flush()
    assert result == {"deleted": 1, "added": 1}

    table = __import__("backend.storage.lancedb_store", fromlist=["open_chunks_table"]).open_chunks_table(lance_dir)
    ids = sorted(row["chunk_id"] for row in table.to_pandas().to_dict(orient="records"))
    assert ids == ["keep-2", "new-1"]


def test_transcript_chunking_preserves_turns_and_topic_header():
    from backend.ingestion.indexer import split_transcript_blocks

    text = (
        "Meeting transcript (test #0)\n"
        "Topics: Efficacy of the law\n\n"
        "Lynne Neagle AM: Good afternoon everyone. Welcome to the session.\n"
        "Barry Hughes: The law should reflect contemporary society and be evolutionary.\n"
        "Sian Gwenllian AM: Does the legal framework make things clearer?\n"
        "Barry Hughes: It will make some things clearer, but there are shades of grey.\n"
        "Lynne Neagle AM: Let us move to the next topic.\n"
    )
    chunks = split_transcript_blocks(text, max_tokens=40, overlap_turns=1)
    assert len(chunks) >= 2
    assert all("Topics: Efficacy of the law" in chunk for chunk in chunks)
    assert any("Barry Hughes:" in chunk for chunk in chunks)
    assert any("Sian Gwenllian AM:" in chunk for chunk in chunks)


def test_transcript_chunking_ignores_plain_field_forms():
    from backend.ingestion.indexer import split_transcript_blocks

    text = "Name: Jane Doe\nDate: 2024-01-02\nAddress: 1 Main St\nPhone: 555-0100\n"
    assert split_transcript_blocks(text) == []
