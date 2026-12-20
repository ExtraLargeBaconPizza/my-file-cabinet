from __future__ import annotations

from pathlib import Path

from backend.api import files as files_api


def test_text_preview_clamps_page_and_includes_chunk(monkeypatch, tmp_path: Path):
    note = tmp_path / "notes.txt"
    note.write_text("\n".join(f"line {i}" for i in range(120)), encoding="utf-8")
    monkeypatch.setattr(files_api, "_lookup_file", lambda file_id, path: {"file_id": file_id, "path": str(note)})
    monkeypatch.setattr(
        files_api,
        "_lookup_chunk",
        lambda chunk_id: {
            "chunk_id": chunk_id,
            "chunk_text": "matched evidence text",
            "snippet": "matched evidence",
            "page_number": 0,
            "section_header": "",
            "bbox_json": "[]",
        },
    )

    preview = files_api.preview_file(file_id=1, path=None, page=99, limit=50, chunk_id="1:2:abc")

    assert preview["kind"] == "text"
    assert preview["page"] == 3
    assert preview["total_pages"] == 3
    assert len(preview["lines"]) == 20
    assert preview["lines"][0] == "line 100"
    assert preview["chunk_text"] == "matched evidence text"


def test_file_inventory_lists_searches_and_filters(tmp_path: Path, monkeypatch):
    from backend.storage import sqlite_store

    db = tmp_path / "state.db"
    sqlite_store.init_sqlite(db)
    conn = sqlite_store.get_connection(db)
    try:
        folder = sqlite_store.add_watched_folder(conn, "C:/docs")
        sqlite_store.upsert_file_inventory(
            conn,
            path="C:/docs/contract.pdf",
            sha256="a" * 64,
            file_type="pdf",
            modified_at="2024-01-01T00:00:00+00:00",
            ingestion_status="indexed",
            folder_id=int(folder["id"]),
            chunk_count=4,
        )
        sqlite_store.upsert_file_inventory(
            conn,
            path="C:/docs/invoice.csv",
            sha256="b" * 64,
            file_type="csv",
            modified_at="2024-01-02T00:00:00+00:00",
            ingestion_status="warning",
            error_message="partial rows",
            folder_id=int(folder["id"]),
            chunk_count=1,
        )
    finally:
        conn.close()
    monkeypatch.setattr(files_api, "get_connection", lambda: sqlite_store.get_connection(db))

    all_files = files_api.inventory_files(query=None, folder_id=None, status=None, limit=50, offset=0)
    assert all_files["total"] == 2
    assert [item["file_name"] for item in all_files["files"]] == ["contract.pdf", "invoice.csv"]
    assert all_files["files"][0]["folder_path"] == "C:/docs"

    filtered = files_api.inventory_files(query="invoice", folder_id=None, status=None, limit=50, offset=0)
    assert filtered["total"] == 1
    assert filtered["files"][0]["path"] == "C:/docs/invoice.csv"

    warnings = files_api.inventory_files(query=None, folder_id=None, status="warning", limit=50, offset=0)
    assert warnings["total"] == 1
    assert warnings["files"][0]["file_name"] == "invoice.csv"
