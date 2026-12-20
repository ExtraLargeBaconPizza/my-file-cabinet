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
