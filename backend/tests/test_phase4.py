from __future__ import annotations

from pathlib import Path

from backend.storage import sqlite_store


def test_indexing_mode_persists_and_env_overrides(tmp_path: Path, monkeypatch):
    from backend.hardware import probe as probe_module
    from backend.ingestion import modes

    monkeypatch.delenv("BRIEFCASE_INDEXING_MODE", raising=False)
    monkeypatch.setattr(probe_module, "cached_model_selection", lambda: {"tier": "tier2", "embedding_backend": "llama"})
    db = tmp_path / "state.db"
    sqlite_store.init_sqlite(db)
    monkeypatch.setattr(modes, "get_connection", lambda: sqlite_store.get_connection(db))
    modes.reset_indexing_mode_cache()
    try:
        assert modes.get_indexing_mode() == "balanced"
        assert modes.mode_embedding_backend() == "llama"
        assert modes.set_indexing_mode("quality") == "quality"
        assert modes.mode_embedding_backend() == "llama"
        assert modes.mode_allows_vlm() is True
        modes.reset_indexing_mode_cache()
        assert modes.get_indexing_mode() == "quality"
        assert modes.set_indexing_mode("fast") == "fast"
        assert modes.mode_embedding_backend() == "hash"
        assert modes.mode_allows_vlm() is False
        monkeypatch.setenv("BRIEFCASE_INDEXING_MODE", "quality")
        assert modes.get_indexing_mode() == "quality"
    finally:
        modes.reset_indexing_mode_cache()


def test_iter_allowed_files_skips_cloud_placeholders_and_reports_scan_errors(tmp_path: Path, monkeypatch):
    from backend.ingestion import filters

    root = tmp_path / "docs"
    root.mkdir()
    (root / "local.md").write_text("local", encoding="utf-8")
    (root / "cloud.pdf").write_text("cloud placeholder", encoding="utf-8")
    blocked = root / "blocked"
    blocked.mkdir()
    (blocked / "hidden.md").write_text("hidden", encoding="utf-8")

    monkeypatch.setattr(
        "backend.ingestion.utils.is_cloud_only_placeholder",
        lambda path: Path(path).name == "cloud.pdf",
    )
    real_scandir = filters.os.scandir

    def fake_scandir(path):
        if Path(path) == blocked:
            raise PermissionError("access denied")
        return real_scandir(path)

    monkeypatch.setattr(filters.os, "scandir", fake_scandir)
    errors: list[tuple[str, str]] = []
    found = list(filters.iter_allowed_files(root, on_error=lambda path, err: errors.append((str(path), str(err)))))
    assert [p.name for p in found] == ["local.md"]
    assert errors and errors[0][0].endswith("blocked")
