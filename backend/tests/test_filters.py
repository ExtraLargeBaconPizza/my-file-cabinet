from __future__ import annotations

from pathlib import Path

from backend.ingestion.filters import (
    is_allowed_file,
    is_ignored_directory,
    is_ignored_file,
    iter_allowed_files,
)
from backend.ingestion.watcher import count_folder_files


def test_allowed_business_files_return_true(tmp_path: Path):
    for name in ("agreement.pdf", "Q3_ledger.xlsx", "scan.png", "notes.docx", "contract.md", "policy.pptx", "mail.eml", "record.json", "rows.jsonl"):
        assert is_allowed_file(tmp_path / name) is True, name


def test_programming_and_config_files_return_false(tmp_path: Path):
    for name in (
        "main.py",
        "app.tsx",
        "Cargo.toml",
        "package.json",
        "package-lock.json",
        "tsconfig.json",
        "settings.json",
        "server.go",
        "index.js",
        "main.rs",
        "styles.css",
        "script.ps1",
        "query.sql",
        "config.yaml",
        "lock.lock",
        "library.dll",
        "program.exe",
    ):
        assert is_allowed_file(tmp_path / name) is False, name


def test_ignored_directories_and_hidden_files_are_rejected(tmp_path: Path):
    assert is_allowed_file(tmp_path / "project" / "node_modules" / "pkg" / "readme.md") is False
    assert is_allowed_file(tmp_path / "project" / ".git" / "notes.txt") is False
    assert is_allowed_file(tmp_path / "project" / ".github" / "workflows" / "readme.md") is False
    assert is_allowed_file(tmp_path / "project" / "__pycache__" / "mod.txt") is False
    assert is_allowed_file(tmp_path / "project" / "dist" / "manual.pdf") is False
    assert is_allowed_file(tmp_path / "project" / ".hidden.pdf") is False
    assert is_allowed_file(tmp_path / "project" / ".env") is False
    assert is_ignored_directory("node_modules") is True
    assert is_ignored_directory(".git") is True
    assert is_ignored_directory("documents") is False


def test_temporary_office_and_system_files_are_ignored(tmp_path: Path):
    for name in ("~$report.docx", "~$ledger.xlsx", "Thumbs.db", "desktop.ini", "draft.tmp", "cache.temp"):
        assert is_allowed_file(tmp_path / name) is False, name
        assert is_ignored_file(tmp_path / name) is True, name


def test_walk_and_count_prune_ignored_directories(tmp_path: Path):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "agreement.pdf").write_text("pdf", encoding="utf-8")
    (root / "Q3_ledger.xlsx").write_text("xlsx", encoding="utf-8")
    (root / "main.py").write_text("print('x')", encoding="utf-8")
    (root / "package.json").write_text("{}", encoding="utf-8")
    (root / "~$report.docx").write_text("lock", encoding="utf-8")
    nm = root / "node_modules" / "pkg"
    nm.mkdir(parents=True)
    (nm / "README.md").write_text("# hidden", encoding="utf-8")
    (nm / "data.json").write_text("{}", encoding="utf-8")
    git = root / ".git"
    git.mkdir()
    (git / "notes.txt").write_text("git internals", encoding="utf-8")

    found = {p.name for p in iter_allowed_files(root)}
    assert found == {"agreement.pdf", "Q3_ledger.xlsx"}
    assert count_folder_files(root) == 2


def test_iter_allowed_files_reports_discovery_progress(tmp_path: Path):
    root = tmp_path / "docs"
    root.mkdir()
    for i in range(4):
        (root / f"doc_{i}.md").write_text("x", encoding="utf-8")
    seen: list[int] = []
    found = list(iter_allowed_files(root, on_progress=seen.append))
    assert len(found) == 4
    assert seen and seen[0] == 1
    assert seen == sorted(seen)
