from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Iterator


DOCUMENT_EXTENSIONS = {
    ".pdf", ".docx", ".doc", ".txt", ".rtf", ".odt", ".md", ".html", ".htm",
}
SPREADSHEET_EXTENSIONS = {
    ".xlsx", ".xls", ".csv", ".tsv", ".ods",
}
PRESENTATION_EXTENSIONS = {
    ".pptx", ".ppt", ".odp",
}
EMAIL_ARCHIVE_EXTENSIONS = {
    ".eml", ".msg", ".mbox",
}
IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".webp", ".bmp",
}
JSON_EXTENSIONS = {".json", ".jsonl", ".ndjson", ".geojson"}

ALLOWED_EXTENSIONS = (
    DOCUMENT_EXTENSIONS
    | SPREADSHEET_EXTENSIONS
    | PRESENTATION_EXTENSIONS
    | EMAIL_ARCHIVE_EXTENSIONS
    | IMAGE_EXTENSIONS
    | JSON_EXTENSIONS
)

# Programming source code, developer config, and executable/binary artifacts.
DENIED_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".rs", ".go", ".c", ".cpp", ".h",
    ".cs", ".java", ".rb", ".php", ".sh", ".bat", ".ps1", ".sql", ".yaml",
    ".yml", ".toml", ".lock",
    ".exe", ".dll", ".so", ".dylib", ".class", ".pyc",
    ".tmp", ".temp",
}

IGNORED_DIRS = {
    "node_modules", ".git", ".github", ".venv", "venv", "__pycache__",
    "dist", "build", "target", "bin", "obj", ".idea", ".vscode",
    "appdata", "temp", "cache",
}

IGNORE_NAMES = {"thumbs.db", "desktop.ini", "ehthumbs.db", "ehthumbs_vista.db"}
IGNORE_PREFIXES = ("~$",)

# Developer/config JSON (and lockfiles) should never be treated as business data.
DISALLOWED_JSON_NAMES = {
    "package.json",
    "package-lock.json",
    "config.json",
    "tsconfig.json",
    "jsconfig.json",
    "settings.json",
    "appsettings.json",
    "local.settings.json",
    "composer.json",
    "angular.json",
    "manifest.json",
    "bower.json",
    "renovate.json",
    "biome.json",
    "deno.json",
    "nx.json",
    "turbo.json",
    "eslintrc.json",
    "prettierrc.json",
    "launch.json",
    "tasks.json",
    "devcontainer.json",
    "components.json",
    "remote-settings.json",
    "global-settings.json",
}

DISALLOWED_JSON_PREFIXES = (
    "tsconfig.",
    "jsconfig.",
    "eslint.",
    "prettier.",
    "stylelint.",
    "babel.",
    "webpack.",
    "vite.",
    "rollup.",
    "postcss.",
    "tailwind.",
    "jest.",
    "vitest.",
    "playwright.",
    "cypress.",
    "astro.",
    "next.",
    "nuxt.",
    "svelte.",
    "tsup.",
    "turbo.",
    "lerna.",
    "nx.",
)


def _temp_root() -> Path:
    try:
        return Path(tempfile.gettempdir()).resolve()
    except Exception:
        return Path(tempfile.gettempdir())


def _path_parts_for_ignore(path: str | Path) -> tuple[str, ...]:
    p = Path(path)
    if not p.is_absolute():
        return tuple(part for part in p.parts if part not in ("", ".", ".."))
    try:
        resolved = Path(os.path.abspath(str(p)))
    except Exception:
        resolved = p.absolute()
    try:
        resolved = resolved.relative_to(_temp_root())
    except ValueError:
        pass
    parts: list[str] = []
    for part in resolved.parts:
        if part in ("", ".", ".."):
            continue
        # Skip drive/root anchors such as "C:\\" on Windows or "/" on POSIX.
        if part.endswith(":") or part in ("\\", "/") or part.startswith("\\\\"):
            continue
        parts.append(part)
    return tuple(parts)


def is_ignored_directory(path: str | Path) -> bool:
    name = Path(path).name
    if not name or name in (".", ".."):
        return False
    if name.startswith("."):
        return True
    return name.lower() in IGNORED_DIRS


# Common alias names for callers/tests.
is_ignored_dir = is_ignored_directory


def is_system_artifact(path: str | Path) -> bool:
    p = Path(path)
    name = p.name
    low = name.lower()
    if low in IGNORE_NAMES:
        return True
    if name.startswith(IGNORE_PREFIXES):
        return True
    if p.suffix.lower() in (".tmp", ".temp"):
        return True
    return False


def _is_disallowed_json(name: str) -> bool:
    low = name.lower()
    if low in DISALLOWED_JSON_NAMES:
        return True
    if low.endswith("-lock.json") or low.endswith(".lock.json") or low == "lock.json":
        return True
    if low.endswith("-lock.jsonl") or low.endswith(".lock.jsonl"):
        return True
    if any(low.startswith(prefix) for prefix in DISALLOWED_JSON_PREFIXES):
        return True
    if low.startswith("."):
        return True
    return False


def is_ignored_file(path: str | Path) -> bool:
    p = Path(path)
    parts = _path_parts_for_ignore(p)
    for part in parts[:-1]:
        if is_ignored_directory(part):
            return True
    if p.name.startswith("."):
        return True
    if is_system_artifact(p):
        return True
    if p.suffix.lower() in DENIED_EXTENSIONS:
        return True
    if p.suffix.lower() in JSON_EXTENSIONS and _is_disallowed_json(p.name):
        return True
    return False


# Backwards-compatible name used by ingestion helpers.
is_ignored_path = is_ignored_file


def is_allowed_file(path: str | Path) -> bool:
    p = Path(path)
    if not p.name:
        return False
    if is_ignored_file(p):
        return False
    ext = p.suffix.lower()
    if ext in JSON_EXTENSIONS:
        return not _is_disallowed_json(p.name)
    if ext in DENIED_EXTENSIONS:
        return False
    return ext in ALLOWED_EXTENSIONS


is_allowed_path = is_allowed_file


def iter_allowed_files(root: str | Path, *, on_progress=None, on_error=None) -> Iterator[Path]:
    """Yield allowed files under root, pruning ignored directories before descent."""
    from backend.ingestion.utils import is_cloud_only_placeholder

    root_path = Path(root)
    try:
        if not root_path.exists() or not root_path.is_dir():
            return
    except Exception:
        return
    stack: list[Path] = [root_path]
    discovered = 0
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                items = list(entries)
        except Exception as e:
            if on_error is not None:
                try:
                    on_error(current, e)
                except Exception:
                    pass
            continue
        subdirs: list[Path] = []
        for entry in items:
            try:
                if entry.is_dir(follow_symlinks=False):
                    if not is_ignored_directory(entry.name):
                        subdirs.append(Path(entry.path))
                    continue
                if not entry.is_file(follow_symlinks=False):
                    continue
                candidate = Path(entry.path)
                if not is_allowed_file(candidate):
                    continue
                if is_cloud_only_placeholder(candidate):
                    continue
                discovered += 1
                if on_progress is not None and (discovered == 1 or discovered % 250 == 0):
                    try:
                        on_progress(discovered)
                    except Exception:
                        pass
                yield candidate
            except Exception:
                continue
        for subdir in reversed(subdirs):
            stack.append(subdir)
