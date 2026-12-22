from __future__ import annotations

from pathlib import Path


DOCUMENT_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt", ".rtf", ".odt", ".md", ".html", ".htm", ".mht"}
SPREADSHEET_EXTENSIONS = {".xlsx", ".xls", ".ods", ".csv", ".tsv", ".parquet"}
PRESENTATION_EXTENSIONS = {".pptx", ".ppt", ".odp"}
EMAIL_EXTENSIONS = {".eml", ".msg", ".mbox", ".pst"}
ARCHIVE_EXTENSIONS = {".zip", ".7z", ".tar", ".gz", ".tgz", ".tar.gz"}
JSON_EXTENSIONS = {".json", ".jsonl", ".ndjson", ".geojson"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".webp", ".bmp"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".mp4"}
TEXT_EXTENSIONS = {".txt", ".md", ".rtf", ".log"}


def classify_file(path: str | Path) -> str:
    p = Path(path)
    lower_name = p.name.lower()
    suffix = ".tar.gz" if lower_name.endswith(".tar.gz") else p.suffix.lower()
    if suffix == ".pdf":
        return "pdf"
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in SPREADSHEET_EXTENSIONS:
        return "spreadsheet"
    if suffix in PRESENTATION_EXTENSIONS:
        return "presentation"
    if suffix in EMAIL_EXTENSIONS:
        return "email"
    if suffix in ARCHIVE_EXTENSIONS:
        return "archive"
    if suffix in JSON_EXTENSIONS:
        return "json"
    if suffix in AUDIO_EXTENSIONS:
        return "audio"
    if suffix in DOCUMENT_EXTENSIONS:
        return "text" if suffix in TEXT_EXTENSIONS else "document"
    try:
        with open(p, "rb") as fh:
            head = fh.read(16)
        if head.startswith(b"%PDF-"):
            return "pdf"
        if head.startswith(b"\x89PNG\r\n\x1a\n") or head.startswith(b"\xff\xd8\xff"):
            return "image"
    except Exception:
        pass
    return "unknown"
