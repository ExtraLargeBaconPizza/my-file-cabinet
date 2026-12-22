from __future__ import annotations

from pathlib import Path

from backend.ingestion.formats import classify_file
from backend.ingestion.parsers.base import ParseBlock, ParseResult


def _write_png(path: Path) -> None:
    from PIL import Image

    Image.new("RGB", (40, 20), color="white").save(path)


def test_format_classifier_covers_business_extensions_and_magic(tmp_path: Path):
    assert classify_file("a.PDF") == "pdf"
    assert classify_file("scan.jpg") == "image"
    assert classify_file("ledger.xlsx") == "spreadsheet"
    assert classify_file("deck.pptx") == "presentation"
    assert classify_file("mail.eml") == "email"
    assert classify_file("backup.tar.gz") == "archive"
    assert classify_file("data.jsonl") == "json"
    assert classify_file("notes.md") == "text"
    assert classify_file("memo.docx") == "document"
    pdf = tmp_path / "renamed.bin"
    pdf.write_bytes(b"%PDF-1.7\n...")
    assert classify_file(pdf) == "pdf"
    png = tmp_path / "renamed.dat"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 16)
    assert classify_file(png) == "image"


def test_extraction_cache_roundtrip_and_version_invalidation(tmp_path: Path):
    from backend.ingestion.extraction_cache import get_cached_extraction, store_cached_extraction
    from backend.storage.sqlite_store import init_sqlite

    db = tmp_path / "state.db"
    init_sqlite(db)
    result = ParseResult(
        blocks=[ParseBlock(text="hello cache", page_number=2, section_header="H", metadata={"kind": "test"})],
        tables=[{"sheet_name": "S", "columns": ["a"], "row_count": 1}],
        warning="warn",
        metadata={"file_kind": "pdf"},
    )
    assert store_cached_extraction(
        "abc123", result, extractor_version="v1", ocr_version="ocr1", vlm_version="none", source_name="a.pdf", sqlite_path=db
    ) is True
    cached = get_cached_extraction(
        "abc123", extractor_version="v1", ocr_version="ocr1", vlm_version="none", source_name="a.pdf", sqlite_path=db
    )
    assert cached is not None
    assert cached.blocks[0].text == "hello cache"
    assert cached.blocks[0].page_number == 2
    assert cached.tables == result.tables
    assert cached.warning == "warn"
    assert cached.metadata["file_kind"] == "pdf"
    assert get_cached_extraction(
        "abc123", extractor_version="v2", ocr_version="ocr1", vlm_version="none", source_name="a.pdf", sqlite_path=db
    ) is None
    assert get_cached_extraction(
        "abc123", extractor_version="v1", ocr_version="ocr2", vlm_version="none", source_name="a.pdf", sqlite_path=db
    ) is None
    renamed = get_cached_extraction(
        "abc123", extractor_version="v1", ocr_version="ocr1", vlm_version="none", source_name="b.pdf", sqlite_path=db
    )
    assert renamed is not None
    assert renamed.blocks[0].text == "hello cache"


def test_image_parser_uses_ocr_and_vlm_fallback(tmp_path: Path, monkeypatch):
    from backend.ingestion import ocr as ocr_module
    from backend.ingestion.parsers.image_parser import ImageParser

    img = tmp_path / "receipt.png"
    _write_png(img)
    monkeypatch.setattr(ocr_module, "ocr_image", lambda source: ocr_module.OcrResult(text="", backend="tesseract"))
    parser = ImageParser(vlm_captioner=lambda path: "A receipt from Acme for $12")
    res = parser.parse(str(img))
    assert res.metadata["captioned"] is True
    text = "\n".join(block.text for block in res.blocks)
    assert "VLM Caption" in text and "Acme" in text
    assert res.warning is None


def test_image_parser_warns_when_no_ocr_or_captioner(tmp_path: Path, monkeypatch):
    from backend.ingestion import ocr as ocr_module
    from backend.ingestion.parsers.image_parser import ImageParser

    img = tmp_path / "photo.jpg"
    _write_png(img)
    monkeypatch.setattr(ocr_module, "ocr_image", lambda source: ocr_module.OcrResult(text="", backend="none", warning="OCR engine unavailable"))
    res = ImageParser(vlm_captioner=None).parse(str(img))
    assert res.warning and "OCR" in res.warning


def test_ocr_image_uses_cached_tesseract_backend(tmp_path: Path, monkeypatch):
    from backend.ingestion import ocr as ocr_module

    img = tmp_path / "text.png"
    _write_png(img)

    class FakePy:
        @staticmethod
        def image_to_string(image):
            return " INVOICE 123 "

    monkeypatch.setattr(ocr_module, "detect_ocr_backend", lambda: "tesseract")
    monkeypatch.setattr(ocr_module, "_pytesseract_module", lambda: FakePy())
    result = ocr_module.ocr_image(img)
    assert result.text == "INVOICE 123"
    assert result.backend == "tesseract"
    assert result.warning is None


def test_pdf_fallback_ocr_replaces_empty_pages(tmp_path: Path, monkeypatch):
    from pypdf import PdfWriter
    from backend.ingestion.parsers import document_parser as dp_module
    from backend.ingestion.parsers.document_parser import DocumentParser

    pdf = tmp_path / "scan.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with pdf.open("wb") as fh:
        writer.write(fh)

    monkeypatch.setattr(dp_module.ocr_module, "is_ocr_available", lambda: True)
    monkeypatch.setattr(
        dp_module.ocr_module,
        "render_pdf_pages_ocr",
        lambda path, pages, max_pages=200: ({1: "OCR RECOVERED TEXT"}, []),
    )
    res = DocumentParser().parse(str(pdf))
    text = "\n".join(block.text for block in res.blocks)
    assert "OCR RECOVERED TEXT" in text
    assert res.metadata["ocr_pages"] == 1
    assert res.warning is None


def test_vlm_captioner_unavailable_by_default(tmp_path: Path):
    from backend.ingestion.vlm import LocalVlmCaptioner, vlm_version_for_captioner

    captioner = LocalVlmCaptioner(models_dir=tmp_path, port=8099)
    assert captioner.is_available() is False
    assert captioner.cache_version() == "vlm:none"
    assert vlm_version_for_captioner(captioner) == "vlm:none"
    assert captioner.caption(tmp_path / "missing.png") == ""


def test_chunk_batcher_embeds_missing_vectors_before_flush(tmp_path: Path):
    from backend.ingestion.indexer import ChunkDraft, ChunkWriteBatcher
    from backend.storage.lancedb_store import init_lancedb, open_chunks_table

    class FakeEmbedder:
        def embed_texts(self, texts):
            return [[0.25] * 1024 for _ in texts]

    lance_dir = tmp_path / "lance"
    init_lancedb(lance_dir)
    batcher = ChunkWriteBatcher(lance_dir, embedder=FakeEmbedder())
    draft = ChunkDraft("c1", 1, "C:/docs/a.md", "docs", "md", 1, "[]", "", "", "[]", "staged text", [])
    batcher.stage_drafts([draft])
    result = batcher.flush()
    assert result == {"deleted": 0, "added": 1}
    rows = open_chunks_table(lance_dir).to_pandas().to_dict(orient="records")
    assert len(rows) == 1
    assert len(rows[0]["vector"]) == 1024
    assert abs(float(rows[0]["vector"][0]) - 0.25) < 1e-6


def test_embedding_provider_defaults_to_hash_and_falls_back_when_model_missing(tmp_path: Path, monkeypatch):
    from backend.ingestion import embeddings
    from backend.ingestion.indexer import LocalEmbedder

    monkeypatch.delenv("BRIEFCASE_EMBEDDING_MODEL", raising=False)
    monkeypatch.setenv("BRIEFCASE_EMBEDDING_BACKEND", "hash")
    assert embeddings.current_embedding_version() == "hash:v3"
    assert isinstance(embeddings.resolve_embedder(), LocalEmbedder)

    monkeypatch.setenv("BRIEFCASE_EMBEDDING_BACKEND", "llama")
    monkeypatch.setenv("BRIEFCASE_EMBEDDING_MODEL", str(tmp_path / "missing.gguf"))
    service = embeddings.GpuEmbeddingService(models_dir=tmp_path, port=8098)
    assert service.is_available() is False
    assert service.version() == "hash:v3"
