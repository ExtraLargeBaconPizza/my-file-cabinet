from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.ingestion import ocr as ocr_module

from .base import BaseParser, ParseBlock, ParseResult
from .table_extract import extract_ocr_tables, sanitize_sheet_prefix


class ImageParser(BaseParser):
    extensions = (".png", ".jpg", ".jpeg", ".tiff", ".webp", ".bmp")

    def __init__(self, vlm_captioner=None):
        self.vlm_captioner = vlm_captioner

    def parse(self, path: str, *, virtual_path: str | None = None) -> ParseResult:
        p = Path(path)
        meta_lines = [f"Image: {p.name}"]
        ocr_text = ""
        caption = ""
        warnings: list[str] = []
        ocr_backend = "none"
        try:
            from PIL import Image, ExifTags  # type: ignore

            with Image.open(p) as img:
                meta_lines.append(f"Dimensions: {img.width}x{img.height}")
                exif = {}
                try:
                    raw = img.getexif()
                    if raw:
                        for k, v in raw.items():
                            name = ExifTags.TAGS.get(k, str(k))
                            exif[str(name)] = str(v)
                except Exception:
                    exif = {}
                for key in ["DateTimeOriginal", "DateTime", "Make", "Model", "GPSInfo"]:
                    if key in exif:
                        meta_lines.append(f"{key}: {exif[key]}")
        except Exception:
            meta_lines.append("Dimensions: unknown (Pillow unavailable or unreadable image)")

        ocr_result = ocr_module.ocr_image(p)
        ocr_backend = ocr_result.backend
        ocr_text = ocr_result.text.strip()
        if ocr_result.warning:
            warnings.append(ocr_result.warning)

        if ocr_text:
            meta_lines.append("OCR Text:")
            meta_lines.append(ocr_text[:4000])

        needs_vlm = len(ocr_text) < 30
        if needs_vlm and self.vlm_captioner is not None:
            try:
                caption = str(self.vlm_captioner(str(p)) or "").strip()
                if caption:
                    meta_lines.append("VLM Caption:")
                    meta_lines.append(caption[:4000])
            except Exception as e:
                warnings.append(f"Image captioning unavailable for {p.name}: {e}")
        if needs_vlm and not caption:
            if ocr_result.backend == "none":
                warnings.append(f"No OCR or captioning available for {p.name}; only image metadata was indexed.")
            elif not ocr_text:
                warnings.append(f"OCR found little text in {p.name}; image captioning unavailable.")

        text = "\n".join(meta_lines).strip()
        warning = "; ".join(w for w in warnings if w) or None
        blocks = [ParseBlock(text=text, section_header="Image Metadata", page_number=0)]
        tables: list[dict[str, Any]] = []
        if ocr_result.lines:
            tables, schema_blocks = extract_ocr_tables(
                ocr_result.lines,
                page_number=0,
                name_prefix=sanitize_sheet_prefix(p),
                extraction_method="image_ocr",
            )
            blocks.extend(schema_blocks)
        return ParseResult(
            blocks=blocks,
            tables=tables,
            warning=warning,
            metadata={"ocr_chars": len(ocr_text), "captioned": bool(caption), "ocr_backend": ocr_backend},
        )
