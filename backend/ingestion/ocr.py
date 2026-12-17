from __future__ import annotations

import io
import os
import sys
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


@dataclass
class OcrResult:
    text: str = ""
    backend: str = "none"
    warning: str | None = None


@lru_cache(maxsize=1)
def _pytesseract_module():
    try:
        import pytesseract  # type: ignore

        return pytesseract
    except Exception:
        return None


@lru_cache(maxsize=1)
def _rapidocr_module():
    if "onnxruntime" not in sys.modules and ("pyarrow" in sys.modules or "pandas" in sys.modules):
        # Avoid a native DLL load-order crash on Windows; next app launch preloads onnxruntime.
        return None
    try:
        import rapidocr_onnxruntime  # type: ignore

        return rapidocr_onnxruntime
    except Exception:
        return None


_RAPIDOCR_ENGINE = None
_RAPIDOCR_LOCK = threading.Lock()


def _rapidocr_engine():
    global _RAPIDOCR_ENGINE
    module = _rapidocr_module()
    if module is None:
        return None
    if _RAPIDOCR_ENGINE is None:
        with _RAPIDOCR_LOCK:
            if _RAPIDOCR_ENGINE is None:
                _RAPIDOCR_ENGINE = module.RapidOCR()
    return _RAPIDOCR_ENGINE


def _tesseract_available() -> bool:
    module = _pytesseract_module()
    if module is None:
        return False
    try:
        module.get_tesseract_version()
        return True
    except Exception:
        return False


def _rapidocr_available() -> bool:
    module = _rapidocr_module()
    return module is not None and hasattr(module, "RapidOCR")


@lru_cache(maxsize=1)
def detect_ocr_backend() -> str | None:
    setting = os.environ.get("BRIEFCASE_OCR_ENGINE", "auto").strip().lower()
    if setting in {"none", "off", "disabled", "0", "false"}:
        return None
    if setting in {"tesseract", "pytesseract"}:
        return "tesseract" if _tesseract_available() else None
    if setting in {"rapidocr", "onnx", "rapidocr_onnxruntime"}:
        return "rapidocr" if _rapidocr_available() else None
    if _tesseract_available():
        return "tesseract"
    if _rapidocr_available():
        return "rapidocr"
    return None


@lru_cache(maxsize=1)
def _engine_version(backend: str) -> str:
    if backend == "tesseract":
        module = _pytesseract_module()
        if module is not None:
            try:
                return str(module.get_tesseract_version())
            except Exception:
                pass
    elif backend == "rapidocr":
        try:
            import importlib.metadata

            return importlib.metadata.version("rapidocr-onnxruntime")
        except Exception:
            return "unknown"
    return "unknown"


def is_ocr_available() -> bool:
    return detect_ocr_backend() is not None


def ocr_version() -> str:
    backend = detect_ocr_backend()
    if backend is None:
        return "none"
    return f"{backend}:{_engine_version(backend)}"


def reset_ocr_cache() -> None:
    global _RAPIDOCR_ENGINE
    detect_ocr_backend.cache_clear()
    _pytesseract_module.cache_clear()
    _rapidocr_module.cache_clear()
    _engine_version.cache_clear()
    with _RAPIDOCR_LOCK:
        _RAPIDOCR_ENGINE = None


def _load_image(source: Any):
    from PIL import Image  # type: ignore

    if isinstance(source, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(source)))
    if isinstance(source, (str, Path)):
        with Image.open(source) as opened:
            opened.load()
            return opened.copy()
    if isinstance(source, Image.Image):
        return source
    return Image.open(source)


def ocr_image(source: Any, *, max_chars: int = 12000) -> OcrResult:
    backend = detect_ocr_backend()
    if backend is None:
        return OcrResult(backend="none", warning="OCR engine unavailable")
    try:
        image = _load_image(source)
        if backend == "rapidocr":
            import numpy as np  # type: ignore

            engine = _rapidocr_engine()
            if engine is None:
                return OcrResult(backend=backend, warning="OCR engine unavailable")
            output = engine(np.array(image.convert("RGB")))
            if hasattr(output, "txts") and getattr(output, "txts") is not None:
                text = "\n".join(str(item).strip() for item in getattr(output, "txts") if str(item).strip())
            else:
                lines = output[0] if isinstance(output, tuple) and output else output
                parts: list[str] = []
                for item in lines or []:
                    try:
                        if isinstance(item, (list, tuple)) and len(item) >= 2:
                            text_value = str(item[1]).strip()
                            if text_value:
                                parts.append(text_value)
                    except Exception:
                        continue
                text = "\n".join(parts).strip()
        else:
            module = _pytesseract_module()
            text = (module.image_to_string(image) or "").strip()
        return OcrResult(text=text[:max_chars], backend=backend)
    except Exception as e:
        return OcrResult(backend=backend, warning=f"OCR failed: {e}")


def render_pdf_pages_ocr(path: str | Path, page_numbers: list[int], *, dpi: int = 200, max_pages: int = 200) -> tuple[dict[int, str], list[str]]:
    warnings: list[str] = []
    if not page_numbers:
        return {}, warnings
    if detect_ocr_backend() is None:
        return {}, ["PDF page OCR unavailable: no OCR engine is available."]
    try:
        import fitz  # type: ignore
    except Exception:
        return {}, ["PDF page OCR unavailable: install PyMuPDF to rasterize scanned PDF pages."]
    texts: dict[int, str] = {}
    try:
        doc = fitz.open(str(path))
    except Exception as e:
        return {}, [f"Could not open PDF for OCR: {e}"]
    try:
        page_count = int(getattr(doc, "page_count", 0) or 0)
        selected = [p for p in sorted(set(int(x) for x in page_numbers if int(x) > 0)) if p <= page_count]
        if len(selected) > max_pages:
            warnings.append(f"OCR limited to the first {max_pages} low-text pages.")
            selected = selected[:max_pages]
        for page_no in selected:
            try:
                page = doc[page_no - 1]
                pixmap = page.get_pixmap(dpi=dpi)
                image_bytes = pixmap.tobytes("png")
                result = ocr_image(image_bytes)
                if result.warning:
                    warnings.append(result.warning)
                elif result.text:
                    texts[page_no] = result.text
            except Exception as e:
                warnings.append(f"OCR failed on page {page_no}: {e}")
    finally:
        try:
            doc.close()
        except Exception:
            pass
    return texts, warnings
