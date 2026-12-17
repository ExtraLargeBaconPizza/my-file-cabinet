from __future__ import annotations

import json
import os
import re
import threading
from html.parser import HTMLParser
from pathlib import Path

from backend.ingestion import ocr as ocr_module

from .base import BaseParser, ParseBlock, ParseResult


class _HTMLTextExtractor(HTMLParser):
    _SKIP_TAGS = {"script", "style", "noscript", "template"}
    _BLOCK_TAGS = {"p", "div", "br", "li", "ul", "ol", "tr", "td", "th", "table", "section", "article", "header", "footer", "main", "blockquote", "pre"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if re.fullmatch(r"h[1-6]", tag):
            level = int(tag[1])
            self._parts.append("\n\n" + "#" * level + " ")
        elif tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if re.fullmatch(r"h[1-6]", tag) or tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def text(self) -> str:
        raw = "".join(self._parts)
        lines: list[str] = []
        for line in raw.splitlines():
            cleaned = re.sub(r"[ \t\r\f\v]+", " ", line).strip()
            if cleaned:
                lines.append(cleaned)
        return "\n".join(lines)


class DoclingParser(BaseParser):
    extensions = (".pdf", ".docx", ".pptx", ".html", ".mht", ".md", ".txt", ".rtf", ".odt")

    def __init__(self) -> None:
        self._converter = None
        self._converter_unavailable = False
        self._converter_lock = threading.Lock()

    def _get_converter(self):
        if self._converter_unavailable:
            raise RuntimeError("Docling is not installed")
        if self._converter is None:
            with self._converter_lock:
                if self._converter is None:
                    try:
                        from docling.document_converter import DocumentConverter  # type: ignore

                        self._converter = DocumentConverter()
                    except Exception:
                        self._converter_unavailable = True
                        raise
        return self._converter

    @staticmethod
    def _is_low_quality_text(text: str) -> bool:
        stripped = text.strip()
        if not stripped or stripped.startswith("[No extractable text"):
            return True
        alpha = sum(ch.isalnum() for ch in stripped)
        ratio = alpha / max(1, len(stripped))
        return len(stripped) < 40 or ratio < 0.35

    @staticmethod
    def _max_ocr_pages() -> int:
        try:
            return max(1, int(os.environ.get("BRIEFCASE_MAX_OCR_PAGES", "200")))
        except Exception:
            return 200

    def _ocr_pdf_blocks(self, p: Path, blocks: list[ParseBlock]) -> tuple[list[ParseBlock], list[str], int]:
        page_texts: dict[int, list[str]] = {}
        for block in blocks:
            page_no = int(getattr(block, "page_number", 0) or 0)
            if page_no > 0:
                page_texts.setdefault(page_no, []).append(str(getattr(block, "text", "") or ""))
        if not page_texts:
            return blocks, [], 0
        low_pages = [page_no for page_no in sorted(page_texts) if self._is_low_quality_text("\n".join(page_texts[page_no]))]
        if not low_pages:
            return blocks, [], 0
        if not ocr_module.is_ocr_available():
            return blocks, [f"Scanned or low-text pages detected in {p.name}, but no OCR engine is available."], 0
        max_pages = self._max_ocr_pages()
        warnings: list[str] = []
        selected = low_pages[:max_pages]
        if len(low_pages) > max_pages:
            warnings.append(f"OCR limited to {max_pages} pages for {p.name}.")
        texts, render_warnings = ocr_module.render_pdf_pages_ocr(p, selected, max_pages=max_pages)
        warnings.extend(render_warnings)
        if not texts:
            return blocks, warnings, 0
        replaced_pages = set(texts.keys())
        out_blocks: list[ParseBlock] = []
        for block in blocks:
            page_no = int(getattr(block, "page_number", 0) or 0)
            if page_no in replaced_pages and self._is_low_quality_text(str(getattr(block, "text", "") or "")):
                continue
            out_blocks.append(block)
        for page_no in sorted(texts):
            out_blocks.append(
                ParseBlock(
                    text=texts[page_no],
                    page_number=page_no,
                    section_header=f"OCR Page {page_no}",
                    metadata={"kind": "pdf_ocr"},
                )
            )
        return out_blocks, warnings, len(texts)

    def parse(self, path: str, *, virtual_path: str | None = None) -> ParseResult:
        p = Path(path)
        ext = p.suffix.lower()
        # Lightweight fallback path for plain text/markdown to keep tests fast and dependency-light.
        if ext in {".md", ".txt"}:
            text = p.read_text(encoding="utf-8", errors="ignore")
            return self._parse_plain_text(text)

        # Try Docling for rich formats. Fallback to plain text extraction when unavailable.
        try:
            converter = self._get_converter()
            result = converter.convert(str(p))
            doc = result.document
            blocks = self._export_docling_blocks(doc)
            if not blocks:
                try:
                    md = doc.export_to_markdown()
                except Exception:
                    md = str(doc)
                for section_header, section_text, page_no in self._split_markdown_sections(md):
                    if section_text.strip():
                        blocks.append(ParseBlock(text=section_text.strip(), page_number=page_no or 0, section_header=section_header))
            if not blocks:
                try:
                    md = doc.export_to_markdown()
                except Exception:
                    md = str(doc)
                blocks = [ParseBlock(text=md.strip()[:20000], page_number=0)]
            warnings: list[str] = []
            ocr_pages = 0
            if ext == ".pdf":
                blocks, ocr_warnings, ocr_pages = self._ocr_pdf_blocks(p, blocks)
                warnings.extend(ocr_warnings)
            warning = None
            ocr_conf = None
            # Heuristic low-quality scan detection for PDFs
            if ext == ".pdf":
                txt = "\n".join(b.text for b in blocks).strip()
                alpha = sum(ch.isalnum() for ch in txt)
                ratio = alpha / max(1, len(txt))
                if len(txt) < 40 or ratio < 0.35:
                    warnings.append(f"Low scan quality detected in {p.name}. Some pages may be unreadable; consider rescanning.")
                    ocr_conf = round(ratio, 3)
            warning = "; ".join(dict.fromkeys(w for w in warnings if w)) or None
            return ParseResult(
                blocks=blocks,
                warning=warning,
                ocr_confidence=ocr_conf,
                metadata={"ocr_pages": ocr_pages},
            )
        except Exception:
            # Fallback: basic extraction for docx/pdf-like text if docling unavailable
            if ext == ".pdf":
                try:
                    from pypdf import PdfReader  # type: ignore

                    reader = PdfReader(str(p))
                    page_texts: list[list] = []
                    empty_pages: list[int] = []
                    for i, page in enumerate(reader.pages, start=1):
                        t = (page.extract_text() or "").strip()
                        page_texts.append([i, t, False])
                        if not t:
                            empty_pages.append(i)
                    warnings: list[str] = []
                    if empty_pages:
                        max_pages = self._max_ocr_pages()
                        selected = empty_pages[:max_pages]
                        if len(empty_pages) > max_pages:
                            warnings.append(f"OCR limited to {max_pages} pages for {p.name}.")
                        if ocr_module.is_ocr_available():
                            texts, ocr_warnings = ocr_module.render_pdf_pages_ocr(p, selected, max_pages=max_pages)
                            warnings.extend(ocr_warnings)
                            for page_no, ocr_text in texts.items():
                                for item in page_texts:
                                    if item[0] == page_no and ocr_text:
                                        item[1] = ocr_text
                                        item[2] = True
                        else:
                            warnings.append(f"Scanned pages detected in {p.name}, but no OCR engine is available.")
                    blocks = []
                    still_empty: list[int] = []
                    for page_no, text_value, from_ocr in page_texts:
                        if not text_value:
                            still_empty.append(page_no)
                        blocks.append(
                            ParseBlock(
                                text=text_value or f"[No extractable text on page {page_no}]",
                                page_number=page_no,
                                section_header=f"OCR Page {page_no}" if from_ocr else "",
                                metadata={"kind": "pdf_ocr"} if from_ocr else {},
                            )
                        )
                    if still_empty:
                        warnings.append(f"Low scan quality on pages {', '.join(map(str, still_empty[:5]))} of {p.name}.")
                    warning = "; ".join(dict.fromkeys(w for w in warnings if w)) or None
                    ocr_pages = sum(1 for item in page_texts if item[2])
                    return ParseResult(blocks=blocks, warning=warning, metadata={"ocr_pages": ocr_pages})
                except Exception:
                    pass
            if ext == ".docx":
                try:
                    import docx  # type: ignore

                    d = docx.Document(str(p))
                    text = "\n".join(par.text for par in d.paragraphs)
                    return self._parse_plain_text(text)
                except Exception:
                    pass
            if ext in {".html", ".htm"}:
                try:
                    raw = p.read_text(encoding="utf-8", errors="ignore")
                    extracted = self._extract_html_text(raw)
                    if extracted.strip():
                        return self._parse_plain_text(extracted)
                except Exception:
                    pass
            text = p.read_text(encoding="utf-8", errors="ignore") if ext in {".html", ".htm", ".mht", ".rtf"} else ""
            return ParseResult(blocks=[ParseBlock(text=text or f"[Unsupported parse fallback for {p.name}]")], warning=f"Parser fallback used for {p.name}; install format dependencies for best results.")

    @staticmethod
    def _extract_html_text(raw_html: str) -> str:
        parser = _HTMLTextExtractor()
        parser.feed(raw_html)
        parser.close()
        return parser.text()

    @staticmethod
    def _bbox_to_json(prov) -> tuple[int, str]:
        bboxes: list[dict] = []
        page_no = 0
        try:
            items = list(prov or [])
        except Exception:
            items = []
        for item in items:
            try:
                page = getattr(item, "page_no", None)
                if page is None:
                    page = getattr(item, "page", None)
                if page is not None:
                    page_no = int(page) or page_no
                bbox = getattr(item, "bbox", None)
                if bbox is None:
                    continue
                record: dict = {"page": page_no}
                for key in ("l", "t", "r", "b"):
                    value = getattr(bbox, key, None)
                    if value is not None:
                        try:
                            value = float(value)
                        except Exception:
                            pass
                    record[key] = value
                if any(record.get(key) is not None for key in ("l", "t", "r", "b")):
                    bboxes.append(record)
            except Exception:
                continue
        return page_no, json.dumps(bboxes, ensure_ascii=False)

    def _export_docling_blocks(self, doc) -> list[ParseBlock]:
        blocks: list[ParseBlock] = []
        current_header = ""
        last_page = 1
        try:
            items = list(doc.iterate_items())
        except Exception:
            return blocks
        for item in items:
            node = item[0] if isinstance(item, tuple) and item else item
            if node is None:
                continue
            try:
                label = str(getattr(node, "label", "") or getattr(node, "name", "") or "").lower()
                if label in {"document", "page", "group"}:
                    continue
                text = ""
                export = getattr(node, "export_to_markdown", None)
                if callable(export):
                    try:
                        text = str(export() or "")
                    except Exception:
                        text = ""
                if not text.strip():
                    try:
                        text = str(getattr(node, "text", "") or "")
                    except Exception:
                        text = ""
                if not text.strip():
                    continue
                page_no, bbox_json = self._bbox_to_json(getattr(node, "prov", None))
                if page_no and page_no > 0:
                    last_page = page_no
                    resolved_page = page_no
                else:
                    resolved_page = last_page if last_page > 0 else 0
                if any(token in label for token in ("heading", "title", "section")):
                    current_header = re.sub(r"^#+\s*", "", text.strip().splitlines()[0]).strip()[:200]
                blocks.append(ParseBlock(text=text.strip(), page_number=resolved_page, section_header=current_header, bbox_json=bbox_json))
            except Exception:
                continue
        return blocks

    def _parse_plain_text(self, text: str) -> ParseResult:
        blocks: list[ParseBlock] = []
        current_header = ""
        buf: list[str] = []
        for line in text.splitlines():
            m = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
            if m:
                if buf:
                    blocks.append(ParseBlock(text="\n".join(buf).strip(), section_header=current_header, page_number=0))
                    buf = []
                current_header = m.group(2).strip()
                buf.append(line)
            else:
                buf.append(line)
        if buf:
            blocks.append(ParseBlock(text="\n".join(buf).strip(), section_header=current_header, page_number=0))
        if not blocks:
            blocks = [ParseBlock(text=text.strip(), page_number=0)]
        return ParseResult(blocks=blocks)

    def _split_markdown_sections(self, md: str):
        lines = md.splitlines()
        header = ""
        buf = []
        page = 0
        for line in lines:
            m = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
            if m:
                if buf:
                    yield header, "\n".join(buf), page
                    buf = []
                header = m.group(2).strip()
            buf.append(line)
        if buf:
            yield header, "\n".join(buf), page
