from __future__ import annotations

import email
import html as html_module
import json
import os
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from backend.ingestion import ocr as ocr_module

from .base import BaseParser, ParseBlock, ParseResult


class _HTMLTextExtractor(HTMLParser):
    _SKIP_TAGS = {"script", "style", "noscript", "template"}
    _BLOCK_TAGS = {
        "p", "div", "br", "li", "ul", "ol", "tr", "td", "th", "table", "section",
        "article", "header", "footer", "main", "blockquote", "pre",
    }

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


class DocumentParser(BaseParser):
    extensions = (
        ".pdf", ".docx", ".pptx", ".html", ".htm", ".mht",
        ".md", ".txt", ".rtf", ".odt",
    )

    @staticmethod
    def _max_ocr_pages() -> int:
        try:
            return max(1, int(os.environ.get("BRIEFCASE_MAX_OCR_PAGES", "200")))
        except Exception:
            return 200

    @staticmethod
    def _is_low_quality_text(text: str) -> bool:
        stripped = str(text or "").strip()
        if not stripped or stripped.startswith("[No extractable text"):
            return True
        alpha = sum(ch.isalnum() for ch in stripped)
        ratio = alpha / max(1, len(stripped))
        return len(stripped) < 40 or ratio < 0.35

    @staticmethod
    def _extract_html_text(raw_html: str) -> str:
        parser = _HTMLTextExtractor()
        parser.feed(raw_html)
        parser.close()
        return parser.text()

    @staticmethod
    def _decode_text_bytes(raw: bytes) -> str:
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="ignore")

    @staticmethod
    def _mht_html(raw: bytes) -> str:
        try:
            msg = email.message_from_bytes(raw)
        except Exception:
            return DocumentParser._decode_text_bytes(raw)
        parts: list[str] = []
        for part in msg.walk():
            content_type = str(part.get_content_type() or "").lower()
            if content_type in {"text/html", "text/plain"}:
                try:
                    payload = part.get_payload(decode=True) or b""
                    parts.append(DocumentParser._decode_text_bytes(payload))
                except Exception:
                    continue
            if content_type == "text/html":
                break
        return "\n".join(parts) if parts else DocumentParser._decode_text_bytes(raw)

    def parse(self, path: str, *, virtual_path: str | None = None) -> ParseResult:
        p = Path(path)
        ext = p.suffix.lower()
        try:
            if ext in {".md", ".txt"}:
                text = self._decode_text_bytes(p.read_bytes())
                return self._parse_text_document(text, page_number=0)
            if ext in {".html", ".htm", ".mht"}:
                raw = p.read_bytes()
                markup = self._mht_html(raw) if ext == ".mht" else self._decode_text_bytes(raw)
                return self._parse_html_document(markup)
            if ext == ".pdf":
                return self._parse_pdf(p)
            if ext == ".docx":
                return self._parse_docx(p)
            if ext == ".pptx":
                return self._parse_pptx(p)
            if ext == ".odt":
                return self._parse_odt(p)
            if ext == ".rtf":
                raw = self._decode_text_bytes(p.read_bytes())
                res = self._parse_text_document(self._strip_rtf(raw), page_number=0)
                res.warning = f"Basic extraction used for {p.name}."
                return res
        except Exception as exc:
            return ParseResult(
                blocks=[ParseBlock(text=f"[Could not extract {p.name}: {exc}]", section_header=p.name)],
                warning=f"Could not parse {p.name}: {exc}",
            )
        try:
            text = self._decode_text_bytes(p.read_bytes())
        except Exception:
            text = ""
        return ParseResult(
            blocks=[ParseBlock(text=text or f"[Unsupported document: {p.name}]", section_header=p.name)],
            warning=f"Basic extraction used for {p.name}.",
        )

    def _parse_text_document(self, text: str, *, page_number: int) -> ParseResult:
        blocks = self._parse_plain_text(text)
        for block in blocks:
            if not block.page_number and page_number:
                block.page_number = page_number
        return ParseResult(blocks=blocks)

    def _parse_html_document(self, markup: str) -> ParseResult:
        text = self._extract_html_text(markup)
        return self._parse_text_document(text, page_number=0)

    def _parse_plain_text(self, text: str) -> list[ParseBlock]:
        blocks: list[ParseBlock] = []
        current_header = ""
        buf: list[str] = []
        for line in str(text or "").splitlines():
            m = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
            if m:
                if buf:
                    blocks.append(
                        ParseBlock(text="\n".join(buf).strip(), section_header=current_header, page_number=0)
                    )
                    buf = []
                current_header = m.group(2).strip()
                buf.append(line)
            else:
                buf.append(line)
        if buf:
            blocks.append(ParseBlock(text="\n".join(buf).strip(), section_header=current_header, page_number=0))
        if not blocks:
            blocks = [ParseBlock(text=str(text or "").strip(), page_number=0)]
        return blocks

    @staticmethod
    def _strip_rtf(raw: str) -> str:
        text = re.sub(r"\\par[d]?\b", "\n", raw)
        text = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", text)
        text = re.sub(r"\\'([0-9a-fA-F]{2})", lambda m: bytes.fromhex(m.group(1)).decode("latin-1", errors="ignore"), text)
        text = text.replace("{", "").replace("}", "")
        return re.sub(r"\n{3,}", "\n\n", text).strip()

    def _parse_pdf(self, p: Path) -> ParseResult:
        warnings: list[str] = []
        blocks: list[ParseBlock] = []
        ocr_pages = 0
        low_quality_pages: list[int] = []
        try:
            try:
                import pymupdf as fitz  # type: ignore
            except Exception:
                import fitz  # type: ignore

            doc = fitz.open(str(p))
        except Exception:
            doc = None
        if doc is not None:
            try:
                max_pages = self._max_ocr_pages()
                for page_no, page in enumerate(doc, start=1):
                    try:
                        page_text = str(page.get_text("text") or "").strip()
                    except Exception:
                        page_text = ""
                    bboxes: list[dict[str, Any]] = []
                    try:
                        for block in page.get_text("blocks") or []:
                            if len(block) >= 7 and int(block[6]) != 0:
                                continue
                            if len(block) < 5:
                                continue
                            bboxes.append({
                                "page": page_no,
                                "l": round(float(block[0]), 2),
                                "t": round(float(block[1]), 2),
                                "r": round(float(block[2]), 2),
                                "b": round(float(block[3]), 2),
                            })
                    except Exception:
                        bboxes = []
                    bbox_json = json.dumps(bboxes, ensure_ascii=False) if bboxes else "[]"
                    if self._is_low_quality_text(page_text):
                        low_quality_pages.append(page_no)
                    blocks.append(
                        ParseBlock(
                            text=page_text or f"[No extractable text on page {page_no}]",
                            page_number=page_no,
                            section_header="",
                            bbox_json=bbox_json,
                            metadata={"kind": "pdf_page"},
                        )
                    )
                if low_quality_pages:
                    selected = low_quality_pages[:max_pages]
                    if len(low_quality_pages) > max_pages:
                        warnings.append(f"OCR limited to {max_pages} pages for {p.name}.")
                    if ocr_module.is_ocr_available():
                        texts, ocr_warnings = ocr_module.render_pdf_pages_ocr(
                            p, selected, max_pages=max_pages
                        )
                        warnings.extend(ocr_warnings)
                        replaced_pages = set(texts.keys())
                        for idx, block in enumerate(blocks):
                            page_no = int(block.page_number or 0)
                            if page_no in replaced_pages and texts.get(page_no):
                                blocks[idx] = ParseBlock(
                                    text=str(texts[page_no]),
                                    page_number=page_no,
                                    section_header=f"OCR Page {page_no}",
                                    bbox_json=block.bbox_json,
                                    metadata={"kind": "pdf_ocr"},
                                )
                                ocr_pages += 1
                    else:
                        warnings.append(
                            f"Scanned or low-text pages detected in {p.name}, but no OCR engine is available."
                        )
            finally:
                try:
                    doc.close()
                except Exception:
                    pass
        else:
            try:
                from pypdf import PdfReader  # type: ignore

                reader = PdfReader(str(p))
                for page_no, page in enumerate(reader.pages, start=1):
                    text = (page.extract_text() or "").strip()
                    blocks.append(
                        ParseBlock(
                            text=text or f"[No extractable text on page {page_no}]",
                            page_number=page_no,
                            metadata={"kind": "pdf_page"},
                        )
                    )
                warnings.append(f"Basic PDF text extraction used for {p.name}.")
            except Exception as exc:
                return ParseResult(
                    blocks=[ParseBlock(text=f"[No extractable text in {p.name}]", section_header=p.name)],
                    warning=f"Could not read PDF {p.name}: {exc}",
                )
        ocr_conf = None
        combined = "\n".join(block.text for block in blocks).strip()
        if combined and not ocr_pages:
            alpha = sum(ch.isalnum() for ch in combined)
            ratio = alpha / max(1, len(combined))
            if len(combined) < 40 or ratio < 0.35:
                warnings.append(
                    f"Low scan quality detected in {p.name}. Some pages may be unreadable; consider rescanning."
                )
                ocr_conf = round(ratio, 3)
        warning = "; ".join(dict.fromkeys(w for w in warnings if w)) or None
        return ParseResult(
            blocks=blocks,
            warning=warning,
            ocr_confidence=ocr_conf,
            metadata={"ocr_pages": ocr_pages},
        )

    def _parse_docx(self, p: Path) -> ParseResult:
        import docx  # type: ignore

        document = docx.Document(str(p))
        blocks: list[ParseBlock] = []
        current_header = ""
        buf: list[str] = []

        def flush() -> None:
            nonlocal buf
            if buf:
                blocks.append(
                    ParseBlock(text="\n".join(buf).strip(), section_header=current_header, page_number=0)
                )
                buf = []

        for paragraph in document.paragraphs:
            text = str(paragraph.text or "").strip()
            if not text:
                continue
            style_name = ""
            try:
                style_name = str(paragraph.style.name or "").lower() if paragraph.style else ""
            except Exception:
                style_name = ""
            if style_name.startswith("heading") or style_name == "title":
                flush()
                current_header = text[:200]
                buf.append("# " + text)
            else:
                buf.append(text)
        flush()
        if not blocks:
            blocks = [ParseBlock(text=p.stem, section_header=p.stem)]
        return ParseResult(blocks=blocks)

    def _parse_pptx(self, p: Path) -> ParseResult:
        blocks: list[ParseBlock] = []
        with zipfile.ZipFile(str(p)) as zf:
            slide_names = [
                name for name in zf.namelist()
                if re.match(r"ppt/slides/slide\d+\.xml$", name)
            ]
            slide_names.sort(key=lambda n: int(re.search(r"slide(\d+)\.xml$", n).group(1)))
            for slide_no, name in enumerate(slide_names, start=1):
                xml = self._decode_text_bytes(zf.read(name))
                texts = [
                    html_module.unescape(re.sub(r"<[^>]+>", "", item)).strip()
                    for item in re.findall(r"<a:t>(.*?)</a:t>", xml, flags=re.DOTALL)
                ]
                text = "\n".join(t for t in texts if t)
                blocks.append(
                    ParseBlock(
                        text=text or f"[No text on slide {slide_no}]",
                        page_number=slide_no,
                        section_header=f"Slide {slide_no}",
                        metadata={"kind": "pptx_slide"},
                    )
                )
        if not blocks:
            blocks = [ParseBlock(text=f"[No extractable text in {p.name}]", section_header=p.name)]
        return ParseResult(
            blocks=blocks,
            warning=f"Basic slide extraction used for {p.name}.",
        )

    def _parse_odt(self, p: Path) -> ParseResult:
        with zipfile.ZipFile(str(p)) as zf:
            xml = self._decode_text_bytes(zf.read("content.xml"))
        paragraphs = re.findall(r"<text:(?:p|h)[^>]*>(.*?)</text:(?:p|h)>", xml, flags=re.DOTALL)
        lines = []
        for para in paragraphs:
            text = html_module.unescape(re.sub(r"<[^>]+>", " ", para))
            text = " ".join(text.split())
            if text:
                lines.append(text)
        text = "\n".join(lines) or f"[No extractable text in {p.name}]"
        res = self._parse_text_document(text, page_number=0)
        res.warning = f"Basic extraction used for {p.name}."
        return res
