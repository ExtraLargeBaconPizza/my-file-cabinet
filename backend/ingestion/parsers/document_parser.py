from __future__ import annotations

import email
import html as html_module
import json
import os
import re
import subprocess
import sys
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from backend.ingestion import ocr as ocr_module

from .base import BaseParser, ParseBlock, ParseResult
from .table_extract import (
    extract_pipe_tables,
    extract_pipe_tables_from_blocks,
    sanitize_sheet_prefix,
    table_schema_block,
    tables_from_row_groups,
)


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


class _HTMLTableCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[str]]] = []
        self._table_depth = 0
        self._tables_stack: list[list[list[str]]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        if tag == "table":
            self._table_depth += 1
            if self._table_depth == 1:
                self._tables_stack.append([])
            return
        if self._table_depth == 0:
            return
        if tag == "tr" and self._table_depth == 1:
            self._row = []
        elif tag in {"td", "th"} and self._table_depth == 1:
            self._cell = []
        elif tag == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "table":
            if self._table_depth == 1 and self._tables_stack:
                rows = self._tables_stack.pop()
                if rows:
                    self.tables.append(rows)
            self._table_depth = max(0, self._table_depth - 1)
            return
        if self._table_depth != 1:
            return
        if tag in {"td", "th"} and self._cell is not None and self._row is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if any(cell.strip() for cell in self._row) and self._tables_stack:
                self._tables_stack[-1].append(self._row)
            self._row = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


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
    def _extract_html_tables(raw_html: str) -> list[list[list[str]]]:
        parser = _HTMLTableCollector()
        try:
            parser.feed(raw_html)
            parser.close()
        except Exception:
            return []
        return parser.tables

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
        name_prefix = sanitize_sheet_prefix(p)
        try:
            if ext in {".md", ".txt"}:
                text = self._decode_text_bytes(p.read_bytes())
                return self._parse_text_document(text, name_prefix=name_prefix, page_number=0)
            if ext in {".html", ".htm", ".mht"}:
                raw = p.read_bytes()
                markup = self._mht_html(raw) if ext == ".mht" else self._decode_text_bytes(raw)
                return self._parse_html_document(markup, name_prefix=name_prefix)
            if ext == ".pdf":
                return self._parse_pdf(p, name_prefix=name_prefix)
            if ext == ".docx":
                return self._parse_docx(p, name_prefix=name_prefix)
            if ext == ".pptx":
                return self._parse_pptx(p, name_prefix=name_prefix)
            if ext == ".odt":
                return self._parse_odt(p, name_prefix=name_prefix)
            if ext == ".rtf":
                raw = self._decode_text_bytes(p.read_bytes())
                text = self._strip_rtf(raw)
                res = self._parse_text_document(text, name_prefix=name_prefix, page_number=0)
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

    def _parse_text_document(self, text: str, *, name_prefix: str, page_number: int) -> ParseResult:
        blocks = self._parse_plain_text(text)
        for block in blocks:
            if not block.page_number and page_number:
                block.page_number = page_number
        tables, schema_blocks = extract_pipe_tables_from_blocks(blocks, name_prefix=name_prefix)
        blocks.extend(schema_blocks)
        return ParseResult(blocks=blocks, tables=tables)

    def _parse_html_document(self, markup: str, *, name_prefix: str) -> ParseResult:
        text = self._extract_html_text(markup)
        blocks = self._parse_plain_text(text)
        pipe_tables, pipe_schema_blocks = extract_pipe_tables_from_blocks(blocks, name_prefix=name_prefix)
        html_groups = [
            (rows, 0, f"html_table_{idx}")
            for idx, rows in enumerate(self._extract_html_tables(markup), start=1)
        ]
        html_tables, html_schema_blocks = tables_from_row_groups(html_groups, name_prefix=name_prefix)
        blocks.extend(pipe_schema_blocks)
        blocks.extend(html_schema_blocks)
        return ParseResult(blocks=blocks, tables=pipe_tables + html_tables)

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

    @staticmethod
    def _extract_pdf_tables_isolated(p: Path) -> tuple[list[tuple[list[list[Any]] | None, int, str]], list[str]]:
        """Run PyMuPDF table detection in a child process so native faults cannot kill ingestion."""
        worker = Path(__file__).with_name("pdf_tables_worker.py")
        warnings: list[str] = []
        groups: list[tuple[list[list[Any]] | None, int, str]] = []
        try:
            proc = subprocess.run(
                [sys.executable, str(worker), str(p)],
                capture_output=True,
                text=True,
                timeout=90,
                **({"creationflags": 0x08000000} if sys.platform == "win32" else {}),
            )
        except subprocess.TimeoutExpired:
            return [], [f"PDF table detection timed out for {p.name}; extracted text preserved."]
        except Exception as exc:
            return [], [f"PDF table detection could not run for {p.name}: {exc}"]
        for line in (proc.stdout or "").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict) and obj.get("rows"):
                page_no = int(obj.get("page") or 0)
                idx = int(obj.get("index") or 0) or (len(groups) + 1)
                groups.append((obj["rows"], page_no, f"p{page_no}_t{idx}"))
        if proc.returncode != 0:
            detail = "native table engine stopped early" if proc.returncode not in (1, 2) else "table detection unavailable"
            warnings.append(f"PDF {detail} for {p.name}; extracted text preserved.")
        return groups, warnings

    def _parse_pdf(self, p: Path, *, name_prefix: str) -> ParseResult:
        warnings: list[str] = []
        blocks: list[ParseBlock] = []
        table_groups: list[tuple[list[list[Any]] | None, int, str]] = []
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
                    # Table detection is isolated in a worker process after text extraction.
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
            table_groups, table_warnings = self._extract_pdf_tables_isolated(p)
            warnings.extend(table_warnings)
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
                warnings.append(f"Layout/table extraction unavailable for {p.name}; used basic PDF text.")
            except Exception as exc:
                return ParseResult(
                    blocks=[ParseBlock(text=f"[No extractable text in {p.name}]", section_header=p.name)],
                    warning=f"Could not read PDF {p.name}: {exc}",
                )

        tables, schema_blocks = tables_from_row_groups(table_groups, name_prefix=name_prefix)
        blocks.extend(schema_blocks)
        ocr_conf = None
        combined = "\n".join(block.text for block in blocks if not str(block.metadata.get("kind", "")).startswith("table_schema")).strip()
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
            tables=tables,
            warning=warning,
            ocr_confidence=ocr_conf,
            metadata={"ocr_pages": ocr_pages},
        )

    def _parse_docx(self, p: Path, *, name_prefix: str) -> ParseResult:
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

        row_groups: list[tuple[list[list[Any]] | None, int, str]] = []
        for idx, table_obj in enumerate(document.tables, start=1):
            try:
                rows = [[cell.text for cell in row.cells] for row in table_obj.rows]
            except Exception:
                continue
            if rows:
                row_groups.append((rows, 0, f"docx_table_{idx}"))
        tables, schema_blocks = tables_from_row_groups(row_groups, name_prefix=name_prefix)
        blocks.extend(schema_blocks)
        return ParseResult(blocks=blocks, tables=tables)

    def _parse_pptx(self, p: Path, *, name_prefix: str) -> ParseResult:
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

    def _parse_odt(self, p: Path, *, name_prefix: str) -> ParseResult:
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
        res = self._parse_text_document(text, name_prefix=name_prefix, page_number=0)
        res.warning = f"Basic extraction used for {p.name}."
        return res
