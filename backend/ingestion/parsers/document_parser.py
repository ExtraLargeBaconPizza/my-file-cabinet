from __future__ import annotations

import email
import html as html_module
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from backend.ingestion import ocr as ocr_module

from .base import BaseParser, ParseBlock, ParseResult
from .table_extract import (
    extract_ocr_tables,
    extract_pipe_tables_from_blocks,
    max_table_columns,
    max_table_rows,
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
        self._colspan = 1

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        attr_map = {str(k).lower(): str(v or "") for k, v in (attrs or [])}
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
            try:
                self._colspan = max(1, min(20, int(attr_map.get("colspan") or 1)))
            except Exception:
                self._colspan = 1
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
            value = " ".join("".join(self._cell).split())
            self._row.append(value)
            for _ in range(self._colspan - 1):
                self._row.append("")
            self._cell = None
            self._colspan = 1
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
                res = self._parse_text_document(self._strip_rtf(raw), name_prefix=name_prefix, page_number=0)
                rtf_tables, rtf_schema = self._extract_rtf_tables(raw, name_prefix=name_prefix)
                known = {repr(t.get("columns")) + repr(t.get("rows")) for t in res.tables}
                for table in rtf_tables:
                    signature = repr(table.get("columns")) + repr(table.get("rows"))
                    if signature in known:
                        continue
                    known.add(signature)
                    res.tables.append(table)
                    res.blocks.append(table_schema_block(table))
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
        blocks.extend(pipe_schema_blocks)
        row_groups = [
            {"rows": rows, "page_number": 0, "label": f"html_{idx}", "extraction_method": "html"}
            for idx, rows in enumerate(self._extract_html_tables(markup), start=1)
        ]
        html_tables, html_schema_blocks = tables_from_row_groups(
            row_groups,
            name_prefix=name_prefix,
            extraction_method="html",
        )
        blocks.extend(html_schema_blocks)
        return ParseResult(blocks=blocks, tables=pipe_tables + html_tables)

    @staticmethod
    def _extract_html_tables(markup: str) -> list[list[list[str]]]:
        parser = _HTMLTableCollector()
        try:
            parser.feed(markup)
            parser.close()
        except Exception:
            return []
        return parser.tables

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
    def _extract_pdf_tables_isolated(p: Path) -> tuple[list[dict[str, Any]], list[str]]:
        worker = Path(__file__).with_name("pdf_tables_worker.py")
        warnings: list[str] = []
        groups: list[dict[str, Any]] = []
        try:
            timeout = max(1.0, float(os.environ.get("BRIEFCASE_PDF_TABLE_TIMEOUT_S", "90")))
        except Exception:
            timeout = 90.0
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        stdout = ""
        returncode: int | None = None
        try:
            proc = subprocess.run(
                [sys.executable, str(worker), str(p)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=env,
                **({"creationflags": 0x08000000} if sys.platform == "win32" else {}),
            )
            stdout = proc.stdout or ""
            returncode = proc.returncode
        except subprocess.TimeoutExpired as exc:
            raw = exc.stdout or ""
            stdout = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
            warnings.append(f"PDF table extraction timed out for {p.name}; extracted text preserved.")
        except Exception as exc:
            return [], [f"PDF table extraction could not run for {p.name}: {exc}"]
        for line in stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            if obj.get("rows"):
                page_no = int(obj.get("page") or 0)
                idx = int(obj.get("index") or 0) or (len(groups) + 1)
                groups.append({
                    "rows": obj["rows"],
                    "page_number": page_no,
                    "page_end": page_no,
                    "label": f"p{page_no}_t{idx}",
                    "context_text": str(obj.get("context_text") or ""),
                    "bbox_json": json.dumps(obj.get("bbox") or [], default=str),
                    "extraction_method": str(obj.get("extraction_method") or "pdf_lines"),
                })
            elif obj.get("error"):
                warnings.append(f"PDF table detection failed for {p.name}: {obj['error']}")
        if returncode not in (0, None):
            if returncode in (1, 2):
                warnings.append(f"PDF table extraction unavailable for {p.name}; extracted text preserved.")
            else:
                warnings.append(f"PDF table extraction stopped early for {p.name}; extracted text preserved.")
        return groups, warnings

    def _parse_pdf(self, p: Path, *, name_prefix: str) -> ParseResult:
        warnings: list[str] = []
        blocks: list[ParseBlock] = []
        ocr_pages = 0
        low_quality_pages: list[int] = []
        tables: list[dict[str, Any]] = []
        try:
            try:
                import pymupdf as fitz  # type: ignore
            except Exception:
                import fitz  # type: ignore

            doc = fitz.open(str(p))
        except Exception:
            doc = None
        used_pymupdf = doc is not None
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
                        ocr_line_map: dict[int, list[dict[str, Any]]] = {}
                        try:
                            ocr_result = ocr_module.render_pdf_pages_ocr(
                                p,
                                selected,
                                max_pages=max_pages,
                                include_lines=True,
                            )
                            if isinstance(ocr_result, tuple) and len(ocr_result) == 3:
                                texts, ocr_line_map, ocr_warnings = ocr_result
                            else:
                                texts, ocr_warnings = ocr_result
                        except TypeError:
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
                        for page_no in sorted(ocr_line_map):
                            ocr_tables, ocr_schema = extract_ocr_tables(
                                ocr_line_map[page_no],
                                page_number=page_no,
                                name_prefix=name_prefix,
                                extraction_method="pdf_ocr",
                            )
                            tables.extend(ocr_tables)
                            blocks.extend(ocr_schema)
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
        if used_pymupdf:
            groups, table_warnings = self._extract_pdf_tables_isolated(p)
            warnings.extend(table_warnings)
            pdf_tables, schema_blocks = tables_from_row_groups(
                groups,
                name_prefix=name_prefix,
                extraction_method="pdf",
                merge_continuations=True,
                min_data_rows=2,
                min_numeric_columns=2,
            )
            tables.extend(pdf_tables)
            blocks.extend(schema_blocks)
        ocr_conf = None
        combined = "\n".join(
            block.text for block in blocks
            if str((block.metadata or {}).get("kind") or "") != "table_schema"
        ).strip()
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
        from docx.table import Table as DocxTable
        from docx.text.paragraph import Paragraph as DocxParagraph

        document = docx.Document(str(p))
        blocks: list[ParseBlock] = []
        row_groups: list[dict[str, Any]] = []
        current_header = ""
        buf: list[str] = []

        def flush() -> None:
            nonlocal buf
            if buf:
                blocks.append(
                    ParseBlock(text="\n".join(buf).strip(), section_header=current_header, page_number=0)
                )
                buf = []

        def add_paragraph(paragraph: Any) -> None:
            nonlocal current_header
            text = str(paragraph.text or "").strip()
            if not text:
                return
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

        try:
            body = document.element.body
            children = list(body.iterchildren())
        except Exception:
            children = []
        if children:
            from docx.oxml.ns import qn

            paragraph_tag = qn("w:p")
            table_tag = qn("w:tbl")
            table_no = 0
            for child in children:
                if child.tag == paragraph_tag:
                    try:
                        add_paragraph(DocxParagraph(child, document))
                    except Exception:
                        continue
                elif child.tag == table_tag:
                    table_no += 1
                    try:
                        table_obj = DocxTable(child, document)
                        rows = [[cell.text for cell in row.cells] for row in table_obj.rows]
                    except Exception:
                        continue
                    if rows:
                        row_groups.append({
                            "rows": rows,
                            "page_number": 0,
                            "label": f"docx_table_{table_no}",
                            "context_text": current_header,
                            "extraction_method": "docx",
                        })
        else:
            for paragraph in document.paragraphs:
                add_paragraph(paragraph)
            for table_no, table_obj in enumerate(document.tables, start=1):
                try:
                    rows = [[cell.text for cell in row.cells] for row in table_obj.rows]
                except Exception:
                    continue
                if rows:
                    row_groups.append({
                        "rows": rows,
                        "page_number": 0,
                        "label": f"docx_table_{table_no}",
                        "context_text": current_header,
                        "extraction_method": "docx",
                    })
        flush()
        if not blocks:
            blocks = [ParseBlock(text=p.stem, section_header=p.stem)]
        tables, schema_blocks = tables_from_row_groups(
            row_groups,
            name_prefix=name_prefix,
            extraction_method="docx",
        )
        blocks.extend(schema_blocks)
        return ParseResult(blocks=blocks, tables=tables)

    def _parse_pptx(self, p: Path, *, name_prefix: str) -> ParseResult:
        blocks: list[ParseBlock] = []
        row_groups: list[dict[str, Any]] = []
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
                row_groups.extend(self._extract_pptx_tables(xml, slide_no=slide_no, context_text=text[:300]))
        if not blocks:
            blocks = [ParseBlock(text=f"[No extractable text in {p.name}]", section_header=p.name)]
        tables, schema_blocks = tables_from_row_groups(
            row_groups,
            name_prefix=name_prefix,
            extraction_method="pptx",
        )
        blocks.extend(schema_blocks)
        return ParseResult(
            blocks=blocks,
            tables=tables,
            warning=f"Basic slide extraction used for {p.name}.",
        )

    @staticmethod
    def _extract_pptx_tables(xml: str, *, slide_no: int, context_text: str) -> list[dict[str, Any]]:
        ns = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
        try:
            root = ET.fromstring(xml)
        except Exception:
            return []
        groups: list[dict[str, Any]] = []
        for idx, tbl in enumerate(root.findall(f".//{ns}tbl"), start=1):
            rows: list[list[str]] = []
            for tr in tbl.findall(f"{ns}tr"):
                row: list[str] = []
                for tc in tr.findall(f"{ns}tc"):
                    parts: list[str] = []
                    for paragraph in tc.findall(f".//{ns}p"):
                        para_text = "".join(
                            str(item.text or "") for item in paragraph.findall(f".//{ns}t")
                        ).strip()
                        if para_text:
                            parts.append(para_text)
                    cell_text = " ".join(parts).strip()
                    try:
                        span = max(1, min(20, int(tc.get("gridSpan") or 1)))
                    except Exception:
                        span = 1
                    row.append(cell_text)
                    if span > 1:
                        row.extend([""] * (span - 1))
                if any(str(cell).strip() for cell in row):
                    rows.append(row)
            if rows:
                groups.append({
                    "rows": rows,
                    "page_number": slide_no,
                    "label": f"slide{slide_no}_table{idx}",
                    "context_text": context_text,
                    "extraction_method": "pptx",
                })
        return groups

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
        blocks = self._parse_plain_text(text)
        pipe_tables, pipe_schema_blocks = extract_pipe_tables_from_blocks(blocks, name_prefix=name_prefix)
        blocks.extend(pipe_schema_blocks)
        row_groups = self._extract_odt_tables(xml)
        odt_tables, odt_schema_blocks = tables_from_row_groups(
            row_groups,
            name_prefix=name_prefix,
            extraction_method="odt",
        )
        known = {repr(t.get("columns")) + repr(t.get("rows")) for t in pipe_tables}
        tables = list(pipe_tables)
        for table, schema_block in zip(odt_tables, odt_schema_blocks):
            signature = repr(table.get("columns")) + repr(table.get("rows"))
            if signature in known:
                continue
            known.add(signature)
            tables.append(table)
            blocks.append(schema_block)
        return ParseResult(
            blocks=blocks,
            tables=tables,
            warning=f"Basic extraction used for {p.name}.",
        )

    @staticmethod
    def _bounded_repeat(value: Any, *, limit: int) -> int:
        try:
            repeat = int(str(value or 1))
        except Exception:
            repeat = 1
        return max(1, min(limit, repeat))

    def _extract_odt_tables(self, xml: str) -> list[dict[str, Any]]:
        table_ns = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
        text_ns = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
        row_tag = f"{{{table_ns}}}table-row"
        cell_tags = {f"{{{table_ns}}}table-cell", f"{{{table_ns}}}covered-table-cell"}
        try:
            root = ET.fromstring(xml)
        except Exception:
            return []
        groups: list[dict[str, Any]] = []
        row_limit = max_table_rows()
        col_limit = max_table_columns()
        for table_no, table_el in enumerate(root.iter(f"{{{table_ns}}}table"), start=1):
            table_name = str(table_el.get(f"{{{table_ns}}}name") or "").strip()
            rows: list[list[str]] = []
            for row_el in table_el.iter(row_tag):
                repeat_rows = self._bounded_repeat(row_el.get(f"{{{table_ns}}}number-rows-repeated"), limit=row_limit)
                cells: list[str] = []
                for cell in list(row_el):
                    if cell.tag not in cell_tags:
                        continue
                    repeat_cols = self._bounded_repeat(cell.get(f"{{{table_ns}}}number-columns-repeated"), limit=col_limit)
                    paragraphs = cell.findall(f".//{{{text_ns}}}p")
                    if paragraphs:
                        cell_text = " ".join(
                            " ".join("".join(p.itertext()).split()) for p in paragraphs
                        ).strip()
                    else:
                        cell_text = " ".join("".join(cell.itertext()).split())
                    for _ in range(min(repeat_cols, max(1, col_limit - len(cells)))):
                        cells.append(cell_text)
                        if len(cells) >= col_limit:
                            break
                    if len(cells) >= col_limit:
                        break
                if any(str(value).strip() for value in cells):
                    for _ in range(repeat_rows):
                        rows.append(list(cells))
                        if len(rows) >= row_limit:
                            break
                if len(rows) >= row_limit:
                    break
            if rows:
                label = re.sub(r"[^A-Za-z0-9_]+", "_", table_name).strip("_") or f"table_{table_no}"
                groups.append({
                    "rows": rows,
                    "page_number": 0,
                    "label": label,
                    "context_text": table_name,
                    "extraction_method": "odt",
                })
        return groups

    def _extract_rtf_tables(self, raw: str, *, name_prefix: str) -> tuple[list[dict[str, Any]], list[Any]]:
        groups: list[dict[str, Any]] = []
        current: list[list[str]] = []
        for chunk in re.split(r"\\row\b", raw):
            if "\\trowd" not in chunk:
                if current:
                    groups.append({"rows": list(current), "page_number": 0, "label": f"rtf_table_{len(groups) + 1}", "extraction_method": "rtf"})
                    current = []
                continue
            cells: list[str] = []
            for piece in re.split(r"\\cell\b", chunk):
                text = " ".join(self._strip_rtf(piece).split())
                if text:
                    cells.append(text)
            if len(cells) >= 2:
                current.append(cells)
            elif current:
                groups.append({"rows": list(current), "page_number": 0, "label": f"rtf_table_{len(groups) + 1}", "extraction_method": "rtf"})
                current = []
        if current:
            groups.append({"rows": list(current), "page_number": 0, "label": f"rtf_table_{len(groups) + 1}", "extraction_method": "rtf"})
        return tables_from_row_groups(
            groups,
            name_prefix=name_prefix,
            extraction_method="rtf",
        )
