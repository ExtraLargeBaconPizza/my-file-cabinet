from __future__ import annotations

import json
import zipfile
from pathlib import Path

from backend.ingestion.indexer import LocalEmbedder
from backend.ingestion.parsers.document_parser import DocumentParser
from backend.ingestion.parsers.table_extract import extract_pipe_tables
from backend.ingestion.service import ingest_file
from backend.storage.duckdb_store import init_duckdb, open_duckdb
from backend.storage.lancedb_store import init_lancedb
from backend.storage.sqlite_store import init_sqlite


def test_pipe_table_extraction_supports_gfm_and_delimiter_grids():
    markdown = (
        "| Name | Amount | Date |\n"
        "| --- | ---: | --- |\n"
        "| Alpha | 100 | 2024-01-02 |\n"
        "| Beta | 200 | 2024-02-03 |\n"
    )
    tables = extract_pipe_tables(markdown, name_prefix="sample")
    assert len(tables) == 1
    table = tables[0]
    assert table["columns"] == ["name", "amount", "date"]
    assert len(table["rows"]) == 2
    assert table["rows"][0]["name"] == "Alpha"
    assert table["rows"][0]["amount"] == 100

    delimiter_grid = (
        "Table:\n"
        " | 2004 | 2003 | 2002\n"
        "net sales | $ 8279 | $ 6207 | $ 5742\n"
        "cost of sales | 6020 | 4499 | 4139\n"
    )
    grid_tables = extract_pipe_tables(delimiter_grid, name_prefix="fin")
    assert len(grid_tables) == 1
    assert len(grid_tables[0]["rows"]) == 2
    assert grid_tables[0]["rows"][0]["item"] == "net sales"
    assert grid_tables[0]["rows"][0]["c_2004"] == 8279


def test_document_parser_html_and_markdown_tables(tmp_path: Path):
    html = """
    <html><body>
      <h1>Report</h1>
      <p>Summary text about quarterly results.</p>
      <table>
        <tr><th>Region</th><th>Sales</th></tr>
        <tr><td>North</td><td>10</td></tr>
        <tr><td>South</td><td>20</td></tr>
      </table>
    </body></html>
    """
    html_path = tmp_path / "report.html"
    html_path.write_text(html, encoding="utf-8")
    res = DocumentParser().parse(str(html_path))
    assert res.tables
    assert any(t["columns"] == ["region", "sales"] for t in res.tables)
    assert any("quarterly results" in b.text for b in res.blocks)
    assert any("Table Schema" in b.section_header for b in res.blocks)

    md_path = tmp_path / "notes.md"
    md_path.write_text("# Notes\n\n| Col A | Col B |\n|---|---|\n| x | y |\n| z | w |\n", encoding="utf-8")
    res2 = DocumentParser().parse(str(md_path))
    assert res2.tables and res2.tables[0]["columns"] == ["col_a", "col_b"]
    assert res2.tables[0]["extraction_method"] == "text_pipe"


def test_document_parser_docx_extracts_paragraphs_and_tables(tmp_path: Path):
    import docx

    doc = docx.Document()
    doc.add_heading("Clause 4 - Payment", level=1)
    doc.add_paragraph("Payment is due in thirty days from receipt of invoice.")
    table = doc.add_table(rows=3, cols=2)
    data = [["Item", "Fee"], ["Audit", "1200"], ["Review", "800"]]
    for r, row in enumerate(data):
        for c, value in enumerate(row):
            table.cell(r, c).text = value
    path = tmp_path / "contract.docx"
    doc.save(str(path))

    res = DocumentParser().parse(str(path))
    assert any("thirty days" in b.text for b in res.blocks)
    assert res.tables
    assert res.tables[0]["columns"] == ["item", "fee"]
    assert len(res.tables[0]["rows"]) == 2
    assert res.tables[0]["rows"][0]["fee"] == 1200
    assert res.tables[0]["context_text"] == "Clause 4 - Payment"
    assert res.tables[0]["extraction_method"] == "docx"


def test_document_parser_pptx_extracts_table(tmp_path: Path):
    slide_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
           xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
      <p:cSld><p:spTree>
        <p:sp><p:txBody><a:p><a:r><a:t>Quarterly Results</a:t></a:r></a:p></p:txBody></p:sp>
        <p:graphicFrame><a:graphic><a:graphicData><a:tbl>
          <a:tr><a:tc><a:txBody><a:p><a:r><a:t>Quarter</a:t></a:r></a:p></a:txBody></a:tc>
                <a:tc><a:txBody><a:p><a:r><a:t>Revenue</a:t></a:r></a:p></a:txBody></a:tc></a:tr>
          <a:tr><a:tc><a:txBody><a:p><a:r><a:t>Q1</a:t></a:r></a:p></a:txBody></a:tc>
                <a:tc><a:txBody><a:p><a:r><a:t>100</a:t></a:r></a:p></a:txBody></a:tc></a:tr>
          <a:tr><a:tc><a:txBody><a:p><a:r><a:t>Q2</a:t></a:r></a:p></a:txBody></a:tc>
                <a:tc><a:txBody><a:p><a:r><a:t>150</a:t></a:r></a:p></a:txBody></a:tc></a:tr>
        </a:tbl></a:graphicData></a:graphic></p:graphicFrame>
      </p:spTree></p:cSld>
    </p:sld>"""
    path = tmp_path / "deck.pptx"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("ppt/slides/slide1.xml", slide_xml)

    res = DocumentParser().parse(str(path))
    assert res.tables
    table = res.tables[0]
    assert table["columns"] == ["quarter", "revenue"]
    assert table["rows"][1]["revenue"] == 150
    assert table["page_number"] == 1
    assert table["extraction_method"] == "pptx"


def test_document_parser_odt_extracts_table(tmp_path: Path):
    content_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <office:document-content
      xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
      xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
      xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
      <office:body><office:text>
        <text:p>Budget summary</text:p>
        <table:table table:name="Budget">
          <table:table-row>
            <table:table-cell><text:p>Category</text:p></table:table-cell>
            <table:table-cell><text:p>Amount</text:p></table:table-cell>
          </table:table-row>
          <table:table-row>
            <table:table-cell><text:p>Rent</text:p></table:table-cell>
            <table:table-cell><text:p>1200</text:p></table:table-cell>
          </table:table-row>
          <table:table-row>
            <table:table-cell><text:p>Travel</text:p></table:table-cell>
            <table:table-cell><text:p>300</text:p></table:table-cell>
          </table:table-row>
        </table:table>
      </office:text></office:body>
    </office:document-content>"""
    path = tmp_path / "budget.odt"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("content.xml", content_xml)

    res = DocumentParser().parse(str(path))
    assert res.tables
    table = res.tables[0]
    assert table["columns"] == ["category", "amount"]
    assert table["rows"][0]["amount"] == 1200
    assert table["extraction_method"] == "odt"


def test_document_parser_rtf_extracts_simple_table(tmp_path: Path):
    rtf = (
        "{\\rtf1\\ansi\n"
        "{\\trowd Item\\cell Fee\\cell\\row}\n"
        "{\\trowd Audit\\cell 1200\\cell\\row}\n"
        "{\\trowd Review\\cell 800\\cell\\row}\n"
        "\\par Supporting note}"
    )
    path = tmp_path / "fees.rtf"
    path.write_text(rtf, encoding="utf-8")
    res = DocumentParser().parse(str(path))
    assert res.tables
    table = res.tables[0]
    assert table["columns"] == ["item", "fee"]
    assert len(table["rows"]) == 2
    assert table["rows"][0]["fee"] == 1200


def test_text_pipe_tables_are_ingested_into_duckdb_with_document_scope(tmp_path: Path):
    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    lance_dir = tmp_path / "lancedb"
    init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    init_lancedb(lance_dir)
    docs = tmp_path / "accounting" / "docs"
    docs.mkdir(parents=True)
    first = docs / "statement_a.txt"
    first.write_text(
        "Document: statement A\n\nTable:\n"
        " | 2024 | 2023\n"
        "Revenue | 100 | 90\n"
        "Cost | 40 | 35\n",
        encoding="utf-8",
    )
    second = docs / "statement_b.txt"
    second.write_text(
        "Document: statement B\n\nTable:\n"
        " | 2024 | 2023\n"
        "Revenue | 500 | 450\n"
        "Cost | 210 | 190\n",
        encoding="utf-8",
    )
    results = []
    for path in (first, second):
        result = ingest_file(
            path,
            sqlite_path=sqlite_path,
            duckdb_path=duck_path,
            lancedb_dir=lance_dir,
            watched_roots=[str(docs)],
            embedder=LocalEmbedder(),
        )
        results.append(result)
        assert result["status"] in {"indexed", "warning"}, result
        assert result["tables"] == 1
    with open_duckdb(duck_path) as conn:
        rows = conn.execute(
            "SELECT file_path, table_name, dataset_id, dataset_root, source_kind, extraction_method, page_number "
            "FROM tabular_files ORDER BY file_path"
        ).fetchall()
        assert len(rows) == 2
        dataset_ids = {row[2] for row in rows}
        assert len(dataset_ids) == 2
        for file_path, table_name, dataset_id, dataset_root, source_kind, extraction_method, page_number in rows:
            assert Path(dataset_root).resolve() == Path(file_path).resolve()
            assert source_kind == "document_extracted"
            assert extraction_method == "text_pipe"
            assert page_number == 0
            data = conn.execute(
                f'SELECT item, c_2024 FROM "{table_name}" WHERE item = \'Revenue\''
            ).fetchall()
            assert len(data) == 1
            assert data[0][1] in (100, 500)
    from backend.storage.lancedb_store import connect_lancedb

    db = connect_lancedb(lance_dir)
    frame = db.open_table("chunks").to_pandas()
    assert any("Table Schema" in str(value) for value in frame["section_header"].tolist())


def _draw_table_page(doc, page, rows, *, xs, ys, fontsize=10):
    import pymupdf as fitz

    for xx in xs:
        page.draw_line(fitz.Point(xx, ys[0]), fitz.Point(xx, ys[-1]), color=(0, 0, 0))
    for yy in ys:
        page.draw_line(fitz.Point(xs[0], yy), fitz.Point(xs[-1], yy), color=(0, 0, 0))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            page.insert_text((xs[c] + 4, ys[r] + 20), str(value), fontsize=fontsize)


def test_document_parser_pdf_table_finder(tmp_path: Path):
    import pymupdf as fitz

    pdf = tmp_path / "statement.pdf"
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    rows = [["Year", "Revenue", "Profit"], ["2023", "100", "20"], ["2024", "150", "30"], ["2025", "200", "50"]]
    _draw_table_page(doc, page, rows, xs=[40, 180, 280, 360], ys=[50, 80, 110, 140, 170])
    doc.save(str(pdf))
    doc.close()

    res = DocumentParser().parse(str(pdf))
    assert res.tables
    table = res.tables[0]
    assert table["columns"] == ["year", "revenue", "profit"]
    assert len(table["rows"]) == 3
    assert table["page_number"] == 1
    assert table["extraction_method"] == "pdf_lines"
    assert any("Table Schema" in b.section_header for b in res.blocks)


def test_document_parser_pdf_merges_multipage_table(tmp_path: Path):
    import pymupdf as fitz

    pdf = tmp_path / "multipage.pdf"
    doc = fitz.open()
    pages = [
        [["Year", "Revenue", "Profit"], ["2023", "100", "20"], ["2024", "150", "30"]],
        [["Year", "Revenue", "Profit"], ["2025", "200", "50"], ["2026", "250", "70"]],
    ]
    for rows in pages:
        page = doc.new_page(width=400, height=300)
        _draw_table_page(doc, page, rows, xs=[40, 180, 280, 360], ys=[50, 80, 110, 140])
    doc.save(str(pdf))
    doc.close()

    res = DocumentParser().parse(str(pdf))
    assert len(res.tables) == 1
    table = res.tables[0]
    assert table["page_number"] == 1
    assert table["page_end"] == 2
    assert len(table["rows"]) == 4
    assert table["rows"][-1]["year"] == 2026


def test_document_parser_pdf_borderless_text_table(tmp_path: Path):
    import pymupdf as fitz

    pdf = tmp_path / "borderless.pdf"
    doc = fitz.open()
    page = doc.new_page(width=420, height=260)
    page.insert_text((50, 40), "Quarterly revenue by region", fontsize=11)
    rows = [("Region", "Q1", "Q2"), ("North", "100", "120"), ("South", "80", "90"), ("West", "60", "75")]
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            page.insert_text((50 + c * 140, 80 + r * 24), value, fontsize=10)
    doc.save(str(pdf))
    doc.close()

    res = DocumentParser().parse(str(pdf))
    if res.tables:
        table = res.tables[0]
        assert len(table["columns"]) >= 3
        assert table["extraction_method"] in {"pdf_lines", "pdf_text"}
        assert len(table["rows"]) >= 2


def test_pdf_table_worker_fault_is_isolated(monkeypatch, tmp_path: Path):
    import subprocess
    from backend.ingestion.parsers import document_parser as dp

    calls = {}

    def fake_run(cmd, **kwargs):
        calls["cmd"] = cmd
        stdout = json.dumps({
            "page": 2,
            "index": 1,
            "rows": [["A", "B"], ["1", "2"]],
            "bbox": [0, 0, 10, 10],
            "context_text": "Sample table",
            "extraction_method": "pdf_lines",
        }) + "\n"
        return subprocess.CompletedProcess(cmd, -1073741819, stdout=stdout, stderr="")

    monkeypatch.setattr(dp.subprocess, "run", fake_run)
    groups, warnings = dp.DocumentParser._extract_pdf_tables_isolated(tmp_path / "bad.pdf")
    assert calls["cmd"][0]
    assert len(groups) == 1
    assert groups[0]["page_number"] == 2
    assert groups[0]["rows"][0] == ["A", "B"]
    assert groups[0]["context_text"] == "Sample table"
    assert warnings and "stopped early" in warnings[0]


def _ocr_box(x0, y0, x1, y1, text, confidence=0.99):
    return {
        "box": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "text": text,
        "confidence": confidence,
    }


def test_extract_ocr_tables_reconstructs_rows_from_boxes():
    from backend.ingestion.parsers.table_extract import extract_ocr_tables

    lines = [
        _ocr_box(10, 10, 80, 24, "Region"),
        _ocr_box(200, 10, 240, 24, "Q1"),
        _ocr_box(320, 10, 360, 24, "Q2"),
        _ocr_box(10, 40, 80, 54, "North"),
        _ocr_box(200, 40, 250, 54, "100"),
        _ocr_box(320, 40, 370, 54, "120"),
        _ocr_box(10, 70, 80, 84, "South"),
        _ocr_box(200, 70, 250, 84, "80"),
        _ocr_box(320, 70, 370, 84, "90"),
    ]
    tables, schema = extract_ocr_tables(
        lines,
        page_number=3,
        name_prefix="scan",
        extraction_method="pdf_ocr",
    )
    assert tables
    table = tables[0]
    assert table["columns"] == ["region", "q1", "q2"]
    assert table["page_number"] == 3
    assert table["extraction_method"] == "pdf_ocr"
    assert table["rows"][0]["region"] == "North"
    assert table["rows"][0]["q1"] == 100
    assert schema and "Table Schema" in schema[0].section_header


def test_image_parser_emits_ocr_table(tmp_path: Path, monkeypatch):
    from PIL import Image
    from backend.ingestion import ocr as ocr_module
    from backend.ingestion.parsers.image_parser import ImageParser

    path = tmp_path / "table.png"
    Image.new("RGB", (400, 200), color="white").save(path)
    lines = [
        _ocr_box(10, 10, 80, 24, "Region"),
        _ocr_box(200, 10, 240, 24, "Q1"),
        _ocr_box(320, 10, 360, 24, "Q2"),
        _ocr_box(10, 40, 80, 54, "North"),
        _ocr_box(200, 40, 250, 54, "100"),
        _ocr_box(320, 40, 370, 54, "120"),
        _ocr_box(10, 70, 80, 84, "South"),
        _ocr_box(200, 70, 250, 84, "80"),
        _ocr_box(320, 70, 370, 84, "90"),
    ]
    monkeypatch.setattr(
        ocr_module,
        "ocr_image",
        lambda source: ocr_module.OcrResult(
            text="Region Q1 Q2 North 100 120 South 80 90",
            backend="rapidocr",
            lines=lines,
        ),
    )
    res = ImageParser().parse(str(path))
    assert res.tables
    assert res.tables[0]["rows"][1]["region"] == "South"
    assert any("Table Schema" in block.section_header for block in res.blocks)


def test_pdf_low_quality_page_uses_ocr_table_lines(tmp_path: Path, monkeypatch):
    from pypdf import PdfWriter
    from backend.ingestion.parsers import document_parser as dp_module
    from backend.ingestion.parsers.document_parser import DocumentParser

    pdf = tmp_path / "scanned.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    with pdf.open("wb") as fh:
        writer.write(fh)
    lines = [
        _ocr_box(10, 10, 80, 24, "Region"),
        _ocr_box(200, 10, 240, 24, "Q1"),
        _ocr_box(320, 10, 360, 24, "Q2"),
        _ocr_box(10, 40, 80, 54, "North"),
        _ocr_box(200, 40, 250, 54, "100"),
        _ocr_box(320, 40, 370, 54, "120"),
        _ocr_box(10, 70, 80, 84, "South"),
        _ocr_box(200, 70, 250, 84, "80"),
        _ocr_box(320, 70, 370, 84, "90"),
    ]
    monkeypatch.setattr(dp_module.ocr_module, "is_ocr_available", lambda: True)
    monkeypatch.setattr(
        dp_module.ocr_module,
        "render_pdf_pages_ocr",
        lambda path, pages, max_pages=200, include_lines=False: (
            ({1: "Region Q1 Q2 North 100 120 South 80 90"}, {1: lines}, [])
            if include_lines
            else ({1: "Region Q1 Q2 North 100 120 South 80 90"}, [])
        ),
    )
    res = DocumentParser().parse(str(pdf))
    assert res.metadata["ocr_pages"] == 1
    assert res.tables
    table = res.tables[0]
    assert table["extraction_method"] == "pdf_ocr"
    assert table["page_number"] == 1
    assert table["rows"][0]["region"] == "North"


def test_pipe_table_recognizes_value_columns_and_unit_notes():
    text = (
        "Table:\n"
        " | ( in millions )\n"
        "2002 net revenue | $ 922.9\n"
        "deferred fuel cost revisions | 59.1\n"
        "asset retirement obligation | 8.2\n"
    )
    tables = extract_pipe_tables(text, name_prefix="etr")
    assert len(tables) == 1
    table = tables[0]
    assert table["columns"] == ["item", "value"]
    assert table["rows"][0]["item"] == "2002 net revenue"
    assert table["rows"][0]["value"] == 922.9
    assert "in millions" in table["context_text"]

    years = (
        "Table:\n"
        " | 2019 | 2018\n"
        "Operating income | 13000 | 12000\n"
        "Net sales | 39000 | 38000\n"
    )
    year_tables = extract_pipe_tables(years, name_prefix="stmt")
    assert year_tables[0]["columns"] == ["item", "c_2019", "c_2018"]
    assert year_tables[0]["rows"][0]["item"] == "Operating income"


def test_rows_to_table_rejects_pdf_noise_without_two_numeric_columns():
    from backend.ingestion.parsers.table_extract import rows_to_table

    rows = [
        ["Inspection item", "Status", "Note"],
        ["Roof", "OK", "x"],
        ["Plumbing", "OK", "x"],
    ]
    assert rows_to_table(rows, "noise", min_data_rows=2, min_numeric_columns=2) is None

    financial = [
        ["Item", "2024", "2023"],
        ["Revenue", "100", "90"],
        ["Cost", "40", "35"],
    ]
    table = rows_to_table(financial, "statement", min_data_rows=2, min_numeric_columns=2)
    assert table is not None
    assert table["rows"][0]["c_2024"] == 100


def _pipe_table_with_context(raw: str):
    from backend.ingestion.parsers.table_extract import extract_pipe_tables

    return extract_pipe_tables(raw, name_prefix="ctx")


def test_pipe_tables_include_preceding_context_and_row_labels():
    raw = (
        "total purchase commitments are as follows: .\n\n"
        "Table:\n"
        " | ( in thousands )\n"
        "2010 | $ 6951\n"
        "2011 | 5942\n"
        "thereafter | 25048\n"
    )
    tables = _pipe_table_with_context(raw)
    assert tables
    table = tables[0]
    assert "purchase commitments" in table["context_text"]
    assert "2010" in table["row_labels"]
    assert "thereafter" in table["row_labels"]


def test_rows_to_table_combines_stacked_header_rows():
    from backend.ingestion.parsers.table_extract import rows_to_table

    rows = [
        ["", "Derivatives", ""],
        ["Item", "Notional", "Fair value"],
        ["Contract A", "1,000", "200"],
        ["Contract B", "2,000", "350"],
    ]
    table = rows_to_table(rows, "stacked")
    assert table is not None
    assert table["columns"] == ["item", "derivatives_notional", "fair_value"]
    assert table["rows"][0]["derivatives_notional"] == 1000
