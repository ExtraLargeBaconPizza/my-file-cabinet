from __future__ import annotations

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

    delimiter_grid = (
        "Table:\n"
        " | 2004 | 2003 | 2002\n"
        "net sales | $ 8279 | $ 6207 | $ 5742\n"
        "cost of sales | 6020 | 4499 | 4139\n"
    )
    grid_tables = extract_pipe_tables(delimiter_grid, name_prefix="fin")
    assert len(grid_tables) == 1
    assert len(grid_tables[0]["rows"]) == 2
    assert grid_tables[0]["rows"][0]["col"] == "net sales"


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

    md_path = tmp_path / "notes.md"
    md_path.write_text("# Notes\n\n| Col A | Col B |\n|---|---|\n| x | y |\n| z | w |\n", encoding="utf-8")
    res2 = DocumentParser().parse(str(md_path))
    assert res2.tables and res2.tables[0]["columns"] == ["col_a", "col_b"]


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


def test_document_parser_pdf_table_finder(tmp_path: Path):
    try:
        import pymupdf as fitz
    except Exception:
        import fitz  # type: ignore

    pdf = tmp_path / "statement.pdf"
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    xs = [40, 180, 280, 360]
    ys = [50, 80, 110, 140, 170]
    for xx in xs:
        page.draw_line(fitz.Point(xx, ys[0]), fitz.Point(xx, ys[-1]), color=(0, 0, 0))
    for yy in ys:
        page.draw_line(fitz.Point(xs[0], yy), fitz.Point(xs[-1], yy), color=(0, 0, 0))
    rows = [["Year", "Revenue", "Profit"], ["2023", "100", "20"], ["2024", "150", "30"], ["2025", "200", "50"]]
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            page.insert_text((xs[c] + 4, ys[r] + 20), value, fontsize=10)
    doc.save(str(pdf))
    doc.close()

    res = DocumentParser().parse(str(pdf))
    assert res.tables
    table = res.tables[0]
    assert table["columns"] == ["year", "revenue", "profit"]
    assert len(table["rows"]) == 3
    assert any("Table Schema" in b.section_header for b in res.blocks)


def test_text_pipe_table_is_ingested_into_duckdb(tmp_path: Path):
    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    lance_dir = tmp_path / "lancedb"
    init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    init_lancedb(lance_dir)
    docs = tmp_path / "accounting" / "docs"
    docs.mkdir(parents=True)
    text_path = docs / "statement.txt"
    text_path.write_text(
        "Document: statement\n\nTable:\n"
        " | 2024 | 2023\n"
        "Revenue | 100 | 90\n"
        "Cost | 40 | 35\n",
        encoding="utf-8",
    )
    res = ingest_file(
        text_path,
        sqlite_path=sqlite_path,
        duckdb_path=duck_path,
        lancedb_dir=lance_dir,
        watched_roots=[str(docs)],
        embedder=LocalEmbedder(),
    )
    assert res["status"] in {"indexed", "warning"}, res
    assert res["tables"] == 1
    with open_duckdb(duck_path) as conn:
        names = [r[0] for r in conn.execute("SELECT table_name FROM tabular_files").fetchall()]
        assert len(names) == 1
        rows = conn.execute(f'SELECT * FROM "{names[0]}"').fetchall()
        assert len(rows) == 2


def test_geojson_parser_creates_feature_table_and_schema_card(tmp_path: Path):
    from backend.ingestion.parsers.json_parser import JsonParser

    geo = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"UNIQUEID": "ZN00000664", "ZONE_CODE": "O1", "CONS_DATE": "June 25, 2008", "ZNAME_EN": "Open Space Zones"}, "geometry": {"type": "Polygon", "coordinates": []}},
            {"type": "Feature", "properties": {"UNIQUEID": "ZN00001632", "ZONE_CODE": "R5", "CONS_DATE": "June 25, 2008", "ZNAME_EN": "Residential Zones"}, "geometry": {"type": "Polygon", "coordinates": []}},
        ],
    }
    path = tmp_path / "zoning.geojson"
    path.write_text(__import__("json").dumps(geo), encoding="utf-8")
    res = JsonParser().parse(str(path))
    assert len(res.tables) == 1
    table = res.tables[0]
    assert len(table["rows"]) == 2
    assert {"uniqueid", "zone_code", "cons_date", "zname_en"}.issubset(set(table["columns"]))
    assert table["rows"][0]["zone_code"] == "O1"
    assert any(b.section_header.startswith("Table Schema") for b in res.blocks)


def test_pdf_table_worker_fault_is_isolated(monkeypatch, tmp_path: Path):
    import json
    import subprocess
    from backend.ingestion.parsers import document_parser as dp

    calls = {}

    def fake_run(cmd, **kwargs):
        calls["cmd"] = cmd
        stdout = json.dumps({"page": 2, "index": 1, "rows": [["A", "B"], ["1", "2"]]}) + "\n"
        return subprocess.CompletedProcess(cmd, -1073741819, stdout=stdout, stderr="")

    monkeypatch.setattr(dp.subprocess, "run", fake_run)
    groups, warnings = dp.DocumentParser._extract_pdf_tables_isolated(tmp_path / "bad.pdf")
    assert calls["cmd"][0]
    assert len(groups) == 1 and groups[0][0][0] == ["A", "B"]
    assert warnings and "native table engine stopped early" in warnings[0]
