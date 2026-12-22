from __future__ import annotations

import json
from pathlib import Path

from backend.ingestion.parsers.json_parser import JsonParser


def test_geojson_parser_creates_feature_table_and_schema_card(tmp_path: Path):
    geo = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"UNIQUEID": "ZN00000664", "ZONE_CODE": "O1", "CONS_DATE": "June 25, 2008", "ZNAME_EN": "Open Space Zones"}, "geometry": {"type": "Polygon", "coordinates": []}},
            {"type": "Feature", "properties": {"UNIQUEID": "ZN00001632", "ZONE_CODE": "R5", "CONS_DATE": "June 25, 2008", "ZNAME_EN": "Residential Zones"}, "geometry": {"type": "Polygon", "coordinates": []}},
        ],
    }
    path = tmp_path / "zoning.geojson"
    path.write_text(json.dumps(geo), encoding="utf-8")
    res = JsonParser().parse(str(path))
    assert len(res.tables) == 1
    table = res.tables[0]
    assert len(table["rows"]) == 2
    assert {"uniqueid", "zone_code", "cons_date", "zname_en"}.issubset(set(table["columns"]))
    assert table["rows"][0]["zone_code"] == "O1"
    assert any(b.section_header.startswith("Table Schema") for b in res.blocks)
