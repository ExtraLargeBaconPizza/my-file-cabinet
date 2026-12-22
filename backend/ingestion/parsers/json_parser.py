from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .base import BaseParser, ParseBlock, ParseResult
from .tabular_parser import infer_datetime_range, sanitize_identifier


class JsonParser(BaseParser):
    extensions = (".json", ".jsonl", ".ndjson", ".geojson")

    def parse(self, path: str, *, virtual_path: str | None = None) -> ParseResult:
        p = Path(path)
        ext = p.suffix.lower()
        if ext in {".jsonl", ".ndjson"}:
            records = []
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except Exception:
                    records.append({"value": line})
            return self._tabular_or_nested(records, name=p.stem)

        data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        if isinstance(data, list):
            return self._tabular_or_nested(data, name=p.stem)
        if isinstance(data, dict):
            if str(data.get("type", "")).lower() == "featurecollection" and isinstance(data.get("features"), list):
                return self._geojson_features(data, name=p.stem)
            # uniform array in a common key?
            for k, v in data.items():
                if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                    return self._tabular_or_nested(v, name=f"{p.stem}_{k}")
            return self._nested_json(data, name=p.stem)
        return ParseResult(blocks=[ParseBlock(text=str(data), section_header=p.stem)])

    def _geojson_features(self, data: dict[str, Any], name: str) -> ParseResult:
        from .tabular_parser import TabularParser

        features = [f for f in (data.get("features") or []) if isinstance(f, dict)]
        records: list[dict[str, Any]] = []
        lines: list[str] = []
        for idx, feature in enumerate(features):
            props = feature.get("properties") if isinstance(feature.get("properties"), dict) else {}
            geometry = feature.get("geometry") if isinstance(feature.get("geometry"), dict) else {}
            row = dict(props)
            if geometry.get("type"):
                row.setdefault("geometry_type", geometry.get("type"))
            records.append(row)
            parts = [f"{k}={props.get(k)}" for k in sorted(props.keys()) if str(props.get(k, "")).strip()]
            if parts and idx < 10:
                lines.append(f"Feature {idx}: " + ", ".join(parts))
        blocks: list[ParseBlock] = []
        tables: list[dict[str, Any]] = []
        if records:
            df = pd.json_normalize(records)
            if len(df.columns) >= 2 and len(df) >= 1:
                table = TabularParser()._df_to_table(df, name)
                tables.append(table)
                blocks.append(TabularParser()._schema_card_block(table))
        summary_lines = [f"GeoJSON {name}: {len(features)} feature(s)"]
        summary_lines.extend(lines)
        blocks.append(
            ParseBlock(
                text="\n".join(summary_lines),
                section_header=f"GeoJSON features: {name}",
                metadata={"kind": "geojson_features"},
            )
        )
        return ParseResult(blocks=blocks, tables=tables)

    def _tabular_or_nested(self, records: list[Any], name: str) -> ParseResult:
        if records and all(isinstance(r, dict) for r in records):
            # uniform-ish objects -> treat as tabular
            df = pd.json_normalize(records)
            # reuse tabular schema logic
            cols = []
            seen = set()
            for c in df.columns:
                sc = sanitize_identifier(c)
                base = sc
                i = 2
                while sc in seen:
                    sc = f"{base}_{i}"; i += 1
                seen.add(sc); cols.append(sc)
            out = df.copy()
            out.columns = cols
            out = out.where(pd.notnull(out), None)
            table = {
                "sheet_name": name,
                "columns": cols,
                "column_types": {c: str(out[c].dtype) for c in out.columns},
                "row_count": int(len(out)),
                "sample_rows": out.head(3).to_dict(orient="records"),
                "ranges": {},
                "rows": out.to_dict(orient="records"),
            }
            # ranges
            for c in out.columns:
                s = out[c].dropna()
                if s.empty:
                    continue
                if pd.api.types.is_numeric_dtype(s):
                    table["ranges"][c] = {"min": float(s.min()), "max": float(s.max())}
                else:
                    dt_range = infer_datetime_range(s)
                    if dt_range is not None:
                        table["ranges"][c] = dt_range
            lines = [f"Table: {name}", f"Rows: {table['row_count']}", "Columns:"]
            for c in cols:
                rng = table['ranges'].get(c)
                if rng:
                    lines.append(f"- {c} ({table['column_types'][c]}) min={rng['min']} max={rng['max']}")
                else:
                    lines.append(f"- {c} ({table['column_types'][c]})")
            lines.append("Sample rows:")
            for r in table["sample_rows"]:
                lines.append(f"- {r}")
            return ParseResult(blocks=[ParseBlock(text="\n".join(lines), section_header=f"Table Schema: {name}", metadata={"kind":"table_schema"})], tables=[table])
        # Fallback nested/list mixed
        return self._nested_json(records, name=name)

    def _nested_json(self, data: Any, name: str) -> ParseResult:
        lines: list[str] = []

        def walk(value: Any, prefix: str):
            if isinstance(value, dict):
                if not value:
                    lines.append(f"{prefix}: {{}}")
                    return
                for k, v in value.items():
                    walk(v, f"{prefix} -> {k}" if prefix else str(k))
            elif isinstance(value, list):
                if not value:
                    lines.append(f"{prefix}: []")
                    return
                for i, v in enumerate(value):
                    walk(v, f"{prefix}[{i}]")
            else:
                lines.append(f"{prefix}: {value}")

        walk(data, name)
        blocks: list[ParseBlock] = []
        buf: list[str] = []
        buf_chars = 0
        for line in lines:
            if buf and (buf_chars + len(line) + 1 > 2400 or len(buf) >= 60):
                blocks.append(ParseBlock(text="\n".join(buf), section_header=name, metadata={"kind": "json_kv"}))
                buf = []
                buf_chars = 0
            buf.append(line)
            buf_chars += len(line) + 1
        if buf:
            blocks.append(ParseBlock(text="\n".join(buf), section_header=name, metadata={"kind": "json_kv"}))
        # Compact summary block for direct retrieval, bounded to keep one chunk per file.
        summary = json.dumps(data, ensure_ascii=False)
        if len(summary) > 4000:
            summary = summary[:4000] + "..."
        blocks.insert(0, ParseBlock(text=f"{name} JSON summary:\n{summary}", section_header=name, metadata={"kind": "json_summary"}))
        return ParseResult(blocks=blocks)
