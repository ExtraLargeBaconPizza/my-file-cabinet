from __future__ import annotations

import csv
import re
from numbers import Number
import warnings
from pathlib import Path
from typing import Any

import pandas as pd

from .base import BaseParser, ParseBlock, ParseResult


_DATE_LIKE_RE = re.compile(
    r"^\s*(?:"
    r"\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?(?:[T\s].*)?"
    r"|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}(?:[T\s].*)?"
    r"|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}(?:[T\s].*)?"
    r")\s*$"
)


def infer_datetime_range(series: pd.Series) -> dict[str, str] | None:
    values = series.dropna()
    if values.empty:
        return None
    sample = [str(v) for v in values.head(25).tolist()]
    date_like = sum(1 for v in sample if _DATE_LIKE_RE.match(v))
    if date_like < max(1, len(sample) // 2):
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            try:
                dt = pd.to_datetime(values, errors="coerce", format="mixed")
            except (TypeError, ValueError):
                dt = pd.to_datetime(values, errors="coerce")
        dt = dt.dropna()
        if dt.empty:
            return None
        return {"min": dt.min().isoformat(), "max": dt.max().isoformat()}
    except Exception:
        return None


def sanitize_identifier(name: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_]+", "_", str(name).strip())
    name = re.sub(r"_+", "_", name).strip("_")
    if not name:
        name = "col"
    if name[0].isdigit():
        name = "c_" + name
    return name.lower()[:63]


def _read_text_sample(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()[:131072]
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace"), "latin-1"


def _sniff_delimiter(text: str, default: str = ",") -> str:
    try:
        sample = "\n".join(text.splitlines()[:30])
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        return str(dialect.delimiter or default)
    except Exception:
        return default


def _duckdb_type_for_series(series: pd.Series, dtype_name: str) -> str:
    name = str(dtype_name or "").lower()
    if "bool" in name:
        return "BOOLEAN"
    if "int" in name or "uint" in name:
        return "BIGINT"
    if "float" in name:
        return "DOUBLE"
    if "datetime" in name:
        return "TIMESTAMP"
    values = [value for value in series.dropna().head(100).tolist() if value is not None]
    if not values:
        return "VARCHAR"
    if all(isinstance(value, bool) or type(value).__name__ == "bool_" for value in values):
        return "BOOLEAN"
    if all(isinstance(value, Number) and not isinstance(value, bool) for value in values):
        if all(float(value).is_integer() for value in values):
            return "BIGINT"
        return "DOUBLE"
    return "VARCHAR"


class TabularParser(BaseParser):
    extensions = (".xlsx", ".xls", ".ods", ".csv", ".tsv", ".parquet")

    def parse(self, path: str, *, virtual_path: str | None = None) -> ParseResult:
        p = Path(path)
        ext = p.suffix.lower()
        tables: list[dict[str, Any]] = []
        if ext in {".csv", ".tsv"}:
            text, encoding = _read_text_sample(p)
            sep = "\t" if ext == ".tsv" else _sniff_delimiter(text, ",")
            try:
                df = pd.read_csv(p, sep=sep, encoding=encoding)
            except Exception:
                df = pd.read_csv(p, sep=None, engine="python", encoding=encoding)
            tables.append(self._df_to_table(df, sheet_name=p.stem))
        elif ext == ".parquet":
            df = pd.read_parquet(p)
            tables.append(self._df_to_table(df, sheet_name=p.stem))
        else:
            # xlsx/xls/ods
            engine = None
            if ext == ".xlsx":
                engine = "openpyxl"
            elif ext == ".xls":
                engine = None
            elif ext == ".ods":
                engine = "odf"
            sheets = pd.read_excel(p, sheet_name=None, engine=engine)
            for sheet_name, df in sheets.items():
                tables.append(self._df_to_table(df, sheet_name=str(sheet_name)))

        blocks = [self._schema_card_block(t) for t in tables]
        return ParseResult(blocks=blocks, tables=tables)

    def _df_to_table(self, df: pd.DataFrame, sheet_name: str) -> dict[str, Any]:
        orig_cols = [str(c) for c in df.columns]
        safe_cols = []
        seen = set()
        for c in orig_cols:
            sc = sanitize_identifier(c)
            base = sc
            i = 2
            while sc in seen:
                sc = f"{base}_{i}"
                i += 1
            seen.add(sc)
            safe_cols.append(sc)
        out = df.copy()
        out.columns = safe_cols
        # normalize NaN
        out = out.where(pd.notnull(out), None)
        sample_rows = out.head(3).to_dict(orient="records")
        col_types = {c: str(out[c].dtype) for c in out.columns}
        duckdb_types = {c: _duckdb_type_for_series(out[c], col_types[c]) for c in out.columns}
        original_columns = {safe: original for safe, original in zip(safe_cols, orig_cols)}
        ranges: dict[str, dict[str, Any]] = {}
        for c in out.columns:
            series = out[c].dropna()
            if series.empty:
                continue
            if pd.api.types.is_numeric_dtype(series):
                ranges[c] = {"min": float(series.min()), "max": float(series.max())}
            else:
                dt_range = infer_datetime_range(series)
                if dt_range is not None:
                    ranges[c] = dt_range
        profiles: dict[str, dict[str, Any]] = {}
        total_rows = int(len(out))
        for c in out.columns:
            values = out[c].dropna()
            null_count = max(0, total_rows - int(len(values)))
            profile: dict[str, Any] = {
                "type": duckdb_types.get(c, "VARCHAR"),
                "null_count": null_count,
                "null_ratio": round(null_count / total_rows, 4) if total_rows else 0.0,
            }
            if values.empty:
                profile.update({"distinct_count": 0, "sample_values": []})
            else:
                distinct_source = values if len(values) <= 200000 else values.sample(50000, random_state=0)
                try:
                    distinct_count = int(distinct_source.nunique(dropna=True))
                except Exception:
                    distinct_count = 0
                profile["distinct_count"] = distinct_count
                profile["sample_values"] = [str(v)[:120] for v in values.head(5).tolist()]
                if distinct_count and distinct_count <= 25:
                    try:
                        counts = values.value_counts(dropna=True).head(20)
                        profile["top_values"] = [
                            {"value": str(idx)[:120], "count": int(cnt)}
                            for idx, cnt in counts.items()
                        ]
                    except Exception:
                        pass
            if c in ranges:
                profile["min"] = ranges[c].get("min")
                profile["max"] = ranges[c].get("max")
            profiles[c] = profile
        return {
            "sheet_name": sheet_name,
            "columns": safe_cols,
            "original_columns": original_columns,
            "column_types": col_types,
            "duckdb_types": duckdb_types,
            "row_count": total_rows,
            "sample_rows": sample_rows,
            "ranges": ranges,
            "profiles": profiles,
            "rows": out.to_dict(orient="records"),
        }

    def _schema_card_block(self, table: dict[str, Any]) -> ParseBlock:
        lines = [
            f"Table: {table['sheet_name']}",
            f"Rows: {table['row_count']}",
            "Columns:",
        ]
        original_columns = table.get("original_columns") or {}
        for c in table["columns"]:
            t = table["column_types"].get(c, "unknown")
            original = original_columns.get(c)
            label = f"{c} (source header: {original})" if original and original != c else c
            rng = table["ranges"].get(c)
            if rng:
                lines.append(f"- {label} ({t}) min={rng['min']} max={rng['max']}")
            else:
                lines.append(f"- {label} ({t})")
        lines.append("Sample rows:")
        for row in table["sample_rows"]:
            lines.append(f"- {row}")
        return ParseBlock(text="\n".join(lines), section_header=f"Table Schema: {table['sheet_name']}", page_number=0, metadata={"kind": "table_schema"})
