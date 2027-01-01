from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


_GENERIC_DIR_NAMES = {
    "docs", "doc", "documents", "document", "data", "dataset", "datasets", "files", "file",
    "csv", "csvs", "xlsx", "excel", "spreadsheets", "sheets", "tables", "table", "exports",
    "export", "downloads", "download", "uploads", "upload", "input", "inputs", "output", "outputs",
    "new folder", "folder", "temp", "tmp", "misc", "shared", "public", "home", "desktop",
}
_GENERIC_COLLECTION_LABEL_TOKENS = {
    "docs", "doc", "documents", "document", "data", "dataset", "datasets", "files", "file",
    "csv", "csvs", "xlsx", "excel", "spreadsheets", "sheets", "tables", "table", "exports",
    "export", "downloads", "download", "uploads", "upload", "input", "inputs", "output", "outputs",
    "folder", "temp", "tmp", "misc", "shared", "public", "record", "records", "fhir", "sample", "open",
}


def _is_generic_label(name: str) -> bool:
    low = re.sub(r"[\s_-]+", " ", str(name or "").strip().lower())
    if not low or low in _GENERIC_DIR_NAMES:
        return True
    if re.fullmatch(r"[\d\s_-]+", low):
        return True
    if low.startswith("new folder"):
        return True
    return False


def collection_label_for_root(root: str | Path) -> str:
    """Return a human-meaningful collection label even for generic folder names."""
    try:
        path = Path(str(root))
    except Exception:
        return str(root or "collection")
    leaf = path.name or str(root)
    if not _is_generic_label(leaf):
        return leaf
    parent = path.parent
    for _ in range(4):
        if not parent or parent == parent.parent:
            break
        name = parent.name or ""
        if name and not _is_generic_label(name):
            return name
        parent = parent.parent
    return leaf or "collection"


def collection_label_tokens(label: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", str(label or "").lower().replace("_", " ").replace("-", " ")))
    return {tok for tok in tokens if len(tok) >= 3 and tok not in _GENERIC_COLLECTION_LABEL_TOKENS}


GENERIC_RELATION_BASES = {
    "id", "name", "date", "time", "value", "code", "description", "desc", "type",
    "status", "address", "city", "state", "zip", "country", "created", "updated",
    "start", "stop", "first", "last", "gender", "birthdate", "deathdate",
}


def _display_path(path: str | Path) -> str:
    raw = str(path)
    if raw.startswith("\\\\?\\"):
        raw = raw[4:]
    try:
        return str(Path(raw).resolve())
    except Exception:
        return os.path.abspath(raw)


def canonical_dataset_root(root: str | Path) -> str:
    return os.path.normcase(_display_path(root)).rstrip("\\/")


def dataset_id_for_root(root: str | Path) -> str:
    digest = hashlib.sha1(canonical_dataset_root(root).encode("utf-8")).hexdigest()[:16]
    return f"ds:{digest}"


def dataset_root_for_file(file_path: str | Path) -> str:
    return _display_path(Path(str(file_path)).parent)


def dataset_root_for_document(file_path: str | Path) -> str:
    return _display_path(Path(str(file_path)))


def make_table_name(file_id: int, sheet_name: str, ordinal: int = 0) -> str:
    import re

    safe = re.sub(r"[^a-zA-Z0-9_]+", "_", str(sheet_name)).strip("_").lower() or "sheet"
    base = f"tbl_{int(file_id)}_{safe[:40]}"
    if ordinal > 0:
        base = f"{base}_{int(ordinal) + 1}"
    return base


def _singular(token: str) -> str:
    tok = str(token or "").lower()
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith(("sses", "ches", "shes", "xes", "zes")):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def _relation_base(name: str) -> str:
    tok = re.sub(r"[^a-z0-9]+", "_", str(name or "").lower()).strip("_")
    if tok.endswith("_id"):
        tok = tok[:-3]
    elif tok.endswith("id") and len(tok) > 3 and tok not in {"valid", "paid"}:
        tok = tok[:-2]
    return _singular(tok)


def _safe_json(value: Any, default: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    try:
        parsed = json.loads(value or "")
        return parsed
    except Exception:
        return default


def decode_table_columns(row: dict[str, Any]) -> dict[str, dict[str, Any]]:
    columns = _safe_json(row.get("columns_json"), {})
    profiles = _safe_json(row.get("profiles_json"), {})
    if not isinstance(columns, dict):
        columns = {}
    if not isinstance(profiles, dict):
        profiles = {}
    out: dict[str, dict[str, Any]] = {}
    for name, meta in columns.items():
        prof = profiles.get(name) if isinstance(profiles.get(name), dict) else {}
        if isinstance(meta, dict):
            merged = {**meta, **prof}
            merged.setdefault("name", name)
        else:
            merged = {"name": name, **prof}
        out[str(name)] = merged
    for name, prof in profiles.items():
        if str(name) not in out and isinstance(prof, dict):
            out[str(name)] = {"name": str(name), **prof}
    return out


def _primary_key_column(columns: dict[str, dict[str, Any]], row_count: int) -> str | None:
    candidates: list[tuple[int, str]] = []
    for name, meta in columns.items():
        distinct = meta.get("distinct_count")
        nulls = meta.get("null_count")
        try:
            distinct_n = int(distinct) if distinct is not None else -1
            null_n = int(nulls) if nulls is not None else 0
        except Exception:
            distinct_n, null_n = -1, 0
        if row_count > 0 and distinct_n >= max(1, int(row_count * 0.95)) and null_n == 0:
            priority = 0 if _relation_base(name) in {"id", _singular(str(meta.get("table_sheet") or ""))} else 1
            if str(name).lower() == "id":
                priority = -1
            candidates.append((priority, str(name)))
    candidates.sort()
    return candidates[0][1] if candidates else None


def infer_relationships(
    *,
    dataset_id: str,
    descriptors: list[dict[str, Any]],
    existing_table_names: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Infer same-dataset join hints from column names and uniqueness profiles."""
    existing_table_names = {str(t).lower() for t in (existing_table_names or set())}
    edges: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    def add_edge(from_table: str, from_col: str, to_table: str, to_col: str, reason: str, confidence: float) -> None:
        if not from_table or not to_table or from_table == to_table:
            return
        key = (from_table, from_col, to_table, to_col)
        if key in edges:
            return
        edges[key] = {
            "dataset_id": dataset_id,
            "from_table": from_table,
            "from_column": from_col,
            "to_table": to_table,
            "to_column": to_col,
            "reason": reason,
            "confidence": round(float(confidence), 3),
        }

    for src in descriptors:
        src_table = str(src.get("table_name") or "")
        if not src_table:
            continue
        src_cols = src.get("columns") or {}
        for dst in descriptors:
            dst_table = str(dst.get("table_name") or "")
            if not dst_table or dst_table == src_table:
                continue
            dst_cols = dst.get("columns") or {}
            if not src_cols or not dst_cols:
                continue
            dst_sheet_base = _singular(re.sub(r"[^a-z0-9]+", "_", str(dst.get("sheet_name") or "").lower()))
            dst_key = _primary_key_column(dst_cols, int(dst.get("row_count") or 0))
            for from_col, from_meta in src_cols.items():
                base = _relation_base(from_col)
                if not base:
                    continue
                if base == dst_sheet_base and dst_key:
                    add_edge(
                        src_table,
                        from_col,
                        dst_table,
                        dst_key,
                        f"column '{from_col}' references table '{dst.get('sheet_name')}' key '{dst_key}'",
                        0.8,
                    )
                if base not in GENERIC_RELATION_BASES:
                    for to_col, to_meta in dst_cols.items():
                        if _relation_base(to_col) == base:
                            # Prefer a key-like target column when one exists.
                            add_edge(
                                src_table,
                                from_col,
                                dst_table,
                                to_col,
                                f"shared identifier column '{base}'",
                                0.65,
                            )
                        elif _relation_base(to_col) == dst_sheet_base and base == dst_sheet_base and dst_key:
                            add_edge(
                                src_table,
                                from_col,
                                dst_table,
                                dst_key,
                                f"column '{from_col}' references table '{dst.get('sheet_name')}' key '{dst_key}'",
                                0.75,
                            )
    # Restrict inserting both-existing edges: callers only need edges touching new tables.
    out = []
    for edge in edges.values():
        if not existing_table_names or edge["from_table"].lower() not in existing_table_names or edge["to_table"].lower() not in existing_table_names:
            out.append(edge)
    return out


def _catalog_column_types(columns_json: Any) -> dict[str, str]:
    parsed = _safe_json(columns_json, {})
    if not isinstance(parsed, dict):
        return {}
    allowed = {"BOOLEAN", "BIGINT", "DOUBLE", "TIMESTAMP", "DATE", "VARCHAR"}
    out: dict[str, str] = {}
    for name, meta in parsed.items():
        col_type = ""
        if isinstance(meta, dict):
            col_type = str(meta.get("type") or "").upper()
        if col_type not in allowed:
            col_type = "VARCHAR"
        out[str(name)] = col_type
    return out


def _insert_tabular_rows(conn, table_name: str, columns: list[str], rows: list[dict[str, Any]], *, stringify: bool) -> None:
    if not rows:
        return
    import pandas as pd

    view = "_mfc_repair_df"
    safe_table = table_name.replace('"', '""')
    if stringify:
        data = [
            [None if (value := row.get(col)) is None else str(value) for col in columns]
            for row in rows
        ]
    else:
        data = [[row.get(col) for col in columns] for row in rows]
    frame = pd.DataFrame(data, columns=columns).astype(object)
    conn.register(view, frame)
    try:
        conn.execute(f'INSERT INTO "{safe_table}" SELECT * FROM {view}')
    finally:
        conn.unregister(view)


def _rebuild_tabular_table(
    conn,
    *,
    file_id: int,
    sheet_name: str,
    table_name: str,
    columns_json: Any,
    expected_rows: int,
) -> bool:
    try:
        raw_rows = conn.execute(
            "SELECT row_json FROM tabular_rows WHERE file_id = ? AND sheet_name = ? ORDER BY row_index",
            (int(file_id), str(sheet_name)),
        ).fetchall()
    except Exception:
        raw_rows = []
    rows: list[dict[str, Any]] = []
    for (raw,) in raw_rows:
        try:
            value = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            continue
        if isinstance(value, dict):
            rows.append(value)
    if expected_rows > 0 and not rows:
        return False
    column_types = _catalog_column_types(columns_json)
    if not column_types and rows:
        seen: list[str] = []
        for row in rows:
            for key in row:
                if str(key) not in seen:
                    seen.append(str(key))
        column_types = {str(key): "VARCHAR" for key in seen}
    if not column_types:
        return False
    columns = list(column_types.keys())
    safe_table = table_name.replace('"', '""')
    attempts = [
        (column_types, False),
        ({col: "VARCHAR" for col in columns}, True),
    ]
    for types, stringify in attempts:
        try:
            conn.execute("BEGIN TRANSACTION")
            conn.execute(f'DROP TABLE IF EXISTS "{safe_table}"')
            defs = ", ".join(f'"{col.replace(chr(34), chr(34) * 2)}" {types[col]}' for col in columns)
            conn.execute(f'CREATE TABLE "{safe_table}" ({defs})')
            _insert_tabular_rows(conn, table_name, columns, rows, stringify=stringify)
            conn.execute("COMMIT")
            return True
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
    return False


def _rebuild_dataset_relationships(conn, datasets: set[str]) -> None:
    dataset_ids = sorted(ds for ds in datasets if ds)
    if not dataset_ids:
        return
    placeholders = ",".join("?" for _ in dataset_ids)
    try:
        rows = conn.execute(
            f"SELECT dataset_id, table_name, sheet_name, row_count, columns_json, profiles_json "
            f"FROM tabular_files WHERE dataset_id IN ({placeholders})",
            dataset_ids,
        ).fetchall()
    except Exception:
        return
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for dataset_id, table_name, sheet_name, row_count, columns_json, profiles_json in rows:
        if not table_name:
            continue
        columns = decode_table_columns({"columns_json": columns_json, "profiles_json": profiles_json})
        by_dataset.setdefault(str(dataset_id), []).append({
            "table_name": str(table_name),
            "sheet_name": str(sheet_name or ""),
            "row_count": int(row_count or 0),
            "columns": columns,
        })
    for dataset_id, descriptors in by_dataset.items():
        edges = infer_relationships(
            dataset_id=dataset_id,
            descriptors=descriptors,
            existing_table_names=set(),
        )
        conn.execute("DELETE FROM tabular_relationships WHERE dataset_id = ?", (dataset_id,))
        for edge in edges:
            conn.execute(
                """
                INSERT INTO tabular_relationships(
                    dataset_id, from_table, from_column, to_table, to_column, confidence, reason
                ) VALUES (?,?,?,?,?,?,?)
                """,
                (
                    edge["dataset_id"],
                    edge["from_table"],
                    edge["from_column"],
                    edge["to_table"],
                    edge["to_column"],
                    float(edge.get("confidence") or 0.0),
                    str(edge.get("reason") or ""),
                ),
            )


def reconcile_tabular_catalog(*, duckdb_path=None, sqlite_path=None) -> dict[str, Any]:
    """Repair missing physical tables and drop orphaned DuckDB tables/metadata."""
    from backend.storage.duckdb_store import ensure_duckdb_schema, open_duckdb
    from backend.storage.sqlite_store import get_connection

    result: dict[str, Any] = {
        "dropped_tables": [],
        "removed_metadata_rows": 0,
        "rebuilt_tables": [],
        "reindex_files": [],
    }
    try:
        conn_sql = get_connection(sqlite_path) if sqlite_path else get_connection()
        try:
            valid_file_ids = {
                int(r["file_id"])
                for r in conn_sql.execute("SELECT file_id FROM file_inventory").fetchall()
            }
        finally:
            conn_sql.close()
    except Exception:
        valid_file_ids = None

    with open_duckdb(duckdb_path) as conn:
        ensure_duckdb_schema(conn)
        try:
            rows = conn.execute(
                "SELECT file_id, sheet_name, table_name, columns_json, dataset_id, row_count "
                "FROM tabular_files"
            ).fetchall()
        except Exception:
            rows = []
        valid_names: set[str] = set()
        stale_file_ids: set[int] = set()
        rebuild_candidates: list[tuple[int, str, str, Any, str, int]] = []
        for file_id, sheet_name, stored_name, columns_json, dataset_id, row_count in rows:
            if file_id is None:
                continue
            if valid_file_ids is not None and int(file_id) not in valid_file_ids:
                stale_file_ids.add(int(file_id))
                continue
            resolved_name = str(stored_name or make_table_name(int(file_id), str(sheet_name or ""), 0))
            valid_names.add(resolved_name)
            rebuild_candidates.append((
                int(file_id),
                str(sheet_name or ""),
                resolved_name,
                columns_json,
                str(dataset_id or ""),
                int(row_count or 0),
            ))
        try:
            existing = [str(r[0]) for r in conn.execute("SHOW TABLES").fetchall()]
        except Exception:
            existing = []
        for tname in existing:
            if not tname.startswith("tbl_"):
                continue
            fid_part = tname[4:].split("_", 1)[0]
            if not fid_part.isdigit():
                continue
            fid = int(fid_part)
            if valid_file_ids is not None and fid not in valid_file_ids:
                safe = tname.replace('"', '""')
                conn.execute(f'DROP TABLE IF EXISTS "{safe}"')
                result["dropped_tables"].append(tname)
            elif tname not in valid_names:
                safe = tname.replace('"', '""')
                conn.execute(f'DROP TABLE IF EXISTS "{safe}"')
                result["dropped_tables"].append(tname)
        if stale_file_ids:
            ids = sorted(stale_file_ids)
            placeholders = ",".join("?" for _ in ids)
            for table in ("tabular_files", "tabular_rows"):
                conn.execute(f"DELETE FROM {table} WHERE file_id IN ({placeholders})", ids)
            # Relationships referencing removed tables cannot be matched without metadata;
            # prune relationships whose dataset no longer has any table.
            conn.execute(
                "DELETE FROM tabular_relationships WHERE dataset_id NOT IN "
                "(SELECT DISTINCT dataset_id FROM tabular_files WHERE dataset_id IS NOT NULL)"
            )
            result["removed_metadata_rows"] = len(rows) - len([
                r for r in rows if r[0] is not None and int(r[0]) not in stale_file_ids
            ])

        try:
            existing_now = {str(r[0]).lower() for r in conn.execute("SHOW TABLES").fetchall()}
        except Exception:
            existing_now = set()
        repaired_datasets: set[str] = set()
        reindex_files: set[int] = set()
        for file_id, sheet_name, table_name, columns_json, dataset_id, row_count in rebuild_candidates:
            if table_name.lower() in existing_now:
                continue
            rebuilt = _rebuild_tabular_table(
                conn,
                file_id=file_id,
                sheet_name=sheet_name,
                table_name=table_name,
                columns_json=columns_json,
                expected_rows=row_count,
            )
            if rebuilt:
                existing_now.add(table_name.lower())
                result["rebuilt_tables"].append(table_name)
                if dataset_id:
                    repaired_datasets.add(dataset_id)
            else:
                reindex_files.add(file_id)
        if repaired_datasets:
            try:
                _rebuild_dataset_relationships(conn, repaired_datasets)
            except Exception:
                logger.warning("Could not rebuild tabular relationships after table repair", exc_info=True)
        if reindex_files:
            result["reindex_files"] = sorted(reindex_files)
            logger.warning(
                "Tabular catalog rows could not be rebuilt for file ids %s; scheduling reindex",
                result["reindex_files"],
            )
            try:
                from backend.storage.sqlite_store import _utc_now

                conn_sql = get_connection(sqlite_path) if sqlite_path else get_connection()
                try:
                    now = _utc_now()
                    for fid in result["reindex_files"]:
                        conn_sql.execute(
                            "UPDATE file_inventory SET ingestion_status='pending', status='pending', updated_at=? WHERE file_id=?",
                            (now, int(fid)),
                        )
                    conn_sql.commit()
                finally:
                    conn_sql.close()
            except Exception:
                logger.warning("Could not mark files for tabular reindex", exc_info=True)
        if result["rebuilt_tables"]:
            logger.info("Rebuilt %d missing tabular tables during reconciliation", len(result["rebuilt_tables"]))
    return result
