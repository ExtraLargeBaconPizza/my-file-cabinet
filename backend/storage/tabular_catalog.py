from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any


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
    "folder", "temp", "tmp", "misc", "shared", "public", "record", "records", "fhir", "sample",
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


def collection_schema_fingerprint(cards: list[dict[str, Any]]) -> str:
    """Hash the normalized table/column structure of a collection."""
    table_signatures: list[str] = []
    for card in cards:
        columns = [
            str(c).strip().lower()
            for c in (card.get("column_names") or [])
            if str(c).strip()
        ]
        if not columns:
            continue
        sheet = re.sub(r"[^a-z0-9]+", "_", str(card.get("sheet_name") or "").strip().lower()).strip("_")
        table_signatures.append(f"{sheet}:{','.join(sorted(set(columns)))}")
    if not table_signatures:
        return ""
    payload = "\n".join(sorted(table_signatures))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:20]


def duplicate_collection_map(
    groups: dict[str, list[dict[str, Any]]],
) -> dict[str, tuple[str, str]]:
    """Return dataset_id -> (duplicate_of_dataset_id, canonical_label)."""
    by_fingerprint: dict[str, list[str]] = {}
    fingerprints: dict[str, str] = {}
    labels: dict[str, str] = {}
    for ds, cards in groups.items():
        fp = collection_schema_fingerprint(cards)
        if not fp:
            continue
        fingerprints[ds] = fp
        label = str(next((c.get("dataset_label") for c in cards if c.get("dataset_label")), "") or ds)
        labels[ds] = label
        by_fingerprint.setdefault(fp, []).append(ds)
    duplicates: dict[str, tuple[str, str]] = {}
    for fp, datasets in by_fingerprint.items():
        if len(datasets) < 2:
            continue
        ordered = sorted(datasets, key=lambda ds: (labels.get(ds, ds).lower(), ds))
        canonical = ordered[0]
        for ds in ordered[1:]:
            duplicates[ds] = (canonical, labels.get(canonical, canonical))
    return duplicates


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


def legacy_table_name(file_id: Any, sheet_name: Any) -> str:
    import re

    safe = re.sub(r"[^a-zA-Z0-9_]+", "_", str(sheet_name)).strip("_").lower() or "sheet"
    return f"tbl_{int(file_id)}_{safe[:40]}"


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
    if isinstance(columns, list):
        columns = {str(c.get("name") if isinstance(c, dict) else c): c for c in columns}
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


def reconcile_tabular_catalog(*, duckdb_path=None, sqlite_path=None) -> dict[str, Any]:
    """Drop orphaned DuckDB tables/metadata that no longer have inventory rows."""
    from backend.storage.duckdb_store import ensure_duckdb_schema, open_duckdb
    from backend.storage.sqlite_store import get_connection

    result = {"dropped_tables": [], "removed_metadata_rows": 0}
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
                "SELECT file_id, file_path, sheet_name, table_name, dataset_id, dataset_root FROM tabular_files"
            ).fetchall()
        except Exception:
            rows = []
        valid_names: set[str] = set()
        stale_file_ids: set[int] = set()
        for file_id, file_path, sheet_name, stored_name, stored_dataset_id, stored_dataset_root in rows:
            if file_id is None:
                continue
            if valid_file_ids is not None and int(file_id) not in valid_file_ids:
                stale_file_ids.add(int(file_id))
                continue
            resolved_name = str(stored_name or legacy_table_name(file_id, sheet_name))
            valid_names.add(resolved_name)
            resolved_root = str(stored_dataset_root or dataset_root_for_file(str(file_path or "")))
            resolved_ds = str(stored_dataset_id or dataset_id_for_root(resolved_root))
            if stored_name != resolved_name or stored_dataset_id != resolved_ds or stored_dataset_root != resolved_root:
                try:
                    conn.execute(
                        "UPDATE tabular_files SET table_name=?, dataset_id=?, dataset_root=? "
                        "WHERE file_id=? AND sheet_name IS NOT DISTINCT FROM ?",
                        (resolved_name, resolved_ds, resolved_root, file_id, sheet_name),
                    )
                except Exception:
                    pass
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
    return result
