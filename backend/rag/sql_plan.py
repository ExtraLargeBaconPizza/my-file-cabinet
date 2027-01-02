from __future__ import annotations

import json
import re
from typing import Any

from backend.rag.sql_prompt import _fit_sql_schema_text, _prompt_token_estimate, _trim_prompt_text

PLAN_SYSTEM_PROMPT = (
    "You convert an analytical question into a strict JSON query plan for DuckDB. Return ONLY JSON, no markdown or explanation. "
    "Use only tables and columns from the provided schema. Do not invent tables, columns, literals, or joins. "
    "Support standard filters, counts, distinct counts, sums, averages, min/max, group-by, joined-table filters/aggregates, "
    "and top-N queries (order_by + limit). Include multiple aggregates in one plan when the question asks for more than one "
    "fact in the same result row (for example a group label plus its count, or several aggregates over the same filtered rows). "
    "Use {\"supported\": false} only when the question needs a temporal earliest/latest/baseline comparison, window functions, "
    "a derived ratio/percentage of two aggregates, or separate queries that cannot be expressed in one FROM/JOIN plan. "
    "Otherwise return: "
    "{\"supported\": true, \"mode\": \"aggregate\"|\"rows\", "
    "\"filters\": [{\"table\": \"tbl_...\", \"column\": \"col\", \"op\": \"=|=|!=|>|>=|<|<=|in|like|ilike|between|is_null|is_not_null\", \"value\": ...}], "
    "\"joins\": [{\"left_table\": \"tbl_...\", \"left_column\": \"col\", \"right_table\": \"tbl_...\", \"right_column\": \"col\", \"type\": \"inner|left\"}], "
    "\"group_by\": [{\"table\": \"tbl_...\", \"column\": \"col\"}], "
    "\"aggregates\": [{\"function\": \"count|count_distinct|sum|avg|min|max\", \"table\": \"tbl_...\", \"column\": \"col\", \"alias\": \"short_alias\"}], "
    "\"select\": [{\"table\": \"tbl_...\", \"column\": \"col\", \"alias\": \"short_alias\"}], "
    "\"order_by\": [{\"alias\": \"short_alias\", \"direction\": \"asc|desc\"}], \"limit\": 10}. "
    "For aggregate mode include one aggregate per requested fact. For rows mode include select columns. "
    "Use exact stored values from the resolved entity matches when provided; do not add extra code/category filters "
    "that the question did not ask for. Prefer minimal explicit inner joins on provided join hints. "
    "When the question asks for a count of distinct entities, use count_distinct on the entity identifier column."
)


def extract_plan_json(text: str) -> dict[str, Any] | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else None
    except Exception:
        pass
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
        return value if isinstance(value, dict) else None
    except Exception:
        return None


def build_plan_user_prompt(
    *,
    question: str,
    schema_cards: list[dict[str, Any]],
    entity_hints: str,
    guidance: str,
    n_ctx: int,
    max_tokens: int = 700,
) -> str:
    prefix = f"Question:\n{question}\n\nAvailable table schemas:\n"
    tail = "\n\nReturn the JSON query plan now."
    available = max(
        512,
        int(n_ctx or 8192)
        - _prompt_token_estimate(PLAN_SYSTEM_PROMPT)
        - max(int(max_tokens), int((n_ctx or 8192) * 0.08))
        - 256,
    )
    hints = _trim_prompt_text(entity_hints, min(900, int(available * 0.22))) if entity_hints else ""
    tips = _trim_prompt_text(guidance, min(260, int(available * 0.07))) if guidance else ""
    suffix = ""
    if hints:
        suffix += "\n\nResolved entity matches (authoritative):\n" + hints
    if tips:
        suffix += "\n\nCalculation guidance:\n" + tips
    suffix += tail
    schema_budget = available - _prompt_token_estimate(prefix) - _prompt_token_estimate(suffix)
    schema_text = _fit_sql_schema_text(schema_cards, max(200, schema_budget))
    return prefix + schema_text + suffix


_NUMERIC_TYPE_RE = re.compile(r"(?:INT|DOUBLE|DECIMAL|NUMERIC|FLOAT|REAL|HUGEINT|UBIGINT|BIGINT|SMALLINT|TINYINT)", re.IGNORECASE)
_DATEish_COLUMN_RE = re.compile(r"(?:date|time|start|stop|end|birth|death|year)", re.IGNORECASE)
_SAFE_ALIAS_RE = re.compile(r"[^A-Za-z0-9_]+")


def _normalize_name(value: Any) -> str:
    return str(value or "").strip().strip('"').lower()


def _quote_ident(value: str) -> str:
    return '"' + str(value).replace('"', '""') + '"'


def _sql_literal(value: Any, column_type: str) -> str | None:
    col_type = str(column_type or "").upper()
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return str(value)
    if value is None:
        return "NULL"
    text = str(value)
    if _NUMERIC_TYPE_RE.search(col_type):
        try:
            number = float(text)
            return str(int(number)) if number.is_integer() else str(number)
        except ValueError:
            pass
    if "TIMESTAMP" in col_type and re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2})?", text):
        escaped = text.replace("'", "''")
        return f"TIMESTAMP '{escaped}'"
    if col_type.startswith("DATE") and re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return f"DATE '{text}'"
    return "'" + text.replace("'", "''") + "'"


def _safe_alias(value: Any, fallback: str, used: set[str]) -> str:
    text = _SAFE_ALIAS_RE.sub("_", str(value or "").strip()).strip("_").lower()
    if not text or not re.match(r"[a-z_]", text):
        text = fallback
    base = text[:60]
    candidate = base
    suffix = 2
    while candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


class _PlanRenderer:
    def __init__(self, plan: dict[str, Any], schema_cards: list[dict[str, Any]]):
        self.plan = plan
        self.cards: dict[str, dict[str, Any]] = {}
        self.columns: dict[str, dict[str, str]] = {}
        self.types: dict[str, dict[str, str]] = {}
        for card in schema_cards or []:
            table = str(card.get("table_name") or "").strip()
            if not table:
                continue
            key = table.lower()
            self.cards[key] = card
            col_map: dict[str, str] = {}
            col_types: dict[str, str] = {}
            names = [str(c) for c in (card.get("column_names") or card.get("columns") or []) if str(c).strip()]
            types = card.get("column_types") if isinstance(card.get("column_types"), dict) else {}
            for name in names:
                col_map[name.lower()] = name
                col_types[name.lower()] = str(types.get(name) or "")
            self.columns[key] = col_map
            self.types[key] = col_types
        self.aliases: dict[str, str] = {}
        self.used_aliases: set[str] = set()

    def _table(self, value: Any) -> str | None:
        key = _normalize_name(value)
        return key if key in self.cards else None

    def _column(self, table_key: str, value: Any) -> str | None:
        key = _normalize_name(value)
        return self.columns.get(table_key, {}).get(key)

    def _alias(self, table_key: str) -> str:
        if table_key not in self.aliases:
            self.aliases[table_key] = f"t{len(self.aliases) + 1}"
        return self.aliases[table_key]

    def _column_expr(self, table_key: str, column_name: str) -> str:
        return f"{self._alias(table_key)}.{_quote_ident(column_name)}"

    def _column_literal(self, table_key: str, column_name: str, value: Any) -> str | None:
        col_type = self.types.get(table_key, {}).get(column_name.lower(), "")
        if isinstance(value, list):
            rendered = []
            for item in value:
                literal = _sql_literal(item, col_type)
                if literal is None:
                    return None
                rendered.append(literal)
            return "(" + ", ".join(rendered) + ")"
        return _sql_literal(value, col_type)

    def render(self) -> tuple[str, str]:
        plan = self.plan
        mode = str(plan.get("mode") or "").strip().lower()
        if mode not in {"aggregate", "rows"}:
            return "", "unsupported plan mode"
        filters = plan.get("filters") if isinstance(plan.get("filters"), list) else []
        joins = plan.get("joins") if isinstance(plan.get("joins"), list) else []
        group_by = plan.get("group_by") if isinstance(plan.get("group_by"), list) else []
        aggregates = plan.get("aggregates") if isinstance(plan.get("aggregates"), list) else []
        select = plan.get("select") if isinstance(plan.get("select"), list) else []
        order_by = plan.get("order_by") if isinstance(plan.get("order_by"), list) else []
        if mode == "aggregate" and not aggregates:
            return "", "aggregate plan has no aggregates"
        if mode == "rows" and not select:
            return "", "rows plan has no select columns"

        # Validate every table/column reference first.
        def require_table_column(entry: Any, table_key: str, col_key: str) -> tuple[str, str] | None:
            if not isinstance(entry, dict):
                return None
            table = self._table(entry.get(table_key))
            if not table:
                return None
            column = self._column(table, entry.get(col_key))
            if not column:
                return None
            return table, column

        validated_filters: list[tuple[str, str, str, Any, str]] = []
        tables_needed: set[str] = set()
        for entry in filters:
            if not isinstance(entry, dict):
                return "", "invalid filter"
            pair = require_table_column(entry, "table", "column")
            if not pair:
                return "", "filter references unknown table/column"
            table, column = pair
            op = str(entry.get("op") or "=").strip().lower()
            if op not in {"=", "!=", "<>", ">", ">=", "<", "<=", "in", "not in", "like", "ilike", "between", "is_null", "is_not_null", "contains"}:
                return "", f"unsupported filter operator {op}"
            value = entry.get("value")
            if op in {"in", "not in", "between"} and not isinstance(value, list):
                return "", f"filter operator {op} requires a list value"
            if op == "between" and isinstance(value, list) and len(value) != 2:
                return "", "between filter requires two values"
            if op not in {"is_null", "is_not_null"} and value is None:
                return "", "filter is missing a value"
            validated_filters.append((table, column, op, value, self.types.get(table, {}).get(column.lower(), "")))
            tables_needed.add(table)

        validated_joins: list[tuple[str, str, str, str, str]] = []
        for entry in joins:
            if not isinstance(entry, dict):
                return "", "invalid join"
            left = require_table_column(entry, "left_table", "left_column")
            right = require_table_column(entry, "right_table", "right_column")
            if not left or not right:
                return "", "join references unknown table/column"
            join_type = str(entry.get("type") or "inner").strip().lower()
            if join_type not in {"inner", "left"}:
                return "", f"unsupported join type {join_type}"
            if left[0] == right[0]:
                continue
            validated_joins.append((left[0], left[1], right[0], right[1], join_type))
            tables_needed.update({left[0], right[0]})

        validated_groups: list[tuple[str, str]] = []
        for entry in group_by:
            pair = require_table_column(entry, "table", "column")
            if not pair:
                return "", "group_by references unknown table/column"
            validated_groups.append(pair)
            tables_needed.add(pair[0])

        used_aliases: set[str] = set()
        validated_aggregates: list[tuple[str, str, str, str, str]] = []
        for index, entry in enumerate(aggregates, start=1):
            if not isinstance(entry, dict):
                return "", "invalid aggregate"
            function = str(entry.get("function") or "").strip().lower()
            if function not in {"count", "count_distinct", "sum", "avg", "min", "max"}:
                return "", f"unsupported aggregate function {function}"
            table = self._table(entry.get("table"))
            if not table:
                return "", "aggregate references unknown table"
            raw_column = entry.get("column")
            if function == "count":
                column = (
                    "*"
                    if str(raw_column or "").strip() in {"", "*"}
                    else (self._column(table, raw_column) or "*")
                )
            else:
                column = self._column(table, raw_column)
                if not column:
                    return "", "aggregate references unknown column"
            alias = _safe_alias(entry.get("alias"), f"value_{index}", used_aliases)
            validated_aggregates.append((function, table, column, alias, self.types.get(table, {}).get(str(column).lower(), "")))
            tables_needed.add(table)

        validated_select: list[tuple[str, str, str]] = []
        if mode == "rows":
            selected_pairs: set[tuple[str, str]] = set()
            for index, entry in enumerate(select, start=1):
                pair = require_table_column(entry, "table", "column")
                if not pair:
                    return "", "select references unknown table/column"
                if pair in selected_pairs:
                    return "", "duplicate select columns; use distinct columns for each requested value"
                selected_pairs.add(pair)
                alias = _safe_alias(entry.get("alias"), pair[1].lower() or f"column_{index}", used_aliases)
                validated_select.append((pair[0], pair[1], alias))
                tables_needed.add(pair[0])

        validated_order: list[tuple[str, str]] = []
        aggregate_aliases = {item[3] for item in validated_aggregates}
        for entry in order_by:
            if not isinstance(entry, dict):
                return "", "invalid order_by"
            direction = str(entry.get("direction") or "asc").strip().lower()
            if direction not in {"asc", "desc"}:
                return "", "invalid order direction"
            if entry.get("alias"):
                alias = _normalize_name(entry.get("alias"))
                if alias not in aggregate_aliases and alias not in {item[2] for item in validated_select}:
                    return "", "order_by references unknown alias"
                validated_order.append((alias, direction))
            else:
                pair = require_table_column(entry, "table", "column")
                if not pair:
                    return "", "order_by references unknown table/column"
                validated_order.append((self._column_expr(pair[0], pair[1]), direction))
                tables_needed.add(pair[0])

        if not tables_needed:
            return "", "plan does not reference any table"

        # Arrange FROM/JOIN so every needed table is connected.
        join_adjacency: dict[str, list[tuple[str, str, str, str, str]]] = {}
        for join in validated_joins:
            left, left_col, right, right_col, join_type = join
            join_adjacency.setdefault(left, []).append((left, left_col, right, right_col, join_type))
            join_adjacency.setdefault(right, []).append((right, right_col, left, left_col, join_type))
        table_order: list[str] = []
        for candidate in (
            [item[0] for item in validated_filters]
            + [table for join in validated_joins for table in (join[0], join[2])]
            + [item[0] for item in validated_groups]
            + [item[1] for item in validated_aggregates]
            + [item[0] for item in validated_select]
        ):
            if candidate in tables_needed and candidate not in table_order:
                table_order.append(candidate)
        start_table = table_order[0] if table_order else sorted(tables_needed)[0]
        connected = {start_table}
        ordered_joins: list[tuple[str, str, str, str, str, bool]] = []
        queue = [start_table]
        while queue:
            current = queue.pop(0)
            for left, left_col, right, right_col, join_type in join_adjacency.get(current, []):
                if left == current and right not in connected:
                    connected.add(right)
                    ordered_joins.append((left, left_col, right, right_col, join_type, True))
                    queue.append(right)
                elif right == current and left not in connected:
                    connected.add(left)
                    ordered_joins.append((right, right_col, left, left_col, join_type, True))
                    queue.append(left)
        if connected != tables_needed:
            if len(tables_needed) == 1:
                pass
            else:
                return "", "plan has unjoined disconnected tables"

        # Assign deterministic aliases in FROM/JOIN order.
        from_table = start_table
        for left, left_col, right, right_col, _join_type, _ in ordered_joins:
            self._alias(left)
            self._alias(right)
        self._alias(from_table)

        from_sql = f'FROM {_quote_ident(from_table)} {self._alias(from_table)}'
        join_sql: list[str] = []
        for left, left_col, right, right_col, join_type, _ in ordered_joins:
            keyword = "LEFT JOIN" if join_type == "left" else "INNER JOIN"
            join_sql.append(
                f"{keyword} {_quote_ident(right)} {self._alias(right)} "
                f"ON {self._column_expr(left, left_col)} = {self._column_expr(right, right_col)}"
            )

        where_parts: list[str] = []
        for table, column, op, value, col_type in validated_filters:
            col_expr = self._column_expr(table, column)
            if op == "is_null":
                where_parts.append(f"{col_expr} IS NULL")
                continue
            if op == "is_not_null":
                where_parts.append(f"{col_expr} IS NOT NULL")
                continue
            if op == "contains":
                literal = _sql_literal("%" + str(value) + "%", "VARCHAR")
                where_parts.append(f"CAST({col_expr} AS VARCHAR) ILIKE {literal}")
                continue
            if op in {"in", "not in"}:
                rendered = self._column_literal(table, column, value)
                if rendered is None:
                    return "", "invalid in-list value"
                keyword = "NOT IN" if op == "not in" else "IN"
                where_parts.append(f"{col_expr} {keyword} {rendered}")
                continue
            if op == "between":
                first = _sql_literal(value[0], col_type)
                second = _sql_literal(value[1], col_type)
                if first is None or second is None:
                    return "", "invalid between value"
                where_parts.append(f"{col_expr} BETWEEN {first} AND {second}")
                continue
            literal = _sql_literal(value, col_type)
            if literal is None:
                return "", "invalid filter value"
            if op in {"like", "ilike"}:
                where_parts.append(f"{col_expr} {op.upper()} {literal}")
            else:
                sql_op = "<>" if op == "!=" else op
                where_parts.append(f"{col_expr} {sql_op} {literal}")

        select_parts: list[str] = []
        if mode == "aggregate":
            for table, column in validated_groups:
                expr = self._column_expr(table, column)
                select_parts.append(f"{expr} AS {_quote_ident(_safe_alias(column, column.lower(), used_aliases))}")
            aggregate_exprs: list[str] = []
            for function, table, column, alias, col_type in validated_aggregates:
                if function == "count" and column == "*":
                    expr = "COUNT(*)"
                elif function == "count_distinct":
                    expr = f"COUNT(DISTINCT {self._column_expr(table, column)})"
                elif function == "count":
                    expr = f"COUNT({self._column_expr(table, column)})"
                elif function in {"sum", "avg"}:
                    col_expr = self._column_expr(table, column)
                    if _NUMERIC_TYPE_RE.search(col_type):
                        expr = f"{function.upper()}({col_expr})"
                    else:
                        expr = f"{function.upper()}(TRY_CAST({col_expr} AS DOUBLE))"
                else:  # min/max
                    col_expr = self._column_expr(table, column)
                    if _NUMERIC_TYPE_RE.search(col_type) or _DATEISH_COLUMN_RE.search(column):
                        expr = f"{function.upper()}({col_expr})"
                    else:
                        expr = f"{function.upper()}(TRY_CAST({col_expr} AS DOUBLE))"
                if expr in aggregate_exprs:
                    return "", "duplicate aggregate expressions; use a filtered/conditional plan or free-form SQL"
                aggregate_exprs.append(expr)
                select_parts.append(f"{expr} AS {_quote_ident(alias)}")
        else:
            for table, column, alias in validated_select:
                select_parts.append(f"{self._column_expr(table, column)} AS {_quote_ident(alias)}")

        if not select_parts:
            return "", "plan produced no select expressions"
        sql_parts = ["SELECT " + ", ".join(select_parts), from_sql, *join_sql]
        if where_parts:
            sql_parts.append("WHERE " + " AND ".join(where_parts))
        if mode == "aggregate" and validated_groups:
            group_exprs = [self._column_expr(table, column) for table, column in validated_groups]
            sql_parts.append("GROUP BY " + ", ".join(group_exprs))
        if validated_order:
            sql_parts.append("ORDER BY " + ", ".join(f"{expr} {direction.upper()}" for expr, direction in validated_order))
        limit = plan.get("limit")
        if isinstance(limit, int) and 0 < limit <= 500:
            sql_parts.append(f"LIMIT {limit}")
        elif mode == "rows":
            sql_parts.append("LIMIT 200")
        return " ".join(sql_parts), ""


def render_sql_plan(plan: dict[str, Any], schema_cards: list[dict[str, Any]]) -> tuple[str, str]:
    try:
        return _PlanRenderer(plan, schema_cards).render()
    except Exception as exc:
        return "", f"invalid plan: {exc}"
