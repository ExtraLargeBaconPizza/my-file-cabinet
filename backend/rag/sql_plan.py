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
    "Use {\"supported\": false} only when the question needs window functions, a derived ratio/percentage of two aggregates, "
    "or separate queries that cannot be expressed in one FROM/JOIN plan. For temporal earliest/latest/baseline comparisons, "
    "return mode temporal_baseline with: "
    "{\"supported\": true, \"mode\": \"temporal_baseline\", "
    "\"cohort\": {\"table\": \"tbl_...\", \"entity_column\": \"col\", \"filters\": [...], \"event_date_column\": \"col-or-null\"}, "
    "\"measurement\": {\"table\": \"tbl_...\", \"entity_column\": \"col\", \"date_column\": \"col\", \"value_column\": \"col\", \"filters\": [...]}, "
    "\"baseline\": \"earliest|latest\", "
    "\"comparison\": \"later_lower|later_higher|earlier_lower|earlier_higher\", "
    "\"boundary\": \"overall|after_event\", "
    "\"cohort_alias\": \"cohort_count\", \"qualifying_alias\": \"qualifying_count\"}. "
    "If the question defines a cohort by an event such as prescribed/started/diagnosed/received and asks about a later "
    "measurement compared with the earliest/latest recorded reading, set cohort.event_date_column to the cohort's "
    "start/date column and use boundary after_event (baseline readings on or before the event, qualifying readings after it). "
    "Use boundary overall only when no cohort event boundary is implied. "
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
    "that the question did not ask for. For 'active', 'current', or 'no STOP date' conditions/medications/careplans, "
    "add an is_null filter on the stop/end column. When the question names a literal suffix/phrase such as ending in "
    "'(disorder)', include that literal filter. Prefer minimal explicit inner joins on provided join hints. "
    "When the question asks for a count of distinct entities, use count_distinct on the entity identifier column. "
    "For any question asking how many entities have a later measurement lower/higher than their earliest/latest reading, "
    "you MUST return mode temporal_baseline (never supported false). Use the cohort table/entity column/filters, "
    "the event start column as event_date_column, the observation table entity/date/value columns and filters, "
    "baseline earliest, comparison later_lower/later_higher, boundary after_event, and outputs [\"qualifying_count\"] "
    "unless both counts are asked."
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

    def _render_filter_conditions(
        self,
        default_table: str,
        alias: str,
        filters: Any,
    ) -> tuple[list[str], str]:
        if not isinstance(filters, list):
            return [], "filters must be a list"
        conditions: list[str] = []
        for entry in filters:
            if not isinstance(entry, dict):
                return [], "invalid filter"
            raw_table = entry.get("table")
            table = self._table(raw_table) if raw_table else default_table
            if not table or table != default_table:
                return [], "filter references unknown table"
            column = self._column(table, entry.get("column"))
            if not column:
                return [], "filter references unknown column"
            op = str(entry.get("op") or "=").strip().lower()
            if op not in {
                "=", "!=", "<>", ">", ">=", "<", "<=", "in", "not in",
                "like", "ilike", "between", "is_null", "is_not_null", "contains",
            }:
                return [], f"unsupported filter operator {op}"
            value = entry.get("value")
            if op in {"is_null", "is_not_null"}:
                conditions.append(f'{alias}.{_quote_ident(column)} {"IS NULL" if op == "is_null" else "IS NOT NULL"}')
                continue
            if value is None:
                return [], "filter is missing a value"
            col_type = self.types.get(table, {}).get(column.lower(), "")
            col_expr = f"{alias}.{_quote_ident(column)}"
            if op == "contains":
                literal = _sql_literal("%" + str(value) + "%", "VARCHAR")
                conditions.append(f"CAST({col_expr} AS VARCHAR) ILIKE {literal}")
                continue
            if op in {"in", "not in"}:
                if not isinstance(value, list):
                    return [], f"filter operator {op} requires a list value"
                rendered = []
                for item in value:
                    literal = _sql_literal(item, col_type)
                    if literal is None:
                        return [], "invalid in-list value"
                    rendered.append(literal)
                keyword = "NOT IN" if op == "not in" else "IN"
                conditions.append(f"{col_expr} {keyword} ({', '.join(rendered)})")
                continue
            if op == "between":
                if not isinstance(value, list) or len(value) != 2:
                    return [], "between filter requires two values"
                first = _sql_literal(value[0], col_type)
                second = _sql_literal(value[1], col_type)
                if first is None or second is None:
                    return [], "invalid between value"
                conditions.append(f"{col_expr} BETWEEN {first} AND {second}")
                continue
            literal = _sql_literal(value, col_type)
            if literal is None:
                return [], "invalid filter value"
            if op in {"like", "ilike"}:
                conditions.append(f"{col_expr} {op.upper()} {literal}")
            else:
                sql_op = "<>" if op == "!=" else op
                conditions.append(f"{col_expr} {sql_op} {literal}")
        return conditions, ""

    def _render_temporal_baseline(self) -> tuple[str, str]:
        plan = self.plan
        cohort_spec = plan.get("cohort") if isinstance(plan.get("cohort"), dict) else {}
        measure_spec = plan.get("measurement") if isinstance(plan.get("measurement"), dict) else {}
        cohort_table = self._table(cohort_spec.get("table"))
        measure_table = self._table(measure_spec.get("table"))
        if not cohort_table or not measure_table:
            return "", "temporal plan references unknown cohort/measurement table"
        cohort_entity = self._column(cohort_table, cohort_spec.get("entity_column"))
        measure_entity = self._column(measure_table, measure_spec.get("entity_column"))
        date_column = self._column(measure_table, measure_spec.get("date_column"))
        value_column = self._column(measure_table, measure_spec.get("value_column"))
        if not cohort_entity or not measure_entity or not date_column or not value_column:
            return "", "temporal plan references unknown entity/date/value column"
        event_date_column = None
        if cohort_spec.get("event_date_column"):
            event_date_column = self._column(cohort_table, cohort_spec.get("event_date_column"))
            if not event_date_column:
                return "", "temporal plan references unknown event date column"
        baseline = str(plan.get("baseline") or "earliest").strip().lower()
        if baseline not in {"earliest", "latest"}:
            return "", "temporal baseline must be earliest or latest"
        comparison = str(plan.get("comparison") or "later_lower").strip().lower()
        if comparison not in {"later_lower", "later_higher", "earlier_lower", "earlier_higher"}:
            return "", "unsupported temporal comparison"
        boundary = str(plan.get("boundary") or "overall").strip().lower()
        if boundary not in {"overall", "after_event"}:
            return "", "unsupported temporal boundary"
        if boundary == "after_event" and not event_date_column:
            return "", "after_event temporal plan requires cohort.event_date_column"

        cohort_conditions, cohort_error = self._render_filter_conditions(
            cohort_table, "c", cohort_spec.get("filters") or []
        )
        if cohort_error:
            return "", "cohort " + cohort_error
        measure_conditions, measure_error = self._render_filter_conditions(
            measure_table, "m", measure_spec.get("filters") or []
        )
        if measure_error:
            return "", "measurement " + measure_error

        cohort_where = (" WHERE " + " AND ".join(cohort_conditions)) if cohort_conditions else ""
        if boundary == "after_event":
            event_expr = f'MIN(TRY_CAST(c.{_quote_ident(event_date_column)} AS TIMESTAMP))'
            cohort_cte = (
                f'SELECT c.{_quote_ident(cohort_entity)} AS entity_id, {event_expr} AS event_date '
                f'FROM {_quote_ident(cohort_table)} c{cohort_where} '
                f'GROUP BY c.{_quote_ident(cohort_entity)}'
            )
        else:
            cohort_cte = (
                f'SELECT c.{_quote_ident(cohort_entity)} AS entity_id, CAST(NULL AS TIMESTAMP) AS event_date '
                f'FROM {_quote_ident(cohort_table)} c{cohort_where} '
                f'GROUP BY c.{_quote_ident(cohort_entity)}'
            )

        observation_filters = [
            f"TRY_CAST(m.{_quote_ident(date_column)} AS TIMESTAMP) IS NOT NULL",
            f"TRY_CAST(m.{_quote_ident(value_column)} AS DOUBLE) IS NOT NULL",
            *measure_conditions,
        ]
        observations_cte = (
            f'SELECT m.{_quote_ident(measure_entity)} AS entity_id, '
            f'c.event_date AS event_date, '
            f'TRY_CAST(m.{_quote_ident(date_column)} AS TIMESTAMP) AS obs_date, '
            f'TRY_CAST(m.{_quote_ident(value_column)} AS DOUBLE) AS obs_value '
            f'FROM {_quote_ident(measure_table)} m '
            f'JOIN cohort c ON c.entity_id = m.{_quote_ident(measure_entity)} '
            f'WHERE ' + " AND ".join(observation_filters)
        )

        baseline_order = "ASC" if baseline == "earliest" else "DESC"
        baseline_filter = (
            "WHERE event_date IS NOT NULL AND obs_date <= event_date "
            if boundary == "after_event"
            else ""
        )
        baseline_cte = (
            "SELECT entity_id, obs_date AS baseline_date, obs_value AS baseline_value FROM ("
            "SELECT entity_id, obs_date, obs_value, "
            f"ROW_NUMBER() OVER (PARTITION BY entity_id ORDER BY obs_date {baseline_order}) AS rn "
            f"FROM observations {baseline_filter}"
            ") ranked WHERE rn = 1"
        )

        is_later = comparison.startswith("later_")
        is_lower = comparison.endswith("_lower")
        date_operator = ">" if is_later else "<"
        value_operator = "<" if is_lower else ">"
        qualifying_filters = [
            f"o.obs_date {date_operator} b.baseline_date",
            f"o.obs_value {value_operator} b.baseline_value",
        ]
        if boundary == "after_event":
            qualifying_filters.append(
                f"o.event_date IS NOT NULL AND o.obs_date {date_operator} o.event_date"
            )
        qualifying_cte = (
            "SELECT DISTINCT o.entity_id FROM observations o "
            "JOIN baseline b ON b.entity_id = o.entity_id WHERE " + " AND ".join(qualifying_filters)
        )
        cohort_alias = _safe_alias(plan.get("cohort_alias"), "cohort_count", set())
        used_aliases = {cohort_alias}
        qualifying_alias = _safe_alias(plan.get("qualifying_alias"), "qualifying_count", used_aliases)
        outputs = plan.get("outputs")
        selected_outputs: list[str] = []
        if isinstance(outputs, list):
            for item in outputs:
                value = str(item or "").strip().lower()
                if value in {"cohort", "cohort_count"}:
                    selected_outputs.append("cohort")
                elif value in {"qualifying", "qualifying_count"}:
                    selected_outputs.append("qualifying")
        if not selected_outputs:
            selected_outputs = ["cohort", "qualifying"]
        select_parts: list[str] = []
        if "cohort" in selected_outputs:
            select_parts.append(f'(SELECT COUNT(*) FROM cohort) AS {_quote_ident(cohort_alias)}')
        if "qualifying" in selected_outputs:
            select_parts.append(f'(SELECT COUNT(*) FROM qualifying) AS {_quote_ident(qualifying_alias)}')
        if not select_parts:
            return "", "temporal plan produced no outputs"
        sql = (
            f"WITH cohort AS ({cohort_cte}), "
            f"observations AS ({observations_cte}), "
            f"baseline AS ({baseline_cte}), "
            f"qualifying AS ({qualifying_cte}) "
            f"SELECT {', '.join(select_parts)}"
        )
        return sql, ""

    def render(self) -> tuple[str, str]:
        plan = self.plan
        mode = str(plan.get("mode") or "").strip().lower()
        if mode == "temporal_baseline":
            return self._render_temporal_baseline()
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

        validated_groups: list[tuple[str, str, str]] = []
        for entry in group_by:
            pair = require_table_column(entry, "table", "column")
            if not pair:
                return "", "group_by references unknown table/column"
            date_part = str(entry.get("date_part") or "").strip().lower()
            if date_part and date_part not in {"year", "quarter", "month", "week", "day"}:
                return "", f"unsupported group date_part {date_part}"
            validated_groups.append((pair[0], pair[1], date_part))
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
            for table, column, date_part in validated_groups:
                col_expr = self._column_expr(table, column)
                if date_part:
                    expr = f"EXTRACT({date_part.upper()} FROM TRY_CAST({col_expr} AS TIMESTAMP))"
                    default_alias = f"{column}_{date_part}"
                else:
                    expr = col_expr
                    default_alias = column.lower()
                select_parts.append(f"{expr} AS {_quote_ident(_safe_alias(default_alias, default_alias, used_aliases))}")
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
            group_exprs = []
            for table, column, date_part in validated_groups:
                col_expr = self._column_expr(table, column)
                if date_part:
                    group_exprs.append(
                        f"EXTRACT({date_part.upper()} FROM TRY_CAST({col_expr} AS TIMESTAMP))"
                    )
                else:
                    group_exprs.append(col_expr)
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
