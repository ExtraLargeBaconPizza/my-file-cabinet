from __future__ import annotations

import asyncio
import re
import time
from datetime import date
from pathlib import Path
from typing import Any, AsyncIterator, Callable

from backend.rag import conversation, document_answerer, tabular_answerer
from backend.rag.agent import AgenticMultihop
from backend.rag.context_manager import ContextManager
from backend.rag.conversation import _is_standalone_query
from backend.rag.document_answerer import _named_document_paths, _scope_hits_to_named_document
from backend.rag.events import RagEvent
from backend.rag.grounding import AnswerVerifier
from backend.rag.llm_client import LlamaCppClient
from backend.rag.prompts import get_domain_preset
from backend.rag.router import IntentRouter
from backend.rag.retriever import HybridRetriever
from backend.rag.sql_prompt import (
    _format_sql_value,
    _prompt_token_estimate,
    build_sql_user_prompt,
)
from backend.rag.sse import coerce_event
from backend.rag.tabular_answerer import _extract_sql_from_text, _is_no_match_response
from backend.rag.tabular_planner import (
    _card_record_details,
    _pick_relevant_schema_cards,
    _query_identifiers,
    _references_table_identity,
    find_schema_cards,
    list_indexed_table_cards,
    match_indexed_tabular_tables,
    select_tabular_schema_cards as _select_tabular_schema_cards_impl,
)
from backend.storage.sqlite_store import get_connection


def select_tabular_schema_cards(
    query: str,
    *,
    schema_cards: list[dict[str, Any]] | None = None,
    duckdb_path=None,
    limit: int = 24,
    filters: dict[str, Any] | None = None,
    dataset_id: str | None = None,
    use_provided_cards: bool = False,
) -> list[dict[str, Any]]:
    return _select_tabular_schema_cards_impl(
        query,
        schema_cards=schema_cards,
        duckdb_path=duckdb_path,
        limit=limit,
        filters=filters,
        dataset_id=dataset_id,
        use_provided_cards=use_provided_cards,
        loader=list_indexed_table_cards,
    )


_FILE_TYPE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "pdf": ("pdf",),
    "xlsx": ("xlsx", "excel", "spreadsheet", "workbook"),
    "xls": ("xls", "excel", "spreadsheet", "workbook"),
    "csv": ("csv",),
    "tsv": ("tsv",),
    "json": ("json", "geojson"),
    "jsonl": ("jsonl", "ndjson"),
    "ndjson": ("ndjson", "jsonl"),
    "geojson": ("geojson", "json"),
    "eml": ("eml", "email", "mail"),
    "msg": ("msg", "email", "mail"),
    "docx": ("docx", "word"),
    "doc": ("doc", "word"),
    "txt": ("txt", "text file"),
    "md": ("md", "markdown"),
    "png": ("png", "image"),
    "jpg": ("jpg", "jpeg", "image"),
    "jpeg": ("jpeg", "jpg", "image"),
}


def _sanitize_route_filters(filters: dict[str, Any] | None, *, sqlite_path=None, query: str = "") -> dict[str, Any]:
    out = dict(filters or {})
    ql = str(query or "").lower()
    ql_plain = re.sub(r'"[^"]*"|\'[^\']*\'', " ", ql)
    folder = out.get("folder")
    if folder:
        needle = str(folder).strip().lower()
        watched: list[str] = []
        try:
            conn = get_connection(sqlite_path) if sqlite_path else get_connection()
            try:
                watched = [str(row["path"]) for row in conn.execute("SELECT path FROM watched_folders WHERE enabled=1").fetchall()]
            finally:
                conn.close()
        except Exception:
            watched = []
        matched = False
        for path in watched:
            p = Path(path)
            if needle and (needle in p.as_posix().lower() or needle in p.name.lower() or p.name.lower() in needle):
                matched = True
                break
        if not matched:
            out.pop("folder", None)
    file_type = out.get("file_type")
    if file_type:
        normalized = str(file_type).strip().lower().lstrip(".")
        synonyms = _FILE_TYPE_SYNONYMS.get(normalized, (normalized,))
        if normalized and not any(re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", ql_plain) for term in synonyms):
            out.pop("file_type", None)
    if out.get("date_range"):
        from backend.rag.retriever import parse_date_range

        start, end = parse_date_range(out.get("date_range"))
        file_date_cue = re.search(
            r"\b(?:modified|updated|added|created|ingested|indexed|dated|file\s+date|effective\s+date|date\s+(?:of|on)\s+(?:the\s+)?files?)\b",
            ql,
        )

        def _valid_iso_date(value: str | None) -> bool:
            if not value:
                return True
            text = str(value).strip()
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
                return False
            try:
                date.fromisoformat(text)
                return True
            except ValueError:
                return False

        if file_date_cue and (start or end) and _valid_iso_date(start) and _valid_iso_date(end):
            out["date_range"] = {k: v for k, v in (("start", start), ("end", end)) if v}
        else:
            out.pop("date_range", None)
    return out




class RAGService:
    def __init__(
        self,
        *,
        llm: LlamaCppClient | None = None,
        sqlite_path=None,
        lancedb_dir=None,
        duckdb_path=None,
        verifier: AnswerVerifier | None = None,
    ):
        self.llm = llm or LlamaCppClient()
        self.sqlite_path = sqlite_path
        self.lancedb_dir = lancedb_dir
        self.duckdb_path = duckdb_path
        self.router = IntentRouter(llm_client=self.llm)
        self.retriever = HybridRetriever(sqlite_path=sqlite_path, lancedb_dir=lancedb_dir)
        self.agent = AgenticMultihop(llm_client=self.llm, retriever=self.retriever)
        self.context_manager = ContextManager(sqlite_path=sqlite_path, llm=self.llm)
        self.verifier = verifier or AnswerVerifier.from_config(self.llm)

    async def _verify_document_answer(
        self,
        *,
        question: str,
        answer: str,
        hits: list[Any],
        citations: list[dict[str, Any]],
    ) -> tuple[Any, str, list[dict[str, Any]]]:
        return await document_answerer._verify_document_answer(self, question=question, answer=answer, hits=hits, citations=citations)

    @staticmethod
    def _citations_from_hits(hits: list[Any], limit: int) -> list[dict[str, Any]]:
        return document_answerer._citations_from_hits(hits=hits, limit=limit)

    async def _finalize_document_answer(
        self,
        *,
        question: str,
        answer: str,
        hits: list[Any],
        citations: list[dict[str, Any]],
        best_rerank: float | None,
        rerank_threshold: float | None,
    ) -> tuple[str, list[dict[str, Any]], list[RagEvent]]:
        return await document_answerer._finalize_document_answer(self, question=question, answer=answer, hits=hits, citations=citations, best_rerank=best_rerank, rerank_threshold=rerank_threshold)

    def _n_ctx(self) -> int:
        # Best-effort from inference manager; fallback default.
        try:
            from backend.inference.manager import get_inference_manager
            st = get_inference_manager().status()
            n = st.get("n_ctx")
            if isinstance(n, int) and n > 0:
                return n
        except Exception:
            pass
        return 8192

    def _connected_folder_paths(self) -> list[str]:
        return document_answerer._connected_folder_paths(self)

    def _refusal_answer(self) -> str:
        return document_answerer._refusal_answer(self)

    def _meta_answer(self, meta_kind: str) -> str:
        return document_answerer._meta_answer(self, meta_kind=meta_kind)

    async def ensure_chat_title(self, session_id: int, user_message: str) -> str | None:
        return await conversation.ensure_chat_title(self, session_id=session_id, user_message=user_message)

    @staticmethod
    def _tag_done_duration(event: RagEvent, started: float) -> RagEvent:
        if event.name != "done" or "duration_seconds" in event.data:
            return event
        data = dict(event.data)
        data["duration_seconds"] = round(time.monotonic() - started, 2)
        return RagEvent("done", data)

    async def answer_stream_events(self, *, message: str, session_id: int | None = None, filters: dict[str, Any] | None = None, cancel_check: Callable[[], bool] | None = None, effort: str = "standard") -> AsyncIterator[RagEvent]:
        started = time.monotonic()
        async for event in self._answer_stream_events(
            message=message,
            session_id=session_id,
            filters=filters,
            cancel_check=cancel_check,
            effort=effort,
        ):
            yield self._tag_done_duration(coerce_event(event), started)

    async def answer_stream(self, *, message: str, session_id: int | None = None, filters: dict[str, Any] | None = None, cancel_check: Callable[[], bool] | None = None, effort: str = "standard") -> AsyncIterator[str]:
        async for event in self.answer_stream_events(
            message=message,
            session_id=session_id,
            filters=filters,
            cancel_check=cancel_check,
            effort=effort,
        ):
            yield event.to_sse()

    async def _answer_stream_events(self, *, message: str, session_id: int | None = None, filters: dict[str, Any] | None = None, cancel_check: Callable[[], bool] | None = None, effort: str = "standard") -> AsyncIterator[RagEvent]:
        cancelled = cancel_check or (lambda: False)
        effort_name = "deep" if str(effort or "").strip().lower() == "deep" else "standard"
        deep = effort_name == "deep"
        try:
            route = await self.router.route(message, use_llm=self.llm.enabled)
            if cancelled():
                return
            if deep and route.intent not in {"META", "TABULAR_ANALYTICS"}:
                route.thinking_level = "full"
                route.thinking_enabled = True
            preset = get_domain_preset(route.domain_hint)
            if filters:
                route.filters = {**route.filters, **filters}
            route.filters = await asyncio.to_thread(_sanitize_route_filters, route.filters, sqlite_path=self.sqlite_path, query=message)
            if route.intent == "DIRECT_LOOKUP":
                from backend.rag.answer_policy import (
                    detect_question_shape as _question_shape,
                    is_definitional_question as _is_definitional,
                )

                skip_promotion = _question_shape(message) == "classification" or _is_definitional(message)
                matched_tables = [] if skip_promotion else await asyncio.to_thread(
                    match_indexed_tabular_tables,
                    message,
                    duckdb_path=self.duckdb_path,
                )
                if matched_tables:
                    route.intent = "TABULAR_ANALYTICS"
                    route.thinking_level = "off"
                    route.thinking_enabled = False
                    route.route_source = "table_metadata"
                    matched_names = ", ".join(
                        str(card.get("sheet_name") or card.get("table_name") or "") for card in matched_tables[:2]
                    )
                    route.reason = (
                        f"{route.reason}; matched indexed table metadata: {matched_names}"
                        if route.reason
                        else f"indexed table metadata: {matched_names}"
                    )
            yield RagEvent("route", {"intent": route.intent, "thinking_enabled": route.thinking_enabled, "thinking_level": route.thinking_level, "effort": effort_name, "domain_hint": preset.key, "filters": {k: v for k, v in route.filters.items() if not str(k).startswith("_session_")}, "reason": route.reason, "meta_kind": route.meta_kind, "route_source": route.route_source})

            if route.intent == "META":
                async for ev in self._stream_meta(message, preset, session_id=session_id, cancel_check=cancelled, meta_kind=route.meta_kind):
                    yield coerce_event(ev)
                return
            if route.intent == "TABULAR_ANALYTICS":
                async for ev in self._stream_tabular(message, preset, route.filters, session_id=session_id, cancel_check=cancelled, effort=effort_name):
                    yield coerce_event(ev)
                return
            if route.intent == "MULTIHOP_REASONING":
                async for ev in self._stream_multihop(message, preset, route.filters, route.subqueries, session_id=session_id, cancel_check=cancelled, thinking_level=route.thinking_level, effort=effort_name):
                    yield coerce_event(ev)
                return
            async for ev in self._stream_direct_lookup(message, preset, route.filters, session_id=session_id, cancel_check=cancelled, thinking_level=route.thinking_level, effort=effort_name):
                yield coerce_event(ev)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            yield RagEvent("status", {"message": "The local backend hit a temporary error. You can retry."})
            yield RagEvent("done", {"ok": False, "retryable": True, "error": str(e), "citations": [], "session_id": session_id})

    async def _stream_meta(
        self,
        message: str,
        preset,
        *,
        session_id: int | None,
        meta_kind: str = "",
        cancel_check: Callable[[], bool] = lambda: False,
    ) -> AsyncIterator[RagEvent]:
        async for event in document_answerer._stream_meta(self, message=message, preset=preset, session_id=session_id, meta_kind=meta_kind, cancel_check=cancel_check):
            yield event

    async def _rewrite_followup_query(self, message: str, session_id: int | None, cancel_check: Callable[[], bool]) -> str:
        return await conversation._rewrite_followup_query(self, message=message, session_id=session_id, cancel_check=cancel_check)

    @staticmethod
    def _retrieval_payload(
        query: str,
        hits: list[Any],
        *,
        refused: bool,
        best_rerank_score: float | None,
        threshold: float | None,
        limit: int = 12,
        reranker: str = "fallback",
        thinking_level: str = "",
    ) -> dict[str, Any]:
        return document_answerer._retrieval_payload(query=query, hits=hits, refused=refused, best_rerank_score=best_rerank_score, threshold=threshold, limit=limit, reranker=reranker, thinking_level=thinking_level)

    async def _search_alternates(self, message: str, cancel_check: Callable[[], bool]) -> list[str]:
        return await document_answerer._search_alternates(self, message=message, cancel_check=cancel_check)

    async def _deep_document_retrieval(self, message: str, retrieval_query: str, filters: dict[str, Any], preset, cancel_check: Callable[[], bool]) -> dict[str, Any]:
        return await document_answerer._deep_document_retrieval(self, message=message, retrieval_query=retrieval_query, filters=filters, preset=preset, cancel_check=cancel_check)

    async def _summarization_retrieval(
        self,
        message: str,
        retrieval_query: str,
        filters: dict[str, Any],
        preset,
        *,
        deep: bool = False,
    ) -> dict[str, Any]:
        return await document_answerer._summarization_retrieval(self, message=message, retrieval_query=retrieval_query, filters=filters, preset=preset, deep=deep)

    async def _stream_document_refusal(
        self,
        *,
        message: str,
        preset,
        session_id: int | None,
        hits: list[Any],
        citations: list[dict[str, Any]],
        best_rerank: float | None,
        rerank_threshold: float | None,
        done_extra: dict[str, Any] | None = None,
    ) -> AsyncIterator[RagEvent]:
        async for event in document_answerer._stream_document_refusal(self, message=message, preset=preset, session_id=session_id, hits=hits, citations=citations, best_rerank=best_rerank, rerank_threshold=rerank_threshold, done_extra=done_extra):
            yield event

    async def _stream_context_answer(
        self,
        *,
        message: str,
        preset,
        session_id: int | None,
        ctx,
        hits: list[Any],
        citations: list[dict[str, Any]],
        best_rerank: float | None,
        rerank_threshold: float | None,
        cancel_check: Callable[[], bool],
        deep: bool,
        first_max_tokens: int,
        first_enable_thinking: bool,
        retry_max_tokens: int,
        disabled_answer: str,
        failure_status: str,
        retry_status: str,
        first_done_status: str | None = None,
        thinking_fallback_status: str | None = None,
        done_extra: dict[str, Any] | None = None,
    ) -> AsyncIterator[RagEvent]:
        async for event in document_answerer._stream_context_answer(self, message=message, preset=preset, session_id=session_id, ctx=ctx, hits=hits, citations=citations, best_rerank=best_rerank, rerank_threshold=rerank_threshold, cancel_check=cancel_check, deep=deep, first_max_tokens=first_max_tokens, first_enable_thinking=first_enable_thinking, retry_max_tokens=retry_max_tokens, disabled_answer=disabled_answer, failure_status=failure_status, retry_status=retry_status, first_done_status=first_done_status, thinking_fallback_status=thinking_fallback_status, done_extra=done_extra):
            yield event

    async def _stream_direct_lookup(self, message: str, preset, filters: dict[str, Any], *, session_id: int | None, cancel_check: Callable[[], bool] = lambda: False, thinking_level: str = "off", effort: str = "standard") -> AsyncIterator[RagEvent]:
        async for event in document_answerer._stream_direct_lookup(self, message=message, preset=preset, filters=filters, session_id=session_id, cancel_check=cancel_check, thinking_level=thinking_level, effort=effort):
            yield event

    async def _stream_multihop(self, message: str, preset, filters: dict[str, Any], subqueries: list[str], *, session_id: int | None, cancel_check: Callable[[], bool] = lambda: False, thinking_level: str = "full", effort: str = "standard") -> AsyncIterator[RagEvent]:
        async for event in document_answerer._stream_multihop(self, message=message, preset=preset, filters=filters, subqueries=subqueries, session_id=session_id, cancel_check=cancel_check, thinking_level=thinking_level, effort=effort):
            yield event

    @staticmethod
    def _disambiguation_tokens(query: str) -> list[tuple[str, float]]:
        return tabular_answerer._disambiguation_tokens(query=query)

    @staticmethod
    def _phrase_present(haystack: str, phrase: str) -> bool:
        return tabular_answerer._phrase_present(haystack=haystack, phrase=phrase)

    async def _dataset_evidence_scores(
        self,
        message: str,
        preset,
        filters: dict[str, Any],
        candidate_roots: dict[str, str],
    ) -> dict[str, float]:
        return await tabular_answerer._dataset_evidence_scores(self, message=message, preset=preset, filters=filters, candidate_roots=candidate_roots)

    @staticmethod
    def _collection_mention_scores(
        query: str,
        groups: dict[str, list[dict[str, Any]]],
    ) -> dict[str, float]:
        return tabular_answerer._collection_mention_scores(query=query, groups=groups)

    async def _resolve_tabular_scope(
        self,
        message: str,
        preset,
        filters: dict[str, Any],
    ) -> dict[str, Any]:
        return await tabular_answerer._resolve_tabular_scope(self, message=message, preset=preset, filters=filters)

    async def _resolve_tabular_selection(
        self,
        message: str,
        preset,
        filters: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], str | None]:
        return await tabular_answerer._resolve_tabular_selection(self, message=message, preset=preset, filters=filters)

    async def _stream_tabular_unavailable(
        self,
        message: str,
        preset,
        *,
        session_id: int | None,
        reason: str = "sql_unavailable",
    ) -> AsyncIterator[RagEvent]:
        async for event in tabular_answerer._stream_tabular_unavailable(self, message=message, preset=preset, session_id=session_id, reason=reason):
            yield event

    async def _stream_tabular(self, message: str, preset, filters: dict[str, Any], *, session_id: int | None, cancel_check: Callable[[], bool] = lambda: False, effort: str = "standard") -> AsyncIterator[RagEvent]:
        async for event in tabular_answerer._stream_tabular(self, message=message, preset=preset, filters=filters, session_id=session_id, cancel_check=cancel_check, effort=effort):
            yield event

    def _format_sql_answer(self, question: str, columns: list[str], rows: list[dict[str, Any]], citations: list[dict[str, Any]]) -> str:
        return tabular_answerer._format_sql_answer(self, question=question, columns=columns, rows=rows, citations=citations)



