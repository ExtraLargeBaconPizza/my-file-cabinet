from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.inference.chat_priority import chat_priority
from backend.inference.manager import get_inference_manager
from backend.rag.events import RagEvent
from backend.rag.service import RAGService
from backend.runtime import get_cancel_registry
from backend.storage.sqlite_store import (
    delete_chat_session,
    get_chat_message,
    get_chat_session,
    get_connection,
    last_assistant_message_id,
    list_chat_messages,
    list_chat_sessions,
    update_assistant_message_metadata,
    update_last_assistant_message_metadata,
)


router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: int | None = None
    filters: dict[str, Any] = Field(default_factory=dict)
    request_id: str | None = None
    effort: Literal["standard", "deep"] = "standard"
    replace_message_id: int | None = None


class CancelChatRequest(BaseModel):
    request_id: str = Field(min_length=1)


@router.post("/chat/cancel")
async def cancel_chat(req: CancelChatRequest):
    get_cancel_registry().add(req.request_id)
    return {"ok": True}


@router.get("/chat/sessions")
def chat_sessions():
    conn = get_connection()
    try:
        return {"sessions": list_chat_sessions(conn)}
    finally:
        conn.close()


@router.get("/chat/sessions/{session_id}")
def chat_session_detail(session_id: int):
    conn = get_connection()
    try:
        session = get_chat_session(conn, session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Chat not found")
        messages = []
        for row in list_chat_messages(conn, session_id):
            try:
                citations = json.loads(row.get("citations_json") or "[]")
            except Exception:
                citations = []
            try:
                metadata = json.loads(row.get("metadata_json") or "{}")
                if not isinstance(metadata, dict):
                    metadata = {}
            except Exception:
                metadata = {}
            messages.append({
                "id": row.get("id"),
                "role": row.get("role"),
                "content": row.get("content"),
                "citations": citations,
                "metadata": metadata,
                "created_at": row.get("created_at"),
            })
        return {"session": session, "messages": messages}
    finally:
        conn.close()


@router.delete("/chat/sessions/{session_id}")
def remove_chat_session(session_id: int):
    conn = get_connection()
    try:
        deleted = delete_chat_session(conn, session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Chat not found")
        return {"ok": True}
    finally:
        conn.close()


def _persist_stream_metadata(session_id: int, metadata: dict[str, Any], replace_message_id: int | None = None) -> int | None:
    conn = get_connection()
    try:
        if replace_message_id is not None:
            updated = update_assistant_message_metadata(conn, int(replace_message_id), metadata)
            return int(replace_message_id) if updated else None
        if not update_last_assistant_message_metadata(conn, session_id, metadata):
            return None
        return last_assistant_message_id(conn, session_id)
    finally:
        conn.close()


def _resolve_replace_target(replace_message_id: int | None, session_id: int | None) -> tuple[int | None, int | None]:
    if replace_message_id is None:
        return session_id, None
    conn = get_connection()
    try:
        row = get_chat_message(conn, int(replace_message_id))
    finally:
        conn.close()
    if not row or str(row.get("role")) != "assistant":
        return session_id, None
    row_session = int(row["session_id"])
    if session_id is not None and int(session_id) != row_session:
        return session_id, None
    return (int(session_id) if session_id is not None else row_session), int(replace_message_id)


def _collect_metadata(event: RagEvent, metadata: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    data = event.data
    if event.name == "route":
        metadata["route"] = dict(data)
    elif event.name == "verification":
        metadata["verification"] = dict(data)
    elif event.name == "confidence":
        metadata["confidence"] = dict(data)
    elif event.name == "done":
        if isinstance(data.get("duration_seconds"), (int, float)):
            metadata["duration_seconds"] = float(data["duration_seconds"])
        return dict(data), metadata
    return None, metadata


def _indexing_blocks_chat() -> bool:
    try:
        from backend.hardware.planner import cached_hardware_plan

        residency = (cached_hardware_plan() or {}).get("residency") or {}
        if residency.get("chat_during_indexing"):
            return False
    except Exception:
        pass
    try:
        from backend.ingestion.manager import get_ingestion_manager

        state = str((get_ingestion_manager().controller.status() or {}).get("status") or "")
    except Exception:
        return False
    return state in {"indexing", "paused"}


@router.post("/chat")
async def chat(req: ChatRequest):
    if _indexing_blocks_chat():
        message = "Your computer is using its graphics memory to finish indexing. Please wait for indexing to finish before asking a question."

        async def busy_stream():
            yield RagEvent("status", {"message": "Indexing is using the GPU..."}).to_sse()
            yield RagEvent("token", {"text": message}).to_sse()
            yield RagEvent("done", {"ok": False, "citations": [], "error": message}).to_sse()

        return StreamingResponse(busy_stream(), media_type="text/event-stream")
    try:
        await asyncio.to_thread(get_inference_manager().ensure_running)
    except Exception as e:
        message = f"The local model could not be started: {e}"

        async def error_stream():
            yield RagEvent("status", {"message": "Starting local model..."}).to_sse()
            yield RagEvent("token", {"text": message}).to_sse()
            yield RagEvent("done", {"ok": False, "citations": [], "error": str(e)}).to_sse()

        return StreamingResponse(error_stream(), media_type="text/event-stream")
    service = RAGService()
    request_id = req.request_id or uuid.uuid4().hex
    cancel_registry = get_cancel_registry()
    effective_session_id, replace_message_id = await asyncio.to_thread(
        _resolve_replace_target, req.replace_message_id, req.session_id
    )

    def cancel_check() -> bool:
        return cancel_registry.is_cancelled(request_id)

    async def stream_with_cleanup():
        stream_metadata: dict[str, Any] = {}
        assistant_message_id: int | None = None
        try:
            with chat_priority():
                async for event in service.answer_stream_events(
                    message=req.message,
                    session_id=effective_session_id,
                    filters=req.filters,
                    cancel_check=cancel_check,
                    effort=req.effort,
                    replace_message_id=replace_message_id,
                ):
                    done_data, stream_metadata = _collect_metadata(event, stream_metadata)
                    if done_data is not None and done_data.get("session_id") is not None and not done_data.get("cancelled") and done_data.get("ok"):
                        persisted = {
                            key: value
                            for key, value in stream_metadata.items()
                            if key in {"route", "verification", "confidence", "duration_seconds"}
                        }
                        persisted["refused"] = bool(done_data.get("refused"))
                        try:
                            assistant_message_id = await asyncio.to_thread(
                                _persist_stream_metadata,
                                int(done_data["session_id"]),
                                persisted,
                                replace_message_id,
                            )
                        except Exception:
                            pass
                    if event.name == "done":
                        data = event.to_payload()
                        session_id = data.get("session_id")
                        if session_id is not None and not data.get("cancelled") and data.get("ok"):
                            try:
                                title = await service.ensure_chat_title(int(session_id), req.message)
                                if title:
                                    data["title"] = title
                            except Exception:
                                pass
                            if assistant_message_id is not None:
                                data["assistant_message_id"] = assistant_message_id
                        event = RagEvent("done", data)
                    yield event.to_sse()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            yield RagEvent("status", {"message": "The local backend hit a temporary error."}).to_sse()
            yield RagEvent("done", {"ok": False, "error": str(e), "citations": []}).to_sse()
        finally:
            cancel_registry.discard(request_id)

    return StreamingResponse(stream_with_cleanup(), media_type="text/event-stream")
