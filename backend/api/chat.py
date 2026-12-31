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
from backend.rag.service import RAGService
from backend.runtime import get_cancel_registry
from backend.storage.sqlite_store import (
    delete_chat_session,
    get_chat_session,
    get_connection,
    list_chat_messages,
    list_chat_sessions,
    update_last_assistant_message_metadata,
)


router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: int | None = None
    filters: dict[str, Any] = Field(default_factory=dict)
    request_id: str | None = None
    effort: Literal["standard", "deep"] = "standard"


class CancelChatRequest(BaseModel):
    request_id: str = Field(min_length=1)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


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


async def _enrich_done(chunk: str, service: RAGService, message: str) -> str:
    if not chunk.startswith("event: done"):
        return chunk
    _, _, payload = chunk.partition("data: ")
    try:
        data = json.loads(payload.strip())
    except Exception:
        return chunk
    session_id = data.get("session_id")
    if session_id is not None and not data.get("cancelled") and data.get("ok"):
        try:
            title = await service.ensure_chat_title(int(session_id), message)
            if title:
                data["title"] = title
        except Exception:
            pass
    return _sse("done", data)


def _extract_sse(chunk: str) -> tuple[str, dict[str, Any]] | None:
    if not chunk.startswith("event: "):
        return None
    head, _, payload = chunk.partition("\ndata: ")
    event = head.split("event: ", 1)[1].strip()
    try:
        data = json.loads(payload.strip())
    except Exception:
        return None
    return event, data if isinstance(data, dict) else {}


def _persist_stream_metadata(session_id: int, metadata: dict[str, Any]) -> None:
    conn = get_connection()
    try:
        update_last_assistant_message_metadata(conn, session_id, metadata)
    finally:
        conn.close()


def _collect_metadata(chunk: str, metadata: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    extracted = _extract_sse(chunk)
    if extracted is None:
        return None, metadata
    event, data = extracted
    if event == "route":
        metadata["route"] = data
    elif event == "verification":
        metadata["verification"] = data
    elif event == "confidence":
        metadata["confidence"] = data
    elif event == "done":
        if isinstance(data.get("duration_seconds"), (int, float)):
            metadata["duration_seconds"] = float(data["duration_seconds"])
        return data, metadata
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
            yield _sse("status", {"message": "Indexing is using the GPU..."})
            yield _sse("token", {"text": message})
            yield _sse("done", {"ok": False, "retryable": True, "citations": [], "error": message})

        return StreamingResponse(busy_stream(), media_type="text/event-stream")
    try:
        await asyncio.to_thread(get_inference_manager().ensure_running)
    except Exception as e:
        message = f"The local model could not be started: {e}"

        async def error_stream():
            yield _sse("status", {"message": "Starting local model..."})
            yield _sse("token", {"text": message})
            yield _sse("done", {"ok": False, "retryable": True, "citations": [], "error": str(e)})

        return StreamingResponse(error_stream(), media_type="text/event-stream")
    service = RAGService()
    request_id = req.request_id or uuid.uuid4().hex
    cancel_registry = get_cancel_registry()

    def cancel_check() -> bool:
        return cancel_registry.is_cancelled(request_id)

    async def stream_with_cleanup():
        stream_metadata: dict[str, Any] = {}
        try:
            with chat_priority():
                async for chunk in service.answer_stream(
                    message=req.message,
                    session_id=req.session_id,
                    filters=req.filters,
                    cancel_check=cancel_check,
                    effort=req.effort,
                ):
                    done_data, stream_metadata = _collect_metadata(chunk, stream_metadata)
                    if done_data is not None and done_data.get("session_id") is not None and not done_data.get("cancelled") and done_data.get("ok"):
                        persisted = {
                            key: value
                            for key, value in stream_metadata.items()
                            if key in {"route", "verification", "confidence", "duration_seconds"}
                        }
                        persisted["refused"] = bool(done_data.get("refused"))
                        try:
                            await asyncio.to_thread(_persist_stream_metadata, int(done_data["session_id"]), persisted)
                        except Exception:
                            pass
                    yield await _enrich_done(chunk, service, req.message)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            yield _sse("status", {"message": "The local backend hit a temporary error. You can retry."})
            yield _sse("done", {"ok": False, "retryable": True, "error": str(e), "citations": []})
        finally:
            cancel_registry.discard(request_id)

    return StreamingResponse(stream_with_cleanup(), media_type="text/event-stream")
