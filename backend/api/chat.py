from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.inference.manager import get_inference_manager
from backend.rag.service import RAGService
from backend.storage.sqlite_store import delete_chat_session, get_chat_session, get_connection, list_chat_messages, list_chat_sessions


router = APIRouter(prefix="/api", tags=["chat"])

_cancel_ids: set[str] = set()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: int | None = None
    domain_profile: str | None = None
    filters: dict[str, Any] = Field(default_factory=dict)
    request_id: str | None = None


class CancelChatRequest(BaseModel):
    request_id: str = Field(min_length=1)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/chat/cancel")
async def cancel_chat(req: CancelChatRequest):
    if len(_cancel_ids) > 256:
        _cancel_ids.clear()
    _cancel_ids.add(req.request_id)
    return {"ok": True}


@router.get("/chat/sessions")
async def chat_sessions():
    conn = get_connection()
    try:
        return {"sessions": list_chat_sessions(conn)}
    finally:
        conn.close()


@router.get("/chat/sessions/{session_id}")
async def chat_session_detail(session_id: int):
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
            messages.append({
                "id": row.get("id"),
                "role": row.get("role"),
                "content": row.get("content"),
                "citations": citations,
                "created_at": row.get("created_at"),
            })
        return {"session": session, "messages": messages}
    finally:
        conn.close()


@router.delete("/chat/sessions/{session_id}")
async def remove_chat_session(session_id: int):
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
    if session_id is not None and not data.get("cancelled"):
        try:
            title = await service.ensure_chat_title(int(session_id), message)
            if title:
                data["title"] = title
        except Exception:
            pass
    return _sse("done", data)


@router.post("/chat")
async def chat(req: ChatRequest):
    try:
        from backend.ingestion.manager import get_ingestion_manager

        ing = get_ingestion_manager()
        if ing.is_busy():
            state = ing.controller.state
            detail = (
                "Document processing is paused. Finish or stop it before chatting."
                if state == "paused"
                else "Document processing is in progress. Please wait for it to finish before chatting."
            )
            raise HTTPException(status_code=409, detail=detail)
    except HTTPException:
        raise
    except Exception:
        pass
    try:
        await asyncio.to_thread(get_inference_manager().ensure_running)
    except Exception as e:
        message = f"The local model could not be started: {e}"

        async def error_stream():
            yield _sse("status", {"message": "Starting local model..."})
            yield _sse("token", {"text": message})
            yield _sse("done", {"ok": False, "citations": [], "error": str(e)})

        return StreamingResponse(error_stream(), media_type="text/event-stream")
    service = RAGService()
    request_id = req.request_id or uuid.uuid4().hex

    def cancel_check() -> bool:
        return request_id in _cancel_ids

    async def stream_with_cleanup():
        try:
            async for chunk in service.answer_stream(
                message=req.message,
                session_id=req.session_id,
                domain_profile=req.domain_profile,
                filters=req.filters,
                cancel_check=cancel_check,
            ):
                yield await _enrich_done(chunk, service, req.message)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            yield _sse("token", {"text": "I hit a temporary local error while answering. Please try again."})
            yield _sse("done", {"ok": False, "error": str(e), "citations": []})
        finally:
            _cancel_ids.discard(request_id)

    return StreamingResponse(stream_with_cleanup(), media_type="text/event-stream")
