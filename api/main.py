from __future__ import annotations

import hmac
import json
import logging
import os
from collections.abc import Iterator
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

import langgraph_rag_backend as backend
from frontend_utils import extract_rag_sources


logger = logging.getLogger(__name__)
app = FastAPI(title="RAG PDF Chatbot API", version="1.0.0")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def _authenticate(authorization: Annotated[str | None, Header()] = None) -> None:
    expected = os.getenv("RAG_API_TOKEN", "").strip()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured.",
        )
    scheme, separator, supplied = (authorization or "").partition(" ")
    if (
        not separator
        or scheme.lower() != "bearer"
        or not hmac.compare_digest(supplied, expected)
    ):
        raise HTTPException(status_code=401, detail="Invalid API credentials.")


def _validate_identity(user_id: str, thread_id: str) -> tuple[str, str]:
    user_id = user_id.strip()
    thread_id = thread_id.strip()
    if not user_id or len(user_id) > 255:
        raise HTTPException(status_code=422, detail="Invalid user ID.")
    if not thread_id or len(thread_id) > 255:
        raise HTTPException(status_code=422, detail="Invalid thread ID.")
    return user_id, thread_id


class ChatRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=255)
    thread_id: str = Field(min_length=1, max_length=255)
    query: str = Field(max_length=backend.MAX_QUERY_LENGTH)
    has_documents: bool = False
    model_override: str | None = None


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _stream_chat(request: ChatRequest) -> Iterator[str]:
    user_id, document_thread_id = _validate_identity(
        request.user_id,
        request.thread_id,
    )
    thread_id = backend.scoped_thread_id(user_id, document_thread_id)
    if request.model_override and request.model_override not in backend.AVAILABLE_CHAT_MODELS:
        raise HTTPException(status_code=422, detail="The selected model is not configured.")
    config = {
        "configurable": {
            "thread_id": thread_id,
            "document_thread_id": document_thread_id,
            "user_id": user_id,
            "has_documents": request.has_documents,
            "memory_write_allowed": backend.is_explicit_memory_request(
                request.query
            ),
            "model_override": request.model_override,
            "_model_retry_tracker": {"attempts": 0, "fallback_calls": 0},
        },
        "metadata": {
            "thread_id": backend.langsmith_thread_id(thread_id),
            "application": "rag-pdf-chatbot",
        },
        "tags": ["agentic-rag", "fastapi"],
        "run_name": "chat_turn",
        "recursion_limit": 3 * backend.MAX_TOOL_ROUNDS + 10,
    }

    try:
        previous_messages = backend.chatbot.get_state(
            config={"configurable": {"thread_id": thread_id}}
        ).values.get("messages", [])
        yield _sse("start", {"thread_id": document_thread_id})
        for message, _ in backend.chatbot.stream(
            {"messages": [HumanMessage(content=request.query)]},
            config=config,
            stream_mode="messages",
        ):
            if isinstance(message, ToolMessage):
                yield _sse(
                    "tool_result",
                    {
                        "name": message.name or "tool",
                        "tool_call_id": message.tool_call_id,
                        "status": message.status or "success",
                        "content": message.content,
                    },
                )
                continue
            for tool_call in getattr(message, "tool_calls", []) or []:
                yield _sse(
                    "tool_call",
                    {
                        "name": tool_call.get("name"),
                        "tool_call_id": tool_call.get("id"),
                    },
                )
            for call_chunk in getattr(message, "tool_call_chunks", []) or []:
                yield _sse(
                    "tool_call",
                    {
                        "name": call_chunk.get("name"),
                        "tool_call_id": call_chunk.get("id"),
                    },
                )
            if isinstance(message, (AIMessage, AIMessageChunk)):
                content = message.content
                if isinstance(content, str) and content:
                    yield _sse("token", {"text": content})

        state = backend.chatbot.get_state(
            config={"configurable": {"thread_id": thread_id}}
        ).values
        turn_messages = state.get("messages", [])[len(previous_messages) :]
        yield _sse(
            "done",
            {
                "model_metrics": state.get("model_metrics", {}),
                "sources": extract_rag_sources(turn_messages),
            },
        )
    except HTTPException:
        raise
    except Exception as error:
        logger.exception("Streaming chat request failed.")
        yield _sse(
            "error",
            {
                "type": type(error).__name__,
                "detail": "The chat request failed. Check the API logs for details.",
            },
        )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/documents", dependencies=[Depends(_authenticate)])
async def upload_document(
    file: UploadFile = File(...),
    thread_id: str = Form(...),
    user_id: str = Form(...),
) -> dict[str, Any]:
    user_id, thread_id = _validate_identity(user_id, thread_id)
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Only PDF files are supported.")
    file_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds the 25 MB limit.")
    try:
        return await run_in_threadpool(
            backend.ingest_pdf,
            file_bytes,
            thread_id,
            file.filename,
            user_id,
        )
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/documents/{thread_id}", dependencies=[Depends(_authenticate)])
def list_documents(
    thread_id: str,
    user_id: Annotated[str, Header(alias="X-User-ID")],
) -> list[dict[str, Any]]:
    user_id, thread_id = _validate_identity(user_id, thread_id)
    return backend.list_thread_documents(user_id, thread_id)


@app.delete(
    "/documents/{thread_id}/{document_id}",
    dependencies=[Depends(_authenticate)],
)
def remove_document(
    thread_id: str,
    document_id: str,
    user_id: Annotated[str, Header(alias="X-User-ID")],
) -> dict[str, bool]:
    user_id, thread_id = _validate_identity(user_id, thread_id)
    if len(document_id) != 64 or any(
        character not in "0123456789abcdef" for character in document_id
    ):
        raise HTTPException(status_code=422, detail="Invalid document ID.")
    return {
        "deleted": backend.delete_document(user_id, thread_id, document_id)
    }


@app.post("/chat", dependencies=[Depends(_authenticate)])
def chat(request: ChatRequest) -> StreamingResponse:
    _validate_identity(request.user_id, request.thread_id)
    if (
        request.model_override
        and request.model_override not in backend.AVAILABLE_CHAT_MODELS
    ):
        raise HTTPException(
            status_code=422,
            detail="The selected model is not configured.",
        )
    return StreamingResponse(
        _stream_chat(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
