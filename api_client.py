from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx


def _api_config(user_id: str) -> tuple[str, dict[str, str]]:
    base_url = os.getenv("RAG_API_URL", "").strip().rstrip("/")
    token = os.getenv("RAG_API_TOKEN", "").strip()
    if not base_url:
        raise RuntimeError("RAG_API_URL is required to use the FastAPI service.")
    if not token:
        raise RuntimeError("RAG_API_TOKEN is required to use the FastAPI service.")
    return base_url, {
        "Authorization": f"Bearer {token}",
        "X-User-ID": user_id,
    }


def _check_response(response: httpx.Response) -> None:
    if response.is_success:
        return
    try:
        detail = response.json().get("detail", "")
    except (ValueError, AttributeError):
        detail = ""
    message = str(detail).strip() or f"HTTP {response.status_code}"
    raise RuntimeError(f"RAG API request failed: {message}")


def upload_document(
    file_bytes: bytes,
    filename: str,
    thread_id: str,
    user_id: str,
) -> dict[str, Any]:
    base_url, headers = _api_config(user_id)
    try:
        with httpx.Client(timeout=180) as client:
            response = client.post(
                f"{base_url}/documents",
                headers=headers,
                data={"thread_id": thread_id, "user_id": user_id},
                files={"file": (filename, file_bytes, "application/pdf")},
            )
        _check_response(response)
        return response.json()
    except httpx.HTTPError as error:
        raise RuntimeError("Unable to reach the RAG API for document upload.") from error


def delete_document(thread_id: str, document_id: str, user_id: str) -> bool:
    base_url, headers = _api_config(user_id)
    try:
        with httpx.Client(timeout=30) as client:
            response = client.delete(
                f"{base_url}/documents/{thread_id}/{document_id}",
                headers=headers,
            )
        _check_response(response)
        return bool(response.json()["deleted"])
    except httpx.HTTPError as error:
        raise RuntimeError("Unable to reach the RAG API to delete the document.") from error


def stream_chat(
    query: str,
    thread_id: str,
    user_id: str,
    has_documents: bool,
    model_override: str | None,
) -> Iterator[dict[str, Any]]:
    base_url, headers = _api_config(user_id)
    timeout = httpx.Timeout(connect=10, read=None, write=30, pool=10)
    try:
        with httpx.Client(timeout=timeout) as client:
            with client.stream(
                "POST",
                f"{base_url}/chat",
                headers=headers,
                json={
                    "query": query,
                    "thread_id": thread_id,
                    "user_id": user_id,
                    "has_documents": has_documents,
                    "model_override": model_override,
                },
            ) as response:
                _check_response(response)
                event = "message"
                data_lines = []
                for line in response.iter_lines():
                    if not line:
                        if data_lines:
                            payload = json.loads("\n".join(data_lines))
                            if event == "error":
                                raise RuntimeError(
                                    payload.get("detail", "Chat failed.")
                                )
                            yield {"event": event, **payload}
                        event = "message"
                        data_lines = []
                        continue
                    if line.startswith("event:"):
                        event = line[6:].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].strip())

                if data_lines:
                    payload = json.loads("\n".join(data_lines))
                    if event == "error":
                        raise RuntimeError(payload.get("detail", "Chat failed."))
                    yield {"event": event, **payload}
    except httpx.HTTPError as error:
        raise RuntimeError("Unable to reach the RAG API for chat.") from error
