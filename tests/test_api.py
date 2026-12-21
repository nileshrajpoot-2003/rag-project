import json
import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk

from api.main import app
from api_client import stream_chat


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health_is_available_without_api_auth(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_api_routes_require_a_configured_bearer_token(self):
        with patch.dict(os.environ, {"RAG_API_TOKEN": ""}):
            unconfigured = self.client.get("/documents/thread-a")
        self.assertEqual(unconfigured.status_code, 503)

        with patch.dict(os.environ, {"RAG_API_TOKEN": "expected-token"}):
            unauthorized = self.client.get(
                "/documents/thread-a",
                headers={"Authorization": "Bearer incorrect-token"},
            )
        self.assertEqual(unauthorized.status_code, 401)

    def test_document_listing_is_scoped_by_authenticated_api_identity(self):
        with patch.dict(os.environ, {"RAG_API_TOKEN": "expected-token"}), patch(
            "api.main.backend.list_thread_documents",
            return_value=[],
        ) as list_documents:
            response = self.client.get(
                "/documents/thread-a",
                headers={
                    "Authorization": "Bearer expected-token",
                    "X-User-ID": "google:user-a",
                },
            )

        self.assertEqual(response.status_code, 200)
        list_documents.assert_called_once_with("google:user-a", "thread-a")

    def test_streaming_chat_keeps_checkpoint_and_document_thread_scopes(self):
        state = SimpleNamespace(values={"messages": []})
        chatbot = Mock()
        chatbot.get_state.return_value = state
        chatbot.stream.return_value = [
            (AIMessageChunk(content="Grounded answer."), {})
        ]
        with patch.dict(os.environ, {"RAG_API_TOKEN": "expected-token"}), patch(
            "api.main.backend.chatbot", chatbot
        ):
            response = self.client.post(
                "/chat",
                headers={"Authorization": "Bearer expected-token"},
                json={
                    "user_id": "google:user-a",
                    "thread_id": "thread-a",
                    "query": "What does the PDF say?",
                    "has_documents": True,
                },
            )

        self.assertEqual(response.status_code, 200)
        events = [
            (line[7:], json.loads(data[6:]))
            for block in response.text.strip().split("\n\n")
            for line, data in [block.splitlines()]
            if line.startswith("event:") and data.startswith("data:")
        ]
        self.assertIn(("token", {"text": "Grounded answer."}), events)
        stream_config = chatbot.stream.call_args.kwargs["config"]["configurable"]
        self.assertEqual(stream_config["document_thread_id"], "thread-a")
        self.assertNotEqual(stream_config["thread_id"], "thread-a")

    def test_api_client_decodes_streamed_events_and_surfaces_errors(self):
        response = Mock(
            is_success=True,
            iter_lines=Mock(
                return_value=[
                    "event: token",
                    'data: {"text": "hello"}',
                    "",
                    "event: done",
                    'data: {"model_metrics": {}}',
                    "",
                ]
            ),
        )
        client = Mock()
        client.__enter__ = Mock(return_value=client)
        client.__exit__ = Mock(return_value=False)
        client.stream.return_value = nullcontext(response)
        with patch.dict(
            os.environ,
            {"RAG_API_URL": "http://rag-api:8000", "RAG_API_TOKEN": "api-token"},
        ), patch("api_client.httpx.Client", return_value=client):
            events = list(
                stream_chat("hello", "thread-a", "user-a", False, None)
            )

        self.assertEqual(
            events,
            [
                {"event": "token", "text": "hello"},
                {"event": "done", "model_metrics": {}},
            ],
        )

        response.iter_lines.return_value = [
            "event: error",
            'data: {"detail": "provider failed"}',
            "",
        ]
        client.stream.return_value = nullcontext(response)
        with patch.dict(
            os.environ,
            {"RAG_API_URL": "http://rag-api:8000", "RAG_API_TOKEN": "api-token"},
        ), patch("api_client.httpx.Client", return_value=client):
            with self.assertRaisesRegex(RuntimeError, "provider failed"):
                list(stream_chat("hello", "thread-a", "user-a", False, None))


if __name__ == "__main__":
    unittest.main()
