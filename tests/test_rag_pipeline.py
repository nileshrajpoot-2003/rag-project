import unittest
import sqlite3
import tempfile
import uuid
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import pymupdf
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from openai import APIConnectionError, APIStatusError, RateLimitError

from frontend_utils import conversation_to_pdf, extract_rag_sources
import langgraph_rag_backend as backend


class StubEmbeddings(Embeddings):
    def __init__(self, document_vectors, query_vectors=None):
        self.document_vectors = document_vectors
        self.query_vectors = query_vectors or {}

    def embed_documents(self, texts):
        return self.document_vectors(texts)

    def embed_query(self, query):
        return self.query_vectors[query]


def make_pdf(text):
    document = pymupdf.open()
    page = document.new_page()
    page.insert_textbox((50, 50, 550, 750), text, fontsize=11)
    content = document.tobytes()
    document.close()
    return content


class RagPipelineTests(unittest.TestCase):
    def test_input_validation_classification_and_query_rewrite(self):
        valid = backend.validate_input_node(
            {"messages": [HumanMessage(content="Can you explain hybrid retrieval?")]}
        )
        invalid = backend.validate_input_node(
            {"messages": [HumanMessage(content="x" * (backend.MAX_QUERY_LENGTH + 1))]}
        )

        self.assertTrue(valid["input_valid"])
        self.assertEqual(
            backend._rewrite_query("Can you explain hybrid retrieval?"),
            "explain hybrid retrieval?",
        )
        self.assertEqual(
            backend._classify_query("What does the report say?", True),
            ["document_search"],
        )
        self.assertEqual(
            backend._classify_query("Find peer-reviewed studies on RAG.", False),
            ["general"],
        )
        self.assertEqual(
            backend._classify_query("Give detail about uploaded PDF", False),
            ["document_summarize"],
        )
        self.assertFalse(invalid["input_valid"])

    def test_broad_pdf_detail_requests_route_to_summary(self):
        self.assertEqual(
            backend._document_operation("Give detail about uploaded PDF"),
            "summarize",
        )
        self.assertEqual(
            backend._document_operation("Describe the report"),
            "summarize",
        )

    def test_toolset_uses_document_tools_and_keeps_config_hidden(self):
        self.assertEqual(
            [registered_tool.name for registered_tool in backend.tools],
            ["rag_tool", "search_tool", "memory_tool"],
        )
        self.assertEqual(set(backend.rag_tool.args), {"query"})
        self.assertEqual(set(backend.search_tool.args), {"query"})
        self.assertEqual(set(backend.memory_tool.args), {"action", "value"})

    def test_search_tool_returns_normalized_duckduckgo_results(self):
        with patch.object(backend, "DDGS") as ddgs:
            ddgs.return_value.__enter__.return_value.text.return_value = [
                {
                    "title": "RAG overview",
                    "href": "https://example.com/rag",
                    "body": "Retrieval augmented generation combines search and generation.",
                },
                {
                    "title": "Invalid result",
                    "href": "javascript:alert(1)",
                    "body": "Not a safe link.",
                },
            ]
            result = backend.search_tool.invoke({"query": "What is RAG?"})

        self.assertEqual(result["query"], "What is RAG?")
        self.assertEqual(
            result["results"],
            [
                {
                    "title": "RAG overview",
                    "url": "https://example.com/rag",
                    "snippet": (
                        "Retrieval augmented generation combines search and generation."
                    ),
                }
            ],
        )
        self.assertIsNone(result["message"])

        with patch.object(backend, "DDGS") as ddgs:
            blocked = backend.search_tool.invoke(
                {"query": "Search the web for my API key"}
            )
        self.assertIn("Search was skipped", blocked["error"])
        ddgs.assert_not_called()

    def test_search_tool_returns_unavailable_result_when_duckduckgo_fails(self):
        with patch.object(backend, "DDGS") as ddgs:
            ddgs.return_value.__enter__.return_value.text.side_effect = (
                backend.DDGSException("No results found.")
            )
            result = backend.search_tool.invoke({"query": "waste management"})

        self.assertEqual(result["query"], "waste management")
        self.assertEqual(result["results"], [])
        self.assertIn("No results found.", result["message"])
        self.assertIn("web results were unavailable", result["message"])

    def test_langsmith_tracing_requires_explicit_complete_configuration(self):
        self.assertFalse(
            backend._validate_langsmith_config("false", "", "", "local")
        )
        with self.assertRaisesRegex(RuntimeError, "LANGSMITH_API_KEY"):
            backend._validate_langsmith_config("true", "", "agent-id", "local")
        # An agent id is optional metadata, not a requirement for tracing.
        self.assertTrue(backend._validate_langsmith_config("true", "key", "", "local"))
        with self.assertRaisesRegex(ValueError, "LANGSMITH_AGENT_ENVIRONMENT"):
            backend._validate_langsmith_config("true", "key", "agent-id", "test")
        self.assertTrue(
            backend._validate_langsmith_config(
                "true",
                "key",
                "agent-id",
                "development",
            )
        )
        self.assertNotEqual(
            backend.langsmith_thread_id("thread-123"),
            "thread-123",
        )

    def test_local_observability_metrics_aggregate_without_content(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            usage_connection = sqlite3.connect(
                f"{temporary_directory}\\usage.db",
                check_same_thread=False,
            )
            usage_connection.execute(
                """
                CREATE TABLE chat_request_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    duration_ms INTEGER NOT NULL,
                    succeeded INTEGER NOT NULL,
                    tool_calls INTEGER NOT NULL,
                    tool_failures INTEGER NOT NULL,
                    model_calls INTEGER NOT NULL,
                    retry_attempts INTEGER NOT NULL,
                    fallback_calls INTEGER NOT NULL
                )
                """
            )
            with patch.object(backend, "_usage_conn", usage_connection):
                backend.record_chat_request_metrics(
                    "thread-a",
                    100,
                    True,
                    2,
                    1,
                    2,
                    1,
                    0,
                )
                backend.record_chat_request_metrics(
                    "thread-b",
                    200,
                    False,
                    0,
                    0,
                    1,
                    0,
                    1,
                )
                backend.record_chat_request_metrics(
                    "thread-c",
                    50,
                    True,
                    0,
                    0,
                    1,
                    0,
                    0,
                    user_id="user-b",
                )
                metrics = backend.get_observability_metrics()
                metrics_b = backend.get_observability_metrics("user-b")
            usage_connection.close()

        self.assertEqual(metrics["requests"], 2)
        self.assertEqual(metrics["error_rate"], 0.5)
        self.assertAlmostEqual(metrics["average_response_seconds"], 0.15)
        self.assertEqual(metrics["tool_success_rate"], 0.5)
        self.assertEqual(metrics["model_calls"], 3)
        self.assertEqual(metrics["retry_attempts"], 1)
        self.assertEqual(metrics["fallback_calls"], 1)
        self.assertEqual(metrics_b["requests"], 1)
        self.assertEqual(metrics_b["model_calls"], 1)

    def test_checkpoints_are_namespaced_and_listed_only_for_the_owner(self):
        thread_a = backend.scoped_thread_id("google:user-a", "thread-a")
        thread_b = backend.scoped_thread_id("google:user-b", "thread-a")
        checkpoints = []
        for thread_id in (thread_a, thread_b, "legacy-thread"):
            checkpoint = Mock()
            checkpoint.config = {"configurable": {"thread_id": thread_id}}
            checkpoints.append(checkpoint)

        with patch.object(backend, "USER_ID", "local-user"), patch.object(
            backend, "checkpointer"
        ) as checkpointer:
            checkpointer.list.return_value = checkpoints

            self.assertNotEqual(thread_a, thread_b)
            self.assertEqual(
                backend.retrieve_all_threads("google:user-a"),
                ["thread-a"],
            )
            self.assertEqual(
                backend.retrieve_all_threads("google:user-b"),
                ["thread-a"],
            )
            self.assertEqual(
                backend.retrieve_all_threads("local-user"),
                ["legacy-thread"],
            )

    def test_document_search_uses_the_unhashed_thread_scope(self):
        config = {
            "configurable": {
                "thread_id": backend.scoped_thread_id("google:user-a", "thread-a"),
                "document_thread_id": "thread-a",
            }
        }

        self.assertEqual(backend._active_document_thread_id(config), "thread-a")

    def test_long_term_response_style_memory_is_scoped_and_explicit(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            usage_connection = sqlite3.connect(
                f"{temporary_directory}\\usage.db",
                check_same_thread=False,
            )
            usage_connection.execute(
                """
                CREATE TABLE user_preferences (
                    user_id TEXT NOT NULL,
                    preference_key TEXT NOT NULL CHECK (preference_key = 'response_style'),
                    preference_value TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, preference_key)
                )
                """
            )
            with patch.object(backend, "_usage_conn", usage_connection), patch.object(
                backend,
                "USER_ID",
                "user-a",
            ):
                denied = backend.memory_tool.invoke(
                    {"action": "save", "value": "Use short bullet points"},
                    config={"configurable": {"memory_write_allowed": False}},
                )
                self.assertIn("error", denied)

                saved = backend.memory_tool.invoke(
                    {"action": "save", "value": "Use short bullet points"},
                    config={"configurable": {"memory_write_allowed": True}},
                )
                self.assertTrue(saved["saved"])
                self.assertEqual(
                    backend.get_user_preferences("user-a")["response_style"],
                    "Use short bullet points",
                )
                self.assertEqual(backend.get_user_preferences("user-b"), {})
                saved_for_other_user = backend.memory_tool.invoke(
                    {"action": "save", "value": "Use numbered lists"},
                    config={
                        "configurable": {
                            "user_id": "user-b",
                            "memory_write_allowed": True,
                        }
                    },
                )
                self.assertTrue(saved_for_other_user["saved"])
                self.assertEqual(
                    backend.get_user_preferences("user-b")["response_style"],
                    "Use numbered lists",
                )
                secret = backend.memory_tool.invoke(
                    {"action": "save", "value": "Remember my API key"},
                    config={"configurable": {"memory_write_allowed": True}},
                )
                self.assertIn("error", secret)

                with patch.object(
                    backend,
                    "_invoke_routed_model",
                    return_value=(
                        AIMessage(content="Concise answer."),
                        {
                            "task": "rag",
                            "model": "test-model",
                            "fallback_used": False,
                            "input_tokens": 0,
                            "output_tokens": 0,
                        },
                    ),
                ) as invoke:
                    backend.chat_node(
                        {"messages": [HumanMessage(content="hello")]},
                        config={"configurable": {"thread_id": "memory-thread"}},
                    )
                system_prompt = invoke.call_args.args[1][0].content
                self.assertIn("Use short bullet points", system_prompt)
                self.assertIn("style guidance only", system_prompt)

                forgotten = backend.memory_tool.invoke(
                    {"action": "forget"},
                    config={"configurable": {"memory_write_allowed": True}},
                )
                self.assertTrue(forgotten["forgotten"])
                self.assertEqual(backend.get_user_preferences("user-a"), {})
                self.assertEqual(
                    backend.get_user_preferences("user-b")["response_style"],
                    "Use numbered lists",
                )
            usage_connection.close()

        self.assertTrue(backend.is_explicit_memory_request("Remember that I prefer concise answers"))
        self.assertFalse(backend.is_explicit_memory_request("I prefer concise answers"))

    def test_agent_stops_at_configured_tool_round_limit(self):
        with patch.object(backend, "_invoke_routed_model") as invoke:
            result = backend.chat_node(
                {
                    "messages": [HumanMessage(content="continue")],
                    "tool_iterations": backend.MAX_TOOL_ROUNDS,
                }
            )

        invoke.assert_not_called()
        self.assertIsInstance(result["messages"][0], AIMessage)
        self.assertIn("avoid an endless tool loop", result["messages"][0].content)

    def test_model_routes_rag_and_falls_back_only_for_transient_failures(self):
        response = AIMessage(
            content="Research answer.",
            usage_metadata={
                "input_tokens": 12,
                "output_tokens": 8,
                "total_tokens": 20,
            },
        )
        with patch.object(
            backend,
            "_invoke_model_with_retry",
            return_value=response,
        ) as invoke, patch.object(backend, "_record_model_usage") as record_usage:
            result, metrics = backend._invoke_routed_model(
                {"intents": ["document_search"]},
                [HumanMessage(content="What does the PDF say?")],
                {"configurable": {"thread_id": "rag-thread"}},
            )

        self.assertIs(result, response)
        self.assertEqual(invoke.call_args.args[0], backend.RAG_CHAT_MODEL)
        self.assertEqual(metrics["task"], "rag")
        self.assertEqual(metrics["input_tokens"], 12)
        record_usage.assert_called_once()

        rate_limit_error = RateLimitError(
            "rate limited",
            response=httpx.Response(
                429,
                request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions"),
            ),
            body={"error": "rate limited"},
        )
        with patch.object(backend, "FALLBACK_CHAT_MODEL", "fallback-model"), patch.object(
            backend,
            "_invoke_model_with_retry",
            side_effect=[rate_limit_error, response],
        ) as invoke, patch.object(backend, "_record_model_usage"):
            retry_tracker = {"attempts": 0, "fallback_calls": 0}
            result, metrics = backend._invoke_routed_model(
                {"intents": ["document_search"]},
                [HumanMessage(content="What does the PDF say?")],
                {
                    "configurable": {
                        "thread_id": "rag-thread",
                        "_model_retry_tracker": retry_tracker,
                    }
                },
            )

        self.assertIs(result, response)
        self.assertTrue(metrics["fallback_used"])
        self.assertEqual(metrics["fallback_reason"], "HTTP 429")
        self.assertEqual(invoke.call_args_list[-1].args[0], "fallback-model")
        self.assertEqual(retry_tracker["fallback_calls"], 1)

        failed_fallback_tracker = {"attempts": 0, "fallback_calls": 0}
        with patch.object(backend, "FALLBACK_CHAT_MODEL", "fallback-model"), patch.object(
            backend,
            "_invoke_model_with_retry",
            side_effect=[rate_limit_error, rate_limit_error],
        ), patch.object(backend, "_record_model_usage"):
            with self.assertRaises(RateLimitError):
                backend._invoke_routed_model(
                    {"intents": ["document_search"]},
                    [HumanMessage(content="What does the PDF say?")],
                    {
                        "configurable": {
                            "thread_id": "rag-thread",
                            "_model_retry_tracker": failed_fallback_tracker,
                        }
                    },
                )
        self.assertEqual(failed_fallback_tracker["fallback_calls"], 1)

        invalid_request = APIStatusError(
            "invalid request",
            response=httpx.Response(
                400,
                request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions"),
            ),
            body={"error": "invalid request"},
        )
        with patch.object(backend, "FALLBACK_CHAT_MODEL", "fallback-model"), patch.object(
            backend,
            "_invoke_model_with_retry",
            side_effect=invalid_request,
        ) as invoke:
            with self.assertRaises(APIStatusError):
                backend._invoke_routed_model(
                    {"intents": ["document_search"]},
                    [HumanMessage(content="What does the PDF say?")],
                    {"configurable": {"thread_id": "rag-thread"}},
                )
        self.assertEqual(invoke.call_count, 1)

    def test_document_intents_force_rag_tool_on_initial_model_call(self):
        query = "Give detail about uploaded PDF"
        classified = backend.classify_query_node(
            {"messages": [HumanMessage(content=query)]},
            config={"configurable": {"has_documents": False}},
        )
        response = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "rag_tool",
                    "args": {"query": query},
                    "id": "forced-rag-call",
                    "type": "tool_call",
                }
            ],
        )
        with patch.object(
            backend,
            "_invoke_model_with_retry",
            return_value=response,
        ) as invoke, patch.object(backend, "_record_model_usage"):
            backend._invoke_routed_model(
                {**classified, "tool_iterations": 0},
                [HumanMessage(content=query)],
                {"configurable": {"thread_id": "forced-rag-thread"}},
            )

        self.assertTrue(invoke.call_args.kwargs["require_rag_tool"])

        with patch.object(
            backend,
            "_invoke_model_with_retry",
            return_value=AIMessage(content="The answer is in the PDF."),
        ) as invoke, patch.object(backend, "_record_model_usage"):
            backend._invoke_routed_model(
                {"intents": ["document_search"], "tool_iterations": 1},
                [HumanMessage(content="What does the PDF say?")],
                {"configurable": {"thread_id": "forced-rag-thread"}},
            )

        self.assertFalse(invoke.call_args.kwargs["require_rag_tool"])

    def test_model_binding_can_require_rag_tool(self):
        model = Mock()
        with patch.object(backend, "ChatOpenAI", return_value=model), patch.object(
            backend, "openrouter_api_key", "test-key"
        ):
            backend._model_with_tools.cache_clear()
            try:
                backend._model_with_tools("test-model", require_rag_tool=True)
            finally:
                backend._model_with_tools.cache_clear()

        model.bind_tools.assert_called_once_with(
            backend.tools,
            tool_choice={"type": "function", "function": {"name": "rag_tool"}},
        )

    def test_general_and_unanswered_pdf_questions_do_not_force_web_search(self):
        general_state = {
            "intents": ["general"],
            "tool_iterations": 0,
            "messages": [HumanMessage(content="What is photosynthesis?")],
        }
        with patch.object(
            backend,
            "_invoke_model_with_retry",
            return_value=AIMessage(
                content="Photosynthesis is how plants convert light into energy."
            ),
        ) as invoke, patch.object(backend, "_record_model_usage"):
            backend._invoke_routed_model(
                general_state,
                general_state["messages"],
                {"configurable": {"thread_id": "general-search-thread"}},
            )
        self.assertFalse(invoke.call_args.kwargs["require_rag_tool"])

        unanswered_pdf_state = {
            "intents": ["document_search"],
            "tool_iterations": 1,
            "messages": [
                HumanMessage(content="What is photosynthesis?"),
                ToolMessage(
                    content='{"insufficient_context":true}',
                    tool_call_id="rag-call",
                    name="rag_tool",
                ),
            ],
        }
        with patch.object(
            backend,
            "_invoke_model_with_retry",
            return_value=AIMessage(
                content=(
                    "The PDF does not cover this; photosynthesis converts "
                    "light into chemical energy."
                )
            ),
        ) as invoke, patch.object(backend, "_record_model_usage"):
            backend._invoke_routed_model(
                unanswered_pdf_state,
                unanswered_pdf_state["messages"],
                {"configurable": {"thread_id": "pdf-web-search-thread"}},
            )
        self.assertFalse(invoke.call_args.kwargs["require_rag_tool"])

    def test_configured_model_override_is_used_and_unconfigured_model_is_rejected(self):
        response = AIMessage(content="Manual model answer.")
        configured_model = backend.AVAILABLE_CHAT_MODELS[0]
        with patch.object(
            backend,
            "_invoke_model_with_retry",
            return_value=response,
        ) as invoke, patch.object(backend, "_record_model_usage"):
            result, metrics = backend._invoke_routed_model(
                {"intents": ["rag"]},
                [HumanMessage(content="Explain the document.")],
                {
                    "configurable": {
                        "thread_id": "manual-model-thread",
                        "model_override": configured_model,
                    }
                },
            )

        self.assertIs(result, response)
        self.assertEqual(invoke.call_args.args[0], configured_model)
        self.assertEqual(metrics["task"], "manual")

        with patch.object(backend, "_invoke_model_with_retry") as invoke:
            with self.assertRaisesRegex(ValueError, "not configured"):
                backend._invoke_routed_model(
                    {"intents": ["rag"]},
                    [HumanMessage(content="Explain the document.")],
                    {
                        "configurable": {
                            "thread_id": "manual-model-thread",
                            "model_override": "not-configured/model",
                        }
                    },
                )
        invoke.assert_not_called()

    def test_frontend_pdf_export_and_rag_source_extraction(self):
        pdf_bytes = conversation_to_pdf(
            [
                {"role": "user", "content": "What is RAG?"},
                {
                    "role": "assistant",
                    "content": "## Retrieval\n\n```python\nanswer = 42\n```",
                    "sources": [
                        {"citation": "notes.pdf, page 2", "text": "Retrieved passage"}
                    ],
                },
            ]
        )
        pdf = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        pdf_text = "\n".join(page.get_text() for page in pdf)
        pdf.close()
        self.assertIn("What is RAG?", pdf_text)
        self.assertIn("answer = 42", pdf_text)
        self.assertIn("notes.pdf, page 2", pdf_text)

        long_pdf_bytes = conversation_to_pdf(
            [{"role": "assistant", "content": "long answer " * 1200}]
        )
        long_pdf = pymupdf.open(stream=long_pdf_bytes, filetype="pdf")
        self.assertGreaterEqual(long_pdf.page_count, 2)
        long_pdf.close()

        tool_messages = [
            ToolMessage(
                name="rag_tool",
                tool_call_id="rag-1",
                content='{"context":[{"citation":"notes.pdf, page 2",'
                '"text":"Retrieval uses relevant chunks."}]}',
            ),
            ToolMessage(
                name="memory_tool",
                tool_call_id="search-1",
                content='{"preferences":{}}',
            ),
            ToolMessage(
                name="search_tool",
                tool_call_id="web-search-1",
                content=(
                    '{"results":[{"title":"Web source",'
                    '"url":"https://example.com/source",'
                    '"snippet":"External result snippet."}]}'
                ),
            ),
        ]
        sources = extract_rag_sources(tool_messages)
        self.assertEqual(
            sources,
            [
                {
                    "citation": "notes.pdf, page 2",
                    "text": "Retrieval uses relevant chunks.",
                },
            ],
        )

    def test_model_token_usage_is_persisted_per_thread(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            usage_connection = sqlite3.connect(
                f"{temporary_directory}\\usage.db",
                check_same_thread=False,
            )
            usage_connection.execute(
                """
                CREATE TABLE model_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    task TEXT NOT NULL,
                    model TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            with patch.object(backend, "_usage_conn", usage_connection):
                backend._record_model_usage(
                    "usage-thread",
                    "rag",
                    "test-model",
                    11,
                    7,
                )
                usage = backend.get_model_usage("usage-thread")
            usage_connection.close()

        self.assertEqual(usage["calls"], 1)
        self.assertEqual(usage["total_tokens"], 18)

    def test_model_call_retries_transient_errors_and_validates_response(self):
        response = AIMessage(content="Retry succeeded.")
        runnable = Mock()
        runnable.invoke.side_effect = [
            APIConnectionError(
                request=httpx.Request(
                    "POST",
                    "https://openrouter.ai/api/v1/chat/completions",
                )
            ),
            response,
        ]
        with patch.object(backend, "_model_with_tools", return_value=runnable):
            aggregate_tracker = {"attempts": 0}
            retry_tracker = {
                "attempts": 0,
                "aggregate": aggregate_tracker,
            }
            result = backend._invoke_model_with_retry(
                "test-model",
                [HumanMessage(content="hello")],
                None,
                retry_tracker,
            )
        self.assertIs(result, response)
        self.assertEqual(runnable.invoke.call_count, 2)
        self.assertEqual(retry_tracker["attempts"], 1)
        self.assertEqual(aggregate_tracker["attempts"], 1)

        with patch.object(
            backend,
            "_invoke_model_with_retry",
            return_value=AIMessage(content=""),
        ), patch.object(backend, "_record_model_usage") as record_usage:
            with self.assertRaisesRegex(ValueError, "empty response"):
                backend._invoke_routed_model(
                    {"intents": ["rag"]},
                    [HumanMessage(content="hello")],
                    {"configurable": {"thread_id": "validation-thread"}},
                )
        record_usage.assert_not_called()

    def test_image_messages_route_to_configured_vision_model(self):
        image_message = HumanMessage(
            content=[
                {"type": "text", "text": "Describe this diagram."},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/diagram.png"},
                },
            ]
        )
        with patch.object(backend, "VISION_CHAT_MODEL", "vision-model"):
            validated = backend.validate_input_node({"messages": [image_message]})
        self.assertTrue(validated["input_valid"])
        self.assertTrue(validated["has_image_input"])
        intents = backend.classify_query_node(
            {
                "messages": [image_message],
                "has_image_input": True,
            }
        )
        self.assertIn("vision", intents["intents"])
        response = AIMessage(content="This is a diagram.")
        with patch.object(
            backend,
            "VISION_CHAT_MODEL",
            "vision-model",
        ), patch.object(
            backend,
            "_invoke_model_with_retry",
            return_value=response,
        ) as invoke, patch.object(backend, "_record_model_usage"):
            result, metrics = backend._invoke_routed_model(
                {"has_image_input": True},
                [image_message],
                {"configurable": {"thread_id": "vision-thread"}},
            )
        self.assertIs(result, response)
        self.assertEqual(invoke.call_args.args[0], "vision-model")
        self.assertEqual(metrics["task"], "vision")

    def test_graph_routes_validated_query_through_tool_and_result_validation(self):
        thread_id = str(uuid.uuid4())
        tool_call = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "rag_tool",
                    "args": {"query": "What does the PDF say?"},
                    "id": "rag-call",
                    "type": "tool_call",
                }
            ],
        )
        test_graph = backend.graph.compile()

        metrics = {
            "task": "rag",
            "model": "test-model",
            "fallback_used": False,
            "input_tokens": 0,
            "output_tokens": 0,
        }
        with patch.object(backend, "_invoke_routed_model") as invoke:
            invoke.side_effect = [
                (tool_call, metrics),
                (AIMessage(content="4 + 4 = 8."), metrics),
            ]
            result = test_graph.invoke(
                {"messages": [HumanMessage(content="What is 4 + 4?")]},
                config={
                    "configurable": {
                        "thread_id": thread_id,
                        "has_documents": False,
                    },
                    "recursion_limit": 25,
                },
            )

        self.assertTrue(any(isinstance(message, ToolMessage) for message in result["messages"]))
        self.assertEqual(result["messages"][-1].content, "4 + 4 = 8.")
        self.assertEqual(result["tool_iterations"], 1)

    def test_graph_runs_duckduckgo_search_for_general_questions(self):
        thread_id = str(uuid.uuid4())
        tool_call = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_tool",
                    "args": {"query": "What is photosynthesis?"},
                    "id": "search-call",
                    "type": "tool_call",
                }
            ],
        )
        test_graph = backend.graph.compile()
        with patch.object(backend, "DDGS") as ddgs, patch.object(
            backend,
            "_invoke_model_with_retry",
            side_effect=[
                tool_call,
                AIMessage(
                    content=(
                        "Photosynthesis is how plants convert light into energy. "
                        "Source: [Plant biology](https://example.com/plants)"
                    )
                ),
            ],
        ) as invoke, patch.object(backend, "_record_model_usage"):
            ddgs.return_value.__enter__.return_value.text.return_value = [
                {
                    "title": "Plant biology",
                    "href": "https://example.com/plants",
                    "body": "Plants use light energy to make sugars.",
                }
            ]
            result = test_graph.invoke(
                {"messages": [HumanMessage(content="What is photosynthesis?")]},
                config={
                    "configurable": {"thread_id": thread_id, "has_documents": False},
                    "recursion_limit": 25,
                },
            )

        search_messages = [
            message
            for message in result["messages"]
            if isinstance(message, ToolMessage) and message.name == "search_tool"
        ]
        self.assertEqual(len(search_messages), 1)
        self.assertIn("Plant biology", str(search_messages[0].content))
        self.assertEqual(invoke.call_count, 2)
        self.assertFalse(invoke.call_args_list[0].kwargs["require_rag_tool"])
        self.assertFalse(invoke.call_args_list[1].kwargs["require_rag_tool"])
        self.assertEqual(extract_rag_sources(search_messages), [])

    def test_graph_caps_repeated_tool_call_rounds(self):
        thread_id = str(uuid.uuid4())
        repeated_tool_calls = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "rag_tool",
                        "args": {"query": "What does the PDF say?"},
                        "id": f"rag-call-{iteration}",
                        "type": "tool_call",
                    }
                ],
            )
            for iteration in range(backend.MAX_TOOL_ROUNDS)
        ]
        test_graph = backend.graph.compile()

        metrics = {
            "task": "rag",
            "model": "test-model",
            "fallback_used": False,
            "input_tokens": 0,
            "output_tokens": 0,
        }
        with patch.object(backend, "_invoke_routed_model") as invoke:
            invoke.side_effect = [(tool_call, metrics) for tool_call in repeated_tool_calls]
            result = test_graph.invoke(
                {"messages": [HumanMessage(content="What does the PDF say?")]},
                config={
                    "configurable": {"thread_id": thread_id},
                    "recursion_limit": 3 * backend.MAX_TOOL_ROUNDS + 10,
                },
            )

        self.assertEqual(invoke.call_count, backend.MAX_TOOL_ROUNDS)
        self.assertIn("avoid an endless tool loop", result["messages"][-1].content)

    def test_tool_result_validation_surfaces_structured_errors(self):
        result = backend.validate_tool_results_node(
            {
                "messages": [
                    HumanMessage(content="read this page"),
                    ToolMessage(
                        content='{"error":"No document indexed."}',
                        tool_call_id="call-1",
                        name="rag_tool",
                    ),
                ]
            }
        )

        self.assertEqual(
            result["tool_errors"],
            ["rag_tool: No document indexed."],
        )

    def test_pdf_parser_rejects_non_pdf(self):
        with self.assertRaisesRegex(ValueError, "not a valid PDF"):
            backend._parse_pdf(b"not a pdf", "invalid.pdf")

    def test_pdf_parser_keeps_page_and_heading_metadata(self):
        document = pymupdf.open()
        page = document.new_page()
        page.insert_text((50, 50), "A Large Heading", fontsize=20)
        page.insert_textbox(
            (50, 90, 550, 700),
            "This is a body paragraph with enough ordinary text to avoid invoking OCR.",
            fontsize=11,
        )
        content = document.tobytes()
        document.close()

        pages = backend._parse_pdf(content, "guide.pdf")

        self.assertEqual(pages[0].metadata["source"], "guide.pdf")
        self.assertEqual(pages[0].metadata["page"], 1)
        self.assertEqual(pages[0].metadata["section"], "A Large Heading")
        self.assertIn("A Large Heading", pages[0].page_content)

    def test_pdf_parser_extracts_table_rows(self):
        document = pymupdf.open()
        page = document.new_page()
        for y in (100, 140, 180):
            page.draw_line((50, y), (250, y), width=1)
        for x in (50, 150, 250):
            page.draw_line((x, 100), (x, 180), width=1)
        for x, y, text in (
            (60, 125, "Feature"),
            (160, 125, "Value"),
            (60, 165, "Hybrid search"),
            (160, 165, "BM25 fusion"),
        ):
            page.insert_text((x, y), text, fontsize=11)
        content = document.tobytes()
        document.close()

        pages = backend._parse_pdf(content, "table.pdf")

        self.assertIn("Extracted table:", pages[0].page_content)
        self.assertIn("Hybrid search\tBM25 fusion", pages[0].page_content)

    def test_chunk_strategies_include_parent_child_and_semantic(self):
        pages = [
            Document(
                page_content="Alpha sentence. Beta sentence. Gamma sentence.",
                metadata={"source": "guide.pdf", "page": 1, "section": "Intro"},
            )
        ]
        with patch.object(backend.settings, "rag_chunk_size", 100), patch.object(
            backend.settings, "rag_chunk_overlap", 10
        ):
            for strategy in ("recursive", "section", "parent_child"):
                with self.subTest(strategy=strategy), patch.object(
                    backend.settings, "rag_chunk_strategy", strategy
                ):
                    chunks, parents = backend._build_chunks(pages, strategy)
                    self.assertTrue(chunks)
                    if strategy == "parent_child":
                        self.assertTrue(parents)
                        self.assertIn("parent_id", chunks[0].metadata)

            with patch.object(backend.settings, "rag_chunk_strategy", "semantic"), patch.object(
                backend,
                "embeddings",
                StubEmbeddings(lambda texts: [[1, 0], [1, 0], [0, 1]]),
            ):
                chunks, _ = backend._build_chunks(pages, "semantic")
                self.assertEqual(len(chunks), 2)

    def test_reranker_uses_qdrant_scores_without_reembedding(self):
        documents = [
            Document(
                page_content="Relevant evidence.",
                metadata={
                    "chunk_id": "doc-1",
                    "_semantic_score": 0.81,
                    "_rrf_score": 0.03,
                },
            ),
            Document(
                page_content="Weak evidence.",
                metadata={
                    "chunk_id": "doc-2",
                    "_semantic_score": 0.12,
                    "_rrf_score": 0.02,
                },
            ),
        ]
        with patch.object(backend, "embeddings") as embeddings:
            results = backend._rerank_and_filter("query", documents, {})

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0], 0.81)
        self.assertEqual(results[0][1].page_content, "Relevant evidence.")
        embeddings.embed_query.assert_not_called()
        embeddings.embed_documents.assert_not_called()

    def test_bm25_only_search_uses_cached_per_document_index(self):
        first_document = Document(
            page_content="alpha unique keyword",
            metadata={
                "chunk_id": "doc-a-0",
                "document_id": "doc-a",
                "source": "a.pdf",
                "page": 1,
            },
        )
        second_document = Document(
            page_content="beta separate keyword",
            metadata={
                "chunk_id": "doc-b-0",
                "document_id": "doc-b",
                "source": "b.pdf",
                "page": 1,
            },
        )
        index = {
            "chunks": [first_document, second_document],
            "chunks_by_document": {
                "doc-a": [first_document],
                "doc-b": [second_document],
            },
            "keyword_index": backend.BM25Okapi(
                [backend._tokenize(first_document.page_content),
                 backend._tokenize(second_document.page_content)]
            ),
            "keyword_indexes_by_document": {
                "doc-a": backend.BM25Okapi(
                    [backend._tokenize(first_document.page_content)]
                ),
                "doc-b": backend.BM25Okapi(
                    [backend._tokenize(second_document.page_content)]
                ),
            },
            "parent_documents": {},
        }
        with patch.object(backend, "_thread_search_index", return_value=index), patch(
            "langgraph_rag_backend.BM25Okapi",
            side_effect=AssertionError("filtered BM25 indexes must be cached"),
        ), patch.object(
            backend.settings, "rag_retrieval_mode", "bm25_only"
        ), patch.object(
            backend, "_get_qdrant_client", side_effect=AssertionError("no vector search")
        ):
            result = backend._search_documents(
                "beta",
                "user-a",
                "thread-a",
                document_ids=["doc-a"],
            )

        self.assertTrue(result["insufficient_context"])

    def test_qdrant_client_supports_remote_server_configuration(self):
        backend.close_qdrant_client()
        with patch.object(
            backend.settings,
            "rag_qdrant_url",
            "http://qdrant:6333",
        ), patch.object(
            backend.settings,
            "rag_qdrant_api_key",
            "test-token",
        ), patch(
            "langgraph_rag_backend.QdrantClient"
        ) as qdrant_client:
            client = backend._get_qdrant_client()
            self.assertIs(client, qdrant_client.return_value)
            qdrant_client.assert_called_once_with(
                url="http://qdrant:6333",
                api_key="test-token",
            )
            backend.close_qdrant_client()

    def test_thread_search_cache_evicts_oldest_entry(self):
        record = SimpleNamespace(
            payload={
                "document_id": "doc-a",
                "page_content": "cached retrieval chunk",
                "chunk_id": "doc-a-0",
                "source": "a.pdf",
                "page": 1,
            }
        )
        with patch.object(backend, "_get_qdrant_client", return_value=Mock()), patch.object(
            backend, "_collection_exists", return_value=True
        ), patch.object(
            backend, "_scroll_records", return_value=[record]
        ), patch.object(
            backend, "_THREAD_SEARCH_CACHE_MAX_SIZE", 2
        ):
            with backend._THREAD_SEARCH_CACHE_LOCK:
                backend._THREAD_SEARCH_CACHE.clear()
            backend._thread_search_index("user-a", "thread-1")
            backend._thread_search_index("user-a", "thread-2")
            backend._thread_search_index("user-a", "thread-3")

        with backend._THREAD_SEARCH_CACHE_LOCK:
            cache_keys = list(backend._THREAD_SEARCH_CACHE)
            backend._THREAD_SEARCH_CACHE.clear()
        self.assertEqual(len(cache_keys), 2)
        self.assertNotIn(("user-a", "thread-1"), cache_keys)

    def test_document_summarization_maps_all_pages_then_reduces(self):
        records = [
            SimpleNamespace(
                payload={
                    "page": page,
                    "chunk_id": f"doc-a-{page}",
                    "page_content": f"Page {page} " + ("evidence " * 130),
                    "section": "Research",
                }
            )
            for page in (1, 2, 3)
        ]
        model = Mock()
        model.invoke.side_effect = [
            AIMessage(content="Mapped summary one."),
            AIMessage(content="Mapped summary two."),
            AIMessage(content="Mapped summary three."),
            AIMessage(content="Reduced document summary."),
        ]
        with patch.object(backend, "_get_qdrant_client", return_value=Mock()), patch.object(
            backend, "_scroll_records", return_value=records
        ), patch.object(
            backend, "_summary_model", return_value=model
        ), patch.object(
            backend, "_record_model_usage"
        ):
            result = backend._summarize_one_document(
                "user-a",
                "thread-a",
                {
                    "document_id": "doc-a",
                    "filename": "large.pdf",
                    "documents": 3,
                    "chunks": 3,
                },
                "",
                2100,
                "thread-a",
            )

        self.assertEqual(model.invoke.call_count, 4)
        map_inputs = [
            call.args[0][1].content
            for call in model.invoke.call_args_list[:3]
        ]
        self.assertTrue(any("large.pdf, page 3" in text for text in map_inputs))
        self.assertFalse(result["truncated"])
        self.assertEqual(result["characters"], sum(
            len(record.payload["page_content"]) for record in records
        ))
        self.assertIn("pages 1, 2, 3", result["content"][0]["citation"])
        self.assertEqual(result["content"][0]["text"], "Reduced document summary.")

    @patch.object(backend, "_record_model_usage")
    @patch.object(backend, "_summary_model")
    def test_qdrant_persists_scopes_documents_and_deletes_selected_file(
        self,
        summary_model,
        record_model_usage,
    ):
        summary_model.return_value.invoke.return_value = AIMessage(
            content="The document summary covers machine learning."
        )
        thread_id = str(uuid.uuid4())
        other_thread_id = str(uuid.uuid4())
        single_doc_thread_id = str(uuid.uuid4())
        machine_learning = "Chapter 3: Machine Learning. " + (
            "Machine learning models learn patterns from training data. "
            "Supervised learning uses labeled examples to predict outcomes. "
            "Neural networks contain layers of connected computational units. "
        ) * 4
        ocean = (
            "Ocean currents move warm and cold water around the planet. "
            "Tides are caused by gravitational forces from the moon. "
            "Marine ecosystems include coral reefs and deep sea habitats. "
        ) * 4
        query_vectors = {
            "machine learning": [1, 0],
            "ocean current": [0, 1],
            "Compare machine learning in ml.pdf and ocean.pdf": [1, 0],
        }
        embedding_calls = []

        def embed_documents(texts):
            embedding_calls.append(len(texts))
            return [[0, 1] if "Ocean currents" in text else [1, 0] for text in texts]

        machine_pdf = make_pdf(machine_learning)
        ocean_pdf = make_pdf(ocean)
        backend.close_qdrant_client()
        with tempfile.TemporaryDirectory() as qdrant_path, patch.object(
                backend.settings, "rag_qdrant_path", qdrant_path
            ), patch.object(
                backend,
                "USER_ID",
                "user-a",
            ), patch.object(
                backend,
                "embeddings",
                StubEmbeddings(embed_documents, query_vectors),
            ):
                try:
                    first = backend.ingest_pdf(machine_pdf, thread_id, "ml.pdf")
                    calls_after_first_upload = len(embedding_calls)
                    duplicate = backend.ingest_pdf(machine_pdf, thread_id, "ml.pdf")
                    second = backend.ingest_pdf(ocean_pdf, thread_id, "ocean.pdf")

                    self.assertFalse(first["already_indexed"])
                    self.assertTrue(duplicate["already_indexed"])
                    self.assertEqual(len(embedding_calls), calls_after_first_upload + 1)
                    self.assertFalse(second["already_indexed"])
                    self.assertEqual(
                        len(backend.list_thread_documents("user-a", thread_id)), 2
                    )

                    backend.close_qdrant_client()
                    persisted = backend.list_thread_documents("user-a", thread_id)
                    self.assertEqual(len(persisted), 2)

                    relevant = backend.rag_tool.invoke(
                        {"query": "machine learning"},
                        config={"configurable": {"thread_id": thread_id}},
                    )
                    unrelated_thread = backend.rag_tool.invoke(
                        {"query": "machine learning"},
                        config={"configurable": {"thread_id": other_thread_id}},
                    )
                    self.assertTrue(relevant["context"])
                    self.assertIn("ml.pdf, page 1", relevant["sources"])
                    self.assertIn("No document indexed", unrelated_thread["error"])
                    other_user = backend.rag_tool.invoke(
                        {"query": "machine learning"},
                        config={
                            "configurable": {
                                "thread_id": thread_id,
                                "user_id": "user-b",
                            }
                        },
                    )
                    self.assertIn("No document indexed", other_user["error"])

                    managed = backend.rag_tool.invoke(
                        {"query": "Which PDFs have I uploaded?"},
                        config={"configurable": {"thread_id": thread_id}}
                    )
                    self.assertEqual(len(managed["documents"]), 2)
                    comparison = backend.rag_tool.invoke(
                        {"query": "Compare machine learning in ml.pdf and ocean.pdf"},
                        config={"configurable": {"thread_id": thread_id}},
                    )
                    self.assertEqual(len(comparison["documents"]), 2)
                    self.assertTrue(
                        comparison["documents"][0]["evidence"]["context"]
                    )
                    self.assertTrue(
                        comparison["documents"][1]["evidence"]["insufficient_context"]
                    )
                    cross_thread_comparison = backend.rag_tool.invoke(
                        {"query": "Compare ml.pdf and ocean.pdf"},
                        config={"configurable": {"thread_id": other_thread_id}},
                    )
                    self.assertIn("No document indexed", cross_thread_comparison["error"])
                    cross_thread_summary = backend.rag_tool.invoke(
                        {"query": "Summarize ml.pdf"},
                        config={"configurable": {"thread_id": other_thread_id}},
                    )
                    self.assertIn("No document indexed", cross_thread_summary["error"])
                    summary = backend.rag_tool.invoke(
                        {"query": "Summarize ml.pdf"},
                        config={"configurable": {"thread_id": thread_id}},
                    )
                    self.assertEqual(summary["documents"][0]["document"]["filename"], "ml.pdf")
                    self.assertIn(
                        "ml.pdf, page 1",
                        summary["documents"][0]["content"][0]["citation"],
                    )
                    details = backend.rag_tool.invoke(
                        {"query": "Give detail about ml.pdf"},
                        config={"configurable": {"thread_id": thread_id}},
                    )
                    self.assertEqual(details["operation"], "summarize")
                    self.assertTrue(details["documents"][0]["content"])
                    backend.ingest_pdf(machine_pdf, single_doc_thread_id, "ml.pdf")
                    single_doc_details = backend.rag_tool.invoke(
                        {"query": "Give detail about uploaded PDF"},
                        config={"configurable": {"thread_id": single_doc_thread_id}},
                    )
                    self.assertEqual(single_doc_details["operation"], "summarize")
                    self.assertTrue(single_doc_details["documents"][0]["content"])
                    rag_tool_call = AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "rag_tool",
                                "args": {"query": "Give detail about uploaded PDF"},
                                "id": "end-to-end-rag-call",
                                "type": "tool_call",
                            }
                        ],
                    )
                    graph = backend.graph.compile()
                    with patch.object(
                        backend,
                        "_invoke_model_with_retry",
                        side_effect=[
                            rag_tool_call,
                            AIMessage(
                                content=(
                                    "The PDF explains how machine learning models "
                                    "learn patterns from training data."
                                )
                            ),
                        ],
                    ) as invoke, patch.object(backend, "_record_model_usage"):
                        graph_result = graph.invoke(
                            {
                                "messages": [
                                    HumanMessage(
                                        content="Give detail about uploaded PDF"
                                    )
                                ]
                            },
                            config={
                                "configurable": {
                                    "thread_id": single_doc_thread_id,
                                    "has_documents": True,
                                },
                                "recursion_limit": 25,
                            },
                        )
                    rag_tool_messages = [
                        message
                        for message in graph_result["messages"]
                        if isinstance(message, ToolMessage)
                        and message.name == "rag_tool"
                    ]
                    self.assertTrue(rag_tool_messages)
                    self.assertIn(
                        "document summary covers machine learning",
                        str(rag_tool_messages[0].content),
                    )
                    self.assertTrue(
                        any(
                            "ml.pdf, page 1" in source["citation"]
                            for source in extract_rag_sources(rag_tool_messages)
                        )
                    )
                    self.assertEqual(invoke.call_count, 2)
                    self.assertTrue(
                        invoke.call_args_list[0].kwargs["require_rag_tool"]
                    )
                    self.assertFalse(
                        invoke.call_args_list[1].kwargs["require_rag_tool"]
                    )
                    self.assertIn("machine learning", graph_result["messages"][-1].content)
                    section_summary = backend.rag_tool.invoke(
                        {"query": "Summarize Chapter 3 in ml.pdf"},
                        config={"configurable": {"thread_id": thread_id}},
                    )
                    self.assertEqual(section_summary["section"], "Chapter 3")
                    self.assertTrue(section_summary["documents"][0]["content"])
                    with patch.object(backend, "MAX_DOCUMENT_CONTENT_CHARS", 20):
                        shortened_summary = backend.rag_tool.invoke(
                            {"query": "Summarize ml.pdf"},
                            config={"configurable": {"thread_id": thread_id}},
                        )
                    self.assertFalse(shortened_summary["truncated"])
                    self.assertEqual(
                        shortened_summary["documents"][0]["content"][0]["text"],
                        "The document summary covers machine learning.",
                    )

                    with patch.object(backend, "USER_ID", "user-b"):
                        other_user = backend.rag_tool.invoke(
                            {"query": "machine learning"},
                            config={"configurable": {"thread_id": thread_id}},
                        )
                    self.assertIn("No document indexed", other_user["error"])

                    self.assertFalse(
                        backend.delete_document("user-b", thread_id, first["document_id"])
                    )
                    self.assertTrue(
                        backend.delete_document("user-a", thread_id, first["document_id"])
                    )
                    remaining = backend.list_thread_documents("user-a", thread_id)
                    self.assertEqual(
                        [document["filename"] for document in remaining], ["ocean.pdf"]
                    )
                    no_longer_relevant = backend.rag_tool.invoke(
                        {"query": "machine learning"},
                        config={"configurable": {"thread_id": thread_id}},
                    )
                    self.assertTrue(no_longer_relevant["insufficient_context"])
                finally:
                    backend.close_qdrant_client()


if __name__ == "__main__":
    unittest.main()
