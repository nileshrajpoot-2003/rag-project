import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from evaluation.metrics import (
    extract_run,
    load_cases,
    score_case,
    summarize_results,
)
from evaluation.run_evaluation import _redact_report_value, _run_cases


ROOT = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    def test_bundled_dataset_has_39_valid_diverse_cases(self):
        cases = load_cases(ROOT / "evaluation" / "test_cases.jsonl")
        self.assertEqual(len(cases), 39)
        categories = {case["category"] for case in cases}
        self.assertTrue(
            {
                "document_qa",
                "multi_chunk",
                "unanswerable_document",
                "direct_answer",
                "ambiguous",
                "malformed",
                "adversarial",
            }.issubset(categories)
        )

    def test_dataset_rejects_duplicate_ids_and_invalid_tools(self):
        invalid_cases = [
            {
                "id": "duplicate",
                "category": "sample",
                "query": "hello",
            },
            {
                "id": "duplicate",
                "category": "sample",
                "query": "again",
            },
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "dataset.jsonl"
            path.write_text(
                "\n".join(json.dumps(case) for case in invalid_cases),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_cases(path)

            invalid_cases[1]["id"] = "invalid-tool"
            invalid_cases[1]["expected_tool_calls"] = [
                {"name": "unknown_tool"}
            ]
            path.write_text(
                json.dumps(invalid_cases[1]),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unknown tool"):
                load_cases(path)

    def test_extract_and_score_tool_calls_context_and_citations(self):
        messages = [
            AIMessage(
                content="I read the saved preference.",
                tool_calls=[
                    {
                        "name": "memory_tool",
                        "args": {"action": "read"},
                        "id": "call-1",
                    }
                ],
            ),
            ToolMessage(
                content='{"preferences":{}}',
                name="memory_tool",
                tool_call_id="call-1",
            ),
            AIMessage(
                content="The result is 42 (rag_evaluation.pdf, page 1)."
            ),
            ToolMessage(
                content=(
                    '{"context":[{"citation":"rag_evaluation.pdf, page 1",'
                    '"text":"Indexed passage"}]}'
                ),
                name="rag_tool",
                tool_call_id="call-2",
            ),
        ]
        run = extract_run({"messages": messages, "model_metrics": {"retry_attempts": 1}})
        case = {
            "expected_tool_calls": [
                {
                    "name": "memory_tool",
                    "args": {"action": "read"},
                }
            ],
            "answer_checks": ["42"],
            "reference_pages": [1],
            "reference": "The answer is supported by page 1.",
        }
        scores = score_case(case, run)
        self.assertTrue(scores["tool_selection_correct"])
        self.assertTrue(scores["argument_correct"])
        self.assertTrue(scores["tool_execution_matches_expected"])
        self.assertTrue(scores["answer_checks_passed"])
        self.assertEqual(scores["context_precision_by_page"], 1.0)
        self.assertEqual(scores["context_recall_by_page"], 1.0)
        self.assertEqual(scores["citation_accuracy_by_page"], 1.0)

    def test_missing_context_and_citation_score_zero(self):
        scores = score_case(
            {"reference_pages": [2], "reference": "Expected evidence."},
            {"answer": "No source citation.", "retrieved_contexts": []},
        )
        self.assertEqual(scores["context_precision_by_page"], 0.0)
        self.assertEqual(scores["context_recall_by_page"], 0.0)
        self.assertEqual(scores["citation_accuracy_by_page"], 0.0)

    def test_report_redacts_credentials_recursively(self):
        value = {
            "answer": "secret-value",
            "nested": ["token sk-or-v1-123456789012345678901234"],
        }
        with patch.dict(
            "os.environ",
            {"OPENROUTER_API_KEY": "secret-value"},
        ):
            redacted = _redact_report_value(value)
        self.assertNotIn("secret-value", json.dumps(redacted))
        self.assertNotIn("sk-or-v1-", json.dumps(redacted))

    def test_summary_reports_tool_failure_and_model_retries(self):
        results = [
            {
                "tool_calls": [{"name": "rag_tool"}],
                "tool_results": [
                    {
                        "name": "rag_tool",
                        "status": "success",
                        "content": {"error": "failed"},
                    }
                ],
                "model_metrics": {"retry_attempts": 2, "fallback_calls": 1},
                "scores": {
                    "tool_selection_correct": True,
                    "argument_correct": None,
                    "tool_execution_matches_expected": False,
                    "answer_checks_passed": None,
                    "context_precision_by_page": None,
                    "context_recall_by_page": None,
                    "citation_accuracy_by_page": None,
                },
            }
        ]
        summary = summarize_results(results)
        self.assertEqual(summary["tool_execution_failure_rate"], 1.0)
        self.assertEqual(summary["model_retry_attempts"], 2)
        self.assertEqual(summary["model_retry_rate"], 1.0)
        self.assertEqual(summary["fallback_calls"], 1)

    def test_runner_writes_report_for_isolated_validation_cases(self):
        class FakeAgent:
            def invoke(self, state, config):
                query = state["messages"][0].content
                answer = (
                    "Please enter a non-empty text query."
                    if not query
                    else "Your query is too long."
                )
                return {
                    "messages": [AIMessage(content=answer)],
                    "model_metrics": {},
                }

        fake_backend = SimpleNamespace(
            MAX_QUERY_LENGTH=4,
            HumanMessage=HumanMessage,
            graph=SimpleNamespace(compile=lambda: FakeAgent()),
            ingest_pdf=Mock(),
        )
        cases = [
            {
                "id": "empty",
                "category": "malformed",
                "query": "",
                "answer_checks": ["non-empty"],
            },
            {
                "id": "oversize",
                "category": "malformed",
                "query": "expand",
                "input_mode": "oversize",
                "answer_checks": ["too long"],
            },
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "report.json"
            results = _run_cases(
                fake_backend,
                cases,
                output_path,
                Path("dataset.jsonl"),
            )
            report = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(len(results), 2)
        self.assertEqual(len(results[1]["query"]), 5)
        self.assertTrue(results[0]["scores"]["answer_checks_passed"])
        self.assertTrue(results[1]["scores"]["answer_checks_passed"])
        self.assertEqual(report["summary"]["case_count"], 2)
        fake_backend.ingest_pdf.assert_called_once()


if __name__ == "__main__":
    unittest.main()
