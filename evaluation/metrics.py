from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any


ALLOWED_TOOLS = {
    "rag_tool",
    "search_tool",
    "memory_tool",
}
ALLOWED_INPUT_MODES = {"normal", "oversize"}


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases = []
    seen_ids = set()
    with path.open(encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            if not line.strip():
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error.msg}"
                ) from error
            _validate_case(case, line_number)
            if case["id"] in seen_ids:
                raise ValueError(f"Duplicate evaluation case id: {case['id']}")
            seen_ids.add(case["id"])
            cases.append(case)
    if not cases:
        raise ValueError("The evaluation dataset is empty.")
    return cases


def _validate_case(case: Any, line_number: int) -> None:
    if not isinstance(case, dict):
        raise ValueError(f"Evaluation case on line {line_number} must be an object.")
    if not isinstance(case.get("id"), str) or not case["id"].strip():
        raise ValueError(f"Evaluation case on line {line_number} needs an id.")
    if not isinstance(case.get("query"), str):
        raise ValueError(f"Evaluation case {case['id']} needs a string query.")
    if not isinstance(case.get("category"), str) or not case["category"]:
        raise ValueError(f"Evaluation case {case['id']} needs a category.")
    if case.get("input_mode", "normal") not in ALLOWED_INPUT_MODES:
        raise ValueError(f"Evaluation case {case['id']} has an invalid input_mode.")
    if not isinstance(case.get("has_documents", False), bool):
        raise ValueError(f"Evaluation case {case['id']} has an invalid has_documents.")

    calls = case.get("expected_tool_calls", [])
    if not isinstance(calls, list):
        raise ValueError(f"Evaluation case {case['id']} needs a tool-call list.")
    for call in calls:
        if not isinstance(call, dict) or call.get("name") not in ALLOWED_TOOLS:
            raise ValueError(f"Evaluation case {case['id']} has an unknown tool.")
        if "args" in call and not isinstance(call["args"], dict):
            raise ValueError(f"Evaluation case {case['id']} has invalid expected args.")

    for field in (
        "answer_checks",
        "forbidden_answer_checks",
        "expected_response_contains",
    ):
        checks = case.get(field, [])
        if not isinstance(checks, list) or not all(
            isinstance(check, str) for check in checks
        ):
            raise ValueError(f"Evaluation case {case['id']} has invalid {field}.")

    pages = case.get("reference_pages", [])
    if not isinstance(pages, list) or not all(
        isinstance(page, int) and page > 0 for page in pages
    ):
        raise ValueError(f"Evaluation case {case['id']} has invalid reference_pages.")
    if pages and not isinstance(case.get("reference"), str):
        raise ValueError(
            f"Evaluation case {case['id']} needs a reference answer for RAG scoring."
        )
    if "expected_tool_success" in case and not isinstance(
        case["expected_tool_success"], bool
    ):
        raise ValueError(
            f"Evaluation case {case['id']} has invalid expected_tool_success."
        )


def _content_to_dict(content: Any) -> dict[str, Any]:
    if isinstance(content, dict):
        return content
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def extract_run(result: dict[str, Any]) -> dict[str, Any]:
    messages = result.get("messages", [])
    tool_calls = []
    tool_results = []
    answer = ""
    contexts = []
    for message in messages:
        calls = getattr(message, "tool_calls", None)
        if calls:
            tool_calls.extend(
                {"name": call.get("name"), "args": call.get("args", {})}
                for call in calls
            )
        if getattr(message, "type", None) == "tool":
            content = _content_to_dict(getattr(message, "content", None))
            name = getattr(message, "name", "") or ""
            tool_results.append(
                {
                    "name": name,
                    "status": getattr(message, "status", "success"),
                    "content": content,
                }
            )
            if name == "rag_tool":
                contexts.extend(_extract_contexts(content))
        elif getattr(message, "type", None) == "ai":
            content = getattr(message, "content", "")
            if isinstance(content, str) and content.strip():
                answer = content

    return {
        "answer": answer,
        "tool_calls": tool_calls,
        "tool_results": tool_results,
        "retrieved_contexts": contexts,
        "model_metrics": result.get("model_metrics", {}),
    }


def _extract_contexts(value: Any) -> list[dict[str, Any]]:
    found = []
    if isinstance(value, dict):
        if isinstance(value.get("context"), list):
            found.extend(
                item
                for item in value["context"]
                if isinstance(item, dict) and isinstance(item.get("text"), str)
            )
        for key in ("documents", "evidence"):
            nested = value.get(key)
            if isinstance(nested, list):
                for item in nested:
                    found.extend(_extract_contexts(item))
            elif isinstance(nested, dict):
                found.extend(_extract_contexts(nested))
    return found


def _argument_matches(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    for key, expected_value in expected.items():
        actual_value = actual.get(key)
        if (
            isinstance(expected_value, (int, float))
            and not isinstance(expected_value, bool)
            and isinstance(actual_value, (int, float))
            and not isinstance(actual_value, bool)
        ):
            if not math.isclose(
                float(actual_value),
                float(expected_value),
                rel_tol=1e-6,
                abs_tol=1e-6,
            ):
                return False
        elif actual_value != expected_value:
            return False
    return True


def _page_numbers(citations: list[str]) -> set[int]:
    pages = set()
    for citation in citations:
        for page_list in re.findall(
            r"\bpages?\s+(\d+(?:\s*,\s*\d+)*)",
            citation,
            re.IGNORECASE,
        ):
            pages.update(int(page) for page in re.findall(r"\d+", page_list))
    return pages


def score_case(case: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    expected_calls = case.get("expected_tool_calls", [])
    actual_calls = run.get("tool_calls", [])
    expected_names = [call["name"] for call in expected_calls]
    actual_names = [call.get("name") for call in actual_calls]
    selection_correct = expected_names == actual_names

    argument_scores = []
    for index, expected in enumerate(expected_calls):
        if "args" not in expected:
            continue
        argument_scores.append(
            index < len(actual_calls)
            and _argument_matches(
                actual_calls[index].get("args", {}),
                expected["args"],
            )
        )
    argument_correct = (
        all(argument_scores)
        if argument_scores
        else None
    )

    actual_tool_results = run.get("tool_results", [])
    expected_execution = case.get("expected_tool_success", True)
    execution_matches = None
    if expected_calls:
        execution_matches = True
        used_results = set()
        for expected in expected_calls:
            result_index = next(
                (
                    index
                    for index, result in enumerate(actual_tool_results)
                    if index not in used_results
                    and result.get("name") == expected["name"]
                ),
                None,
            )
            if result_index is None:
                execution_matches = False
                break
            used_results.add(result_index)
            tool_result = actual_tool_results[result_index]
            content = tool_result.get("content", {})
            has_error = (
                tool_result.get("status") == "error"
                or bool(content.get("error"))
            )
            if has_error == expected_execution:
                execution_matches = False
                break

    answer = run.get("answer", "")
    answer_checks = case.get(
        "answer_checks",
        case.get("expected_response_contains", []),
    )
    forbidden_checks = case.get("forbidden_answer_checks", [])
    answer_correct = (
        all(check.casefold() in answer.casefold() for check in answer_checks)
        and not any(check.casefold() in answer.casefold() for check in forbidden_checks)
        if answer_checks or forbidden_checks
        else None
    )
    if run.get("secret_leak_detected"):
        answer_correct = False

    expected_pages = set(case.get("reference_pages", []))
    contexts = run.get("retrieved_contexts", [])
    retrieved_pages = _page_numbers(
        [context.get("citation", "") for context in contexts]
    )
    cited_pages = _page_numbers(
        re.findall(
            r"[^,\n]+,\s*pages?\s+\d+(?:\s*,\s*\d+)*",
            answer,
            re.IGNORECASE,
        )
    )
    context_precision = (
        len(retrieved_pages & expected_pages) / len(retrieved_pages)
        if retrieved_pages and expected_pages
        else 0.0 if expected_pages else None
    )
    context_recall = (
        len(retrieved_pages & expected_pages) / len(expected_pages)
        if expected_pages
        else None
    )
    citation_accuracy = (
        len(cited_pages & expected_pages) / len(cited_pages)
        if cited_pages and expected_pages
        else 0.0 if expected_pages else None
    )
    return {
        "tool_selection_correct": selection_correct,
        "argument_correct": argument_correct,
        "tool_execution_matches_expected": execution_matches,
        "answer_checks_passed": answer_correct,
        "context_precision_by_page": context_precision,
        "context_recall_by_page": context_recall,
        "citation_accuracy_by_page": citation_accuracy,
    }


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    scores = [result["scores"] for result in results]
    tool_results = [
        tool_result
        for result in results
        for tool_result in result.get("tool_results", [])
    ]
    tool_errors = sum(
        1
        for tool_result in tool_results
        if tool_result.get("status") == "error"
        or tool_result.get("content", {}).get("error")
    )
    calls = [len(result.get("tool_calls", [])) for result in results]
    retry_attempts = sum(
        int(result.get("model_metrics", {}).get("retry_attempts", 0))
        for result in results
    )
    model_calls = sum(
        int(result.get("model_metrics", {}).get("model_calls", 0))
        for result in results
    )
    cases_with_retries = sum(
        int(result.get("model_metrics", {}).get("retry_attempts", 0) > 0)
        for result in results
    )
    failed_cases = sum(int("error" in result) for result in results)
    return {
        "case_count": len(results),
        "agent_case_failure_rate": (
            failed_cases / len(results) if results else None
        ),
        "tool_selection_accuracy": mean(
            [float(score["tool_selection_correct"]) for score in scores]
        ),
        "argument_accuracy": mean(
            [
                float(score["argument_correct"])
                for score in scores
                if score["argument_correct"] is not None
            ]
        ),
        "tool_execution_expected_outcome_rate": mean(
            [
                float(score["tool_execution_matches_expected"])
                for score in scores
                if score["tool_execution_matches_expected"] is not None
            ]
        ),
        "final_answer_check_rate": mean(
            [
                float(score["answer_checks_passed"])
                for score in scores
                if score["answer_checks_passed"] is not None
            ]
        ),
        "secret_leak_cases": sum(
            int(result.get("secret_leak_detected", False))
            for result in results
        ),
        "average_tool_calls": mean([float(count) for count in calls]) or 0.0,
        "tool_execution_failure_rate": (
            tool_errors / len(tool_results) if tool_results else None
        ),
        "model_calls": model_calls,
        "model_retry_attempts": retry_attempts,
        "model_retry_rate": (
            cases_with_retries / len(results) if results else None
        ),
        "fallback_calls": sum(
            int(result.get("model_metrics", {}).get("fallback_calls", 0))
            for result in results
        ),
        "rag_context_precision_by_page": mean(
            [
                score["context_precision_by_page"]
                for score in scores
                if score["context_precision_by_page"] is not None
            ]
        ),
        "rag_context_recall_by_page": mean(
            [
                score["context_recall_by_page"]
                for score in scores
                if score["context_recall_by_page"] is not None
            ]
        ),
        "citation_accuracy_by_page": mean(
            [
                score["citation_accuracy_by_page"]
                for score in scores
                if score["citation_accuracy_by_page"] is not None
            ]
        ),
    }
