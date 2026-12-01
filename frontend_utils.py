from __future__ import annotations

import json
import re
import textwrap
from typing import Any

import pymupdf


def message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            item["text"]
            for item in content
            if isinstance(item, dict)
            and item.get("type") == "text"
            and isinstance(item.get("text"), str)
        )
    return ""


def _plain_markdown(value: str) -> str:
    value = re.sub(r"```[^\n]*\n(.*?)```", r"\1", value, flags=re.DOTALL)
    value = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"[Image: \1]", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", value)
    value = re.sub(r"`([^`]*)`", r"\1", value)
    value = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", value)
    value = re.sub(r"[*_~]{1,3}", "", value)
    return value


def conversation_to_pdf(messages: list[dict[str, Any]]) -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    y = 52

    def insert_line(line: str, *, fontsize: int = 10, color=(0.12, 0.15, 0.2)):
        nonlocal page, y
        if y > 790:
            page = document.new_page(width=595, height=842)
            y = 48
        safe_line = line.encode("cp1252", errors="replace").decode("cp1252")
        page.insert_text(
            pymupdf.Point(48, y),
            safe_line,
            fontsize=fontsize,
            fontname="helv",
            color=color,
        )
        y += max(13, int(fontsize * 1.5))

    insert_line("RAG Chat Conversation", fontsize=18, color=(0.08, 0.22, 0.4))
    insert_line("")
    for item in messages:
        role = "You" if item.get("role") == "user" else "Assistant"
        insert_line(role, fontsize=11, color=(0.08, 0.22, 0.4))
        content = _plain_markdown(message_content_to_text(item.get("content")))
        for paragraph in content.splitlines():
            lines = textwrap.wrap(
                paragraph,
                width=94,
                replace_whitespace=False,
                break_long_words=True,
                break_on_hyphens=False,
            )
            for line in lines or [""]:
                insert_line(line)
        sources = item.get("sources", [])
        if sources:
            insert_line("Sources:", fontsize=9, color=(0.2, 0.3, 0.4))
            for source in sources:
                citation = source.get("citation")
                if isinstance(citation, str):
                    for line in textwrap.wrap(
                        f"- {citation}",
                        width=94,
                        break_long_words=True,
                        break_on_hyphens=False,
                    ):
                        insert_line(line, fontsize=9)
        insert_line("")

    for page_number, pdf_page in enumerate(document, start=1):
        pdf_page.insert_text(
            pymupdf.Point(500, 820),
            f"{page_number} / {document.page_count}",
            fontsize=8,
            fontname="helv",
            color=(0.4, 0.4, 0.4),
        )
    try:
        return document.tobytes()
    finally:
        document.close()


def _parse_tool_content(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def extract_rag_sources(messages: list[Any]) -> list[dict[str, str]]:
    sources = []

    def visit(value: Any) -> None:
        value = _parse_tool_content(value)
        if isinstance(value, dict):
            citation = value.get("citation")
            text = value.get("text")
            if isinstance(citation, str) and isinstance(text, str):
                sources.append({"citation": citation, "text": text})
                return
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for message in messages:
        tool_name = getattr(message, "name", None)
        content = _parse_tool_content(getattr(message, "content", None))
        if tool_name == "rag_tool":
            visit(content)

    unique = []
    seen = set()
    for source in sources:
        key = (source["citation"], source["text"])
        if key not in seen:
            seen.add(key)
            unique.append(source)
    return unique
