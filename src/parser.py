"""Normalize raw LLM outputs into structured thoughts, tool calls, and final replies."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

_THOUGHT_RE = re.compile(r"<(thought|think)>(.*?)</\1>", re.IGNORECASE | re.DOTALL)


@dataclass(slots=True)
class RawToolCall:
    id: str
    name: str
    arguments_raw: str


@dataclass(slots=True)
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any] | None
    raw_arguments: str
    parse_error: str | None = None


@dataclass(slots=True)
class ParsedLLMOutput:
    thought: str | None
    tool_calls: list[ToolCallRequest]
    final_answer: str | None
    raw_content: str
    parse_errors: list[str] = field(default_factory=list)


def _decode_tool_args(name: str, raw_args: str) -> tuple[dict[str, Any] | None, str | None]:
    # Capture bad JSON as parse_error instead of raising so the LLM can self-repair next round.
    if not raw_args.strip():
        return {}, None
    try:
        decoded = json.loads(raw_args)
    except json.JSONDecodeError as exc:
        return None, f"Tool '{name}' received invalid JSON arguments: {exc.msg} (line {exc.lineno}, col {exc.colno})"
    if not isinstance(decoded, dict):
        return None, f"Tool '{name}' arguments must be a JSON object, got {type(decoded).__name__}"
    return decoded, None


def parse_llm_response(
    content: str,
    raw_tool_calls: list[RawToolCall] | None = None,
    reasoning_content: str | None = None,
) -> ParsedLLMOutput:
    """Extract thoughts/reasoning, parse tool call JSON safely, and separate intermediate narration."""
    raw_content = content or ""
    thoughts = [reasoning_content.strip()] if reasoning_content and reasoning_content.strip() else []
    thoughts.extend(m.group(2).strip() for m in _THOUGHT_RE.finditer(raw_content) if m.group(2).strip())
    clean_content = _THOUGHT_RE.sub("", raw_content).strip()

    tool_calls: list[ToolCallRequest] = []
    for raw_tc in raw_tool_calls or []:
        raw_args = raw_tc.arguments_raw or ""
        arguments, error = _decode_tool_args(raw_tc.name, raw_args)
        tool_calls.append(ToolCallRequest(raw_tc.id, raw_tc.name, arguments, raw_args, error))
    parse_errors = [tc.parse_error for tc in tool_calls if tc.parse_error]

    if tool_calls and clean_content:
        thoughts.append(clean_content)
    return ParsedLLMOutput(
        "\n".join(thoughts) or None, tool_calls, None if tool_calls else clean_content, raw_content, parse_errors
    )
