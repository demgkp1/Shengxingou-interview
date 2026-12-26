"""Parser for normalizing raw LLM outputs into structured thoughts, tool calls, and replies.

Design rationale:
- Models may expose chain-of-thought either via provider-native `reasoning_content`
  or inline `<thought>...</thought>` tags; normalizing both keeps trace logs consistent
  while preventing internal reasoning from leaking into user-facing replies.
- Malformed or non-object JSON in tool arguments is captured as `parse_error` rather
  than raising an exception, so the agent runtime can feed a structured validation
  error back to the LLM in a `role="tool"` message and let it self-correct.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

_THOUGHT_TAG_RE = re.compile(r"<thought>(.*?)</thought>", re.IGNORECASE | re.DOTALL)


@dataclass(slots=True)
class RawToolCall:
    """Raw tool call assembled from an LLM response or SSE delta stream."""

    id: str
    name: str
    arguments_raw: str


@dataclass(slots=True)
class ToolCallRequest:
    """Normalized tool invocation request ready for registry validation/execution."""

    id: str
    name: str
    arguments: dict[str, Any] | None
    raw_arguments: str
    parse_error: str | None = None


@dataclass(slots=True)
class ParsedLLMOutput:
    """Structured result of parsing one LLM round."""

    thought: str | None
    tool_calls: list[ToolCallRequest]
    final_answer: str | None
    raw_content: str
    parse_errors: list[str] = field(default_factory=list)


def parse_llm_response(
    content: str,
    raw_tool_calls: list[RawToolCall] | None = None,
    reasoning_content: str | None = None,
) -> ParsedLLMOutput:
    """Parse raw LLM text, optional reasoning, and raw tool calls without crashing on bad JSON."""
    raw_content = content or ""
    thought_parts: list[str] = []

    if reasoning_content and reasoning_content.strip():
        thought_parts.append(reasoning_content.strip())

    for match in _THOUGHT_TAG_RE.finditer(raw_content):
        extracted = match.group(1).strip()
        if extracted:
            thought_parts.append(extracted)

    clean_content = _THOUGHT_TAG_RE.sub("", raw_content).strip()

    tool_calls: list[ToolCallRequest] = []
    parse_errors: list[str] = []

    for raw_tc in raw_tool_calls or []:
        raw_args = raw_tc.arguments_raw or ""
        arguments: dict[str, Any] | None
        parse_error: str | None = None

        if not raw_args.strip():
            arguments = {}
        else:
            # Capture invalid JSON or non-object payloads as parse_error instead of raising:
            # crashing aborts the entire turn, whereas surfacing the error lets the runtime
            # return a structured tool failure so the LLM can repair its arguments next round.
            try:
                decoded = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                arguments = None
                parse_error = (
                    f"Tool '{raw_tc.name}' received invalid JSON arguments: "
                    f"{exc.msg} (line {exc.lineno}, column {exc.colno})"
                )
                parse_errors.append(parse_error)
            else:
                if isinstance(decoded, dict):
                    arguments = decoded
                else:
                    arguments = None
                    parse_error = (
                        f"Tool '{raw_tc.name}' arguments must decode to a JSON object, "
                        f"got {type(decoded).__name__}"
                    )
                    parse_errors.append(parse_error)

        tool_calls.append(
            ToolCallRequest(
                id=raw_tc.id,
                name=raw_tc.name,
                arguments=arguments,
                raw_arguments=raw_args,
                parse_error=parse_error,
            )
        )

    if tool_calls:
        # Any text emitted alongside tool calls is intermediate planning/narration, not a final reply.
        if clean_content:
            thought_parts.append(clean_content)
        final_answer: str | None = None
    else:
        final_answer = clean_content.strip()

    thought = "\n".join(thought_parts) if thought_parts else None
    return ParsedLLMOutput(
        thought=thought,
        tool_calls=tool_calls,
        final_answer=final_answer,
        raw_content=raw_content,
        parse_errors=parse_errors,
    )
