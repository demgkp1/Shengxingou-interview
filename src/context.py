"""Token budgeting, tool output truncation, and atomic history compression.

Design rationale:
- Prompt assembly keeps the static system prompt as the immutable prefix (followed
  by turn-stable recalled memory and session summary) to maximize LLM KV-cache reuse.
- Conversation history is partitioned into atomic user-initiated interaction groups
  so eviction never slices off an assistant(tool_calls) message while leaving its
  dependent role="tool" messages orphaned — which OpenAI-compatible APIs reject.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from src.memory import MemoryEntry, MemoryStore
from src.session import SessionData

_MAX_SUMMARY_CHARS = 800
_MESSAGE_OVERHEAD_TOKENS = 4


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3000 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0xFF00 <= code <= 0xFFEF
    )


def estimate_tokens(text: str) -> int:
    """Estimate token count distinguishing CJK (~1.5 chars/token) vs non-CJK (~4 chars/token)."""
    if not text:
        return 0
    cjk_count = sum(1 for ch in text if _is_cjk_char(ch))
    other_count = len(text) - cjk_count
    return math.ceil(cjk_count / 1.5 + other_count / 4.0)


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate total tokens across a list of OpenAI-format chat messages."""
    total = 0
    for msg in messages:
        total += _MESSAGE_OVERHEAD_TOKENS
        content = msg.get("content")
        if isinstance(content, str) and content:
            total += estimate_tokens(content)
        elif content is not None and not isinstance(content, str):
            total += estimate_tokens(json.dumps(content, ensure_ascii=False, default=str))

        tool_calls = msg.get("tool_calls")
        if tool_calls:
            total += estimate_tokens(json.dumps(tool_calls, ensure_ascii=False, default=str))
    return total


def truncate_tool_output(text: str, max_chars: int = 1500) -> tuple[str, bool]:
    """Truncate oversized tool output while preserving the prefix and exact omitted char count."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be > 0, got {max_chars}")
    if len(text) <= max_chars:
        return text, False

    # Compute prefix length so the resulting string fits within max_chars whenever
    # max_chars can comfortably hold the truncation marker plus non-empty content.
    omitted = len(text) - max_chars
    suffix = f"\n...[truncated {omitted} chars]"
    keep = max_chars - len(suffix)
    if keep > 0:
        omitted = len(text) - keep
        suffix = f"\n...[truncated {omitted} chars]"
        keep = max_chars - len(suffix)
        if keep > 0:
            omitted = len(text) - keep
            suffix = f"\n...[truncated {omitted} chars]"
            return f"{text[:keep]}{suffix}", True

    # Fallback for tiny max_chars budgets: keep max_chars prefix and append notice.
    fallback_omitted = len(text) - max_chars
    return f"{text[:max_chars]}\n...[truncated {fallback_omitted} chars]", True


def _collapse_snippet(text: str, max_len: int) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) > max_len:
        return f"{collapsed[:max_len]}..."
    return collapsed


def _partition_atomic_groups(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split chat messages into atomic interaction groups starting at each user turn.

    OpenAI-compatible APIs reject orphaned role="tool" messages whose preceding
    assistant(tool_calls) message was removed. Grouping every user prompt together
    with all subsequent assistant/tool messages until the next user prompt guarantees
    eviction always removes complete request-tool-response units.
    """
    groups: list[list[dict[str, Any]]] = []
    for msg in messages:
        if msg.get("role") == "user" or not groups:
            groups.append([msg])
        else:
            groups[-1].append(msg)
    return groups


def _summarize_group(group: list[dict[str, Any]]) -> str:
    """Produce a compact deterministic 1-line summary for an evicted interaction group."""
    user_snippet = ""
    assistant_snippet = ""
    tool_names: list[str] = []
    seen_tools: set[str] = set()

    for msg in group:
        role = msg.get("role")
        content = msg.get("content")
        if role == "user" and not user_snippet and isinstance(content, str) and content.strip():
            user_snippet = _collapse_snippet(content, 80)
        elif role == "assistant":
            raw_tool_calls = msg.get("tool_calls")
            if isinstance(raw_tool_calls, list):
                for tc in raw_tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function")
                    name = fn.get("name") if isinstance(fn, dict) else tc.get("name")
                    if isinstance(name, str) and name and name not in seen_tools:
                        seen_tools.add(name)
                        tool_names.append(name)
            if isinstance(content, str) and content.strip():
                assistant_snippet = _collapse_snippet(content, 100)
        elif role == "tool":
            name = msg.get("name")
            if isinstance(name, str) and name and name not in seen_tools:
                seen_tools.add(name)
                tool_names.append(name)

    parts: list[str] = []
    if user_snippet:
        parts.append(f"问:{user_snippet}")
    if tool_names:
        parts.append(f"工具:{','.join(tool_names)}")
    if assistant_snippet:
        parts.append(f"答:{assistant_snippet}")
    return "- " + (" | ".join(parts) if parts else "(空轮次)")


def _append_summary(existing_summary: str, new_line: str, max_chars: int = _MAX_SUMMARY_CHARS) -> str:
    """Append a summary line and retain the newest lines within the character cap."""
    lines = [line for line in existing_summary.splitlines() if line.strip()]
    lines.append(new_line)

    while len(lines) > 1 and len("\n".join(lines)) > max_chars:
        lines.pop(0)

    joined = "\n".join(lines)
    if len(joined) > max_chars:
        joined = joined[: max(1, max_chars - 3)] + "..."
    return joined


@dataclass(slots=True)
class ContextBuildResult:
    """Result of context window assembly and optional compression."""

    messages: list[dict[str, Any]]
    estimated_tokens: int
    compressed: bool = False
    evicted_groups: int = 0
    summary_updated: bool = False


class ContextManager:
    """Manages prompt assembly, tool output truncation, and token-bounded history compression."""

    def __init__(
        self,
        *,
        max_context_tokens: int = 4000,
        max_tool_output_chars: int = 1500,
        min_recent_groups: int = 1,
    ) -> None:
        if max_context_tokens <= 0:
            raise ValueError(f"max_context_tokens must be > 0, got {max_context_tokens}")
        if max_tool_output_chars <= 0:
            raise ValueError(f"max_tool_output_chars must be > 0, got {max_tool_output_chars}")
        self.max_context_tokens = max_context_tokens
        self.max_tool_output_chars = max_tool_output_chars
        self.min_recent_groups = max(1, min_recent_groups)

    def prepare_tool_content(self, raw_content: str) -> tuple[str, bool]:
        return truncate_tool_output(raw_content, max_chars=self.max_tool_output_chars)

    @staticmethod
    def _assemble(
        *,
        system_prompt: str,
        memory_block: str,
        summary: str,
        groups: list[list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        # Strictly KV-cache friendly order: static system prompt first, followed by
        # turn-stable recalled memory, rolling summary, and kept atomic history groups.
        assembled: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        if memory_block:
            assembled.append({"role": "system", "content": memory_block})
        if summary:
            assembled.append({"role": "system", "content": f"[历史对话摘要]\n{summary}"})
        for group in groups:
            for msg in group:
                assembled.append(dict(msg))
        return assembled

    def build_messages(
        self,
        *,
        system_prompt: str,
        session: SessionData,
        recalled_memories: list[MemoryEntry] | None = None,
    ) -> ContextBuildResult:
        memory_block = MemoryStore.format_for_prompt(recalled_memories or [])
        groups = _partition_atomic_groups(session.messages)

        assembled = self._assemble(
            system_prompt=system_prompt,
            memory_block=memory_block,
            summary=session.summary,
            groups=groups,
        )
        estimated = estimate_messages_tokens(assembled)

        evicted_groups = 0
        summary_updated = False

        # Evict oldest complete interaction groups while over budget, always retaining
        # at least min_recent_groups (default 1: the in-flight turn).
        while estimated > self.max_context_tokens and len(groups) > self.min_recent_groups:
            oldest_group = groups.pop(0)
            evicted_groups += 1
            group_line = _summarize_group(oldest_group)
            updated_summary = _append_summary(session.summary, group_line)
            if updated_summary != session.summary:
                session.summary = updated_summary
                summary_updated = True

            assembled = self._assemble(
                system_prompt=system_prompt,
                memory_block=memory_block,
                summary=session.summary,
                groups=groups,
            )
            estimated = estimate_messages_tokens(assembled)

        if evicted_groups > 0:
            # Persist truncated history back onto session so evicted groups are not
            # re-summarized on subsequent rounds or turns.
            session.messages = [msg for group in groups for msg in group]

        return ContextBuildResult(
            messages=assembled,
            estimated_tokens=estimated,
            compressed=evicted_groups > 0,
            evicted_groups=evicted_groups,
            summary_updated=summary_updated,
        )
