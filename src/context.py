"""Token budgeting, tool output truncation, and atomic-group history compression."""
from __future__ import annotations

import json, math
from dataclasses import dataclass
from typing import Any

from src.session import SessionData

_MAX_SUMMARY_CHARS = 800
_MESSAGE_OVERHEAD_TOKENS = 4
_COMPACT_MARKER = "\n...[已压缩截断]"
_COMPACT_MIN = "[已压缩截断]"
_COMPACT_HEAD_CHARS = 120

def estimate_tokens(text: str) -> int:
    """Estimate tokens: CJK ~1.5 chars/token, non-CJK ~4 chars/token."""
    if not text:
        return 0
    cjk = sum(1 for c in text if 0x3000 <= ord(c) <= 0x9FFF or 0xF900 <= ord(c) <= 0xFAFF or 0xFF00 <= ord(c) <= 0xFFEF)
    return math.ceil(cjk / 1.5 + (len(text) - cjk) / 4.0)

def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        total += _MESSAGE_OVERHEAD_TOKENS
        content = msg.get("content")
        if content is not None:
            total += estimate_tokens(content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str))
        if msg.get("tool_calls"):
            total += estimate_tokens(json.dumps(msg["tool_calls"], ensure_ascii=False, default=str))
    return total

def truncate_tool_output(text: str, max_chars: int = 1500) -> tuple[str, bool]:
    if max_chars <= 0:
        raise ValueError(f"max_chars must be > 0, got {max_chars}")
    if len(text) <= max_chars:
        return text, False
    keep = max_chars
    for _ in range(4):
        suffix = f"\n...[truncated {len(text) - keep} chars]"
        next_keep = max_chars - len(suffix)
        if next_keep <= 0:
            return f"{text[:max_chars]}\n...[truncated {len(text) - max_chars} chars]", True
        if next_keep == keep:
            return f"{text[:keep]}{suffix}", True
        keep = next_keep
    return f"{text[:keep]}\n...[truncated {len(text) - keep} chars]", True

def _snippet(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return f"{flat[:limit]}..." if len(flat) > limit else flat

def _partition_atomic_groups(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split at role=='user' so assistant(tool_calls) and role=='tool' never separate."""
    groups: list[list[dict[str, Any]]] = []
    for msg in messages:
        if msg.get("role") == "user" or not groups:
            groups.append([msg])
        else:
            groups[-1].append(msg)
    return groups

def _summarize_group(group: list[dict[str, Any]]) -> str:
    user_txt, reply_txt, tools = "", "", []
    for msg in group:
        role, content = msg.get("role"), msg.get("content")
        if role == "user" and not user_txt and isinstance(content, str) and content.strip():
            user_txt = _snippet(content, 80)
        elif role == "assistant":
            for tc in msg.get("tool_calls") or ():
                fn = tc.get("function") if isinstance(tc, dict) else None
                name = fn.get("name") if isinstance(fn, dict) else (tc.get("name") if isinstance(tc, dict) else None)
                if isinstance(name, str) and name and name not in tools:
                    tools.append(name)
            if isinstance(content, str) and content.strip():
                reply_txt = _snippet(content, 100)
        elif role == "tool" and isinstance(msg.get("name"), str) and msg["name"] and msg["name"] not in tools:
            tools.append(msg["name"])
    parts = [p for p in (f"问:{user_txt}" if user_txt else "", f"工具:{','.join(tools)}" if tools else "", f"答:{reply_txt}" if reply_txt else "") if p]
    return "- " + (" | ".join(parts) if parts else "(空轮次)")

def _append_summary(existing: str, line: str, max_chars: int = _MAX_SUMMARY_CHARS) -> str:
    lines = [ln for ln in existing.splitlines() if ln.strip()] + [line]
    while len(lines) > 1 and len("\n".join(lines)) > max_chars:
        lines.pop(0)
    joined = "\n".join(lines)
    return joined[: max(1, max_chars - 3)] + "..." if len(joined) > max_chars else joined

@dataclass(slots=True)
class ContextBuildResult:
    messages: list[dict[str, Any]]
    estimated_tokens: int
    compressed: bool = False
    evicted_groups: int = 0
    summary_updated: bool = False

class ContextManager:
    """KV-cache friendly prompt assembly, tool truncation, and atomic history compression."""
    def __init__(self, max_context_tokens: int = 4000, max_tool_output_chars: int = 1500, min_recent_groups: int = 1) -> None:
        if max_context_tokens <= 0 or max_tool_output_chars <= 0:
            raise ValueError("max_context_tokens and max_tool_output_chars must be > 0")
        self.max_context_tokens = max_context_tokens
        self.max_tool_output_chars = max_tool_output_chars
        self.min_recent_groups = max(1, min_recent_groups)
    def prepare_tool_content(self, raw_content: str) -> tuple[str, bool]:
        return truncate_tool_output(raw_content, max_chars=self.max_tool_output_chars)
    @staticmethod
    def _assemble(system_prompt: str, summary: str, groups: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
        head = [{"role": "system", "content": system_prompt}]
        if summary:
            head.append({"role": "system", "content": f"[历史对话摘要]\n{summary}"})
        return head + [dict(m) for g in groups for m in g]
    @staticmethod
    def _trim_tool_messages(assembled: list[dict[str, Any]], msg_budget: int) -> bool:
        trimmed = False
        fixed_tokens = estimate_messages_tokens([m for m in assembled if m.get("role") != "tool"])
        min_floor = _COMPACT_HEAD_CHARS if fixed_tokens >= msg_budget else 0
        while estimate_messages_tokens(assembled) > msg_budget:
            candidates = [
                (len(m["content"]), idx)
                for idx, m in enumerate(assembled)
                if m.get("role") == "tool"
                and isinstance(m.get("content"), str)
                and m["content"] != _COMPACT_MIN
                and (not min_floor or len(m["content"].removesuffix(_COMPACT_MARKER)) > min_floor)
            ]
            if not candidates:
                break
            _, idx = max(candidates)
            raw = assembled[idx]["content"]
            base = raw.removesuffix(_COMPACT_MARKER)
            if min_floor:
                assembled[idx]["content"] = f"{base[:min_floor]}{_COMPACT_MARKER}"
            else:
                excess = estimate_messages_tokens(assembled) - msg_budget
                cur_toks = estimate_tokens(raw)
                if cur_toks - excess <= estimate_tokens(_COMPACT_MIN) and len(base) <= _COMPACT_HEAD_CHARS:
                    assembled[idx]["content"] = _COMPACT_MIN if len(base) <= 24 else f"{base[: max(16, len(base) // 2)]}{_COMPACT_MARKER}"
                else:
                    ratio = max(0.1, (cur_toks - excess) / max(1, cur_toks))
                    target = max(_COMPACT_HEAD_CHARS if len(base) > _COMPACT_HEAD_CHARS else 16, int(len(base) * ratio) - len(_COMPACT_MARKER))
                    keep = min(len(base) - 1, target)
                    assembled[idx]["content"] = f"{base[:keep]}{_COMPACT_MARKER}" if keep > 0 else _COMPACT_MIN
            trimmed = True
        return trimmed
    def build_messages(
        self,
        *,
        system_prompt: str,
        session: SessionData,
        tools: list[dict[str, Any]] | None = None,
    ) -> ContextBuildResult:
        schema_tokens = estimate_tokens(json.dumps(tools, ensure_ascii=False, default=str)) if tools else 0
        groups = _partition_atomic_groups(session.messages)
        assembled = self._assemble(system_prompt, session.summary, groups)
        estimated, evicted, summary_updated, compressed = estimate_messages_tokens(assembled) + schema_tokens, 0, False, False
        while estimated > self.max_context_tokens and len(groups) > self.min_recent_groups:
            evicted += 1
            compressed = True
            updated = _append_summary(session.summary, _summarize_group(groups.pop(0)))
            if updated != session.summary:
                session.summary, summary_updated = updated, True
            assembled = self._assemble(system_prompt, session.summary, groups)
            estimated = estimate_messages_tokens(assembled) + schema_tokens
        if evicted > 0:
            session.messages = [m for g in groups for m in g]
        if estimated > self.max_context_tokens:
            if session.summary:
                assembled = self._assemble(system_prompt, "", groups)
                estimated = estimate_messages_tokens(assembled) + schema_tokens
                compressed = True
            if estimated > self.max_context_tokens and self._trim_tool_messages(assembled, self.max_context_tokens - schema_tokens):
                estimated = estimate_messages_tokens(assembled) + schema_tokens
                compressed = True
        return ContextBuildResult(assembled, estimated, compressed, evicted, summary_updated)
