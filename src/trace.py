"""Structured execution tracing and JSONL persistence for mini-agent.

Design rationale:
- Every phase of an agent turn (memory recall, context compression, LLM call,
  tool call, error, final) is recorded as a flat, JSON-serializable TraceEvent.
- Appending JSONL lines incrementally ensures partial execution traces survive
  abrupt interruptions and can be inspected with standard CLI tools.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_UNSAFE_CHARS_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_filename_stem(session_id: str) -> str:
    """Convert an arbitrary session_id into a collision-resistant, path-safe filename stem."""
    if _SAFE_ID_RE.match(session_id):
        return session_id
    digest = hashlib.sha1(session_id.encode("utf-8")).hexdigest()[:10]
    cleaned = _UNSAFE_CHARS_RE.sub("_", session_id).strip("._-")[:48]
    prefix = cleaned or "session"
    return f"{prefix}_{digest}"


def _format_preview(value: Any, *, max_len: int | None) -> str:
    if isinstance(value, str):
        text = " ".join(value.split())
    else:
        text = json.dumps(value, ensure_ascii=False, default=str)
    if max_len is not None and len(text) > max_len:
        return f"{text[:max_len]}..."
    return text


@dataclass(slots=True)
class TraceEvent:
    """Single structured step within an agent turn."""

    trace_id: str
    session_id: str
    round: int
    step_type: str  # "memory_recall" | "context_compress" | "llm_call" | "tool_call" | "error" | "final"
    timestamp: str
    duration_ms: float = 0.0
    status: str = "ok"
    tool_name: str | None = None
    arguments: dict[str, Any] | str | None = None
    result: Any = None
    thought: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    token_estimated: bool = False
    retry_count: int = 0
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "round": self.round,
            "step_type": self.step_type,
            "timestamp": self.timestamp,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "result": self.result,
            "thought": self.thought,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "token_estimated": self.token_estimated,
            "retry_count": self.retry_count,
            "error": self.error,
            "metadata": dict(self.metadata),
        }


@dataclass(slots=True)
class TurnTrace:
    """Aggregated trace for one complete user interaction turn."""

    trace_id: str
    session_id: str
    user_message: str
    events: list[TraceEvent] = field(default_factory=list)
    total_duration_ms: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0

    def add_event(self, event: TraceEvent) -> None:
        self.events.append(event)
        if event.prompt_tokens is not None:
            self.total_prompt_tokens += event.prompt_tokens
        if event.completion_tokens is not None:
            self.total_completion_tokens += event.completion_tokens

    def tool_calls(self) -> list[TraceEvent]:
        return [e for e in self.events if e.step_type == "tool_call"]

    def to_dict(self) -> dict[str, Any]:
        total_tokens = self.total_prompt_tokens + self.total_completion_tokens
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "user_message": self.user_message,
            "total_duration_ms": self.total_duration_ms,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": total_tokens,
            "event_count": len(self.events),
            "tool_call_count": len(self.tool_calls()),
            "events": [e.to_dict() for e in self.events],
        }

    def format_summary(self, verbose: bool = False) -> str:
        total_tokens = self.total_prompt_tokens + self.total_completion_tokens
        estimated_any = any(e.token_estimated for e in self.events if e.step_type == "llm_call")
        est_tag = " (est)" if estimated_any else ""
        lines = [
            (
                f"[Trace {self.trace_id}] session={self.session_id} "
                f"duration={self.total_duration_ms:.1f}ms "
                f"tokens=in:{self.total_prompt_tokens}/out:{self.total_completion_tokens}"
                f"/total:{total_tokens}{est_tag} "
                f"tools={len(self.tool_calls())}"
            )
        ]

        for idx, event in enumerate(self.events, start=1):
            prefix = f"  {idx}. [R{event.round}] {event.step_type}"
            if event.step_type == "memory_recall":
                count = event.metadata.get("count", len(event.result) if isinstance(event.result, list) else 0)
                lines.append(f"{prefix} status={event.status} count={count} ({event.duration_ms:.1f}ms)")
                if verbose and event.result is not None:
                    lines.append(f"      recalled: {_format_preview(event.result, max_len=500)}")

            elif event.step_type == "context_compress":
                evicted = event.metadata.get("evicted_groups", 0)
                est_tok = event.metadata.get("estimated_tokens", 0)
                summary_upd = event.metadata.get("summary_updated", False)
                lines.append(
                    f"{prefix} status={event.status} evicted_groups={evicted} "
                    f"estimated_tokens={est_tok} summary_updated={summary_upd}"
                )

            elif event.step_type == "llm_call":
                tok_in = event.prompt_tokens if event.prompt_tokens is not None else 0
                tok_out = event.completion_tokens if event.completion_tokens is not None else 0
                est = " (est)" if event.token_estimated else ""
                tool_cnt = event.metadata.get("tool_call_count", 0)
                retry_part = f" retries={event.retry_count}" if event.retry_count else ""
                lines.append(
                    f"{prefix} status={event.status} ({event.duration_ms:.1f}ms) "
                    f"tokens={tok_in}/{tok_out}{est} tool_calls={tool_cnt}{retry_part}"
                )
                if event.error:
                    lines.append(f"      error: {event.error}")
                if verbose and event.thought:
                    lines.append(f"      thought: {_format_preview(event.thought, max_len=500)}")

            elif event.step_type == "tool_call":
                name = event.tool_name or "unknown"
                retry_part = f" retries={event.retry_count}" if event.retry_count else ""
                trunc_part = " [truncated]" if event.metadata.get("truncated") else ""
                header = f"{prefix}:{name} status={event.status} ({event.duration_ms:.1f}ms){retry_part}{trunc_part}"
                if not verbose and event.arguments is not None:
                    header += f" args={_format_preview(event.arguments, max_len=80)}"
                lines.append(header)
                if verbose:
                    if event.arguments is not None:
                        lines.append(f"      args: {_format_preview(event.arguments, max_len=None)}")
                    if event.result is not None:
                        lines.append(f"      result: {_format_preview(event.result, max_len=500)}")
                if event.error:
                    lines.append(f"      error: {event.error}")

            elif event.step_type == "error":
                lines.append(f"{prefix} status={event.status} error={event.error or 'unknown error'}")

            elif event.step_type == "final":
                lines.append(f"{prefix} status={event.status} ({event.duration_ms:.1f}ms)")
                if verbose and event.result is not None:
                    lines.append(f"      reply: {_format_preview(event.result, max_len=500)}")

            else:
                detail = f" error={event.error}" if event.error else ""
                lines.append(f"{prefix} status={event.status} ({event.duration_ms:.1f}ms){detail}")
                if verbose and event.result is not None:
                    lines.append(f"      result: {_format_preview(event.result, max_len=500)}")

        return "\n".join(lines)


class TraceLogger:
    """Append-only JSONL trace logger partitioned by sanitized session_id."""

    def __init__(self, traces_dir: Path | str) -> None:
        self.traces_dir = Path(traces_dir)

    def _trace_path(self, session_id: str) -> Path:
        safe_id = _safe_filename_stem(session_id)
        return self.traces_dir / f"{safe_id}.jsonl"

    def _append_record(self, session_id: str, record: dict[str, Any]) -> None:
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        path = self._trace_path(session_id)
        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)

    def log_event(self, event: TraceEvent) -> None:
        record = {"record_type": "event", **event.to_dict()}
        self._append_record(event.session_id, record)

    def log_turn(self, turn_trace: TurnTrace) -> None:
        record = {
            "record_type": "turn_summary",
            "timestamp": _utc_now_iso(),
            "trace_id": turn_trace.trace_id,
            "session_id": turn_trace.session_id,
            "user_message": turn_trace.user_message,
            "total_duration_ms": turn_trace.total_duration_ms,
            "total_prompt_tokens": turn_trace.total_prompt_tokens,
            "total_completion_tokens": turn_trace.total_completion_tokens,
            "total_tokens": turn_trace.total_prompt_tokens + turn_trace.total_completion_tokens,
            "event_count": len(turn_trace.events),
            "tool_calls": [
                {
                    "tool_name": event.tool_name,
                    "status": event.status,
                    "duration_ms": event.duration_ms,
                }
                for event in turn_trace.tool_calls()
            ],
        }
        self._append_record(turn_trace.session_id, record)
