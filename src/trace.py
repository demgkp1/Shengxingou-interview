"""Structured execution tracing and append-only JSONL persistence."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from src.session import _safe_id, _utc_now

def _preview(value: Any, limit: int | None) -> str:
    text = " ".join(value.split()) if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return f"{text[:limit]}..." if limit is not None and len(text) > limit else text

@dataclass(slots=True)
class TraceEvent:
    trace_id: str
    session_id: str
    round: int
    step_type: str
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
        return {f.name: getattr(self, f.name) for f in fields(self)} | {"metadata": dict(self.metadata)}

@dataclass(slots=True)
class TurnTrace:
    trace_id: str
    session_id: str
    user_message: str
    events: list[TraceEvent] = field(default_factory=list)
    total_duration_ms: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    def add_event(self, event: TraceEvent) -> None:
        self.events.append(event)
        self.total_prompt_tokens += event.prompt_tokens or 0
        self.total_completion_tokens += event.completion_tokens or 0
    def tool_calls(self) -> list[TraceEvent]:
        return [e for e in self.events if e.step_type == "tool_call"]
    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id, "session_id": self.session_id, "user_message": self.user_message,
            "total_duration_ms": self.total_duration_ms, "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
            "event_count": len(self.events), "tool_call_count": len(self.tool_calls()),
            "events": [e.to_dict() for e in self.events],
        }
    def format_summary(self, verbose: bool = False) -> str:
        total = self.total_prompt_tokens + self.total_completion_tokens
        est = " (est)" if any(e.token_estimated for e in self.events if e.step_type == "llm_call") else ""
        lines = [f"[Trace {self.trace_id}] session={self.session_id} duration={self.total_duration_ms:.1f}ms tokens=in:{self.total_prompt_tokens}/out:{self.total_completion_tokens}/total:{total}{est} tools={len(self.tool_calls())}"]
        for idx, ev in enumerate(self.events, 1):
            base = f"  {idx}. [R{ev.round}] {ev.step_type}"
            retry = f" retries={ev.retry_count}" if ev.retry_count else ""
            if ev.step_type == "llm_call":
                tag = " (est)" if ev.token_estimated else ""
                lines.append(f"{base} status={ev.status} ({ev.duration_ms:.1f}ms) tokens={ev.prompt_tokens or 0}/{ev.completion_tokens or 0}{tag} tool_calls={ev.metadata.get('tool_call_count', 0)}{retry}")
                if verbose and ev.thought:
                    lines.append(f"      thought: {_preview(ev.thought, 500)}")
            elif ev.step_type == "tool_call":
                trunc = " [truncated]" if ev.metadata.get("truncated") else ""
                args_str = "" if verbose or ev.arguments is None else f" args={_preview(ev.arguments, 80)}"
                lines.append(f"{base}:{ev.tool_name or 'unknown'} status={ev.status} ({ev.duration_ms:.1f}ms){retry}{trunc}{args_str}")
                if verbose and ev.arguments is not None:
                    lines.append(f"      args: {_preview(ev.arguments, None)}")
            elif ev.step_type == "context_compress":
                lines.append(f"{base} evicted_groups={ev.metadata.get('evicted_groups', 0)} estimated_tokens={ev.metadata.get('estimated_tokens', 0)}")
            else:
                lines.append(f"{base} status={ev.status} ({ev.duration_ms:.1f}ms)")
            if verbose and ev.result is not None:
                lines.append(f"      result: {_preview(ev.result, 500)}")
            if ev.error:
                lines.append(f"      error: {ev.error}")
        return "\n".join(lines)

class TraceLogger:
    def __init__(self, traces_dir: Path | str) -> None:
        self.traces_dir = Path(traces_dir)
    def _append(self, session_id: str, record: dict[str, Any]) -> None:
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        with (self.traces_dir / f"{_safe_id(session_id)}.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    def log_event(self, event: TraceEvent) -> None:
        self._append(event.session_id, {"record_type": "event", **event.to_dict()})
    def log_turn(self, turn_trace: TurnTrace) -> None:
        summary = {k: v for k, v in turn_trace.to_dict().items() if k not in ("events", "tool_call_count")}
        summary["tool_calls"] = [{"tool_name": e.tool_name, "status": e.status, "duration_ms": e.duration_ms} for e in turn_trace.tool_calls()]
        self._append(turn_trace.session_id, {"record_type": "turn_summary", "timestamp": _utc_now(), **summary})
