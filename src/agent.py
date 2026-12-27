"""Core Agent runtime loop: assemble context -> call LLM -> parallel tools -> backfill -> repeat."""

from __future__ import annotations

import inspect
import json
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import AgentConfig
from src.context import ContextManager
from src.llm_client import BaseLLMClient, ChunkCallback, MockLLMClient, OpenAICompatibleClient
from src.parser import parse_llm_response
from src.session import SessionStore
from src.tools import ToolContext, ToolRegistry, build_default_registry
from src.trace import TraceEvent, TraceLogger, TurnTrace


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


async def _emit(on_chunk: ChunkCallback | None, text: str) -> None:
    if on_chunk and text:
        res = on_chunk(text)
        if inspect.isawaitable(res):
            await res


class _ThoughtStreamFilter:
    """Strip <thought>...</thought> and <think>...</think> blocks from streamed chunks."""

    _TAGS: tuple[tuple[str, str], ...] = (("<thought>", "</thought>"), ("<think>", "</think>"))
    _OPEN_TAGS: tuple[str, ...] = ("<thought>", "<think>")

    def __init__(self) -> None:
        self._close_tag: str | None = None
        self._buf = ""
        self.emitted = False
        self.ends_with_newline = False

    @staticmethod
    def _partial_tag_len(lower_text: str, tags: tuple[str, ...]) -> int:
        best = 0
        for tag in tags:
            for n in range(min(len(tag) - 1, len(lower_text)), best, -1):
                if lower_text.endswith(tag[:n]):
                    best = n
                    break
        return best

    def feed(self, chunk: str) -> str:
        self._buf += chunk
        out: list[str] = []
        while self._buf:
            low = self._buf.lower()
            if self._close_tag is not None:
                end = low.find(self._close_tag)
                if end != -1:
                    self._buf = self._buf[end + len(self._close_tag) :]
                    self._close_tag = None
                    continue
                keep = self._partial_tag_len(low, (self._close_tag,))
                self._buf = self._buf[len(self._buf) - keep :] if keep else ""
                break
            matches = [(pos, o, c) for o, c in self._TAGS if (pos := low.find(o)) != -1]
            if matches:
                start, open_tag, close_tag = min(matches, key=lambda x: x[0])
                if start > 0:
                    out.append(self._buf[:start])
                self._buf = self._buf[start + len(open_tag) :]
                self._close_tag = close_tag
                continue
            keep = self._partial_tag_len(low, self._OPEN_TAGS)
            emit_end = len(self._buf) - keep
            if emit_end > 0:
                out.append(self._buf[:emit_end])
                self._buf = self._buf[emit_end:]
            break
        piece = "".join(out)
        if piece:
            self.emitted = True
            self.ends_with_newline = piece.endswith("\n")
        return piece

    def flush(self) -> str:
        if self._close_tag is not None or not self._buf:
            self._buf = ""
            return ""
        piece, self._buf = self._buf, ""
        self.emitted = True
        self.ends_with_newline = piece.endswith("\n")
        return piece


@dataclass(slots=True)
class AgentResponse:
    session_id: str
    reply: str
    trace: TurnTrace
    rounds_used: int
    reached_max_rounds: bool = False


class MiniAgent:
    """Minimal Agent runtime built from scratch with explicit loop bounds and traceability."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        llm_client: BaseLLMClient,
        tool_registry: ToolRegistry,
        session_store: SessionStore,
        context_manager: ContextManager,
        trace_logger: TraceLogger,
    ) -> None:
        self.config = config
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.session_store = session_store
        self.context_manager = context_manager
        self.trace_logger = trace_logger

    def _record(self, trace: TurnTrace, event: TraceEvent) -> None:
        trace.add_event(event)
        self.trace_logger.log_event(event)

    async def aclose(self) -> None:
        await self.llm_client.aclose()

    async def run_turn(
        self,
        session_id: str,
        user_message: str,
        *,
        on_chunk: ChunkCallback | None = None,
    ) -> AgentResponse:
        t0 = time.perf_counter()
        trace_id = uuid.uuid4().hex[:12]
        trace = TurnTrace(trace_id=trace_id, session_id=session_id, user_message=user_message)

        session = self.session_store.load(session_id)
        prev_messages = [dict(m) for m in session.messages]
        prev_summary = session.summary
        session.messages.append({"role": "user", "content": user_message})
        tools_schema = self.tool_registry.to_openai_tools()

        for round_idx in range(1, self.config.max_rounds + 1):
            ctx = self.context_manager.build_messages(
                system_prompt=self.config.system_prompt,
                session=session,
                tools=tools_schema,
            )
            if ctx.compressed:
                self._record(trace, TraceEvent(
                    trace_id=trace_id, session_id=session_id, round=round_idx,
                    step_type="context_compress", timestamp=_utc_now(),
                    metadata={"evicted_groups": ctx.evicted_groups, "estimated_tokens": ctx.estimated_tokens},
                ))

            thought_filter = _ThoughtStreamFilter()
            async def _filtered_chunk(piece: str) -> None:
                if visible := thought_filter.feed(piece):
                    await _emit(on_chunk, visible)
            stream_cb = _filtered_chunk if on_chunk else None

            try:
                llm_resp = await self.llm_client.stream_chat(ctx.messages, tools=tools_schema, on_chunk=stream_cb)
                if on_chunk and (tail := thought_filter.flush()):
                    await _emit(on_chunk, tail)
            except Exception as exc:
                self._record(trace, TraceEvent(
                    trace_id=trace_id, session_id=session_id, round=round_idx,
                    step_type="error", timestamp=_utc_now(), status="exception", error=f"LLM call failed: {exc}",
                ))
                # Roll back unanswered user message and any in-place compression if round 1 failed.
                if round_idx == 1:
                    session.messages = prev_messages
                    session.summary = prev_summary
                else:
                    self.session_store.save(session)
                trace.total_duration_ms = round((time.perf_counter() - t0) * 1000, 2)
                self.trace_logger.log_turn(trace)
                return AgentResponse(session_id, f"抱歉，调用大模型失败（{exc}），请稍后重试。", trace, round_idx)

            parsed = parse_llm_response(llm_resp.content, llm_resp.tool_calls, llm_resp.reasoning_content)
            self._record(trace, TraceEvent(
                trace_id=trace_id, session_id=session_id, round=round_idx,
                step_type="llm_call", timestamp=_utc_now(), duration_ms=llm_resp.duration_ms,
                status="parse_error" if parsed.parse_errors else "ok",
                thought=parsed.thought,
                prompt_tokens=llm_resp.usage.prompt_tokens,
                completion_tokens=llm_resp.usage.completion_tokens,
                total_tokens=llm_resp.usage.total_tokens,
                token_estimated=llm_resp.usage.estimated,
                retry_count=llm_resp.retry_count,
                error="; ".join(parsed.parse_errors) if parsed.parse_errors else None,
                metadata={"tool_call_count": len(parsed.tool_calls), "finish_reason": llm_resp.finish_reason},
            ))

            if not parsed.tool_calls:
                reply = (parsed.final_answer or "").strip() or "（模型未返回有效内容）"
                session.messages.append({"role": "assistant", "content": reply})
                self.session_store.save(session)
                trace.total_duration_ms = round((time.perf_counter() - t0) * 1000, 2)
                self._record(trace, TraceEvent(
                    trace_id=trace_id, session_id=session_id, round=round_idx,
                    step_type="final", timestamp=_utc_now(), duration_ms=trace.total_duration_ms, result=reply[:200],
                ))
                self.trace_logger.log_turn(trace)
                return AgentResponse(session_id, reply, trace, round_idx)

            # Separate streamed preamble from next round's reply so terminal output never glues.
            if on_chunk and thought_filter.emitted and not thought_filter.ends_with_newline:
                await _emit(on_chunk, "\n")

            # Keep content=None so intermediate reasoning stays in trace rather than bloating context.
            session.messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": (
                                json.dumps({"_malformed_arguments": tc.raw_arguments}, ensure_ascii=False)
                                if tc.parse_error
                                else tc.raw_arguments
                            ),
                        },
                    }
                    for tc in parsed.tool_calls
                ],
            })

            # Execute independent tools in parallel and backfill strictly in tool_call_id order.
            results = await self.tool_registry.execute_batch(parsed.tool_calls, ToolContext(session=session))
            for res in results:
                trimmed, was_truncated = self.context_manager.prepare_tool_content(res.to_tool_message_content())
                session.messages.append({
                    "role": "tool", "tool_call_id": res.tool_call_id, "name": res.tool_name, "content": trimmed,
                })
                self._record(trace, TraceEvent(
                    trace_id=trace_id, session_id=session_id, round=round_idx,
                    step_type="tool_call", timestamp=_utc_now(), duration_ms=res.duration_ms,
                    status="ok" if res.ok else (res.error_type or "exception"),
                    tool_name=res.tool_name, arguments=res.arguments,
                    result=res.output if res.ok else None, error=None if res.ok else res.error_message,
                    retry_count=res.retry_count, metadata={"truncated": was_truncated},
                ))
            self.session_store.save(session)

        fallback = f"已达到最大工具调用轮次上限（{self.config.max_rounds} 轮），已停止继续调用。"
        session.messages.append({"role": "assistant", "content": fallback})
        self.session_store.save(session)
        trace.total_duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        self._record(trace, TraceEvent(
            trace_id=trace_id, session_id=session_id, round=self.config.max_rounds,
            step_type="final", timestamp=_utc_now(), duration_ms=trace.total_duration_ms,
            status="max_rounds", result=fallback,
        ))
        self.trace_logger.log_turn(trace)
        return AgentResponse(session_id, fallback, trace, self.config.max_rounds, reached_max_rounds=True)


def build_agent(
    config: AgentConfig,
    *,
    use_mock: bool = False,
    llm_client: BaseLLMClient | None = None,
    tool_registry: ToolRegistry | None = None,
) -> MiniAgent:
    """Wire default runtime components for production or offline mock execution."""
    client: BaseLLMClient = (
        llm_client
        if llm_client is not None
        else MockLLMClient()
        if use_mock
        else OpenAICompatibleClient(
            base_url=config.llm_base_url,
            model=config.llm_model,
            api_key=config.llm_api_key,
            timeout_seconds=config.llm_timeout_seconds,
            max_retries=config.llm_max_retries,
            retry_base_delay=config.llm_retry_base_delay,
        )
    )
    data_dir = Path(config.data_dir)
    return MiniAgent(
        config=config,
        llm_client=client,
        tool_registry=tool_registry or build_default_registry(
            default_timeout_seconds=config.tool_timeout_seconds,
            default_max_retries=config.tool_max_retries,
        ),
        session_store=SessionStore(data_dir / "sessions"),
        context_manager=ContextManager(
            max_context_tokens=config.max_context_tokens,
            max_tool_output_chars=config.max_tool_output_chars,
        ),
        trace_logger=TraceLogger(data_dir / "traces"),
    )
