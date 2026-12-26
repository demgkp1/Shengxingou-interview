"""Core Agent runtime loop orchestrating context, LLM, parallel tools, session, memory, and trace.

Design rationale:
- Explicit loop with max_rounds cap prevents runaway tool recursion.
- Tool validation/execution errors are fed back to the LLM as structured JSON in
  role="tool" messages instead of crashing the turn, letting the model recover.
- Intermediate assistant reasoning ("thought") is captured in trace logs rather
  than persisted into multi-turn history messages, avoiding context bloat while
  keeping execution fully auditable.
"""

from __future__ import annotations

import inspect
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import AgentConfig
from src.context import ContextManager
from src.llm_client import BaseLLMClient, ChunkCallback, MockLLMClient, OpenAICompatibleClient
from src.memory import MemoryEntry, MemoryStore
from src.parser import parse_llm_response
from src.session import SessionStore
from src.tools import ToolContext, ToolRegistry, build_default_registry
from src.trace import TraceEvent, TraceLogger, TurnTrace


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


async def _emit_chunk(on_chunk: ChunkCallback | None, chunk: str) -> None:
    if on_chunk is None or not chunk:
        return
    maybe_awaitable = on_chunk(chunk)
    if inspect.isawaitable(maybe_awaitable):
        await maybe_awaitable


@dataclass(slots=True)
class AgentResponse:
    """Result of one user interaction turn, including its full execution trace."""

    session_id: str
    reply: str
    trace: TurnTrace
    rounds_used: int
    reached_max_rounds: bool = False


class MiniAgent:
    """Minimal production-minded Agent runtime built from scratch."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        llm_client: BaseLLMClient,
        tool_registry: ToolRegistry,
        session_store: SessionStore,
        context_manager: ContextManager,
        trace_logger: TraceLogger,
        memory_store: MemoryStore | None = None,
    ) -> None:
        self.config = config
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.session_store = session_store
        self.context_manager = context_manager
        self.trace_logger = trace_logger
        self.memory_store = memory_store

    def _record(self, turn_trace: TurnTrace, event: TraceEvent) -> None:
        turn_trace.add_event(event)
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
        """Execute a complete multi-round agent turn for the given session."""
        turn_start = time.perf_counter()
        trace_id = uuid.uuid4().hex[:12]
        turn_trace = TurnTrace(
            trace_id=trace_id,
            session_id=session_id,
            user_message=user_message,
        )

        session = self.session_store.load(session_id)
        initial_msg_count = len(session.messages)

        # Recall cross-session memory once at turn start so the assembled prompt prefix
        # stays stable across tool rounds within the same turn (KV-cache friendly).
        recalled_memories: list[MemoryEntry] = []
        if self.memory_store is not None:
            mem_start = time.perf_counter()
            recalled_memories = self.memory_store.recall(
                user_message,
                user_id=self.config.user_id,
                limit=3,
            )
            if recalled_memories:
                self._record(
                    turn_trace,
                    TraceEvent(
                        trace_id=trace_id,
                        session_id=session_id,
                        round=0,
                        step_type="memory_recall",
                        timestamp=_utc_now_iso(),
                        duration_ms=round((time.perf_counter() - mem_start) * 1000, 2),
                        status="ok",
                        result=[entry.content for entry in recalled_memories],
                        metadata={"count": len(recalled_memories)},
                    ),
                )

        session.messages.append({"role": "user", "content": user_message})
        openai_tools = self.tool_registry.to_openai_tools()
        rounds_used = 0

        for round_idx in range(1, self.config.max_rounds + 1):
            rounds_used = round_idx
            ctx_result = self.context_manager.build_messages(
                system_prompt=self.config.system_prompt,
                session=session,
                recalled_memories=recalled_memories,
            )

            if ctx_result.compressed:
                self._record(
                    turn_trace,
                    TraceEvent(
                        trace_id=trace_id,
                        session_id=session_id,
                        round=round_idx,
                        step_type="context_compress",
                        timestamp=_utc_now_iso(),
                        status="ok",
                        metadata={
                            "evicted_groups": ctx_result.evicted_groups,
                            "estimated_tokens": ctx_result.estimated_tokens,
                            "summary_updated": ctx_result.summary_updated,
                        },
                    ),
                )

            try:
                llm_resp = await self.llm_client.stream_chat(
                    ctx_result.messages,
                    tools=openai_tools,
                    on_chunk=on_chunk,
                )
            except Exception as exc:
                self._record(
                    turn_trace,
                    TraceEvent(
                        trace_id=trace_id,
                        session_id=session_id,
                        round=round_idx,
                        step_type="error",
                        timestamp=_utc_now_iso(),
                        status="exception",
                        error=f"LLM call failed: {exc}",
                    ),
                )
                # If the failure happened before any tool round succeeded, roll back the
                # unanswered user message so the persisted session remains clean.
                if round_idx == 1 and len(session.messages) == initial_msg_count + 1:
                    session.messages.pop()
                else:
                    self.session_store.save(session)

                turn_trace.total_duration_ms = round((time.perf_counter() - turn_start) * 1000, 2)
                self.trace_logger.log_turn(turn_trace)
                return AgentResponse(
                    session_id=session_id,
                    reply=f"抱歉，调用大模型服务失败（{exc}），请稍后重试。",
                    trace=turn_trace,
                    rounds_used=rounds_used,
                    reached_max_rounds=False,
                )

            parsed = parse_llm_response(
                content=llm_resp.content,
                raw_tool_calls=llm_resp.tool_calls,
                reasoning_content=llm_resp.reasoning_content,
            )

            self._record(
                turn_trace,
                TraceEvent(
                    trace_id=trace_id,
                    session_id=session_id,
                    round=round_idx,
                    step_type="llm_call",
                    timestamp=_utc_now_iso(),
                    duration_ms=llm_resp.duration_ms,
                    status="parse_error" if parsed.parse_errors else "ok",
                    thought=parsed.thought,
                    prompt_tokens=llm_resp.usage.prompt_tokens,
                    completion_tokens=llm_resp.usage.completion_tokens,
                    total_tokens=llm_resp.usage.total_tokens,
                    token_estimated=llm_resp.usage.estimated,
                    retry_count=llm_resp.retry_count,
                    error="; ".join(parsed.parse_errors) if parsed.parse_errors else None,
                    metadata={
                        "tool_call_count": len(parsed.tool_calls),
                        "finish_reason": llm_resp.finish_reason,
                    },
                ),
            )

            if not parsed.tool_calls:
                final_reply = parsed.final_answer or llm_resp.content.strip() or "（模型未返回有效内容）"
                session.messages.append({"role": "assistant", "content": final_reply})
                self.session_store.save(session)

                turn_trace.total_duration_ms = round((time.perf_counter() - turn_start) * 1000, 2)
                self._record(
                    turn_trace,
                    TraceEvent(
                        trace_id=trace_id,
                        session_id=session_id,
                        round=round_idx,
                        step_type="final",
                        timestamp=_utc_now_iso(),
                        duration_ms=turn_trace.total_duration_ms,
                        status="ok",
                        result=final_reply[:200],
                    ),
                )
                self.trace_logger.log_turn(turn_trace)
                return AgentResponse(
                    session_id=session_id,
                    reply=final_reply,
                    trace=turn_trace,
                    rounds_used=rounds_used,
                    reached_max_rounds=False,
                )

            # If the model streamed preamble text alongside tool_calls without a trailing
            # newline, emit a newline separator so the next round's streamed reply never
            # glues directly onto the end of this round's transition sentence.
            if on_chunk is not None and llm_resp.content and not llm_resp.content.endswith("\n"):
                await _emit_chunk(on_chunk, "\n")

            # Record assistant tool_calls message; keep content=None so intermediate
            # reasoning lives in trace rather than inflating subsequent context windows.
            assistant_tool_msg: dict[str, Any] = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.raw_arguments,
                        },
                    }
                    for tc in parsed.tool_calls
                ],
            }
            session.messages.append(assistant_tool_msg)

            # Execute all independent tool calls in parallel and backfill strictly in
            # the original tool_call_id order expected by OpenAI-compatible APIs.
            tool_ctx = ToolContext(
                session=session,
                memory_store=self.memory_store,
                user_id=self.config.user_id,
            )
            results = await self.tool_registry.execute_batch(parsed.tool_calls, tool_ctx)

            for res in results:
                raw_tool_str = res.to_tool_message_content()
                trimmed_str, was_truncated = self.context_manager.prepare_tool_content(raw_tool_str)
                session.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": res.tool_call_id,
                        "name": res.tool_name,
                        "content": trimmed_str,
                    }
                )
                self._record(
                    turn_trace,
                    TraceEvent(
                        trace_id=trace_id,
                        session_id=session_id,
                        round=round_idx,
                        step_type="tool_call",
                        timestamp=_utc_now_iso(),
                        duration_ms=res.duration_ms,
                        status="ok" if res.ok else (res.error_type or "exception"),
                        tool_name=res.tool_name,
                        arguments=res.arguments,
                        result=res.output if res.ok else None,
                        error=res.error_message if not res.ok else None,
                        retry_count=res.retry_count,
                        metadata={"truncated": was_truncated},
                    ),
                )

            # Checkpoint session state after tool execution (e.g. session todos updated).
            self.session_store.save(session)

        fallback_reply = (
            f"已达到最大工具调用轮次上限（{self.config.max_rounds} 轮），为避免死循环已停止调用。"
            "请根据已有信息缩小问题范围后重试。"
        )
        session.messages.append({"role": "assistant", "content": fallback_reply})
        self.session_store.save(session)

        turn_trace.total_duration_ms = round((time.perf_counter() - turn_start) * 1000, 2)
        self._record(
            turn_trace,
            TraceEvent(
                trace_id=trace_id,
                session_id=session_id,
                round=self.config.max_rounds,
                step_type="final",
                timestamp=_utc_now_iso(),
                duration_ms=turn_trace.total_duration_ms,
                status="max_rounds",
                result=fallback_reply,
            ),
        )
        self.trace_logger.log_turn(turn_trace)
        return AgentResponse(
            session_id=session_id,
            reply=fallback_reply,
            trace=turn_trace,
            rounds_used=rounds_used,
            reached_max_rounds=True,
        )


def build_agent(
    config: AgentConfig,
    *,
    use_mock: bool = False,
    llm_client: BaseLLMClient | None = None,
    tool_registry: ToolRegistry | None = None,
) -> MiniAgent:
    """Wire together default production or mock components for MiniAgent."""
    client: BaseLLMClient
    if llm_client is not None:
        client = llm_client
    elif use_mock:
        client = MockLLMClient()
    else:
        client = OpenAICompatibleClient(
            base_url=config.llm_base_url,
            model=config.llm_model,
            api_key=config.llm_api_key,
            timeout_seconds=config.llm_timeout_seconds,
            max_retries=config.llm_max_retries,
            retry_base_delay=config.llm_retry_base_delay,
        )

    registry = tool_registry or build_default_registry(
        default_timeout_seconds=config.tool_timeout_seconds,
        default_max_retries=config.tool_max_retries,
    )
    data_dir = Path(config.data_dir)
    session_store = SessionStore(data_dir / "sessions")
    memory_store = MemoryStore(data_dir / "memory.json")
    context_manager = ContextManager(
        max_context_tokens=config.max_context_tokens,
        max_tool_output_chars=config.max_tool_output_chars,
    )
    trace_logger = TraceLogger(data_dir / "traces")

    return MiniAgent(
        config=config,
        llm_client=client,
        tool_registry=registry,
        session_store=session_store,
        context_manager=context_manager,
        trace_logger=trace_logger,
        memory_store=memory_store,
    )
