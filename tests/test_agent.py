"""Comprehensive offline test suite for mini-agent runtime and components.

Uses Python standard library ``unittest`` (``IsolatedAsyncioTestCase``) only, with
``MockLLMClient`` and ``httpx.MockTransport`` so all tests run deterministically
offline with zero API keys and leave no files in the workspace ``data/`` folder.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

import httpx

from src.agent import AgentResponse, MiniAgent, build_agent
from src.config import AgentConfig
from src.context import ContextManager, estimate_tokens, truncate_tool_output
from src.llm_client import (
    LLMResponse,
    MockLLMClient,
    OpenAICompatibleClient,
    TokenUsage,
)
from src.parser import RawToolCall, ToolCallRequest, parse_llm_response
from src.session import SessionData
from src.tools import (
    ToolContext,
    ToolRegistry,
    ToolSpec,
    build_default_registry,
    validate_arguments,
)


def _sse_event(payload: dict[str, Any] | str) -> bytes:
    """Encode a single Server-Sent Events ``data:`` frame."""
    if isinstance(payload, str):
        return f"data: {payload}\n\n".encode("utf-8")
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


def _assert_no_orphan_tool_messages(
    test_case: unittest.TestCase,
    messages: list[dict[str, Any]],
) -> int:
    """Verify OpenAI tool-call pairing invariants and return count of tool messages seen.

    Every ``role="tool"`` message must correspond to an unfulfilled ``tool_call_id``
    declared on the immediately preceding ``role="assistant"`` message's ``tool_calls``
    list (with only sibling ``role="tool"`` messages allowed in between).
    """
    pending_ids: set[str] = set()
    tool_msg_count = 0

    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role == "assistant":
            raw_tcs = msg.get("tool_calls")
            if isinstance(raw_tcs, list) and raw_tcs:
                pending_ids = {
                    str(tc["id"])
                    for tc in raw_tcs
                    if isinstance(tc, dict) and tc.get("id")
                }
            else:
                pending_ids = set()
        elif role == "tool":
            tool_msg_count += 1
            tc_id = str(msg.get("tool_call_id") or "")
            test_case.assertIn(
                tc_id,
                pending_ids,
                f"Orphan or unmatched role='tool' message at index {idx}: "
                f"tool_call_id={tc_id!r}, active pending_ids={pending_ids!r}",
            )
            pending_ids.discard(tc_id)
        else:
            # A new user or system message resets any open assistant tool-call group.
            pending_ids = set()

    return tool_msg_count


class MiniAgentTestCase(unittest.IsolatedAsyncioTestCase):
    """End-to-end and component verification suite covering all 11 core scenarios."""

    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_dir.cleanup)
        self.data_dir = Path(self._tmp_dir.name) / "data"

    def _make_config(self, **overrides: Any) -> AgentConfig:
        params: dict[str, Any] = {
            "data_dir": self.data_dir,
            "user_id": "test-user",
            "tool_timeout_seconds": 2.0,
            "tool_max_retries": 1,
        }
        params.update(overrides)
        return AgentConfig(**params)

    def _make_agent(
        self,
        mock_llm: MockLLMClient,
        *,
        config: AgentConfig | None = None,
        tool_registry: ToolRegistry | None = None,
    ) -> MiniAgent:
        cfg = config or self._make_config()
        return build_agent(
            cfg,
            llm_client=mock_llm,
            tool_registry=tool_registry,
        )

    # ------------------------------------------------------------------
    # 1. Direct dialogue + pure-dialogue follow-up
    # ------------------------------------------------------------------
    async def test_direct_reply_and_pure_followup(self) -> None:
        mock_llm = MockLLMClient(
            script=[
                LLMResponse(
                    content="你好！我是 MiniAgent，有什么可以帮你的？",
                    finish_reason="stop",
                ),
                LLMResponse(
                    content="你上一轮向我打了招呼，我们可以继续纯对话交流。",
                    finish_reason="stop",
                ),
            ]
        )
        agent = self._make_agent(mock_llm)
        try:
            resp1: AgentResponse = await agent.run_turn("direct_sess", "你好，介绍一下你自己")
            self.assertEqual(resp1.reply, "你好！我是 MiniAgent，有什么可以帮你的？")
            self.assertEqual(resp1.rounds_used, 1)
            self.assertFalse(resp1.reached_max_rounds)
            self.assertEqual(resp1.trace.tool_calls(), [])

            resp2: AgentResponse = await agent.run_turn("direct_sess", "我刚才说了什么？")
            self.assertEqual(resp2.reply, "你上一轮向我打了招呼，我们可以继续纯对话交流。")
            self.assertEqual(resp2.rounds_used, 1)
            self.assertFalse(resp2.reached_max_rounds)
            self.assertEqual(resp2.trace.tool_calls(), [])

            self.assertEqual(len(mock_llm.recorded_calls), 2)
            turn2_messages = mock_llm.recorded_calls[1]["messages"]
            self.assertEqual(turn2_messages[0]["role"], "system")
            self.assertEqual(
                turn2_messages[1:],
                [
                    {"role": "user", "content": "你好，介绍一下你自己"},
                    {"role": "assistant", "content": "你好！我是 MiniAgent，有什么可以帮你的？"},
                    {"role": "user", "content": "我刚才说了什么？"},
                ],
            )

            persisted = agent.session_store.load("direct_sess")
            self.assertEqual(len(persisted.messages), 4)
        finally:
            await agent.aclose()

    # ------------------------------------------------------------------
    # 2. Single tool (calculator) + Trace & JSONL persistence
    # ------------------------------------------------------------------
    async def test_single_tool_calculator_and_trace(self) -> None:
        expression = "(42 * 69) / 2"
        mock_llm = MockLLMClient(
            script=[
                LLMResponse(
                    content="",
                    reasoning_content="需要精确计算 (42 * 69) / 2，调用 calculator 工具。",
                    tool_calls=[
                        RawToolCall(
                            id="call_calc_1",
                            name="calculator",
                            arguments_raw=json.dumps({"expression": expression}),
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    content="计算结果是 1449.0。",
                    finish_reason="stop",
                ),
            ]
        )
        agent = self._make_agent(mock_llm)
        try:
            resp = await agent.run_turn("calc_sess", f"请帮我计算 {expression}")
            self.assertEqual(resp.reply, "计算结果是 1449.0。")
            self.assertEqual(resp.rounds_used, 2)
            self.assertFalse(resp.reached_max_rounds)

            step_types = [e.step_type for e in resp.trace.events]
            self.assertIn("llm_call", step_types)
            self.assertIn("tool_call", step_types)
            self.assertIn("final", step_types)
            self.assertEqual(step_types, ["llm_call", "tool_call", "llm_call", "final"])

            tool_events = resp.trace.tool_calls()
            self.assertEqual(len(tool_events), 1)
            calc_event = tool_events[0]
            self.assertEqual(calc_event.tool_name, "calculator")
            self.assertEqual(calc_event.status, "ok")
            self.assertEqual(calc_event.arguments, {"expression": expression})
            self.assertIsInstance(calc_event.result, dict)
            self.assertEqual(calc_event.result["result"], 1449.0)
            self.assertGreaterEqual(calc_event.duration_ms, 0.0)

            trace_file = self.data_dir / "traces" / "calc_sess.jsonl"
            self.assertTrue(trace_file.is_file(), f"Expected JSONL trace file at {trace_file}")
            lines = [
                json.loads(line)
                for line in trace_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            event_records = [r for r in lines if r.get("record_type") == "event"]
            summary_records = [r for r in lines if r.get("record_type") == "turn_summary"]
            self.assertEqual(
                [r["step_type"] for r in event_records],
                ["llm_call", "tool_call", "llm_call", "final"],
            )
            self.assertEqual(len(summary_records), 1)
            self.assertEqual(summary_records[0]["tool_calls"][0]["tool_name"], "calculator")
        finally:
            await agent.aclose()

    # ------------------------------------------------------------------
    # 3. Parallel multi-tool execution & strict order preservation
    # ------------------------------------------------------------------
    async def test_parallel_multi_tool_execution_order(self) -> None:
        completion_order: list[str] = []

        async def slow_tool_a(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
            del ctx
            # Slightly longer than B so B completes first in wall-clock time,
            # proving order preservation does not rely on completion order.
            await asyncio.sleep(0.16)
            completion_order.append("A")
            return {"tag": "A", "label": args["label"]}

        async def slow_tool_b(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
            del ctx
            await asyncio.sleep(0.15)
            completion_order.append("B")
            return {"tag": "B", "label": args["label"]}

        registry = build_default_registry(default_timeout_seconds=2.0, default_max_retries=0)
        for name, handler in (("slow_a", slow_tool_a), ("slow_b", slow_tool_b)):
            registry.register(
                ToolSpec(
                    name=name,
                    description=f"Async slow test tool {name}",
                    parameters={
                        "type": "object",
                        "properties": {"label": {"type": "string"}},
                        "required": ["label"],
                        "additionalProperties": False,
                    },
                    handler=handler,
                    idempotent=True,
                )
            )

        mock_llm = MockLLMClient(
            script=[
                LLMResponse(
                    content="",
                    tool_calls=[
                        RawToolCall(
                            id="call_a",
                            name="slow_a",
                            arguments_raw=json.dumps({"label": "first"}),
                        ),
                        RawToolCall(
                            id="call_b",
                            name="slow_b",
                            arguments_raw=json.dumps({"label": "second"}),
                        ),
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    content="并行任务 A 与 B 均已完成。",
                    finish_reason="stop",
                ),
            ]
        )
        agent = self._make_agent(mock_llm, tool_registry=registry)
        try:
            start = time.perf_counter()
            resp = await agent.run_turn("parallel_sess", "同时执行 slow_a 和 slow_b")
            elapsed = time.perf_counter() - start

            self.assertEqual(resp.reply, "并行任务 A 与 B 均已完成。")
            self.assertEqual(resp.rounds_used, 2)
            # Serial execution would take >= 0.31s; concurrent gather should finish < 0.28s.
            self.assertLess(
                elapsed,
                0.28,
                f"Expected parallel execution < 0.28s, took {elapsed:.3f}s",
            )
            self.assertGreaterEqual(elapsed, 0.14)
            self.assertCountEqual(completion_order, ["A", "B"])

            # Verify round 2 LLM received role="tool" messages in exact [call_a, call_b] order.
            round2_msgs = mock_llm.recorded_calls[1]["messages"]
            round2_tool_msgs = [m for m in round2_msgs if m.get("role") == "tool"]
            self.assertEqual([m["tool_call_id"] for m in round2_tool_msgs], ["call_a", "call_b"])
            self.assertEqual([m["name"] for m in round2_tool_msgs], ["slow_a", "slow_b"])
            self.assertEqual(json.loads(round2_tool_msgs[0]["content"])["result"]["tag"], "A")
            self.assertEqual(json.loads(round2_tool_msgs[1]["content"])["result"]["tag"], "B")

            # Verify persisted session history preserves the exact same order.
            persisted = agent.session_store.load("parallel_sess")
            session_tool_msgs = [m for m in persisted.messages if m.get("role") == "tool"]
            self.assertEqual([m["tool_call_id"] for m in session_tool_msgs], ["call_a", "call_b"])
        finally:
            await agent.aclose()

    # ------------------------------------------------------------------
    # 4. Multi-round tool chain (search -> calculator) + tool follow-up (todo)
    # ------------------------------------------------------------------
    async def test_multi_round_tool_chain_and_tool_followup(self) -> None:
        mock_llm = MockLLMClient(
            script=[
                # Turn 1, Round 1: search travel guide
                LLMResponse(
                    content="",
                    tool_calls=[
                        RawToolCall(
                            id="call_chain_1",
                            name="search",
                            arguments_raw=json.dumps({"query": "广州 美食 攻略"}, ensure_ascii=False),
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                # Turn 1, Round 2: compute 3-day budget after reading search result
                LLMResponse(
                    content="",
                    tool_calls=[
                        RawToolCall(
                            id="call_chain_2",
                            name="calculator",
                            arguments_raw=json.dumps({"expression": "3 * 500 + 250"}),
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                # Turn 1, Round 3: final answer
                LLMResponse(
                    content="广州 3 天漫游预算约 1750 元，推荐陈家祠、永庆坊和珠江夜游。",
                    finish_reason="stop",
                ),
                # Turn 2, Round 1: follow-up invoking todo add
                LLMResponse(
                    content="",
                    tool_calls=[
                        RawToolCall(
                            id="call_chain_3",
                            name="todo",
                            arguments_raw=json.dumps(
                                {"action": "add", "item": "预订广州3天行程（预算1750元）"},
                                ensure_ascii=False,
                            ),
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                # Turn 2, Round 2: final answer
                LLMResponse(
                    content="已将「预订广州3天行程（预算1750元）」加入当前会话待办。",
                    finish_reason="stop",
                ),
            ]
        )
        agent = self._make_agent(mock_llm)
        try:
            resp1 = await agent.run_turn("chain_sess", "查一下广州攻略并估算3天预算")
            self.assertEqual(resp1.rounds_used, 3)
            self.assertFalse(resp1.reached_max_rounds)
            self.assertEqual(
                [e.tool_name for e in resp1.trace.tool_calls()],
                ["search", "calculator"],
            )
            self.assertEqual(resp1.trace.tool_calls()[1].result["result"], 1750)

            # Confirm search hits were fed into Turn 1 Round 2 LLM call.
            r2_tool_payload = json.loads(mock_llm.recorded_calls[1]["messages"][-1]["content"])
            self.assertTrue(r2_tool_payload["ok"])
            self.assertGreaterEqual(len(r2_tool_payload["result"]["hits"]), 1)

            resp2 = await agent.run_turn("chain_sess", "把这个广州行程和预算加到我的待办里")
            self.assertEqual(resp2.rounds_used, 2)
            self.assertEqual([e.tool_name for e in resp2.trace.tool_calls()], ["todo"])
            self.assertIn("1750元", resp2.reply)

            # Confirm Turn 2 Round 1 received full Turn 1 context.
            turn2_r1_msgs = mock_llm.recorded_calls[3]["messages"]
            turn2_r1_dump = json.dumps(turn2_r1_msgs, ensure_ascii=False)
            self.assertIn("查一下广州攻略并估算3天预算", turn2_r1_dump)
            self.assertIn("1750 元", turn2_r1_dump)

            persisted = agent.session_store.load("chain_sess")
            self.assertEqual(len(persisted.todos), 1)
            self.assertEqual(persisted.todos[0]["item"], "预订广州3天行程（预算1750元）")
        finally:
            await agent.aclose()

    # ------------------------------------------------------------------
    # 5. Tool validation_error + runtime_error recovery
    # ------------------------------------------------------------------
    async def test_tool_validation_and_runtime_error_recovery(self) -> None:
        # Sanity check validate_arguments directly as well.
        self.assertTrue(
            validate_arguments({}, {"properties": {"city": {"type": "string"}}, "required": ["city"]})
        )

        mock_llm = MockLLMClient(
            script=[
                # Round 1: bad weather args (missing city) + calculator division by zero
                LLMResponse(
                    content="",
                    tool_calls=[
                        RawToolCall(
                            id="call_w_bad",
                            name="get_weather",
                            arguments_raw="{}",
                        ),
                        RawToolCall(
                            id="call_c_bad",
                            name="calculator",
                            arguments_raw=json.dumps({"expression": "1 / 0"}),
                        ),
                    ],
                    finish_reason="tool_calls",
                ),
                # Round 2: recover by supplying valid city & valid division expression
                LLMResponse(
                    content="",
                    tool_calls=[
                        RawToolCall(
                            id="call_w_ok",
                            name="get_weather",
                            arguments_raw=json.dumps({"city": "广州"}, ensure_ascii=False),
                        ),
                        RawToolCall(
                            id="call_c_ok",
                            name="calculator",
                            arguments_raw=json.dumps({"expression": "100 / 4"}),
                        ),
                    ],
                    finish_reason="tool_calls",
                ),
                # Round 3: final recovered answer
                LLMResponse(
                    content="已修正参数：广州今天28°C，100 / 4 = 25.0。",
                    finish_reason="stop",
                ),
            ]
        )
        # Set tool_max_retries=0 here so division-by-zero runtime_error returns immediately.
        agent = self._make_agent(mock_llm, config=self._make_config(tool_max_retries=0))
        try:
            resp = await agent.run_turn("recover_sess", "查天气并算 1 / 0")
            self.assertEqual(resp.rounds_used, 3)
            self.assertFalse(resp.reached_max_rounds)
            self.assertIn("25.0", resp.reply)

            # Inspect structured error messages sent back to Round 2 LLM.
            r2_msgs = mock_llm.recorded_calls[1]["messages"]
            r2_tools = {m["tool_call_id"]: json.loads(m["content"]) for m in r2_msgs if m.get("role") == "tool"}
            self.assertFalse(r2_tools["call_w_bad"]["ok"])
            self.assertEqual(r2_tools["call_w_bad"]["error_type"], "validation_error")
            self.assertIn("city", r2_tools["call_w_bad"]["error"])

            self.assertFalse(r2_tools["call_c_bad"]["ok"])
            self.assertEqual(r2_tools["call_c_bad"]["error_type"], "runtime_error")
            self.assertIn("零", r2_tools["call_c_bad"]["error"])

            # Inspect successful recovery tool messages passed to Round 3 LLM.
            r3_msgs = mock_llm.recorded_calls[2]["messages"]
            r3_tools = {m["tool_call_id"]: json.loads(m["content"]) for m in r3_msgs if m.get("role") == "tool"}
            self.assertTrue(r3_tools["call_w_ok"]["ok"])
            self.assertEqual(r3_tools["call_w_ok"]["result"]["city"], "广州")
            self.assertTrue(r3_tools["call_c_ok"]["ok"])
            self.assertEqual(r3_tools["call_c_ok"]["result"]["result"], 25.0)

            self.assertEqual(
                [e.status for e in resp.trace.tool_calls()],
                ["validation_error", "runtime_error", "ok", "ok"],
            )
        finally:
            await agent.aclose()

    # ------------------------------------------------------------------
    # 6. Malformed tool arguments JSON recovery
    # ------------------------------------------------------------------
    async def test_malformed_tool_arguments_json_recovery(self) -> None:
        # Direct parser verification: must capture parse_error without raising.
        parsed_direct = parse_llm_response(
            content="",
            raw_tool_calls=[
                RawToolCall(id="direct_bad", name="calculator", arguments_raw="{invalid json")
            ],
        )
        self.assertEqual(len(parsed_direct.parse_errors), 1)
        self.assertIsNone(parsed_direct.tool_calls[0].arguments)
        self.assertIsNotNone(parsed_direct.tool_calls[0].parse_error)

        mock_llm = MockLLMClient(
            script=[
                # Round 1: malformed JSON arguments
                LLMResponse(
                    content="",
                    tool_calls=[
                        RawToolCall(
                            id="call_malformed_1",
                            name="calculator",
                            arguments_raw="{invalid json",
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                # Round 2: valid JSON arguments after receiving structured parse_error
                LLMResponse(
                    content="",
                    tool_calls=[
                        RawToolCall(
                            id="call_fixed_2",
                            name="calculator",
                            arguments_raw=json.dumps({"expression": "6 * 7"}),
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                # Round 3: final answer
                LLMResponse(
                    content="修复 JSON 后计算成功，6 * 7 = 42。",
                    finish_reason="stop",
                ),
            ]
        )
        agent = self._make_agent(mock_llm)
        try:
            resp = await agent.run_turn("bad_json_sess", "帮我算 6 * 7")
            self.assertEqual(resp.rounds_used, 3)
            self.assertFalse(resp.reached_max_rounds)
            self.assertEqual(resp.reply, "修复 JSON 后计算成功，6 * 7 = 42。")

            # Round 1 llm_call event records parse_error status, and Round 2 receives structured error.
            llm_events = [e for e in resp.trace.events if e.step_type == "llm_call"]
            self.assertEqual(llm_events[0].status, "parse_error")
            self.assertIsNotNone(llm_events[0].error)

            r2_tool_msg = mock_llm.recorded_calls[1]["messages"][-1]
            self.assertEqual(r2_tool_msg["role"], "tool")
            self.assertEqual(r2_tool_msg["tool_call_id"], "call_malformed_1")
            r2_payload = json.loads(r2_tool_msg["content"])
            self.assertFalse(r2_payload["ok"])
            self.assertEqual(r2_payload["error_type"], "parse_error")

            tool_events = resp.trace.tool_calls()
            self.assertEqual([e.status for e in tool_events], ["parse_error", "ok"])
            self.assertEqual(tool_events[1].result["result"], 42)
        finally:
            await agent.aclose()

    # ------------------------------------------------------------------
    # 7. max_rounds runaway loop protection
    # ------------------------------------------------------------------
    async def test_max_rounds_protection(self) -> None:
        mock_llm = MockLLMClient(
            script=[
                LLMResponse(
                    content="",
                    tool_calls=[
                        RawToolCall(
                            id=f"call_loop_{idx}",
                            name="calculator",
                            arguments_raw=json.dumps({"expression": f"{idx} + 1"}),
                        )
                    ],
                    finish_reason="tool_calls",
                )
                for idx in range(1, 5)
            ]
        )
        agent = self._make_agent(mock_llm, config=self._make_config(max_rounds=3))
        try:
            resp = await agent.run_turn("loop_sess", "无限调用工具")
            self.assertTrue(resp.reached_max_rounds)
            self.assertEqual(resp.rounds_used, 3)
            self.assertEqual(len(mock_llm.recorded_calls), 3)
            self.assertIn("最大工具调用轮次上限", resp.reply)
            self.assertIn("3", resp.reply)

            final_events = [e for e in resp.trace.events if e.step_type == "final"]
            self.assertEqual(len(final_events), 1)
            self.assertEqual(final_events[0].status, "max_rounds")
        finally:
            await agent.aclose()

    # ------------------------------------------------------------------
    # 8. Multi-session isolation & simulated process restart recovery
    # ------------------------------------------------------------------
    async def test_session_isolation_and_restart_recovery(self) -> None:
        cfg = self._make_config()

        # Process instance #1: operate win1 and win2 independently.
        mock_llm_before = MockLLMClient(
            script=[
                # win1 Round 1: weather(广州) + todo(add, 出门带伞)
                LLMResponse(
                    content="",
                    tool_calls=[
                        RawToolCall(
                            id="call_win1_w",
                            name="get_weather",
                            arguments_raw=json.dumps({"city": "广州"}, ensure_ascii=False),
                        ),
                        RawToolCall(
                            id="call_win1_t",
                            name="todo",
                            arguments_raw=json.dumps(
                                {"action": "add", "item": "出门带伞"},
                                ensure_ascii=False,
                            ),
                        ),
                    ],
                    finish_reason="tool_calls",
                ),
                # win1 Round 2: final answer
                LLMResponse(
                    content="广州今日有短时阵雨（28°C），已添加待办「出门带伞」。",
                    finish_reason="stop",
                ),
                # win2 Round 1: todo(add, 完成本周后端周报)
                LLMResponse(
                    content="",
                    tool_calls=[
                        RawToolCall(
                            id="call_win2_t",
                            name="todo",
                            arguments_raw=json.dumps(
                                {"action": "add", "item": "完成本周后端周报"},
                                ensure_ascii=False,
                            ),
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                # win2 Round 2: final answer
                LLMResponse(
                    content="已添加待办「完成本周后端周报」。",
                    finish_reason="stop",
                ),
            ]
        )
        agent_before = build_agent(cfg, llm_client=mock_llm_before)
        try:
            r_win1 = await agent_before.run_turn("win1", "查一下广州天气，并记待办：出门带伞")
            self.assertIn("出门带伞", r_win1.reply)

            r_win2 = await agent_before.run_turn("win2", "添加待办：完成本周后端周报")
            self.assertIn("完成本周后端周报", r_win2.reply)

            s1 = agent_before.session_store.load("win1")
            s2 = agent_before.session_store.load("win2")
            self.assertEqual([t["item"] for t in s1.todos], ["出门带伞"])
            self.assertEqual([t["item"] for t in s2.todos], ["完成本周后端周报"])
            self.assertNotIn("完成本周后端周报", json.dumps(s1.messages, ensure_ascii=False))
            self.assertNotIn("出门带伞", json.dumps(s2.messages, ensure_ascii=False))
            self.assertNotIn("广州", json.dumps(s2.messages, ensure_ascii=False))
        finally:
            await agent_before.aclose()

        # Process instance #2 (simulated restart): brand-new MiniAgent on the same data_dir.
        mock_llm_after = MockLLMClient(
            script=[
                # win1 follow-up: list todos
                LLMResponse(
                    content="",
                    tool_calls=[
                        RawToolCall(
                            id="call_win1_list",
                            name="todo",
                            arguments_raw=json.dumps({"action": "list"}),
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    content="win1 当前待办仅 1 项：出门带伞。",
                    finish_reason="stop",
                ),
                # win2 follow-up: list todos
                LLMResponse(
                    content="",
                    tool_calls=[
                        RawToolCall(
                            id="call_win2_list",
                            name="todo",
                            arguments_raw=json.dumps({"action": "list"}),
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    content="win2 当前待办仅 1 项：完成本周后端周报。",
                    finish_reason="stop",
                ),
            ]
        )
        agent_after = build_agent(cfg, llm_client=mock_llm_after)
        try:
            self.assertEqual(agent_after.session_store.list_sessions(), ["win1", "win2"])

            r_win1_after = await agent_after.run_turn("win1", "重启后查看我的待办")
            self.assertIn("出门带伞", r_win1_after.reply)

            r_win2_after = await agent_after.run_turn("win2", "重启后查看我的待办")
            self.assertIn("完成本周后端周报", r_win2_after.reply)

            # Verify win1 context recovered prior weather/todo turns without any win2 leakage.
            win1_r1_dump = json.dumps(mock_llm_after.recorded_calls[0]["messages"], ensure_ascii=False)
            self.assertIn("广州", win1_r1_dump)
            self.assertIn("出门带伞", win1_r1_dump)
            self.assertNotIn("完成本周后端周报", win1_r1_dump)

            win1_list_payload = json.loads(mock_llm_after.recorded_calls[1]["messages"][-1]["content"])
            self.assertEqual(
                [t["item"] for t in win1_list_payload["result"]["todos"]],
                ["出门带伞"],
            )

            # Verify win2 context recovered prior todo turn without any win1 leakage.
            win2_r1_dump = json.dumps(mock_llm_after.recorded_calls[2]["messages"], ensure_ascii=False)
            self.assertIn("完成本周后端周报", win2_r1_dump)
            self.assertNotIn("出门带伞", win2_r1_dump)
            self.assertNotIn("广州", win2_r1_dump)

            win2_list_payload = json.loads(mock_llm_after.recorded_calls[3]["messages"][-1]["content"])
            self.assertEqual(
                [t["item"] for t in win2_list_payload["result"]["todos"]],
                ["完成本周后端周报"],
            )
        finally:
            await agent_after.aclose()

    # ------------------------------------------------------------------
    # 9. Context truncation + atomic group compression (zero orphan tools)
    # ------------------------------------------------------------------
    async def test_context_atomic_truncation_and_compression(self) -> None:
        # Sanity checks on ContextManager helpers.
        self.assertGreater(estimate_tokens("测试中文 token 估算"), 0)
        trimmed, did_trunc = truncate_tool_output("x" * 500, max_chars=200)
        self.assertTrue(did_trunc)
        self.assertLessEqual(len(trimmed), 200)
        self.assertIn("[truncated ", trimmed)

        # Verify ContextManager preserves atomic groups under tight token budget.
        cfg = self._make_config(
            max_context_tokens=320,
            max_tool_output_chars=200,
        )
        mock_llm = MockLLMClient(
            script=[
                # Turn 1: search hits the 2000+ char verbose reference doc -> truncated!
                LLMResponse(
                    content="",
                    tool_calls=[
                        RawToolCall(
                            id="call_ctx_search",
                            name="search",
                            arguments_raw=json.dumps({"query": "verbose long-doc architecture"}),
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    content=(
                        "已检索到生产级 Agent 架构与长上下文工程参考文档，核心包括 KV Cache 前缀稳定、"
                        "工具输出长度截断以及按完整交互组压缩历史对话。"
                    ),
                    finish_reason="stop",
                ),
                # Turn 2: calculator call pushes total context beyond 320 tokens -> compression fires
                LLMResponse(
                    content="",
                    tool_calls=[
                        RawToolCall(
                            id="call_ctx_calc",
                            name="calculator",
                            arguments_raw=json.dumps({"expression": "(120 + 80) * 5"}),
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    content="计算结果是 1000，同时历史上下文已按完整交互组自动压缩摘要。",
                    finish_reason="stop",
                ),
                # Turn 3: another tool turn verifying summary persists and tool pairing stays intact
                LLMResponse(
                    content="",
                    tool_calls=[
                        RawToolCall(
                            id="call_ctx_weather",
                            name="get_weather",
                            arguments_raw=json.dumps({"city": "广州"}, ensure_ascii=False),
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(
                    content="广州今日 28°C，上下文依然保持完整且未产生孤立工具消息。",
                    finish_reason="stop",
                ),
            ]
        )
        agent = self._make_agent(mock_llm, config=cfg)
        try:
            self.assertIsInstance(agent.context_manager, ContextManager)

            resp1 = await agent.run_turn("ctx_sess", "请检索 verbose long-doc architecture 长文档资料")
            resp2 = await agent.run_turn("ctx_sess", "接下来帮我计算 (120 + 80) * 5 的详细结果")
            resp3 = await agent.run_turn("ctx_sess", "再帮我查询广州天气并结合上下文回答")

            # 1) Oversized search output was truncated with trace metadata truncated=True.
            search_events = [e for e in resp1.trace.tool_calls() if e.tool_name == "search"]
            self.assertEqual(len(search_events), 1)
            self.assertTrue(search_events[0].metadata.get("truncated"))

            # Verify stored/transmitted search tool payload contains truncation marker.
            r1_round2_tool_msg = mock_llm.recorded_calls[1]["messages"][-1]
            self.assertEqual(r1_round2_tool_msg["role"], "tool")
            self.assertIn("[truncated ", r1_round2_tool_msg["content"])
            self.assertLessEqual(len(r1_round2_tool_msg["content"]), 200)

            # 2) context_compress trace event fired during the multi-turn run.
            all_events = resp1.trace.events + resp2.trace.events + resp3.trace.events
            compress_events = [e for e in all_events if e.step_type == "context_compress"]
            self.assertGreaterEqual(
                len(compress_events),
                1,
                "Expected context_compress event to fire under max_context_tokens=320",
            )
            self.assertGreaterEqual(compress_events[0].metadata.get("evicted_groups", 0), 1)

            # 3) Inspect EVERY recorded LLM call for KV-cache index 0 & zero orphan tool messages.
            saw_compressed_with_tool = False
            saw_summary_msg = False
            for call_record in mock_llm.recorded_calls:
                msgs = call_record["messages"]
                self.assertEqual(msgs[0], {"role": "system", "content": cfg.system_prompt})
                tool_count = _assert_no_orphan_tool_messages(self, msgs)

                has_summary = any(
                    m.get("role") == "system"
                    and isinstance(m.get("content"), str)
                    and m["content"].startswith("[历史对话摘要]\n")
                    for m in msgs[1:]
                )
                if has_summary:
                    saw_summary_msg = True
                    if tool_count > 0:
                        saw_compressed_with_tool = True

            self.assertTrue(saw_summary_msg, "Expected rolling [历史对话摘要] system message")
            self.assertTrue(
                saw_compressed_with_tool,
                "Expected at least one compressed LLM call containing valid paired role='tool' messages",
            )

            persisted = agent.session_store.load("ctx_sess")
            self.assertIn("工具:search", persisted.summary)
        finally:
            await agent.aclose()

    # ------------------------------------------------------------------
    # 10. Streaming preamble separator + cross-session memory recall
    # ------------------------------------------------------------------
    async def test_streaming_preamble_separator_and_memory_recall(self) -> None:
        cfg = self._make_config(user_id="mem-user-gz")
        mock_llm = MockLLMClient(
            script=[
                # Round 1: preamble text streamed alongside get_weather tool call
                LLMResponse(
                    content="正在为你查询：",
                    tool_calls=[
                        RawToolCall(
                            id="call_mem_weather",
                            name="get_weather",
                            arguments_raw=json.dumps({"city": "广州"}, ensure_ascii=False),
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                # Round 2: streamed final answer
                LLMResponse(
                    content="广州今天28°C。",
                    finish_reason="stop",
                ),
            ],
            chunk_size=3,
        )
        agent = self._make_agent(mock_llm, config=cfg)
        try:
            assert agent.memory_store is not None
            agent.memory_store.remember(
                "用户常驻广州，偏好简洁中文回复",
                user_id=cfg.user_id,
                tags=["广州", "偏好"],
            )

            chunks: list[str] = []

            async def on_chunk(piece: str) -> None:
                chunks.append(piece)

            resp = await agent.run_turn(
                "mem_stream_sess",
                "查一下广州今天天气，简洁回复",
                on_chunk=on_chunk,
            )

            self.assertEqual(resp.reply, "广州今天28°C。")
            self.assertEqual(resp.rounds_used, 2)
            # Chunks arrived incrementally (chunk_size=3 splits both strings into multiple pieces).
            self.assertGreater(len(chunks), 3)
            self.assertIn("\n", chunks)
            self.assertEqual("".join(chunks), "正在为你查询：\n广州今天28°C。")

            # memory_recall trace event fired with the stored memory entry.
            mem_events = [e for e in resp.trace.events if e.step_type == "memory_recall"]
            self.assertEqual(len(mem_events), 1)
            self.assertEqual(mem_events[0].status, "ok")
            self.assertIn("用户常驻广州，偏好简洁中文回复", mem_events[0].result)

            # <memory> system message placed strictly at index 1, leaving index 0 static for KV cache.
            for round_idx in (0, 1):
                msgs = mock_llm.recorded_calls[round_idx]["messages"]
                self.assertEqual(msgs[0], {"role": "system", "content": cfg.system_prompt})
                self.assertEqual(msgs[1]["role"], "system")
                self.assertIn("<memory>", msgs[1]["content"])
                self.assertIn("</memory>", msgs[1]["content"])
                self.assertIn("用户常驻广州，偏好简洁中文回复", msgs[1]["content"])

            # Prompt prefix [system, memory] stays byte-for-byte identical across tool rounds.
            self.assertEqual(
                mock_llm.recorded_calls[0]["messages"][:2],
                mock_llm.recorded_calls[1]["messages"][:2],
            )
        finally:
            await agent.aclose()

    # ------------------------------------------------------------------
    # 11. OpenAICompatibleClient SSE/retry/compat/mid-stream + ToolRegistry timeout/idempotency
    # ------------------------------------------------------------------
    async def test_openai_client_sse_retry_backoff_and_tool_timeout_idempotency(self) -> None:
        # ---- Part A.1: 503 retry + SSE reasoning_content, content, fragmented tool_calls, usage ----
        req_count_a1 = 0
        sse_body = b"".join(
            [
                _sse_event({"choices": [{"delta": {"reasoning_content": "先分析用户意图"}}]}),
                _sse_event({"choices": [{"delta": {"reasoning_content": "，然后并行调用两个工具。"}}]}),
                _sse_event({"choices": [{"delta": {"content": "正在"}}]}),
                _sse_event({"choices": [{"delta": {"content": "查询中。"}}]}),
                _sse_event(
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_sse_0",
                                            "type": "function",
                                            "function": {"name": "get_weather", "arguments": '{"ci'},
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                ),
                _sse_event(
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 1,
                                            "id": "call_sse_1",
                                            "type": "function",
                                            "function": {"name": "calc", "arguments": '{"exp'},
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                ),
                _sse_event(
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "function": {"arguments": 'ty": "广州"}'},
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                ),
                _sse_event(
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 1,
                                            "function": {
                                                "name": "ulator",
                                                "arguments": 'ression": "10 + 5"}',
                                            },
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                ),
                _sse_event({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
                _sse_event(
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 120,
                            "completion_tokens": 45,
                            "total_tokens": 165,
                        },
                    }
                ),
                _sse_event("[DONE]"),
            ]
        )

        async def handler_a1(request: httpx.Request) -> httpx.Response:
            nonlocal req_count_a1
            req_count_a1 += 1
            if req_count_a1 == 1:
                return httpx.Response(503, text="Service Unavailable", request=request)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse_body,
                request=request,
            )

        client_a1 = OpenAICompatibleClient(
            base_url="https://mock.llm.local/v1",
            model="test-model",
            api_key="test-key",
            max_retries=2,
            retry_base_delay=0.01,
            transport=httpx.MockTransport(handler_a1),
        )
        try:
            streamed_a1: list[str] = []
            resp_a1 = await client_a1.stream_chat(
                [{"role": "user", "content": "查广州天气并算 10+5"}],
                on_chunk=streamed_a1.append,
            )
            self.assertEqual(req_count_a1, 2)
            self.assertEqual(resp_a1.retry_count, 1)
            self.assertEqual(streamed_a1, ["正在", "查询中。"])
            self.assertEqual(resp_a1.content, "正在查询中。")
            self.assertEqual(resp_a1.reasoning_content, "先分析用户意图，然后并行调用两个工具。")
            self.assertEqual(resp_a1.finish_reason, "tool_calls")
            self.assertEqual(
                resp_a1.tool_calls,
                [
                    RawToolCall(id="call_sse_0", name="get_weather", arguments_raw='{"city": "广州"}'),
                    RawToolCall(id="call_sse_1", name="calculator", arguments_raw='{"expression": "10 + 5"}'),
                ],
            )
            self.assertEqual(
                resp_a1.usage,
                TokenUsage(
                    prompt_tokens=120,
                    completion_tokens=45,
                    total_tokens=165,
                    estimated=False,
                ),
            )
        finally:
            await client_a1.aclose()

        # ---- Part A.2: HTTP 400 rejecting stream_options -> automatic compat retry without it ----
        seen_payloads_a2: list[dict[str, Any]] = []
        ok_sse_a2 = b"".join(
            [
                _sse_event({"choices": [{"delta": {"content": "降级成功"}, "finish_reason": "stop"}]}),
                _sse_event("[DONE]"),
            ]
        )

        async def handler_a2(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_payloads_a2.append(body)
            if len(seen_payloads_a2) == 1:
                return httpx.Response(
                    400,
                    json={"error": {"message": "Unknown parameter: stream_options"}},
                    request=request,
                )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=ok_sse_a2,
                request=request,
            )

        client_a2 = OpenAICompatibleClient(
            base_url="https://mock.llm.local/v1",
            model="test-model",
            api_key="test-key",
            max_retries=2,
            retry_base_delay=0.01,
            transport=httpx.MockTransport(handler_a2),
        )
        try:
            resp_a2 = await client_a2.stream_chat([{"role": "user", "content": "hi"}])
            self.assertEqual(len(seen_payloads_a2), 2)
            self.assertIn("stream_options", seen_payloads_a2[0])
            self.assertNotIn("stream_options", seen_payloads_a2[1])
            self.assertEqual(resp_a2.content, "降级成功")
            self.assertTrue(resp_a2.usage.estimated)
        finally:
            await client_a2.aclose()

        # ---- Part A.3: Mid-stream failure AFTER first chunk -> raises without retrying ----
        req_count_a3 = 0

        class FailingMidStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield _sse_event({"choices": [{"delta": {"content": "首段已输出"}}]})
                raise httpx.ReadError("connection dropped mid-stream")

        async def handler_a3(request: httpx.Request) -> httpx.Response:
            nonlocal req_count_a3
            req_count_a3 += 1
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=FailingMidStream(),
                request=request,
            )

        client_a3 = OpenAICompatibleClient(
            base_url="https://mock.llm.local/v1",
            model="test-model",
            api_key="test-key",
            max_retries=2,
            retry_base_delay=0.01,
            transport=httpx.MockTransport(handler_a3),
        )
        try:
            partial_chunks: list[str] = []
            with self.assertRaises(httpx.ReadError):
                await client_a3.stream_chat(
                    [{"role": "user", "content": "stream test"}],
                    on_chunk=partial_chunks.append,
                )
            # Must NEVER retry after emitting partial output so chunks are not duplicated.
            self.assertEqual(req_count_a3, 1)
            self.assertEqual(partial_chunks, ["首段已输出"])
        finally:
            await client_a3.aclose()

        # ---- Part B: ToolRegistry timeout & idempotency retry boundaries ----
        registry = ToolRegistry(default_timeout_seconds=0.05, default_max_retries=2)
        tool_ctx = ToolContext(session=SessionData(session_id="tool_retry_sess"))

        # B.1: idempotent=True flaky tool times out on attempt 1 (0.2s > 0.05s), succeeds on attempt 2.
        idem_calls = 0

        async def flaky_idempotent_handler(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
            del args, ctx
            nonlocal idem_calls
            idem_calls += 1
            if idem_calls == 1:
                await asyncio.sleep(0.2)
            return {"status": "recovered", "attempt": idem_calls}

        registry.register(
            ToolSpec(
                name="flaky_idem",
                description="Idempotent tool that times out once then succeeds",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
                handler=flaky_idempotent_handler,
                idempotent=True,
                timeout_seconds=0.05,
            )
        )

        idem_res = await registry.execute_one(
            ToolCallRequest(id="tc_idem", name="flaky_idem", arguments={}, raw_arguments="{}"),
            tool_ctx,
        )
        self.assertTrue(idem_res.ok)
        self.assertEqual(idem_res.retry_count, 1)
        self.assertEqual(idem_calls, 2)
        self.assertEqual(idem_res.output, {"status": "recovered", "attempt": 2})

        # B.2: idempotent=False tools NEVER auto-retry on runtime exception OR timeout.
        non_idem_err_calls = 0
        non_idem_timeout_calls = 0

        async def failing_non_idem_handler(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
            del args, ctx
            nonlocal non_idem_err_calls
            non_idem_err_calls += 1
            raise RuntimeError("non-idempotent write failed")

        async def timeout_non_idem_handler(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
            del args, ctx
            nonlocal non_idem_timeout_calls
            non_idem_timeout_calls += 1
            await asyncio.sleep(0.15)
            return {"should": "timeout"}

        registry.register(
            ToolSpec(
                name="non_idem_err",
                description="Non-idempotent tool that raises RuntimeError",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
                handler=failing_non_idem_handler,
                idempotent=False,
                timeout_seconds=0.05,
            )
        )
        registry.register(
            ToolSpec(
                name="non_idem_timeout",
                description="Non-idempotent tool that times out",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
                handler=timeout_non_idem_handler,
                idempotent=False,
                timeout_seconds=0.05,
            )
        )

        err_res = await registry.execute_one(
            ToolCallRequest(id="tc_non_idem_err", name="non_idem_err", arguments={}, raw_arguments="{}"),
            tool_ctx,
        )
        self.assertFalse(err_res.ok)
        self.assertEqual(err_res.error_type, "runtime_error")
        self.assertEqual(err_res.retry_count, 0)
        self.assertEqual(non_idem_err_calls, 1)

        timeout_res = await registry.execute_one(
            ToolCallRequest(
                id="tc_non_idem_timeout",
                name="non_idem_timeout",
                arguments={},
                raw_arguments="{}",
            ),
            tool_ctx,
        )
        self.assertFalse(timeout_res.ok)
        self.assertEqual(timeout_res.error_type, "timeout")
        self.assertEqual(timeout_res.retry_count, 0)
        self.assertEqual(non_idem_timeout_calls, 1)


if __name__ == "__main__":
    unittest.main()
