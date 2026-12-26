"""Comprehensive offline test suite for mini-agent covering all 11 core scenarios."""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

import httpx

from src.agent import MiniAgent, build_agent
from src.config import AgentConfig
from src.llm_client import LLMResponse, MockLLMClient, OpenAICompatibleClient, TokenUsage
from src.parser import RawToolCall, ToolCallRequest, parse_llm_response
from src.session import SessionData
from src.tools import ToolContext, ToolRegistry, ToolSpec, build_default_registry, validate_arguments


def _sse(payload: dict[str, Any] | str) -> bytes:
    data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"data: {data}\n\n".encode("utf-8")


def _tc(cid: str, name: str, args: dict[str, Any] | str) -> RawToolCall:
    raw = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return RawToolCall(id=cid, name=name, arguments_raw=raw)


def _resp(content: str = "", calls: list[RawToolCall] | None = None, *, reasoning: str | None = None) -> LLMResponse:
    return LLMResponse(content=content, tool_calls=calls or [], reasoning_content=reasoning, finish_reason="tool_calls" if calls else "stop")


class MiniAgentTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.td = self._tmp.name

    def _make_agent(self, td: str, script: list[LLMResponse], *, registry: ToolRegistry | None = None, chunk_size: int = 12, **cfg_kwargs: Any) -> tuple[MiniAgent, MockLLMClient]:
        cfg = AgentConfig(data_dir=Path(td) / "data", tool_timeout_seconds=2.0, **cfg_kwargs)
        mock = MockLLMClient(script=script, chunk_size=chunk_size)
        agent = build_agent(cfg, llm_client=mock, tool_registry=registry)
        self.addAsyncCleanup(agent.aclose)
        return agent, mock

    def _assert_no_orphan_tools(self, messages: list[dict[str, Any]]) -> int:
        pending: set[str] = set()
        count = 0
        for idx, msg in enumerate(messages):
            role = msg.get("role")
            if role == "assistant":
                tcs = msg.get("tool_calls") or []
                pending = {str(tc["id"]) for tc in tcs if isinstance(tc, dict) and tc.get("id")}
            elif role == "tool":
                count += 1
                tid = str(msg.get("tool_call_id") or "")
                self.assertIn(tid, pending, f"Orphan tool at {idx}: {tid!r}")
                pending.discard(tid)
            else:
                pending = set()
        return count

    # 1. Direct dialogue + pure-dialogue follow-up
    async def test_direct_reply_and_pure_followup(self) -> None:
        agent, mock = self._make_agent(self.td, [_resp("你好，我是 MiniAgent。"), _resp("你刚才向我打了招呼。")])
        r1 = await agent.run_turn("direct", "你好")
        r2 = await agent.run_turn("direct", "我刚才说了什么？")
        self.assertEqual((r1.reply, r1.rounds_used, r1.trace.tool_calls()), ("你好，我是 MiniAgent。", 1, []))
        self.assertEqual((r2.reply, r2.rounds_used, r2.trace.tool_calls()), ("你刚才向我打了招呼。", 1, []))
        self.assertEqual(mock.recorded_calls[1]["messages"][1:], [
            {"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好，我是 MiniAgent。"}, {"role": "user", "content": "我刚才说了什么？"},
        ])
        self.assertEqual(len(agent.session_store.load("direct").messages), 4)

    # 2. Single tool (calculator) + Trace & JSONL persistence
    async def test_single_tool_calculator_and_trace(self) -> None:
        expr = "(42 * 69) / 2"
        agent, _ = self._make_agent(self.td, [_resp(calls=[_tc("c1", "calculator", {"expression": expr})], reasoning="调用计算器"), _resp("计算结果是 1449.0。")])
        resp = await agent.run_turn("calc", f"计算 {expr}")
        self.assertEqual((resp.reply, resp.rounds_used, resp.reached_max_rounds), ("计算结果是 1449.0。", 2, False))
        self.assertEqual([e.step_type for e in resp.trace.events], ["llm_call", "tool_call", "llm_call", "final"])
        ev = resp.trace.tool_calls()[0]
        self.assertEqual((ev.tool_name, ev.status, ev.result["result"]), ("calculator", "ok", 1449.0))
        trace_file = Path(self.td) / "data" / "traces" / "calc.jsonl"
        self.assertTrue(trace_file.is_file())
        records = [json.loads(ln) for ln in trace_file.read_text("utf-8").splitlines() if ln.strip()]
        self.assertTrue(any(r.get("step_type") == "tool_call" and r.get("tool_name") == "calculator" for r in records))
        self.assertTrue(any(r.get("record_type") == "turn_summary" or r.get("step_type") == "final" for r in records))

    # 3. Parallel multi-tool execution & strict order preservation
    async def test_parallel_multi_tool_execution_order(self) -> None:
        done: list[str] = []
        def _make_slow(tag: str, delay: float):
            async def _handler(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
                await asyncio.sleep(delay)
                done.append(tag)
                return {"tag": tag, "label": args["label"]}
            return _handler
        reg = build_default_registry(default_timeout_seconds=2.0, default_max_retries=0)
        schema = {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]}
        reg.register(ToolSpec("slow_a", "slow a", schema, _make_slow("A", 0.16)))
        reg.register(ToolSpec("slow_b", "slow b", schema, _make_slow("B", 0.15)))
        agent, mock = self._make_agent(self.td, [_resp(calls=[_tc("call_a", "slow_a", {"label": "1"}), _tc("call_b", "slow_b", {"label": "2"})]), _resp("并行完成。")], registry=reg)
        t0 = time.perf_counter()
        resp = await agent.run_turn("par", "并行执行")
        elapsed = time.perf_counter() - t0
        self.assertEqual((resp.reply, resp.rounds_used), ("并行完成。", 2))
        self.assertTrue(0.14 <= elapsed < 0.28, f"Expected parallel <0.28s, got {elapsed:.3f}s")
        self.assertCountEqual(done, ["A", "B"])
        r2_tools = [m for m in mock.recorded_calls[1]["messages"] if m.get("role") == "tool"]
        self.assertEqual([m["tool_call_id"] for m in r2_tools], ["call_a", "call_b"])
        self.assertEqual([json.loads(m["content"])["result"]["tag"] for m in r2_tools], ["A", "B"])

    # 4. Multi-round tool chain (search -> calculator) + tool follow-up (todo)
    async def test_multi_round_tool_chain_and_tool_followup(self) -> None:
        agent, mock = self._make_agent(self.td, [
            _resp(calls=[_tc("c1", "search", {"query": "KV Cache"})]),
            _resp(calls=[_tc("c2", "calculator", {"expression": "3 * 500 + 250"})]),
            _resp("已查阅 KV Cache 资料，估算 3 天成本约 1750 元。"),
            _resp(calls=[_tc("c3", "todo", {"action": "add", "item": "完成 KV Cache 优化（预算1750元）"})]),
            _resp("已添加到待办。"),
        ])
        r1 = await agent.run_turn("chain", "查 KV Cache 资料并算3天成本")
        self.assertEqual((r1.rounds_used, [e.tool_name for e in r1.trace.tool_calls()]), (3, ["search", "calculator"]))
        self.assertEqual(r1.trace.tool_calls()[1].result["result"], 1750)
        self.assertGreaterEqual(len(json.loads(mock.recorded_calls[1]["messages"][-1]["content"])["result"]["hits"]), 1)
        r2 = await agent.run_turn("chain", "把这个优化计划加入待办")
        self.assertEqual((r2.rounds_used, [e.tool_name for e in r2.trace.tool_calls()]), (2, ["todo"]))
        self.assertIn("1750 元", json.dumps(mock.recorded_calls[3]["messages"], ensure_ascii=False))
        self.assertEqual(agent.session_store.load("chain").todos[0]["item"], "完成 KV Cache 优化（预算1750元）")

    # 5. Tool validation_error + runtime_error recovery
    async def test_tool_validation_and_runtime_error_recovery(self) -> None:
        self.assertTrue(validate_arguments({}, {"properties": {"city": {"type": "string"}}, "required": ["city"]}))
        agent, mock = self._make_agent(self.td, [
            _resp(calls=[_tc("w_bad", "get_weather", {}), _tc("c_bad", "calculator", {"expression": "1 / 0"})]),
            _resp(calls=[_tc("w_ok", "get_weather", {"city": "广州"}), _tc("c_ok", "calculator", {"expression": "100 / 4"})]),
            _resp("已修正：广州 28°C，100 / 4 = 25.0。"),
        ], tool_max_retries=0)
        resp = await agent.run_turn("recover", "查天气并算 1 / 0")
        self.assertEqual((resp.rounds_used, resp.reached_max_rounds), (3, False))
        r2 = {m["tool_call_id"]: json.loads(m["content"]) for m in mock.recorded_calls[1]["messages"] if m.get("role") == "tool"}
        self.assertEqual((r2["w_bad"]["ok"], r2["w_bad"]["error_type"]), (False, "validation_error"))
        self.assertEqual((r2["c_bad"]["ok"], r2["c_bad"]["error_type"]), (False, "runtime_error"))
        self.assertEqual([e.status for e in resp.trace.tool_calls()], ["validation_error", "runtime_error", "ok", "ok"])

    # 6. Malformed tool arguments JSON recovery
    async def test_malformed_tool_arguments_json_recovery(self) -> None:
        direct = parse_llm_response("", [RawToolCall("d1", "calculator", "{bad json")])
        self.assertTrue(len(direct.parse_errors) == 1 and direct.tool_calls[0].arguments is None)
        agent, mock = self._make_agent(self.td, [
            _resp(calls=[_tc("bad1", "calculator", "{bad json")]),
            _resp(calls=[_tc("ok2", "calculator", {"expression": "6 * 7"})]),
            _resp("修复 JSON 后 6 * 7 = 42。"),
        ])
        resp = await agent.run_turn("bad_json", "算 6 * 7")
        self.assertEqual((resp.rounds_used, resp.reply), (3, "修复 JSON 后 6 * 7 = 42。"))
        self.assertEqual([e for e in resp.trace.events if e.step_type == "llm_call"][0].status, "parse_error")
        r2_payload = json.loads(mock.recorded_calls[1]["messages"][-1]["content"])
        self.assertEqual((r2_payload["ok"], r2_payload["error_type"]), (False, "parse_error"))
        self.assertEqual(([e.status for e in resp.trace.tool_calls()], resp.trace.tool_calls()[1].result["result"]), (["parse_error", "ok"], 42))

    # 7. max_rounds runaway loop protection
    async def test_max_rounds_protection(self) -> None:
        agent, mock = self._make_agent(self.td, [_resp(calls=[_tc(f"l{i}", "calculator", {"expression": f"{i}+1"})]) for i in range(4)], max_rounds=3)
        resp = await agent.run_turn("loop", "无限调用")
        self.assertEqual((resp.reached_max_rounds, resp.rounds_used, len(mock.recorded_calls)), (True, 3, 3))
        self.assertEqual([e for e in resp.trace.events if e.step_type == "final"][0].status, "max_rounds")

    # 8. Multi-session isolation & simulated process restart recovery
    async def test_session_isolation_and_restart_recovery(self) -> None:
        a1, _ = self._make_agent(self.td, [
            _resp(calls=[_tc("w1", "get_weather", {"city": "广州"}), _tc("t1", "todo", {"action": "add", "item": "出门带伞"})]),
            _resp("广州有雨，已记出门带伞。"),
            _resp(calls=[_tc("t2", "todo", {"action": "add", "item": "完成本周后端周报"})]),
            _resp("已记完成本周后端周报。"),
        ])
        await a1.run_turn("win1", "查广州天气并记出门带伞")
        await a1.run_turn("win2", "记待办：完成本周后端周报")
        self.assertEqual([t["item"] for t in a1.session_store.load("win1").todos], ["出门带伞"])
        self.assertEqual([t["item"] for t in a1.session_store.load("win2").todos], ["完成本周后端周报"])
        self.assertNotIn("完成本周后端周报", json.dumps(a1.session_store.load("win1").messages, ensure_ascii=False))

        a2, m2 = self._make_agent(self.td, [
            _resp(calls=[_tc("l1", "todo", {"action": "list"})]), _resp("win1 待办：出门带伞。"),
            _resp(calls=[_tc("l2", "todo", {"action": "list"})]), _resp("win2 待办：完成本周后端周报。"),
        ])
        self.assertEqual(a2.session_store.list_sessions(), ["win1", "win2"])
        await a2.run_turn("win1", "重启后查看待办")
        await a2.run_turn("win2", "重启后查看待办")
        w1_ctx = json.dumps(m2.recorded_calls[0]["messages"], ensure_ascii=False)
        w2_ctx = json.dumps(m2.recorded_calls[2]["messages"], ensure_ascii=False)
        self.assertTrue("广州" in w1_ctx and "完成本周后端周报" not in w1_ctx)
        self.assertTrue("完成本周后端周报" in w2_ctx and "出门带伞" not in w2_ctx)
        self.assertEqual([t["item"] for t in json.loads(m2.recorded_calls[1]["messages"][-1]["content"])["result"]["todos"]], ["出门带伞"])
        self.assertEqual([t["item"] for t in json.loads(m2.recorded_calls[3]["messages"][-1]["content"])["result"]["todos"]], ["完成本周后端周报"])

    # 9. Context truncation + atomic group compression (zero orphan tools)
    async def test_context_atomic_truncation_and_compression(self) -> None:
        reg = build_default_registry(default_timeout_seconds=2.0, default_max_retries=0)
        reg.register(ToolSpec("long_doc", "long doc", {"type": "object", "properties": {}}, lambda a, c: {"doc": "生产级Agent上下文截断与压缩测试文档。" * 25}))
        agent, mock = self._make_agent(self.td, [
            _resp(calls=[_tc("d1", "long_doc", {})]), _resp("已读取长文档，核心包含上下文预算控制、长工具输出截断以及按完整交互组压缩历史对话摘要。"),
            _resp(calls=[_tc("c1", "calculator", {"expression": "(120 + 80) * 5"})]), _resp("计算结果是 1000，历史上下文已按完整交互组自动压缩摘要。"),
            _resp(calls=[_tc("w1", "get_weather", {"city": "广州"})]), _resp("广州今日 28°C，上下文依然完整且无孤立工具消息。"),
        ], registry=reg, max_context_tokens=280, max_tool_output_chars=150)
        r1 = await agent.run_turn("ctx", "请读取长文档并总结上下文截断与压缩核心设计")
        r2 = await agent.run_turn("ctx", "请帮我计算 (120 + 80) * 5 并解释为什么不能拆散工具调用组")
        r3 = await agent.run_turn("ctx", "再查一下广州天气并结合历史摘要给出出行建议")
        self.assertTrue(r1.trace.tool_calls()[0].metadata.get("truncated"))
        self.assertIn("[truncated ", mock.recorded_calls[1]["messages"][-1]["content"])
        self.assertTrue(any(e.step_type == "context_compress" and e.metadata.get("evicted_groups", 0) >= 1 for e in r1.trace.events + r2.trace.events + r3.trace.events))
        saw_summary, saw_compressed_tool = False, False
        for call in mock.recorded_calls:
            msgs = call["messages"]
            self.assertEqual(msgs[0], {"role": "system", "content": agent.config.system_prompt})
            tcnt = self._assert_no_orphan_tools(msgs)
            if any(m.get("role") == "system" and "[历史对话摘要]" in str(m.get("content", "")) for m in msgs[1:]):
                saw_summary, saw_compressed_tool = True, saw_compressed_tool or tcnt > 0
        self.assertTrue(saw_summary and saw_compressed_tool)

    # 10. Streaming preamble separator + KV Cache static prefix stability
    async def test_streaming_preamble_separator_and_kv_prefix(self) -> None:
        agent, mock = self._make_agent(self.td, [_resp("正在为你查询：", calls=[_tc("s1", "get_weather", {"city": "广州"})]), _resp("广州今天28°C。")], chunk_size=3)
        chunks: list[str] = []
        async def on_chunk(piece: str) -> None:
            chunks.append(piece)
        resp = await agent.run_turn("stream", "查广州天气", on_chunk=on_chunk)
        self.assertEqual((resp.reply, resp.rounds_used), ("广州今天28°C。", 2))
        self.assertTrue(len(chunks) > 3 and "\n" in chunks and "".join(chunks) == "正在为你查询：\n广州今天28°C。")
        r1_msgs, r2_msgs = mock.recorded_calls[0]["messages"], mock.recorded_calls[1]["messages"]
        self.assertEqual(r1_msgs[0], {"role": "system", "content": agent.config.system_prompt})
        self.assertEqual((r1_msgs[0], r2_msgs[: len(r1_msgs)]), (r2_msgs[0], r1_msgs))

    # 11. OpenAICompatibleClient SSE/retry/fallback/mid-stream + ToolRegistry timeout/idempotency
    async def test_openai_client_sse_retry_and_tool_timeout_idempotency(self) -> None:
        def _client(handler: Any) -> OpenAICompatibleClient:
            c = OpenAICompatibleClient("https://mock.local/v1", "m", "k", max_retries=2, retry_base_delay=0.01, transport=httpx.MockTransport(handler))
            self.addAsyncCleanup(c.aclose)
            return c
        delta = lambda d, fr=None: _sse({"choices": [{"delta": d, **({"finish_reason": fr} if fr else {})}]})
        sse_body = b"".join([
            delta({"reasoning_content": "先思考"}), delta({"reasoning_content": "再调用"}),
            delta({"content": "正在"}), delta({"content": "查询"}),
            delta({"tool_calls": [{"index": 0, "id": "t0", "function": {"name": "get_weather", "arguments": '{"ci'}}]}),
            delta({"tool_calls": [{"index": 1, "id": "t1", "function": {"name": "calc", "arguments": '{"expr'}}]}),
            delta({"tool_calls": [{"index": 0, "function": {"arguments": 'ty":"广州"}'}}]}),
            delta({"tool_calls": [{"index": 1, "function": {"name": "ulator", "arguments": 'ession":"1+2"}'}}]}),
            delta({}, "tool_calls"), _sse({"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165}}), _sse("[DONE]"),
        ])
        req1 = 0
        async def h1(req: httpx.Request) -> httpx.Response:
            nonlocal req1
            req1 += 1
            return httpx.Response(503, text="busy", request=req) if req1 == 1 else httpx.Response(200, content=sse_body, request=req)
        out1: list[str] = []
        r1 = await _client(h1).stream_chat([{"role": "user", "content": "hi"}], on_chunk=out1.append)
        self.assertEqual((req1, r1.retry_count, out1, r1.reasoning_content, r1.finish_reason), (2, 1, ["正在", "查询"], "先思考再调用", "tool_calls"))
        self.assertEqual(r1.tool_calls, [RawToolCall("t0", "get_weather", '{"city":"广州"}'), RawToolCall("t1", "calculator", '{"expression":"1+2"}')])
        self.assertEqual(r1.usage, TokenUsage(120, 45, 165, estimated=False))

        seen2: list[dict[str, Any]] = []
        async def h2(req: httpx.Request) -> httpx.Response:
            seen2.append(json.loads(req.content.decode("utf-8")))
            if len(seen2) == 1:
                return httpx.Response(400, json={"error": {"message": "Unknown stream_options"}}, request=req)
            return httpx.Response(200, content=delta({"content": "降级成功"}, "stop") + _sse("[DONE]"), request=req)
        r2 = await _client(h2).stream_chat([{"role": "user", "content": "hi"}])
        self.assertTrue("stream_options" in seen2[0] and "stream_options" not in seen2[1])
        self.assertEqual((r2.content, r2.usage.estimated), ("降级成功", True))

        req3 = 0
        class _MidFail(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield delta({"content": "首段"})
                raise httpx.ReadError("dropped")
        async def h3(req: httpx.Request) -> httpx.Response:
            nonlocal req3
            req3 += 1
            return httpx.Response(200, stream=_MidFail(), request=req)
        part3: list[str] = []
        with self.assertRaises(httpx.ReadError):
            await _client(h3).stream_chat([{"role": "user", "content": "hi"}], on_chunk=part3.append)
        self.assertEqual((req3, part3), (1, ["首段"]))

        reg = ToolRegistry(default_timeout_seconds=0.05, default_max_retries=2)
        ctx, counts = ToolContext(session=SessionData(session_id="t")), {"idem": 0, "err": 0, "to": 0}
        async def flaky_idem(a: dict[str, Any], c: ToolContext) -> dict[str, Any]:
            counts["idem"] += 1
            if counts["idem"] == 1:
                await asyncio.sleep(0.15)
            return {"ok": counts["idem"]}
        async def fail_ni(a: dict[str, Any], c: ToolContext) -> dict[str, Any]:
            counts["err"] += 1
            raise RuntimeError("boom")
        async def slow_ni(a: dict[str, Any], c: ToolContext) -> dict[str, Any]:
            counts["to"] += 1
            await asyncio.sleep(0.15)
            return {}
        sch = {"type": "object", "properties": {}}
        reg.register(ToolSpec("flaky_idem", "idem", sch, flaky_idem, idempotent=True, timeout_seconds=0.05))
        reg.register(ToolSpec("fail_ni", "ni err", sch, fail_ni, idempotent=False, timeout_seconds=0.05))
        reg.register(ToolSpec("slow_ni", "ni to", sch, slow_ni, idempotent=False, timeout_seconds=0.05))
        ri = await reg.execute_one(ToolCallRequest("1", "flaky_idem", {}, "{}"), ctx)
        re_ = await reg.execute_one(ToolCallRequest("2", "fail_ni", {}, "{}"), ctx)
        rt = await reg.execute_one(ToolCallRequest("3", "slow_ni", {}, "{}"), ctx)
        self.assertEqual((ri.ok, ri.retry_count, counts["idem"]), (True, 1, 2))
        self.assertEqual((re_.ok, re_.error_type, re_.retry_count, counts["err"]), (False, "runtime_error", 0, 1))
        self.assertEqual((rt.ok, rt.error_type, rt.retry_count, counts["to"]), (False, "timeout", 0, 1))


if __name__ == "__main__":
    unittest.main()
