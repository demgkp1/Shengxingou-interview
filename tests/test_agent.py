"""Comprehensive offline test suite for mini-agent covering core scenarios and regressions."""

from __future__ import annotations

import asyncio
import io
import json
import os
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx

import main as cli_main
from src.agent import MiniAgent, build_agent
from src.config import AgentConfig, load_config, load_dotenv
from src.context import ContextManager, estimate_tokens
from src.llm_client import BaseLLMClient, LLMResponse, MockLLMClient, OpenAICompatibleClient, TokenUsage
from src.parser import RawToolCall, ToolCallRequest, parse_llm_response
from src.session import SessionData, SessionStore
from src.tools import ToolContext, ToolExecutionResult, ToolRegistry, ToolSpec, build_default_registry, validate_arguments
from src.trace import TraceEvent, TurnTrace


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
        ], registry=reg, max_context_tokens=730, max_tool_output_chars=150)  # 含 5 个工具 Schema 约 440 tokens + 原 280 预算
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

    # 12. .env inline '#' comments (unquoted stripped, quoted preserved) & retries=0
    async def test_dotenv_inline_comments_and_zero_retries(self) -> None:
        env_file = Path(self.td) / ".env"
        env_file.write_text(
            "\n".join([
                "LLM_BASE_URL=https://api.example.com/v1 # inline note",
                'LLM_MODEL="gpt-4o#custom" # trailing comment',
                "LLM_API_KEY='sk-real#token' # single quoted",
                "LLM_MAX_RETRIES=0 # disable llm retry",
                "TOOL_MAX_RETRIES=0 # disable tool retry",
                "LLM_RETRY_BASE_DELAY=0",
                "AGENT_DATA_DIR=custom_data # dir note",
            ]),
            encoding="utf-8",
        )
        with patch.dict(os.environ, {}, clear=True):
            loaded = load_dotenv(env_file)
            self.assertEqual(loaded["LLM_BASE_URL"], "https://api.example.com/v1")
            self.assertEqual(loaded["LLM_MODEL"], "gpt-4o#custom")
            self.assertEqual(loaded["LLM_API_KEY"], "sk-real#token")
            cfg = load_config(dotenv_path=env_file)
            self.assertEqual((cfg.llm_max_retries, cfg.tool_max_retries, cfg.llm_retry_base_delay), (0, 0, 0.0))
            self.assertEqual(cfg.data_dir, Path("custom_data"))
        with patch.dict(os.environ, {"LLM_API_KEY": "sk-ok", "LLM_TIMEOUT_SECONDS": "0"}, clear=True):
            with self.assertRaises(ValueError):
                load_config(dotenv_path=Path(self.td) / "missing.env")
        with patch.dict(os.environ, {"LLM_API_KEY": "sk-ok", "LLM_MAX_RETRIES": "-1"}, clear=True):
            with self.assertRaises(ValueError):
                load_config(dotenv_path=Path(self.td) / "missing.env")

    # 13. RemoteProtocolError pre-first-chunk retry & SSE {"error": ...} raises RuntimeError
    async def test_openai_client_remote_protocol_retry_and_sse_error_chunk(self) -> None:
        def _client(handler: Any) -> OpenAICompatibleClient:
            c = OpenAICompatibleClient("https://mock.local/v1", "m", "k", max_retries=2, retry_base_delay=0.01, transport=httpx.MockTransport(handler))
            self.addAsyncCleanup(c.aclose)
            return c
        delta = lambda d, fr=None: _sse({"choices": [{"delta": d, **({"finish_reason": fr} if fr else {})}]})

        req1 = 0
        async def h_proto_retry(req: httpx.Request) -> httpx.Response:
            nonlocal req1
            req1 += 1
            if req1 == 1:
                raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")
            return httpx.Response(200, content=delta({"content": "协议重试成功"}, "stop") + _sse("[DONE]"), request=req)
        r1 = await _client(h_proto_retry).stream_chat([{"role": "user", "content": "hi"}])
        self.assertEqual((req1, r1.retry_count, r1.content), (2, 1, "协议重试成功"))

        async def h_sse_dict_err(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=_sse({"error": {"message": "upstream overloaded"}}) + _sse("[DONE]"), request=req)
        with self.assertRaisesRegex(RuntimeError, "LLM stream error: upstream overloaded"):
            await _client(h_sse_dict_err).stream_chat([{"role": "user", "content": "hi"}])

        async def h_sse_str_err(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=_sse({"error": "rate_limited"}) + _sse("[DONE]"), request=req)
        with self.assertRaisesRegex(RuntimeError, "LLM stream error: rate_limited"):
            await _client(h_sse_str_err).stream_chat([{"role": "user", "content": "hi"}])

    # 14. Calculator overflow returns structured runtime_error with strict JSON (no Infinity/NaN)
    async def test_calculator_overflow_structured_error_and_valid_json(self) -> None:
        reg = build_default_registry(default_timeout_seconds=2.0, default_max_retries=0)
        ctx = ToolContext(session=SessionData(session_id="math"))
        for idx, expr in enumerate(("1e309", "-1e309", "1e200 * 1e200"), 1):
            res = await reg.execute_one(ToolCallRequest(f"m{idx}", "calculator", {"expression": expr}, json.dumps({"expression": expr})), ctx)
            self.assertEqual((res.ok, res.error_type), (False, "runtime_error"))
            raw = res.to_tool_message_content()
            self.assertNotIn("Infinity", raw)
            parsed = json.loads(raw)
            self.assertEqual((parsed["ok"], parsed["error_type"]), (False, "runtime_error"))
        with self.assertRaises(ValueError):
            ToolExecutionResult("x", "custom", {}, True, {"v": float("inf")}).to_tool_message_content()

    # 15. <thought>-only and mixed output strip tags from stream, reply, and history while keeping trace.thought
    async def test_thought_filtering_in_stream_reply_and_history(self) -> None:
        agent, _ = self._make_agent(self.td, [
            _resp("<thought>内部推理，不应对外泄露</thought>"),
            _resp("<thought>先分析步骤</thought>这是最终回答。"),
        ], chunk_size=4)
        streamed1: list[str] = []
        r1 = await agent.run_turn("th", "思考一下", on_chunk=streamed1.append)
        self.assertEqual("".join(streamed1), "")
        self.assertEqual(r1.reply, "（模型未返回有效内容）")
        self.assertNotIn("<thought>", r1.reply)
        self.assertEqual([e for e in r1.trace.events if e.step_type == "llm_call"][0].thought, "内部推理，不应对外泄露")
        self.assertEqual(agent.session_store.load("th").messages[-1]["content"], "（模型未返回有效内容）")

        streamed2: list[str] = []
        r2 = await agent.run_turn("th", "再回答", on_chunk=streamed2.append)
        self.assertEqual("".join(streamed2), "这是最终回答。")
        self.assertEqual(r2.reply, "这是最终回答。")
        self.assertEqual([e for e in r2.trace.events if e.step_type == "llm_call"][0].thought, "先分析步骤")

    # 16. Round-1 LLM failure rollback restores both session.messages and session.summary after compression
    async def test_round1_failure_rollback_restores_messages_and_summary(self) -> None:
        agent, _ = self._make_agent(self.td, [RuntimeError("upstream 503")], max_context_tokens=560)
        seeded = SessionData(
            session_id="rb",
            summary="旧的历史摘要",
            messages=[
                {"role": "user", "content": "第一轮长问题：" + "上下文内容" * 20},
                {"role": "assistant", "content": "第一轮长回复：" + "响应细节" * 20},
                {"role": "user", "content": "第二轮长问题：" + "上下文内容" * 20},
                {"role": "assistant", "content": "第二轮长回复：" + "响应细节" * 20},
            ],
        )
        orig_msgs = [dict(m) for m in seeded.messages]
        agent.session_store.save(seeded)

        resp = await agent.run_turn("rb", "第三轮触发压缩并在 Round 1 失败")
        self.assertIn("调用大模型失败", resp.reply)
        self.assertTrue(any(e.step_type == "context_compress" for e in resp.trace.events))
        self.assertTrue(any(e.step_type == "error" for e in resp.trace.events))
        reloaded = agent.session_store.load("rb")
        self.assertEqual(reloaded.messages, orig_msgs)
        self.assertEqual(reloaded.summary, "旧的历史摘要")

    # 17. Corrupted session file recovers cleanly + summary: null handling
    async def test_corrupt_session_recovery_and_null_summary(self) -> None:
        store = SessionStore(Path(self.td) / "sessions")
        store.sessions_dir.mkdir(parents=True, exist_ok=True)
        bad_json = store._path("broken")
        bad_json.write_text("{corrupt json", encoding="utf-8")
        recovered = store.load("broken")
        self.assertEqual((recovered.session_id, recovered.messages, recovered.summary, recovered.todos), ("broken", [], "", []))
        self.assertFalse(bad_json.exists())
        self.assertTrue(bad_json.with_name(f"{bad_json.name}.corrupt").is_file())

        bad_utf8 = store._path("badutf8")
        bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
        self.assertEqual(store.load("badutf8").messages, [])
        self.assertTrue(bad_utf8.with_name(f"{bad_utf8.name}.corrupt").is_file())

        null_path = store._path("nullsum")
        null_path.write_text(json.dumps({"session_id": "nullsum", "summary": None, "messages": [], "todos": []}), encoding="utf-8")
        loaded_null = store.load("nullsum")
        self.assertEqual(loaded_null.summary, "")
        self.assertEqual(store.list_sessions(), ["nullsum"])

    # 18. Built-in todo complete and delete actions
    async def test_todo_complete_and_delete_actions(self) -> None:
        reg = build_default_registry(default_timeout_seconds=2.0, default_max_retries=0)
        session = SessionData(session_id="td")
        ctx = ToolContext(session=session)
        call = lambda cid, args: reg.execute_one(ToolCallRequest(cid, "todo", args, json.dumps(args, ensure_ascii=False)), ctx)
        r_a1 = await call("1", {"action": "add", "item": "写测试"})
        r_a2 = await call("2", {"action": "add", "item": "发版本"})
        r_cmp = await call("3", {"action": "complete", "todo_id": r_a1.output["todo"]["id"]})
        r_del = await call("4", {"action": "delete", "todo_id": r_a2.output["todo"]["id"]})
        r_lst = await call("5", {"action": "list"})
        r_miss = await call("6", {"action": "delete", "todo_id": 99})
        self.assertTrue(r_cmp.ok and r_cmp.output["todo"]["done"] is True)
        self.assertTrue(r_del.ok and r_del.output["deleted"]["item"] == "发版本" and r_del.output["total"] == 1)
        self.assertEqual((r_lst.output["total"], r_lst.output["pending"], r_lst.output["todos"][0]["done"]), (1, 0, True))
        self.assertEqual((r_miss.ok, r_miss.error_type), (False, "runtime_error"))

    # 19. ContextManager accounts for tools schema tokens and trims single-group overflow safely
    async def test_context_tools_schema_budget_and_single_group_overflow(self) -> None:
        tools_schema = build_default_registry().to_openai_tools()
        s_basic = SessionData(session_id="cm", messages=[{"role": "user", "content": "你好"}])
        cm_big = ContextManager(max_context_tokens=2000)
        without_tools = cm_big.build_messages(system_prompt="sys", session=s_basic)
        with_tools = cm_big.build_messages(system_prompt="sys", session=s_basic, tools=tools_schema)
        expected_delta = estimate_tokens(json.dumps(tools_schema, ensure_ascii=False, default=str))
        self.assertEqual(with_tools.estimated_tokens - without_tools.estimated_tokens, expected_delta)

        s_over = SessionData(
            session_id="cm_over",
            summary="- 问:旧问题 | 答:旧回答",
            messages=[
                {"role": "user", "content": "读取长报告"},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "search", "arguments": '{"query":"agent"}'}}]},
                {"role": "tool", "tool_call_id": "tc1", "name": "search", "content": json.dumps({"ok": True, "result": "关键头部信息：" + "长内容" * 200}, ensure_ascii=False)},
            ],
        )
        cm_tight = ContextManager(max_context_tokens=150)
        res = cm_tight.build_messages(system_prompt="sys", session=s_over)
        self.assertTrue(res.compressed)
        self.assertEqual(res.evicted_groups, 0)
        self.assertFalse(any("[历史对话摘要]" in str(m.get("content", "")) for m in res.messages))
        self.assertEqual(s_over.summary, "- 问:旧问题 | 答:旧回答")
        self.assertEqual(self._assert_no_orphan_tools(res.messages), 1)
        tool_content = [m["content"] for m in res.messages if m.get("role") == "tool"][0]
        self.assertIn("[已压缩截断]", tool_content)
        self.assertIn("关键头部信息", tool_content)
        self.assertLessEqual(res.estimated_tokens, 150)

    # 20. MockLLMClient extracts unknown cities to hit get_weather error path and falls back to 北京 when unspecified
    async def test_mock_llm_unknown_city_and_fallback(self) -> None:
        cfg = AgentConfig(data_dir=Path(self.td) / "data", tool_timeout_seconds=2.0)
        agent = build_agent(cfg, use_mock=True)
        self.addAsyncCleanup(agent.aclose)

        r_cd = await agent.run_turn("mock_city", "查一下成都天气")
        t_cd = r_cd.trace.tool_calls()[0]
        self.assertEqual((t_cd.tool_name, t_cd.arguments, t_cd.status), ("get_weather", {"city": "成都"}, "runtime_error"))
        self.assertIn("成都", r_cd.reply)

        r_tk = await agent.run_turn("mock_city", "东京天气怎么样")
        t_tk = r_tk.trace.tool_calls()[0]
        self.assertEqual((t_tk.tool_name, t_tk.arguments, t_tk.status), ("get_weather", {"city": "东京"}, "runtime_error"))

        r_def = await agent.run_turn("mock_city", "今天天气怎么样")
        t_def = r_def.trace.tool_calls()[0]
        self.assertEqual((t_def.tool_name, t_def.arguments, t_def.status), ("get_weather", {"city": "北京"}, "ok"))
        self.assertIn("北京", r_def.reply)

    # 21. MockLLMClient todo action priority (explicit add beats embedded 完成/删除) & complete/delete
    async def test_mock_todo_action_priority_and_item_extraction(self) -> None:
        cfg = AgentConfig(data_dir=Path(self.td) / "data", tool_timeout_seconds=2.0)
        agent = build_agent(cfg, use_mock=True)
        self.addAsyncCleanup(agent.aclose)

        for prompt, expected_item in (
            ("记待办：完成本周后端周报", "完成本周后端周报"),
            ("记待办：删除旧日志", "删除旧日志"),
            ("把完成周报加入待办", "完成周报"),
            ("写周报记待办", "写周报"),
        ):
            r = await agent.run_turn("todo_prio", prompt)
            tc = r.trace.tool_calls()[0]
            self.assertEqual((tc.tool_name, tc.status, tc.arguments), ("todo", "ok", {"action": "add", "item": expected_item}))

        r_lst = await agent.run_turn("todo_prio", "列出待办")
        self.assertEqual((r_lst.trace.tool_calls()[0].arguments, r_lst.trace.tool_calls()[0].result["total"]), ({"action": "list"}, 4))

        r_cmp = await agent.run_turn("todo_prio", "完成待办 1")
        r_cmp2 = await agent.run_turn("todo_prio", "把待办 2 标记为完成")
        r_del = await agent.run_turn("todo_prio", "删除待办 1")
        self.assertEqual((r_cmp.trace.tool_calls()[0].status, r_cmp.trace.tool_calls()[0].arguments), ("ok", {"action": "complete", "todo_id": 1}))
        self.assertEqual((r_cmp2.trace.tool_calls()[0].status, r_cmp2.trace.tool_calls()[0].arguments), ("ok", {"action": "complete", "todo_id": 2}))
        self.assertEqual((r_del.trace.tool_calls()[0].status, r_del.trace.tool_calls()[0].arguments), ("ok", {"action": "delete", "todo_id": 1}))
        todos = agent.session_store.load("todo_prio").todos
        self.assertEqual([(t["id"], t["done"], t["item"]) for t in todos], [(2, True, "删除旧日志"), (3, False, "完成周报"), (4, False, "写周报")])

    # 22. <think>...</think> cross-chunk streaming filter, literal '<' preservation & parser extraction
    async def test_think_tag_streaming_filter_and_parser(self) -> None:
        p1 = parse_llm_response("<think>分析 1 < 2</think>结论：1 < 2")
        self.assertEqual((p1.thought, p1.final_answer), ("分析 1 < 2", "结论：1 < 2"))
        p2 = parse_llm_response("<THINK>步1</think><thought>步2</thought>最终答案")
        self.assertEqual((p2.thought, p2.final_answer), ("步1\n步2", "最终答案"))
        p3 = parse_llm_response("<think>未配对</thought>正文")
        self.assertEqual((p3.thought, p3.final_answer), (None, "<think>未配对</thought>正文"))

        agent, _ = self._make_agent(self.td, [
            _resp("<think>推理含</thought>不早退</think>结果：1 < 2 且 <tag> 保留"),
            _resp("<think>仅内部思考</think>"),
            _resp("比较 1 < 2 和 <this is text>"),
        ], chunk_size=2)
        s1, s2, s3 = [], [], []
        r1 = await agent.run_turn("think", "t1", on_chunk=s1.append)
        r2 = await agent.run_turn("think", "t2", on_chunk=s2.append)
        r3 = await agent.run_turn("think", "t3", on_chunk=s3.append)
        self.assertEqual(("".join(s1), r1.reply), ("结果：1 < 2 且 <tag> 保留", "结果：1 < 2 且 <tag> 保留"))
        self.assertEqual([e for e in r1.trace.events if e.step_type == "llm_call"][0].thought, "推理含</thought>不早退")
        self.assertEqual(("".join(s2), r2.reply), ("", "（模型未返回有效内容）"))
        self.assertEqual([e for e in r2.trace.events if e.step_type == "llm_call"][0].thought, "仅内部思考")
        self.assertEqual(("".join(s3), r3.reply), ("比较 1 < 2 和 <this is text>", "比较 1 < 2 和 <this is text>"))

    # 23. parse_error malformed tool args stored as valid JSON in history without breaking next-round self-repair
    async def test_malformed_tool_args_stored_as_valid_json_in_history(self) -> None:
        agent, mock = self._make_agent(self.td, [
            _resp(calls=[_tc("b1", "calculator", "{bad json"), _tc("b2", "calculator", "[1, 2]")]),
            _resp(calls=[_tc("ok1", "calculator", {"expression": "8 * 9"})]),
            _resp("自愈后结果为 72。"),
        ])
        resp = await agent.run_turn("bad_hist", "算 8 * 9")
        self.assertEqual((resp.rounds_used, resp.reply), (3, "自愈后结果为 72。"))
        self.assertEqual([e.status for e in resp.trace.tool_calls()], ["parse_error", "parse_error", "ok"])
        self.assertEqual(resp.trace.tool_calls()[2].result["result"], 72)

        for msgs in (agent.session_store.load("bad_hist").messages, mock.recorded_calls[1]["messages"]):
            asst = next(m for m in msgs if m.get("role") == "assistant" and m.get("tool_calls"))
            decoded = [json.loads(tc["function"]["arguments"]) for tc in asst["tool_calls"]]
            self.assertEqual(decoded, [{"_malformed_arguments": "{bad json"}, {"_malformed_arguments": "[1, 2]"}])
        r2_tools = [json.loads(m["content"]) for m in mock.recorded_calls[1]["messages"] if m.get("role") == "tool"]
        self.assertEqual([(t["ok"], t["error_type"]) for t in r2_tools], [(False, "parse_error"), (False, "parse_error")])

    # 24. CLI build_parser, _handle_command, _run_turn (stream vs fallback) & TurnTrace.format_summary
    async def test_cli_parser_commands_run_turn_and_trace_summary(self) -> None:
        p = cli_main.build_parser()
        d_args = p.parse_args([])
        c_args = p.parse_args(["--session", "s1", "--mock", "--trace", "--data-dir", "/tmp/x"])
        self.assertEqual((d_args.session, d_args.mock, d_args.trace, d_args.data_dir), ("default", False, False, None))
        self.assertEqual((c_args.session, c_args.mock, c_args.trace, c_args.data_dir), ("s1", True, True, "/tmp/x"))

        agent, _ = self._make_agent(self.td, [_resp("流式回复内容"), _resp("<think>仅思考</think>")], chunk_size=3)
        buf = io.StringIO()
        with redirect_stdout(buf):
            sid, verb, stop = cli_main._handle_command("/session work", agent, "default", False)
            self.assertEqual((sid, verb, stop), ("work", False, False))
            s = agent.session_store.load(sid)
            s.todos.append({"id": 1, "item": "完成评审", "done": False})
            agent.session_store.save(s)
            sid, verb, stop = cli_main._handle_command("/sessions", agent, sid, verb)
            sid, verb, stop = cli_main._handle_command("/todos", agent, sid, verb)
            sid, verb, stop = cli_main._handle_command("/trace on", agent, sid, verb)
            self.assertTrue(verb)
            sid, verb, stop = cli_main._handle_command("/trace off", agent, sid, verb)
            self.assertFalse(verb)
            sid, verb, stop = cli_main._handle_command("/reset", agent, sid, verb)
            sid, verb, stop = cli_main._handle_command("/todos", agent, sid, verb)
            _, _, stop_q = cli_main._handle_command("/quit", agent, sid, verb)
            self.assertTrue(stop_q)
        cmd_out = buf.getvalue()
        for expected in ("Switched to session 'work'", "work (active)", "完成评审", "Verbose trace: ON.", "Verbose trace: OFF.", "Session 'work' reset.", "No todos in 'work'."):
            self.assertIn(expected, cmd_out)

        stream_buf = io.StringIO()
        with redirect_stdout(stream_buf):
            await cli_main._run_turn(agent, "cli_s", "hi", verbose=False)
        self.assertEqual((stream_buf.getvalue().count("Assistant > "), stream_buf.getvalue().count("流式回复内容")), (1, 1))
        self.assertIn("[Trace ", stream_buf.getvalue())

        fallback_buf = io.StringIO()
        with redirect_stdout(fallback_buf):
            await cli_main._run_turn(agent, "cli_s", "think", verbose=False)
        self.assertEqual(fallback_buf.getvalue().count("Assistant > （模型未返回有效内容）"), 1)

        class _SilentLLM(BaseLLMClient):
            async def stream_chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, on_chunk: Any = None) -> LLMResponse:
                return LLMResponse("非流式兜底回复", usage=TokenUsage(10, 5, 15, estimated=False))

        silent_agent = build_agent(AgentConfig(data_dir=Path(self.td) / "data2"), llm_client=_SilentLLM())
        self.addAsyncCleanup(silent_agent.aclose)
        silent_buf = io.StringIO()
        with redirect_stdout(silent_buf):
            await cli_main._run_turn(silent_agent, "cli_ns", "hi", verbose=False)
        self.assertEqual(silent_buf.getvalue().count("Assistant > 非流式兜底回复"), 1)

        tr = TurnTrace("tr01", "s1", "hello", total_duration_ms=42.5)
        tr.add_event(TraceEvent("tr01", "s1", 1, "context_compress", "2026-01-01T00:00:00Z", metadata={"evicted_groups": 2, "estimated_tokens": 120}))
        tr.add_event(TraceEvent("tr01", "s1", 1, "llm_call", "2026-01-01T00:00:00Z", 12.0, "ok", thought="隐藏推理", prompt_tokens=30, completion_tokens=10, total_tokens=40, token_estimated=True, retry_count=1, metadata={"tool_call_count": 1}))
        tr.add_event(TraceEvent("tr01", "s1", 1, "tool_call", "2026-01-01T00:00:00Z", 5.0, "runtime_error", tool_name="calculator", arguments={"expression": "1/0"}, result={"v": 1}, error="除数不能为零", metadata={"truncated": True}))
        brief, verbose_txt = tr.format_summary(verbose=False), tr.format_summary(verbose=True)
        self.assertTrue("(est)" in brief and "evicted_groups=2" in brief and "[truncated]" in brief and "args=" in brief and "error: 除数不能为零" in brief)
        self.assertTrue("thought:" not in brief and "result:" not in brief)
        self.assertTrue("thought: 隐藏推理" in verbose_txt and "args: {\"expression\": \"1/0\"}" in verbose_txt and "result: {\"v\": 1}" in verbose_txt and "error: 除数不能为零" in verbose_txt)


if __name__ == "__main__":
    unittest.main()
