"""OpenAI-compatible SSE LLM client and offline scripted/interactive Mock client."""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import random
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from src.context import estimate_messages_tokens, estimate_tokens
from src.parser import RawToolCall

ChunkCallback = Callable[[str], None] | Callable[[str], Awaitable[None]]
_KNOWN_CITIES = ("北京", "上海", "广州", "深圳", "厦门", "杭州")
_NON_CITY_WORDS = frozenset({"这边", "这里", "那里", "那儿", "这儿", "当地", "本地", "外面", "全国", "未来", "天气", "一下", "城市"})
_CITY_TRAIL_RE = re.compile(r"(?:今天|今日|明天|明日|后天|现在|目前|当前|最近|本周|这周|实时|的)+$")
_CITY_LEAD_RE = re.compile(r"^(?:请问|请|帮我|帮忙|麻烦|我想知道|想知道|我想|我要|告诉我|想|先|再|顺便|同时|还有|以及|并且|并|查询|查一下|查一查|查查|查|看一下|看一看|看看|看|问一下|问问|问|了解|搜索|获取|一下|下|今天|今日|明天|明日|后天|现在|目前|当前|最近|本周|这周|关于|的)+")
_CITY_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]{2,8}|[A-Za-z][A-Za-z\s-]{1,20}")
_MATH_RE = re.compile(r"(?:\(\s*)*\d+(?:\.\d+)?(?:\s*\))*(?:\s*[\+\-\*\/]\s*(?:\(\s*)*\d+(?:\.\d+)?(?:\s*\))*)+")
_TODO_ADD_RE = re.compile(
    r"(?:记(?:个|一个|条|一条)?待办|记一下|添加(?:到)?待办|新增待办|加入(?:到)?待办|记入待办|add\s+todo)",
    re.IGNORECASE,
)
_TODO_SUFFIX_RE = re.compile(
    r"[ ，,、：:]*?(?:(?:加入|加入到|添加|添加到|新增|记入|记(?:个|一个|条|一条)?)待办|记一下)[ ，,。.!！?？]*$"
)
_TODO_PREFIX_RE = re.compile(r".*?(?:add\s+todo|记一下|待办|todo|把)\s*[:：]?\s*", re.IGNORECASE)


def _extract_todo_item(text: str) -> str:
    if _TODO_SUFFIX_RE.search(text):
        cleaned = _TODO_SUFFIX_RE.sub("", text).strip(" ，,。.「」\"'")
        extracted = re.sub(r".*?把\s*", "", cleaned, count=1).strip(" ，,。.「」\"'")
        return extracted or cleaned or text or "跟进待办"
    extracted = _TODO_PREFIX_RE.sub("", text, count=1).strip(" ，,。.「」\"'")
    return extracted or text or "跟进待办"


def _extract_city(text: str) -> str:
    if known := next((c for c in _KNOWN_CITIES if c in text), None):
        return known
    if "天气" in text:
        seg = re.split(r"[，,。？！?!；;：:、]", text.split("天气", 1)[0])[-1].strip()
        seg = _CITY_LEAD_RE.sub("", _CITY_TRAIL_RE.sub("", seg).strip()).strip(" 「」『』\"'")
        if seg and seg not in _NON_CITY_WORDS and _CITY_TOKEN_RE.fullmatch(seg):
            return seg
    return "北京"


@dataclass(slots=True)
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False


@dataclass(slots=True)
class LLMResponse:
    content: str
    tool_calls: list[RawToolCall] = field(default_factory=list)
    reasoning_content: str | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    duration_ms: float = 0.0
    retry_count: int = 0
    finish_reason: str | None = None

MockScriptItem = LLMResponse | Exception | Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], LLMResponse]


class BaseLLMClient(ABC):
    @abstractmethod
    async def stream_chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, on_chunk: ChunkCallback | None = None) -> LLMResponse: ...
    async def aclose(self) -> None:
        return None


def _estimate_usage(messages: list[dict[str, Any]], tools: Any, content: str, tool_calls: Sequence[RawToolCall], reasoning: str | None = None) -> TokenUsage:
    prompt_t = estimate_messages_tokens(messages) + (estimate_tokens(json.dumps(tools, ensure_ascii=False, default=str)) if tools else 0)
    parts = [p for p in (content, reasoning) if p] + [s for tc in tool_calls for s in (tc.name, tc.arguments_raw)]
    comp_t = estimate_tokens("\n".join(parts))
    return TokenUsage(prompt_t, comp_t, prompt_t + comp_t, estimated=True)


async def _emit_chunk(on_chunk: ChunkCallback | None, chunk: str) -> None:
    if on_chunk and chunk and inspect.isawaitable(res := on_chunk(chunk)):
        await res


class OpenAICompatibleClient(BaseLLMClient):
    """Streaming SSE client for OpenAI-compatible `/chat/completions` endpoints."""

    def __init__(self, base_url: str, model: str, api_key: str, *, timeout_seconds: float = 30.0, max_retries: int = 2, retry_base_delay: float = 0.5, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.base_url, self.model, self.api_key = base_url.rstrip("/"), model, api_key
        self.max_retries, self.retry_base_delay = max(0, max_retries), retry_base_delay
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds), transport=transport)

    async def aclose(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _merge_tool_deltas(acc: dict[int, dict[str, str]], deltas: Any) -> None:
        for item in (x for x in (deltas if isinstance(deltas, list) else ()) if isinstance(x, dict)):
            idx = item["index"] if isinstance(item.get("index"), int) else len(acc)
            e = acc.setdefault(idx, {"id": "", "name": "", "args": ""})
            e["id"] = e["id"] or (item["id"] if isinstance(item.get("id"), str) else "")
            if isinstance(fn := item.get("function"), dict):
                e["name"] += fn["name"] if isinstance(fn.get("name"), str) else ""
                e["args"] += fn["arguments"] if isinstance(fn.get("arguments"), str) else ""

    async def stream_chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, on_chunk: ChunkCallback | None = None) -> LLMResponse:
        t0, url = time.perf_counter(), f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json", "Accept": "text/event-stream"}
        include_stream_options, attempt, retry_count = True, 0, 0
        while True:
            payload: dict[str, Any] = {"model": self.model, "messages": messages, "stream": True}
            if include_stream_options:
                payload["stream_options"] = {"include_usage": True}
            if tools:
                payload["tools"], payload["tool_choice"] = tools, "auto"

            content_parts, reasoning_parts, tc_acc = [], [], {}
            finish_reason, usage, emitted_any_chunk = None, None, False
            try:
                async with self._client.stream("POST", url, headers=headers, json=payload) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", errors="replace").strip()
                        if resp.status_code == 400 and include_stream_options and "stream_options" in body.lower():
                            include_stream_options = False
                            continue
                        raise httpx.HTTPStatusError(f"LLM API HTTP {resp.status_code}: {body[:300]}", request=resp.request, response=resp)
                    async for raw_line in resp.aiter_lines():
                        if not (line := raw_line.strip()).startswith("data:"):
                            continue
                        if (data := line[5:].strip()) == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(chunk, dict):
                            continue
                        if isinstance(err := chunk.get("error"), (dict, str)) and err:
                            msg = err.get("message") or json.dumps(err, ensure_ascii=False) if isinstance(err, dict) else err
                            raise RuntimeError(f"LLM stream error: {msg}")
                        if isinstance(raw_u := chunk.get("usage"), dict):
                            pt, ct = int(raw_u.get("prompt_tokens") or 0), int(raw_u.get("completion_tokens") or 0)
                            if tt := int(raw_u.get("total_tokens") or (pt + ct)):
                                usage = TokenUsage(pt, ct, tt, estimated=False)
                        if not (isinstance(cs := chunk.get("choices"), list) and cs and isinstance(cs[0], dict)):
                            continue
                        finish_reason = str(cs[0]["finish_reason"]) if cs[0].get("finish_reason") is not None else finish_reason
                        if isinstance(delta := cs[0].get("delta"), dict):
                            if isinstance(r := delta.get("reasoning_content"), str) and r:
                                reasoning_parts.append(r)
                            if isinstance(c := delta.get("content"), str) and c:
                                content_parts.append(c)
                                emitted_any_chunk = True
                                await _emit_chunk(on_chunk, c)
                            self._merge_tool_deltas(tc_acc, delta.get("tool_calls"))
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                retryable = not isinstance(exc, httpx.HTTPStatusError) or exc.response.status_code == 429 or exc.response.status_code >= 500
                # Never retry once any chunk is emitted to prevent duplicating streamed output.
                if retryable and not emitted_any_chunk and attempt < self.max_retries:
                    await asyncio.sleep(self.retry_base_delay * (2**attempt) + random.uniform(0.0, 0.1))
                    attempt, retry_count = attempt + 1, retry_count + 1
                    continue
                raise
            tool_calls = [RawToolCall(e["id"] or f"call_{i}", e["name"], e["args"]) for i, e in sorted(tc_acc.items())]
            content, reasoning = "".join(content_parts), "".join(reasoning_parts) or None
            final_usage = usage or _estimate_usage(messages, tools, content, tool_calls, reasoning)
            return LLMResponse(content, tool_calls, reasoning, final_usage, round((time.perf_counter() - t0) * 1000, 2), retry_count, finish_reason)


class MockLLMClient(BaseLLMClient):
    """Offline client supporting deterministic scripted tests and lean interactive CLI demos."""

    def __init__(self, script: Sequence[MockScriptItem] | None = None, *, chunk_size: int = 12) -> None:
        self._script: list[MockScriptItem] | None = list(script) if script is not None else None
        self.chunk_size, self.recorded_calls, self._seq = max(1, chunk_size), [], 0

    def _call(self, name: str, args: dict[str, Any]) -> RawToolCall:
        self._seq += 1
        return RawToolCall(f"call_mock_{self._seq}", name, json.dumps(args, ensure_ascii=False))

    @staticmethod
    def _fmt_tool(name: str, raw: Any) -> tuple[bool, str]:
        try:
            data = json.loads(raw) if isinstance(raw, str) else None
        except json.JSONDecodeError:
            data = None
        if not isinstance(data, dict):
            return True, f"- {name}：{str(raw).strip()[:160]}"
        if data.get("ok") is False:
            return False, f"- {name} 失败（{data.get('error_type') or 'error'}）：{data.get('error') or data.get('error_message') or '未知错误'}"
        out = data.get("result", data.get("output", data))
        if isinstance(out, dict):
            if name == "get_weather" and "city" in out:
                return True, f"- {out['city']}{out.get('date', '')}天气：{out.get('condition', '')}，{out.get('temperature_c', '')}°C；{out.get('advice', '')}"
            if name == "calculator" and "result" in out:
                return True, f"- 计算结果：{out.get('expression', '')} = {out['result']}"
            if name == "search" and "hits" in out:
                hits = out.get("hits") or []
                if not hits:
                    return True, f"- 检索「{out.get('query', '')}」未找到相关资料。"
                brief = "；".join(f"《{h.get('title', '')}》{str(h.get('content', ''))[:50]}" for h in hits[:2])
                return True, f"- 检索「{out.get('query', '')}」命中 {len(hits)} 条：{brief}"
            if name == "todo" and "action" in out:
                act = out["action"]
                if act == "add" and isinstance(t := out.get("todo"), dict):
                    return True, f"- 已添加待办 #{t.get('id')}：{t.get('item')}（共 {out.get('total', 0)} 项）"
                if act == "complete" and isinstance(t := out.get("todo"), dict):
                    return True, f"- 已完成待办 #{t.get('id')}：{t.get('item')}"
                if act == "delete" and isinstance(t := out.get("deleted"), dict):
                    return True, f"- 已删除待办 #{t.get('id')}：{t.get('item')}（剩余 {out.get('total', 0)} 项）"
                if act == "list":
                    todos = out.get("todos") or []
                    if not todos:
                        return True, "- 当前暂无待办事项。"
                    items = "；".join(f"#{t.get('id')} [{'x' if t.get('done') else ' '}] {t.get('item')}" for t in todos[:5])
                    return True, f"- 待办共 {out.get('total', len(todos))} 项（未完成 {out.get('pending', 0)}）：{items}"
        return True, f"- {name}：{json.dumps(out, ensure_ascii=False) if isinstance(out, (dict, list)) else out}"

    async def stream_chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, on_chunk: ChunkCallback | None = None) -> LLMResponse:
        t0 = time.perf_counter()
        self.recorded_calls.append({"messages": copy.deepcopy(messages), "tools": copy.deepcopy(tools)})
        if self._script is None:
            resp = self._demo_reply(messages)
        elif not self._script:
            raise RuntimeError("MockLLMClient script exhausted.")
        elif isinstance(item := self._script.pop(0), Exception):
            raise item
        else:
            resp = item(messages, tools) if callable(item) else item
        for i in range(0, len(resp.content), self.chunk_size):
            await _emit_chunk(on_chunk, resp.content[i : i + self.chunk_size])
        if not (resp.usage.total_tokens or resp.usage.prompt_tokens or resp.usage.completion_tokens):
            resp.usage = _estimate_usage(messages, tools, resp.content, resp.tool_calls, resp.reasoning_content)
        resp.duration_ms = resp.duration_ms or round((time.perf_counter() - t0) * 1000, 2)
        return resp

    def _demo_reply(self, messages: list[dict[str, Any]]) -> LLMResponse:
        if messages and messages[-1].get("role") == "tool":
            idx = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") != "tool"), -1)
            trailing = messages[idx + 1 :]
            turn = messages[next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"), -1) + 1 :]
            formatted = [self._fmt_tool(str(m.get("name") or "tool"), m.get("content")) for m in trailing]
            prev_tcs = messages[idx].get("tool_calls") if idx >= 0 and messages[idx].get("role") == "assistant" else []
            if sum(1 for m in turn if m.get("role") == "assistant" and m.get("tool_calls")) == 1 and any(not ok and m.get("name") == "calculator" for m, (ok, _) in zip(trailing, formatted)) and "1 / 0" in json.dumps(prev_tcs):
                return LLMResponse("", [self._call("calculator", {"expression": "(100 + 20) / 4"})], "除零错误已捕获，修正表达式重试。", finish_reason="tool_calls")
            earlier_err = any(not self._fmt_tool("t", m.get("content"))[0] for m in turn[: -len(trailing)] if m.get("role") == "tool")
            header = "上一轮出错后已自动修正恢复，结果如下：" if earlier_err and all(ok for ok, _ in formatted) else ("工具执行返回错误，已安全捕获：" if any(not ok for ok, _ in formatted) else "工具调用已完成，结果如下：")
            return LLMResponse("\n".join([header, *(line for _, line in formatted)]), reasoning_content="整合工具结果生成回复。", finish_reason="stop")

        users = [s for m in messages if m.get("role") == "user" and (s := str(m.get("content") or "").strip())]
        text, prior = (users[-1] if users else ""), users[:-1]
        if prior and any(k in text for k in ("总结", "刚才", "之前", "回顾")):
            return LLMResponse(f"结合此前对话 {'、'.join(f'「{u[:24]}」' for u in prior[-3:])}，针对「{text}」：以上是前面已处理的核心上下文。", reasoning_content="多轮回顾，直接回复。", finish_reason="stop")
        city = _extract_city(text)
        has_w, has_t = "天气" in text, any(k in text.lower() for k in ("待办", "记一下", "todo"))
        item = _extract_todo_item(text)
        if has_w and has_t:
            return LLMResponse("", [self._call("get_weather", {"city": city}), self._call("todo", {"action": "add", "item": item})], f"并行查询{city}天气并新增待办。", finish_reason="tool_calls")
        if any(k in text for k in ("报错", "错误", "故障")):
            return LLMResponse("", [self._call("calculator", {"expression": "1 / 0"})], "演示除零报错与自动恢复。", finish_reason="tool_calls")
        if has_w:
            return LLMResponse("", [self._call("get_weather", {"city": city})], f"查询{city}天气。", finish_reason="tool_calls")
        if (m := _MATH_RE.search(text)) or any(k in text for k in ("计算", "算一下")):
            return LLMResponse("", [self._call("calculator", {"expression": m.group(0).strip() if m else "128 * 45 + 36"})], "调用计算器求值。", finish_reason="tool_calls")
        if any(k in text for k in ("搜索", "查资料", "检索", "知识")):
            q = re.sub(r"^(?:请|帮我)*(?:搜索|查资料|检索|查询|查一下)\s*[:：]?\s*", "", text).strip(" ，,。.?？") or text
            return LLMResponse("", [self._call("search", {"query": q})], f"检索资料：{q}", finish_reason="tool_calls")
        if has_t or "周报" in text:
            tid = max(1, int(m.group(0))) if (m := re.search(r"\d+", text)) else 1
            if any(k in text for k in ("列出", "查看", "有哪些")):
                args: dict[str, Any] = {"action": "list"}
            elif _TODO_ADD_RE.search(text):
                args = {"action": "add", "item": item}
            elif "完成" in text:
                args = {"action": "complete", "todo_id": tid}
            elif "删除" in text:
                args = {"action": "delete", "todo_id": tid}
            else:
                args = {"action": "add", "item": item}
            return LLMResponse("", [self._call("todo", args)], f"操作待办：{args}", finish_reason="tool_calls")
        reply = f"收到！结合前文「{prior[-1][:24]}」，关于「{text}」我已记住上下文，欢迎继续追问或调用工具。" if prior else "你好！当前为离线 Mock 模式，可测试天气、计算、搜索、待办或输入“测试错误”体验自动恢复。"
        return LLMResponse(reply, reasoning_content="无需调用工具，直接回复。", finish_reason="stop")
