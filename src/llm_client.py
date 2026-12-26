"""LLM client abstractions: OpenAI-compatible SSE client and deterministic/interactive Mock client.

Design rationale:
- Built directly on `httpx` with zero agent/LLM SDK bloat so SSE chunking, timeouts,
  retry boundaries, and provider compatibility fallbacks remain completely transparent.
- Retries are strictly forbidden once any text chunk has been streamed to the caller,
  preventing duplicated or garbled partial output on mid-stream network failures.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import math
import random
import re
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from src.parser import RawToolCall

ChunkCallback = Callable[[str], None] | Callable[[str], Awaitable[None]]

_KNOWN_CITIES = ("北京", "上海", "广州", "深圳", "厦门", "杭州", "火星")
_MATH_EXPR_RE = re.compile(
    r"(?:\(\s*)*\d+(?:\.\d+)?(?:\s*\))*(?:\s*[\+\-\*\/]\s*(?:\(\s*)*\d+(?:\.\d+)?(?:\s*\))*)+"
)


@dataclass(slots=True)
class TokenUsage:
    """Token accounting for a single LLM round (exact from API or locally estimated)."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False


@dataclass(slots=True)
class LLMResponse:
    """Aggregated result of one streaming LLM call."""

    content: str
    tool_calls: list[RawToolCall] = field(default_factory=list)
    reasoning_content: str | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    duration_ms: float = 0.0
    retry_count: int = 0
    finish_reason: str | None = None


class BaseLLMClient(ABC):
    """Abstract interface shared by production HTTP and offline mock LLM clients."""

    @abstractmethod
    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_chunk: ChunkCallback | None = None,
    ) -> LLMResponse:
        """Stream one chat completion round and return the assembled response."""

    async def aclose(self) -> None:
        return None


def estimate_tokens(text: str) -> int:
    """Estimate token count locally when an API provider omits streaming usage metadata."""
    if not text:
        return 0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    ascii_chars = len(text) - non_ascii
    # Rough multilingual heuristic: CJK/non-ASCII ~1.5 chars/token, ASCII ~4 chars/token.
    return max(1, math.ceil((non_ascii / 1.5) + (ascii_chars / 4.0)))


def _estimate_usage(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None,
    content: str,
    tool_calls: Sequence[RawToolCall],
    reasoning_content: str | None = None,
) -> TokenUsage:
    prompt_payload = json.dumps(
        {"messages": list(messages), "tools": list(tools) if tools else []},
        ensure_ascii=False,
        default=str,
    )
    prompt_tokens = estimate_tokens(prompt_payload)

    completion_parts: list[str] = []
    if content:
        completion_parts.append(content)
    if reasoning_content:
        completion_parts.append(reasoning_content)
    for tc in tool_calls:
        completion_parts.append(tc.name)
        completion_parts.append(tc.arguments_raw)
    completion_tokens = estimate_tokens("\n".join(completion_parts))

    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        estimated=True,
    )


async def _emit_chunk(on_chunk: ChunkCallback | None, chunk: str) -> None:
    if on_chunk is None or not chunk:
        return
    result = on_chunk(chunk)
    if inspect.isawaitable(result):
        await result


class OpenAICompatibleClient(BaseLLMClient):
    """Streaming client for OpenAI-compatible `/chat/completions` SSE endpoints."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        *,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        retry_base_delay: float = 0.5,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.retry_base_delay = retry_base_delay
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_chunk: ChunkCallback | None = None,
    ) -> LLMResponse:
        start_time = time.perf_counter()
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }

        include_stream_options = True
        attempt = 0
        retry_count = 0

        while True:
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "stream": True,
            }
            if include_stream_options:
                payload["stream_options"] = {"include_usage": True}
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"

            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_call_acc: dict[int, dict[str, Any]] = {}
            finish_reason: str | None = None
            usage: TokenUsage | None = None
            emitted_any_chunk = False

            try:
                async with self._client.stream("POST", url, headers=headers, json=payload) as response:
                    if response.status_code >= 400:
                        body_text = (await response.aread()).decode("utf-8", errors="replace").strip()

                        # Many third-party OpenAI-compatible relays reject `stream_options` with 400.
                        # Retry once without it as a compatibility fallback rather than a failure.
                        if (
                            response.status_code == 400
                            and include_stream_options
                            and "stream_options" in body_text.lower()
                        ):
                            include_stream_options = False
                            continue

                        is_transient = response.status_code == 429 or response.status_code >= 500
                        if is_transient and not emitted_any_chunk and attempt < self.max_retries:
                            delay = self.retry_base_delay * (2**attempt) + random.uniform(0.0, 0.1)
                            retry_count += 1
                            attempt += 1
                            await asyncio.sleep(delay)
                            continue

                        raise httpx.HTTPStatusError(
                            f"LLM API returned HTTP {response.status_code}: {body_text[:300]}",
                            request=response.request,
                            response=response,
                        )

                    async for raw_line in response.aiter_lines():
                        line = raw_line.strip()
                        if not line or line.startswith(":") or not line.startswith("data:"):
                            continue

                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        if data_str == "[DONE]":
                            break

                        try:
                            chunk_obj = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(chunk_obj, dict):
                            continue

                        raw_usage = chunk_obj.get("usage")
                        if isinstance(raw_usage, dict):
                            prompt_t = int(raw_usage.get("prompt_tokens") or 0)
                            completion_t = int(raw_usage.get("completion_tokens") or 0)
                            total_t = int(raw_usage.get("total_tokens") or (prompt_t + completion_t))
                            if total_t > 0 or prompt_t > 0 or completion_t > 0:
                                usage = TokenUsage(
                                    prompt_tokens=prompt_t,
                                    completion_tokens=completion_t,
                                    total_tokens=total_t,
                                    estimated=False,
                                )

                        choices = chunk_obj.get("choices")
                        if not isinstance(choices, list) or not choices:
                            continue
                        choice = choices[0]
                        if not isinstance(choice, dict):
                            continue

                        fr = choice.get("finish_reason")
                        if fr is not None:
                            finish_reason = str(fr)

                        delta = choice.get("delta")
                        if not isinstance(delta, dict):
                            continue

                        delta_reasoning = delta.get("reasoning_content")
                        if isinstance(delta_reasoning, str) and delta_reasoning:
                            reasoning_parts.append(delta_reasoning)

                        delta_content = delta.get("content")
                        if isinstance(delta_content, str) and delta_content:
                            content_parts.append(delta_content)
                            emitted_any_chunk = True
                            await _emit_chunk(on_chunk, delta_content)

                        delta_tool_calls = delta.get("tool_calls")
                        if isinstance(delta_tool_calls, list):
                            for tc_delta in delta_tool_calls:
                                if not isinstance(tc_delta, dict):
                                    continue
                                idx = tc_delta.get("index")
                                if not isinstance(idx, int):
                                    idx = len(tool_call_acc)
                                entry = tool_call_acc.setdefault(
                                    idx,
                                    {"id": "", "name": "", "arguments": []},
                                )
                                tc_id = tc_delta.get("id")
                                if isinstance(tc_id, str) and tc_id and not entry["id"]:
                                    entry["id"] = tc_id

                                fn = tc_delta.get("function")
                                if isinstance(fn, dict):
                                    fn_name = fn.get("name")
                                    if isinstance(fn_name, str) and fn_name:
                                        entry["name"] += fn_name
                                    fn_args = fn.get("arguments")
                                    if isinstance(fn_args, str) and fn_args:
                                        entry["arguments"].append(fn_args)

            except (httpx.TimeoutException, httpx.NetworkError):
                # Never retry once partial text has been emitted to the caller:
                # re-issuing the request would duplicate or garble already-streamed output.
                if not emitted_any_chunk and attempt < self.max_retries:
                    delay = self.retry_base_delay * (2**attempt) + random.uniform(0.0, 0.1)
                    retry_count += 1
                    attempt += 1
                    await asyncio.sleep(delay)
                    continue
                raise

            assembled_tool_calls = [
                RawToolCall(
                    id=tool_call_acc[idx]["id"] or f"call_{idx}",
                    name=tool_call_acc[idx]["name"],
                    arguments_raw="".join(tool_call_acc[idx]["arguments"]),
                )
                for idx in sorted(tool_call_acc)
            ]
            full_content = "".join(content_parts)
            full_reasoning = "".join(reasoning_parts) or None
            if usage is None:
                usage = _estimate_usage(
                    messages,
                    tools,
                    full_content,
                    assembled_tool_calls,
                    full_reasoning,
                )

            return LLMResponse(
                content=full_content,
                tool_calls=assembled_tool_calls,
                reasoning_content=full_reasoning,
                usage=usage,
                duration_ms=round((time.perf_counter() - start_time) * 1000.0, 2),
                retry_count=retry_count,
                finish_reason=finish_reason,
            )


MockScriptItem = (
    LLMResponse
    | Exception
    | Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], LLMResponse]
)


def _extract_city(user_text: str) -> str:
    for city in _KNOWN_CITIES:
        if city in user_text:
            return city
    return "北京"


def _extract_math_expression(user_text: str) -> str | None:
    match = _MATH_EXPR_RE.search(user_text)
    if not match:
        return None
    expr = match.group(0).strip()
    return expr or None


def _extract_search_query(user_text: str) -> str:
    cleaned = re.sub(
        r"^(?:请|帮我|帮忙|麻烦)*(?:搜索|查一下资料|查资料|检索|查一下|查询)(?:一下|关于)?\s*[:：]?\s*",
        "",
        user_text.strip(),
    )
    cleaned = cleaned.strip(" ，,。.;；!！?？")
    return cleaned or user_text.strip()


def _extract_todo_item(user_text: str) -> str:
    patterns = (
        r"把(.+?)(?:加入|添加到|记入|写进)待办",
        r"(?:记一下|添加待办|新增待办|记录待办|加个待办|todo)\s*[:：]?\s*(.+)",
        r"待办(?:事项)?\s*[:：]\s*(.+)",
    )
    for pattern in patterns:
        match = re.search(pattern, user_text, re.IGNORECASE)
        if match:
            candidate = match.group(1).strip(" ，,。.;；!！?？")
            if candidate:
                return candidate
    cleaned = user_text.strip(" ，,。.;；!！?？")
    return cleaned or "跟进待办事项"


def _extract_todo_id(user_text: str) -> int:
    match = re.search(r"(\d+)", user_text)
    if match:
        value = int(match.group(1))
        if value > 0:
            return value
    return 1


def _parse_tool_payload(raw_content: Any) -> dict[str, Any] | None:
    if not isinstance(raw_content, str):
        return None
    try:
        decoded = json.loads(raw_content)
    except json.JSONDecodeError:
        return None
    return decoded if isinstance(decoded, dict) else None


def _format_tool_summary(tool_name: str, raw_content: Any) -> str:
    payload = _parse_tool_payload(raw_content)
    if payload is None:
        return f"- {tool_name}：{str(raw_content).strip()[:200]}"

    if payload.get("ok") is False:
        err_type = payload.get("error_type") or "error"
        err_msg = payload.get("error") or payload.get("error_message") or "未知错误"
        return f"- {tool_name} 执行失败（{err_type}）：{err_msg}"

    # ToolExecutionResult.to_tool_message_content() wraps tool outputs under "result".
    if "result" in payload:
        output = payload["result"]
    elif "output" in payload:
        output = payload["output"]
    else:
        output = payload

    if isinstance(output, dict):
        if tool_name == "get_weather":
            city = output.get("city", "目标城市")
            date_str = output.get("date") or "今天"
            condition = output.get("condition") or output.get("weather") or "晴"
            temp_c = output.get("temperature_c")
            low_c = output.get("low_c")
            high_c = output.get("high_c")
            advice = output.get("advice") or output.get("suggestion") or ""
            parts = [f"{city}（{date_str}）：{condition}"]
            if temp_c is not None:
                if low_c is not None and high_c is not None:
                    parts.append(f"{temp_c}°C（{low_c}~{high_c}°C）")
                else:
                    parts.append(f"{temp_c}°C")
            elif output.get("temperature") is not None:
                parts.append(f"气温 {output['temperature']}")
            if advice:
                parts.append(str(advice))
            return "- " + "，".join(parts)

        if tool_name == "calculator":
            expr = output.get("expression", "")
            result = output.get("result", output)
            return f"- 计算结果：{expr} = {result}" if expr else f"- 计算结果：{result}"

        if tool_name == "todo":
            action = output.get("action")
            total = output.get("total")
            if action == "add" and isinstance(output.get("todo"), dict):
                item_obj = output["todo"]
                suffix = f"（当前共 {total} 项）" if total is not None else ""
                return f"- 已新增待办 #{item_obj.get('id', '?')}：{item_obj.get('item', '')}{suffix}"
            if action == "complete" and isinstance(output.get("todo"), dict):
                item_obj = output["todo"]
                return f"- 已完成待办 #{item_obj.get('id', '?')}：{item_obj.get('item', '')}"
            if action == "delete" and isinstance(output.get("deleted"), dict):
                item_obj = output["deleted"]
                suffix = f"（剩余 {total} 项）" if total is not None else ""
                return f"- 已删除待办 #{item_obj.get('id', '?')}：{item_obj.get('item', '')}{suffix}"

            items = output.get("todos") if "todos" in output else output.get("items")
            if isinstance(items, list):
                if not items:
                    return "- 当前待办列表为空。"
                rendered = "；".join(
                    f"#{it.get('id', idx + 1)} [{'已完成' if it.get('done') or it.get('completed') else '未完成'}] "
                    f"{it.get('item') or it.get('title') or it}"
                    if isinstance(it, dict)
                    else str(it)
                    for idx, it in enumerate(items)
                )
                pending = output.get("pending")
                meta = (
                    f"（共 {total} 项，待完成 {pending} 项）"
                    if total is not None and pending is not None
                    else ""
                )
                return f"- 待办列表{meta}：{rendered}"
            if output.get("message"):
                return f"- 待办更新：{output['message']}"

        if tool_name == "search":
            hits = output.get("hits") if "hits" in output else output.get("results")
            if isinstance(hits, list):
                if not hits:
                    return "- 未检索到匹配的资料。"
                titles = []
                for entry in hits[:3]:
                    if isinstance(entry, dict):
                        title = entry.get("title") or entry.get("topic") or "资料"
                        titles.append(f"《{title}》")
                    else:
                        titles.append(str(entry))
                return "- 检索命中：" + "、".join(titles)

        return f"- {tool_name}：{json.dumps(output, ensure_ascii=False)}"

    return f"- {tool_name}：{output}"


class MockLLMClient(BaseLLMClient):
    """Offline LLM client supporting deterministic scripted tests and interactive CLI demos."""

    def __init__(
        self,
        script: Sequence[MockScriptItem] | None = None,
        *,
        chunk_size: int = 8,
        chunk_delay_seconds: float = 0.0,
    ) -> None:
        self._script: deque[MockScriptItem] | None = deque(script) if script is not None else None
        self.chunk_size = max(1, chunk_size)
        self.chunk_delay_seconds = max(0.0, chunk_delay_seconds)
        self.recorded_calls: list[dict[str, Any]] = []
        self._call_seq = 0

    def _next_call_id(self) -> str:
        self._call_seq += 1
        return f"call_mock_{self._call_seq}"

    async def _stream_text(self, text: str, on_chunk: ChunkCallback | None) -> None:
        if not text:
            return
        for start in range(0, len(text), self.chunk_size):
            await _emit_chunk(on_chunk, text[start : start + self.chunk_size])
            if self.chunk_delay_seconds > 0:
                await asyncio.sleep(self.chunk_delay_seconds)

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_chunk: ChunkCallback | None = None,
    ) -> LLMResponse:
        start_time = time.perf_counter()
        self.recorded_calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(tools) if tools is not None else None,
            }
        )

        if self._script is not None:
            if not self._script:
                raise RuntimeError("MockLLMClient script exhausted: no more scripted items.")
            item = self._script.popleft()
            if isinstance(item, Exception):
                raise item
            resp = item(messages, tools) if callable(item) else item
            await self._stream_text(resp.content, on_chunk)
            if (
                resp.usage.total_tokens == 0
                and resp.usage.prompt_tokens == 0
                and resp.usage.completion_tokens == 0
            ):
                resp.usage = _estimate_usage(
                    messages,
                    tools,
                    resp.content,
                    resp.tool_calls,
                    resp.reasoning_content,
                )
            if resp.duration_ms == 0.0:
                resp.duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            return resp

        resp = self._build_interactive_response(messages)
        await self._stream_text(resp.content, on_chunk)
        resp.usage = _estimate_usage(
            messages,
            tools,
            resp.content,
            resp.tool_calls,
            resp.reasoning_content,
        )
        resp.duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        return resp

    def _build_interactive_response(self, messages: list[dict[str, Any]]) -> LLMResponse:
        if messages and messages[-1].get("role") == "tool":
            return self._handle_tool_results(messages)
        return self._handle_user_message(messages)

    def _handle_user_message(self, messages: list[dict[str, Any]]) -> LLMResponse:
        user_messages = [
            str(msg.get("content") or "").strip()
            for msg in messages
            if msg.get("role") == "user" and str(msg.get("content") or "").strip()
        ]
        user_text = user_messages[-1] if user_messages else ""
        prior_users = user_messages[:-1]
        lower_text = user_text.lower()

        # 0. Pure contextual follow-up / summary: reference prior turns directly before
        # matching tool keywords so recaps like "总结一下刚才查的天气和待办" do not re-call tools.
        if prior_users and any(k in user_text for k in ("总结", "刚才", "之前", "回顾", "前面")):
            prev_summary = "、".join(f"「{msg[:30]}」" for msg in prior_users[-3:])
            reply = (
                f"好的，结合你此前在本次会话中提到的 {prev_summary}，"
                f"针对你现在的请求「{user_text}」：以上是我们前面沟通与处理的核心上下文。"
                "如果你需要在此基础上继续计算、查天气、检索资料或更新待办，请直接告诉我。"
            )
            return LLMResponse(
                content=reply,
                reasoning_content="检测到多轮上下文追问/回顾请求，直接结合先前轮次生成中文回复，不重复触发工具。",
                finish_reason="stop",
            )

        has_weather = "天气" in user_text
        has_todo_trigger = any(k in lower_text for k in ("待办", "记一下", "todo"))

        # 1. Parallel tool call demo: weather + todo in a single round.
        if has_weather and has_todo_trigger:
            city = _extract_city(user_text)
            item = _extract_todo_item(user_text)
            return LLMResponse(
                content="",
                tool_calls=[
                    RawToolCall(
                        id=self._next_call_id(),
                        name="get_weather",
                        arguments_raw=json.dumps({"city": city}, ensure_ascii=False),
                    ),
                    RawToolCall(
                        id=self._next_call_id(),
                        name="todo",
                        arguments_raw=json.dumps({"action": "add", "item": item}, ensure_ascii=False),
                    ),
                ],
                reasoning_content=f"用户同时需要查询{city}天气并新增待办，二者相互独立，并行发起两个工具调用。",
                finish_reason="tool_calls",
            )

        # 2. Intentional error + recovery demo.
        if any(k in user_text for k in ("报错", "测试错误", "故障")):
            return LLMResponse(
                content="",
                tool_calls=[
                    RawToolCall(
                        id=self._next_call_id(),
                        name="calculator",
                        arguments_raw=json.dumps({"expression": "1 / 0"}, ensure_ascii=False),
                    )
                ],
                reasoning_content="演示工具异常处理与恢复流程：先触发除零错误（1 / 0），再依据结构化错误修正重试。",
                finish_reason="tool_calls",
            )

        # 3. Weather lookup.
        if has_weather:
            city = _extract_city(user_text)
            return LLMResponse(
                content="",
                tool_calls=[
                    RawToolCall(
                        id=self._next_call_id(),
                        name="get_weather",
                        arguments_raw=json.dumps({"city": city}, ensure_ascii=False),
                    )
                ],
                reasoning_content=f"需要查询{city}天气，调用 get_weather 工具。",
                finish_reason="tool_calls",
            )

        # 4. Arithmetic calculation.
        math_expr = _extract_math_expression(user_text)
        if math_expr is not None or any(k in user_text for k in ("计算", "算一下")):
            expr = math_expr or "128 * 45 + 36"
            return LLMResponse(
                content="",
                tool_calls=[
                    RawToolCall(
                        id=self._next_call_id(),
                        name="calculator",
                        arguments_raw=json.dumps({"expression": expr}, ensure_ascii=False),
                    )
                ],
                reasoning_content=f"检测到数学计算需求，调用 calculator 计算表达式 {expr}。",
                finish_reason="tool_calls",
            )

        # 5. Knowledge / web search.
        if any(k in user_text for k in ("搜索", "查资料", "检索", "知识")):
            query = _extract_search_query(user_text)
            return LLMResponse(
                content="",
                tool_calls=[
                    RawToolCall(
                        id=self._next_call_id(),
                        name="search",
                        arguments_raw=json.dumps({"query": query}, ensure_ascii=False),
                    )
                ],
                reasoning_content=f"需要检索资料，调用 search 工具查询：{query}。",
                finish_reason="tool_calls",
            )

        # 6. Session todo management.
        if any(k in lower_text for k in ("待办", "todo", "周报")):
            if any(k in user_text for k in ("列出", "查看", "有哪些")):
                args: dict[str, Any] = {"action": "list"}
            elif "完成" in user_text:
                args = {"action": "complete", "todo_id": _extract_todo_id(user_text)}
            else:
                args = {"action": "add", "item": _extract_todo_item(user_text)}
            return LLMResponse(
                content="",
                tool_calls=[
                    RawToolCall(
                        id=self._next_call_id(),
                        name="todo",
                        arguments_raw=json.dumps(args, ensure_ascii=False),
                    )
                ],
                reasoning_content=f"需要操作当前会话待办，调用 todo 工具：{args}。",
                finish_reason="tool_calls",
            )

        # 7. Pure dialogue or multi-turn contextual follow-up.
        if prior_users:
            prev_summary = "、".join(f"「{msg[:30]}」" for msg in prior_users[-2:])
            reply = (
                f"收到！结合你此前在本次会话中提到的 {prev_summary}，"
                f"针对你现在的补充「{user_text}」：我已记住上下文，"
                "你可以继续追问细节，或让我调用计算器、天气查询、资料检索与待办工具来协助处理。"
            )
        else:
            reply = (
                f"你好！关于「{user_text or '你的问题'}」，当前正运行在离线 Mock 演示模式。"
                "你可以试试询问天气、数学计算、检索知识、管理待办，或者输入“测试错误”体验自动容错恢复。"
            )

        return LLMResponse(
            content=reply,
            reasoning_content="无需调用外部工具，直接结合上下文生成简洁中文回复。",
            finish_reason="stop",
        )

    def _handle_tool_results(self, messages: list[dict[str, Any]]) -> LLMResponse:
        # Collect all consecutive trailing tool messages from the latest execution round.
        trailing_tools: list[dict[str, Any]] = []
        idx = len(messages) - 1
        while idx >= 0 and messages[idx].get("role") == "tool":
            trailing_tools.append(messages[idx])
            idx -= 1
        trailing_tools.reverse()

        # Count how many tool rounds have already run since the latest user message.
        last_user_idx = -1
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                last_user_idx = i
                break

        turn_messages = messages[last_user_idx + 1 :] if last_user_idx >= 0 else messages
        assistant_tool_rounds = sum(
            1 for m in turn_messages if m.get("role") == "assistant" and m.get("tool_calls")
        )

        # Find the assistant tool_calls message immediately preceding the trailing tool results
        # so we can inspect original arguments (e.g., detecting the intentional "1 / 0" call).
        prev_assistant_calls: dict[str, dict[str, Any]] = {}
        if idx >= 0 and messages[idx].get("role") == "assistant":
            for tc in messages[idx].get("tool_calls") or []:
                if isinstance(tc, dict) and tc.get("id"):
                    prev_assistant_calls[str(tc["id"])] = tc

        # Auto-recover on the first failed round when hitting the intentional "1 / 0" demo error.
        if assistant_tool_rounds == 1:
            for tmsg in trailing_tools:
                payload = _parse_tool_payload(tmsg.get("content"))
                if payload and payload.get("ok") is False:
                    tool_name = str(tmsg.get("name") or "")
                    call_id = str(tmsg.get("tool_call_id") or "")
                    orig_args = (
                        prev_assistant_calls.get(call_id, {})
                        .get("function", {})
                        .get("arguments", "")
                    )
                    if tool_name == "calculator" and "1 / 0" in str(orig_args):
                        return LLMResponse(
                            content="",
                            tool_calls=[
                                RawToolCall(
                                    id=self._next_call_id(),
                                    name="calculator",
                                    arguments_raw=json.dumps(
                                        {"expression": "(100 + 20) / 4"},
                                        ensure_ascii=False,
                                    ),
                                )
                            ],
                            reasoning_content=(
                                "上一轮 calculator 因除零表达式 1 / 0 返回结构化错误，"
                                "已自动修正为合法表达式 (100 + 20) / 4 并重新调用。"
                            ),
                            finish_reason="tool_calls",
                        )

        # Check whether an earlier round in this same turn encountered an error before recovery.
        earlier_tool_msgs = [
            m
            for m in turn_messages[: len(turn_messages) - len(trailing_tools)]
            if m.get("role") == "tool"
        ]
        had_earlier_error = any(
            (_parse_tool_payload(m.get("content")) or {}).get("ok") is False
            for m in earlier_tool_msgs
        )

        summaries = [
            _format_tool_summary(str(tmsg.get("name") or "tool"), tmsg.get("content"))
            for tmsg in trailing_tools
        ]
        any_failed = any(
            (_parse_tool_payload(tmsg.get("content")) or {}).get("ok") is False
            for tmsg in trailing_tools
        )

        if had_earlier_error and not any_failed:
            header = "上一轮工具调用返回了结构化错误，我已自动修正参数并完成恢复，结果如下："
        elif any_failed:
            header = "工具执行返回了结构化错误，已安全捕获而未中断会话，详情如下："
        else:
            header = "已为你完成工具调用，结果汇总如下："

        reply = "\n".join([header, *summaries])
        return LLMResponse(
            content=reply,
            reasoning_content="所有工具结果已收集完毕，整合为简洁清晰的中文最终回复。",
            finish_reason="stop",
        )
