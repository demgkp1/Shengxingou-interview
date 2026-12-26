"""Tool registry, lightweight JSON Schema validation, safe execution, and built-in tools.

Design rationale:
- Pure-stdlib schema validation avoids heavyweight dependencies while catching common
  LLM tool-calling mistakes (missing required keys, wrong types, bool-as-int traps,
  disallowed extra keys, invalid enum values) before invoking handlers.
- All execution errors (parse, missing tool, validation, timeout, runtime exceptions)
  are converted into structured ``ToolExecutionResult`` objects instead of crashing
  the turn, allowing the LLM to self-correct on the next round.
- Only idempotent tools are retried on transient failure; non-idempotent side-effect
  tools (such as ``todo``) never retry blindly to prevent duplicate writes.
- Independent tool calls within one round execute concurrently via ``asyncio.gather``
  while strictly preserving input order for OpenAI-compatible ``role="tool"`` messages.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import json
import math
import operator
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from src.memory import MemoryStore
    from src.parser import ToolCallRequest
    from src.session import SessionData


# ---------------------------------------------------------------------------
# Core Data Models
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ToolContext:
    """Shared per-turn context injected into every tool handler."""

    session: SessionData
    memory_store: MemoryStore | None = None
    user_id: str = "default"
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass(slots=True)
class ToolSpec:
    """Declarative metadata and handler binding for a registered tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], ToolContext], Any]  # sync or async
    idempotent: bool = True
    timeout_seconds: float | None = None


@dataclass(slots=True)
class ToolExecutionResult:
    """Structured result of executing a single ``ToolCallRequest``."""

    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any] | None
    ok: bool
    output: Any = None
    error_type: str | None = None  # "parse_error" | "not_found" | "validation_error" | "timeout" | "runtime_error"
    error_message: str | None = None
    duration_ms: float = 0.0
    retry_count: int = 0

    def to_tool_message_content(self) -> str:
        """Render a compact JSON payload suitable for ``role="tool"`` messages."""
        if self.ok:
            payload: dict[str, Any] = {
                "ok": True,
                "tool": self.tool_name,
                "result": self.output,
            }
        else:
            payload = {
                "ok": False,
                "tool": self.tool_name,
                "error_type": self.error_type,
                "error": self.error_message,
                "hint": "请检查错误信息，修正参数或更换策略。",
            }
        return json.dumps(payload, ensure_ascii=False, default=str)


# ---------------------------------------------------------------------------
# Lightweight JSON Schema Validator (pure stdlib)
# ---------------------------------------------------------------------------


def _matches_json_type(value: Any, expected: str) -> bool:
    """Check Python value against a JSON Schema primitive/container type."""
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        # Guard against Python's `bool` subclassing `int`.
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return True


def _enum_contains(enum_values: list[Any], value: Any) -> bool:
    """Membership test that prevents Python's ``True == 1`` / ``False == 0`` bleed."""
    for candidate in enum_values:
        if isinstance(value, bool) != isinstance(candidate, bool):
            continue
        if value == candidate:
            return True
    return False


def validate_arguments(arguments: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    """Validate tool call arguments against a lightweight JSON Schema object.

    Returns a list of human-readable error strings; an empty list indicates valid input.
    """
    if not isinstance(arguments, dict):
        return [f"参数必须是 JSON 对象（dict），实际类型为 {type(arguments).__name__}"]

    errors: list[str] = []
    properties: dict[str, Any] = schema.get("properties", {})
    required: list[str] = schema.get("required", [])

    for req_key in required:
        if req_key not in arguments:
            errors.append(f"缺少必填参数 '{req_key}'")
        elif arguments[req_key] is None:
            errors.append(f"必填参数 '{req_key}' 不能为 null")

    if schema.get("additionalProperties") is False:
        for key in arguments:
            if key not in properties:
                errors.append(f"不允许的未知参数 '{key}'")

    for key, value in arguments.items():
        if key not in properties:
            continue
        if value is None:
            # Required-key None is already reported above; allow omitted/null optional fields
            # that OpenAI-compatible models frequently emit for unused parameters.
            continue

        prop_schema = properties[key]
        if not isinstance(prop_schema, dict):
            continue

        expected_type = prop_schema.get("type")
        type_valid = True
        if isinstance(expected_type, str):
            type_valid = _matches_json_type(value, expected_type)
            if not type_valid:
                errors.append(
                    f"参数 '{key}' 类型错误：期望 {expected_type}，实际为 {type(value).__name__}"
                )
        elif isinstance(expected_type, list):
            type_valid = any(
                isinstance(t, str) and _matches_json_type(value, t) for t in expected_type
            )
            if not type_valid:
                allowed = "/".join(str(t) for t in expected_type)
                errors.append(
                    f"参数 '{key}' 类型错误：期望 {allowed}，实际为 {type(value).__name__}"
                )

        if type_valid and "enum" in prop_schema:
            allowed_values = prop_schema["enum"]
            if isinstance(allowed_values, list) and not _enum_contains(allowed_values, value):
                errors.append(
                    f"参数 '{key}' 取值无效：{value!r}，允许值为 {allowed_values!r}"
                )

    return errors


# ---------------------------------------------------------------------------
# Tool Registry & Execution Engine
# ---------------------------------------------------------------------------


def _is_async_handler(handler: Callable[..., Any]) -> bool:
    """Detect async functions, functools.partial of async functions, and async callables."""
    if inspect.iscoroutinefunction(handler):
        return True
    call_attr = getattr(handler, "__call__", None)
    return inspect.iscoroutinefunction(call_attr)


class ToolRegistry:
    """Central registry responsible for OpenAI schema export and resilient execution."""

    def __init__(
        self,
        *,
        default_timeout_seconds: float = 5.0,
        default_max_retries: int = 1,
    ) -> None:
        self.default_timeout_seconds = default_timeout_seconds
        self.default_max_retries = max(0, default_max_retries)
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        """Register or replace a tool specification by name."""
        if not spec.name or not spec.name.strip():
            raise ValueError("ToolSpec.name 不能为空")
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def list_specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def to_openai_tools(self) -> list[dict[str, Any]]:
        """Export registered tools in OpenAI Chat Completions ``tools`` format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self._specs.values()
        ]

    async def execute_one(
        self,
        call: ToolCallRequest,
        ctx: ToolContext,
    ) -> ToolExecutionResult:
        """Validate and execute a single tool call, never propagating unhandled exceptions."""
        start = time.perf_counter()

        if call.parse_error is not None:
            return ToolExecutionResult(
                tool_call_id=call.id,
                tool_name=call.name,
                arguments=call.arguments,
                ok=False,
                error_type="parse_error",
                error_message=call.parse_error,
                duration_ms=round((time.perf_counter() - start) * 1000, 2),
                retry_count=0,
            )

        spec = self._specs.get(call.name)
        if spec is None:
            available = ", ".join(self._specs.keys()) or "(无可用工具)"
            return ToolExecutionResult(
                tool_call_id=call.id,
                tool_name=call.name,
                arguments=call.arguments,
                ok=False,
                error_type="not_found",
                error_message=f"未找到工具 '{call.name}'，当前可用工具: {available}",
                duration_ms=round((time.perf_counter() - start) * 1000, 2),
                retry_count=0,
            )

        validation_errors = validate_arguments(
            call.arguments,  # type: ignore[arg-type]
            spec.parameters,
        )
        if validation_errors:
            return ToolExecutionResult(
                tool_call_id=call.id,
                tool_name=call.name,
                arguments=call.arguments,
                ok=False,
                error_type="validation_error",
                error_message="; ".join(validation_errors),
                duration_ms=round((time.perf_counter() - start) * 1000, 2),
                retry_count=0,
            )

        args: dict[str, Any] = call.arguments  # guaranteed dict by validate_arguments
        timeout = (
            spec.timeout_seconds
            if spec.timeout_seconds is not None
            else self.default_timeout_seconds
        )
        # Non-idempotent side-effect tools (e.g. `todo`) must never be blindly retried
        # because a failure/timeout after the mutation would cause duplicate writes.
        max_retries = self.default_max_retries if spec.idempotent else 0
        is_async = _is_async_handler(spec.handler)

        for attempt in range(max_retries + 1):
            try:
                if is_async:
                    output = await asyncio.wait_for(
                        spec.handler(args, ctx),
                        timeout=timeout,
                    )
                else:
                    output = await asyncio.wait_for(
                        asyncio.to_thread(spec.handler, args, ctx),
                        timeout=timeout,
                    )
                return ToolExecutionResult(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    arguments=args,
                    ok=True,
                    output=output,
                    duration_ms=round((time.perf_counter() - start) * 1000, 2),
                    retry_count=attempt,
                )
            except asyncio.TimeoutError:
                if attempt < max_retries:
                    await asyncio.sleep(0.1 * (2**attempt))
                    continue
                return ToolExecutionResult(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    arguments=args,
                    ok=False,
                    error_type="timeout",
                    error_message=f"工具 '{call.name}' 执行超时（超过 {timeout:g} 秒）",
                    duration_ms=round((time.perf_counter() - start) * 1000, 2),
                    retry_count=attempt,
                )
            except Exception as exc:
                if attempt < max_retries:
                    await asyncio.sleep(0.1 * (2**attempt))
                    continue
                return ToolExecutionResult(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    arguments=args,
                    ok=False,
                    error_type="runtime_error",
                    error_message=str(exc) or exc.__class__.__name__,
                    duration_ms=round((time.perf_counter() - start) * 1000, 2),
                    retry_count=attempt,
                )

        # Unreachable because the loop always returns on its final iteration.
        return ToolExecutionResult(
            tool_call_id=call.id,
            tool_name=call.name,
            arguments=args,
            ok=False,
            error_type="runtime_error",
            error_message="工具执行意外中断",
            duration_ms=round((time.perf_counter() - start) * 1000, 2),
            retry_count=max_retries,
        )

    async def execute_batch(
        self,
        calls: list[ToolCallRequest],
        ctx: ToolContext,
    ) -> list[ToolExecutionResult]:
        """Run all independent tool calls concurrently and preserve input ordering."""
        if not calls:
            return []
        return list(await asyncio.gather(*(self.execute_one(c, ctx) for c in calls)))


# ---------------------------------------------------------------------------
# Built-in Tool 1: Safe AST Calculator
# ---------------------------------------------------------------------------

_MAX_EXPRESSION_LEN = 500
_MAX_AST_NODES = 200
_MAX_EXPONENT = 1000
_MAX_POW_RESULT_BITS = 10000

_BINARY_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_sqrt(x: int | float) -> float:
    if x < 0:
        raise ValueError(f"sqrt 参数不能为负数: {x}")
    return math.sqrt(x)


def _safe_round(*args: int | float) -> int | float:
    if len(args) == 1:
        return round(args[0])
    if len(args) == 2:
        ndigits = args[1]
        if not isinstance(ndigits, int) or isinstance(ndigits, bool):
            raise ValueError("round 的第二个参数必须是整数")
        return round(args[0], ndigits)
    raise ValueError("round 仅接受 1 或 2 个参数")


def _safe_min(*args: int | float) -> int | float:
    if not args:
        raise ValueError("min 至少需要 1 个参数")
    return args[0] if len(args) == 1 else min(args)


def _safe_max(*args: int | float) -> int | float:
    if not args:
        raise ValueError("max 至少需要 1 个参数")
    return args[0] if len(args) == 1 else max(args)


def _safe_abs(x: int | float) -> int | float:
    return abs(x)


_SAFE_MATH_FUNCS: dict[str, Callable[..., int | float]] = {
    "abs": _safe_abs,
    "round": _safe_round,
    "min": _safe_min,
    "max": _safe_max,
    "sqrt": _safe_sqrt,
}


def _eval_math_node(node: ast.AST) -> int | float:
    """Recursively evaluate an allowlisted arithmetic AST node without ``eval()``."""
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError(f"不支持的常量类型: {type(node.value).__name__}")

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"不支持的一元运算符: {type(node.op).__name__}")
        return op_fn(_eval_math_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        op_fn = _BINARY_OPS.get(op_type)
        if op_fn is None:
            raise ValueError(f"不支持的二元运算符: {op_type.__name__}")

        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)

        if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise ValueError("除数不能为零")

        if op_type is ast.Pow:
            if abs(right) > _MAX_EXPONENT:
                raise ValueError(f"指数绝对值过大（{right}），上限为 {_MAX_EXPONENT}")
            if left == 0 and right < 0:
                raise ValueError("0 的负指数幂无定义（除数为零）")
            if (
                isinstance(left, int)
                and isinstance(right, int)
                and right > 0
                and abs(left) > 1
                and left.bit_length() * right > _MAX_POW_RESULT_BITS
            ):
                raise ValueError("幂运算结果超出安全位数限制")

        try:
            result = op_fn(left, right)
        except ZeroDivisionError as exc:
            raise ValueError("除数不能为零") from exc
        except OverflowError as exc:
            raise ValueError("数值运算溢出") from exc

        if isinstance(result, complex):
            raise ValueError("不支持复数运算结果")
        if isinstance(result, float) and not math.isfinite(result):
            raise ValueError("数值运算溢出（非有限浮点数）")
        return result

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_MATH_FUNCS:
            func_name = node.func.id if isinstance(node.func, ast.Name) else type(node.func).__name__
            raise ValueError(f"不允许调用函数 '{func_name}'，仅支持: {', '.join(_SAFE_MATH_FUNCS)}")
        if node.keywords:
            raise ValueError("数学函数调用不支持关键字参数")
        eval_args = [_eval_math_node(arg) for arg in node.args]
        try:
            result = _SAFE_MATH_FUNCS[node.func.id](*eval_args)
        except TypeError as exc:
            raise ValueError(f"函数 '{node.func.id}' 参数数量或类型错误: {exc}") from exc
        if isinstance(result, float) and not math.isfinite(result):
            raise ValueError("数值运算结果无效")
        return result

    raise ValueError(f"不允许的表达式语法节点: {type(node).__name__}")


def _evaluate_math_expression(expression: str) -> int | float:
    cleaned = expression.strip()
    if not cleaned:
        raise ValueError("数学表达式不能为空")
    if len(cleaned) > _MAX_EXPRESSION_LEN:
        raise ValueError(f"数学表达式过长（上限 {_MAX_EXPRESSION_LEN} 字符）")

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"数学表达式语法错误: {exc.msg}") from exc

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > _MAX_AST_NODES:
        raise ValueError(f"数学表达式过于复杂（节点数上限 {_MAX_AST_NODES}）")

    return _eval_math_node(tree)


def _handle_calculator(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    del ctx
    expression = args["expression"]
    value = _evaluate_math_expression(expression)
    return {
        "expression": expression.strip(),
        "result": value,
    }


# ---------------------------------------------------------------------------
# Built-in Tool 2: Bilingual Mock Knowledge Search
# ---------------------------------------------------------------------------

_VERBOSE_ARCHITECTURE_DOC = (
    "【生产级 Agent Runtime 长上下文与高可靠工程实践详解（长文档参考）】\n"
    "1. Runtime 主循环与停止条件设计：\n"
    "在生产级 Agent 系统中，主循环（Agent Loop）不能是无界的 while True，必须具备显式的 max_rounds 护栏、"
    "单轮工具执行超时、LLM 请求指数退避重试以及结构化 Trace 事件流。每一轮迭代遵循"
    "「上下文拼装 -> 流式 LLM 推理 -> 响应解析（分离 thought 与 tool_calls）-> 并发工具调度 -> 结果回填与截断 -> 会话落盘」"
    "的闭环。当模型产生参数格式错误、幻觉工具名或业务校验异常时，运行时不直接抛异常中断用户请求，而是将包含 error_type、error 与 hint "
    "的紧凑 JSON 写回 role='tool' 消息，使模型能在下一轮中依据反馈自我修复参数或切换策略。\n\n"
    "2. KV Cache 友好与 Prefix 稳定性优化：\n"
    "大模型推理服务的 Prompt Caching（KV Cache 复用）高度依赖消息前缀的字节级稳定性。工程上应将静态 System Prompt 置于消息列表首位，"
    "不要在 System Prompt 中拼接高频变化的毫秒级时间戳或随机 UUID；跨会话召回的长期记忆（Memory）应当在用户回合开始前一次性召回并固定注入，"
    "确保同一回合内多次工具调用循环共享完全一致的前缀，从而显著降低首字延迟（TTFT）并节省 40%~70% 的输入 Token 费用。\n\n"
    "3. 上下文窗口管理、工具输出截断与分组压缩：\n"
    "工具返回的原始响应（例如全文检索、日志片段、HTML 抓取）极易膨胀并挤占历史对话空间。上下文管理器必须在工具结果写入会话之前执行长度守门"
    "（如 max_tool_output_chars 截断并附带截断提示），同时在总估算 Token 逼近窗口上限时按「完整交互组」淘汰早期轮次——"
    "切忌将 assistant(tool_calls) 与其对应的 role='tool' 消息拆散，否则 OpenAI 兼容接口会直接返回 400 参数校验失败。"
    "被淘汰的历史对话可压缩为结构化摘要（Summary）沉淀到会话元数据中，兼顾长程任务记忆与可控成本。\n\n"
    "4. 工具并发调度、幂等边界与状态隔离：\n"
    "单轮中模型可能同时发出多个相互独立的工具调用（如同时查询多个城市天气、并行搜索多份文档与执行公式计算）。运行时应通过 asyncio.gather "
    "实现真正并发，减少端到端等待时间，并严格按照模型原始 tool_call_id 顺序回填结果。对于只读幂等工具（search、get_weather、calculator），"
    "可以在超时或瞬时异常时执行有限次数的指数退避重试；而对于具有写副作用的非幂等工具（如 todo 增删改、下单、发邮件），则必须将重试次数锁定为 0，"
    "并使用会话级异步锁（asyncio.Lock）保护共享状态，防止并发写入竞态或重复落库。不同 session_id 的消息历史与待办列表天然隔离，"
    "配合原子写盘（write temp + os.replace）避免进程异常退出时留下半截损坏 JSON 文件。\n\n"
    "5. 可观测性、审计追踪与自动化评测：\n"
    "完善的 TraceLogger 应将每次 llm_call、tool_call、context_compress、memory_recall 与 final 事件以 JSONL 落盘，"
    "记录耗时（duration_ms）、估算/真实 Token 消耗、重试次数、是否截断与错误分类。基于这些结构化轨迹，研发团队既可以在终端直观复盘单次调用链路，"
    "也能构建自动化回归评测集，对工具调用准确率、并行效率、错误恢复能力、长文档截断稳定性以及多会话隔离性进行持续量化验证。\n\n"
    "6. 流式输出（SSE）解析与多厂商兼容：\n"
    "不同 OpenAI 兼容网关在流式输出（Server-Sent Events）时对 tool_calls 增量片段的拆包策略存在显著差异："
    "有的服务端在首帧仅返回 tool_call id 与 function.name，后续分片再逐步流式吐出 arguments JSON 字符串；"
    "也有模型将思考过程放在 reasoning_content 字段，或者在纯文本 content 中以 <think>...</think> 标签输出推理轨迹。"
    "因此解析器（Parser）必须按 tool_call index 增量拼接 arguments，对最终 JSON 执行容错解析，并将解析失败包装为 parse_error 回传给工具执行层，"
    "而不能在流式回调中直接抛异常导致整个用户会话崩溃。\n\n"
    "7. 安全边界、沙箱约束与长文本截断测试说明：\n"
    "所有暴露给大模型的工具都应遵循最小权限原则与严格输入校验。例如数学计算器绝不允许调用 Python 内置 eval() 或 exec()，"
    "而应基于 ast.parse 构建白名单语法树求值器，显式限制运算符种类、函数白名单、表达式长度、AST 节点数量以及幂运算指数上限，"
    "防止模型被提示词注入后执行任意代码或触发大数内存耗尽（DoS）。同样地，文件读写与网络访问工具应绑定目录白名单与超时保护。"
    "此外，针对长文本输出截断（truncation）与上下文压缩边界，建议在离线测试语料中专门保留超过 2000 字符的详尽技术参考条目，"
    "用于在单元测试与端到端演示中稳定触发 ContextManager 的输出裁剪逻辑，验证截断标记不会破坏 JSON 可读性或后续轮次推理质量，"
    "同时确保在多轮连续检索大文档的场景下，系统总 Token 消耗仍可平滑收敛在预算上限之内。"
)

_KNOWLEDGE_CORPUS: tuple[dict[str, Any], ...] = (
    {
        "id": "doc-agent-runtime",
        "title": "Agent Runtime 核心循环设计指南",
        "tags": ["agent", "runtime", "loop", "react", "tool-calling"],
        "content": (
            "Agent Runtime 主循环负责串联上下文构建、大模型推理、响应解析、工具并发执行与状态持久化。"
            "关键工程要点包括：设置 max_rounds 防止死循环；将工具解析错误、参数校验错误与运行时异常封装为结构化 JSON 回流给模型自愈；"
            "将中间思考（thought）记录在 Trace 中而不污染多轮消息历史。"
        ),
    },
    {
        "id": "doc-kv-cache-context",
        "title": "KV Cache 复用与 Context 上下文管理策略",
        "tags": ["kv-cache", "context", "prompt", "compression", "token"],
        "content": (
            "为最大化 KV Cache 命中率，应保持 System Prompt 与回合初召回的记忆前缀稳定不变，避免插入动态时间戳。"
            "当历史消息接近 max_context_tokens 时，按完整对话轮次（保留 assistant tool_calls 与 tool 响应成对完整性）"
            "淘汰最旧分组并滚动更新摘要，同时对超长工具输出进行截断防止单条观测撑爆上下文。"
        ),
    },
    {
        "id": "doc-redis-agent-backend",
        "title": "Redis 在 Agent 后端架构中的典型用法",
        "tags": ["redis", "backend", "session", "lock", "cache", "stream"],
        "content": (
            "在多实例部署的 Agent 后端服务中，Redis 常用于：1) 存储热会话状态与上下文缓存（配合 TTL 自动过期）；"
            "2) 使用分布式锁（SET NX PX）保障同一 session_id 并发请求的串行写安全；"
            "3) 为非幂等工具提供基于 request_id 的幂等去重键；4) 借助 Redis Streams 承载流式事件推送与异步审计日志。"
        ),
    },
    {
        "id": "doc-python-asyncio",
        "title": "Python asyncio 并发编程与超时控制实践",
        "tags": ["python", "asyncio", "gather", "timeout", "lock", "concurrency"],
        "content": (
            "在 Python 3.11+ 中构建异步 Agent 时，推荐使用 asyncio.gather 并发调度无依赖的工具调用并保持返回顺序；"
            "用 asyncio.wait_for 为每个 I/O 操作绑定超时上限；同步阻塞函数通过 asyncio.to_thread 卸载到线程池，避免卡死事件循环；"
            "共享可变状态（如会话内的 todo 列表）使用 asyncio.Lock 防止协程切换引发竞态。"
        ),
    },
    {
        "id": "doc-guangzhou-travel",
        "title": "广州 2~3 天城市漫游与美食攻略",
        "tags": ["广州", "guangzhou", "旅游", "攻略", "美食", "早茶"],
        "content": (
            "广州经典路线推荐：Day1 陈家祠（岭南建筑雕刻）-> 永庆坊（西关骑楼与粤剧艺术博物馆）-> 沙面欧陆风情岛 -> 珠江夜游（广州塔小蛮腰夜景）；"
            "Day2 广东省博物馆（提前预约）-> 花城广场 -> 东山口文艺街区。美食必试老字号早茶（虾饺、红米肠、凤爪）、艇仔粥、烧鹅与双皮奶，"
            "市区景点地铁直达，避开工作日早晚高峰体验最佳。"
        ),
    },
    {
        "id": "doc-xiamen-travel",
        "title": "厦门海岛休闲与环岛路旅游攻略",
        "tags": ["厦门", "xiamen", "旅游", "攻略", "鼓浪屿", "环岛路"],
        "content": (
            "厦门行程建议：Day1 鼓浪屿（务必提前在官方小程序预订邮轮中心厦鼓码头往返船票，打卡日光岩与菽庄花园）；"
            "Day2 南普陀寺 -> 厦门大学（需提前预约）-> 沙坡尾艺术西区 -> 演武大桥观景平台；"
            "Day3 环岛路海边骑行 -> 黄厝沙滩看日出 -> 曾厝垵或八市品尝沙茶面、土笋冻、花生汤与海蛎煎。"
        ),
    },
    {
        "id": "doc-weekly-report-template",
        "title": "研发工程师高质量周报模板",
        "tags": ["周报", "模板", "weekly", "report", "工作总结"],
        "content": (
            "标准研发周报建议包含 4 个板块：1) 本周核心进展（按项目/目标列出已完成事项，尽量附带可量化指标，如延迟降低 35%、单测覆盖率提升至 90%）；"
            "2) 关键产出与链接（PR、设计文档、上线版本号）；3) 风险与阻塞项（明确影响范围、所需支持与预计解决时间）；"
            "4) 下周计划（排定 P0/P1 优先级及关键交付节点）。避免流水账，突出业务价值与工程结果。"
        ),
    },
    {
        "id": "doc-verbose-agent-architecture",
        "title": "Production Agent Architecture & Long-Context Engineering Reference（超长技术文档）",
        "tags": [
            "verbose",
            "long-doc",
            "truncation",
            "architecture",
            "agent",
            "长文档",
            "截断",
            "架构",
        ],
        "content": _VERBOSE_ARCHITECTURE_DOC,
    },
)

_EN_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]+")


def _extract_tokens(text: str) -> tuple[set[str], set[str], set[str]]:
    """Extract English word tokens, CJK bigrams, and CJK unigrams for bilingual matching."""
    lowered = text.lower()
    en_tokens = set(_EN_TOKEN_RE.findall(lowered))
    cjk_bigrams: set[str] = set()
    cjk_unigrams: set[str] = set()

    for span in _CJK_SPAN_RE.findall(lowered):
        for ch in span:
            cjk_unigrams.add(ch)
        for idx in range(len(span) - 1):
            cjk_bigrams.add(span[idx : idx + 2])

    return en_tokens, cjk_bigrams, cjk_unigrams


def _score_document(query: str, doc: dict[str, Any]) -> float:
    q_norm = query.strip().lower()
    q_en, q_bi, q_uni = _extract_tokens(q_norm)

    title_text = doc["title"].lower()
    tags_text = " ".join(doc["tags"]).lower()
    content_text = doc["content"].lower()

    head_en, head_bi, head_uni = _extract_tokens(f"{title_text} {tags_text}")
    body_en, body_bi, body_uni = _extract_tokens(content_text)

    score = 0.0
    if len(q_norm) >= 2:
        if q_norm in title_text:
            score += 10.0
        if q_norm in tags_text:
            score += 8.0
        if q_norm in content_text:
            score += 5.0

    score += 3.0 * len(q_en & head_en)
    score += 1.5 * len(q_en & body_en)

    score += 3.0 * len(q_bi & head_bi)
    score += 1.5 * len(q_bi & body_bi)

    # Unigram overlap acts as a gentle recall fallback for single-character CJK queries.
    score += 0.5 * len(q_uni & head_uni)
    score += 0.25 * len(q_uni & body_uni)

    return score


def _handle_search(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    del ctx
    query = args["query"].strip()
    if not query:
        raise ValueError("搜索关键词 query 不能为空")

    raw_top_k = args.get("top_k")
    top_k = 3 if raw_top_k is None else raw_top_k
    if top_k <= 0:
        raise ValueError("top_k 必须为大于 0 的整数")

    scored: list[tuple[float, dict[str, Any]]] = []
    for doc in _KNOWLEDGE_CORPUS:
        score = _score_document(query, doc)
        if score > 0:
            scored.append((score, doc))

    scored.sort(key=lambda item: item[0], reverse=True)
    hits = [
        {
            "id": doc["id"],
            "title": doc["title"],
            "tags": list(doc["tags"]),
            "score": round(score, 2),
            "content": doc["content"],
        }
        for score, doc in scored[:top_k]
    ]
    return {
        "query": query,
        "hits": hits,
    }


# ---------------------------------------------------------------------------
# Built-in Tool 3: Mock Weather Lookup
# ---------------------------------------------------------------------------

_WEATHER_DATA: dict[str, dict[str, Any]] = {
    "北京": {
        "condition": "晴转多云",
        "temperature_c": 18,
        "low_c": 9,
        "high_c": 21,
        "humidity": "38%",
        "wind": "北风 3 级",
        "advice": "昼夜温差较大，早晚建议加一件薄外套。",
    },
    "上海": {
        "condition": "多云",
        "temperature_c": 22,
        "low_c": 16,
        "high_c": 24,
        "humidity": "62%",
        "wind": "东南风 3 级",
        "advice": "体感舒适，适合户外活动。",
    },
    "广州": {
        "condition": "多云有短时阵雨",
        "temperature_c": 28,
        "low_c": 23,
        "high_c": 31,
        "humidity": "78%",
        "wind": "南风 2 级",
        "advice": "闷热潮湿，出行建议随身携带晴雨伞并注意补水。",
    },
    "深圳": {
        "condition": "阵雨转多云",
        "temperature_c": 27,
        "low_c": 23,
        "high_c": 30,
        "humidity": "76%",
        "wind": "东南风 3 级",
        "advice": "海风轻拂，偶有局地阵雨，建议携带折叠伞。",
    },
    "厦门": {
        "condition": "晴间多云",
        "temperature_c": 25,
        "low_c": 20,
        "high_c": 28,
        "humidity": "68%",
        "wind": "东北风 3-4 级",
        "advice": "紫外线较强，海边骑行注意防晒。",
    },
    "杭州": {
        "condition": "阴转小雨",
        "temperature_c": 20,
        "low_c": 15,
        "high_c": 22,
        "humidity": "74%",
        "wind": "东风 2 级",
        "advice": "有轻微降雨，西湖漫步建议携带雨具。",
    },
}

_CITY_ALIASES: dict[str, str] = {
    "北京": "北京",
    "北京市": "北京",
    "beijing": "北京",
    "上海": "上海",
    "上海市": "上海",
    "shanghai": "上海",
    "广州": "广州",
    "广州市": "广州",
    "guangzhou": "广州",
    "深圳": "深圳",
    "深圳市": "深圳",
    "shenzhen": "深圳",
    "厦门": "厦门",
    "厦门市": "厦门",
    "xiamen": "厦门",
    "杭州": "杭州",
    "杭州市": "杭州",
    "hangzhou": "杭州",
}


def _handle_get_weather(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    del ctx
    raw_city = args["city"]
    canonical = _CITY_ALIASES.get(raw_city.strip().lower())
    if canonical is None:
        raise ValueError(
            f"未找到城市 '{raw_city}' 的天气数据，当前支持: 北京、上海、广州、深圳、厦门、杭州"
        )

    raw_date = args.get("date")
    date_str = raw_date.strip() if isinstance(raw_date, str) and raw_date.strip() else "今天"
    info = _WEATHER_DATA[canonical]
    return {
        "city": canonical,
        "date": date_str,
        **info,
    }


# ---------------------------------------------------------------------------
# Built-in Tool 4: Session-Scoped Async Todo Manager (non-idempotent)
# ---------------------------------------------------------------------------


async def _handle_todo(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    action = args["action"]
    # Serialize mutations on `ctx.session.todos` so concurrent tool calls in one
    # batch cannot interleave ID generation or list modifications.
    async with ctx.lock:
        todos = ctx.session.todos

        if action == "list":
            items = [dict(t) for t in todos]
            return {
                "action": "list",
                "todos": items,
                "total": len(items),
                "pending": sum(1 for t in items if not t.get("done")),
            }

        if action == "add":
            raw_item = args.get("item")
            if not isinstance(raw_item, str) or not raw_item.strip():
                raise ValueError("新增待办（action='add'）必须提供非空的 item 参数")
            next_id = max((int(t.get("id", 0)) for t in todos), default=0) + 1
            entry: dict[str, Any] = {
                "id": next_id,
                "item": raw_item.strip(),
                "done": False,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            todos.append(entry)
            return {
                "action": "add",
                "todo": dict(entry),
                "total": len(todos),
            }

        if action == "complete":
            todo_id = args.get("todo_id")
            if todo_id is None:
                raise ValueError("完成待办（action='complete'）必须提供 todo_id 参数")
            for entry in todos:
                if entry.get("id") == todo_id:
                    entry["done"] = True
                    return {
                        "action": "complete",
                        "todo": dict(entry),
                        "total": len(todos),
                    }
            raise ValueError(f"未找到 ID 为 {todo_id} 的待办事项")

        if action == "delete":
            todo_id = args.get("todo_id")
            if todo_id is None:
                raise ValueError("删除待办（action='delete'）必须提供 todo_id 参数")
            for idx, entry in enumerate(todos):
                if entry.get("id") == todo_id:
                    removed = todos.pop(idx)
                    return {
                        "action": "delete",
                        "deleted": dict(removed),
                        "total": len(todos),
                    }
            raise ValueError(f"未找到 ID 为 {todo_id} 的待办事项")

        raise ValueError(f"不支持的 todo action: {action!r}")


# ---------------------------------------------------------------------------
# Default Registry Factory
# ---------------------------------------------------------------------------


def build_default_registry(
    *,
    default_timeout_seconds: float = 5.0,
    default_max_retries: int = 1,
) -> ToolRegistry:
    """Create a ``ToolRegistry`` pre-populated with the 4 built-in tools."""
    registry = ToolRegistry(
        default_timeout_seconds=default_timeout_seconds,
        default_max_retries=default_max_retries,
    )

    registry.register(
        ToolSpec(
            name="calculator",
            description=(
                "安全数学表达式计算器，支持 + - * / // % **、括号以及 "
                "abs/round/min/max/sqrt 函数，适合精确数值计算。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "要计算的数学表达式，例如 '(12 + 8) * 3 / 4' 或 'sqrt(144)'",
                    },
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
            handler=_handle_calculator,
            idempotent=True,
        )
    )

    registry.register(
        ToolSpec(
            name="search",
            description="在内置技术与生活知识库中按关键词检索相关资料，支持中英文查询。",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索关键词或问题",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "最多返回的命中条数，默认为 3",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            handler=_handle_search,
            idempotent=True,
        )
    )

    registry.register(
        ToolSpec(
            name="get_weather",
            description="查询指定城市的天气预报与出行建议，支持北京、上海、广州、深圳、厦门、杭州。",
            parameters={
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名（中文或英文小写，如 '广州' 或 'guangzhou'）",
                    },
                    "date": {
                        "type": "string",
                        "description": "查询日期，例如 '今天'、'明天'，默认 '今天'",
                    },
                },
                "required": ["city"],
                "additionalProperties": False,
            },
            handler=_handle_get_weather,
            idempotent=True,
        )
    )

    registry.register(
        ToolSpec(
            name="todo",
            description="管理当前会话专属的待办事项列表，支持新增(add)、查看(list)、标记完成(complete)和删除(delete)。",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["add", "list", "complete", "delete"],
                        "description": "操作类型：add / list / complete / delete",
                    },
                    "item": {
                        "type": "string",
                        "description": "待办事项描述（action='add' 时必填）",
                    },
                    "todo_id": {
                        "type": "integer",
                        "description": "待办事项 ID（action='complete' 或 'delete' 时必填）",
                    },
                },
                "required": ["action"],
                "additionalProperties": False,
            },
            handler=_handle_todo,
            idempotent=False,
        )
    )

    return registry
