"""Tool registry, stdlib JSON Schema validation, safe execution, and 4 built-in tools."""

from __future__ import annotations

import ast, asyncio, inspect, json, math, operator, re, time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from src.parser import ToolCallRequest
    from src.session import SessionData

@dataclass(slots=True)
class ToolContext:
    session: SessionData
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

@dataclass(slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], ToolContext], Any]
    idempotent: bool = True
    timeout_seconds: float | None = None

@dataclass(slots=True)
class ToolExecutionResult:
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any] | None
    ok: bool
    output: Any = None
    error_type: str | None = None
    error_message: str | None = None
    duration_ms: float = 0.0
    retry_count: int = 0

    def to_tool_message_content(self) -> str:
        body = {"ok": True, "tool": self.tool_name, "result": self.output} if self.ok else {"ok": False, "tool": self.tool_name, "error_type": self.error_type, "error": self.error_message, "hint": "请检查错误信息，修正参数或更换策略。"}
        return json.dumps(body, ensure_ascii=False, default=str, allow_nan=False)

_TYPES: dict[str, Callable[[Any], bool]] = {
    "string": lambda v: isinstance(v, str), "boolean": lambda v: isinstance(v, bool), "null": lambda v: v is None,
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool), "array": lambda v: isinstance(v, list),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool), "object": lambda v: isinstance(v, dict),
}

def validate_arguments(arguments: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    """Validate tool call arguments against a lightweight JSON Schema (pure stdlib)."""
    if not isinstance(arguments, dict):
        return [f"参数必须是 JSON 对象（dict），实际为 {type(arguments).__name__}"]
    props = schema.get("properties", {})
    errs = [f"缺少必填参数 '{k}'" for k in schema.get("required", []) if k not in arguments or arguments[k] is None]
    if schema.get("additionalProperties") is False:
        errs.extend(f"不允许的未知参数 '{k}'" for k in arguments if k not in props)
    for k, v in arguments.items():
        if v is None or not isinstance(spec := props.get(k), dict):
            continue
        t = spec.get("type")
        ts = [t] if isinstance(t, str) else (t if isinstance(t, list) else [])
        if ts and not any(_TYPES.get(x, lambda _: True)(v) for x in ts):
            errs.append(f"参数 '{k}' 类型错误：期望 {'/'.join(ts)}，实际为 {type(v).__name__}")
        elif isinstance(enum := spec.get("enum"), list) and not any(isinstance(v, bool) == isinstance(c, bool) and v == c for c in enum):
            errs.append(f"参数 '{k}' 取值无效：{v!r}，允许值为 {enum!r}")
    return errs

class ToolRegistry:
    """Registry with OpenAI schema export, timeout/retry isolation, and parallel batching."""

    def __init__(self, default_timeout_seconds: float = 5.0, default_max_retries: int = 1) -> None:
        self.default_timeout_seconds, self.default_max_retries = default_timeout_seconds, max(0, default_max_retries)
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if not spec.name or not spec.name.strip():
            raise ValueError("ToolSpec.name 不能为空")
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None: return self._specs.get(name)
    def list_specs(self) -> list[ToolSpec]: return list(self._specs.values())
    def to_openai_tools(self) -> list[dict[str, Any]]:
        return [{"type": "function", "function": {"name": s.name, "description": s.description, "parameters": s.parameters}} for s in self._specs.values()]

    async def execute_one(self, call: ToolCallRequest, ctx: ToolContext) -> ToolExecutionResult:
        t0 = time.perf_counter()
        def _make(ok: bool, out: Any = None, et: str | None = None, em: str | None = None, r: int = 0) -> ToolExecutionResult:
            return ToolExecutionResult(call.id, call.name, call.arguments, ok, out, et, em, round((time.perf_counter() - t0) * 1000, 2), r)

        if call.parse_error is not None:
            return _make(False, et="parse_error", em=call.parse_error)
        if (spec := self._specs.get(call.name)) is None:
            return _make(False, et="not_found", em=f"未找到工具 '{call.name}'，可用工具: {', '.join(self._specs) or '无'}")
        if errs := validate_arguments(call.arguments, spec.parameters):  # type: ignore[arg-type]
            return _make(False, et="validation_error", em="; ".join(errs))

        args: dict[str, Any] = call.arguments  # type: ignore[assignment]
        timeout = self.default_timeout_seconds if spec.timeout_seconds is None else spec.timeout_seconds
        # Non-idempotent side-effect tools (e.g. todo) never auto-retry to prevent duplicate writes.
        max_retries = self.default_max_retries if spec.idempotent else 0
        is_async = inspect.iscoroutinefunction(spec.handler) or inspect.iscoroutinefunction(getattr(spec.handler, "__call__", None))

        for attempt in range(max_retries + 1):
            try:
                coro = spec.handler(args, ctx) if is_async else asyncio.to_thread(spec.handler, args, ctx)
                return _make(True, out=await asyncio.wait_for(coro, timeout=timeout), r=attempt)
            except (asyncio.TimeoutError, Exception) as exc:
                if attempt < max_retries:
                    await asyncio.sleep(0.1 * (2**attempt))
                    continue
                is_to = isinstance(exc, asyncio.TimeoutError)
                return _make(False, et="timeout" if is_to else "runtime_error", em=f"工具 '{call.name}' 执行超时（超过 {timeout:g} 秒）" if is_to else (str(exc) or exc.__class__.__name__), r=attempt)
        return _make(False, et="runtime_error", em="工具执行意外中断", r=max_retries)

    async def execute_batch(self, calls: list[ToolCallRequest], ctx: ToolContext) -> list[ToolExecutionResult]:
        return list(await asyncio.gather(*(self.execute_one(c, ctx) for c in calls)))

# Built-in Tools: calculator, search, get_weather, todo
_BIN_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MATH_FUNCS: dict[str, Callable[..., Any]] = {"abs": abs, "round": round, "min": min, "max": max, "sqrt": math.sqrt}

def _eval_math(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval_math(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        val: int | float = node.value
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        val = _UNARY_OPS[type(node.op)](_eval_math(node.operand))
    elif isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        l, r = _eval_math(node.left), _eval_math(node.right)
        if (isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and r == 0) or (isinstance(node.op, ast.Pow) and l == 0 and r < 0):
            raise ValueError("除数不能为零")
        if isinstance(node.op, ast.Pow) and (abs(r) > 1000 or (isinstance(l, int) and isinstance(r, int) and r > 0 and abs(l) > 1 and l.bit_length() * r > 10_000)):
            raise ValueError(f"指数过大（{r}），上限为 1000")
        try:
            val = _BIN_OPS[type(node.op)](l, r)
        except (ZeroDivisionError, OverflowError) as exc:
            raise ValueError("除数不能为零" if isinstance(exc, ZeroDivisionError) else "数值运算溢出") from exc
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _MATH_FUNCS and not node.keywords:
        fn, args = node.func.id, [_eval_math(a) for a in node.args]
        if fn == "sqrt" and (len(args) != 1 or args[0] < 0):
            raise ValueError("sqrt 仅接受单个非负数参数")
        try:
            val = args[0] if fn in ("min", "max") and len(args) == 1 else _MATH_FUNCS[fn](*args)
        except TypeError as exc:
            raise ValueError(f"函数 '{fn}' 参数错误: {exc}") from exc
    else:
        raise ValueError(f"不支持的表达式语法: {type(node).__name__}")
    if isinstance(val, complex) or (isinstance(val, float) and not math.isfinite(val)):
        raise ValueError("计算结果溢出或非有限数值")
    return val

def _handle_calculator(args: dict[str, Any], _ctx: ToolContext) -> dict[str, Any]:
    expr = args["expression"].strip()
    if not expr or len(expr) > 500:
        raise ValueError("数学表达式不能为空且长度需 <= 500")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"数学表达式语法错误: {exc.msg}") from exc
    if sum(1 for _ in ast.walk(tree)) > 200:
        raise ValueError("数学表达式过于复杂")
    return {"expression": expr, "result": _eval_math(tree)}

# Built-in mock corpus; swap for search API / RAG in production
_MOCK_CORPUS: tuple[dict[str, Any], ...] = (
    {"id": "doc-agent-loop", "title": "Agent Loop 核心循环设计", "tags": ["agent", "loop", "runtime"], "content": "Agent 主循环串联上下文拼装、流式 LLM 推理、响应解析、并行工具执行与落盘；max_rounds 防死循环，结构化错误回流自愈。"},
    {"id": "doc-kv-cache", "title": "KV Cache 与 Context 上下文管理", "tags": ["kv-cache", "context", "compression"], "content": "静态 System Prompt 置顶提升 KV Cache 命中率；工具输出截断，逼近上限时按完整交互组（tool_calls 与 tool 成对）淘汰并摘要。"},
    {"id": "doc-redis-backend", "title": "Redis in Agent Backends 典型用法", "tags": ["redis", "backend", "session", "lock"], "content": "多实例 Agent 后端用 Redis 缓存热会话（TTL）、分布式锁（SET NX PX）串行写、request_id 去重非幂等工具，Streams 传异步事件。"},
    {"id": "doc-weekly-report", "title": "研发周报模板 Weekly Report Template", "tags": ["周报", "模板", "weekly", "report"], "content": "研发周报包含 4 块：1) 本周核心进展与量化指标；2) 关键产出（PR/文档/版本）；3) 风险阻塞与支持；4) 下周 P0/P1 计划。"},
)
_TOK_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")

def _handle_search(args: dict[str, Any], _ctx: ToolContext) -> dict[str, Any]:
    query, top_k = args["query"].strip(), 3 if args.get("top_k") is None else args["top_k"]
    if not query or top_k <= 0:
        raise ValueError("query 不能为空且 top_k 必须大于 0")
    q_low, q_toks = query.lower(), set(_TOK_RE.findall(query.lower()))
    scored: list[tuple[float, dict[str, Any]]] = []
    for d in _MOCK_CORPUS:
        head, body = f"{d['title']} {' '.join(d['tags'])}".lower(), d["content"].lower()
        score = (6.0 if q_low in head else 0.0) + (3.0 if q_low in body else 0.0) + 2.0 * len(q_toks & set(_TOK_RE.findall(head))) + len(q_toks & set(_TOK_RE.findall(body)))
        if score > 0:
            scored.append((score, d))
    scored.sort(key=lambda x: x[0], reverse=True)
    return {"query": query, "hits": [{"id": d["id"], "title": d["title"], "score": round(s, 2), "content": d["content"]} for s, d in scored[:top_k]]}

_WEATHER: dict[str, dict[str, Any]] = {
    "北京": {"condition": "晴转多云", "temperature_c": 18, "advice": "昼夜温差大，早晚加外套。"}, "上海": {"condition": "多云", "temperature_c": 22, "advice": "体感舒适，适合户外活动。"},
    "广州": {"condition": "多云有短时阵雨", "temperature_c": 28, "advice": "闷热潮湿，建议带伞。"}, "深圳": {"condition": "阵雨转多云", "temperature_c": 27, "advice": "偶有阵雨，建议带折叠伞。"},
    "厦门": {"condition": "晴间多云", "temperature_c": 25, "advice": "紫外线较强，注意防晒。"}, "杭州": {"condition": "阴转小雨", "temperature_c": 20, "advice": "有轻微降雨，建议带雨具。"},
}
_CITY_ALIASES = {"beijing": "北京", "shanghai": "上海", "guangzhou": "广州", "shenzhen": "深圳", "xiamen": "厦门", "hangzhou": "杭州"}

def _handle_get_weather(args: dict[str, Any], _ctx: ToolContext) -> dict[str, Any]:
    raw = args["city"].strip()
    city = _CITY_ALIASES.get(raw.lower(), raw.removesuffix("市"))
    if city not in _WEATHER:
        raise ValueError(f"未找到城市 '{raw}' 的天气数据，当前支持: {', '.join(_WEATHER)}")
    return {"city": city, "date": (args.get("date") or "").strip() or "今天", **_WEATHER[city]}

async def _handle_todo(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    action = args["action"]
    async with ctx.lock:  # Serialize mutations on session.todos across concurrent batch calls.
        todos = ctx.session.todos
        if action == "list":
            return {"action": "list", "todos": [dict(t) for t in todos], "total": len(todos), "pending": sum(1 for t in todos if not t.get("done"))}
        if action == "add":
            item = args.get("item").strip() if isinstance(args.get("item"), str) else ""
            if not item:
                raise ValueError("action='add' 必须提供非空的 item 参数")
            entry = {"id": max((int(t.get("id", 0)) for t in todos), default=0) + 1, "item": item, "done": False, "created_at": datetime.now(timezone.utc).isoformat()}
            todos.append(entry)
            return {"action": "add", "todo": dict(entry), "total": len(todos)}
        if action not in ("complete", "delete") or (todo_id := args.get("todo_id")) is None:
            raise ValueError(f"不支持的 action={action!r} 或缺少 todo_id 参数")
        for idx, entry in enumerate(todos):
            if entry.get("id") == todo_id:
                if action == "complete":
                    entry["done"] = True
                    return {"action": "complete", "todo": dict(entry), "total": len(todos)}
                return {"action": "delete", "deleted": dict(todos.pop(idx)), "total": len(todos)}
        raise ValueError(f"未找到 ID 为 {todo_id} 的待办事项")

def build_default_registry(*, default_timeout_seconds: float = 5.0, default_max_retries: int = 1) -> ToolRegistry:
    registry = ToolRegistry(default_timeout_seconds=default_timeout_seconds, default_max_retries=default_max_retries)
    for spec in (
        ToolSpec("calculator", "安全数学表达式计算器（AST 求值，支持 + - * / // % ** 及 abs/round/min/max/sqrt）。", {"type": "object", "properties": {"expression": {"type": "string", "description": "数学表达式"}}, "required": ["expression"], "additionalProperties": False}, _handle_calculator, True),
        ToolSpec("search", "在内置知识库中按关键词检索资料，支持中英文查询。", {"type": "object", "properties": {"query": {"type": "string", "description": "检索关键词"}, "top_k": {"type": "integer", "description": "最多返回条数，默认 3"}}, "required": ["query"], "additionalProperties": False}, _handle_search, True),
        ToolSpec("get_weather", "查询城市天气预报与出行建议（支持北京/上海/广州/深圳/厦门/杭州）。", {"type": "object", "properties": {"city": {"type": "string", "description": "城市名（中/英文）"}, "date": {"type": "string", "description": "查询日期，默认 '今天'"}}, "required": ["city"], "additionalProperties": False}, _handle_get_weather, True),
        ToolSpec("todo", "管理当前会话专属的待办列表，支持 add/list/complete/delete。", {"type": "object", "properties": {"action": {"type": "string", "enum": ["add", "list", "complete", "delete"]}, "item": {"type": "string", "description": "待办描述（add 必填）"}, "todo_id": {"type": "integer", "description": "待办 ID（complete/delete 必填）"}}, "required": ["action"], "additionalProperties": False}, _handle_todo, False),
    ):
        registry.register(spec)
    return registry
