# mini-agent

一个零 Agent 框架依赖的轻量级、生产导向 AI Agent Runtime（Python 3.11+，第三方运行时依赖仅 `httpx`）。项目从零实现了完整的 Agent 主循环、流式 SSE 协议解析、并发工具调度、上下文预算与原子压缩、跨会话记忆召回、会话原子持久化与 JSONL 全链路 Trace 追踪。

## 核心特性

- **极简依赖与透明协议**：不依赖 LangChain / AutoGen / OpenAI SDK，基于标准库 + `httpx` 原生实现 OpenAI 兼容 `/chat/completions` 流式 SSE 通信与分片 `tool_calls` 拼接。
- **高可靠工具引擎**：纯标准库 JSON Schema 校验、安全 AST 数学求值（禁用 `eval`）、单轮独立工具 `asyncio.gather` 真并发执行与保序回填、基于幂等边界的差异化重试与结构化错误回流自愈。
- **KV Cache 友好的上下文与记忆管理**：静态系统提示词前置、Turn-Start 冻结召回 `<memory>`、超长工具输出截断，以及不拆散 `assistant(tool_calls)` 与 `role="tool"` 配对的原子交互组淘汰与滚动摘要。
- **会话隔离与全链路可观测**：每会话独立 JSON 原子落盘（`tmp + fsync + os.replace`），支持进程重启恢复；每步事件实时追加写入 `data/traces/{safe_id}.jsonl`，并在 CLI 展示摘要/详尽 Trace。
- **完全离线可演示与可测**：内置双模式 `MockLLMClient`（脚本确定性测试 + 交互式离线演示），无需任何 API Key 即可跑通完整多轮工具调用、并发调度、异常自愈与 11 项自动化测试。

---

## 1. 运行方式

### 1.1 环境准备

要求 Python 3.11+（已在 Python 3.14 环境验证通过）：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` 仅包含 `httpx>=0.27.0,<1.0.0`，无其他运行时第三方包。

### 1.2 离线 Mock 演示模式（无需 API Key）

直接启动离线交互式 CLI，体验流式输出、并行工具调用、多轮记忆与错误自愈：

```bash
python main.py --mock
# 开启详尽 Trace（输出 thought、完整工具入参与结果预览）
python main.py --mock --trace
# 指定会话 ID 与数据目录
python main.py --mock --session demo-1 --data-dir data
```

推荐在 `--mock` 模式下依次输入以下示例体验核心链路：

- **单轮并行工具调用**：`帮我查一下广州天气，同时把准备周报加入待办`（同轮并发执行 `get_weather` + `todo`）
- **工具错误结构化回流与自愈**：`测试错误`（首轮触发 `1 / 0` 除零异常，次轮自动修正表达式恢复）
- **安全计算 / 检索 / 待办**：`算一下 (128 * 45 + 36) / 4`、`检索 Agent Runtime`、`查看待办`
- **跨会话记忆与会话隔离**：`/memory 我习惯用简洁要点回答，常驻城市是广州` → `/session work` → 发起新对话

### 1.3 接入真实 OpenAI 兼容 API（含本地模型端点）

复制环境变量模板并填写个人凭据：

```bash
cp .env.example .env
```

> **安全警示**：**严禁将 `.env` 或任何真实 `LLM_API_KEY` 提交到 Git 仓库。** 本项目 `.gitignore` 已默认忽略 `.env` 与 `.env.*`（仅保留 `.env.example`）；同时 `src/config.py` 在真实模式下会主动拦截空值及 `your-*` / `sk-xxx` / `changeme` 等占位符 Key。

编辑 `.env`（支持 OpenAI 官方、DeepSeek / Qwen / Moonshot 等兼容服务，以及本地 vLLM / Ollama / LiteLLM 网关）：

```dotenv
# 示例 A：OpenAI 官方兼容端点
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
LLM_API_KEY=your-api-key-here

# 示例 B：本地 OpenAI 兼容端点（如 Ollama / vLLM）
# LLM_BASE_URL=http://127.0.0.1:11434/v1
# LLM_MODEL=qwen2.5:14b
# LLM_API_KEY=local-dev-token
```

启动真实模式：

```bash
python main.py --session work --trace
```

#### 支持的环境变量一览

Shell 中已导出的环境变量优先级高于 `.env` 文件（`os.environ.setdefault`）：

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI 兼容 API 基地址（自动拼接 `/chat/completions`） |
| `LLM_MODEL` | `gpt-4o-mini` | 模型名称 |
| `LLM_API_KEY` | *(空，真实模式必填)* | Bearer 鉴权密钥（`--mock` 模式下可省略） |
| `LLM_TIMEOUT_SECONDS` | `30` | 单次 LLM 请求超时时间（秒） |
| `LLM_MAX_RETRIES` | `2` | LLM 瞬时故障最大重试次数（仅首包前生效） |
| `LLM_RETRY_BASE_DELAY` | `0.5` | LLM 指数退避基础延迟（秒） |
| `TOOL_TIMEOUT_SECONDS` | `5` | 单个工具调用默认超时时间（秒） |
| `TOOL_MAX_RETRIES` | `1` | 幂等工具默认最大重试次数（非幂等工具恒为 `0`） |
| `MAX_ROUNDS` | `8` | 单回合最大工具循环轮次护栏 |
| `MAX_CONTEXT_TOKENS` | `4000` | 上下文窗口估算 Token 预算上限 |
| `MAX_TOOL_OUTPUT_CHARS` | `1500` | 单条工具输出写回上下文的字符截断上限 |
| `AGENT_DATA_DIR` | `data` | 会话、记忆与 Trace 落盘根目录（可被 `--data-dir` 覆盖） |
| `AGENT_USER_ID` | `default` | 跨会话记忆所属用户逻辑分区 ID |

#### CLI 交互斜杠命令

| 命令 | 功能说明 |
| --- | --- |
| `/session <id>` | 切换或创建指定会话并加载持久化历史与待办（无参数时查看当前会话状态） |
| `/sessions` | 列出所有已持久化的会话 ID |
| `/todos` | 查看当前会话隔离的待办列表 |
| `/memory [text]` | 有参数时保存一条跨会话记忆；无参数时列出当前用户全部记忆 |
| `/trace [on\|off]` | 切换详尽 Trace / 精简摘要显示模式 |
| `/reset` | 清空当前会话历史、摘要与待办并重新落盘 |
| `/help` | 显示命令帮助 |
| `/quit` / `/exit` | 优雅关闭异步 HTTP 连接池并退出 |

### 1.4 运行离线自动化测试

所有 11 项单元测试与集成测试完全离线运行，不消耗任何外部 API 额度：

```bash
python -m unittest discover -s tests -v
# 若未激活虚拟环境：
.venv/bin/python -m unittest discover -s tests -v
```

---

## 2. 系统设计

### 2.1 整体架构与主循环流向

```mermaid
flowchart TD
    User["CLI 用户输入 (main.py)"] --> TurnStart["MiniAgent.run_turn 启动"]
    TurnStart --> LoadSession["SessionStore.load (加载 messages / summary / todos)"]
    LoadSession --> MemRecall["MemoryStore.recall (Turn-Start 一次性召回 Top-3)"]
    MemRecall --> LoopStart{"Round 1..max_rounds 循环"}

    LoopStart --> CtxBuild["ContextManager.build_messages (预算检查 + 原子组压缩)"]
    CtxBuild --> LLMCall["OpenAICompatibleClient / MockLLMClient (SSE 流式调用)"]
    LLMCall -->|"流式增量回调"| StreamOut["终端实时流式输出"]
    LLMCall --> Parser["parse_llm_response (分离 thought / tool_calls / final_answer)"]

    Parser -->|"无 tool_calls"| SaveFinal["追加 assistant 回复 + SessionStore 原子落盘"]
    SaveFinal --> TurnEnd["输出最终回复与 TurnTrace 摘要"]

    Parser -->|"有 tool_calls"| ToolBatch["ToolRegistry.execute_batch (Schema 校验 + asyncio.gather 并发)"]
    ToolBatch --> Truncate["ContextManager.prepare_tool_content (超长截断 + 保序回填)"]
    Truncate --> Checkpoint["SessionStore.save (检查点落盘)"]
    Checkpoint --> LoopStart

    LoopStart -->|"达到 max_rounds 上限"| Fallback["触发护栏兜底回复并落盘"]

    MemRecall -.->|"memory_recall"| Trace["TraceLogger (data/traces/*.jsonl)"]
    CtxBuild -.->|"context_compress"| Trace
    Parser -.->|"llm_call + thought"| Trace
    ToolBatch -.->|"tool_call + status/ms"| Trace
    SaveFinal -.->|"final + turn_summary"| Trace
```

### 2.2 目录结构与单职责模块划分

| 路径 | 职责边界 | 关键实现 |
| --- | --- | --- |
| `main.py` | 异步交互 CLI 入口 | `argparse` 参数解析、非阻塞 `asyncio.to_thread(input)` REPL、斜杠命令路由、流式回调去重与 Trace 渲染 |
| `src/config.py` | 零依赖配置与 `.env` 加载 | 手写 `.env` 解析、`AgentConfig` 数据类、数值校验、占位符 API Key 拦截 |
| `src/agent.py` | Agent 核心编排运行时 | `MiniAgent.run_turn` 主循环（`max_rounds=8`）、Turn-Start 记忆召回、首轮失败回滚、检查点落盘、`build_agent` 工厂 |
| `src/llm_client.py` | LLM 通信与流式抽象 | `BaseLLMClient`、`OpenAICompatibleClient`（`httpx` SSE 解析、分片组装、`stream_options` 400 降级、首包前退避重试）、`MockLLMClient` |
| `src/parser.py` | 模型响应归一化解析 | 提取 `reasoning_content` + `<thought>` 标签 + 工具前过渡语；容错捕获畸形 JSON 参数为 `parse_error` |
| `src/tools.py` | 工具注册表、校验与并发引擎 | 纯标准库 JSON Schema 校验、`asyncio.gather` 保序并发、`asyncio.wait_for` 超时、幂等重试策略与 4 个内置工具 |
| `src/session.py` | 每会话状态原子持久化 | `session_id` 路径安全清洗 + SHA-1 防碰撞、`tmp + fsync + os.replace` 原子写盘，持久化 `messages`/`summary`/`todos` |
| `src/memory.py` | 跨会话长期记忆存储与召回 | `data/memory.json` 原子存储、按 `user_id` 隔离、CJK 2-gram + 英文词元 + 标签加权召回、`<memory>` 渲染 |
| `src/context.py` | Token 预算与上下文治理 | CJK/ASCII 加权 Token 估算、工具输出截断、KV Cache 友好排序、原子交互组切分与确定性滚动摘要 |
| `src/trace.py` | 结构化可观测与审计日志 | `TraceEvent`/`TurnTrace`/`TraceLogger`，实时追加 JSONL 并支持精简/详尽 CLI 汇总 |
| `tests/test_agent.py` | 离线回归测试套件 | 11 项覆盖多轮循环、并发保序、错误自愈、幂等边界、上下文压缩、记忆召回、会话隔离与 SSE 解析的单元测试 |
| `docs/ai_prompt_log.md` | 工程研发与 AI 协作记录 | 架构演进 Prompt 与关键问题排查日志 |

#### 内置 4 个工具与安全/幂等边界

| 工具名 | 能力与安全设计 | 幂等性 (`idempotent`) | 并发与重试行为 |
| --- | --- | --- | --- |
| `calculator` | 基于 `ast.parse` 的白名单求值器（支持 `+ - * / // % **` 及 `abs/round/min/max/sqrt`）；禁用 `eval()`，限制长度 500、AST 节点 200、指数 1000 与幂结果位宽 10000 | `True` | 线程池并发执行，超时/异常允许有限退避重试 |
| `search` | 内置 8 篇中英文知识文档（含 >2000 字符长文档用于截断验证），支持子串 + 英文词元 + CJK 2-gram/1-gram 混合打分 | `True` | 线程池并发执行，允许有限退避重试 |
| `get_weather` | 6 城（北京/上海/广州/深圳/厦门/杭州，支持中英文别名）模拟天气查询；未知城市抛出清晰业务异常用于验证错误回流 | `True` | 线程池并发执行，允许有限退避重试 |
| `todo` | 会话专属待办管理（`add` / `list` / `complete` / `delete`），使用会话内 `asyncio.Lock` 串行修改防止 ID 竞态 | `False` | **强制 `max_retries=0`**，绝不自动重试 |

---

### 2.3 关键工程设计决策（Why）

#### 1. 结构化工具错误回流（Error Backfill）而非直接崩溃
大模型在生产环境中产生幻觉工具名、缺必填参数、类型错配（如 Python 中 `bool` 是 `int` 子类陷阱）或半截 JSON 是常态。
- **决策**：`src/parser.py` 捕获非法/非对象 JSON 为 `parse_error`，`src/tools.py` 将 `parse_error`、`not_found`、`validation_error`、`timeout`、`runtime_error` 统一封装为紧凑 JSON（`{"ok": false, "tool": ..., "error_type": ..., "error": ..., "hint": ...}`）作为 `role="tool"` 消息回填上下文，不向上抛异常终止回合。
- **收益**：模型可在下一轮基于明确的字段级报错自我修复参数或更换工具策略；若在 Round 1 尚未产出任何工具结果前 LLM 本身调用失败，`MiniAgent.run_turn` 会回滚未获回复的 `user` 消息，保持会话历史干净无脏数据。

#### 2. 单轮工具并发调度与幂等重试边界
- **并发与保序**：当模型单轮发出多个无依赖 `tool_calls`（如同时查多城天气 + 记待办）时，`ToolRegistry.execute_batch` 通过 `asyncio.gather` 并发调度（同步工具自动经 `asyncio.to_thread` 卸载以免阻塞事件循环），并严格按原始 `tool_call_id` 顺序回填 `role="tool"` 消息以满足 OpenAI 协议约束。
- **幂等重试红线**：重试策略严格绑定 `ToolSpec.idempotent`——只读工具（`calculator`、`search`、`get_weather`）允许 `0.1 * 2^attempt` 退避重试；含写副作用的非幂等工具（`todo`）强制锁定 `max_retries=0`。原因是“写操作在下游已成功但回包超时”时盲目重试会造成重复新增待办，生产中写接口需依赖业务层幂等键（Idempotency Key）而非传输层盲重试。

#### 3. 流式 SSE 兼容性、首包前重试与多轮输出分隔
- **协议鲁棒性**：不同 OpenAI 兼容中转网关对 SSE 支持差异显著。`OpenAICompatibleClient` 按 `delta.tool_calls[].index` 增量累加分片 `id` / `name` / `arguments`；若网关拒绝 `stream_options={"include_usage": true}` 返回 400，自动降级重发一次；若流末未返回 `usage`，使用本地 CJK（~1.5 字/token）+ ASCII（~4 字/token）启发式兜底估算，确保 Trace 统计不断链。
- **首包前重试边界（Pre-First-Chunk Retry）**：仅当遇到 `429` / `5xx` / 超时 / 网络错误 **且 `emitted_any_chunk == False`** 时，才执行指数退避 + 随机抖动重试。一旦已有文本流式吐出给终端，严禁重试，避免客户端拼接出重复或错乱的半截句子。
- **多轮过渡语换行分隔**：若模型在发出 `tool_calls` 的同时流式输出了过渡文本且末尾不含 `\n`，运行时自动补发一个 `\n` 给 `on_chunk`，防止下一轮工具完成后的正式回复与前文粘连在同一行。

#### 4. Context 治理：信息分层（进 Context vs 仅进 Trace）与原子交互组压缩

**哪些信息进 Context，哪些仅留 Trace？**

| 数据类别 | 进入 LLM Context | 写入 Trace (`jsonl`) | 设计原因 |
| --- | :---: | :---: | --- |
| Static System Prompt + Tools Schema | 是 | 否（配置级） | 定义角色与工具契约，作为不可变 KV Cache 前缀 |
| Turn-Start 召回的 `<memory>` | 是 | 是 (`memory_recall`) | 补充跨会话用户偏好，同时在 Trace 中可审计召回命中项 |
| 滚动摘要 `[历史对话摘要]` | 是 | 是 (`context_compress`) | 用低 Token 保留被淘汰早期对话的意图与工具使用脉络 |
| `user` 与 `assistant` 最终回复 | 是 | 是 (`turn_summary`/`final`) | 构成多轮对话的核心语义状态 |
| `assistant(tool_calls)` 与截断后 `role="tool"` | 是（`content=None`） | 是 (`tool_call`) | 维持工具调用协议完整性，超长结果按 `1500` 字符截断并附省略字符数 |
| 中间思考（`reasoning_content` / `<thought>` / 工具前过渡语） | **否** | **是** (`llm_call.thought`) | 推理过程往往冗长且只服务于当轮决策；持久化进历史会迅速稀释上下文并拉高后续每轮成本，留存 Trace 即可满足排障与审计 |
| 耗时、Token 账单、重试次数、截断标记、错误细节 | **否** | **是** | 纯运维与评测观测数据，不应干扰模型推理 |

**原子交互组淘汰（Atomic Interaction Groups）**：
直接按固定消息条数截断极易把 `assistant(tool_calls)` 裁掉却留下孤立的 `role="tool"`，导致 OpenAI 兼容接口直接报 `400 Bad Request`。`ContextManager` 将历史按每条 `user` 消息切分为完整交互组 `[user, assistant(tool_calls), tool..., assistant]`；当估算 Token 超过 `max_context_tokens` 时，按组从最旧开始整组淘汰，并将该组压缩为确定性单行摘要（`问:... | 工具:... | 答:...`）滚动追加至 `session.summary`（上限 800 字符），同时始终保留当前正在进行的最新交互组。

#### 5. 会话原子持久化与向生产分布式存储演进
- **本地可靠性**：`SessionStore` 对任意 `session_id` 执行白名单正则校验，非常规字符统一清洗并追加 SHA-1 前 10 位哈希，杜绝 `../` 路径穿越与不同原始 ID 映射冲突；写盘统一走「同目录隐藏临时文件 → `flush()` + `os.fsync()` → `os.replace()`」，确保进程被强杀或磁盘异常时不会留下半截不可解析的 JSON。
- **生产演进路径**：存储抽象（`SessionStore`、`MemoryStore`、`TraceLogger`）与核心循环解耦，扩展至多副本线上服务时无需重写 `MiniAgent`：
  - **热会话与并发控制 → Redis**：会话消息与摘要缓存至 Redis（配合滑动 TTL），同一 `session_id` 的并发请求通过 `SET key token NX PX` 分布式锁串行化，非幂等工具以 `tool_call_id` / `request_id` 写入去重键。
  - **冷数据与结构化待办 → PostgreSQL / MySQL**：异步落库或双写保障强持久性与跨设备查询，支持按租户/用户维度审计。
  - **Trace 日志 → Kafka / Redis Streams + ClickHouse / 对象存储**：将 JSONL 事件流异步投递至分析引擎，支撑线上延迟 P99 监控、Token 成本归因与自动化评测回放。

---

## 3. Memory 的召回时机与放置方式说明

在 Agent 系统中，必须明确区分两类“记忆”：
- **Working Context（会话内工作上下文）**：由 `SessionStore` + `ContextManager` 管理，包含当前 `session_id` 的对话历史、滚动摘要与会话隔离待办，随会话切换而完全隔离。
- **Cross-Session Memory（跨会话长期记忆）**：由 `MemoryStore`（`data/memory.json`）管理，按 `user_id` 逻辑分区，用于沉淀跨会话复用的用户画像、长期偏好与关键背景事实。本项目采用零外部向量库依赖的双语词法召回（CJK 2-gram + 去停用词英文词元 + 标签 `1.5x` 加权，按相关度与时间倒序取 Top-3）。

### 3.1 召回时机（When to Recall）

本项目采用 **Turn-Start 被动召回**，即在 `MiniAgent.run_turn` 进入多轮工具循环之前（`round=0`），以当前 `user_message` 一次性检索 `MemoryStore` 并在整回合内复用该召回集合。

| 策略 | 工作方式 | 优势 | 劣势 / 适用边界 |
| --- | --- | --- | --- |
| **Turn-Start 被动召回（本项目）** | 每轮用户输入开始前固定召回一次 Top-K，整回合 Round 1..N 复用 | 零额外 LLM 轮次开销、TTFT 低、行为确定；**最关键：同回合多轮工具循环中 Prompt 前缀保持冻结，持续命中 KV Cache** | 记忆库极庞大或用户表述高度省略时，可能引入轻微无关噪声或漏召回 |
| **Tool-Driven 主动召回** | 将记忆检索封装为 `search_memory(query)` 工具，由模型自主决定是否调用与如何改写查询词 | 模型可结合上下文改写精确关键词，适合数百/数千条以上大规模长期记忆，按需注入降低 Prompt 噪声 | 每次召回至少增加 1 轮 LLM 推理延迟与 Token 成本，且依赖模型主动调用的遵循率 |

**生产环境演进建议**：
1. **混合召回（Hybrid）**：Turn-Start 仅注入极短、高置信度的用户核心偏好/强约束（低噪声 + 稳前缀），海量历史事件交由 `search_memory` 工具按需主动检索。
2. **写入 / 更新 / 淘汰闭环**：除本项目的显式 `/memory` 写入外，生产中通常在回合结束后通过异步 Memory Extractor 抽取长期有效事实；写入时执行去重与冲突覆盖（Upsert / Supersede 旧偏好），并结合时间衰减、访问频次与容量上限定期归档冷记忆。

### 3.2 放置方式与 KV Cache 权衡（Where to Place）

`ContextManager._assemble` 严格按以下四段顺序组装发送给大模型的 `messages`：

```text
[1] system : DEFAULT_SYSTEM_PROMPT            # 静态不可变前缀（配合静态 tools Schema）
[2] system : <memory> ... </memory>           # Turn-Start 一次性召回，本回合 Round 1..N 冻结不变
[3] system : [历史对话摘要]\n...               # 仅在触发原子组淘汰时更新，平时稳定
[4] history: user / assistant(tool_calls) / tool / assistant ...  # 顺序追加的近期原子交互组
```

同时，`<memory>` 块内显式声明了优先级指令：**“仅供参考，若与当前轮次明确要求冲突，以当前轮次为准”**，避免过时记忆覆盖用户的即时指令。

#### 三种典型放置位置的工程权衡

| 放置位置 | 对 KV Cache（Prompt Caching）的影响 | 注意力遵循度（Attention） | 工程结论 |
| --- | --- | --- | --- |
| **置于 System Prompt 头部** | **最差**：每次召回内容变化都会击穿第 1 段静态 System + Tools + 全部历史的前缀缓存 | 高（位于 Prompt 最前端） | **不推荐**：高并发或多轮工具调用下首字延迟与输入成本显著恶化 |
| **置于静态 System Prompt 之后、对话历史之前（本项目）** | **均衡最优**：① 静态 System + Tools 跨请求/跨会话 100% 共享前缀缓存；② Turn-Start 冻结 `<memory>` 使同回合 Round 1..N 多次工具调用持续命中前缀缓存 | 较高（独立 `system` 角色 + `<memory>` XML 边界清晰） | **多轮 Tool-Calling Agent 的推荐默认方案**，在缓存复用率与指令遵循度间取得最佳平衡 |
| **紧贴最新一条 `user` 消息之前（或拼在末尾）** | **较差**：位于历史对话之后，会破坏此前已有历史上下文的 KV Cache 延续（但仍保留 System + 前序历史缓存） | **最高**：利用近因效应（Recency Bias）有效对抗超长上下文的 Lost-in-the-Middle 现象 | 适合对话极长、历史命中缓存收益低于强记忆遵循率诉求的场景 |

---

## 4. 关键目录与产物说明

运行 CLI 或演示后，默认在 `data/`（已加入 `.gitignore`）下生成三类持久化文件：

```text
data/
├── sessions/
│   └── {safe_session_id}.json   # 会话隔离的消息历史、滚动摘要与待办（原子写盘）
├── memory.json                  # 跨会话长期记忆（按 user_id 逻辑隔离）
└── traces/
    └── {safe_session_id}.jsonl  # 逐步事件与每回合汇总的只追加 JSONL 追踪日志
```
