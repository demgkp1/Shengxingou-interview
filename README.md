# mini-agent

一个零 Agent 框架依赖的极简、生产导向 AI Agent Runtime（Python 3.11+，运行时第三方依赖仅 `httpx`）。核心代码约 1,280 行（`main.py` + `src/`）+ 离线测试约 320 行，合计约 1,600 行，25 分钟即可通读全链路；从零实现多轮工具循环、流式 SSE 解析、并发工具调度、原子上下文压缩、会话持久化与 JSONL 全链路 Trace。

> **交付导航**：正文第 1–4 节为第一部分极简 Agent Runtime 实现；第二部分架构设计（单选第 8 题）见 [docs/architecture_design.md](docs/architecture_design.md)，人机协作与排障记录见 [docs/ai_prompt_log.md](docs/ai_prompt_log.md)。

## 核心特性

- **极简透明协议**：不依赖 LangChain / OpenAI SDK，基于标准库 + `httpx` 原生实现 OpenAI 兼容 `/chat/completions` 流式 SSE 解析、分片 `tool_calls` 组装与首包前退避重试。
- **高可靠工具引擎**：纯标准库 JSON Schema 校验、安全 AST 数学求值（禁用 `eval`）、`asyncio.gather` 真并发与保序回填、幂等边界保护及结构化错误回流自愈。
- **KV Cache 友好与原子上下文治理**：静态 System Prompt 前置、超长工具输出截断、不拆散 `assistant(tool_calls)` 与 `role="tool"` 配对的原子交互组淘汰及零额外 LLM 成本的确定性滚动摘要。
- **会话隔离与全链路可观测**：按 `session_id` 原子落盘（`tmp + fsync + os.replace`）支持重启恢复，实时追加 `data/traces/{safe_id}.jsonl`，内置 `MockLLMClient` 零 API Key 离线演示与单测。

---

## 1. 运行方式

### 1.1 环境准备

要求 Python 3.11+（已在 Python 3.14 验证），`requirements.txt` 仅含 `httpx>=0.27.0,<1.0.0`：

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 1.2 离线 Mock 演示模式（无需 API Key）

```bash
python main.py --mock                                # 启动离线交互 CLI
python main.py --mock --trace --session demo-1       # 开启详尽 Trace 并指定会话
```

推荐依次体验：① 并行调用：`帮我查一下广州天气，同时把准备周报加入待办`；② 错误自愈：`测试错误`（除零异常自动修复）或查询未知城市；③ 计算/检索/待办：`算一下 (128 * 45 + 36) / 4`、`检索 Agent Runtime`、`查看待办`；④ 会话隔离：`/session work` 切换新窗口验证历史与待办互不串扰。

### 1.3 接入真实 OpenAI 兼容 API（含本地端点）

```bash
cp .env.example .env
```

> **安全警示**：**严禁将 `.env` 或真实 `LLM_API_KEY` 提交到版本库。** `.gitignore` 已忽略 `.env*`，`src/config.py` 在真实模式下会主动拦截空值及 `your-*` / `sk-xxx` / `changeme` 等占位符 Key。

编辑 `.env` 后运行 `python main.py --session work --trace`：

```dotenv
LLM_BASE_URL=https://api.openai.com/v1       # 或本地 http://127.0.0.1:11434/v1
LLM_MODEL=gpt-4o-mini                        # 如 deepseek-chat / qwen2.5:14b
LLM_API_KEY=your-api-key-here                # 本地无鉴权端点可填 local-dev-token
```

**环境变量**（Shell 导出值优先于 `.env`）与 **CLI 斜杠命令**：

| 环境变量 | 默认值 | 说明 | CLI 命令 | 功能说明 |
| --- | --- | --- | --- | --- |
| `LLM_BASE_URL` / `LLM_MODEL` | OpenAI / `gpt-4o-mini` | 兼容 API 基地址与模型名 | `/session [id]` | 切换/创建会话或查看当前会话 |
| `LLM_API_KEY` | *(真实模式必填)* | Bearer 密钥（`--mock` 可省略） | `/sessions` | 列出所有已持久化会话 ID |
| `LLM_TIMEOUT_SECONDS` / `LLM_MAX_RETRIES` | `30` / `2` | LLM 超时（秒）与首包前重试 | `/todos` | 查看当前会话隔离的待办列表 |
| `LLM_RETRY_BASE_DELAY` | `0.5` | LLM 指数退避基础延迟（秒） | `/trace [on\|off]` | 切换详尽 Trace / 精简摘要 |
| `TOOL_TIMEOUT_SECONDS` / `TOOL_MAX_RETRIES` | `5` / `1` | 工具超时与幂等重试（非幂等恒 0） | `/reset` | 清空当前会话历史、摘要与待办 |
| `MAX_ROUNDS` / `MAX_CONTEXT_TOKENS` | `8` / `4000` | 最大循环轮次 / Token 预算上限 | `/help` | 显示命令帮助 |
| `MAX_TOOL_OUTPUT_CHARS` / `AGENT_DATA_DIR` | `1500` / `data` | 工具输出截断上限 / 落盘根目录 | `/quit` `/exit` | 优雅关闭连接池并退出 |

### 1.4 离线自动化测试

全程使用标准库 `unittest`，零外部 API Key 与网络依赖：

```bash
python -m unittest discover -s tests -v
```

---

## 2. 系统设计

### 2.1 整体架构与主循环

```mermaid
flowchart TD
    User["CLI 输入 (main.py)"] --> Load["SessionStore.load (加载 messages/summary/todos)"]
    Load --> Loop{"Round 1..max_rounds 循环"}
    Loop --> Ctx["ContextManager.build_messages (预算检查 + 原子组压缩)"]
    Ctx --> LLM["OpenAICompatibleClient / MockLLMClient (SSE 流式)"]
    LLM -->|"流式增量"| Out["终端实时输出"]
    LLM --> Parse["parse_llm_response (分离 thought/tool_calls/final)"]
    Parse -->|"无 tool_calls"| SaveFinal["写入 assistant 回复 + 原子落盘 + 输出 Trace"]
    Parse -->|"有 tool_calls"| Tools["ToolRegistry.execute_batch (Schema 校验 + gather 并发)"]
    Tools --> Trunc["prepare_tool_content (超长截断 + 保序回填) + 检查点落盘"]
    Trunc --> Loop
    Loop -->|"达到 max_rounds"| Guard["护栏兜底回复 + 原子落盘"]
    Ctx -.->|"context_compress"| Trace["TraceLogger (data/traces/*.jsonl)"]
    Parse -.->|"llm_call + thought"| Trace
    Tools -.->|"tool_call + status/ms"| Trace
    SaveFinal -.->|"final + turn_summary"| Trace
```

### 2.2 模块划分与内置工具

| 路径 | 职责边界 |
| --- | --- |
| `main.py` | 异步 CLI 入口、非阻塞 `asyncio.to_thread(input)` REPL、斜杠命令与流式渲染 |
| `src/config.py` | 零依赖 `.env` 解析、`AgentConfig` 配置校验与占位符 API Key 拦截 |
| `src/agent.py` | `MiniAgent.run_turn` 主循环（`max_rounds=8`）、首轮失败回滚、检查点落盘与 `build_agent` 装配 |
| `src/llm_client.py` | `BaseLLMClient`、`OpenAICompatibleClient`（SSE 拼包/`stream_options` 降级/首包前重试）与 `MockLLMClient` |
| `src/parser.py` | 提取 `reasoning_content` / `<thought>` / 工具前过渡语，容错捕获畸形 JSON 为 `parse_error` |
| `src/tools.py` | 纯标准库 JSON Schema 校验、`asyncio.gather` 保序并发、幂等重试守门与 4 个精简内置工具 |
| `src/session.py` | `session_id` 路径安全清洗 + SHA-1 防碰撞、`tmp + fsync + os.replace` 原子读写 |
| `src/context.py` | CJK/ASCII 加权 Token 估算、工具输出截断、原子交互组淘汰与规则滚动摘要 |
| `src/trace.py` | `TraceEvent` / `TurnTrace` / `TraceLogger`，实时追加 JSONL 并支持精简/详尽汇总 |
| `tests/test_agent.py` | 纯标准库离线测试套件（覆盖主循环、并发保序、错误自愈、幂等保护、上下文压缩、隔离恢复与 SSE） |

此外，[docs/ai_prompt_log.md](docs/ai_prompt_log.md) 记录了研发 Prompt 演进与 6 个真实工程排障案例。

**4 个内置工具与幂等/实现说明（`src/tools.py`）**：

| 工具名 | 实现方式与安全设计 | `idempotent` | 并发与重试 |
| --- | --- | :---: | --- |
| `calculator` | 安全 AST 白名单求值器（`+ - * / // % **` 与 `abs/round/min/max/sqrt`），禁用 `eval()` 并限制长度、节点与幂位宽 | `True` | 并发 + 有限退避重试 |
| `search` | **纯内存 4 篇静态 Mock 文档列表**，零外部 API / 向量库依赖（满足离线评测）；工具契约与执行引擎解耦，生产直接替换 handler 接入搜索 API 或 RAG | `True` | 并发 + 有限退避重试 |
| `get_weather` | 6 城（北京/上海/广州/深圳/厦门/杭州）模拟天气查询；未知城市抛出清晰异常用于演示错误回流自愈 | `True` | 并发 + 有限退避重试 |
| `todo` | `add`/`list`/`complete`/`delete` 会话隔离待办，`asyncio.Lock` 串行写保护防止并发 ID 竞态 | `False` | **强制 `max_retries=0`** |

### 2.3 关键工程决策与透明边界说明

1. **结构化错误回流与首轮回滚**：非法 JSON（`parse_error`）、幻觉工具（`not_found`）、Schema 校验失败（`validation_error`）、超时（`timeout`）与业务异常（`runtime_error`）统一封装为 `{"ok": false, "tool": ..., "error_type": ..., "error": ..., "hint": ...}` 回填 `role="tool"`，让模型下一轮自主修复而非崩溃；若 Round 1 尚未产出工具结果时 LLM 调用失败，自动回滚未获回复的 `user` 消息保持历史干净。
2. **并发调度、非幂等重试与幂等键边界**：单轮独立工具经 `asyncio.gather` 并发执行（同步函数走 `asyncio.to_thread`）并严格按原始 `tool_call_id` 顺序回填。框架层通过 `ToolSpec.idempotent=False` 对 `todo` 强制锁定 `max_retries=0`，杜绝传输层盲重试；**但需坦诚说明边界**：若写操作已在下游成功却在回包阶段超时，LLM 下一轮收到超时错误后自身仍可能决定再调一次。生产环境需在业务侧引入**幂等键（Idempotency Key，如 `session_id + turn_id + tool_call_id`）**去重，并在超时提示中引导模型先查再写（如先执行 `todo(list)`）。
3. **流式 SSE 兼容、首包前重试与多轮防粘连**：按 `delta.tool_calls[].index` 增量拼包；遇不支持 `stream_options` 的网关返回 400 自动去字段降级重发；流末无 `usage` 时启用 CJK/ASCII 本地兜底估算。仅在 `emitted_any_chunk == False` 且遇 `429`/`5xx`/网络超时时退避重试，已吐字后严禁重发；工具轮若流式输出了无换行过渡语，通过 `_emit("\n")` 自动换行防止与下轮终态回复粘连。
4. **Context 治理（进 Context vs 仅留 Trace、原子组淘汰与确定性摘要）**：
   - **信息分层**：Static System Prompt + Tools Schema、`[历史对话摘要]`、`user`/`assistant` 最终回复、`assistant(tool_calls, content=None)` 及截断后（默认 `1500` 字）的 `role="tool"` 进入 LLM Context；中间思考（`reasoning_content`/`<thought>`/过渡语）、耗时、Token 账单、重试次数与截断标记**仅写入 Trace**，避免挤占上下文窗口。
   - **原子交互组与规则摘要**：按 `user` 切分完整原子组 `[user, assistant(tool_calls), tool..., assistant]`，超预算时从最旧整组淘汰（恒保留当前组），绝不拆散工具调用对引发 400。被淘汰组由 `src/context.py` 的确定性规则函数 `_summarize_group()` 提取 `问:... | 工具:... | 答:...` 单行摘要并滚动写入 `session.summary`（上限 `800` 字），**不额外调用 LLM**——零额外延迟与费用、不会触发递归循环、100% 离线可复现，契合“基础压缩”边界；生产可演进为回合结束后的异步 LLM 摘要任务。
5. **`search` 解耦与持久化生产演进**：`search` 保持纯内存静态 Mock 以保证零外部依赖离线评测，生产直接替换注册 handler 即可切换为真实搜索 API 或向量 RAG；本地存储通过路径安全清洗 + `tmp + fsync + os.replace` 防损坏，线上多副本可无侵入演进为 **Redis**（热会话缓存 + `SET NX PX` 分布式锁 + 幂等去重键）+ **PostgreSQL/MySQL**（冷会话与结构化待办）+ **Kafka / ClickHouse**（异步 Trace 流与延迟/成本归因）。

---

## 3. Memory 的召回时机与放置方式说明

本最小 Runtime 刻意不在代码中引入过度工程的向量库或独立记忆存储模块，以保持核心执行链路极简可读；下面从架构设计角度系统说明跨会话 Memory 的工程方案：

### 3.1 Working Context vs Long-Term Memory 边界

- **Working Context（会话内工作上下文）**：当前 `session_id` 内的对话历史、滚动摘要与会话隔离待办，由 `SessionStore` + `ContextManager` 管理，生命周期绑定单会话且严格隔离。
- **Long-Term Memory（跨会话长期记忆）**：按 `user_id` 隔离的用户长期偏好、身份约束与跨会话事实（如“回答偏好简洁要点”“常驻广州”），生命周期跨越多个会话，需独立治理写入质量与召回噪声。

### 3.2 召回时机与写入/覆盖/衰减闭环

| 召回策略 | 工作方式 | 优势 | 劣势与适用边界 |
| --- | --- | --- | --- |
| **Turn-Start 被动召回** | 每轮用户输入前按当前 query 召回 Top-K，并在本回合 Round 1..N 保持冻结 | 零额外 LLM 轮次、TTFT 低、行为确定；**同回合多轮工具循环前缀不变，持续命中 KV Cache** | 记忆库庞大或用户表述高度省略时，易出现无关噪声或漏召回 |
| **Tool-Driven 主动召回** | 将检索封装为 `search_memory(query)` 工具，由模型自主决定何时查、如何改写查询词 | 支持上下文改写与按需加载，适合数百至数千条以上大规模记忆，Prompt 噪声低 | 每次召回多 1 轮 LLM 推理延迟与 Token 成本，依赖模型主动调用遵循率 |

**生产推荐（Hybrid + 生命周期闭环）**：Turn-Start 仅注入极短、高置信度的用户核心偏好/强约束（稳前缀、低噪声），海量历史事实交由 `search_memory` 按需检索；写入侧在回合结束后运行异步 Memory Extractor 抽取长期有效事实，通过 **Upsert / Supersede 冲突覆盖**替换过时偏好（如常驻城市变更），并结合**时间衰减 + 访问频次 + 容量上限**定期归档冷记忆，防止记忆库无限膨胀污染召回。

### 3.3 Prompt 放置方式与 KV Cache 权衡

多轮 Tool-Calling Agent 推荐的四段式组装顺序：

```text
[1] system : Static System Prompt (+ Tools Schema)  # 跨请求/跨会话不可变前缀，最大化 KV Cache 命中
[2] system : <memory> ... </memory>                 # Turn-Start 一次性召回，本回合 Round 1..N 冻结不变
[3] system : [历史对话摘要]                          # 仅在原子组淘汰时更新，常规轮次稳定
[4] history: user / assistant(tool_calls) / tool... # 顺序追加的近期完整原子交互组
```

同时在 `<memory>` 块中声明降级约束：**“仅供参考，若与当前轮次明确要求冲突，以当前轮次为准”**，避免陈旧记忆覆盖即时指令。

| 放置位置 | KV Cache 前缀命中率 | 注意力与指令遵循度 | 工程取舍结论 |
| --- | --- | --- | --- |
| **置于 System 头部** | **最差**：召回变动即击穿静态 System + Tools + 历史整段缓存 | 高（位于最前端） | **不推荐**：高并发与多轮工具循环下 TTFT 与输入成本显著恶化 |
| **静态 System 之后、历史之前** | **均衡最优**：① 静态 System+Tools 跨会话 100% 共享；② Turn-Start 冻结使同回合多轮调用持续命中前缀缓存 | 较高（独立 `system` 角色 + XML 边界清晰） | **多轮 Tool-Calling Agent 推荐默认方案**，兼顾缓存收益与遵循度 |
| **紧贴最新 `user` 消息之前** | **较差**：插在历史末尾会打断已有历史对话的 KV Cache 延续（仅保留前段缓存） | **最高**：借助近因效应（Recency Bias）对抗超长上下文 Lost-in-the-Middle | 仅适合超长对话且强记忆遵循优先于缓存复用的场景 |

---

## 4. 运行产物目录

运行时默认在 `data/`（已加入 `.gitignore`）下生成两类文件：

```text
data/
├── sessions/{safe_session_id}.json   # 会话隔离的消息历史、滚动摘要与待办（原子写盘）
└── traces/{safe_session_id}.jsonl    # 逐步事件与每回合汇总的只追加 JSONL 追踪日志
```

---

## 5. 第二部分：架构设计

完整文档见：[docs/architecture_design.md](docs/architecture_design.md)（人机协作与取舍记录见 [docs/ai_prompt_log.md](docs/ai_prompt_log.md)）。

按照笔试要求单选一道架构题作答，选取**第 8 题（多机型主板与多 ASR 厂商适配）**，结合开源项目 [BatonHook](https://github.com/demgkp1/BatonHook) 的跨宿主/多后端适配实践，系统阐述以下核心内容：

- **模块划分与统一域模型**：解耦多机型硬件输入差异与多 ASR 厂商协议差异，收敛核心领域契约。
- **设计模式与故障隔舱**：以适配/策略抽象配合故障隔离与容灾机制，避免单厂商抖动级联拖垮主链路。
- **扩展边界与四层自动化契约测试**：明确新增主板与 ASR 厂商的扩展边界，并通过分层契约测试保障多端一致性。
