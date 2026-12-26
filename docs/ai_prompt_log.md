# AI Prompt 与问题解决记录

本文档记录 `mini-agent` 从需求拆解、架构设计、真实大模型联调到离线测试交付全过程中的 AI 辅助开发工作流、关键 Prompt 设计思路，以及开发期间真实遇到并解决的 5 个典型工程问题。

---

## 1. AI 辅助开发工作流与分阶段控制策略

在 AI 辅助编码（Vibe Coding）实践中，最容易踩的坑是“一条大 Prompt 一把梭生成全部代码”——产出往往模块耦合、接口漂移、边界假设隐蔽，后续稍作改动就会牵一发动全身。为避免出现难以维护的大泥球代码，本项目采用 **“缺口审查 → 契约先行 → 三阶段增量交付”** 的受控工程工作流：

1. **需求对齐与缺口审查（Requirement Gap Audit）**
   - 在写第一行代码之前，先让 AI 对照核心能力清单（ReAct 多轮工具调用、流式输出、Session 持久化隔离、Context 压缩、容错重试、Trace 可观测性、跨会话 Memory）做逐项拆解与风险排查，提前暴露易遗漏项。
2. **接口契约先行（Interface Contract First）**
   - 先冻结各模块的数据结构、方法签名、错误返回协议与文件目录边界，确认无循环依赖后再进入编码阶段。
3. **三阶段增量交付与检查点验收（3-Phase Incremental Delivery）**
   - **Phase 1（核心 Runtime 与交互式 CLI）**：按单一职责实现 `src/` 核心模块与 `main.py`，并在离线 `--mock` 模式下打通完整交互闭环。
   - **真实大模型联调检查点（Live LLM Integration Check）**：接入本地 OpenAI 兼容推理服务（`Qwen4-35B-A3B`），用多类真实任务验证流式输出、并行工具调用、参数/执行报错自恢复与跨重启追问，捕获 Mock 难以暴露的真实协议差异。
   - **Phase 2（离线可复现测试矩阵与文档体系）**：将核心不变量与真实联调踩坑全部固化为纯标准库 `unittest` 自动化测试（零外部 API Key 依赖），同步完成 `README.md` 与本记录文档。
   - **Phase 3（验收清单核对与安全审计）**：逐项核查依赖最小化、敏感凭证防泄漏（`.env.example` / `.gitignore`）、文档准确性与全量测试通过率。

### 模块职责与极简技术栈约束

为保证核心链路完全透明可控，项目明确约束 **仅使用 Python 3.11+ 标准库 + `httpx`**（不引入重型 Agent 框架或黑盒 SDK），并强制单模块单一职责：

| 模块 | 单一职责 |
| :--- | :--- |
| `src/config.py` | 配置模型 `AgentConfig` 与零依赖 `.env` 加载、占位符 Key 拦截 |
| `src/parser.py` | 解析原生 `reasoning_content` / `<thought>` 标签与工具参数 JSON 容错 |
| `src/llm_client.py` | `BaseLLMClient` 抽象、OpenAI 兼容 SSE 流式客户端与离线 `MockLLMClient` |
| `src/tools.py` | 纯标准库 JSON Schema 校验、并发工具注册表与 4 个内置工具 |
| `src/session.py` | 基于原子替换的 JSON 会话存储，支持多 Session 隔离与重启恢复 |
| `src/memory.py` | 跨会话用户级长期记忆存储与关键词相关性召回 |
| `src/context.py` | KV-Cache 友好 Prompt 组装、工具输出截断与原子交互组历史压缩 |
| `src/trace.py` | 结构化 Turn/Event 链路追踪、JSONL 落盘与终端可读渲染 |
| `src/agent.py` | `MiniAgent` 主循环编排、`build_agent` 装配工厂与轮次/错误处理 |
| `main.py` | 异步交互式终端 CLI 与斜杠命令（`/session`、`/todos`、`/memory`、`/trace` 等） |

---

## 2. 关键 Prompt 设计与演进摘录

以下摘录 4 个对项目质量起决定性作用的高杠杆 Prompt 及其设计意图：

### 2.1 需求对齐与缺口审查 Prompt

> **核心指令摘要**：
> “在开始编码前，请按工程可验证标准审视本次极简 Agent 系统的能力清单，列出最容易被遗漏的 5 类功能或边界缺口，并给出最小化落地方案：要求仅依赖 Python 3.11+ 标准库与 `httpx`，无需外部数据库，所有能力都必须有对应的运行路径或测试验证。”

- **设计意图**：把 AI 当作架构评审者而非代码打字机，提前识别隐性需求，避免做到后期返工。
- **关键产出与决策落地**：
  - 明确内置工具至少 3 个且应覆盖差异化特征：最终设计为 `calculator`（纯计算/幂等）、`search`（本地知识检索/幂等）、`get_weather`（结构化信息查询/幂等）与 `todo`（会话隔离持久化写操作/非幂等），既满足功能演示，又天然适配双窗口隔离与幂等边界测试。
  - 明确将 LLM 输出解析抽离为独立模块 `src/parser.py`，把非法 JSON 参数转化为结构化 `parse_error` 回喂给模型自纠，而非直接抛异常中断会话。
  - 明确文档必须讲清跨会话 Memory 的召回触发时机与在 Prompt 中的放置位置（固定在静态 System Prompt 之后、滚动摘要与历史消息之前，兼顾上下文稳定性与 KV-Cache 命中率）。
  - 明确测试范围必须显式覆盖多窗口 Session 隔离、进程重启恢复与 Context 超预算压缩。

### 2.2 接口契约先行的核心 Runtime Prompt

> **核心指令摘要**：
> “先不要直接写全量业务逻辑。请先定义以下核心组件的数据契约与公开方法签名：`AgentConfig`、`ParsedLLMOutput`（含 `RawToolCall`、`ToolCallRequest`）、`BaseLLMClient`、`ToolRegistry`（含 `ToolSpec`、`ToolExecutionResult`）、`SessionStore`、`ContextManager`、`TraceLogger`。确保所有工具异常统一封装为 `ToolExecutionResult`、LLM 客户端支持注入 `httpx.AsyncBaseTransport` 以便离线测试。契约确认后再分模块逐个实现。”

- **设计意图**：在多文件开发中，只要跨模块的数据类字段名、返回类型和异常语义事先锁定，后续各模块就能高度解耦、独立生成与独立测试，几乎不会出现“A 模块传 `dict`、B 模块按属性取字段”的接口漂移。
- **关键产出与决策落地**：
  - 统一了 `ToolExecutionResult.to_tool_message_content()` 的结构化 JSON 协议，使工具超时、参数校验失败、未注册工具、JSON 解析失败全部走同一条可恢复通路。
  - 在 `OpenAICompatibleClient` 构造器预留了可选 `transport` 参数，为后续零网络单测埋好切入点。

### 2.3 真实 OpenAI 兼容本地模型（Qwen4-35B-A3B）多场景联调 Prompt

> **核心指令摘要**：
> “基于真实 OpenAI 兼容推理接口（`Qwen4-35B-A3B`），编写端到端冒烟验收用例，依次验证 5 个真实场景：(1) 单工具多步数学计算；(2) 同轮并行调用 `get_weather` 与 `todo(action='add')`；(3) 查询不支持城市（如火星）与非法除零表达式时的报错自恢复；(4) 切换两个独立 Session（如 `work` 与 `travel`）验证历史与待办完全隔离；(5) 销毁进程对象后重新构造 `MiniAgent` 加载原 Session 并追问上下文。逐项检查流式打印格式、Trace 字段与落盘文件。”

- **设计意图**：Mock 逻辑是人写的，天然容易“按自己的假设通过测试”；只有用真实模型的非确定性输出跑通完整场景，才能暴露真实 SSE 分片、过渡文本、并行 `tool_calls` 回填顺序和错误处理等微妙缺陷。
- **关键产出与决策落地**：
  - 直接暴露并修复了“真实模型在工具轮输出过渡正文导致与下一轮终态回复首尾粘连”的问题（详见第 3 节案例 1）。
  - 验证了 `Qwen4-35B-A3B` 在 `get_weather("火星")` 返回结构化错误提示后，能自主纠偏并改查可用城市或向用户清晰说明限制。

### 2.4 离线可复现测试矩阵 Prompt

> **核心指令摘要**：
> “请基于 Python 标准库 `unittest`（禁止引入 `pytest` 等额外第三方依赖，且全程不依赖任何外部 API Key 或公网访问）构建分层测试矩阵：使用 `MockLLMClient` 的脚本响应队列测试 Agent 主循环、工具校验/超时/幂等保护、原子组 Context 压缩和双窗口重启恢复；使用 `httpx.MockTransport` 测试 `OpenAICompatibleClient` 的 SSE 流式解析、首包前/后重试边界与 `stream_options` 400 自动降级。每条用例必须使用临时目录并在结束时清理。”

- **设计意图**：确保任何评审环境只需安装 `httpx` 后执行 `python -m unittest discover -s tests` 即可 100% 离线复现，同时覆盖底层 HTTP/SSE 传输层和上层 Agent 编排层。
- **关键产出与决策落地**：
  - 形成了涵盖配置、解析、工具、上下文、会话与记忆、HTTP/SSE 客户端以及端到端 Agent 流程的完整离线回归套件，且全部测试毫秒级/秒级稳定通过。

---

## 3. 真实踩坑与问题解决记录

### 案例 1：真实本地模型（Qwen4-35B-A3B）工具轮过渡正文与终态回复粘连

- **问题现象**：
  在真实联调“先查询火星天气，失败后改查厦门天气”的多轮恢复场景时，`Qwen4-35B-A3B` 在 Round 1 发出 `tool_calls` 的同时，还会流式吐出一句过渡性说明（例如“我先为您查询火星的天气情况。”）；工具执行完成后进入 Round 2，模型紧接着流式输出最终回复，终端上两段文字直接首尾粘连在同一行，阅读体验很差。
- **根因定位**：
  `src/agent.py` 在多轮 ReAct 循环中跨轮复用了同一个 `on_chunk` 流式输出回调。当某一轮 LLM 既返回了 `tool_calls`、又流式输出了末尾不含换行符的非空 `content` 时，循环直接进入工具执行与下一轮流式输出，缺少轮次间的显式换行分隔。
- **修复方案**：
  在 `src/agent.py` 进入工具执行前增加精准条件判断：仅当 `on_chunk is not None and llm_resp.content and not llm_resp.content.endswith("\n")` 时，通过兼容同步与异步回调的 `_emit_chunk(on_chunk, "\n")` 补发一个换行符。对没有输出过渡正文或末尾已自带换行的轮次保持零副作用，避免终端凭空多出空行。
- **验证方式**：
  新增确定性单元测试，分别断言“工具轮含无换行过渡正文补发 `\n`”“工具轮正文已带 `\n` 不重复补发”“工具轮无正文不补发”；并复跑本地 `Qwen4-35B-A3B` 真实场景，确认两轮输出清晰分行且无重复文本。

---

### 案例 2：Context 超限截断可能拆散 `assistant(tool_calls)` 与 `tool` 消息引发 400 错误

- **问题现象**：
  在多轮连续调用工具的长会话中，如果按固定消息条数或字符长度从头裁剪 `session.messages`，很容易把某轮的 `assistant(tool_calls)` 删掉，却把紧随其后的 `role="tool"` 消息留在窗口内。真实 OpenAI 兼容接口校验到孤儿 `tool_call_id` 后会直接拒绝请求并返回 `HTTP 400 Bad Request`。
- **根因定位**：
  朴素的按条滑窗截断忽略了工具调用协议的成对约束，没有把一次完整的 `user → assistant(tool_calls) → tool... → assistant` 视作不可分割的原子交互单元。
- **修复方案**：
  1. 在 `src/context.py` 实现 `_partition_atomic_groups()`，按 `role="user"` 将会话历史切分为完整原子交互组；当估算 Token 超过 `max_context_tokens` 时，按最旧组整组淘汰（始终保留当前进行中的最新组），避免拆散任何工具调用对。
  2. 被淘汰的组通过确定性摘要函数 `_summarize_group()` 与 `_append_summary()` 折叠进 `session.summary`（严格限制上限 `_MAX_SUMMARY_CHARS = 800` 字符，防止摘要自身无限膨胀）。
  3. 在 `src/agent.py` 持久化工具调用轮时，将 `assistant(tool_calls)` 的 `content` 置为 `None`，确保中间 `thought` 仅留存在 Trace 日志中而不再挤占后续上下文；同时对单次超长工具返回调用 `truncate_tool_output()` 截断（默认 `max_tool_output_chars = 1500`）并追加 `...[truncated N chars]` 显式标注。
- **验证方式**：
  在单测中构造超预算的多轮带工具调用历史，执行 `ContextManager.build_messages()` 后，遍历校验最终送往 LLM 的消息序列：确认不存在任何孤儿 `role="tool"` 消息、所有 `tool_call_id` 均可匹配到同组 `assistant(tool_calls)`，且 `session.summary` 被正确更新并受 800 字上限约束。

---

### 案例 3：流式输出重试边界与非幂等工具重复副作用风险

- **问题现象**：
  设计容错重试时发现两类极易引发线上体验或数据事故的边界问题：
  1. 流式请求若在已经向终端输出半截正文后遭遇网络抖动并自动重试，终端会重复打印前文或出现拼接乱码。
  2. 若对 `todo(action="add")` 这类修改持久化状态的工具在超时或异常后自动重试，可能导致同一条待办被重复添加多次。
- **根因定位**：
  通用的“失败就重试 N 次”策略没有区分两个关键边界：一是流式响应的 **首包到达前 vs 首包到达后**，二是工具语义的 **幂等（只读/纯计算）vs 非幂等（有写副作用）**。
- **修复方案**：
  1. 在 `src/llm_client.py` 的 `OpenAICompatibleClient.stream_chat()` 中引入布尔守卫 `emitted_any_chunk`：仅在 `not emitted_any_chunk` 时才允许对 `httpx.TimeoutException`、`httpx.NetworkError`、`HTTP 429` 和 `5xx` 执行带随机抖动的指数退避重试；一旦通过 `on_chunk` 输出过任意文本片段，后续若断流则立即向上报错，严禁重发。
  2. 在 `src/tools.py` 的 `ToolSpec` 中新增 `idempotent: bool = True` 元数据：`calculator`、`search`、`get_weather` 保持 `idempotent=True`，而 `todo` 显式声明 `idempotent=False`。`ToolRegistry` 执行前自动判定，对非幂等工具强制将有效重试次数锁定为 `0`。
- **验证方式**：
  - 使用 `httpx.MockTransport` 分别构造“首包前连续 503/超时后恢复”和“输出首个正文 chunk 后断流”两组测试，断言前者自动重试成功且不重复打印，后者仅发送 1 次请求即抛出异常。
  - 在工具单测中注册自定义瞬态失败的幂等工具与非幂等工具，断言幂等工具重试后成功、非幂等工具严格只执行 1 次并直接返回结构化错误。

---

### 案例 4：Mock CLI 联调中暴露的 4 个细节缺陷

- **问题现象**：
  完成 Phase 1 核心代码后，执行交互式 CLI 端到端管道冒烟测试时集中暴露了 4 处细节问题：
  1. `MockLLMClient` 总结天气与待办工具结果时内容异常，未正确提取字段。
  2. CLI 输入 `/todos` 时直接打印了字典对象的原始 `repr` 字符串，不够直观。
  3. 在同一会话内先查天气、记待办后，追问“总结刚才查过的天气和待办”时，Mock 模式被文本中的“天气”“待办”关键词误匹配，重复触发工具调用而非结合历史作答。
  4. 调用方以字符串形式构造 `AgentConfig(data_dir="/tmp/...")` 并传入 `build_agent()` 时，路径拼接 `config.data_dir / "sessions"` 抛出 `TypeError`。
- **根因定位**：
  1. `ToolExecutionResult.to_tool_message_content()` 为保持协议统一，在外层包装了 `{"ok": true, "tool": "...", "result": ...}`，初版 `MockLLMClient` 误按未包装结构读取业务字段。
  2. `main.py` 最初直接遍历打印 `session.todos` 原始元素，未封装格式化辅助函数。
  3. `MockLLMClient` 的规则匹配顺序将工具关键词触发排在“多轮历史总结/追问”意图之前。
  4. `AgentConfig.data_dir` 的类型提示虽为 `Path`，但 Python `dataclass` 不会在运行时自动将传入的 `str` 转换为 `Path`。
- **修复方案**：
  - **(a)** 修正 `src/llm_client.py` 中 `MockLLMClient` 的工具结果解析逻辑，统一先解包外层 `ok` / `result` 壳后再提取天气和待办明细。
  - **(b)** 在 `main.py` 新增 `_format_todo_item()`，统一渲染为 `  [ ] 1. 待办内容` / `  [x] 1. 已完成项` 的清晰清单格式。
  - **(c)** 调整 `MockLLMClient` 意图路由优先级：当会话已有历史对话轮次且当前输入命中总结/回顾/追问意图时，优先汇总已有工具与历史上下文回复。
  - **(d)** 在 `src/agent.py` 的 `build_agent()` 中显式执行 `data_dir = Path(config.data_dir)` 兜底转换。
- **验证方式**：
  使用自动化 CLI 管道冒烟脚本重跑完整多轮场景（创建/切换 `/session`、工具查询、`/todos` 查看、追问总结、`/memory`、重启恢复），并补充 `AgentConfig(data_dir=str(...))` 路径兼容用例，4 项问题全部验证通过。

---

### 案例 5：OpenAI 兼容接口 `stream_options` 与 `usage` 兼容性差异

- **问题现象**：
  为在流式输出场景下精确记录每轮 Token 消耗，请求体默认携带 `stream_options: {"include_usage": true}`。但实际生态中部分第三方 OpenAI 兼容中转或本地推理服务不支持该字段，会直接返回 `HTTP 400`；另一些兼容端点虽不报错，却不会在 SSE 尾帧返回 `usage` 字段，导致 Trace 统计到的 Token 数为 0。
- **根因定位**：
  不同模型服务商对 OpenAI 流式扩展字段的支持程度不一致，客户端如果强依赖 `stream_options` 和服务端 `usage`，在异构兼容接口上就会出现可用性或可观测性退化。
- **修复方案**：
  在 `src/llm_client.py` 的 `OpenAICompatibleClient.stream_chat()` 中实现两层自适应兜底：
  1. **协议降级**：当收到 `HTTP 400` 且响应体错误文本（转小写后）包含 `stream_options` 时，自动设置 `include_stream_options = False` 并立即去掉该字段重发一次（作为协议兼容性降级，不消耗常规错误重试配额）。
  2. **Usage 本地估算兜底**：若整段 SSE 流结束后仍未解析到服务端返回的 `usage`，自动调用 `_estimate_usage()` 按中英文加权规则（非 ASCII 约 1.5 字符/token，ASCII 约 4 字符/token）估算 Prompt 与 Completion Token，并设置 `TokenUsage.estimated = True` 写入 `TraceEvent.token_estimated`，让调用方清楚区分精确值与估算值。
- **验证方式**：
  通过 `httpx.MockTransport` 模拟“首次请求带 `stream_options` 返回 `400 Bad Request`（提示不支持 `stream_options`），第二次去掉该字段返回不含 `usage` 的正常 SSE 流”，断言客户端自动降级成功、总请求数为 2，且返回的 `usage.estimated is True`、`total_tokens > 0`。

---

## 4. 总结与反思

- **清晰的接口契约远胜冗长模糊的 Prompt**：把设计精力前置在数据模型、错误协议与模块边界上（如统一的 `ToolExecutionResult`、显式 `idempotent` 标记、原子交互组定义），AI 就能持续稳定地输出内聚、可读且易于局部重构的工程代码。
- **真实模型联调能捕获 Mock 覆盖不到的长尾细节**：离线 Mock 是回归防线，但像“工具轮过渡正文流式粘连”“异构网关拒绝 `stream_options`”这类真实协议与推理行为差异，只有接入真实模型跑端到端用例才能尽早暴露，再反向沉淀为确定性单测。
- **人类在环（Human-in-the-Loop）的阶段性检查点决定交付质量**：坚持每个阶段完成后人工审阅核心边界、跑通验证并做安全核查，既能最大化 AI 的开发吞吐，又能确保交付仓库中的每一行代码都透明可控、经得起追问。
