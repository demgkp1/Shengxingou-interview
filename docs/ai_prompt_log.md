# AI Prompt 与问题解决记录

本文档记录 `mini-agent` 从需求拆解、契约先行、真实大模型联调、精简瘦身到离线测试交付全过程中的 AI 辅助开发工作流、关键 Prompt 设计思路，以及开发期间真实遇到并解决的 6 个典型工程问题。

---

## 1. AI 辅助开发工作流与分阶段控制策略

AI 辅助编码最容易踩的坑有两个：一是“一条大 Prompt 一把梭”导致模块耦合与接口漂移，二是放任 AI 过度生成（臃肿假语料、未要求的扩展模块、冗余样板测试）把极简项目写膨成难以维护的大泥球。本项目采用 **“缺口审查 → 契约先行 → 增量联调 → 逆向瘦身”** 四步受控工作流：

1. **需求对齐与边界克制**：先对照核心能力清单做缺口审查，同时明确哪些能力需要代码实现、哪些（如跨会话 Memory）只需架构设计说明，避免过度工程。
2. **接口契约先行**：冻结数据结构、方法签名与错误返回协议后再分模块编码，消除跨文件接口漂移。
3. **真实模型联调 + 离线测试固化**：先用本地 OpenAI 兼容模型（`Qwen4-35B-A3B`）跑通真实多轮工具与异常恢复，再把暴露的协议与边界问题全部沉淀为标准库 `unittest` 离线单测。
4. **代码量审计与精准瘦身**：人工复盘每一行代码，先剔除 AI 过度生成的非必要模块与样板代码，将全仓库由 5,155 行逆向瘦身至 ~1,600 行；随后在边界加固与离线回归补齐后收敛在约 1,530 行核心代码（`main.py` + `src/`）+ 24 项离线单测，确保 25 分钟内可通读审查。

### 极简技术栈与单职责模块（Python 3.11+ 标准库 + `httpx`）

| 模块 | 单一职责 |
| :--- | :--- |
| `src/config.py` | `AgentConfig` 数据类、零依赖 `.env` 解析与占位符 API Key 拦截 |
| `src/parser.py` | 归一化 `reasoning_content` / `<thought>`/`<think>` 标签与工具参数畸形 JSON 容错 |
| `src/llm_client.py` | `BaseLLMClient`、`OpenAICompatibleClient`（SSE/重试/降级）与 `MockLLMClient` |
| `src/tools.py` | 纯标准库 JSON Schema 校验、并发注册表与 4 个内置工具（`calculator`/`search`/`get_weather`/`todo`） |
| `src/session.py` | 路径安全清洗 + `tmp + fsync + os.replace` 原子 JSON 会话存储与隔离恢复 |
| `src/context.py` | Token 预算估算、工具输出截断、原子交互组淘汰与确定性规则滚动摘要 |
| `src/trace.py` | `TraceEvent`/`TurnTrace`/`TraceLogger`，JSONL 实时追加与终端摘要渲染 |
| `src/agent.py` | `MiniAgent.run_turn` 主循环编排、首轮回滚、检查点落盘与 `build_agent` 装配 |
| `main.py` | 异步交互式 CLI 与斜杠命令（`/session`、`/sessions`、`/todos`、`/trace`、`/reset` 等） |
| `tests/test_agent.py` | 纯标准库 `unittest` 离线测试套件（覆盖主循环、并发、自愈、压缩、隔离与 SSE） |

---

## 2. 关键 Prompt 设计与演进摘录

### 2.1 需求对齐与边界审查 Prompt
> “在写代码前，请按工程可验证标准审视本次极简 Agent 系统的核心能力清单，列出最易遗漏的 5 类边界缺口，并给出仅依赖 Python 3.11+ 标准库与 `httpx` 的最小落地方案；同时明确区分‘必须代码实现的能力’与‘在文档中做架构阐述的设计项’。”

- **落地结果**：确定 4 个覆盖只读/写副作用差异的工具（`calculator`/`search` 纯内存 Mock/`get_weather`/`todo`）；独立 `src/parser.py` 将坏 JSON 转为 `parse_error` 回流自愈；将跨会话 Memory 明确界定为 `README.md` 架构设计专章而非盲目堆砌向量库代码。

### 2.2 接口契约先行的核心 Runtime Prompt
> “先不写业务逻辑，只冻结 `AgentConfig`、`ParsedLLMOutput`、`BaseLLMClient`、`ToolRegistry`/`ToolSpec`/`ToolExecutionResult`、`SessionStore`、`ContextManager`、`TraceLogger` 的字段与签名。要求所有工具异常统一封装为 `ToolExecutionResult`，`OpenAICompatibleClient` 支持注入 `httpx.AsyncBaseTransport` 便于离线单测。”

- **落地结果**：统一了 `ToolExecutionResult.to_tool_message_content()` 的结构化 JSON 报错协议，并通过 `transport` 注入位点实现零网络 HTTP/SSE 单测。

### 2.3 真实本地模型（Qwen4-35B-A3B）端到端联调 Prompt
> “接入本地 OpenAI 兼容服务（`Qwen4-35B-A3B`）验证 5 个真实场景：多步计算、同轮并行调用 `get_weather` + `todo(add)`、查询火星天气与除零报错自恢复、双 Session（`work`/`travel`）完全隔离、重启重构 `MiniAgent` 后追问历史。逐项核查流式输出格式、Trace 与落盘文件。”

- **落地结果**：直接捕获了 Mock 无法暴露的“工具轮流式过渡正文与下轮终态回复粘连”问题，并验证了真实模型依据结构化错误提示自主纠偏的完整闭环。
- **KV 前缀复用实测观测（`Qwen4-35B-A3B` / Strata 64K）**：
  - 12 轮连续联调中，静态前缀（System + Tools Schema）稳定命中复用，KV VRAM 命中率达 `97.77%–99.82%`；复测中 Round 1 冷读 `797` tokens 耗时 `831 ms`，Round 2（叠加工具结果总 `928` tokens）实际复用 **`793 / 928` tokens（85.5%）**，仅新算 `135` tokens 耗时 `425 ms`。
  - 同时在服务端日志捕获到 `reasoning not restored` 告警：因 `mini-agent` 主动从历史消息剥离旧轮次 `reasoning_content` 以省上下文，导致引擎回溯匹配完整历史序列时出现增量偏移——直观验证了“剥离思考省上下文 Token”与“保持历史完全一致吃满前缀缓存”之间的真实工程权衡。

### 2.4 离线可复现测试矩阵 Prompt
> “仅使用标准库 `unittest`（零外部 API Key 与网络访问）构建分层测试：用 `MockLLMClient` 覆盖主循环、Schema 校验/超时/幂等保护、原子组压缩与双窗口重启恢复；用 `httpx.MockTransport` 覆盖 SSE 分片拼包、首包前/后重试边界与 `stream_options` 400 降级；每条用例使用临时目录自动清理。”

- **落地结果**：形成毫秒级离线回归套件，评审环境仅安装 `httpx` 即可 `python -m unittest discover -s tests -v` 全量复现。

---

## 3. 真实踩坑与问题解决记录

### 案例 1：真实本地模型（Qwen4-35B-A3B）工具轮过渡正文与终态回复粘连
- **现象**：联调“先查火星天气，失败后改查厦门天气”时，模型在 Round 1 发出 `tool_calls` 的同时流式吐出过渡句（“我先为您查询火星天气。”），Round 2 终态回复紧贴其后打印在同一行，终端首尾粘连。
- **根因**：`src/agent.py` 跨轮复用同一个 `on_chunk` 回调，工具轮流式输出末尾不含 `\n` 时缺少轮次换行分隔。
- **修复**：在 `src/agent.py` 进入工具执行前判断 `on_chunk and llm_resp.content and not llm_resp.content.endswith("\n")`，通过 `_emit(on_chunk, "\n")` 精准补发一个换行符；无过渡文本或已带换行时不额外输出空行。
- **验证**：补齐 3 组确定性单测并复跑本地 `Qwen4-35B-A3B` 场景，两轮输出清晰分行且无多余空行。

### 案例 2：Context 超限截断拆散 `assistant(tool_calls)` 与 `role="tool"` 引发 400
- **现象**：多轮工具调用长会话按固定条数裁剪历史时，容易裁掉 `assistant(tool_calls)` 却留下孤儿 `role="tool"`，导致 OpenAI 兼容接口直接返回 `HTTP 400`。
- **根因**：朴素滑窗截断忽略了工具调用消息的成对协议约束。
- **修复**：在 `src/context.py` 中用 `_partition_atomic_groups()` 按 `user` 切分完整原子交互组，超 `max_context_tokens` 时整组淘汰（恒保留当前组）；淘汰组由确定性规则函数 `_summarize_group()` 折叠为单行 `问 | 工具 | 答` 追加至 `session.summary`（上限 800 字，不额外调 LLM）；同时在 `src/agent.py` 中将工具轮 `assistant` 的 `content` 置为 `None`（中间 `thought` 仅留 Trace），工具返回超 1500 字自动截断。
- **验证**：单测构造超预算多轮带工具历史，断言输出消息无任何孤儿 `role="tool"`、所有 `tool_call_id` 均可配对，且 `session.summary` 受 800 字上限约束。

### 案例 3：流式首包前/后重试边界与非幂等工具重复副作用
- **现象**：① 流式请求在终端已打印半截正文后因网络抖动重试会导致重复输出乱码；② 对 `todo(action="add")` 这类写操作超时自动重试会造成重复新增待办。
- **根因**：通用重试逻辑未区分“首包前 vs 首包后”和“幂等只读 vs 非幂等写操作”两条红线。
- **修复**：① 在 `OpenAICompatibleClient.stream_chat()` 引入 `emitted_any_chunk` 守卫，仅 `not emitted_any_chunk` 时允许对 `429`/`5xx`/超时执行指数退避重试，一旦吐字断流立即抛错；② 在 `ToolSpec` 引入 `idempotent` 标记，`todo` 显式设为 `False` 强制锁定 `max_retries=0`（并在 README 中坦诚说明：若写成功但回包超时，LLM 下一轮自身仍可能重试，生产需靠业务幂等键 + 先查再写兜底）。
- **验证**：通过 `httpx.MockTransport` 与自定义瞬态失败工具单测，分别断言首包前重试成功、首包后断流仅请求 1 次、幂等工具重试恢复、非幂等工具严格只执行 1 次。

### 案例 4：Mock CLI 联调暴露的 4 处细节缺陷
- **现象**：Phase 1 CLI 管道冒烟测试中连续发现：① `MockLLMClient` 总结天气/待办字段提取错位；② `/todos` 直接打印字典 `repr`；③ 追问“总结刚才查过的天气和待办”被关键词误触发重复调工具；④ 传入字符串 `AgentConfig(data_dir="/tmp/...")` 时路径拼接报 `TypeError`。
- **根因**：工具结果统一包装在 `{"ok": true, "tool": ..., "result": ...}` 壳中但 Mock 未解包；CLI 未格式化待办项；Mock 规则优先级将关键词触发排在历史追问之前；`dataclass` 不会自动将 `str` 强转为 `Path`。
- **修复**：统一解包外层 `ok`/`result`；在 `main.py` 封装 `[ ] 1. 待办内容` 格式化渲染；调整 Mock 意图优先级让历史追问优先于重复工具触发；在 `build_agent()` 中显式执行 `Path(config.data_dir)` 转换。
- **验证**：重跑 CLI 多轮冒烟脚本（`/session` 切换、工具调用、`/todos`、追问总结、重启恢复）及字符串 `data_dir` 单测，4 项全部通过。

### 案例 5：OpenAI 兼容接口 `stream_options` 400 降级与 `usage` 估算兜底
- **现象**：流式请求默认附带 `stream_options: {"include_usage": true}`，但部分中转网关或本地模型服务直接返回 `HTTP 400`；另一些端点不报错却不返回尾帧 `usage`，导致 Trace 统计 Token 为 0。
- **根因**：各厂商对 OpenAI 流式扩展字段实现不一致，客户端不能强假设服务端必然支持。
- **修复**：在 `OpenAICompatibleClient.stream_chat()` 实现两层兜底：① 收到 `400` 且错误体包含 `stream_options` 时，自动去掉该字段立即重发（不消耗常规错误重试配额）；② 流结束仍无 `usage` 时，按 CJK（~1.5 字/token）与 ASCII（~4 字/token）本地估算并标记 `token_estimated=True`。
- **验证**：使用 `httpx.MockTransport` 模拟首次 400 + 第二次无 `usage` 的 SSE 响应，断言总请求数 2、`usage.estimated is True` 且 `total_tokens > 0`。

### 案例 6：克制 AI 过度生成膨胀（从 5,155 行逆向瘦身并收敛至 ~1,530 行核心代码）
- **现象**：首轮功能全部跑通后盘点仓库，发现总代码量高达 **5,155 行**——其中 `src/tools.py` 超过 1,050 行（塞了大段伪造的长知识库语料）、`src/llm_client.py` 超过 840 行（堆砌了大量脆弱的正则演示分支）、`tests/test_agent.py` 近 1,300 行（重复样板断言），并且还多写了一个题目只要求做架构设计说明的独立 `memory.py` 模块（214 行）。代码远超“极简可控 Runtime”定位，审阅噪音过大。
- **根因**：大模型在“尽量完善”的默认倾向下极易过度设计——倾向于把“可 mock 的检索”写成迷你搜索引擎、把“文档说明项”擅自实现为持久化存储、把“核心验证单测”写成冗长重复的样板代码。
- **修复**：执行人工主导的逆向瘦身：① **删除题目未要求落地的独立 `memory.py` 代码及 `/memory` 命令**，将跨会话 Memory 回归为 `README.md` 专章的清晰架构权衡说明；② 将 `search` 语料精简为透明的 **4 篇纯内存 Mock 列表**，剥离 `MockLLMClient` 中过度堆砌的分支逻辑；③ 合并重构各模块冗余防御代码与测试样板，先将全仓库由 5,155 行压缩约 3,550 行至 **~1,600 行**；随后在边界加固与离线回归补齐后，最终收敛在**约 1,530 行核心代码（`main.py` + `src/`）+ 24 项离线单测**，同时保持所有核心不变量与真实联调修复 100% 完好。
- **验证**：瘦身后全量离线单测、CLI `--mock` 交互链路及真实模型联调场景全部一次通过，任意工程师可在 25 分钟内通读全部源码，无黑盒与冗余负担。

---

## 4. 总结与反思

- **清晰的接口契约胜过冗长 Prompt**：提前锁定数据结构、错误协议与模块边界，AI 才能持续产出内聚、低耦合的代码。
- **真实模型联调是不可替代的试金石**：像工具轮流式过渡语粘连、异构网关拒绝 `stream_options` 这类长尾协议问题，只有真机实测才能暴露并沉淀为离线回归用例。
- **敢于删减才是用好 AI 编程的关键能力**：AI 擅长“写多”，工程师的核心价值在于把控边界、敢于删除未要求的模块与虚假复杂度，让最终交付的每一行代码都精炼、透明、经得起追问。

---

## 5. 第二部分：架构设计的人机协作与取舍记录

在第二部分架构设计（见 [architecture_design.md](architecture_design.md)）中，严格践行“**用大模型来帮助你思考，而不是用大模型来帮你完成任务**”原则：由人锚定选题边界与工程真知，借助 AI 对照真实源码做反证审查与推演。

### 5.1 全题摸底后核对约束，收敛至同构单题
- 先按个人真实经验起草全部 9 道备选题提纲，复核原题约束（**单选一题、反堆字数**）后，舍弃泛泛而谈的“大而全”，收敛为与自身开源项目 [BatonHook](https://github.com/demgkp1/BatonHook) 多宿主/多后端适配最同构的**第 8 题（多机型主板与多 ASR 厂商适配）**。

### 5.2 对照 BatonHook 源码反向审查，锁定工程取舍与真实教训
- 借助 AI 对照开源项目 [BatonHook](https://github.com/demgkp1/BatonHook) 源码反向审视初版方案，识别并收敛出 **3 个关键工程取舍**：
  1. **编码能力协商替代无脑转码**：优先匹配厂商原生支持编码直通，降低端到端延迟与计算损耗；
  2. **首包前切备重放 vs 首包后快速兜底**：区分流式会话状态边界，避免首包吐出后二次重放引发文本重复或乱序；
  3. **共享契约测试集替代重复端到端测试**：用统一 Contract Suite 校验多适配器一致性，消除“机型 × 厂商”组合爆炸维护成本。
- 同时从 BatonHook 真实演进史中复盘提炼出 **3 条重构教训**反向校验方案，避免停留在脱离生产痛点的纸面抽象。

### 5.3 显式收敛文档篇幅与个人经验边界
- 延续第一部分“敢于删减”的克制，主动压缩空洞套话、保持文档紧凑可读，并明确声明能力与经验边界：**只写云端防腐层、容灾编排与契约治理，不编造未做过的嵌入式驱动与声学 AEC 细节**。
