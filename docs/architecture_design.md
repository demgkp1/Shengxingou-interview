# 架构设计：多机型主板与多 ASR 厂商适配（第 8 题）

> 按笔试要求单选一道架构题作答。本文围绕第 8 题给出云端解耦方案，并结合个人开源项目 [BatonHook](https://github.com/demgkp1/BatonHook)（多 AI 宿主平台 + 7 外部/本地后端适配引擎）的实战复盘展开设计取舍。

---

## 1. 问题本质与架构铁律

本题的核心矛盾是**双轴正交变化**与**稳定业务中枢**之间的耦合：
- **可变左翼（多机型主板）**：不同硬件主板的音频编码（Opus/PCM/Speex）、唤醒上报帧格式、控制指令集与外设能力（灯带、打断、流式播放）差异显著；
- **可变右翼（多 ASR 厂商）**：科大讯飞、各云厂商的鉴权方式、流式分片协议、中间态/终态字段、私有错误码与限流策略各不相同；
- **稳定核心（对话编排）**：会话生命周期、已有对话服务调用与核心业务规则必须长期稳定。

为防止系统退化为 `if board == ... elif vendor == ...` 的胶水泥潭，确立三条硬原则：
1. **依赖倒置，核心零分支**：对话编排、连接路由与指令调度只面向内部统一模型和抽象接口编程，不感知任何具体机型或 ASR 厂商。
2. **适配器无业务态，充当防腐层（ACL）**：适配器只做协议翻译、能力声明与错误码归一化，不私存会话或业务状态。
3. **故障与配额按厂商/机型物理隔舱**：单个厂商超时、限流或单个机型畸形帧，必须隔离在自身隔舱内降级或丢弃，严禁级联拖垮其他设备。

---

## 2. 模块划分与依赖方向

系统划分为 **5 个职责单一的核心模块**，外加位于正中的「内部统一域模型」作为稳定契约边界。所有外部适配模块单向依赖核心域接口与统一模型：

```mermaid
flowchart LR
    subgraph Boards["可变左翼：多机型硬件主板"]
        B1["主板 A (二进制头 + 16k Opus)"]
        B2["主板 B (JSON 控制 + Base64 PCM)"]
        BX["新增机型 X"]
    end

    subgraph Core["稳定中枢：云端核心域"]
        GW["1. 设备接入层 (DeviceGateway)"]
        PA["2. 协议解析层 (ProtocolAdapter Registry)"]
        MODEL["内部统一模型 (UplinkEvent / DownlinkCommand)"]
        ASR["3. ASR 适配与路由层 (AsrRouter + Bulkhead)"]
        ORCH["4. 对话调用层 (DialogOrchestrator)"]
        DISP["5. 指令下发层 (CommandDispatcher)"]
    end

    subgraph Vendors["可变右翼：多 ASR 厂商"]
        V1["科大讯飞流式 ASR"]
        V2["云厂商流式 ASR"]
        VY["新增厂商 Y"]
    end

    B1 & B2 & BX <-->|"WS / TCP 长连接"| GW
    GW --> PA --> MODEL
    MODEL --> ASR <-->|"厂商私有协议"| V1 & V2 & VY
    ASR -->|"UnifiedTranscript"| ORCH
    ORCH -->|"UnifiedDownlinkCommand"| DISP --> PA --> GW
```

| 模块 | 输入 | 输出 | 状态归属 | 新增机型 X / 厂商 Y 是否改动 |
| --- | --- | --- | --- | :---: |
| **1. 设备接入层 (`DeviceGateway`)** | 设备原始 TCP/WS 帧、建连握手 | 绑定 `device_model` 的原始帧流 / 下行字节流 | 连接表、心跳、设备级限流、短期环形音频缓冲 | 否 |
| **2. 协议解析层 (`DeviceProtocolAdapter`)** | 原始上行帧 / 统一 `DownlinkCommand` | 统一 `UplinkEvent` / 机型原生下行帧 | **无状态**（声明机型 `DeviceCapabilities`） | 仅新增 `model_x` 适配器 |
| **3. ASR 适配与路由层 (`AsrRouter` + `AsrProviderAdapter`)** | 音频上行事件序列 | 标准化 `UnifiedTranscript`（`partial` / `final`） | 按厂商隔离的熔断器、信号量隔舱、探活健康分 | 仅新增 `provider_y` 适配器 |
| **4. 对话调用层 (`DialogOrchestrator`)** | `WAKEUP` / `INTERRUPT` / 终态文本 | 抽象 `UnifiedDownlinkCommand` | 轮次状态机（`turn_id` 隔离），对接已有对话服务 | 否 |
| **5. 指令下发层 (`CommandDispatcher`)** | `UnifiedDownlinkCommand` | 经目标机型适配器编码后的下行数据包 | 指令优先级队列、TTL 过期淘汰 | 否 |

---

## 3. 内部统一模型与外部协议映射

参考本项目 Part 1 的类型契约风格，用一对不可变数据模型隔离左右两翼协议细节：

```python
class UplinkEventType(str, Enum):
    WAKEUP = "wakeup"
    AUDIO_FRAME = "audio_frame"
    UTTERANCE_END = "utterance_end"
    INTERRUPT = "interrupt"
    DEVICE_ACK = "device_ack"

@dataclass(frozen=True)
class AudioSpec:
    codec: str          # "pcm" | "opus" | "speex"
    sample_rate: int    # 16000 | 8000
    channels: int = 1
    frame_ms: int = 20

@dataclass(frozen=True)
class UnifiedUplinkEvent:
    event_type: UplinkEventType
    device_id: str
    device_model: str
    turn_id: str
    seq: int
    timestamp_ms: int
    audio_spec: AudioSpec | None = None
    payload: bytes = b""
    ext: dict[str, Any] = field(default_factory=dict)  # 机型扩展信息透传槽

class DownlinkAction(str, Enum):
    TTS_PLAY = "tts_play"
    STOP_PLAY = "stop_play"
    LED_STATE = "led_state"
    SET_VOLUME = "set_volume"
    REOPEN_LISTEN = "reopen_listen"

@dataclass(frozen=True)
class UnifiedDownlinkCommand:
    cmd_id: str
    device_id: str
    turn_id: str
    action: DownlinkAction
    priority: int = 0         # STOP_PLAY 高优先级抢占普通播报
    ttl_ms: int = 5000        # 弱网过期指令直接丢弃，防延迟错播
    payload: dict[str, Any] = field(default_factory=dict)
```

### 外部协议映射与两项关键工程取舍

1. **入站映射（主板异构帧 → `UnifiedUplinkEvent`）**：
   - 例如主板 A 发送「4B 魔数 + 1B 类型 + 4B seq + 16k Opus 负载」二进制帧，其中唤醒为特定类型码 `0x01`；主板 B 发送 JSON 控制包 + Base64 编码 PCM，并携带端侧 VAD `is_final` 标志。
   - 接入层在握手鉴权时锁定该连接的 `device_model`，路由至对应 `DeviceProtocolAdapter.decode()` 完成拆包、Base64 解码、时间基对齐、序列号提取，并统一翻译为 `WAKEUP` / `AUDIO_FRAME` / `UTTERANCE_END`。非通用字段（如电量、麦克风阵列角度）归入 `ext`，不污染核心强契约。
   - **`turn_id` 归属与 Barge-in 防串轮闭环**：`turn_id` 由 `DeviceGateway`/`DialogOrchestrator` 按轮次统一生成并绑定（若主板自带会话序号则做映射校验，避免适配器私存轮次态）。收到 `INTERRUPT` 或新 `WAKEUP` 时，`DialogOrchestrator` 立即通知 `AsrRouter` 取消并关闭旧 `AsrSession` 音频流，同时按 `turn_id` 丢弃旧轮迟到的 `partial`/`final` 转写，防止上一句残留结果串轮触发播报。
2. **取舍一：编码能力协商，而非网关无脑强转 PCM**：
   - 如果网关把所有机型的音频一律解码成 PCM 再送 ASR，会带来不必要的 CPU 开销与内网带宽膨胀。
   - 统一模型保留 `AudioSpec`，同时每个 `AsrProviderAdapter` 声明 `supported_codecs()`。若主板编码与目标 ASR 原生支持集存在交集（例如双方均支持 16kHz Opus），**直接零转码透传**；仅在格式不兼容（如私有压缩格式或 8kHz 音频）时，由适配层按需串联无状态 `AudioTranscoder` 转为 16kHz 16-bit PCM。若主板推 Opus 走主厂直通（环形缓冲缓存原始 Opus 帧），切备至仅支持 PCM 的备厂时也沿重放路径按需动态转码，避免主备编码差异导致切流失败（见第 4.2 节）。
3. **取舍二：下行能力矩阵静默降级，而非核心判断硬件外设**：
   - 硬件产品线跨度大（低端主板可能没有 RGB 灯带或不支持流式分片 TTS）。每个主板适配器显式声明 `DeviceCapabilities(supports_led, supports_barge_in, supports_streaming_tts, ...)`。
   - `CommandDispatcher` 下发统一指令后，若目标主板不支持某项辅助动作，由其 `encode()` 内部按能力矩阵安全忽略或折叠（例如把流式分片退化为整句音频 URL 下发），对话编排层无需关心机型外设差异。

---

## 4. 核心设计模式与故障隔离机制

### 4.1 三个核心设计模式

| 设计模式 | 落地接口 / 组件 | 解决的核心问题 |
| --- | --- | --- |
| **适配器模式（Adapter / ACL）** | `DeviceProtocolAdapter`（`decode` / `encode` / `capabilities`）<br>`AsrProviderAdapter`（`open_session` / `send_frame` / `close`） | 隔离硬件协议与 ASR SDK 差异；更重要的是将各厂商私有错误码归一化为 4 类标准领域错误：`RetryableNetError`、`QuotaExceeded`、`AuthError`、`BadAudioFormat`，不让厂商错误细节泄露到上层重试逻辑。 |
| **工厂 + 声明式注册表（Factory + Registry）** | `BoardAdapterRegistry`、`AsrProviderRegistry` | 以配置表驱动实例化（`device_model -> Adapter`、`provider_id -> ProviderFactory`），消灭散落在多处的 `if/elif` 分支，支持灰度热切换配置。 |
| **策略模式（Strategy）** | `AsrRoutingStrategy`（支持地域、语种、编码兼容、成本权重、健康分多维选路） | 把“选哪家 ASR、失败后切哪家备选”的决策从编排主流程中抽离，支持按租户或机型动态绑定主备链路。 |

### 4.2 按厂商隔离的熔断与降级策略

在多厂商并发接入场景下，最危险的故障模式是「一家 ASR 慢超时耗尽全局连接池/协程，连累全部设备」：
- **物理隔舱（Per-Provider Bulkhead）**：每个 ASR 厂商拥有独立的并发信号量上限与 HTTP/WS 连接池，单厂商满载只触发自身快速拒绝。
- **双阶段健康治理（探活 + 运行期熔断）**：
  - 每个厂商独立维护滑动窗口熔断器（统计近 30s 首包超时率、5xx/429 率，达到阈值进入 `OPEN`，冷却后 `HALF_OPEN` 放行少量探针）。
  - **首包前失败无缝切备**：接入层为进行中轮次保留最近约 `1.5s` 的原始音频环形缓冲（缓冲时长须大于主厂首包超时阈值，如 `800ms–1000ms`，避免切备重放截断句首）；若主厂商在建连或首包前超时/报错，`AsrRouter` 立即切至备选厂商并重放缓冲帧——当主板推 Opus 直通主厂而备厂仅支持 PCM 时，重放路径按需经过无状态 `AudioTranscoder` 动态转码后再送备厂，对用户无感。
  - **首包后失败或全厂商不可用快速兜底**：若已向下游吐出中间态后主连接中断，不强行半路换厂拼接（避免语序撕裂），直接向编排层抛出统一降级信号，由 `CommandDispatcher` 下发兜底播报（如“网络开小差了，请再说一次”），快速释放当前 `turn_id` 状态。

---

## 5. 新增「机型 X + ASR 厂商 Y」的改动边界与自动化测试

### 5.1 改动范围 vs 零改动范围

| 类别 | 具体模块 / 文件 | 说明 |
| --- | --- | --- |
| **必须新增 / 修改** | `adapters/devices/model_x.py` | 实现 `DeviceProtocolAdapter`（`decode`/`encode`/`capabilities`）并注册到主板注册表 |
| | `adapters/asr/provider_y.py` | 实现 `AsrProviderAdapter`（流式会话封装 + 私有错误码归一化）并注册到 ASR 注册表 |
| | 路由与机型配置文件 | 配置机型 X 能力画像、厂商 Y 凭据（环境变量注入）、并发隔舱上限与主备权重 |
| | 协议与音频 Golden Fixture | 新增机型 X 原始帧抓包样本与厂商 Y 模拟回包序列 |
| **理论上零改动** | `DeviceGateway`、`UnifiedUplinkEvent` / `UnifiedDownlinkCommand`、`DialogOrchestrator`、`CommandDispatcher`、通用熔断/限流/Trace 框架、主流程集成测试 | 主流程完全面向抽象接口与统一模型，扩展遵循开闭原则（OCP） |

### 5.2 四层自动化测试体系

多适配体系最容易出现“新适配器跑通了 Happy Path，却暗中破坏契约边界或异常清理”。因此以**契约驱动测试**替代每加一家就重写一遍端到端测试：

1. **共享契约测试集（Contract Test Suite，准入门禁）**：
   - 为 `DeviceProtocolAdapter` 和 `AsrProviderAdapter` 各维护一套参数化抽象测试基类；任何新注册的 `model_x` 或 `provider_y` 自动继承全量契约断言：
     - 协议层：典型指令/事件往返一致性、截断帧/畸形载荷安全报错不崩溃、`DeviceCapabilities` 字段完备且降级行为符合预期；
     - ASR 层：空音频/超长静音收口、取消信号（Barge-in）正确关闭底层流无句柄泄漏、各类厂商私有错误码精准映射到标准领域异常。
2. **Golden 协议回放测试**：
   - 对真实主板抓包（脱敏二进制/JSON 流，覆盖正常唤醒、弱网重传、乱序尾包、未知控制字）执行快照断言，确保 `decode()` 产出的 `UnifiedUplinkEvent` 序列 100% 确定可回归。
3. **故障注入与隔舱隔离回归（Chaos Mock）**：
   - 用离线 Mock 注入厂商 Y 的首包超时、流中断连、429 限流与 5xx，断言：① 熔断器准确切流至备用厂商且首包前音频缓冲重放无丢字；② 并发走厂商 X 的其他设备 P95 延迟与成功率零波动。
4. **离线 CI 门禁 + 上线前灰度影子流量（Shadow Traffic）**：
   - CI 阶段严禁依赖真实厂商 Key，全离线跑通前三层回归；
   - 厂商 Y 上线前，通过策略层旁路复制 1%–5% 脱敏音频流做影子对比（统计 WER 字错率、首包耗时 P95 与异常率），达标后再按权重逐步放量。

---

## 6. 真实项目映射：BatonHook 实战同构与复盘

上述架构并非纸面推演，其核心结构直接对应我独立设计并维护的开源项目 **[BatonHook](https://github.com/demgkp1/BatonHook)**（`v1.1.1`，零第三方依赖 Node.js Agent Hook 编排引擎）。BatonHook 同样面对「左翼异构宿主平台 × 右翼异构执行后端 × 稳定核心守门引擎」的双轴解耦问题：

| 本题（硬件主板 × ASR 厂商） | BatonHook 真实实现（可于 GitHub 仓库查证） |
| --- | --- |
| 左翼：多机型主板协议与能力矩阵 | **5 类宿主平台声明式契约**（`scripts/lib.mjs` `HARNESS_ADAPTERS`）：将 Antigravity / Claude / Codex（`L2`）、Cursor（`L1`）、Copilot（`L0`）的能力分层声明，由 `detectHarness` 识别来源、`HARNESS_NORMALIZERS` 入站归一为统一 `toolCall`，`translateOutput` / `cursor-hook.mjs` 出站回译。 |
| 右翼：多 ASR 厂商路由、隔舱与降级 | **7 个外部/本地执行后端**（`EXTERNAL_AGENT_CLI_CHOICES`：`claude`/`codebuddy`/`codex`/`gemini`/`qwen`/`opencode` + 内置 OpenAI 兼容 `local`）：经 `probeExternalAgents` 缓存探活，端点不可用时通过 `external-agent-fallback` 无感回退原生云端；配合 `post-tool-use.mjs` 两级路由自愈（`L1` 角色枚举回退 / `L2` `routeFallback`）与 `local-agent.mjs` `acquireVramSlot` 并发槽锁隔舱。 |
| 自动化契约测试门禁 | **24 项 CI 离线测试门禁**（`.github/workflows/release.yml`）：以 `scripts/test-adapter-consistency.mjs` 强制校验跨平台能力字段完整与 `read/write/shell/spawn` 规范化等价，配合 `test-post-tool-and-escalate.mjs` / `test-local-agent.mjs` 验证路由退化、熔断与离线回退。 |

### 从 BatonHook 源码复盘反哺本题的 3 条真实教训

1. **双翼必须同时声明式注册，防硬编码回潮**：BatonHook 左翼已沉淀为声明式 `HARNESS_ADAPTERS`，但右翼 7 后端的权限标签与参数构造仍有一部分散落在 `buildExternalAgentArgs` / `resolvePermissionLabel` 等函数分支里，加第 8 个后端时容易漏改同步点。因此在本文设计里，我刻意要求**主板与 ASR 双翼均采用单文件插件 + 声明式注册表**。
2. **启动探活缓存必须与运行期熔断形成闭环**：BatonHook 的 `probeExternalAgents` 解决了“外部端点离线自动退回原生云端”，但如果后端“探活正常、运行期连续 401/超时”，光靠启动探活仍会反复撞墙，必须结合类似 `routeFallback` 的运行期状态机。这正是本文第 4.2 节坚持做**探活健康分 + 按厂商滑动窗口熔断器**双层闭环的原因。
3. **异构事件去重与能力降级应在适配边界消化**：在给 BatonHook 接入 Cursor（`L1`）时，同一用户操作会先后触发 `preToolUse` 与 `beforeReadFile`/`beforeShellExecution` 两个异构事件导致重复扣配额（最终在 `cursor-hook.mjs` 通过 8s 一次性令牌去重，并将不支持硬拦截的能力按 `L1/L0` 降级）。同理，硬件接入层的弱网重传去重与低配主板的外设能力降级，必须消化在接入/适配边界内，绝不污染核心编排状态机。

> **经验边界说明**：上述方案的工程细节源于我在多端 Agent 适配器（BatonHook）与零框架 Agent 运行时（本项目 `mini-agent`）中的一手落地；硬件主板侧的嵌入式驱动与物理声学前处理（如硬件 AEC 回声消除参数调优）尚未在生产环境中亲手做过，因此本文聚焦于云端接入防腐层、契约解耦、故障隔离与可测性建设。
