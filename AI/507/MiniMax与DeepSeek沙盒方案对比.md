# MiniMax与DeepSeek沙盒方案对比

## 🧑‍💻 User

对照翻了一遍 DeepSeek-V4 技术报告（arXiv:2606.19348 的 5.2.5 节）和 MiniMax-M4 技术报告（arXiv:2612.11484），两家虽然都在讲大规模 Sandbox，但切入层面和叙事重心差别非常大。
你来对比一下minimax的sandbox宣发跟DeepSeek V4Pro技术报告给的sandbox有什么异同

---
## 😀 默认助手 (7)

## 一句话结论

**MiniMax 的宣发把 Sandbox 放在“RL 能扩到多大、长程训练能否不断”的故事里；DeepSeek-V4 的 5.2.5 则把它当成一个具体的执行环境平台 DSec 来拆解。**两家都想支撑大规模 Agent 后训练和评测，但“Sandbox”讲的不是完全同一层东西。

## 对照看

| 维度 | MiniMax M4 宣发 | DeepSeek-V4 技术报告 5.2.5 |
|---|---|---|
| **叙事重心** | 强调“百万沙盒、多芯片混部、超长程任务下单点故障不再打断训练”，并把它放进扩大 RL 规模、训练 28 个领域专家的故事中。 | 直接介绍 **DeepSeek Elastic Compute（DSec）**：面向后训练和评测的生产级 Sandbox 平台，重点是执行后端、镜像加载、并发密度和轨迹恢复。 |
| **Sandbox 的边界** | 宣发中说到 Agent 沙盒，但没有在发布文章里展开 Sandbox 本身的执行架构。M4 报告把 Agent 执行层称为 **AFlow**：把外部 harness 和 sandbox 接入 RL，底层环境作为可插拔服务。 | DSec 是专门的 Sandbox 基础设施：由 API gateway、每主机 Edge、集群 Watcher 三个 Rust 组件组成，经自定义 RPC 横向扩展，建在 3FS 上。 |
| **环境类型与隔离** | 宣发没有交代 Sandbox 是容器、微虚拟机还是整机虚拟化。报告也主要说明 AFlow 如何接入环境，没有展开同等粒度的 Sandbox 后端分类。 | 明确列出四种执行基底：预热容器池里的 **Function Call**、Docker 兼容 **Container**、Firecracker **microVM**、支持任意客体系统的 QEMU **fullVM**；统一 Python SDK 提供命令执行、文件传输和 TTY。 |
| **镜像启动和存储** | 宣发强调规模和算力利用，没有说清 Sandbox 镜像如何加载、共享或做快照。 | 给出较具体的实现：容器使用 3FS 上的只读 EROFS 分层镜像和按需读块；microVM 使用 overlaybd，共享只读基镜像、本地写时复制层；快照可链式组合，支持毫秒级恢复。 |
| **高并发下的资源优化** | 核心是 **Forge** 的 RL 集群调度：预测长程 rollout 负载、动态切换 Prefill/Decode 资源，把长尾轨迹送入低延迟通道。 | 核心是 Sandbox 主机密度：减少虚拟化环境中重复 page-cache 占用、做安全内存超额分配，并降低容器运行时 spinlock 竞争，提高单机可打包的 Sandbox 数量。 |
| **故障与恢复** | 宣发一句话概括为故障不再打断训练。报告的具体做法是分层恢复：异步保存每轮模型和优化器状态；推理进程崩溃时复用 HBM 中的权重句柄，约 7 秒恢复实例；机器故障则换备用节点。报告还说 AFlow sandbox 会保留，进行中的请求可带着已生成前缀 failover。 | 重点在 **每个 Sandbox 的命令轨迹**：按全局顺序持久化命令及结果。训练任务恢复时可重放已完成命令的缓存结果，避免重复执行非幂等操作；同时支持状态溯源和确定性重放。 |
| **量级口径** | 官网宣发称“百万沙盒”，但没有在该文章中说明这是总创建数、并发数还是哪一层服务的口径。 | 报告写的是单个 DSec 集群管理“数十万并发 Sandbox 实例”；M4 报告在 AFlow Runtime 的描述则是分布式 worker 编排“数千个”隔离长程 session。两者和 MiniMax 宣发的“百万”口径并不能直接横向比较。 |

## 两家的主要异同

**相同点**是：两者都不是把 Sandbox 当成孤立的开发者工具，而是把它纳入 Agent 的后训练、rollout 和评测系统；都要承受长程、多轮、环境异构、资源受限和训练任务抢占等问题。恢复状态、减少重复工作、提升并发密度，是共同目标。

**差异在于拆解层级。**

- **MiniMax 的公开宣发偏“规模与结果”**：百万沙盒、多芯片混部、长程任务、RL 算力规模，重点回答“这套系统让 M4 的强化学习能扩到什么程度”。
- **DeepSeek 5.2.5 偏“Sandbox 本体怎么搭”**：详细讲统一接口下的四种执行后端、镜像分层加载、主机密度和命令轨迹恢复，回答“沙盒实例如何启动、隔离、复用和恢复”。
- **M4 技术报告比宣发更偏 RL 系统编排。**Forge 的预测式 rollout 调度、训练与推理资源热切换、checkpoint/standby 池，以及 AFlow 对外部 harness 的零侵入接入，细节比发布文章多很多；但它没有像 DSec 那样展开容器、microVM、fullVM 等 Sandbox 后端和镜像存储实现。

### 两个容易误读的点

1. **“百万沙盒”与“数千 session”不宜直接判作矛盾。**M4 宣发和技术报告使用的单位、统计范围并未明确对齐；“Sandbox 实例”和“活跃 session”也未必是一回事。现有材料不足以据此断言谁的规模更大。
2. **MiniMax 宣发提到“模型能逃逸沙箱”是安全能力/风险叙事，不等于其 Sandbox 平台的安全架构说明。**反过来，DeepSeek 报告提到 microVM 用于安全敏感场景，也只是平台设计描述，不是对安全性的独立验证。

**所以，更准确的说法不是“谁的 Sandbox 更大或更强”，而是：MiniMax 宣发强调 Sandbox 作为 RL 扩容底座的规模；DeepSeek 5.2.5 把 Sandbox 作为可执行、可复用、可恢复的平台本身来讲。**

### 资料范围

我核对了 MiniMax M4 官网发布正文中与 Sandbox/RL Infra 有关的部分、M4 报告第 6.4 节，以及 DeepSeek-V4 报告第 5.2.5 节；MiniMax 官网页面末尾的脚本类内容未完整读取，不影响上述正文对比。

- [MiniMax M4 官网发布文章](https://www.minimax.cn/blog/m4)
- [MiniMax-M4 技术报告](https://arxiv.org/abs/2612.11484)，重点看第 6.4 节 Forge 与 AFlow
- [DeepSeek-V4 技术报告](https://arxiv.org/abs/2606.19348)，重点看第 5.2.5 节 Sandbox Infrastructure for Agentic AI
