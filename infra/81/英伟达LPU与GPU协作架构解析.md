# 英伟达LPU与GPU协作架构解析

## 🧑‍💻 User

英伟达是在vr还是gb nvl系统里引入的lpu来着？这种柜组显然不可能堆一万片lpu，那它怎么和GPU协作运行负载呢？

---
## 😀 默认助手 (7)

## 先纠正一个前提：既不是 “GB”，也不会把 GPU 柜塞满

准确说，LPU 是在 **VR（Vera Rubin）**家族里被引进的，而且是一个**独立机柜**，并非插进 GPU 柜的加速卡：

- 它是 **NVIDIA Groq 3 LPX**，被 NVIDIA 称为 Vera Rubin 平台的**第七颗芯片**（前六颗是 Vera CPU、Rubin GPU、NVLink 6 Switch、ConnectX-9、BlueField-4、Spectrum-6）。2026 年 3 月 GTC 发布，2026 年 8 月宣布全面量产；算力采用 **MGX ETL 机架**形态，与 **Vera Rubin NVL72** 协同设计，与 NVL72 属于同一代但独立的部署形态。
- **GB 世代没有 LPU**。GB200 NVL72 在官方文档里的角色是**被对比的基线**：在 400 TPS/用户这一档，官方称 VR NVL72 + LPX 的 TPS/MW 可达 GB200 NVL72 的 $35\times$，每兆瓦收入可达 $10\times$。
- 顺带说一句历史：这个机柜本来是 GTC 2025 的 **Rubin CPX**（“上下文/prefill 加速器”）构想，2025 年底 NVIDIA 通过授权/收购拿到 Groq 的 LPU 技术（金额口径不一，约 200 亿美元量级），CPX 机柜概念就被重构成了 LPX，**用途也从“加速 prefill”翻转成“加速 decode 里最怕延迟的那一段”**。

## 第二个前提也要修正：它数量不少，只是“装不下大模型”

LPU 并不是少数几个，一台机柜就有 **256 颗**：

| 层级 | 规格 |
|---|---|
| 单颗 Groq 3 LP30 | 500 MB 片上 SRAM、约 150 TB/s SRAM 带宽、96 条 112 Gbps C2C（合计 2.5 TB/s 双向） |
| 单个 2U 计算托盘（×16） | 16 颗 LP30、8 GB SRAM、2.4 PB/s、19.2 PFLOPS FP8、可挂 up to 512 GB DRAM（fabric expansion logic）+ 256 GB（host CPU），带 BlueField-4 |
| 整柜（16 tray） | 256 颗 LPU、**128 GB SRAM**、40 PB/s、640 TB/s scale-up、315 PFLOPS FP8 |

关键点：**128 GB 是它能装下全部权重的上限**。2T 参数模型用 FP8 计算需要约 2 TB 权重，比一个 LPX 机柜大一个数量级。所以它从来不是“放模型的柜子”，而是“放模型某一部分的柜子”——这正是它能和 GPU 柜分工的前提，而不是缺陷。

## 它如何与 GPU 协作运行负载

一句话：**在 decode 循环里做“工序拆分”（disaggregation），并用 Dynamo 当调度器**。官方（及第三方 benchmark 文章）给出三种可落地配置：

| 配置 | GPU 柜做什么 | LPU 柜做什么 | 跨柜传什么 |
|---|---|---|---|
| **标准 prefill–decode 分离** | 做 prefill、建 KV cache | 权重常驻 SRAM，**独自跑完整 decode** | 一次 KV cache（GB 级，但每请求只传一次） |
| **Attention–FFN 分离（AFD）** | 算 attention，KV cache 留在 HBM/DRAM | 算 FFN / MoE expert | **每层每个 token 传一次中间张量**（几十 KB） |
| **外部 draft（投机解码）** | 大目标模型做 verify + commit | 跑小 draft 模型先行生成 | 只传 draft token |

官方原文的关键描述是：GPU 负责“上下文规模大、吃吞吐和大内存”的部分（prefill、全上下文 attention），LPU 负责“小 batch 下最容易暴露抖动”的部分（**稀疏 MoE 的 expert FFN 和 pointwise 算子**）——注意这跟直觉相反，**attention 留在 GPU 上**，因为 KV cache 太大，塞不进 SRAM。

### 为什么少量 LPU 就能接住 GPU 的活——算一下就明白了

AFD 之所以能跨柜跑，是因为它交换的数据量极小：

- 每层每 token 要传的是 hidden state：$h \times 1\text{ B}$（FP8）。取 $h=8192$，每层 $8\text{ KB}$；60 层约 $0.5\text{ MB}$/token。
- 对比 PD 分离方案：一个 100K 上下文的请求，KV cache 约 $10^5 \times 60 \times 8\text{ KB} \approx 48\text{ GB}$。

两者相差约 $10^5$ 倍。**AFD 把“跨机架传输”从搬库房变成了传一封信**，这是它能成立的全部秘密。反过来，它的失效条件也很清晰：每层的网络往返必须远小于该层计算时间。以 1000 TPS/用户、60 层计，每层预算只有约 $16.7\ \mu s$，跨柜往返要压到个位数微秒——所以 LPU 这侧必须靠**编译期确定性调度（预生成 C2C 传输时间表、320 字节向量的计算-通信重叠、点对点直连免仲裁）**把 first-bit latency 压到最小，跨柜那段则靠 Spectrum-X / BlueField-4 的低开销传输。也正因为 first-bit latency 是瓶颈，**小 batch 下用 TP 硬凑算力反而会亏**——这正是 GPU 世界的强项（大批量摊薄协调成本）和 LPU 世界的强项（小批量、确定、低抖动）被拼在一起的原因。

<details>
<summary><b>实测数据与几个参考点（点击展开）</b></summary>

- Artificial Analysis 100K 上下文基准：Gemma 4 31B 在单台 LPX 上 **3431 output tok/s**（10K 上下文 3382 tok/s；对比最快的公有 API 端点 870 / 1402）。31B FP8 ≈ 31 GB，塞进 128 GB SRAM 毫无压力——这恰好说明**单柜能“独占”的是 30B 级模型**。
- SPEED-Bench 编码题：中位 4767 tok/s，P80 5520 tok/s。
- 功耗/经济学：官方口径 35× TPS/MW、10× 收入/MW（对 GB200 NVL72，400 TPS/用户档）；2T MoE + 400K 上下文是其目标场景。
- 生态落地：Nebius 在 Token Factory 里先上 VR + LPX；CoreWeave 用 Spectrum-X 多平面连 VR 机架。
</details>

<details>
<summary><b>“堆一万片”这个直觉错在哪（点击展开）</b></summary>

1. **容量侧**：一万片 LP30 = 5 TB SRAM，确实能装下 2T FP8 权重，但那是约 39 个机柜、10+ MW 的纯 LPU 开销，且仍需 GPU 做 prefill 和 attention（KV cache 在 HBM 里），经济上不成立。现实是“**若干 GPU 柜 + 少量 LPU 柜**”，LPU 只承载 decode 中最敏感的一段。
2. **扩展域侧**：256 颗是一个 C2C spine 内的紧耦合域（官方称可跨柜延伸），但跨出去就退化为普通网络，确定性调度的优势随距离衰减。
3. **收益侧**：LPU 的价值来自“确定性 + SRAM 带宽”，不来自 FLOPS 堆叠（315 PFLOPS FP8 相比 GPU 柜并不夸张）。多堆一颗不会让单 token 的关键路径更短，**边际收益递减**。
</details>

**一句话**：LPU 是在 **Vera Rubin** 体系里（不是 GB），以 **256 颗/柜的独立 MGX ETL 机柜**形态，和 VR NVL72 组成“GPU 管上下文与 attention、LPU 管 FFN/MoE 解码”的异构双引擎，靠 Dynamo 在**每层只交换一个中间 token**的低通信量下缝合起来——所以它不需要、也不应该堆到一万颗。

Sources: NVIDIA 技术博客《Inside NVIDIA Groq 3 LPX》(developer.nvidia.com，2026-03-16)、《Groq 3 LPX 如何在长上下文实现超快交互性》(developer.nvidia.cn，2026-08)、英伟达中国博客《随着 Groq 3 LPX 全面量产…》(2026-08-24)、`nvidia.com/en-us/data-center/lpx`。厂商自报性能数字请按“官方口径”看待。

---
## 🧑‍💻 User

拓展下AF分离的相关实践，AF 分离（Attention-FFN Disaggregation，业界也叫 AFD / DMA / DEP）可以说是 2025–2026 年超大规模 MoE 推理继「PD 分离」之后最重要的架构演进
1. 为什么 PD 分离之后还要做 AF 分离？
2. 业界的代表性实践
3. AF 分离的最大工程门槛（为什么不是无脑银弹）

---
## 😀 默认助手 (7)

## 一句话回答三问

1. **PD 分离只切了 “prefill vs decode”，但 decode 内部还藏着一对成本结构完全相反的计算**——attention 是**纯带宽、随上下文线性增长、batch 摊不薄**的；FFN/MoE 是**算力密集、权重可被 batch 摊薄**的。把两者绑在同一张卡上，等于强制做二选一。
2. **实践已经从论文走到机柜**：StepFun Step-3 是第一个工程化 AFD（2025-07），2026 年则在两条路上爆发——同构 GPU 上的 AFD 引擎（FastAFD 等）和**硬件异构**（VR NVL72 + Groq 3 LPX、d-Matrix GPU-XPU、ReRAM 近存 FFN 池）。
3. **最大门槛不是“传得多”，而是“每层都要来回一次”**：AFD 的通信量比 PD 分离小 $10^5$ 倍，但它是**每层都落在关键路径上的串行往返**，延迟按层数累积。因此 AFD 实际上是网络架构问题，而非算力问题——这也是它必须绑定在 scale-up 域或超节点上、而且经常赢不了 wide EP 的原因。

---

## 1. 为什么在 PD 分离之后还要做 AF 分离

### 1.1 PD 分离解决了“阶段异质”，没解决“算子异质”

PD 分离的资源画像对比很清楚：prefill 是**算力受限**的大 GEMM（算术强度高、可大批量），decode 是**带宽受限**的顺序解码（算术强度约 $1\text{-}2$ FLOP/byte）。但把 decode 单独拉出来之后，它内部仍是两种计算的混合：

| 维度 | Decode 里的 attention | Decode 里的 FFN / MoE |
|---|---|---|
| 每 token 访存量 | $\approx L \cdot 2n_{kv}d_h b \cdot N_L$，**正比于上下文长度** | $\approx P^{\text{active}}_{\text{FFN}} \cdot b$，**正比于激活参数** |
| 算术强度 | 极低（读整个 KV 算一次加权和） | 高（专家 FFN 是稠密 GEMM） |
| 对 batch 的敏感度 | **几乎不摊薄**：每个请求的 KV 都不一样，$B$ 变大读量线性变大 | **高度摊薄**：权重读一次服务整批 |
| 最优并行 | TP / 序列并行，通信是 broadcast + all-reduce，**延迟敏感** | EP（wide EP），通信是 dispatch/combine all-to-all，**带宽敏感** |
| 资源诉求 | **KV 容量**（HBM 越大越好）+ 带宽 | **权重带宽 / FLOPS**，最好权重量产能常驻 SRAM |

代入具体数字：$L=100\text{K}$、GQA 每层每 token 约 $4\text{ KB}$、60 层，则单 token 要读约 $24\text{ GB}$ 的 KV；而同代 MoE 的激活 FFN 权重约 $10\text{ GB}$（FP8）。**在长上下文下，attention 和 FFN 的“内存流量账单”已经同一个量级了，但一个纯带宽、一个纯算力。**把这两种需求放在同一张卡上：想提高 batch 以提高 FFN 利用率，attention 的带宽会按 $B$ 线性增加；想通过降低 batch 来让 attention 更快，FFN 则完全无法高效运行。这个矛盾无法靠调度解决，只能靠拆分解决。

### 1.2 为什么在 2025–2026 年才成为主流

三个前提同时成熟：

- **上下文从 4K 涨到 100K–1M**：attention 的访存量 $\propto L$，把时间占比从“可忽略”推到“主导”。
- **MoE 成为主流形态**：FFN 变成海量专家权重（容量/带宽问题）+ 小激活比例（算力效率问题），同时让 FFN 侧天然适合 EP 拆分。
- **工作负载形态变化**：long-CoT 输出、prefix caching、agentic 多轮复读上下文——**decode 在整个服务时长中的占比被系统性抬高**（官方文档明确把 prefix caching 列为“decode 份额上升”的推手之一），而且在 3000+ TPS/用户这一档，TPOT 抖动直接变成产品体验。

论文侧把这件事说得很直接：一旦进入 AFD，问题的性质从“算得快不快”变成“能不能把计算和通信按流水对齐”。FastAFD 给出的收益分解是我见过最有用的一句经验公式：

$$\text{AFD 加速} = \frac{\text{batch gain} \times \text{overlap gain}}{\text{disaggregation cost}}$$

- **batch gain**：attention 侧不用装专家权重，HBM 和算力可以全给 KV 与 attention，batch 能开更大；
- **overlap gain**：一个 microbatch 的 MoE 和另一个的 attention 重叠执行，step 时间变短；
- **disaggregation cost**：被划给 FFN 池的那部分 GPU 不再服务 attention。

这三项之比解释了“为什么有些模型赢、有些不赢”——而不是任何单一指标。

---

## 2. 业界的代表性实践（2025–2026）

### 2.1 模型侧：AFD 第一次和模型结构联合设计

- **StepFun Step-3（2025-07，arXiv:2507.19427）** 是 AFD 的工程化起点：321B MoE、激活 38B，一边用 MFA 压 KV，一边把 attention 与 FFN 拆进两个专用子系统。公开数字是 Hopper 上 **4039 tok/s/GPU（50 ms TPOT SLA, 4K 上下文, FP8, 无 MTP）**，同口径下 DeepSeek-V3 为 2324。**关键洞察：AFD 必须和注意力结构一起改**——否则你只是把瓶颈搬了个房间。
- 由此派生的一个 2026 年新方向：**切分维度本身也可以改**。SQD（arXiv:2609.13134）主张按“二次 attention vs 亚二次 attention”切，而不是按算子切；在 Rubin+LPX 的解析模型里，比最好的 AFD 基线可达 $1.2\text{–}1.5\times$ 更低延迟、最高 $3.6\times$ 吞吐。

### 2.2 系统侧：同构 GPU 上的 AFD 引擎

- **FastAFD（arXiv:2611.07149，开源）** 是第一个认真回答“在 GB200 NVL72 这种 rack-scale NVLink 上，AFD 到底赢 wide EP 多少”的工作：**Qwen3 $1.17\times$、Qwen3.5 $1.16\times$、MiniMax-M2.5 打平**。同时给出误差 3% 的解析模型，可**在部署前判断值不值得切**。它还有个极具指向性的结论：**如果专家权重能常驻片上 SRAM（即 Groq LPX 那类设备），disaggregation cost 基本消失，理想加速比可到 $2.48\times$**——这就是 NVIDIA 为什么要买 LPU 的量化理由。
- **“How Far Can Disaggregation Go?”（arXiv:2605.28302）**：在严格 TTFT/TPOT SLO 下，AFD 在 DeepSeek-V3.2 上能维持约 **4k tok/s** 系统吞吐，而**非 AFD 部署在该 SLO 下不可行**——这是“AFD 是 SLO 工具而非吞吐工具”的最好证据。
- **HELIX（arXiv:2611.06513）**：干脆放弃“固定切 prefill/decode/attention/FFN”的思路，改成 vLLM 上**算子粒度的动态分区**，比标准 AFD 再快最多 $3\times$（混合 SSM 模型 $3.5\times$）。趋势很清楚：**固定 AF 边界正在被“可搜索的分区”取代**。
- **AFORE（arXiv:2610.03203）** 专治 AFD 特有的病：专家不均衡——见 §3.3。

### 2.3 硬件侧：异构成对出现（这才是 2026 年的主线）

| 组合 | 切法 | 公开数据 |
|---|---|---|
| **VR NVL72 + Groq 3 LPX** | GPU 做 prefill + decode attention（KV 留 HBM/DRAM），LPU 柜做 FFN/MoE | 400 TPS/用户档对 GB200 NVL72 宣称 $35\times$ TPS/MW、$10\times$ 收入/MW；单 LPX 柜 Gemma 4 31B @100K 实测 3431 tok/s |
| **d-Matrix GPU + XPU 混合推理**（OCP, 2026-10） | attention 留 GPU、FFN 上内存型 XPU | 官方口径 token 延迟减半 |
| **ReRAM 近存 FFN 池**（arXiv:2608.13962） | H20 做 attention + ReRAM 近存做 FFN | 相比同构 H20 池，TPOT 降低 $1.25\text{–}10.4\times$ |
| **AMMA（MICRO 2026）** | 反思“attention 一定要放 GPU”：用 memory-centric chiplet 承接长上下文 attention | 比 H100 **attention 延迟低 $15.5\times$** |

一个有意思的反向意见也值得记住：**AFD 把 GPU 当成一切的中心**这件事正在被质疑——如果 attention 本质上是内存受限的，那么“算力过剩的 GPU 来做 attention”本身就是浪费。

### 2.4 编排与容量规划：工具链开始补齐

- **NVIDIA Dynamo** 是官方 AFD 编排层（KV-aware routing、低开销交接、按延迟目标调度）。
- 学术侧出现了整类“**该不该切 / 怎么配比**”的工作：AFD-Ledger（arXiv:2608.04502）做部署选型；Analytical Provisioning（arXiv:2601.21351）给出 $rA\text{–}1F$ 拓扑下 A/F 比例的闭式规则（分 attention-bottleneck / communication-bottleneck / FFN-bottleneck 三个区间，预测与仿真最优差 10% 内）；ECO（arXiv:2610.08373）则把能耗也纳入配置搜索。
- 仿真器（HeteroPanacea / Frontier / TokenSimV3）成了 2026 年的刚需——因为**每次部署试错的成本太高**，而 AFD 的收益对工作负载极其敏感。

---

## 3. 最大工程门槛：为什么 AFD 很难规模化实施

按“先受什么限制”排序：

<details>
<summary><b>① 通信在关键路径上，且延迟按层数累积（第一门槛）</b></summary>

PD 分离传的是**一次** KV cache（GB 级，但每请求一次，走带宽）；AFD 传的是**每层每 token** 的中间张量（KB 级，但每层一次，走延迟）。这是两种完全不同的物理限制——2026 年有篇论文把这件事测得很漂亮（arXiv:2611.20893，轨道数据中心场景）：**PDD 受链路容量限制，但链路够快时可容忍上千公里分离；AFD 受传播延迟限制，attention 与 expert 实例必须待在约 1 公里以内**。

算一下预算就明白有多严：

$$T_{\text{step}} \gtrsim \sum_{l=1}^{N_L}\Big(\max(t^{\text{attn}}_l,\ t^{\text{ffn}}_l) + \text{RTT}\Big)$$

$N_L=60$、目标 1400 tok/s（0.71 ms/step）时，每层只有约 $12\ \mu s$；要做出 3000+ tok/s，每层预算掉到 $5\ \mu s$ 量级，**跨机架往返必须 ≤ 1–2 µs，否则网络本身就占掉一半时间**。这就是为什么：

- AFD 天然被绑死在 **rack-scale NVLink 域**（NVL72）或**专门设计的确定性 C2C 织网**（LPX 的 96×112G C2C + 编译器预排时间表）上；
- 只有以太网（哪怕 RDMA）跨越机柜的 AFD，收益会被 RTT 吃掉，除非把 batch 攒得很大——而攒大 batch 又杀死了高交互性场景的意义。
</details>

<details>
<summary><b>② “死区”与离散化惩罚：多加 FFN 实例并不线性变快</b></summary>

arXiv:2602.09721 把 roofline 扩到通信层后指出的问题非常致命：**在标准集群上存在一个 dead zone——增加 FFN 实例数不能提升 HFU**，因为计算量被 scale-out 带宽卡住，算子活跃时间相对固定延迟预算越来越短。

更麻烦的是**离散性**：EP 可以连续调节 batch（细粒度、平滑），而 AFD 的扩缩是**节点级整数跳跃**，负载不均的惩罚比 EP 大得多。这就解释了 FastAFD 在 GB200 NVL72 上只赢 wide EP 十几个百分点——**wide EP 是 AFD 最强的对照组，并非弱基线**。AFD-Ledger 的结论也一致：**同构硬件下，AFD 只在少数配置里提升固定预算吞吐**；要赢，必须靠硬件互补性（heterogeneous AFD）而非“把设备随便分一分”。
</details>

<details>
<summary><b>③ MoE 专家倾斜在 AFD 下被放大（最容易被低估）</b></summary>

AFORE 的观察值得单独拎出来：在 colocate 部署里，某个 expert 过载只会让那一步略慢；**一旦 FFN 成为独立流水级，过载的 expert 直接拖慢整个 FFN 阶段**，端到端性能跟着完蛋。

于是 AFD 额外引入了 colocate 时代不存在的一套系统工程：microbatch 级的**专家迁移**（趁 overlap 窗口做，用 NVLink 迁权重）、**按即将到达的 token 分布做放置**（AFD 恰好提前暴露了这部分信息）、需求预取、专家复制。AFORE 在 110B MoE 上拿到 $10.1\text{–}17.6\%$ 吞吐提升，**而相对静态放置是 $+29.8\%$**——换句话说，**不动态迁移的 AFD，会把架构收益全部赔进去**。
</details>

<details>
<summary><b>④ 静态配比 vs 随机负载：A/F 比例是永久性设计债务</b></summary>

attention 侧的负载随 KV 增长**漂移**（每个 slot 上的请求被随机长度的新请求替换），而且 **128 个 attention worker 之间是 barrier 同步——整步由最慢的那个决定**。A/F 配比错了就出现 step-level blocking 和设备空转，而这种错误在硬件采购阶段就永久固定了。

这就是为什么会出现闭式配比理论（把最优 A/F 分解成 attention / 通信 / FFN 三种瓶颈区）和整类选型工具。**实践含义：AFD 集群必须按"目标 SLO + 目标模型 + 目标上下文分布"来定制配比，不能当作通用基础设施卖。**
</details>

<details>
<summary><b>⑤ 软件栈复杂度近似平方级增长</b></summary>

两套引擎（不同并行策略、不同 batch 语义）、跨进程的 CUDA Graph 拼接、microbatch 流水调度、KV 归属与 prefix cache 复用、两侧量化/精度差异、确定性 vs 异步执行的混合调试、可观测性（你要同时看两个池的 P99）、故障域翻倍、容量规划缺工具。这也是 2026 年仿真器（Frontier / TokenSimV3 / HeteroPanacea）突然变成刚需的原因：**真实集群试错成本太高**。
</details>

<details>
<summary><b>⑥ 它本来就不该用在这些场景（重要：AFD 不是银弹）</b></summary>

- **Dense 模型**：attention 与 FFN 的计算比固定且两者都算力密集，剥离后的通信是纯开销。AFD 的收益建立在“MoE 稀疏 + 长上下文”之上。
- **短上下文 + 大批量离线吞吐**：attention 访存量小，colocate + wide EP + 连续 batching 几乎总是更优。
- **专家粒度细 / 稀疏度极高**：active 专家 union 膨胀，FFN 池的权重流量摊不薄，反而被稀疏路由拖死（这也是为什么 ReRAM 那类工作要专门设计 coactivation-aware 放置）。
- **网络不在微秒级**：跨机柜/跨楼的 AFD 基本无意义。
- **规模太小**：几十张卡以内，disaggregation cost（被划走的 GPU）永远大于 overlap gain。
</details>

<details>
<summary><b>⑦ 一个反潮流的正确答案：别固定切分（HELIX 路线）</b></summary>

固定切 attention/FFN 本质上是一个**静态假设**，而工作负载、模型结构（MoE / 混合 SSM / 亚二次 attention）都在变。HELIX 的做法是：初始化时用 profiling + 动态规划自动求解**算子级放置**，把新硬件当 subgraph executor 插进来。它比标准 AFD 快最多 $3\times$，说明**“AF 分离”很可能只是过渡形态，最终形态是“可搜索的异构算子放置”**。同理，SQD 按“二次/亚二次 attention”切、AMMA 把 attention 挪到内存中心芯片，都在挑战“AF 二分法”这个前提。
</details>

---

## 4. 给你的判断清单（评估是否该上 AFD）

| 问题 | 若答案是“否” |
|---|---|
| 模型是 MoE 且专家粒度较粗、稀疏度不过高？ | dense / 细粒度专家 → 别做 |
| 生产流量由长上下文 + 严格 TPOT 的高价值请求主导？ | 离线吞吐为主 → colocate + wide EP |
| attention 与 FFN 能落进同一个微秒级互联域（NVL72 / 超节点 / 专用 C2C）？ | 跨机柜 → 收益会被 RTT 吃掉 |
| 被划给 FFN 池的算力，能被 overlap gain 赚回来？ | 先用 FastAFD 那类解析模型算账，别直接上 |
| 有动态专家放置 / 迁移能力，或专家分布足够均匀？ | 静态放置会赔掉全部收益 |
| 有能力做 A/F 配比的容量规划与仿真？ | 会掉进 step-level blocking |

**一句话**：PD 分离切的是“时间上的两个阶段”，AF 分离切的是“空间上的一种算子对”——前者的瓶颈是带宽、可以靠距离容忍；后者的瓶颈是**每层一次的往返延迟**，因此它注定是一种“贴着互联拓扑生长”的架构。它在 2026 年真正成功的形态，是**模型结构（MFA/亚二次 attention）+ 硬件异构（SRAM 常驻权重的 LPU / 近存 FFN）+ 可搜索的算子放置**三者同时改，而不是把现成模型在一个集群上切成两半。

> 来源说明：Step-3、FastAFD、AFORE、AFD-Ledger、HELIX、SQD、AMMA、ReRAM-FFN、AFD 挑战分析等均为 arXiv 预印本（编号已在正文标注，多数 2026 年、部分未经同行评审）；NVIDIA 的 LPX/Dynamo 数据为厂商口径；d-Matrix 为 OCP 2026 官方发布口径。跨域定量结论（尤其 $35\times$、$2.48\times$ 这类理想值）建议按“特定工况下的上限”理解。

---
## 🧑‍💻 User

pd分离和af分离是不是兼容的？只考虑一种策略，在网络拓补相同，卡数（这里假设是同一型号）相同的情况下，pd分离和af分离哪一种策略可以做到最高的tps？如果假设总卡数相同但是卡型不同（例如H20、H200），情况会如何变化？

---
## 😀 默认助手 (7)

## 先把结论放在前面

| 问题 | 答案 |
|---|---|
| PD 与 AF 兼容吗？ | **兼容，而且正交**（一个按“阶段”切，一个按“算子”切）。生产中它们以 **PDAF 四段式**组合出现；但每增加一条分段边界，就多**一处通信接缝 + 一套静态配比**，所以只在大规模、SLO 分层时值得。 |
| 同卡同拓扑，只选一种，谁的 **TPS** 高？ | **取决于你怎么定义 TPS**。<br>① 若指“无延迟约束下的最大聚合 TPS” → **PD 分离**（因为该目标会促使你增大 batch，而增大 batch 正好让 AF 的 batch gain 归零，只剩 disaggregation cost）。<br>② 若指“给定 TPOT/TTFT SLO 下的最大 TPS”，且 $L \gtrsim 10^5$、输出占主导 → **AF 分离**（此时 PD 几乎没收益，AF 是唯一能提升 TPS 的手段）。 |
| 同卡数、异构卡（H20/H200）？ | **AF 的理论上限被显著抬高**——因为 AF 的切分轴（带宽 vs 算力）与 H20/H200 的不对称轴（带宽充足、算力不足）**完全对齐**；PD 的切分轴（阶段）则对不齐。但异构也让 AF 的**接缝成本变高**（异构池之间通常只能走以太网，而不是 NVLink）。 |

---

## 1. 兼容性的真实含义：正交，但每次切分都会新增一处通信接缝

两者切的是不同的维度：

- **PD**：按**请求生命周期**切（prefill 一次 / decode $O$ 次），切完每一段内部仍是“attention + FFN”的混合。
- **AF**：按**算子类型**切（attention 读 KV / FFN 读权重），切完每一段内部仍要跑完整条序列。

所以四段式 PDAF（prefill–decode–attention–FFN）在结构上是自洽的，2026 年有工作专门仿真过：HeteroPanacea（arXiv:2608.03741）发现 **4-way PDAF 在不同模型上“最一致地”提升吞吐**，而单纯 PD 可带来最高 $+75\%$。NVIDIA 自己的产品形态也是组合的：prefill 在 GPU 池、decode 走 GPU（attention）+ LPU（FFN）的 AFD 环。

但组合的代价是**接缝数量平方增长**：

| 段数 | 接缝数 | 每条接缝传什么 | 每条接缝的容忍度 |
|---|---|---|---|
| 2（PD） | 1 | KV cache，$O(L)$ 字节，**每请求一次** | 高（可跨机柜、可容忍百毫秒级） |
| 2（AF） | 1 | 中间张量，$O(h)$ 字节，**每层每 token 一次** | 极低（必须微秒级） |
| 4（PDAF） | 3（其中 1 条是低延迟敏感的） | 上面两类 | 混合 |

**这就是核心不对称**：PD 的接缝成本按输出长度摊薄，AF 的接缝成本永远在关键路径上。一条接缝是“每请求摊销”，另一条是“每 token 固定税”。后面的所有结论都从这推出来。

<details>
<summary><b>两条接缝的税，算出来看（点击展开）</b></summary>

设 $N_L = 60$ 层，100K 上下文，GQA 每层每 token KV 约 $4\text{ KB}$。

**AF 的税（固定，不可摊薄）**：

$$\delta_{\text{AF}} = N_L \times \text{RTT} = 60 \times \text{RTT}$$

| 接缝介质 | RTT | 光网络就吃掉的 TPOT | 单用户上限 |
|---|---|---|---|
| 片间 C2C / 同域 NVLink | $\sim 2\ \mu s$ | $0.12\text{ ms}$ | $\approx 8300$ tok/s |
| 跨节点 NVLink 域 | $\sim 5\ \mu s$ | $0.30\text{ ms}$ | $\approx 3300$ tok/s |
| 以太网 RDMA | $\sim 15\ \mu s$ | $0.90\text{ ms}$ | $\approx 1100$ tok/s |

**PD 的税（按输出长度摊薄）**：KV 总量 $= 10^5 \times 60 \times 4\text{ KB} \approx 24\text{ GB}$，走 8×400 Gbps ≈ $400\text{ GB/s}$ 的链路需 $60\text{ ms}$/请求。

$$\text{PD 开销占比} = \frac{60\text{ ms}}{O / \text{TPS}_{\text{user}}}$$

输出 1000 token、1000 tok/s（1 秒）→ 开销 $6\%$；输出 200 token、1000 tok/s（0.2 秒）→ 开销 $30\%$。**这就是 $L/O$ 决定 PD 成败的原因。**
</details>

---

## 2. 同卡、同拓扑、只选一种：谁 TPS 更高

### 2.1 先定义“TPS”，否则问题无解

三种常见定义会给出完全相反的答案：

1. **聚合吞吐 TPS（tokens/s/cluster，或 /MW）**：不看延迟。
2. **SLO 约束下的 TPS**：TPOT ≤ $x$ ms、TTFT ≤ $y$ ms。
3. **是否计入 prefill token**：长上下文负载里，输入 token 往往比输出多一个数量级，把 prefill 计入后 TPS 统计会被 prefill 主导——这会让 PD 天然“看起来”更好。

### 2.2 无 SLO 约束 → PD 赢（甚至“不分离”可能更优）

在纯吞吐目标下，最优解永远是**把 batch 开到最大**。而 batch 一大：

- MoE 的权重流量被摊薄，**AF 的 batch gain 直接消失**，剩下来的只有 disaggregation cost（被划给 FFN 池的那些卡不再服务 attention）；
- 同时也需要指出：**AF 的存在意义本来就是“小 batch 下保护延迟”**。你用“最大化 TPS”去问它，等于在问一辆 F1 赛车的载货量。

2026 年的实测数据高度一致：FastAFD 在 GB200 NVL72 上对比**最强**的 vLLM wide EP 只有 $1.17\times$（Qwen3）、$1.16\times$（Qwen3.5），在 MiniMax-M2.5 上**打平**；AFD-Ledger 干脆说“**同构硬件下 AFD 只在少数配置里提升固定预算吞吐**”。而 PD 分离在常规同构集群上的收益可以到 $+75\%$（HeteroPanacea）。

**所以：同构、同卡、同拓扑、无延迟约束，只选一种——选 PD。** 这不是因为 PD 更“高级”，而是因为 PD 的收益与模型结构无关、与网络质量解耦、且它的税按输出摊薄。

### 2.3 给定严格 SLO → 长上下文档位上 AF 是唯一解

反过来，如果 SLO 把 batch 压死（每个用户要 3000+ tok/s，batch 天然上不去），局面反转：

- PD 分离之后，decode 池里 attention 与 FFN 的矛盾**原封不动**——你只是把矛盾从“prefill vs decode”搬到了“decode 内部”。而在长上下文下，attention 的访存 $\propto L$ 又不被 batch 摊薄，它会独吞带宽。
- “How Far Can Disaggregation Go?”（arXiv:2605.28302）的结论很干脆：在严格 TTFT/TPOT SLO 下，AFD 能在 DeepSeek-V3.2 上维持约 **4k tok/s** 系统吞吐，而**非 AFD 部署在该 SLO 下直接不可行**（不是慢，是做不到）。

此时 PD 的收益也几乎归零——因为输出长（$O$ 大），prefill 占比小，分离出去的 prefill 池没事干。

### 2.4 决策表（同构、同卡、同拓扑）

| 工作负载形状 | 只选一种 | 原因 |
|---|---|---|
| 长输入 + 短输出（RAG、长文档 QA、代码仓库摄入） | **PD** | $L/O$ 巨大，prefill 算力主导；AF 的收益在短暂的 decode 里摊不回来 |
| 短输入 + 长输出（聊天、长 CoT） | **都不太行 / 略偏 AF** | prefill 占比小 → PD 无收益；若 $L$ 小，AF 的收益也小 → **最优可能是 colocate + wide EP** |
| 长输入 + 长输出（agentic coding、多轮 agent） | **AF**（接缝在微秒域时） | 两个阶段都重，但 decode 占主导且 SLO 严；AF 是唯一能同时护住 TPOT 和吞吐的切法 |
| 离线批处理 / 高并发免费档 | **PD 或干脆不分离** | 大 batch 下权重天然摊薄，任何细粒度切分都是净损失 |

**一句话**：**PD 是“提高吞吐的通用工具”，AF 是“在延迟被锁死时保住吞吐的专用工具”**。因此实践中正确的投资顺序是先 PD（收益稳定、对网络容忍、与模型无关），再在长上下文高端档位上投 AF——这也是 NVIDIA 的产品排布逻辑（先 NVL72 的 PD 与 KV 卸载，再用 LPX 把最高端那一段的延迟压低）。

---

## 3. 异构卡（H20 + H200）会怎么变

### 3.1 先看这两种卡是什么形状

| | H200 SXM | H20 | 比值 |
|---|---|---|---|
| FP8 稠密算力 | ~990 TFLOPS | ~296 TFLOPS | **H20 ≈ 30%** |
| HBM 带宽 | 4.8 TB/s | 4.0 TB/s | **H20 ≈ 83%** |
| HBM 容量 | 141 GB | 96 GB | ~68% |
| NVLink | 900 GB/s | 900 GB/s | 1:1 |
| TDP | ~700 W | ~400 W | ~57% |

**H20 是一种“带宽充足、算力不足”的卡**——恰好是“算力不足、带宽充足”这种形状。而 attention 在 decode 里**几乎不消耗 FLOPS**（算术强度 $1\text{–}2$ FLOP/byte），FFN 在 batch 足够大时**几乎不消耗带宽**。这意味着：

> **H20 与 attention、H200 与 FFN 是近乎完美的互补对。**

### 3.2 于是异构把两种策略的收益结构彻底改写

**PD + 异构**（H200 做 prefill、H20 做 decode）：

- prefill 侧：H200 算力充足，✅。
- decode 侧：H20 要同时做 attention（带宽敏感，✅ 合适）**和 FFN（算力敏感，❌ 只有 H200 的 30%）**。**FFN 立刻变成 decode 池的瓶颈**，你手上那堆 H200 的算力优势在被划到别的池子里，decode 却拿不到。
- 结论：PD 只对上了“一个半”的资源画像。

**AF + 异构**（H20 做 attention 池、H200 做 FFN 池）：

- attention 池：把 H20 的 4.0 TB/s 用到接近饱和，FLOPS 闲着**无所谓**（attention 本来就不用）；
- FFN 池：把 H200 的 FP8 算力用到接近饱和，带宽闲着**也无所谓**；
- 相当于把“硬件短板”与“算子短板”对齐，**接近“各取所长之和”的上界**。

这解释了为什么 2026 年所有异构推理产品都长成“两种不同形状的芯片拼起来”（VR NVL72 + LPX、d-Matrix GPU+XPU、H20-attention + ReRAM-FFN），而不是“同一种芯片 + 更好的调度”。**AF 的收益由硬件不对称性放大**：同构 GPU 上 FastAFD 只有 $1.16\times$，而在 SRAM 常驻权重的设备上，其解析模型给出的理想加速比是 $2.48\times$。

### 3.3 但异构同时会把 AF 的接缝成本抬高

这一点最容易被忽略，而且往往决定成败：

- 同构 NVL72 里，AF 的接缝可以走 **NVLink**，RTT 在 $2\text{–}5\ \mu s$，前面那张表里还剩下 3300–8300 tok/s 的上限；
- **异构池之间通常做不到 NVLink 混插**（HGX 基板同构、SKU 不同），你大概率是“一片 H20 节点池 + 一片 H200 节点池 + 以太网”。于是 RTT 掉到 $15\ \mu s$ 量级，$\delta_{AF} \approx 0.9\text{ ms}$/token，**光网络就把单用户速度压在 1100 tok/s 以下**——恰好把 AF 想抢的那个高端档位（3000+ tok/s）给堵死了。

所以异构场景的准确表述是：

> **异构把 AF 的收益上限抬高了，同时也把它的实现门槛抬高了。** 只有当接缝仍落在微秒级互联域内（同机柜/同超节点/未来 C2C 融合）时，异构 AF 才真的能赢；否则 PD 仍是唯一稳健的一步，因为 PD 的税可以跨机柜。

而 AFD-Ledger 的结论补上了最后一刀：**异构 AFD 需要“部署级的硬件互补性”，而不是“按直觉把快卡给重活”**——因为卡片数量比例是整数、离散、且要匹配 A:F 的**时间**比例（再乘算力/带宽/价格比）。资源配比错了，AF 的收益会从正直接翻负。

### 3.4 最终形态是 PDAF + 异构，但它是一个搜索问题

- 理论上，**异构 + PDAF** 最接近最优：H200 做 prefill、H20 做 attention、H200（或专用 FFN 卡）做 FFN。
- 但此时你有 **3 条接缝 + 3 个静态配比** 要同时解，人力直觉必然出错——这就是 2026 年 AFD-Ledger、Analytical Provisioning（arXiv:2601.21351）、ECO、HeteroPanacea、TokenSimV3 这一类**部署选型/仿真工具必然出现**的原因。它们的共同结论是：**“该不该切”和“该切几比几”必须靠解析模型 + 搜索来回答，而不是靠“AF 是不是更先进”。**

---

## 4. 三段式总结

1. **兼容性**：PD 与 AF 正交，可组成 PDAF；但组合的价值只在“大规模 + 长上下文 + 严格 SLO + 微秒级互联”同时成立时才显现；否则额外的接缝会吃掉全部收益。
2. **同构单策略**：追求无约束最大 TPS → **PD**（AF 的 batch gain 在大 batch 下消失）；追求 SLO 下的最大 TPS 且 $L \ge 10^5$、输出主导 → **AF**（PD 在此档收益趋零）。判据就一条：**接缝成本是“每请求摊销”（PD）还是“每 token 固定”（AF）**。
3. **异构**：AF 与“带宽充足、算力不足”的卡形天然互补，理论上限被抬高（H20-attention + H200-FFN 接近各取所长之和）；但异构池之间往往只能走以太网，$\delta_{AF}$ 从 $0.3$ ms 涨到 $0.9$ ms，可能直接把它想服务的档位堵死。**异构更青睐 AF，也更考验 AF 的接缝。** 若要同时上异构和 PDAF，请把它当作一个部署搜索问题，而不是架构选择题。

---
## 🧑‍💻 User

假设机间400/800G IB，交换机背板无限大，卡间互联是8way nvl，卡总数相同，不同卡型显存大小相同，算力足够，模型1TA50B，AF分离与PD分离可以承受的kv总和谁大一些？

---
## 😀 默认助手 (7)

## 结论先行

只看**纯容量账**：**AF 分离能承受的 KV 总和更大**，而且优势是结构性的、可精确计算的：

> **AF 按“参数”切分，权重在全集群只存一份；PD 按“阶段”切分，prefill 池和 decode 池各自都必须装一份完整模型。**
> 所以同一批卡、同样显存下，**AF 天生多出「一个完整模型副本」的显存**——你这个 1T-A50B 在 FP8 下就是 $\approx 1000\ \text{GB}$，等于 **7 张 141 GB 卡的显存**。

但这个优势能不能兑现，取决于**KV 能驻留在哪个池里**：AF 的 KV 只能长在 **attention 池**，PD 的 KV 只能长在 **decode 池**。所以真正的判据是：

$$\boxed{\ \Delta = \mathrm{KV}_{AF} - \mathrm{KV}_{PD} = \underbrace{(N_A - N_D)M}_{\text{池份额差}} + \underbrace{k_D W - k_A W_A}_{\text{复制差}\approx W}\ }$$

$$\Rightarrow\ \Delta > 0 \iff N_D - N_A < \frac{W}{M} \approx 7\ \text{张卡}$$

**换成中文：只要「PD 的 decode 池」不比「AF 的 attention 池」多出 7 张卡以上，AF 的 KV 总和就更大；反之 PD 反超，而且可能反超得很夸张。**

---

## 1. 先把账目列清楚

参数（1T-A50B，FP8 每参数 1 B）：

| 项 | 值 | 说明 |
|---|---|---|
| 总参数 | $1000\ \text{GB}$ | $=W$ |
| attention + embed + norm | $\approx 25\ \text{GB}$ | $=W_A$，1T 级模型隐藏维大，但层数 × $4h^2$ 也就是几十 GB |
| expert / FFN | $\approx 975\ \text{GB}$ | $=W_F$，**稀疏度 5%，权重几乎全在这** |
| 单卡显存 | $M = 141\ \text{GB}$ | 你说各卡型显存相同，所以容量只跟“卡数 × 权重占比”有关 |

**PD 分离的最小权重占用**：两个池各要一份 $\to\ 2W = 2000\ \text{GB}$。
**AF 分离的最小权重占用**：互斥切分 $\to\ W_A + W_F = W = 1000\ \text{GB}$。

<details>
<summary><b>为什么这一份复制是“硬性”的，不是实现偷懒（点开看论证）</b></summary>

- prefill 必须跑完整个模型（attention + 所有层 FFN/MoE）才能产出 KV；
- decode 也必须跑完整个模型才能出 token；
- 两者被切开成两个池之后，**每个池都必须是“参数完备”的**，不可能让 prefill 借用 decode 的专家权重（跨池 all-to-all per layer，等于把 AF 的税加到 PD 身上，得不偿失）。
- 所以 PD 的权重账是 $k_P W + k_D W$，$k_{P},k_{D} \ge 1$，**最小就是 2W**；而 colocate（不分离）是 $1W$。**PD 相对 colocate 的净成本恰好是一个模型副本，AF 相对 colocate 的净成本是 0。**
</details>

---

## 2. 三档工况的数字（$N=72$，$M=141$ GB，总显存 10.15 TB）

| 工况 | PD 的池划分 | PD 的 KV | AF 的池划分 | AF 的 KV | 谁大 |
|---|---|---|---|---|---|
| **长上下文 + 高交互**（$L\ge10^5$，小 batch，decode 主导） | P:D = 9:63 | $63M - W = \mathbf{7.88\ TB}$ | A:F = 64:8 | $64M - W_A = \mathbf{9.00\ TB}$ | **AF +14%** |
| **短上下文 + 大批量**（FFN 算力主导） | P:D = 18:54 | $54M - W = \mathbf{6.61\ TB}$ | A:F = 18:54 | $18M - W_A = \mathbf{2.51\ TB}$ | **PD +163%** |
| **长输入 + 短输出**（prefill 主导） | P:D = 48:24 | $24M - W = \mathbf{2.38\ TB}$ | A:F = 60:12 | $60M - W_A = \mathbf{8.44\ TB}$ | **AF +254%** |

三个数都遵循同一个式子，差别只在**“非 KV 池”被算力需求撑大了多少**：

- 第一档：FFN 池 = 最小驻留（只需装下 975 GB 专家）→ **A 池几乎吃满全集群 → AF 兑现那 1 TB 优势**。注意 AF 的 A 池甚至比 PD 的 D 池**还多一张卡**（因为 $W_F < W$）。
- 第二档：短上下文下 FFN 变成算力主导，AF 被迫把 54 张卡给 FFN 池（**那 54 张卡的显存不能存 KV**），而 PD 的 decode 池虽然也要装 1 TB 权重，但至少整池都能存 KV → **PD 大胜**。
- 第三档：AF 的 FFN 池只要 12 张卡就够（decode 任务很轻），剩下 60 张全变 KV → **AF 大胜**；但此时 KV 需求本来就小（可以用作 prefix cache 来提高 prefill 有效吞吐，所以“空着也是有用”）。

**你这个设定（“算力足够”）本身是偏向 AF 的**：它把 FFN 池从“算力驱动扩张”退回“容量驱动最小驻留”，A 池因此能吃满剩余卡。

---

## 3. 8-way NVLink + 400/800G IB 的影响：改不了容量账，但可能改结论

容量是纯显存问题，你给的“交换机背板无限大”把带宽约束去掉了，所以上面的数字成立。但拓扑会通过**时间预算**决定这两个策略在高交互档位是否可行，进而间接改变最优池比例：

| | 接缝性质 | 在 8-way NVL + IB 下的具体表现 |
|---|---|---|
| **PD** | **带宽税，每请求一次** | 100K 上下文 KV $\approx 24\ \text{GB}$；800G 下 $0.24\ \text{s}$/请求。聚合看：$X$ tok/s、输出 $O$ 时 KV 流量 $=(X/O)\times24\ \text{GB/s}$，在 7.2 TB/s 聚合带宽下占比个位数 → **完全可承受**，只影响 TTFT，可与 decode 流水重叠 |
| **AF** | **延迟税，每层每 token 一次** | 60 层 $\times$ IB RTT（$10\text{–}15\ \mu s$，含 stack）$\approx 0.6\text{–}0.9\ \text{ms}$/token → **单用户 1100–1600 tok/s 的硬上限** |

更狠的一点：你的 FFN 池最小驻留是 **8 张卡 = 恰好一个 NVLink 域**。1T 的专家切到 8 张卡上，**任何一个 token 的 top-k 路由都可能跨节点 → 每层一次跨 IB 的 dispatch/combine all-to-all**（不只是 hidden-state 一次搬运）。这会把 AF 的每层税推到 $20\text{–}40\ \mu s$ 量级，$\delta_{AF}$ 变成 $1.2\text{–}2.4\ \text{ms/token}$，**3000 tok/s 那一档直接不可达**。

也就是说：**在容量上 AF 赢 1 TB；在拓扑上你这个配置（8-way NVL + IB）恰好是 AF 最难受的形状。** 这也是 NVL72 这种“把整个 decode 域做进 NVLink”的机柜存在的理由——它同时解决 PD 的 KV 搬运延迟和 AF 的每层往返。若拓扑只有 8-way NVL，**现实中你大概率仍然先选 PD**，不是因为容量，而是因为 AF 的税无法摊薄。

---

## 4. 若卡型不同但显存相同（H20 / H200 混布）

显存相同 ⇒ **容量公式不变**，但卡型通过“FFN 池需要多少张卡”这一项**直接决定 AF 的 KV 上界**：

$$\mathrm{KV}_{AF} \approx \big(N - N_F^{\min}\big)M - W_A,\qquad N_F^{\min} = \max\!\left(\frac{W_F}{M\epsilon},\ \frac{\text{FFN 算力/带宽需求}}{\text{单卡能力}}\right)$$

- **H20 型（带宽充足、算力 ~H200 的 30%）**：FFN 是算力密集的，算力不足 → $N_F$ 被算力项撑大 → **A 池变小 → AF 的 KV 容量下降**；同时 PD 的 decode 池也必须扩大（它要同时做 attention 和 FFN，算力不足对 FFN 的打击一样重），但因为 PD 的池子本身能存 KV，**受伤较轻**。→ **低算力卡让 PD 的相对优势变大。**
- **H200 型（算力充足）**：$N_F$ 退回容量最小驻留（~8 张卡）→ **A 池趋近 $N$，AF 的 KV 容量趋近上界 $NM - W_F$。** → **高算力卡让 AF 的容量优势最大化。**
- 注意“算力足够”这个前提**已经**把 H20 的问题抹平了；一旦恢复真实算力比，AF 的池划分会明显恶化。这也是为什么 2026 年的异构 AF 产品都要配一块“算力充足”的 FFN 卡（H200 / LPX / ReRAM 近存），而把带宽型卡留给 attention。

---

## 5. 两个会翻转结论的工程细节

<details>
<summary><b>① KV 池化 / 分层（PD 的反击手段）</b></summary>

如果允许把 KV 从 decode 池卸载到**其他池的空闲 HBM / host DRAM / CMX**（Mooncake、Dynamo KVBM、BlueField-4 那类），那么 PD 的 prefill 池那 $48M - W$ 的空闲显存（第三档里是 5.7 TB）就变成了**可用的 KV 仓库/prefix cache**。在你的“背板无限大 + 800G”前提下，回拉 24 GB 的成本只有 0.24 s/请求，且可命中复用、可重叠 → **PD 的有效 KV 容量可以反超 AF**。

而 AF 的对应位置（FFN 池的空闲显存）**几乎无法改成 KV 仓库**——因为 KV 必须被 attention 逐 token 全量读取，放在 FFN 池等于每层每 token 再跨一次 IB，直接把 $\delta_{AF}$ 再翻倍。
</details>

<details>
<summary><b>② 碎片粒度：AF 能把显存“刷满”，PD 只能按 1 TB 步进</b></summary>

- PD 里每加一个 decode 副本，就要一次性吃掉 $W = 1000\ \text{GB}$ → KV 容量的调整粒度是 **1 TB 级**，很容易出现“还剩 900 GB 但装不下一个副本”的碎片。
- AF 里每加一个 attention 副本只要 $W_A \approx 25\ \text{GB}$（专家侧的扩缩按 EP 分片，粒度是 $W_F/\text{每池卡数}$，也在几十 GB 级）→ **能贴着实需把剩余显存吃干净**。

在大集群上这条往往比那 1 TB 更值钱：$N=288$ 时，纯复制差只剩 $\approx 1000/40600 \approx 2.5\%$，但 PD 的 1 TB 步进可能造成 5–10% 的显存碎片损失。
</details>

---

## 6. 一句话总结

- **容量账：AF 结构性多出「一个模型副本」的显存**（$1T$ FP8 下 $\approx 1000\ \text{GB}$，7 张 141 GB 卡，72 卡集群上 $+12\%$），因为**按参数切是互斥的，按阶段切必然复制**。
- **是否兑现：取决于 attention 池与 decode 池的份额差是否小于 $W/M \approx 7$ 张卡。** 长上下文 + 高交互 + 算力充足时 AF 赢；短上下文 + 大批量时 PD 可以赢 2–3 倍；长输入 + 短输出时 AF 赢，但 PD 能用 KV 池化把差距抹平甚至反超。
- **你的拓扑（8-way NVL + 400/800G IB）是 AF 最不友好的形状**：容量赢不了多少，但每层跨 IB 的 RTT + 专家 all-to-all 会把 AF 的可达 TPOT 压到 1000 tok/s 级。所以在这个前提下，**容量最优是 AF，工程最优通常还是 PD**；要两者兼得，需要把 decode 域做进 NVLink（NVL72 思路）或让专家权重常驻 SRAM（LPX 思路）。

> 以上为解析模型估算（参数按 1T-A50B / FP8 / 每卡 141 GB / 有效可用显存 ~85–90%），用于比较趋势与量级；真实值取决于 attention 结构（KV 每 token 字节数）、专家粒度与激活分布、以及各池的 workspace 与冗余专家开销。
