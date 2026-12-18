# 异构集群PD动态调度

## 🧑‍💻 User

关于pd分离，怎么根据整个推理集群的资源、业务负载情况动态调整prefill/decode资源
比如一个千卡集群可能h200 b300 h20都有这种，他们之间有高速互联，模型有30b 200b 1t等各种参数moe，要能发挥每种卡的长处，整套调度系统要求尽量减少资源闲置率，最大化推理吞吐

---
## 😀 默认助手 (7)

# 异构千卡集群的 PD 分离动态调度设计

## 0. 先给三条结论

1. **同构 gang，异构 pool**。一个 TP/EP 组内不许混卡型（NCCL 拓扑、算力/带宽不匹配会拖死整组），异构性只体现在“池与池之间”。所以调度器的最小单位不是“1 张卡”，而是“一个 gang”。
2. **逻辑配额 + 物理可重配**。不要静态把 1000 张卡切成 prefill 池和 decode 池——业务配比日内波动 3–10 倍。要能分钟级把一批卡从 decode 角色重建成 prefill 角色。
3. **配比由“边际产出均衡”决定，不由固定比例决定**。永远把下一张卡给“当前边际 token 产出最高”的一侧，而不是“按 1:1 或 2:1 切”。

---

## 1. 三类画像：所有调度决策的输入

### 1.1 硬件画像 —— 用 Roofline 决定分工，而不是用“卡好卡坏”

关键比值是**算力/带宽比**（ridge point），它决定了这张卡“吃亏在哪种负载”：

$$I_{ridge} = \frac{F_{eff}}{B_{HBM}}$$

| 卡型 | 显存 | HBM 带宽 | 稠密算力(FP16/FP8) | $I_{ridge}$ | 甜蜜区 | 最亏的活 |
|---|---|---|---|---|---|---|
| B300 | 288 GB | ~8 TB/s | ~2.2 PF / ~13 PF(FP4) | ~270 | **prefill 主力**、1T MoE 大 EP | 小 batch 低频 decode（算力浪费） |
| H200 | 141 GB | 4.8 TB/s | ~990 TF / ~2 PF | ~206 | **decode 主力**（KV 大）、中长 prompt prefill | 1T MoE 的 EP（显存/带宽不够） |
| H20 | 96 GB | 4.0 TB/s | ~148 TF / ~296 TF | ~37 | 小 batch、短输出、高 SLO 在线、**KV/前缀缓存节点** | **compute-bound 的 prefill**（尤其长 prompt + attention O(s²)）、大 batch decode |

直觉解释：

- **Prefill 是 compute-bound**：$t_{pre} \approx \dfrac{2N_{act}s}{F_{eff}} + \dfrac{4L s^2 d_h n_h}{F_{eff}}$，第二项随 $s^2$ 涨 → H20 跑长 prompt 是灾难。
- **Decode 是 bandwidth-bound**：$t_{dec/token} \approx \dfrac{W_{act} + S_{kv,total}}{B_{HBM}}$ → 谁带宽/容量大谁占优。
- H20 的 $I_{ridge}$ 只有 37，意味着 batch 稍大就撞算力墙，**它的甜点区是"小 batch 把带宽打满"**，所以不要指望 H20 做高吞吐 decode 池主力，它是"填谷 + 缓冲"角色。

> 上面是量级判断，落地必须用你自己的 `profile` 表替换（见 §3.2），不同并行度、不同模型下结论会翻转。

### 1.2 模型画像 —— gang size 决定装箱难度

| 模型档位 | FP8 权重 | 最小可部署 gang | 并行策略 | 装箱特性 |
|---|---|---|---|---|
| 30B MoE | ~30–60 GB | 1–2 节点（8–16 卡） | TP4–8 / EP8 | 灵活，**天然碎片填充物** |
| 200B MoE | ~200 GB | 2–4 节点（16–32 卡） | EP16–32，须同超节点 | 中等，需连片 |
| 1T MoE | ~1 TB | 8–16 节点（64–128 卡） | **prefill EP16，decode EP64+**，分层 A2A | 硬约束，必须整超节点连片 |

**这里有个容易被忽略的点**：1T MoE 的 prefill 和 decode 对 EP 大小的需求是**非对称**的——prefill 时 $b \times s$ 大、专家负载均衡，EP 可以小；decode 时 batch 小，必须靠大 EP 把每卡权重/KV 摊薄。所以 PD 分离对 1T 模型不是"拆开跑"，而是"**用两套不同并行拓扑跑**"，KV 从 prefill 的 EP 布局搬到 decode 布局要 reshape——这是 1T 模型 PD 分离最大的工程税。对策：统一 KV page 布局（按 KV head 分片 + page 表），传输时按 head 定向投递，避免整块重排。

### 1.3 负载画像 —— 决定 PD 需求比

$$\rho_m = \frac{R^{in}_m}{R^{out}_m}\ \ (\text{输入 token 速率} / \text{输出 token 速率})$$

- RAG / 长文档摘要：$\rho$ 可达 50:1 → prefill 主导
- Agent / 长链推理 / CoT：$\rho$ 可能 1:20 → decode 主导
- 聊天：$\rho \approx 5\text{–}10$

**$\rho$ 不是常数，是日内曲线**。白天重 prefill，夜间重 decode。所以配比必须随时间走。

---

## 2. 调度系统分层：不同时间尺度做不同的事

```
L4  容量规划 / 拓扑布局        （小时~天）  机型采购、超节点划分、模型-池映射基线
L3  全局分配 Global Planner    （分钟级）  各模型×各卡型 的 prefill/decode 卡数矩阵
L2  集群调度 Cluster Sched     （秒~分）  gang 放置、抢占、碎片整理、拓扑亲和
L1  服务编排 PD Orchestrator   （秒级）  副本数、PD 配比、路由权重、SLO 反馈
L0  请求路由 Router            （子毫秒） 选实例、选 prefill→decode 配对、是否分离
```

**核心矛盾**：L1 想快（秒级），但 L2/L3 的变更（重建 1T 实例）要几十秒到几分钟。所以：

- **L0/L1 用“软手段”**：调整 batch size、concurrency、chunk size、路由权重、借卡跑 chunked prefill → 秒级生效，零重建成本。
- **L3 用“硬手段”**：改卡数、改并行度 → 分钟级，必须限速 + 防抖。

**只有软手段不够时，才允许动硬手段。** 这条规则能消掉 80% 的抖动。

---

## 3. 核心算法：PD 配比怎么动态算

### 3.1 先算“需要多少”，再算“卡够不够”

对模型 $m$、卡型 $h$：

$$n^P_m = \left\lceil \frac{R^{in}_m}{P_{m,h}\cdot u_P} \right\rceil_{\text{round to gang}},\qquad
n^D_m = \left\lceil \frac{R^{out}_m}{D_{m,h}\cdot u_D} \right\rceil_{\text{round to gang}}$$

其中 $P_{m,h}$ = prefill 单卡产能（prefill token/s/GPU），$D_{m,h}$ = decode 单卡产能（output token/s/GPU），$u$ = 目标利用率（$u<1$ 留 SLO 余量，$u>1$ 表示允许排队换吞吐）。

约束：

$$\sum_m (n^P_m + n^D_m) \le N_h,\quad \text{gang 连片约束},\quad \text{功耗/显存约束}$$

### 3.2 产能表必须自己测

`profile` 矩阵 $P_{m,h}$、$D_{m,h}$ 是**多维**的，不能是标量：

$$P = f(\text{卡型},\ \text{并行度},\ \text{模型},\ s_{\text{in}},\ b,\ \text{chunk size})$$

离线扫一遍（每组合几十秒），在线用回归修正（真实 $\text{tok/s}$ vs 预测偏差 > 15% 就更新）。没有这张表，所有调度都是拍脑袋。

### 3.3 优化目标：SLO 约束下最大化吞吐

$$\max \sum_m \theta_m \cdot \text{TPS}_m \quad \text{s.t.}\ \ \text{P99 TTFT} \le \text{SLO}_{ttft},\ \ \text{P99 TPOT} \le \text{SLO}_{tpot}$$

小规模直接精确求解（卡数 < 100 个决策变量，MILP 秒级），大规模用**边际收益均衡启发式**：

> 每次把“下一张卡”分给使 $\dfrac{\partial \text{TPS}}{\partial n}$ 最大的那一格，直到卡用完。KKT 形式：
> $$\frac{\partial \Phi/\partial n^P_{m,h}}{c_h} = \frac{\partial \Phi/\partial n^D_{m,h}}{c_h} = \mu$$

这个“贪心 + 水位”比你想象的好用，因为产能曲线是**凹**的（加卡边际递减），贪心近似最优，而且可解释、可在线跑。

### 3.4 在线控制律：双水位差动

总卡数基本固定时，问题是“**从哪侧搬卡到哪侧**”。用两侧的“紧张度之差”驱动：

$$e_P = \max(0,\ \text{P99 TTFT} - \text{SLO}_{ttft}) + \alpha\cdot\frac{Q_P^{\text{len}}}{\bar{Q}_P}$$
$$e_D = \max(0,\ \text{P99 TPOT} - \text{SLO}_{tpot}) + \beta\cdot\frac{U_{kv}}{U_{kv}^{max}}$$

$$\Delta n = \text{clip}\left(K(e_P - e_D),\ -\Delta_{max},\ +\Delta_{max}\right)$$

- $e_P - e_D > 0$ → prefill 更紧张 → 从 decode 池搬卡给 prefill
- 反之反向搬

**必须有防抖三件套**：滞回带（差值 < 阈值不动）、冷却期（两次硬变更间隔 ≥ 2–3 分钟）、速率上限（单次最多动 5–10% 的卡）。

<details>
<summary>为什么用“差值”而不是分别控制（点开）</summary>

分开做两个 PI 控制器会互相打架：加 prefill → decode 排队变长 → 加 decode → prefill 又不够，来回震荡。用差值相当于**控制一个守恒量（总卡数）的分配比例**，天然稳定。只有当总卡数也要变（扩容/burst）时，才用绝对值控制。

</details>

### 3.5 兜底：别让 PD 分离变成“必须分离”

- **短 prompt 不分离**：$s_{in} <$ 阈值（如 512–1024）时，KV 传输时间 $t_{kv}$ 吃掉全部收益，直接同卡跑。
- **Elastic PD / 混合模式**：decode 卡在 KV 水位低时，用 chunked prefill 顺带吃 prefill 队列。这是**降低闲置率最便宜的杠杆**——不用重建实例，只是改调度策略。
- **判定式**：
$$G = (t_p^{co}+t_d^{co}) - (t_p^{dis} + t_{kv} + t_d^{dis}) > 0 \ \Rightarrow\ \text{才分离}$$
$$t_{kv} = \frac{S_{kv}}{B_{eff}},\quad S_{kv}=2\cdot L\cdot n_{kv}\cdot d_h \cdot s \cdot b_{kv}$$

---

## 4. 异构放置：装箱与反碎片

### 4.1 拓扑是一棵树，放置必须“自上而下”

```
超节点 A (B300, NVL72)  ← 1T MoE 的 prefill + decode 主域
超节点 B (H200, NVL36/72) ← 200B/1T decode 主域（大显存装 KV）
H20 节点群（若干 NVL8 域） ← 30B、短 prompt 在线、前缀缓存、burst 缓冲
跨域：IB leaf/spine，KV 走 RDMA（有效带宽按实测 ~70% 折算）
```

铁律：**EP 组不许跨超节点**（跨域 all-to-all 会把 decode 打穿）。只有 KV 传输可以跨域，且跨域 KV 量要控在单请求几百 MB 量级。

### 4.2 机型 → 角色矩阵（千卡示例）

| 池 | 卡型 | 角色 | 承载模型 | 理由 |
|---|---|---|---|---|
| P1 | B300 超节点 | Prefill 主 | 1T / 200B | 最高 $I_{ridge}$，长 prompt 最赚 |
| D1 | B300 超节点 | Decode 高价值 | 1T（大 EP） | 显存 288G 可放超大 KV + 大 EP |
| D2 | H200 | Decode 主力 | 200B / 1T 分片 | 141G 大显存 = KV 容量，带宽够 |
| P2 | H200 | 中长 prompt prefill | 200B / 30B | 算力尚可，补齐 B300 忙时的 prefill |
| D3 | H20 | 填充 / 短输出 / 小 batch | 30B、200B decode 补充 | $I_{ridge}$ 低，适合 memory-bound 小 batch |
| C1 | H20（或 H200 余量） | **KV / 前缀缓存节点** | 全部 | 池化 KV，提升前缀命中率，减少重复 prefill |

### 4.3 反碎片：把 30B 当“沙子”

千卡异构集群最大的浪费不是“卡闲着”，而是“**卡闲着但组不成 gang**”。

- **Gang 调度 + 预留**：1T 模型的连片需求提前预留（reservation），不许被小任务切碎。
- **Filler workload**：30B 模型专门吃“洞”——单卡、跨域、算力不匹配的碎片。它的 gang 是 1–2 节点，几乎总能塞进去。
- **碎片整理**：周期性（如每晚低峰）做迁移/重排，把连续区间拼出来。迁移成本要计入决策（1T 模型重组 = 分钟级 + 权重重载）。
- **别乱用 MIG**：MIG 切片提高 30B 密度很香，但会破坏 NVLink P2P 和 NCCL，只适合单卡 gang 的模型。

### 4.4 预留“burst buffer”

固定留 **8–12% 的卡**不参与基线分配，作为：
- 突发流量吸收（加 decode 副本，几十秒内生效）
- 硬变更时的“双缓冲”（新实例先起在 buffer 上，再 drain 老的）
- warm pool（权重预加载/GPU 快照，避免 1T 模型冷启动几十秒）

这 12% 看似闲置，实际是把“抖动成本”换成了“确定性”。

---

## 5. 减少闲置率的四个杠杆（按性价比排序）

| 杠杆 | 生效时间 | 闲置率降幅 | 成本 |
|---|---|---|---|
| ① Chunked prefill / Elastic PD（decode 卡顺手跑 prefill） | 秒级 | **高** | 极低（纯软件） |
| ② PD 配比动态调整（搬卡） | 30s–2min | 高 | 低（改路由权重 + 副本数） |
| ③ 前缀缓存 + KV 池化（radix tree 跨实例共享） | 秒级 | 中高 | 低 |
| ④ 模型间配额再分配 + 抢占 + gang 重排 | 分钟级 | 中 | 高（需重建） |
| ⑤ 碎片整理 / 迁移 | 小时级 | 中 | 很高（迁移抖动） |

**结论：优先把 ①②③ 做到极致，④⑤ 只在低峰做。** 大多数团队 90% 的闲置率来自“配比静态”和“没开 chunked prefill”，而不是“调度器不够聪明”。

---

## 6. 多模型混部：优先级与抢占

- **分级**：1T 模型 = 高优（SLO 硬）、200B = 中、30B = best-effort。低优任务可被抢占。
- **抢占代价分级**：抢占 30B 实例 = 秒级（丢 batch，可重放）；抢占 1T 实例 = 分钟级（需 checkpoint KV / 请求重试）。所以**只允许抢占低代价层**。
- **共卡**：同卡多模型（30B + 小模型）用 MPS 提高 SM 利用率，但会互相干扰 P99，只在 best-effort 层用。
- **配额隔离 + 借还**：给每个业务线“逻辑配额”，空闲配额可借出，紧张时按优先级收回——比硬切池利用率高得多。

---

## 7. 指标与闭环

必须同时看“效率”和“健康度”，只看利用率会被骗（把卡塞满但 P99 崩了）：

| 类别 | 指标 |
|---|---|
| 资源效率 | GPU SM 利用率、HBM 带宽利用率（**区分卡型归一化**）、KV 占用率、gang 成组失败率、碎片率（最大连续可用块 / 总空闲） |
| 产能 | tokens/s/GPU（按卡型加权）、prefill token/s、decode token/s、前缀命中率 |
| 质量 | P99 TTFT、P99 TPOT、SLO 达成率、KV 传输开销占比（$t_{kv}/t_{total}$） |
| 稳定性 | 硬变更频率、迁移次数、冷启动 P99、抢占率 |

**利用率陷阱**：H20 的 SM 利用率 90% 可能是“算力打满但带宽只用了 20%”——这是**算力瓶颈**，加卡才能救；H200 带宽 90%、SM 40% 才是健康 decode。所以利用率必须**分瓶颈类型**看。

---

## 8. 落地路线（建议三阶段）

**阶段一（1–2 周）：静态 PD + 动态配比**
- 手动/profile 定初始 PD 配比
- 上 L1 控制器（双水位差动）+ 防抖
- 开 chunked prefill、前缀缓存
- 目标：闲置率降到基线一半

**阶段二（1–2 月）：异构池 + gang 调度**
- 建拓扑树、卡型画像、profile 表
- gang 级放置 + 30B filler + burst buffer
- 硬变更走双缓冲 + warm pool
- 目标：碎片率 < 5%，1T 成组失败率 < 1%

**阶段三（持续）：闭环优化**
- L3 全局 planner（MILP / 边际均衡）+ 5–15 分钟需求预测（MPC）
- 自动调优：$\theta_m$ 权重、SLO 余量、chunk size 自适应
- A/B 实验框架，用真实流量验证配比策略

---

## 9. 几个必踩的坑

1. **混卡型进同一个 TP/EP 组** → NCCL 走最低速路径，整组按最慢卡跑。禁止。
2. **1T MoE 的 prefill/decode 并行度不一致却不做 KV 布局对齐** → 传输时整块 reshape，$t_{kv}$ 翻几倍，PD 收益归零。
3. **配比只看 QPS 不看 token 长度分布** → 长 prompt 突增时 prefill 雪崩，而 QPS 没变。
4. **控制器震荡** → 没有滞回带和冷却期，5 分钟内搬了 3 次卡，比不调度还差。
5. **忽略功耗墙** → B300 单卡 700–1400W，机架功率上限会约束“理论最优摆放”。
6. **把 H20 当廉价 H200 用** → 它算力只有 ~15%，prefill 长 prompt 会拖垮全局；正确用法是 decode 小 batch + KV 缓存 + 填谷。

---

## 一句话总结

> **用 Roofline 给每张卡定角色（B300 打 prefill、H200 扛 KV/decode、H20 做填谷与缓存），用 gang 做装箱（异构只在池间，组内同构），用“双水位差动控制”搬卡（秒级），用 chunked prefill 和前缀缓存先吃掉大头闲置，把硬变更留给低峰和 burst buffer。**

需要的话，我可以帮你把这套东西落成一个具体的调度器模块设计（数据结构、接口、控制循环伪代码），或者针对你实际的卡型配比和模型清单算一版初始 PD 配比表。
