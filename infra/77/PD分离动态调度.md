# PD分离动态调度

## 🧑‍💻 User

关于pd分离，怎么根据整个推理集群的资源、业务负载情况动态调整prefill/decode资源
比如一个千卡集群可能h200 b300 h20都有这种，他们之间有高速互联，serving的模型有30b 200b 1t等各种参数moe，要能发挥每种卡的长处，整套调度系统要求尽量减少资源闲置率，最大化推理吞吐

---
## 😀 默认助手 (7)

# PD 分离集群的动态 P/D 调度：从“比例怎么算”到“千卡异构怎么排”

<details open>
<summary><b>结论先行：三条</b></summary>

1. **P:D 不是配置项，是一个被在线测量出来的量**。它由 $\dfrac{ISL}{OSL}\cdot\dfrac{R_{dec}}{R_{pre}}$ 决定，而且 `ISL` 必须用 **prefix cache 命中之后实际参与计算的 prefill token**，不是请求里的原始长度。所以任何离线拍出来的比例一周内就会失效。
2. **异构集群最大的收益不是“混着用”，而是“P 和 D 用不同的卡”**：prefill 吃 FLOPs（B300 天下第一），decode 吃 HBM 带宽（H20 性价比最高）。把两者放在同一张卡上，等于让一张卡同时忍受它最不擅长的负载。
3. **压闲置的核心洞察：prefill 是可切分的弹性工作，decode 是不可切分的有状态工作**。所以架构上应当“D 按 TPOT SLO 定容量 + 留薄余量，P 做全局弹性填料（可溢出到 D 节点空闲算力上做 chunked prefill）”，而不是把两个池都钉死在标称比例上——那样一定一边闲一边排队。
</details>

---

## 一、先把账算清：P:D 到底由什么决定

单卡在两种角色下的单位吞吐（tok/s/GPU）差异极大，比例是二者之比：

$$
\rho=\frac{\text{P 的 GPU}\cdot s}{\text{D 的 GPU}\cdot s}
=\frac{\lambda\cdot E[\text{ISL}_{\text{miss}}]/R_{pre}}{\lambda\cdot E[\text{OSL}]/R_{dec}}
=\frac{E[\text{ISL}_{\text{miss}}]}{E[\text{OSL}]}\cdot\frac{R_{dec}}{R_{pre}}
$$

其中

$$
R_{pre}\approx\frac{F_c\cdot\eta_{pre}}{2N_{act}},\qquad
R_{dec}\approx\frac{BW_c\cdot\eta_{mem}}{W/n_{tp}+B\cdot KV_{tok}\cdot\bar{s}/n_{tp}}\cdot B
$$

（$N_{act}$ 为激活参数，$W$ 为权重字节，$B$ 为并发 batch，$\bar s$ 为平均上下文长度）

三个必须记住的推论：

| 变量 | 对 $\rho$ 的影响 | 调度含义 |
|---|---|---|
| 输出变长 / 推理类业务 | decode 侧暴涨，$\rho\downarrow$ | D 池扩张，P 池可以很小 |
| 长文档 RAG、agent 多轮 | ISL 大但 **prefix 命中率高** → 实际 $\text{ISL}_{miss}$ 很小，$\rho\downarrow$ | **不能按请求 ISL 分区**，必须按引擎实测 prefill token 计费 |
| decode batch 变大（吞吐优先） | $R_{dec}$ 上升，$\rho\downarrow$ | 离线/批量流量会更偏向 D 池 |

> 关键工程要求：让引擎暴露 `prefill_tokens_total` / `decode_tokens_total` / 每实例的 `SM 利用率`、`HBM 带宽利用率`，让调度器按 **GPU·秒账本** 而不是请求数做决策。这是整套系统能自适应 prefix cache、混合 ISL 分布的唯一可靠信号。

---

## 二、异构卡的角色分配：谁干什么

| | HBM / 带宽 | Dense FP8 | FP4 | 互联 | 定位 |
|---|---|---|---|---|---|
| **B300** | 288GB / ~8TB/s | ~5–7 PFLOPS | ~15 PFLOPS | NVLink5 1.8TB/s，**NVL72 域** | **prefill 主力 + 1T MoE 唯一现实选择**。大 batch prefill MFU 高；72 卡 NVLink 域让 EP=64 的 all-to-all 可行；288GB 装得下长上下文 KV |
| **H200** | 141GB / 4.8TB/s | ~2 PFLOPS | 无 | NVLink 900GB/s，NVL8 | **长上下文 decode + 通用弹性缓冲池**。141GB/4.8TB/s 在 128k 级上下文下比 H20 强；能整活 FP8 的 200B |
| **H20** | 96GB / 4.0TB/s | ~0.3 PFLOPS | 无 | NVLink 900GB/s，NVL8 | **短中上下文、高 QPS 的 decode 主力**。算力只有 H200 的 1/6，但带宽是它的 83%、单卡价格低得多 → decode 的 tok/s per \$ 最高。**千万不能让它做长 ISL prefill** |

**一句话分配原则**：算力密度差 20 倍、带宽只差 2 倍 → 把 **FLOPs-bound 的活（prefill、大 batch）给 B300**，把 **带宽-bound 的活（小 batch decode）给 H20**，H200 做两头都能接的“中间件 + 长上下文专家 + 弹性池”。

### 由此得到的“异构 PD 配对”

这是整套设计里收益最大的一条，也是最少人做的一条：

```
[ B300 池：TP8 / EP32，FP4 权重 ]  ──KV (RDMA, 分层流水)──>  [ H20 池：TP8，FP8 权重 ]
        prefill（算力密集）                                        decode（带宽密集）
```

按第一节的公式粗算，ISL 4k / OSL 500、200B MoE（20B 激活）时，**1 张 B300 的 prefill 产出 ≈ 8–10 张 H20 的 decode 消耗**。也就是说，200B 模型的 P:D 卡数比约 **1:9**——你根本不需要“P 池和 D 池一样大”，而是需要一个很小的、算力极猛的 P 池 + 一个很大的、带宽便宜的 D 池。

<details>
<summary><b>⚠️ 异构配对的前提约束（最容易踩的坑，展开）</b></summary>

能做“B300 prefill + H20 decode”而不是“所有模型都在同类卡上做 PD”，必须满足：

1. **KV 布局兼容**：KV head 是按 TP 切分的，**P 和 D 的 TP 度必须一致**（或中间加 resharding 层）。TP8↔TP8 是最省事的组合。
2. **KV dtype 一致**：权重用 FP4/FP8 不影响 KV，KV 通常 BF16/FP8，两边要一致，否则要转换（一次 1GB 级 KV 转换就是几 ms，会吃掉收益）。
3. **同一模型 revision / rope scaling / 注意力实现**，否则无法拼接。
4. **传输时间 < 重算时间** 才有意义。KV 每 token 约 $2\cdot L\cdot n_{kv}\cdot d_{head}$ 字节，200B 级模型约 120KB/token；8k 上下文 ≈ 1GB → 400Gb/s 单卡 NIC 约 20ms，与 prefill 计算同量级。**必须做分层/分块流水传输**（prefill 每算完一层就 push，decode 侧按层消费），否则 PD 的收益全被传输吃掉。
5. **短 prompt 直接回退共置**：传输 + 握手 + 调度开销 > 重算成本时（经验阈值：ISL < 1–2k，或 30B 以下小模型高 QPS），走 colocated 引擎，别硬拆。

所以调度器里要维护一个 **KV 兼容组（compatibility group）** 的等价类：`(model, revision, tp_degree, kv_dtype, layout)`。只有同组内的 P 实例和 D 实例可以互相配对。这个矩阵直接决定了你的“可路由空间”，也决定了碎片率。
</details>

---

## 三、动态调整的骨架：三层控制回路

不要做一个“全局大调度器”去同时管毫秒和十分钟的事，会震荡。拆成三层，**每层只用自己的时间尺度能看清的信号**：

| 层 | 周期 | 动作 | 代价 | 约束 |
|---|---|---|---|---|
| **L1 请求路由** | 1–50 ms | 选 P 实例（按 prefix 命中前缀树 + 负载）、选 D 实例（按 KV 拓扑亲和 + SLO 余量）、admission control、共置/分离二选一 | ~0 | 必须无状态、可水平扩 |
| **L2 实例内弹性** | 1–30 s | `max_num_seqs`、chunked-prefill token budget、TPOT/TTFT 目标、KV block 预分配、speculative decoding 开关、每实例并发上限 | 秒级，无重启 | 不能改变显存布局 |
| **L3 池形与角色** | 2–30 min | 每 (model, role, card) 的实例数、**节点角色翻转**、TP 度调整、拓扑重装箱、跨模型借还 | 分钟级（重载权重+重捕 CUDA graph） | 需要冷/热备 + 权重驻留 |

**杠杆代价阶梯（永远先用最便宜的）**：

```
路由权重  <  并发/批参数  <  chunk budget  <  TP 度  <  角色翻转  <  跨节点迁移
   ms           秒              秒            ~30s        ~1-3min        ~5min+
```

L3 的翻转代价必须靠工程手段压下来，否则整个闭环不可用：
- 权重常驻 host DRAM / 本地 NVMe + `GPUDirect Storage`，1T FP4（500GB）热载控制在 20–40s；
- 每个池保持 1 个 **冷备实例**（权重已加载、未接流量），翻转 = 注册路由 + 重捕 graph；
- 小模型（30B，TP2/TP4，实例小）允许高频翻转，1T 模型**禁止快环翻转**，只做预测性规划。**弹性粒度必须匹配实例粒度**——这条决定了很多集群为什么“想弹但弹不动”。

---

## 四、把闲置率打到最低的六个机制

<details open>
<summary><b>1. 把 P 当成“弹性填料”，D 当成“刚性产能”（最重要）</b></summary>

decode 是有状态的、按 token 步进的，中断/迁移代价极高；prefill 是可切块、可抢占、可插空的**批处理式工作**。因此：

- **D 池**：按 TPOT p99 SLO 反推最大可持续 batch 和并发，配置到“$u_D\approx 85\%$ + 一点 burst 余量”，不要追求 100%。
- **P 池**：作为全局可切分资源。当 P 池打满而 D 池有余量时，**把 prefill chunk 溢流到 D 实例的空闲算力上**（chunked prefill，用小 chunk + 优先级让 TPOT 抖动可控）。这一步能把“结构性闲置”直接吃掉，因为它突破了 P:D 必须是整数实例比这个硬约束。

这就是“比例”从硬配比变成软配比的机制：**标称比例只用于规划，运行时靠 prefill 的溢出能力做连续微调。**
</details>

<details open>
<summary><b>2. 利用率均衡控制器：比“算比例”更稳的反馈算法</b></summary>

不要去追那个理论 $\rho$（它一直在漂），直接控制**两个池的利用率差**：

$$
e = u_P-u_D,\qquad \Delta n = -\kappa\cdot e\ \ (\text{带死区与冷却})
$$

两边利用率相等时，配对约束下的总吞吐最大、闲置最小。它自动吃掉了 prefix cache 命中率变化、ISL 漂移、卡型差异——你不需要建模，只需要观测。

外层再套 SLO 双信号做 **总量** 控制（而不是比例控制）：

- TTFT p99 超限 → $u^*$ 上调 / 加总量 / 提前扩容（P 侧或路由端限流）
- TPOT p99 超限 → D 侧加实例（**不要靠加 P 解决**，这是常见误判）
- 两者都满足但 $u<0.6$ → 缩容 或 吸收离线批量任务

**必须有的稳定性措施**：±1 实例死区、单次最多移动 10% 容量、节点冷却 5–10 min、大模型实例钉住不动。没有这些，千卡集群会在 5 分钟周期上跳探戈。
</details>

<details open>
<summary><b>3. 共置回退（colocated fallback）——长尾与短请求的归宿</b></summary>

PD 分离的固定开销（KV 握手 + 传输 + 两段排队）在小请求上吃掉全部收益。策略：每个模型同时保留少量 **colocated 引擎**，路由层按“预估收益”二选一：

$$
\text{PD 收益}\approx\frac{t_{\text{KV}}}{t_{pre}+t_{dec}}\quad(\text{越大越该分离})
$$

预估 $t_{pre}$ 用 $\text{ISL}_{miss}$，$t_{KV}$ 用 KV 字节 / 实测 RDMA 带宽。这不仅省资源，还是**削峰的安全阀**：突发流量下 P 池溢出的部分直接进 colocated，避免 SLO 崩塌。
</details>

<details open>
<summary><b>4. 跨模型共享池 + 小模型共置</b></summary>

不要给每个模型开独立池——30B 的池在夜间会空转。做法：
- **按“引擎形状”而非模型划分池**：同 (卡型, TP 度, KV dtype) 的实例可以分时复用，白天服务 30B 在线流量，夜间切离线批量；
- 小模型（30B 级，TP2/TP4）用 MIG / MPS 共置多模型，让半卡粒度可售；
- 大模型（1T）必须是**独占、长周期、预测性分配**，不要试图让它参与快环。
</details>

<details open>
<summary><b>5. 在线 + 离线混跑与抢占</b></summary>

闲置率的另一个大来源是“为峰值预留的容量”。把离线任务（合成数据、评测、蒸馏、batch 推理）作为**可抢占的最低优先级填充**：
- 抢占粒度在 token 边界（decode 序列可以安全 preempt 到 KV 池）；
- 离线任务对 TPOT 无约束 → 完美契合“D 池空闲算力”；
- 这是把 $u$ 从 60% 拉到 90% 最便宜的一招，不需要任何调度算法创新。
</details>

<details open>
<summary><b>6. 拓扑装箱 + 碎片整理 + 用 TP 度“找零”</b></summary>

千卡异构的隐性浪费是装箱碎片：
- **TP/EP 组内必须同卡型、同交换机叶**；跨叶的 TP 直接毁掉性能。
- 实例大小 = 8 卡的整数倍时，P:D = 1:9 这种比例能凑准；但若需求是 1:1.3，8 卡粒度会带来 15%+ 的量化损失。**用 TP 度做找零**：把 TP8 拆成两个 TP4（吞吐略降、但粒度减半、可独立扮演 P 或 D），量化损失立刻收敛。这是很实用的“小手段大收益”。
- 1T MoE 的 EP 必须落在 **NVL72 单域内**（EP=64），跨域 all-to-all 会让 decode TPOT 直接不可用；H20/H200 集群 EP 上限 16–32，别硬撑。
- 每天做一次 **repack**（把散落实例收拢成整节点），比任何在线算法都更能降碎片。
</details>

---

## 五、可执行的调度算法

**L3 的规划问题**（每 10–30 min 解一次，变量只有几十个，别上复杂求解器）：

$$
\max \sum_m \text{goodput}_m
\quad\text{s.t.}\quad
\begin{aligned}
&\textstyle\sum_{m,r}x_{m,c,r}\cdot s_{m,r}\le K_c &&\text{卡型容量}\\
&\text{domain packing：整节点 / 单 NVL 域内} &&\text{拓扑}\\
&\dfrac{\sum_c x_{m,c,P}R_{pre}}{\sum_c x_{m,c,D}R_{dec}}\in[\rho_m^{lo},\rho_m^{hi}] &&\text{配对守恒（防闲置）}\\
&x_{m,\cdot,\cdot}\ge 1\ \text{per 模型（HA）}
\end{aligned}
$$

配对守恒那条是“不闲置”的数学表达——**P 和 D 是 Leontief 互补投入，任一侧多出来就是纯浪费**。实际用贪心 + 局部搜索即可：按 $\text{边际 goodput}/\text{卡}$ 排序，把卡投给边际收益最高的 (model, role, card)。

**L2/L3 控制环伪码**：

```python
every 10s:
  for m in models:
    u_p = util(pool[m].prefill)          # SM + HBM 带宽加权
    u_d = util(pool[m].decode)
    ttft_err = p99(ttft[m]) / slo_ttft[m] - 1
    tpot_err = p99(tpot[m]) / slo_tpot[m] - 1

    # 1) 便宜的杠杆
    if u_d > 0.85 or tpot_err > 0:
        pool[m].decode.set(max_num_seqs, chunk_budget)      # 先调参
    # 2) 比例失衡 → 移动容量（带死区、冷却、限速）
    if abs(u_p - u_d) > 0.15 and cooldown_ok(m):
        donor, recv = (pool[m].prefill, pool[m].decode) if u_p < u_d \
                      else (pool[m].decode, pool[m].prefill)
        n = min(1, int(0.1 * len(donor)))                   # 单次 ≤10%
        if role_flip_cost(m) < 120s:                        # 大模型不许翻
            flip(donor.pop(n), role=recv.role)
    # 3) 溢出：P 打满、D 有余 → 允许 prefill chunk 进 D 实例
    pool[m].decode.allow_foreign_prefill = (u_p > 0.9 and u_d < 0.7)

every 30min:  # 预测性规划 + repack
  forecast = predict_qps_and_isl(horizon=30min)
  solve_planning_lp(forecast); repack_topology_daily()
```

---

## 六、千卡异构算例（数量级示意，需实测校准）

假设：**H20 ×480 / H200 ×320 / B300 ×200**（≈2.7 个 NVL72 机柜），业务 30B / 200B / 1T 三档 MoE。

<details>
<summary><b>展开：分配方案与理由</b></summary>

| 模型 | 权重（FP4/FP8） | 建议 P | 建议 D | 理由 |
|---|---|---|---|---|
| **1T MoE（50B 激活）** | FP4 ≈500GB | **B300，EP=64，NVL72 单域，2–3 节点做 P** | **B300，TP8/EP32，1–2 节点做 D** | H20 无 FP4，FP8 要 1TB → 需 ≥16 卡仅装权重；H200 FP8 1TB 也紧张。B300 是唯一“一张卡装得下 + 算得动”的选项。EP 必须留在 NVLink 域内 |
| **200B MoE（20B 激活）** | FP8 ≈200GB | **B300 或 H200（TP8）** | **H20（TP8，768GB 装得下 200GB 权重 + 540GB KV）** | 典型异构配对：P:D ≈ 1:8～1:10。这是本集群省钱最多的一档 |
| **30B MoE（2B 激活）** | FP8 ≈30GB | **H20 / H200 共置为主，少量 PD** | | 请求小、QPS 高，PD 固定开销占比大 → 默认 colocated，只在长 ISL 分支上分离；TP4 做细粒度弹性 |

剩余 H200 做什么：① 长上下文（128k+）decode——141GB/4.8TB/s 在这类负载上比 H20 强 20–40%；② 200B 的 P 池溢出；③ 30B 共置池；④ 白天/夜间角色漂移的**弹性缓冲池**。

时间维度上的角色漂移：白天 30B 在线流量高 → H20 池以 decode 为主；夜间批量推理/离线任务上来 → 部分 H20 翻转为 colocated/批处理引擎，B300 池承接夜间大 batch 长文本 prefill。**同一批卡在一天内换两次角色，是压低闲置率最有效的手段**，前提是 L3 翻转成本压到了分钟级。
</details>

---

## 七、坑与观测

<details>
<summary><b>必踩的坑</b></summary>

1. **按请求 ISL 做容量规划** → agent/RAG 场景 prefix 命中 80% 后，P 池瞬间空转，D 池排队。必须按实测 prefill token 计费。
2. **P 和 D 的 TP 度不一致想做跨卡型配对** → KV 无法直接搬运，需要 resharding，收益全没了。
3. **KV 传输没有流水化** → 8k 上下文传输 20ms，与 prefill 计算同量级，PD 收益归零。
4. **用“加 P”解决 TPOT 劣化** → 只会更糟（抢带宽）。TPOT 只认 D 侧。
5. **控制环周期 < 翻转成本** → 震荡。周期必须 ≥ 3× 翻转时间。
6. **MoE decode 上大 EP** → all-to-all 在 batch 小时直接卡死 TPOT。规律：**prefill 用 EP（大 batch、算力密集），decode 用 TP 或复制 expert（小 batch、延迟敏感）**。
7. **忘了打散 SLO 等级**：延迟敏感流量和 best-effort 混在同一池，会让保障率极差 → 按 SLO class 做 P/D 切分，再让 best-effort 去填缝。
</details>

**观测面板（少而准）**：
- `goodput / GPU·h`（北极星指标）、`SM idle`、`HBM BW idle`
- $u_P / u_D$ 比值与偏差、每 (model, role) 的队列时长
- TTFT p99 / TPOT p99 / KV 传输 p99 / 翻转次数与耗时
- **结构性闲置分解**：比例失衡 / 拓扑碎片 / 冷启动 / SLO 余量——只有分解清楚，才知道该优化哪一项

---

## 八、落地路线图（建议顺序）

1. **第 0 步（不做就白干）**：引擎侧打点 + GPU·秒账本 + KV 兼容组注册中心。没有这个，任何调度都是拍脑袋。
2. **第 1 步**：先把 **200B 的异构配对**（B300 P → H20 D）跑通并量化 1:X 的真实比例，拿到第一版成本模型。
3. **第 2 步**：上 L2（实例内弹性）+ 利用率均衡控制器 + 共置回退。这一步通常就能把闲置率降 15–25 个点，且零风险。
4. **第 3 步**：上 L3 角色翻转（只对小模型开），配合夜间离线混跑与抢占。
5. **第 4 步**：1T MoE 的 NVL72 域内 EP 优化 + 预测性规划 + 每日 repack。
6. **持续**：用在线 profiler 周期性重测每 (model, card, TP/EP, ISL bucket) 的 $R_{pre}/R_{dec}$ 成本表，替换静态配置。

**可借鉴的现成件**：NVIDIA Dynamo（Planner 做的正是 SLA 驱动的 P/D 池扩缩容 + KV-aware router + NIXL 传输）、vLLM 的 disaggregated prefill/KV connector、SGLang 的 PD + radix tree 路由、llm-d 的 EPP、Mooncake 的 Conductor + KV 池（适合把 P/D 在时间上彻底解耦）。不要从零写传输层和 prefix 路由，把精力放在**你独有的异构成本模型和 L3 决策**上。

---
## 🧑‍💻 User

关于这块像togetherai/deepinfra/fireworks这些老牌infer厂商没有相关的blog案例吗

---
## 😀 默认助手 (7)

有，但**公开程度差别很大**：真正的工程深度只有 Together 和 Cerebras 给了；DeepInfra 是“技术栈选型”视角；Fireworks 基本只有一句产品文案。下面按“它到底讲了什么”逐条列出，并标出哪些能直接用于你那套千卡异构方案、哪些是公开信息里的空白。

---

## 一、总览：能查到的东西

| 厂商 | 材料 | 时间 | 硬度 | 对你这个问题的价值 |
|---|---|---|---|---|
| **Together AI** | [Cache-aware prefill–decode disaggregation (CPD)](https://www.together.ai/blog/cache-aware-disaggregated-inference) | 2026-03 | ⭐⭐⭐⭐⭐ 有架构、有 B200 实测曲线 | **最高**。P 池内部再按 cache 复用度切一刀，正是我上一条没展开的盲区 |
| **Cerebras** | [Cerebras launches disaggregated inference](https://www.cerebras.ai/blog/cerebras-launches-disaggregated-inference) | 2026-11-17 | ⭐⭐⭐⭐⭐ 生产数据 + 参考架构 | **唯一公开的“跨架构 PD”生产案例**（AMD GPU prefill + WSE decode），5× tokens/MW |
| **DeepInfra** | [How DeepInfra Built on NVIDIA's Inference Stack](https://deepinfra.com/blog/deepinfra-nvidia-inference-stack) | 2026-06-30 | ⭐⭐⭐ 栈层面，非算法 | 印证“B300+NVFP4 会把 4×H200 直接吃掉”，是异构集群算账的关键输入 |
| **Fireworks** | [Inference 产品页](https://fireworks.ai/inference) / [Disaggregated Inference Engine](https://fireworks.ai/solutions/disaggregated-inference-engine) | 持续 | ⭐ 一句话 | 只有结论没有方法；但“独立扩缩、不留 GPU 空闲”这句就是你的原话 |
| **NVIDIA (论文)** | [Beyond the Buzz: A Pragmatic Take on Inference Disaggregation](https://arxiv.org/abs/2506.05508) | 2025-06 | ⭐⭐⭐⭐⭐ 十万级设计点扫描 | **“动态调 P/D 比例”这件事最权威的公开答案** |
| **NVIDIA (论文)** | [Nexus: Proactive Intra-GPU Disaggregation](https://arxiv.org/abs/2507.06608) | 2025-07 | ⭐⭐⭐⭐ | 验证“P 当弹性填料/GPU 内主动解耦”这条路线 |
| **Perplexity** | hub/blog 的 disagg PD 文（访问受限，国内有译文） | — | ⭐⭐⭐ | 实现围绕 **KV messenger** 协调 KV 搬运，工程视角 |

---

## 二、Together AI 的 CPD：你原方案缺的那一刀

这是最值得逐段读的一篇。核心不是“又做了 PD”，而是**把 P 池按 cache 复用度再拆一层**：

```
Pre-Prefill 节点（cold，低复用）→ 全量算 + 把 KV 写进分布式 cache
Prefill 节点（warm，高复用）    → 从 cache 读 KV block，几乎不算
Decode 节点                     → 与 prefill 完全隔离，只保延迟
                    ↑ 三级 KV 层次：GPU HBM → host DRAM → 集群级 RDMA 分布式 cache
```

**它解决的问题恰好是你“资源闲置率”问题的一种隐藏形态**：在你原来的 2P1D 里，一条 100k 的 cold prompt 会把 P 池占住好几秒，而一条本可以命中 cache、几十 ms 就结束的 warm 请求只能排在后面 → P 池“利用率 100%”但 goodput 很低。Together 的解法本质上是**在 P 内部做优先级/资源隔离**，把“算力”和“带宽”两种代价不同的 prefill 分开定价。

实测（B200，prefill TP4 / decode DP + attention sharding，in-flight 上限 24，QPS 0.4→1.6 扫描）：

- 2P1D baseline 在 **0.75–0.8 QPS/GPU** 就饱和；
- CPD 能撑到 **1.1–1.15 QPS/GPU**，即 **可持续吞吐 +35~40%**；
- TTFT p50：baseline 过饱和后直接进秒级，CPD 保持亚秒到低秒；
- p90 没有明显变差（这点很关键——很多“隔离”方案是拿尾延迟换中位数）；
- 而且 **1D→2D 都成立**，说明收益不只来自 P 侧隔离。

> 对你方案的直接修正：**不要只做 P/D 两层**。你的 1T/200B 模型在 agent 场景下 prefix 命中率极高，应该做成 **pre-prefill / prefill / decode 三层池**，并且 P 侧的伸缩要按“实际计算 token 数”而不是请求数来算——这和我上一条说的“必须按 `prefill_tokens` 记账”是同一件事，他们用复用度路由实现了它。
>
> 顺带一个反直觉的收益：**cold prefill 的算力可以放到最便宜的卡上**（它只吃 FLOPs、不吃延迟），warm prefill 放到 KV 带宽最好的卡上。这正好把你 H20/H200/B300 三档卡的差异用满。

---

## 三、Cerebras：唯一公开的“P/D 分属完全不同架构”生产案例

```mermaid
flowchart LR
  R[Inference Framework<br/>路由 / 容量 / 健康] --> P[Prefill Engine<br/>AMD Instinct GPU / vLLM·SGLang]
  P -->|KV Portal over RDMA| D[Decode Engine<br/>Cerebras CS-3 WSE]
  D --> R
```

- **上线状态**：已在 Cerebras Inference Cloud 生产运行（GPT-OSS-120B 端点上，11/14 数据）。
- **效果**：**5× tokens per MW**，且 decode 速度（超快档）不掉。
- **动机**：不是“更快”，是**每兆瓦容量**——因为 decode 是带宽密集，SRAM/WSE 比 HBM GPU 有 350× SRAM、5400× 带宽的优势；prefill 是 FLOPs 密集，交给 GPU 更划算。
- **工程接口值得抄**：`KV Portal`（RDMA 传 KV）+ 一个“路由请求、管理 replica 容量与健康”的 disaggregated framework；还给 partner 提供了 **decode-only SDK**（自带 prefill engine，只把 decode 接到 Cerebras）。
- **对你有用的一点**：Fireworks、AWS、Gimlet Labs、General Compute 是 early-access partner。

> 这条是对我上一条“异构配对（B300 prefill → H20 decode）”最硬的背书：**连跨指令集架构（GPU→wafer-scale）的 PD 都进生产了**，你集群内 H200/B300/H20 之间只是同架构不同代，难度低一个量级。同时它也提示了正确的度量单位：**tokens/MW 或 tokens/\$**，不是 tokens/GPU。

---

## 四、DeepInfra：能用来算异构集群账的一条硬数据

他们的口径很清楚：**B300 + TensorRT-LLM + NVIDIA Dynamo + ModelOpt NVFP4**，其中 Dynamo 负责“KV-aware routing + disaggregated prefill/decode”。

最有价值的是一个具体数字：

> DeepSeek V4 先在 Hopper 上线，再在 B300 上测：**“原来需要 4×H200 的负载，现在 1 张 B300 就跑，而且 tokens/s 更高。”**

这对你的千卡异构决策是直接输入：**NVFP4 把“权重装不下”这个约束直接消掉了**（1T MoE 在 FP4 下 ~500GB），使得“1T 模型必须跨节点 TP”变成“单节点/单机柜内 EP 就够”。所以在你的资源池里，H200/H20 不该用来扛 1T 的 P，应该整体让位给 B300——**代际差异在这里不是 20%，是 4×**。

---

## 五、Fireworks：结论对，方法没公开

产品页原文（几乎是你问题的标准答案，但只有一句）：

> "Prefill and decode need different hardware, so we run them in **separate pools that scale independently**. That cuts latency **without leaving GPUs idle**. Frontier MoE models run across many machines, so trillion-parameter models reach production speed."

能查到的相邻信息：
- **FireOptimizer** + 自研 attention kernel（FireAttention）+ speculative decoding，同一套栈做“per-workload 调优”；
- **cache-aware session affinity**：长 agent 会话命中率最高 99.6%，cached input 半价 → 说明他们的路由是**强亲和 + cache 优先**而不是纯负载均衡（和我上一条说的“prefix 局部性优先于均衡”一致）；
- **一个 endpoint 跨 30+ 区域、几十家 provider** 的 GPU 池 —— 这是“异构 + 多代卡池”的另一种形态，但同样只有营销口径，没有装箱/调度算法；
- 客户引述里有一条很关键（Cursor）：**“低峰期把容量扩到 RL 训练，高峰期缩回来”** —— 这就是我说的“在线/离线混跑压闲置”，只不过他们是训练/推理混跑。

**结论**：Fireworks 有实践、有规模，但**没有对外发布 P/D 比例控制的工程细节**。想抄只能从他们开源的、或 NVIDIA 栈的文档里间接推断。

---

## 六、真正回答“怎么动态调比例”的公开材料

<details open>
<summary><b>NVIDIA《Beyond the Buzz》(arXiv 2506.05508) —— 这篇是你问题的官方答案</b></summary>

系统扫描了 **数十万个设计点**，跨工作负载与硬件配置。三条结论，每一条都直接对应你上一个问题：

1. **“disaggregation 在 prefill-heavy 流量 + 大模型上收益最大”** → 所以 30B 高 QPS 短 prompt 别硬拆（我上一条说的 colocated fallback 是对的）；1T/200B 长上下文必须拆。
2. **“dynamic rate matching（动态速率匹配）与 elastic scaling（弹性伸缩）是达到 Pareto 最优的关键”** → 也就是我上一条那个“利用率均衡 + SLO 双信号”的控制环，是必备件而不是优化项。**固定 P:D 比例的部署在这个规模上注定次优**。
3. **“实践部署仍受限于优化搜索空间与系统级协同的复杂度”** → 翻译：难的不是算法，是“KV 兼容组 / 拓扑 / 角色翻转代价”这些脏活。
</details>

<details>
<summary><b>Nexus (arXiv 2507.06608) —— 支持“P 当填料”</b></summary>

现有 PD 都是在**整个引擎**粒度上拆的，Nexus 主张在**单 GPU 内**做主动式（proactive）解耦，按动态负载在 GPU 内部自适应分配 prefill/decode。这就是我上一条说的“P 溢出到 D 节点空闲算力做 chunked prefill”的学术版本，比引擎级拆分的粒度细一个数量级。想再压 5–10 个点闲置率，这条路值得看。
</details>

<details>
<summary><b>其他可参考的公开工程材料</b></summary>

- **Perplexity**：实现围绕 **KV messenger** 构建，与引擎配合协调 KV 从 prefill 到 decode 的搬运（blog 有 CF 保护，国内有完整译文）。
- **Modular** 的 [LLM Inference Handbook: PD 分离章节](https://handbook.modular.com/inference-optimization/prefill-decode-disaggregation/) —— 概念与权衡讲得最清楚的一份教程，适合给团队做对齐材料。
- **vLLM / SGLang / llm-d / Dynamo Planner** 的文档：真正可抄的 API 和配置面在这里（KV connector、PD 拓扑、planner 的 SLA 驱动扩缩容）。
</details>

---

## 七、公开信息的三块空白（= 你真正要自己做的事）

<details open>
<summary><b>大厂都不公开的部分，恰好是你问题的核心</b></summary>

| 空白 | 为什么没人写 | 你怎么补 |
|---|---|---|
| **异构卡型成本矩阵**（每 model × 每 card × 每 role 的 $R_{pre}, R_{dec}$ 实测表） | 这是核心竞争力，且随模型/驱动/量化方案每周失效 | 自建周期性 profiling 作业，扫 (model, card, TP/EP, ISL bucket) → 落到一张可查询的成本表 |
| **L3 角色翻转与装箱**（翻转代价、冷备、拓扑重打包） | 纯运营 know-how，写出来等于告诉对手你的毛利结构 | 自己压翻转时间：权重驻留 host/NVMe + 冷备实例 + 单次 ≤10% 限速 |
| **多模型共享池 + 训练/离线抢占** | 同上；Cursor 那条引述是极少数漏出来的线索 | 从“离线任务当填料”开始，这是最便宜的一步 |

一句话总结这条赛道的公开信息格局：**Together 公开了“P 池内部怎么分层”，Cerebras 公开了“跨架构 PD 能进生产”，NVIDIA 公开了“必须动态匹配 + 弹性伸缩”，DeepInfra 公开了“代际差是 4×”。但没有任何一家公开“给定 1000 张混合卡，下一分钟该把哪 8 张从 D 翻成 P”的算法。** 那部分只能自己做，而且它的输入（成本矩阵）比算法本身更重要。
</details>

---

## 八、如果只花两天，读这个顺序

1. **Together CPD** —— 半天，拿到“三层池 + 复用度路由 + 三级 KV”这套结构，直接改你的池划分。
2. **NVIDIA《Beyond the Buzz》** —— 半天，拿到“什么时候该拆、什么时候不该拆”的判据，避免把 30B 短 prompt 也硬拆。
3. **Cerebras 那篇** —— 两小时，看跨架构 PD 的**软件接口**（KV Portal / routing framework / decode-only SDK），这是你接异构卡池时最接近的参考实现。
4. **DeepInfra 那篇** —— 一小时，把一个“B300 顶 4×H200”的数字放进你的 TCO 模型，重算 1T 模型的卡片归属。
5. Dynamo Planner / vLLM KV connector / llm-d 文档 —— 一天，决定“自己写控制面”还是“站在别人控制面上改”。
