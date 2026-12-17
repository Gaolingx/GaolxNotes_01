# KV缓存卸载与架构协同

## 🧑‍💻 User

为我讲解下kv cache ssd offload技术，再谈谈怎么和架构co design，比如deepseek v4的indexer 2 layer lookahead，提前拿到topk index之后ssd prefetch topk kv的时间刚好能和计算overlap掉，之前有一个技术叫hisparse可以关注下，不过那个是放在hostmem里，这个会更好一些
然后就是关于这个cache管理是怎么做的，缓存命中率，留存时间优化，冷取热取，与推理框架融合，可以看看3fs，mooncake、deepinfer等开源方案

---
## 😀 默认助手 (7)

下面按“**原理 → 架构 co-design → 缓存管理 → 开源方案**”四段来讲，最后给出一个“能落地的设计草案 + 评估清单”，并明确标出哪些是论文实测、哪些是我的推算。

> ⚠️ 先说清楚一个事实边界，免得后面混淆：我核对了 **DeepSeek-V4 技术报告（`arXiv:2606.19348`）**，§3.5.2 的 on-disk KV cache 讲的是**前缀命中回放**（跨请求复用，消重复 prefill），**并没有**写“indexer 2-layer lookahead + 每步 SSD prefetch 活跃 top-k”。所以你说的这个机制我按“结构上自然成立的延伸设计”来推演，会标出推测部分。

---

# TL;DR（先给结论）

| 判断 | 内容 |
|---|---|
| **SSD offload 的第一性需求** | 是“**idle / 跨 session 保留**”，并非“active decode 装不下”。这类方案是 LMCache / 3FS / Mooncake 系 |
| **你说的这种（per-step 拉 top-k）** | 是第二性需求——“**活跃工作集超 HBM**”。它只在 **稀疏注意力**下成立，因为是稀疏把每步流量从 $O(L)$ 压到 $O(k)$ |
| **“SSD 比 host DRAM 更好”这个说法** | 只在**容量是真正瓶颈**时成立。带宽差 250×，单位容量便宜 10–20×，所以正确说法是：**用分辨率换容量** |
| **2 层 lookahead 的正确作用** | 并非“盖住带宽”，而是“**盖住延迟 + 撑满 IO 队列深度**”。定量上 $d \gtrsim t_{\text{lat}}/t_\ell$，所以 2 恰好好 |
| **最容易踩的坑** | 并非带宽，而是 **per-object 开销**（Range 实测：同样 6 GiB，192 个对象 2.1 s，6144 个对象 3.0 s）和 **SSD 寿命**（Gandalf：全量落盘把寿命从年压到月） |

---

# Part 1 · SSD offload 的本质：一次“带宽换容量”的交易

## 1.1 容量账本

KV 每 token 的字节数，决定了这事有没有可能：

$$
s_{\text{tok}} = N_{\text{layer}}\cdot d_{\text{kv}}\cdot b_{\text{prec}}
$$

- 传统 GQA8 / head_dim 128 / BF16：$\approx 4\text{ KB/token/layer}$ → 61 层 $\approx 250\text{ KB/token}$
- **DeepSeek-V3.2 (MLA)**：576 latent（512 kv_lora + 64 rope）$\times 2\text{B} \times 61 \approx \mathbf{70\ KB/token}$
- **DeepSeek-V4**：CSA 压缩率 $m=4$ + HCA $m'=128$ + BF16(RoPE 维)+FP8(其余) 混合存储 → 论文明确给出：**1M 上下文时，V4-Pro 的 KV 只有 V3.2 的 10%，单 token FLOPs 只有 27%**；对比 BF16 GQA8 基线只有 **~2%**

换算成绝对值（合理锚点）：

| 上下文 | V3.2 MLA | V4-Flash (43 层) | V4-Pro (61 层) |
|---|---|---|---|
| 128K | ~9 GB | ~0.5 GB | ~0.9 GB |
| 1M | ~70 GB | **~3.7 GB** | **~7 GB** |

> 3.7 GB / 1M token 这个数在第三方工作（FlashMemory-DeepSeek-V4, `arXiv:2606.09079`）里也是同一个量级，可以交叉验证。

**关键认知**：哪怕只有 3.7 GB/请求，128 并发 1M 上下文就是 **470 GB**，已经吃掉 8×H200 节点（HBM 1.13 TB）的一半，而 FF/Attention 激活和 CUDA graph 还要占几十 GB。**所以容量墙是真的，但它先撞在“并发 1M”上，不是“单请求”上。**

## 1.2 层级账本（这才是决定架构的东西）

| 层 | 介质 | 节点容量 | 顺序带宽 | 随机延迟 | 相对成本 | 该放什么 |
|---|---|---|---|---|---|---|
| **L0** | HBM3e | 1.13 TB / 8×H200 | 3.3 TB/s（B200: 8 TB/s） | ~0.5 µs | 1000× | 权重、**Indexer-K（地址）**、top-k 命中块、SWA state |
| **L1** | Host DRAM | 1–2 TB | DRAM 本身 0.4 TB/s，但 **PCIe Gen5 x16 ≈ 55 GB/s H2D 是真瓶颈** | ~1 µs + PCIe | 10× | session 全量 compressed KV、预取 staging buffer |
| **L2** | 本地 NVMe Gen5 | 30–60 TB | **14 GB/s**（Gen4: 7） | **80–100 µs**，满 QD 下排队到 300 µs+ | 1× | 冷 session KV、前缀存档 |
| **L3** | 3FS / 远端池 | PB 级 | 集群聚合 6.6 TiB/s，**单客户端受 NIC 限 ~50 GB/s** | 100 µs–ms | 0.3× | 跨节点共享前缀、超长尾 |

**三个硬约束在这里就已经定了：**
1. L1→L0 的 PCIe 只有 55 GB/s，**它和 NIC（PD 分离 / EP all-to-all / MoE dispatch）共享 root complex** —— V4 专门做了 fine-grained EP overlap，说明这条链路的延迟是敏感资源。KV prefetch 必须做 QoS。
2. L2 的带宽只有 HBM 的 **1/236**，所以“SSD 上放活跃工作集”这件事，**命中率必须极高**，否则单次 miss 就能把整个 step 拖慢。
3. L2 必须靠 **高队列深度 + 大 IO（≥128 KB）** 才能跑满 14 GB/s；4K 随机读只能吃到 IOPS 上限而非带宽。**这直接决定了 KV block 的尺寸设计**。

## 1.3 可行性的核心不等式

设某 step 需要从 SSD 搬出的字节：

$$
b_{\text{step}} = \sum_{\ell\in\mathcal{S}} \underbrace{k_\ell}_{\text{top-k 条目数}}\cdot \underbrace{s_\ell}_{\text{条目字节}}\cdot\big(1-h_\ell\big)\cdot \underbrace{u}_{\text{去重系数}}
$$

**可行性条件**：

$$
\frac{b_{\text{step}}\cdot B_{\text{batch}}}{B_{\text{SSD}}}\ \le\ \rho\cdot T_{\text{step}},\qquad \rho\lesssim 0.3
$$

对比 dense 与 sparse（同一 1M 上下文、同一 14 GB/s）：

| | 每 step 读量 | 1M 上下文可行性 |
|---|---|---|
| **Dense attention** | 全上下文 $\approx 3.7$ GB | 264 ms/step @ batch 1 → **完全不可能** |
| **top-k sparse (CSA, k=512)** | $512\times1.15\text{KB}\times N_{\text{CSA层}}\approx 12$ MB | 见下 |

> **这是全文第一个 co-design 论点：稀疏注意力把每 step 流量从 $O(L)$ 变成 $O(k)$，才让 SSD 有机会进入 critical path。** 换句话说——**DSA/CSA 是 SSD offload 的 enabler，不是并列的优化项。**

算一遍（V4-Flash，43 层约一半是 CSA，$k=512$，条目 512 维 K + 512 维 V、混合精度 ≈ 1.15 KB）：

$$
b_{\text{step}}^{\text{raw}} \approx 20\times 512\times 1.15\text{KB} \approx 11.8\text{ MB}
$$

- $h=0.7$（HBM 里留一个 per-request 的“selected-KV L2”）→ 3.5 MB
- $u=0.25$（batch 内 top-k 块并集去重 + 跨 step 时间局部性）→ batch 32 时 **28 MB/step**
- @14 GB/s → **2 ms**；$T_{\text{step}}$ @ batch 32 约 20–25 ms → $\rho\approx 8\%$

**结论：可行，但前提是“命中去重”和“异步重叠”两条都成立。**

> ⚠️ 提醒：V4 里 **HCA 是 $O(L/m')$ 的“半稠密”读**（1M 上下文 ≈ 7812 条目/层），如果 HCA 层数多，它会主导 SSD 流量。做预算时**必须按层类型分开算**——这是我看到很多分析漏掉的地方。同样，SWA 不压缩、V4 论文自己说**体积约为压缩 KV 的 8 倍**。

## 1.4 顺手纠正一个前提（关于 HiSparse）

> 你说“HiSparse 放在 host mem，SSD 这个会更好”——**方向对，但结论需要修正**。

HiSparse（`arXiv:2608.07009`，已合入 SGLang upstream，vLLM 侧也有设计文档）的核心是：全量 KV 放 host pinned memory，GPU 上只留固定大小的 LRU cache，**把 hit detection / LRU replacement / H2D fetch 全部塞进 decode CUDA graph 的 fused kernel 里**；对“跨层共享 selection”的模型做 layer-wise prefetch，能消掉约一半 miss 开销。它有个很硬的实验结论：

> **no-IO oracle 显示“解析机制本身零额外开销，剩下的唯一代价就是 host-device IO”。**

这句话是判决性的：**你这套机制的代价 = 该 tier 的 IO**。从 DRAM 换到 SSD，IO 代价涨约 **250×**（4 TB/s → 14 GB/s，延迟 1 µs → 90 µs）。所以：

| | host DRAM 方案 | SSD 方案 |
|---|---|---|
| 单位置容量成本 | 10× | **1×** |
| 命中率要求 | 中（miss 便宜） | **极高（miss 极贵）** |
| IO 粒度 | 可 4–16 KB 细粒度 | **必须 ≥128 KB 粗粒度** |
| 适用 | 活跃工作集超 HBM | **冷尾 + 跨节点共享 + 低 batch 的活跃集** |

而且这条赛道的真实趋势是**往更快的 tier 走**，不是更慢：IndexerStage 把 Indexer-K 外置到 storage tier 只拿到 8–14% TPS；XM-Sparse 用 scale-up memory pool（X-Mem）比 PCIe 的 HiSparse 快 **4.5×**；ANOR 走 CXL-PNM。**这说明“SSD 替代 DRAM”在 active decode 上不是免费的午餐。**

**更准确的定位**：
- **idle KV / 跨 session / 跨节点前缀** → SSD 是**唯一**经济答案（DRAM 装不下几百 GB~TB）
- **active decode 的 top-k 工作集** → SSD 只在 **(a) 低 batch** 或 **(b) 高去重率** 时打得过 host DRAM

---

# Part 2 · 架构 co-design：indexer lookahead 与 SSD prefetch

## 2.1 先把 V4 的真实结构钉死（论文事实）

| 参数 | V4-Flash | V4-Pro |
|---|---|---|
| 层数 | 43 | 61 |
| 前 2 层 | 纯 SWA | 纯 HCA |
| 其余层 | CSA / HCA **交替** | CSA / HCA **交替** |
| CSA 压缩率 $m$ | 4 | 4 |
| Indexer heads $n_h^I$ | 64 | 64 |
| Indexer head dim $c_I$ | 128 | 128 |
| **top-k（compressed 条目）** | **512** | **1024** |
| HCA 压缩率 $m'$ | 128 | 128 |
| KV 存储精度 | RoPE 维 BF16 + 其余 FP8 | 同 |
| Indexer QK 精度 | **MXFP4（带 QAT）** | 同 |

三个对 offload 极其关键的论文细节（§3.5.1）：

1. **Indexer-K 本身就是压缩过的**（与 $C_{\text{Comp}}$ 同一次压缩，$c_I=128$，FP4）。这意味着**索引体积只有主 KV 的 ~9%**——1M 上下文时约 **0.3 GB**，**可以整体常驻 HBM**。这就是“地址常驻、载荷外置”的物理基础。
2. **异构 KV layout**：CSA/HCA 的 compressed KV + SWA/tail 的 **state cache**（当作 SSM state 处理，固定大小池轮转分配）。
3. **Sparse kernel co-design**：block 内 token 数必须是 $\mathrm{lcm}(m, m')$ 的整数倍，“padding 到 cache line 对齐能提升性能”。**这句话对 SSD 方案是白送的设计约束——你的 block 尺寸天然就对齐了。**

§3.5.2 的 on-disk 策略也很有参考价值：**CSA/HCA 的 compressed KV 全存盘**（前缀命中直接读，只有尾部不完整压缩块要重算）；**SWA 给了三档**——全存（零冗余但写密集、SSD 访问不均衡）、**周期 checkpoint**（每 $p$ token 存一次窗口）、**完全不算**（靠 CSA/HCA 已缓存的结果重算最后 $n_{\text{win}}\cdot L$ 个 token）。

> 第三档的洞察很漂亮：**SWA 的 state 只依赖最近 $n_{\text{win}}$ 个 token 的上层 SWA state，所以重算 $n_{\text{win}}\times L$ 个 token 就能重建——用算力买写带宽。** 这就是“用计算换 I/O”的正确形态。

## 2.2 “2-layer lookahead”到底指什么：三种语义必须分清

这是整个设计最容易含混的地方。三种 lookahead **预取窗口差 3 个数量级**：

| 类型 | 预测源 | 窗口 | 能盖住什么 | 精度 |
|---|---|---|---|---|
| **(a) 层内流水** | 本层 indexer 刚算出的 top-k | 单层 attention 时间（~0.1–0.5 ms） | 延迟、单块 RTT | 100%（精确） |
| **(b) 跨层推测** | 用 layer $i$ 的 $q_i$ 推测 layer $i+1, i+2$ | $2\times t_\ell$（~0.5–1 ms） | **多撑 ~1 个数量级的延迟预算 + 队列深度** | ~85–95% |
| **(c) 跨 step / 跨请求** | radix tree 前缀命中、下一轮对话前缀、agent tool-call 返回时机 | 整个 prefill / 上一轮生成（10 ms–10 s） | **真正的带宽**（MB–GB 级） | 近 100%（前缀）/ 可预测（agent） |

**为什么“2 层”是个好数字？** 因为恰好是延迟预算，不是带宽预算：

$$
d \gtrsim \frac{t_{\text{lat}}}{t_\ell}
$$

$- t_\ell \approx T_{\text{step}}/N_{\text{layer}}$，batch 32 时 $T_{\text{step}}\approx 25$ ms、43 层 → $t_\ell\approx 0.58$ ms
- NVMe 在负载下的有效延迟 $t_{\text{lat}}$ ≈ 0.3–1 ms（含排队）
- → $d \gtrsim 0.5$–$1.7$，**取 2 就够了**

> 💡 **这是我最想强调的一点**：很多人误以为 lookahead 深度要盖住整个 step 的字节量。**错。带宽是全程平摊的**——28 MB 摊在 25 ms 里只有 1.1 GB/s；lookahead 只需保证“**pipeline 不断流**”和“**IO 队列里有足够多的在飞请求（QD）**”。2 层的窗口（~1.2 ms）在 QD=32、单 IO 128 KB 时能发 4 MB，**远超 1.1 GB/s × 1.2 ms = 1.3 MB**。所以 2 层是“够用且不浪费”的值。

**另一个支撑 2 层的数据点**：V4 的 CSA/HCA 是**交替**的，所以相邻两个 CSA 层正好隔 **2 层**——“2-layer lookahead”刚好够到下一个需要 top-k 的层。这个巧合很可能就是该设计叫“2 层”的原因。

**跨层推测的精度有多少？** DFly2（`arXiv:2611.34776`）在 DS-V4.1-Flash 上实测：**把某一步的选择提前一步用，仍覆盖后续 token 实际选择的接近 90%**。HiSparse 也报告对“跨层共享 selection”的模型做精确 layer-wise prefetch 能消掉约一半 miss 开销。所以 $\alpha\approx 0.9$ 是有实验支撑的。

**精度不完美怎么办？** 两种兜底，要显式实现：
- **保守并集**：layer $i$ 预测 $\cup$ layer $i+1$ 实际结果 = 一定正确但多取（over-fetch）
- **降级注意**：miss 的块用“已经落地的部分”先算，落齐后修正（近似，但只影响极少数 block）

有效带宽利用率：

$$
\eta = \alpha\cdot\frac{k}{k+o}
$$

$\alpha=0.9$、over-fetch 10% → $\eta\approx 82\%$。**这 18% 是 SSD 方案必须付的“预测税”，做容量规划时要算进去。**

## 2.3 Page-table 类比：一个能统一所有层的抽象

这是我建议的 mental model，也是 V4 结构天然支持的：

```
Indexer-K (128 dim, FP4, ~0.3 GB @1M)   ← 页表，永远在 HBM
        │  算 top-k → block id 列表（虚地址）
        ▼
   Block Table / 位图（GPU 侧）          ← TLB，per-request per-layer
        │  hit / miss
   ┌────┴─────────────────────────────┐
   ▼                                  ▼
HBM 热窗口 (LRU)              miss → 发起批量 GDS 读
   │                                  │
   └────────► Attention Kernel ◄──────┘
              (tile 级流水，边到边算)
```

**这个抽象的威力**：一旦“地址”和“载荷”分离，**稀疏选择、容量分层、预取、压缩、去重全部解耦**，可以各自独立演进。V4 的 Indexer-K 只占主 KV 的 9%，就是这套抽象能成立的物理依据。

## 2.4 三个“不 overlap 就崩”的点

| 冲突点 | 现象 | 解法 | 论文依据 |
|---|---|---|---|
| **PCIe/NIC 争用** | GDS 直读 HBM 与 EP all-to-all / PD 传输抢 root complex | pause-gated、chunked、双流隔离紧急回写 | XPool 的 PCIe Manager（1.10–1.14× TPS，其中 14% 来自它） |
| **写路径 / 寿命** | 全量落盘 → 寿命从年掉到月 | 选择性准入 + 按 attention 类型加权 + session 结束信号 | Gandalf（寿命 **7.3×**）、SARIA（写入 **−57~59%**） |
| **per-object 开销** | 对象数炸了，带宽还没满就崩 | 布局按 session 连续 + layer-major，成本只随**字节数/物理 batch** 走 | Range（6 GiB：192 对象 2.1 s vs 6144 对象 3.0 s）、FlatCake |

---

# Part 3 · Cache 管理怎么做

## 3.1 粒度与寻址

**block 尺寸是三个约束的交集**，不是随便选的：

$$
\text{block size} = \max\Big(\underbrace{\mathrm{lcm}(m,m')\cdot B}_{\text{kernel 对齐}},\ \underbrace{128\text{ KB}}_{\text{SSD IO 对齐}},\ \underbrace{\text{cache line 对齐}}_{\text{V4 论文明确要求}}\Big)
$$

- kernel 侧：V4 要求 block 内原始 token 数是 $\mathrm{lcm}(m,m')$ 的倍数（$m=4, m'=128$ → 128 的倍数）
- SSD 侧：4K 随机读只能吃 IOPS，**必须 ≥64 KB、最好 128–256 KB** 才跑满带宽
- **幸运的是这两者天然一致**：$m'=128$ 已经逼你把 block 做到 128 token 起步

**寻址**：要用**逻辑地址**而非物理地址。UlaCache（`arXiv:2610.29820`）的教训是 TP/DP 下物理布局会变，必须用稳定 logical slot，由运行时维护映射并支持迁移；它因此拿到比 HiSparse 高 **11.4×** 的可用容量。你的 SSD 方案如果一开始就绑物理偏移，后面换 TP 度就得全量重写。

## 3.2 命中率：先分清三个正交的东西

很多人把“命中率”混成一个数，实际上要分开看：

| 指标 | 定义 | 优化手段 | 论文锚点 |
|---|---|---|---|
| **$h^{L1}$** session 内 HBM 命中 | 本 step top-k 有多少已在 HBM | selected-KV LRU 窗口大小、跨 step 时间局部性 | — |
| **$h^{L2}$ 跨请求前缀命中** | prefix 有多少在 L1/L2/L3 | 内容哈希 + radix tree + 路由亲和 | FlatCake **91.6% vs 71.1%** |
| **$h^{L3}$ SSD 命中** | 需要的块有多少在盘上 | 容量 + 淘汰策略 + 准入 | — |

**影响最大的是“工作集形状”，不是淘汰算法。** 《The Storage View of KV Cache》（`arXiv:2611.10178`，11 条生产 trace）给了个非常实用的结论——KV state 只有两种形态：

| 形态 | 特征 | 正确策略 |
|---|---|---|
| **单 session 累积型** | 会话内复用，随深度增长，**会话结束即失效** | 保留到 **session 完成信号**到达为止；idle 期不必回收 |
| **多 session 共享型** | 跨会话复发，寿命长，热前缀 + 巨大冷尾 | 按**复用频次/复用距离**保留；前缀共享 |

而且**只需要三个通用信号就够**：`workload_id` / `session_id` / `session_completion`。这比做应用特化要靠谱得多，实测能多留 **22%** 的 session 内命中、减少 **40%** 的无效状态。

**要警惕 “LRU cliff”**（LoomKV 命名）：容量跨过工作集边界时，命中率断崖式下跌。所以**容量规划要看 P99 前缀长度分布，不是均值**。

## 3.3 留存时间 / 淘汰 / 准入：本质是 ROI 计算

不要用 LRU/LFU/TTL 这类“通用策略”直接上 SSD。**每个 block 的保留价值是可算的**：

$$
\text{ROI}(b) = \underbrace{P_{\text{reuse}}(b)\cdot C_{\text{recompute}}(b)}_{\text{收益}}\ -\ \underbrace{C_{\text{store}}(b) + P_{\text{reuse}}(b)\cdot C_{\text{read}}(b)}_{\text{成本}}
$$

其中 $C_{\text{recompute}}$ 不是常数——**它随上下文长度和 batch 负载变化**（高负载时重算一个 1M 前缀是灾难，低负载时几乎免费）。所以**在线负载感知的阈值是必须的**。

按这个框架，几个策略的定位就清楚了：

| 策略 | 做法 | 效果 | 出处 |
|---|---|---|---|
| **成本感知淘汰** | GDSF 类：$(\text{freq}\times\text{cost})/\text{size}$ | 比 LRU 强在“大块不一定值钱” | 经典 Web cache，直接可用 |
| **选择性准入（写门限）** | 只在“预计复用 > 摊销阈值”时才落盘 | SSD 写入 **−57~59%** | SARIA |
| **按 attention 类型加权** | **优先准入 full-attention KV**，压缩 KV 次之（访问模式相同但未来用途不同） | 寿命 **×7.3**，命中率几乎不掉 | Gandalf |
| **学出来的留存** | Prefix Reuse Predictor + Cost-Aware Retention Score + 自适应阈值 | TTFT **−56%** | KVLearn |
| **写后提升** | prefill 后把 SSD 命中块**上提到 DRAM**，本 session 后续复用走 DRAM | 减少重复 SSD 读 | SARIA |
| **免冗余** | 不在 DRAM 留 GPU 已有块的副本（GPU-as-Capacity 而非 GPU-as-Cache） | 容量 $C \to C+G$，线性扩展 | XPool |

> **`GPU-as-Cache` vs `GPU-as-Capacity` 这个区分很重要**：前者 GPU 里的块在 host 还有一份副本（1 份数据 2 份存储）；后者稳态下每块只存一份。当 HBM 容量接近 DRAM 容量时，前者无法把 HBM 转成有效容量。

## 3.4 冷热分层：给一张可执行的表

| 层 | 内容 | 命中目标 | 淘汰策略 | 失效信号 |
|---|---|---|---|---|
| **热（HBM）** | SWA state、未压缩 tail、**最近被 top-k 选中的块** | $h^{L1}>0.7$ | per-request LRU（HiSparse 做法：fused kernel 内完成） | step 结束 |
| **温（Host DRAM）** | 本 session 全量 compressed KV + **预取 staging** | 直接服务 | 成本感知 + session 优先级 | session 完成 |
| **冷（本地 NVMe）** | 历史 session、长尾前缀 | $h^{L3}>0.9$（**miss 太贵**） | GDSF + 写入摊销门限 | TTL / 容量压力 |
| **远端（3FS/池）** | 跨节点共享前缀、灾备、模型版本归档 | 前缀命中 | 中心化命名空间，几乎不删 | — |

**冷热切换的三个可预测信号**（按可靠性排序）：
1. **session 完成信号** → 该 session 私有 KV 立即变冷（最可靠，直接消灭 idle 回收难题）
2. **multi-turn 前缀推演** → 下一轮请求 = 旧前缀 + 本轮输出，**生成开始那一刻就能预取整个新前缀**
3. **agent tool-call 时机** → TripleKV 用 tool-aware latency predictor 预测工具何时返回，提前把 KV 从 SSD 拉到 DRAM（**关键路径 SSD 读从 45–76% 降到 <10%**，P95 TTFT −49%）

> 第 3 点对你特别相关：**能预测“何时复用”比能预测“复用哪块”更有价值**，因为它把预取窗口从毫秒级拉到了**秒级**——这才是真正能盖住 SSD 带宽的窗口。

## 3.5 与推理框架融合的三条路径

### 路径 A：连接器层（改动最小，最推荐先做）

vLLM V1 的 `KVConnectorBase` 已经是事实标准接口，HiSparse 就是作为 **local KV connector** 接进去的，并支持用 `MultiConnector` 和 PD 连接器组合：

```python
class SSDLookaheadConnector(KVConnectorBase):
    # ---- scheduler 侧（必须同步且 O(1)，不能碰 IO）----
    def get_num_new_matched_tokens(self, req, num_computed_tokens) -> int:
        """返回能在 SSD 命中的 token 数；依据 block hash 元数据，纯内存操作"""

    def build_connector_meta(self, sched_out) -> Metadata:
        """产出 {layer_id: [physical_block_ids]} —— 也就是'虚地址→物理块'的映射"""

    # ---- worker 侧（真 IO，全部 async）----
    def start_load_kv(self, forward_ctx):
        """在 layer i 发起 layer i+1..i+d 的批量 GDS 读（d=2）"""

    def wait_for_layer_load(self, layer_idx):
        """该层 attention 前 sync 对应 cuda event；实现上应尽量改成 tile 级流水"""

    def save_kv_layer(self, layer_idx, ...):
        """写回：过写入门限 + 按 session-contiguous/layer-major 布局合并成大 IO"""
```

**踩坑清单（都是别人踩过的）：**
- `get_num_new_matched_tokens` 里**绝对不能做 IO**，否则调度器被阻塞
- 写回**必须合并**：Range 的教训是成本随**对象数**增长，不随字节数
- `O_DIRECT` vs page cache 是个真实的 trade-off：LMCache 实测同一路径 warm TTFT 从 **27 ms 涨到 93 ms**（每个 warm 请求重读同一 ~12 MB 局部 chunk）——**可预测性 vs 平均延迟**，要按 SLO 选

### 路径 B：调度器层（收益最大，最难）

- **Look-ahead LRU**：用调度器 **pending queue 里的未来请求**做淘汰决策，PCR 实测 TTFT **2.47×**
- **Cache-aware routing**：Mooncake 的核心——按前缀分布决定请求去哪个实例，而不是 round-robin
- **Early rejection**：容量不够时提前拒绝，而不是排队到超时
- **两层信号打通**：HEAR 协议（`arXiv:2610.06597`）的思路——harness 知道 workflow 依赖和 context 生命周期，引擎知道队列和 KV 状态，两者互补

### 路径 C：内核层（决定成败）

- **fused resolve kernel**：hit detection + LRU + H2D 全塞进 CUDA graph（HiSparse 的关键贡献，no-IO oracle 证明零开销）
- **GDS / cuFile 批量提交**，绕开 CPU bounce buffer（FlatCake 用它做“合并 SSD 读直接流进有界 GPU 窗口”）
- **TMA bulk async + tile 级流水**：XM-Sparse 用 `cp.async.bulk` 把检索与 attention 融合
- **GPU-initiated DMA**：Indexer-K 这种“可预测”的访问，用 SM 高效发起而不是 CPU 发起

---

# Part 4 · 开源方案怎么读（按“该抄什么”组织）

<details>
<summary><b>点开：3FS / Mooncake / DeepInfer 的定位差异</b></summary>

| 方案 | 它解决的**真问题** | 该抄什么 | 不该指望什么 |
|---|---|---|---|
| **3FS**（Fire-Flyer FS，DeepSeek） | **共享盘**，不是缓存。解耦式架构（metadata + storage + client，chain replication），RDMA + 用户态零拷贝 I/O（USRBIO），FUSE 兼容 | 跨节点**统一命名空间** + 聚合带宽（集群 6.6 TiB/s 读）；让任意节点能读到任意前缀，才能做 cache-aware routing | 单客户端仍受 NIC 限（~50 GB/s）；它不帮你决定“热块放哪” |
| **Mooncake**（Moonshot/Kimi） | **KVCache-centric 调度**：PD 分离 + Transfer Engine + Store + Conductor | ① layer-wise pipelined KV 传输（每层算完就传，计算通信重叠）② 前缀感知路由 ③ 把“缓存”上升成全局调度问题 | 它的 tier 里 DRAM 是主角，SSD 只是兜底 |
| **DeepInfer** | 新一代 serving engine（被和 vLLM/SGLang 并列引用），极端形态见 **DeepInfer-Mac**：750B 级模型、338 GiB 权重在 SSD、24 GB 统一内存、**next-layer prefetching 带来 21% 吞吐提升** | **“权重和 KV 同在 SSD 上，next-layer prefetch 统一调度”** 的思路——这正是你要做的 prefetch 的极端版验证 | Mac 场景 0.21–0.72 tok/s，是可行性验证不是性能参考 |
| **LMCache** | 最成熟的 KV cache layer（DRAM/disk/remote 后端），vLLM 集成参考实现 | 连接器接口形态、MP 架构、O_DIRECT 取舍 | 淘汰策略偏 LRU，需要换 |

</details>

<details>
<summary><b>点开：稀疏注意力侧的系统（你的方案会直接撞上这些）</b></summary>

按“外置到什么 tier”排序，能清楚看出趋势：

| 系统 | tier | 关键机制 | 相对 HiSparse |
|---|---|---|---|
| **HiSparse** (`2608.07009`) | Host DRAM | fused resolve kernel in CUDA graph；layer-wise prefetch | 基线，peak 吞吐 **×4.7** |
| **UlaCache** (`2610.29820`) | Host DRAM | **统一逻辑地址** + 并行分桶 LRU | 容量 **×11.4**（TP 下） |
| **LeanSparse** (`2611.04671`) | Host DRAM | prefill 用两个复用 buffer 流式过层；**coarse-to-fine 索引**（先查紧凑表示，再取原 key 精排） | 950K 上下文**并发 ×2.95**，吞吐 **×2.14** |
| **IndexerStage** (`2611.28625`) | **独立存储 tier** | **把 Indexer-K 外置**，只留当前层 | batch **+12~23%**，TPS ×1.08–1.14 |
| **XPool** (`2612.05921`) | Host + SSD（PD 分离） | **zero-redundancy（GPU-as-Capacity）** + PCIe Manager | 并发 ×1.46，吞吐 ×2.51 |
| **XM-Sparse** (`2611.22280`) | **Scale-up memory pool** | K-index prefetch + TMA 融合检索 | **×4.52**（对 HiSparse） |
| **ANOR** (`2611.30417`) | **CXL-PNM** | 在存储侧算 miss，GPU 只算命中 | **×2.3**（对 HiSparse） |

**三个可直接复用的洞察：**
1. **Indexer-K 也是要被 offload 的**（IndexerStage / XM-Sparse / LeanSparse 都在做）——它在 1M 上下文占 ~0.3 GB，不致命但会被计入“HBM 容量仍是瓶颈”。你做 SSD 方案时，**indexer-K 是“必须常驻 HBM”的那 9%**，不能再省。
2. **coarse-to-fine 索引**（LeanSparse）：先用极紧凑表示粗筛，再取原 key 精排 → 大幅降低索引侧 IO。如果你的 top-k 预测要做跨层推测，这个技巧能降低推测成本。
3. **prefill 也要流式**（LeanSparse）：prefill 逐层消费历史，用两个复用 buffer 流式过层，**能让 950K 上下文的临时内存需求降到可接受**——这是很多人只做 decode 优化时漏掉的。

</details>

<details>
<summary><b>点开：纯存储侧的 SSD 方案（布局/寿命/压缩/调度）</b></summary>

| 系统 | 解决什么 | 关键数字 |
|---|---|---|
| **FlatCake** (`2610.38355`) | DRAM/SSD **对等（flat）而非分层**，64 位统一地址；**创建时就放到目标介质、session 连续 + layer-major、永不迁移**；GDS 合并读直接进有界 GPU 窗口 | TTFT ×1.40–2.42；命中率 **91.6% vs 71.1%** |
| **Range** (`2610.21241`) | **成本只随字节/物理 batch，不随逻辑对象**；byte stripes 让介质布局与复用粒度解耦 | 6 GiB 在 32× 对象数范围内 TTFT 稳定在 1.79–1.80 s（LMCache 从 2.12 → 3.01 s） |
| **SARIA** (`2610.31169`) | 选择性持久化 + 写后提升 + 传输协调（pace DRAM 读以免和 SSD 抢 GPU ingress） | SSD 写 **−57~59%**，TTFT −42~80% |
| **Gandalf** (`2610.30791`) | **寿命感知准入**：优先 full-attention KV | SSD 寿命 **×7.3** |
| **LoomKV** (`2611.32954`) | **无损压缩当扩容**：BF16 高位 3-bit 两级码 | 0.71× 体积，等效 tier 大 1.4×，goodput ×2.7–3.6 |
| **TripleKV** (`2611.25112`) | **预测何时**而非何块；tool-aware latency predictor | 关键路径 SSD 读 45–76% → **<10%** |
| **Mayfly** (`2611.32224`) | HBF 生命周期管理，按 burst 涨落决定“就地读 vs 搬回 HBM” | 完成时间 −34%（×256 session 时 −55%） |
| **HyMCache** (`2607.18141`) | CXL-HM（小 DRAM + 大 SSD 在 CXL 后面）当远端 tier | 同 DRAM 预算下比本地 LMCache 快 3.0×；比 1 TB 分布式 DRAM Mooncake 慢 30% 但**省 16× DRAM** |
| **MemLLM** (MICRO'26) | 极端路线：**在 SSD 里做 attention**（ISP），PCIe 只回传结果 | 端到端 ×4.06 |

</details>

---

# Part 5 · 我建议的落地草案

## 5.1 架构（四层 + 双索引）

```
┌──────────── HBM ────────────────────────────────────────┐
│ weights (FP4/FP8) │ Indexer-K 全量常驻 (~0.3 GB @1M)     │
│ SWA/tail state 池  │ selected-KV 热窗口（per-req LRU, 预算 S）│
│ Block Table（位图/TLB）│ Prefetch Ring（d=2, 每层一个 slot）  │
└─────────────────────────────────────────────────────────┘
             ▲ 只搬 miss（tile 级流水，不整层等）
             │ GDS 批量读 / cp.async.bulk
┌──────────── Host DRAM ──────────────────────────────────┐
│ 本 session 全量 compressed KV │ staging（预取落地区）   │
│ 前缀 radix tree（跨请求）      │ victim cache            │
└─────────────────────────────────────────────────────────┘
             ▲ 选择性写回（过 ROI 门限，session 连续 + layer-major）
┌──────────── Local NVMe ─────────────────────────────────┐
│ 历史 session KV │ 前缀存档 │ 唯一副本（不做 DRAM 冗余） │
└─────────────────────────────────────────────────────────┘
             ▲ 只读、几乎不删
┌──────────── 3FS / 远端池 ──────────────────────────────┐
│ 跨节点共享前缀（供 cache-aware routing）│ 版本归档      │
└─────────────────────────────────────────────────────────┘
```

## 5.2 关键参数怎么定

| 参数 | 定法 | 示例 |
|---|---|---|
| **lookahead 深度 $d$** | $d \gtrsim t_{\text{lat}}/t_\ell$ | 2（$t_\ell$=0.58 ms，$t_{\text{lat}}$=0.3–1 ms） |
| **block 尺寸** | $\max(\mathrm{lcm}(m,m')\cdot B,\ 128\text{KB})$ | 128 token，≈147 KB/层 |
| **HBM 热窗口 $S$** | 覆盖 top-k 的 70–80%：$S \approx 0.75 k\cdot s\cdot N_{\text{CSA}}$ | 0.75×512×1.15KB×20 ≈ **8.8 MB/req** |
| **写回门限** | $P_{\text{reuse}}\cdot C_{\text{recompute}} > C_{\text{write}}+C_{\text{read}}$，按当前负载动态 | 用 KVLearn 的 ATC 在线调 |
| **IO QD** | 要 ≥ 带宽目标/单 IO 带宽 | 14 GB/s ÷ (128 KB/100 µs) ≈ **QD 11**（留 2× 余量 → 24–32） |

## 5.3 评估清单（这些指标少一个都判断不了）

| 类别 | 指标 |
|---|---|
| **端到端** | goodput@SLO（不是吞吐）、P50/P95/P99 TTFT 分解（排队 / 前缀 IO / 计算）、TPOT |
| **流量** | **miss bytes per step**（核心）、SSD 读放大/写放大、prefetch 精确率 $\alpha$ / over-fetch 率 $o$、$\eta$ |
| **命中** | 分 tier 命中率 $h^{L1}, h^{L2}, h^{L3}$、per-block ROI 分布、LRU cliff 位置 |
| **寿命** | DWPD 消耗率、按 attention 类型的写入配比 |
| **争用** | PCIe 利用率 vs NIC 利用率的交叉影响（关掉 prefetch 对比 EP 通信延迟） |
| **正确性** | 与“全 HBM + 无 offload”**逐 token 对齐**（HiSparse 强调 exact，这个必须守住） |

## 5.4 分阶段落地（按风险排序）

1. **阶段 1（3–4 周）**：只做 host DRAM tier，照 HiSparse 的 fused resolve kernel 思路接进 vLLM `KVConnector`。**拿到 baseline 和正确性保证，风险最低。**
2. **阶段 2**：加 SSD tier，**布局第一次就要设计对**（immutable + session 连续 + layer-major，FlatCake 的教训：后面没法改）。先只做“前缀命中回放”，不上 per-step paging。
3. **阶段 3**：上 indexer lookahead + per-step top-k prefetch。必须先有 $\alpha$ 的离线测量（用真实 trace 统计“提前 $d$ 层的选择覆盖率”），否则无法设参数。
4. **阶段 4**：接 3FS / 远端池，做跨节点前缀共享 + cache-aware routing（Mooncake 的路子），这才是全局收益最大的地方。

---

# 最后：三个我认为最反直觉的结论

1. **稀疏注意力是 SSD offload 的前提，不是可选项。** 它把每步流量从 $O(L)$ 变成 $O(k)$（差 2 个数量级）；没有 DSA/CSA，SSD 在 critical path 上永远算不过来。

2. **lookahead 要紧的是延迟，而不是带宽。** 带宽是全程平摊的（1.1 GB/s 而不是 14 GB/s），所以 $d=2$ 就够；把 lookahead 做深到 20 层，收益几乎为零，只会增加 HBM 预取 buffer 压力。

3. **真正的瓶颈是“per-object 开销”和“SSD 寿命”，带宽不是主要瓶颈。** Range 的 6 GiB 实验（192 对象 2.1 s vs 6144 对象 3.0 s）和 Gandalf 的寿命数据都是这个意思：**先设计布局和准入，再谈带宽。**

---

**需要说明的边界**：DeepSeek-V4 报告中**没有**“indexer 2-layer lookahead + per-step SSD prefetch”的记载（§3.5.2 是 on-disk 前缀回放）；我把这个机制按结构推演并标注了推测部分。文中 $\alpha\approx0.9$ 来自 DFly2 的跨 step 实测，跨层推测的精度需要你自己在目标模型上测。几个第三方 preprint 的数字建议复核后再引用。

---
## 🧑‍💻 User

我认为这个方向很值得研究，而且它不应该简单地被定义为 **KV Cache 的 SSD Offload**。更准确地说，它是：
**利用模型的稀疏注意力结构，把 KV Cache 从 GPU HBM 扩展到 Host DRAM、NVMe SSD，形成分层存储系统，再通过模型的 lookahead 能力提前预测未来的 KV 访问，实现计算与 I/O 的 pipeline overlap。**

这里有一个很重要的架构转变：
传统 KV Cache 系统的思路是：模型需要什么 KV，就从某一级缓存取什么 KV。
而我们描述的方案是：模型提前告诉存储系统接下来大概率需要什么 KV，存储系统在模型计算当前层时，就把未来需要的数据搬进 GPU。
这已经接近一种 **Model-driven Predictive Memory Hierarchy**，而不只是传统的缓存置换。

继续从五个层次讲：
1. KV Cache SSD Offload 的基本架构与性能模型。
2. Sparse Attention + Indexer Lookahead 如何与 SSD Prefetch 做 co-design。
3. GPU / Host / SSD 多级 Cache 的管理、命中率和淘汰策略。
4. 3FS、Mooncake、HiSparse 等系统分别解决什么问题。
5. 如何把它集成到 vLLM / SGLang 一类推理框架中。

---
## 😀 默认助手 (7)

你这个定义是对的，而且抓到了要害。我把它再补充一层：传统 KV cache 分层做的是两条轴——**容量轴**和**带宽轴**；你现在引入的是第三条轴——**时间轴**：模型把“未来的访问计划”作为一等公民暴露给存储系统。

这带来一个不太直观但很重要的推论：

> **一旦访问计划可预测，DRAM 层就不再是 cache，而是一个带 deadline 的实时 staging queue；管理目标随之从“最大化命中率”变成“最小化 deadline miss”。** 早取 和 晚取 一样糟：晚了 stall，早了一直占着 HBM 还白烧带宽。

这就是 Model-driven Predictive Memory Hierarchy 和传统分层缓存的根本区别。下面按你的五层展开。

---

# 1 · 基本架构与性能模型

## 1.1 三平面（tri-plane）拆分：先搞清“什么能搬”

这是我认为最该先做的事。V4 这种结构下，每步的内存流量**不是一种东西**，是三种，比例差了 1–2 个数量级：

| 平面 | 内容 | 复杂度 | 1M 上下文/step/请求 | 能否外置 |
|---|---|---|---|---|
| **Address plane** | Indexer-K（$c_I{=}128$, FP4） | $O(L/m)$ | $21\times250\text{k}\times64\text{B}\approx \mathbf{336\ MB}$ | ❌ 不能（IndexerStage 试过，只换来 8–14% TPS） |
| **Payload plane** | 被选中的 top-k compressed KV | $O(k)$ | $21\times512\times1.15\text{KB}\approx \mathbf{12.4\ MB}$ | ✅ **这才是你的战场** |
| **State plane** | SWA state + 未压缩 tail | $O(n_{\text{win}})$ | 小且固定 | ❌ 必须 HBM |
| （附）**HCA plane** | HCA 层 $O(L/m')$ 半稠密读 | $O(L/128)$ | ~$20\times9\text{MB}\approx 180$ MB | ❌ 实际不可外置 |

**结论先摆出来**：可 offload 的 payload 只占全部流量的 **≈2–4%**。

<div align="center">

$$
\frac{T_{\text{pay}}}{T_{\text{addr}}+T_{\text{hca}}+T_{\text{pay}}}=\frac{12.4}{336+180+12.4}\approx 2.3\%
$$

</div>

这不是坏消息，恰恰是**这个方向能成立的根据**：

- 需要外置的数据量被稀疏性死死钉在 $O(k)$，**与上下文长度解耦** → 1M 和 32K 的 SSD 压力一样
- 但它也说明：**SSD offload 永远解决不了“索引扫描”和“HCA”这两个真瓶颈**，别把 KPI 押错

> 💡 顺便自检一下这套数的自洽性：三平面合计 528 MB/step/请求，batch 32 → 16.9 GB/step，@3.3 TB/s HBM = 5.1 ms，占 25 ms step 的 20%。合理。所以“1M × 32 并发”这个档位，HBM 带宽在有压力但没爆，SSD 侧 400 MB/step = 16 GB/s，**两块 Gen5 SSD 刚好**。

## 1.2 数据面 / 控制面分离

```
        ┌──────────── 控制面（低频，µs–ms 级）────────────┐
模型 ───►│  Hint Producer → Prefetch Scheduler → Deadline Queue │
        └───────────────────────────────────────────────┘
                              │ 下达 IO 描述符（虚地址 + deadline + 置信度）
        ┌──────────── 数据面（高频，tile 级）────────────┐
        │  BlockTable lookup → DMA 描述符环 → GDS/TMA 引擎 │
        └───────────────────────────────────────────────┘
```

**控制面绝不能在 critical path 上**。所有决策（要不要取、取多少、什么优先级）在 CPU/低优先级 SM 上做，GPU 只消费“已经落地”或“正在落地”的地址。这一条是 HiSparse 的 fused kernel 设计教给我们的最重要经验：**解析逻辑零开销，代价只有 IO 本身**。

## 1.3 三个 bound（这是性能模型的骨架）

**① 容量 bound**（决定能开多少并发）

$$
N \le \frac{C_{\text{HBM}}^{\text{free}} + f_{\text{ext}}\cdot C_{\text{ext}}}{s_{\text{req}}},\qquad s_{\text{req}} = L\cdot s_{\text{tok}}
$$

$f_{\text{ext}}$ 是外置比例。注意 —— 因为 payload 只占 2–4%，**把 payload 全外置，容量只降 2–4%**；真正让容量变紧的是 address plane 和 HCA。所以单纯 “KV offload” 对提升并发的帮助远小于直觉。

**② 带宽 bound**（决定 SSD 要吃多少）

$$
N\cdot(1-\phi)\cdot T_{\text{pay}} \;\le\; \rho\, B_{\text{ssd}}\, T_{\text{step}}
$$

$\phi$ = payload 在 HBM 的驻留率，$\rho$ = 允许占用 step 时间的比例（建议 ≤0.3）。反过来看更实用：

$$
\text{TPS}_{\max}=\frac{B_{\text{ssd}}}{b_{\text{tok}}},\qquad b_{\text{tok}}=(1-\phi)\cdot\frac{T_{\text{pay}}}{\text{1 token 输出}}
$$

单盘 Gen5：$14\text{ GB/s} / 12.4\text{ MB} \approx \mathbf{1100\ tok/s}$。一个 8 卡节点算力大概给到 1000–3000 tok/s —— **2–3 块盘就能覆盖整节点**。这个数字对选型很关键。

**③ 延迟 bound**（决定 lookahead 深度）

$$
d\cdot t_\ell \;\ge\; t_{\text{lat}}+\frac{(1-\phi)\,k\,b_{kv}}{B_{\text{ssd}}}
$$

代入 ($t_\ell{=}0.58$ ms, $t_{\text{lat}}{=}0.3$ ms, $k b_{kv}{=}590$ KB, $\phi{=}0.7$, 14 GB/s)：

$$
d \ge \frac{0.3\text{ms} + 0.013\text{ms}}{0.58\text{ms}} \approx 0.54 \;\Longrightarrow\; d=2 \text{ 留余量}
$$

**再看队列深度**（Little's law）：在飞字节 $=B\cdot t_{\text{lat}}=14\text{ GB/s}\times300\,\mu s=4.2$ MB，单 IO 128 KB → **QD ≈ 33**。低于这个数，14 GB/s 你根本跑不满。

> 这两条合起来就是“2 层 lookahead + 32 深度 IO 环”的由来。**参数不是拍的，是这两个不等式解出来的。**

## 1.4 关键不等式：什么情况下这套东西值得做

$$
\underbrace{\frac{P_{\text{miss}}\cdot C_{\text{recompute}}}{C_{\text{stall}}}}_{收益} \;>\; \underbrace{1+\frac{C_{\text{write}}+C_{\text{occupancy}}}{C_{\text{read}}}}_{成本}
$$

左边是“避免的重算”，右边是“多级搬运的代价”。**注意 $C_{\text{recompute}}$ 是负载相关的**：高并发时重算 1M 前缀是灾难，低并发时近乎免费。所以**这个不等式每天每小时的答案都不一样** → 必须有在线控制器，不能写死策略。

---

# 2 · Sparse Attention + Indexer Lookahead 与 SSD Prefetch 的 co-design

## 2.1 为什么 V4 的 CSA/HCA 交替结构“天然”支持 2 层 lookahead

这是我上一轮提到的猜测，这里给完整的推导。

V4 的层序是 `[SWA, SWA] + (CSA, HCA) × k` 交替。所以：

```
layer i   (CSA): indexer_i → exact top-k → 发 layer i+2 的 prefetch
layer i+1 (HCA): 没有 lightning indexer！纯计算 → 这一层的全部时间 = 纯 prefetch 窗口
layer i+2 (CSA): indexer 精确结果到达 → 与预测比对 → 记账 / 修正
```

**关键点：HCA 层不需要 indexer。** 所以“2 层 lookahead”拿到的不只是 2 倍时间，而是“**1 层纯窗口 + 1 层可用窗口**”，而且这个窗口**不占用任何选择计算**。

<div align="center">

$$
\underbrace{t_\ell^{\text{CSA}}}_{\text{发 IO}} + \underbrace{t_\ell^{\text{HCA}}}_{\text{纯窗口}} \approx 1.2\text{ ms}
$$

</div>

顺带说，这也解释了为什么 IndexerStage、HiSparse 都强调“**跨层共享 selection 的模型**”——CSA/HCA 交替本身就是一种跨层共享结构。

## 2.2 三种 lookahead 实现的精度/成本权衡

**这是最需要做实验的一节**，因为 $\alpha$（预测覆盖率）直接决定整套方案的成本。

| 方案 | 做法 | 额外计算 | 预期 $\alpha$ | 备注 |
|---|---|---|---|---|
| **A. 选择复用** | 直接用 layer $i$ 的 top-k 当 layer $i+2$ 的预测 | 0 | 中（层间 attention pattern 有相关但会漂移） | 最便宜，先跑通 |
| **B. 轻量预测器** | 用 $h_i$（或 $q^I_i$ 的低秩 latent $c^Q_t$）线性/小 MLP 预测 $q^I_{i+2}$，再与 Indexer-K 点积 | 一次小 GEMM | 较高 | FlashMemory-LSA 的 “Neural Memory Indexer” 走的就是解耦训练这条路 |
| **C. 并集保守** | 预测 $\cup$ 上一轮实际结果 | 0 | 接近 100% | 一定对，但 over-fetch 高 |

**为什么 B 可行**：indexer 的 query 是低秩投影出来的，$c^Q_t \in \mathbb{R}^{d_c}$（$d_c \ll d$）。残差流 $h_i \to h_{i+2}$ 变化平缓，所以 $h_i \mapsto c^Q_{i+2}$ 是个**小得可以离线训、在线几乎免费**的映射。而且**Indexer-K 是 query 无关的**（只依赖历史），所以预测成本只在 query 侧，没有额外的大规模扫。

**成本公式**（决定 over-fetch 值不值）：

$$
\eta=\alpha\cdot\frac{k}{k+o},\qquad \text{带宽成本}= (1+\tfrac{o}{k})\cdot\frac{B}{B_{\text{ssd}}}
$$

$\alpha{=}0.9, o/k{=}0.1 \Rightarrow \eta\approx 82\%$。**这 18% 是“预测税”，必须在容量规划里显式扣掉。**

## 2.3 图内的精确插入点

```
forward(layer i):
    h = ...                                    # 残差流
    c_q = W_DQ @ h                             # 低秩 query latent
    q_I = W_IUQ @ c_q                          # indexer query  ← 只需这一步就能发 hint
    s   = q_I @ K_I.T                          # O(L/m) 扫描（HBM 内）
    ids = topk(s, k)                           # 精确选择
    emit_hint(layer=i+2, blocks=ids, conf=..)  # ← 控制面：入 deadline queue
    # ---- 下面是 payload 消费 ----
    wait_for_layer_load(i)                     # 通常应立即返回
    o = sparse_attention(q, gather(KV, ids))   # tile 级流水
```

**三个工程细节：**

1. **`emit_hint` 要在 `wait_for_layer_load(i)` 之前**，否则窗口被自己吃掉。
2. **`wait_for_layer_load` 必须 tile 级可重入**：不要整层等，让 attention 从 t=0 开始，只等第一个 tile。
3. **hint 通道要 non-blocking**：写到 GPU 侧的 ring buffer（`cudaHostAlloc` pinned + `cudaStreamWriteValue32`），CPU 侧轮询或 `cuStreamWaitValue32`，**不要 `cudaMemcpy` + `cudaStreamSynchronize`**。

## 2.4 miss 的三级 fallback（必须显式设计）

| 级别 | 触发 | 动作 | 代价 |
|---|---|---|---|
| **L0 重试** | IO 还在飞 | `cuStreamWaitValue32` 等到，但只在 tile 粒度上等 | 只拖长尾 |
| **L1 降级** | 超 deadline 仍未到 | 用**已落地的子集**算 attention，缺的块贡献置零 | 极轻微质量损失（probe 影响 <1% 通常） |
| **L2 重算** | 缺的块在盘上也没有 | 从上游层重算该 block | 最贵，必须打点告警 |

**L1 是这套设计的“安全阀”**，它把“预测不准”从**性能故障**降级成**质量噪声**。没有 L1 的实现在生产环境必崩。

## 2.5 三个必须尊重的硬约束

| 约束 | 来源 | 设计后果 |
|---|---|---|
| **block 对齐** | V4 论文 §3.5.1：block 内 token 数必须是 $\mathrm{lcm}(m,m')=128$ 的倍数，且要 pad 到 cache line | 天然满足 SSD 128 KB IO 粒度 ✅ |
| **写入不可变** | KV 块 write-once & immutable | 布局**创建时就定死**（session 连续 + layer-major），永不迁移（FlatCake 的教训） |
| **PCIe 争用** | EP all-to-all / PD 传输 / GDS 共享 root complex | prefetch 必须 **pause-gated + chunked**，不能长突发（XPool 的 PCIe Manager） |

---

# 3 · 多级 Cache 管理：从“命中率”到“deadline miss”

## 3.1 block 生命周期状态机

```
  CREATED ──► HOT(HBM) ──evict──► WARM(DRAM) ──evict──► COLD(SSD) ──evict──► DEAD
     │           ▲                    │  ▲                  │
     │           └────prefetch/hit────┘  └──promote─────────┘
     │
     └──(session 完成信号)──► 直接标 DEAD，跳过所有副本
```

关键设计决策：

- **exclusive 而非 inclusive**：SSD 不留 HBM/DRAM 冗余副本。收益是容量 $C \to C+G$ 线性扩展（XPool 的 GPU-as-Capacity 思路），代价是淘汰后要重算。
- **晋升（promote）只在“本 session 还会复用”时做**：SARIA 的写后提升，用会话内时间局部性换 SSD 读。

## 3.2 命中率建模：先算 reuse distance，别上来就调参数

$$
h(S)=\Pr\big[\text{reuse distance}<S\big]
$$

实践中要画的是**每层的 reuse-distance CDF**，因为三种状态形状完全不同：

| 形态 | reuse-distance 分布 | 正确策略 | 失效信号 |
|---|---|---|---|
| session 内累积 | 短期（$\sim$1 个 step 到 1 个 turn） | LRU + 大 HBM 窗口 | session 完成 |
| 跨 session 共享前缀 | 长尾重（power law） | 频次/成本感知 | TTL |
| 一次性（one-shot） | $\infty$ | **直接不写盘** | — |

> 《The Storage View of KV Cache》的实测结论很实用：**只需 `workload_id` / `session_id` / `session_completion` 三个通用信号**，就能多留 22% session 内命中、减少 40% 无效状态，比做应用特化划算得多。

**别忘 LRU cliff**：容量跨过工作集边界时命中率断崖。容量规划要看 **P99 前缀长度**，不是均值。

## 3.3 淘汰：把经典缓存理论搬过来，但加上“时间”

因为这个变体是**预测驱动**的，最优离线策略从 Belady 变成“**近似 Belady**”——你手上有一个带噪声的未来访问序列。所以：

$$
\text{score}(b)=\frac{P_{\text{reuse}}(b)\cdot C_{\text{recompute}}(b)\cdot \mathbb{1}[\text{deadline 可满足}]}{\text{size}(b)}
$$

与经典 GDSF 的唯一区别是那个 **deadline 可满足指示器**：一个注定赶不上 deadline 的块，价值为零。

## 3.4 准入：先算清楚寿命账

写入预算的算术很残酷：

$$
\text{日写入上限} = \text{capacity}\times \text{DWPD}
$$

30.72 TB、DWPD=1 的盘 → **30 TB/天**。一个 1M token 请求 = 3.7 GB KV。**如果每次 prefill 都落盘：8100 次/天就把盘写废。** 日请求量上万的服务，一天烧一块盘。

所以准入必须是**利润率判断**：

$$
\text{admit} \iff P_{\text{reuse}}\cdot C_{\text{recompute}} > \frac{b}{\text{budget}} + C_{\text{read}}\cdot P_{\text{reuse}}
$$

三种已验证的收紧手段：

| 手段 | 效果 | 出处 |
|---|---|---|
| 按 **attention 类型**加权（full-attention 优先于压缩 KV） | 寿命 **×7.3**，命中率几乎不掉 | Gandalf |
| 用 eviction/reuse 历史做**选择性持久化** | 写入 **−57~59%** | SARIA |
| **无损压缩**当扩容（BF16 高位 3-bit） | 0.71× 体积，等效 tier 大 1.4× | LoomKV |

> Gandalf 的洞察特别值得记：**不同 attention 类型的 KV 可能有完全相同的访问历史，但未来用途完全不同**。纯靠访问模式做准入会误杀。这是“结构信息 > 历史统计”的一个漂亮例子。

## 3.5 闭环控制器：把 stall 当 SLO 来管

这是“predictive hierarchy”相比传统缓存**必须新增**的组件：

```
每 N 个 step 观测：
    stall_ratio   = 被 wait_for_layer_load 实际阻塞的时间 / T_step
    alpha         = 预测命中块数 / 实际命中块数
    evict_hot     = 因容量压力被误逐出的热块率

控制量（PI 或 AIMD）：
    S   (HBM 热窗口预算)     ← stall_ratio 高则加
    d   (lookahead 深度)     ← stall_ratio 高且 IO 队列未满则加
    dir (淘汰方向)           ← evict_hot 高则更偏向 LRU
    thr (写回门限)           ← DWPD 消耗过快则加

目标：stall_ratio ≤ 5%，同时 IO 队列利用率 ≥ 70%
```

**做不做控制器，是“demo”和“生产”的分界线。** 静态参数在 trace 切换（chat → agent → coding）时立刻失效。

## 3.6 一致性/正确性

- **exact 是底线**：offload 只改“放在哪”，不改“算什么”。HiSparse 明确把这点作为卖点（no-IO oracle 逐 token 一致）。
- 唯一允许的偏差是 §2.4 的 **L1 降级**，且必须可开关、可度量。
- **要按 layer 类型分别守恒**：V4 异构 KV（CSA/HCA/SWA/indexer）有不同 block 尺寸和更新规则，**不能共用一套 block 表**。

---

# 4 · 3FS / Mooncake / HiSparse：各自拥有哪一层

关键不是比较优劣，而是**画出边界，找出缺口**。

| 系统 | 拥有资源 | 解决的问题 | **不解决** |
|---|---|---|---|
| **HiSparse** | HBM ↔ Host DRAM（**同一节点**） | 活跃工作集超 HBM：把整个 KV 放 host，GPU 只留固定 LRU，fused kernel 内完成 hit/LRU/H2D | **跨节点**、**容量超 DRAM**、**预测**（它是 reactive，靠 miss 才发现） |
| **3FS** | 集群级 NVMe 池 | **共享命名空间 + 聚合带宽**：让任意节点读到任意前缀，是 cache-aware routing 的前提 | **单客户端带宽仍受 NIC 限**；不决定热块放哪；不是缓存层 |
| **Mooncake** | GPU / DRAM / SSD 全局池 + 调度 | **把缓存上升为调度问题**：前缀感知路由、PD 分离、layer-wise pipelined 传输 | **不感知模型内部稀疏结构**；它看到的是 request/prefix，看不到 top-k |
| **LMCache** | GPU/DRAM/disk/remote | **接入层标准化**（vLLM connector 参考实现） | 策略偏 LRU，预测能力弱 |
| **FlatCake** | DRAM + SSD（flat） | **布局**：创建即定介质、session 连续、layer-major、GDS 合并读 | 同上，不含模型语义 |
| **IndexerStage / LeanSparse / XM-Sparse** | 存储 tier + scale-up pool | **address plane 外置**、流式 prefill、coarse-to-fine 索引 | 重心在 indexer，不在 payload prefetch |

**缺口非常清楚：**

<div align="center">

| 层次 | 谁做了 | 状态 |
|---|---|---|
| 容量分层的**介质管理** | HiSparse / 3FS / FlatCake / LMCache | ✅ 成熟 |
| 跨节点**共享 + 路由** | 3FS / Mooncake | ✅ 成熟 |
| **稀疏结构的 address/payload 拆分** | HiSparse / IndexerStage | 🟡 部分 |
| **模型驱动的未来访问预测** | 基本空白（只有 FlashMemory-LSA 这类探索） | ❌ **你的切入点** |
| **预测驱动的 deadline 调度** | TripleKV 做了“何时复用”（秒级窗口），没做“层内”（毫秒级） | 🟡 部分 |

</div>

**这就是为什么你的方向成立**：所有人都在做“**模型要什么，我从某层取什么**”（reactive），只有极少数在试“**模型告诉我将要什么**”（predictive）。而 V4 的 Indexer 结构让这件事第一次变得廉價——因为**选择本来就算出来了，只是被丢掉了**。

> 一句话总结这个 gap：**现有系统的控制面接口是“request + prefix”，你需要的是“layer + step + block + deadline”。** 差了一个数量级的时空分辨率。

---

# 5 · 集成到 vLLM / SGLang

## 5.1 现有抽象的缺口

| 框架 | 现有抽象 | 缺口 |
|---|---|---|
| **vLLM V1** | `KVConnectorBase`（scheduler 侧 `get_num_new_matched_tokens` + worker 侧 `start_load_kv`/`wait_for_layer_load`/`save_kv_layer`）；`MultiConnector` 可组合 P/D 与 offload | connector **不接触模型 forward**，拿不到 indexer 的选择 → 需要新增 hint 通道 |
| **SGLang** | `HiCache`（HBM/host/disk 三层）、`HiSparse`（已 upstream，host tier + fused resolve）、`RadixCache` | `HiCache` 的 read/write 偏**整块/同步**，缺 layer-level async + deadline 语义 |

**共同缺口：没有“模型 → 存储系统”的 hint 接口。** 这是必须新增的一等抽象。

## 5.2 需要新增的三个组件

| 组件 | 位置 | 职责 | 同步性 |
|---|---|---|---|
| **`KVHintProducer`** | 模型 forward 内（attention backend） | 把 indexer top-k 打包成 hint，写入 GPU ring buffer | 完全 async，写 32 bit 即可 |
| **`PrefetchScheduler`** | CPU 线程（每 DP rank 一个） | 收 hint → 查 BlockTable → 生成 IO 描述符 → 按 EDF 排入 deadline queue → 下发 GDS | 异步，绝不阻塞推理线程 |
| **`TieredBlockPool`** | 替代/包装 `KVCacheManager` | 统一逻辑地址、三层映射、淘汰/准入、控制器 | 与调度器同步（元数据操作） |

## 5.3 代码骨架

```python
from typing import NamedTuple
import torch

class KVHint(NamedTuple):
    req_id:      int
    layer_id:    int          # 目标层（= 当前层 + d）
    step_id:     int
    block_ids:   torch.Tensor # int32, 虚拟块地址
    confidence:  torch.Tensor # float16, per-block 置信度 → over-fetch 决策
    deadline_ns: int
    priority:    int          # 0=热 session, 1=普通, 2=可丢弃

# ---------- 1) 模型侧：唯一需要改模型代码的地方 ----------
def emit_hint(self, hint: KVHint):
    slot = self.ring_head % self.ring_size
    self.ring[slot].copy_(pack(hint))       # 写 GPU 侧 ring（或 pinned host）
    self.ring_head += 1
    self.stream.write_value32(self.head_dev_ptr, self.ring_head)  # 不 sync！
```

```python
# ---------- 2) vLLM：connector + 一个 attention backend hook ----------
class PredictiveSSDConnector(KVConnectorBase):
    def get_num_new_matched_tokens(self, req, num_computed):
        # 纯元数据查询，O(1)，绝不碰 IO
        return self.pool.ssd_prefix_match(req.block_hashes)

    def build_connector_meta(self, sched_out):
        return Meta(load_map=self.pool.plan_initial_load(sched_out))

    def start_load_kv(self, ctx):
        # 只发"前缀回放"的 IO；per-step prefetch 走 hint 通道
        self.pool.submit(ctx.load_map, prio=1)

    def wait_for_layer_load(self, layer_idx):
        # 必须支持 tile 级：只等第一个 tile 的 event
        self.pool.wait_layer(layer_idx, granularity="tile")

    def save_kv_layer(self, layer_idx, kv, meta):
        if self.pool.admit(kv):            # 过 ROI + DWPD 门限
            self.pool.write_coalesced(layer_idx, kv)   # session 连续 + layer-major

# 模型侧 hook（vLLM 的 attention backend 里加一次回调即可）
def forward(self, q, kv_cache, layer_id, ...):
    ids = self.indexer_topk(q, layer_id)
    self.hint_emitter.emit(KVHint(layer_id + self.d, ids, ...))   # ← 提前 d 层
    return self.sparse_attn(q, kv_cache.gather(ids))
```

```python
# ---------- 3) PrefetchScheduler 的主循环（CPU，独立线程）----------
def scheduler_loop(self):
    while True:
        hints = self.drain_ring()                        # 非阻塞
        for h in hints:
            miss = self.pool.lookup_miss(h.block_ids)     # BlockTable 位图
            if miss.numel() == 0:
                self.stats.alpha_hit += h.block_ids.numel(); continue
            if self.ctrl.over_fetch(h.confidence, miss).numel() == 0:
                continue                                  # 置信度太低，放弃
            descs = self.pool.make_io_descs(miss)         # 合并成 ≥128KB 的连续 IO
            self.edf_queue.push(descs, h.deadline_ns)     # 最早 deadline 优先
        self.dispatch(self.edf_queue.pop_ready(), stream=self.io_stream,
                      qd_target=self.ctrl.qd_target)      # 维持 QD≈32
```

## 5.4 SGLang 侧

SGLang 的路更短，因为 `HiSparse` 已在 upstream 提供了 **host tier + fused resolve kernel**。你只需要：

1. 在 `HiSparse` 的 resolve 路径**前面**插一个 `PrefetchScheduler`（把原来的 “miss → 现取” 改成 “hint → 预取”）
2. 把 `HiCache` 的 disk backend 换成你的布局（session 连续 + layer-major + GDS）
3. 加 `deadline` 字段到 block 元数据

**建议路径：先在 SGLang 上做（有 HiSparse 兜底、改得少），再把 connector 移植回 vLLM。**

## 5.5 落地顺序与验证

| 阶段 | 内容 | 验证指标 | 周期 |
|---|---|---|---|
| 0 | **离线测 $\alpha$**：真实 trace 上统计“提前 $d$ 层的选择覆盖率” | $\alpha(d)$ 曲线 | 1 周，**必做，决定后面一切** |
| 1 | host DRAM tier + fused resolve（照 HiSparse） | 与全 HBM 逐 token 一致 | 3–4 周 |
| 2 | SSD tier，**只做前缀回放**（V4 §3.5.2 那套） | TTFT、$h^{L3}$、写放大 | 3 周 |
| 3 | hint 通道 + per-step prefetch（$d{=}2$） | **stall_ratio**、$\eta$、P99 TTFT | 4–6 周 |
| 4 | 闭环控制器 + EDF 调度 | 跨 trace 稳定性 | 3 周 |

**A/B 必须做的那一组实验**：把 hint 关掉（退化回 reactive），在**同一 trace、同一命中率**下对比。如果性能提升主要来自“offload 本身”而非“预测”，说明预测还没赚到钱——**这个对照组少了很多论文都缺**。

**必测指标清单**：`stall_ratio`、`α`、`over-fetch`、`miss bytes/step`、分 tier 命中率、DWPD 消耗率、PCIe 与 NIC 交叉干扰（关 prefetch 看 EP 延迟变化）。

---

# 收尾：三个我认为最值得写进论文的判断

1. **可 offload 的 payload 只占全部内存流量的 2–4%**（其余是 indexer 扫描和 HCA）。这不是缺陷，是**这个方向能成立的根据**——因为它把 SSD 压力与上下文长度解耦了；但它也划定了收益上限，别把 KPI 押在“省 HBM 容量”上，要押在**“维持低 stall 的同时提升并发”**上。

2. **lookahead 深度是延迟问题，不是带宽问题**。$d \ge t_{\text{lat}}/t_\ell$ 解出来是 2，配 QD≈32 的 IO 环；做到 20 层收益为零，只增加 HBM 预取 buffer 压力。

3. **V4 的 CSA/HCA 交替结构让“2 层 lookahead”几乎是免费的**：HCA 层没有 indexer，等于白送一层纯 prefetch 窗口。**这是模型结构和存储系统之间真实存在的 co-design 红利，而不是类比。** 你如果要在 V4 上做，这一点是最好的立论起点。

> 再次声明事实边界：V4 报告（`arXiv:2606.19348`）§3.5.2 写的是 on-disk **前缀回放**，没有 per-step SSD prefetch，也没有 indexer lookahead；第 2 节的机制是我按结构推演的，$\alpha$ 的具体值必须你在目标模型上实测。三平面流量估算基于 $m{=}4$、$c_I{=}128$、FP4 indexer、top-k=512、混合精度 1.125 B/dim 等假设，HCA 侧对条目维度敏感，需要复核。
