# LLM常见稀疏注意力方法

## 🧑‍💻 User

llm中，常见稀疏注意力有哪些

---
## 😀 默认助手 (7)

# LLM 中的稀疏注意力（Sparse Attention）

## 一、总览：为什么需要它

标准自注意力对长度 $n$ 是 $O(n^2 d)$ 的时间与 $O(n^2)$ 的显存（注意力矩阵），长上下文时成为瓶颈。稀疏注意力的核心思想：**让注意力权重矩阵 $A$ 只在少数位置非零**，即 $A_{ij}\neq 0$ 仅当 $(i,j)\in \mathcal{S}$，把成本降到 $O(n\cdot k\cdot d)$（$k$ 为每个 query 保留的 key 数）。

一个常被忽略的区分维度是**稀疏发生在哪个阶段**：

| 阶段 | 目标 | 代表方法 |
|---|---|---|
| 训练/预填充（prefill） | 降低 $O(n^2)$ 计算 | Sliding Window、BigBird、NSA、MoBA、MInference |
| 解码（decode）KV cache | 降低显存与带宽 | H2O、StreamingLLM、SnapKV、Quest、DSA |

---

## 二、四大类方法

### 1. 固定（静态）稀疏模式

模式与内容无关，只由位置决定，**对 kernel 友好**（可用 block 掩码高效实现）。

| 方法 | 结构 | 复杂度 | 备注 |
|---|---|---|---|
| **Local / Sliding Window** | $\lvert i-j\rvert\le w$ | $O(nwd)$ | Mistral 7B、Longformer 基础；实现最简单，但无长程信息 |
| **Strided / Dilated** | $j=i\pm k\cdot s$ | $O(n\sqrt{n})$ | Sparse Transformer (Child et al., 2019) 的 factorized attention |
| **Block-sparse** | 序列切块，只保留若干块对 | $O(n^2/B)$ | 块粒度（64/128）是 GPU 上高效的前提 |
| **Global + Local** | 窗口 + 少数全局 token 全连接 | $O(n(w+g)d)$ | Longformer：`[CLS]` 等做 global |
| **Global + Local + Random** | 上述再加随机边 | $O(n\sqrt{n})$ | **BigBird**：理论可证为 universal approximator / Turing complete |
| **2D / Axial（视觉）** | 行、列分别局部 | — | Image Transformer、轴向注意力 |

**优点**：训练与推理都快，kernel 成熟。**缺点**：模式是猜的，长程依赖（如"大海捞针"检索）容易失效。

### 2. 可学习 / 动态稀疏模式

模式由数据决定，通常需要额外开销（排序、聚类、哈希）或不可导的近似。

- **Reformer（LSH attention）**：用随机投影把 Q、K 哈希到桶里，只在同桶内算注意力，$O(n\log n)$。问题：需要按桶重排、桶大小不均、实现复杂。
- **Routing Transformer**：对 Q、K 做 k-means 聚类，簇内全连接。
- **Adaptive Span**：每个 head 学习自己的窗口长度（可微的 span 分布）。
- **Learned block-sparse**：用一个轻量打分器预测哪些块需要计算（如 SBM-Transformer、各种 block-selection 变体）。

这类方法在 LLM 大规模训练里**落地较少**，主要因为非规则访存难以在 GPU 上真正提速。

### 3. 内容相关稀疏（KV cache 压缩 / 长上下文推理）

现代 LLM 推理的主流方向：**按 query 或按累计重要性挑选 KV**。

- **StreamingLLM**：保留最初的几个 "attention sink" token + 最近窗口，可无限流式生成。
- **H2O**：按累计注意力分数保留 top-$k$ 的 "heavy hitters" KV。
- **SnapKV / PyramidKV / Ada-KV**：在 prefill 末尾用"观察窗口"的注意力给 KV 打分，做层级化预算分配后裁剪。
- **Quest**：把 KV 分页，每页维护 query-aware 的元数据（min/max key），推理时按上界选页。
- **InfLLM**：每块选代表性 token 做块级检索。
- **DSA（DeepSeek Sparse Attention，V3.2-Exp）**：用一个极轻量的 **lightning indexer** 对每个 query 选出 top-$k$ token，再在选中集合上做精确注意力，复杂度 $O(Lk)$，且可端到端训练。

### 4. 面向长上下文训练的块级稀疏（当前最前沿）

把稀疏做成**可训练、block 粒度、GPU 友好**的模块：

- **NSA（Native Sparse Attention，DeepSeek）**：三条分支并行——① 压缩的粗粒度 token；② 按 query 选的 block；③ 滑动窗口；再通过可学习 gate 融合。关键是**端到端可训练**且硬件对齐。
- **MoBA（Mixture of Block Attention，Moonshot）**：借用 MoE 思路，把 KV 分块，用门控网络为每个 query 路由 top-$k$ 块，$O(n\cdot k)$，可与 FlashAttention 结合。
- **MInference**：针对**长上下文 prefill**，离线搜索每个 head 的最优稀疏模式（A 形、垂直斜线、块稀疏），推理时套用；只加速 prefill。
- **FlexPrefill / SpargeAttention / SeerAttention**：动态估计注意力稀疏度并生成掩码。

---

## 三、容易混淆的"近亲"（严格说不是稀疏）

常被一起归类为"高效注意力"，但机制不同，建议分开理解：

- **低秩**：Linformer（$A\approx$ 低秩投影）、Nyströmformer（landmark 近似）。
- **核方法**：Performer（random features）、Linear Attention（$\phi(Q)(\phi(K)^TV)$）。
- **状态空间 / 线性递归**：Mamba、RWKV、GLA、DeltaNet —— 严格说是"非注意力"，常与稀疏注意力做**混合架构**（Jamba、Zamba、Samba）。
- **FlashAttention**：本身**不稀疏**，只是 IO-aware 的精确计算；但它是所有 block-sparse 实现的基础设施（配合 mask 即可做稀疏）。

---

## 四、工程落地的关键约束

1. **非结构化稀疏在 GPU 上几乎不提速**。必须做成 block（典型 64/128）粒度，否则访存不合并、warp 利用率低。这是 Reformer 类方法难以普及的根本原因。
2. **训练时稀疏 ≠ 推理时省显存**。窗口注意力能省计算，但如果不配合 KV 淘汰/CUDA 图定制，decode 阶段未必更快。
3. **精度陷阱**：local/window 类方法在**检索型任务**（needle-in-a-haystack、多跳 QA）上掉点明显；BigBird/NSA 这类"全局+局部"组合更稳。
4. **需要与 kernel 协同设计**。NSA、MoBA、DSA 的共同点：算法与 Triton/CUDA kernel 一起设计，否则理论复杂度优势兑现不了。

---

## 五、选型速查

| 场景 | 首选 |
|---|---|
| 追求简单、训练成本可控 | Sliding Window（+ 少量 global token） |
| 需要长程依赖且有理论保证 | BigBird 式 global+local+random |
| 长上下文**训练**（从零/继续预训练） | NSA、MoBA（block 粒度、可训练、kernel 友好） |
| 长上下文**推理加速**（已有模型） | MInference / SpargeAttention（prefill）+ H2O / SnapKV / Quest（decode） |
| 无限流式生成 | StreamingLLM（attention sink + 窗口） |
| 极限降本、愿意改架构 | 混合架构（attention + SSM/线性注意力） |

**一句话总结**：学术上稀疏注意力分"固定模式 / 可学习模式 / 内容相关 / 低秩核方法"四支；工业界真正跑通的是**block 粒度的固定或半动态稀疏**（window、BigBird、NSA、MoBA、DSA），以及**推理期的 KV 选择**（H2O、SnapKV、Quest、StreamingLLM）；而所有方案能否提速，最终取决于是否与 GPU kernel 对齐。

---
## 🧑‍💻 User

能否介绍下deepseek的csa、hca

---
## 😀 默认助手 (7)

# DeepSeek 的 CSA 与 HCA

这两个缩写来自 **DeepSeek-V4** 的注意力架构（技术报告：*DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*, arXiv:2606.19348，2026-04），全称是：

- **CSA = Compressed Sparse Attention（压缩稀疏注意力）**
- **HCA = Heavily Compressed Attention（重度压缩注意力）**

它们是**层间交替（interleaved）的混合注意力**：一部分层用 CSA，一部分层用 HCA，共同支撑 100 万 token 上下文。一句话概括两者分工：

> **CSA 负责按稀疏注意力检索“细粒度”信息，HCA 负责以密集注意力覆盖“粗粒度全局信息”，两者交替使用。**

---

## 一、从上一代 DSA 到 V4

V4 沿用了前代 **DSA（DeepSeek Sparse Attention，V3.2-Exp）** 中的 lightning indexer 和 top-$k$ 选择，但在其之前增加了一层**序列维压缩**：

| 版本 | KV 粒度 | 稀疏方式 |
|---|---|---|
| V3.2 (DSA) | token 级，KV 全量存 | indexer 选 top-$k$ token |
| **V4-CSA** | 每 $m=4$ 个 token 压成 1 条 | indexer 选 top-$k$ **压缩块** |
| **V4-HCA** | 每 $m'=128$ 个 token 压成 1 条 | **不稀疏**，全量 dense |

因此，CSA 可以理解为先用压缩减少 KV 条目数量，再用 DSA 选择 top-$k$ 压缩块；HCA 则是把压缩率提高到极致后，让 dense 注意力承担全局覆盖。

---

## 二、CSA：压缩与稀疏

### 1）压缩 KV：每 $m$ 个 token 融合成一条

记输入隐状态 $H\in\mathbb{R}^{n\times d}$。CSA 先做两组投影，得到**双路** KV 和压缩权重：

$$C^{a}=HW^{aKV},\quad C^{b}=HW^{bKV},\qquad Z^{a}=HW^{aZ},\quad Z^{b}=HW^{bZ}$$

然后，对 $2m$ 个元素做 **row-wise softmax**（包含可学习位置偏置 $B^a,B^b$），再加权求和：

$$\big[S^a_{mi:m(i+1)-1};\,S^b_{m(i-1):mi-1}\big]=\operatorname{Softmax}_{\text{row}}\Big(\big[Z^a_{mi:m(i+1)-1}+B^a;\, Z^b_{m(i-1):mi-1}+B^b\big]\Big)$$

$$C^{\text{Comp}}_{i}=\sum_{j=mi}^{m(i+1)-1}S^a_j\odot C^a_j\;+\;\sum_{j=m(i-1)}^{mi-1}S^b_j\odot C^b_j$$

关键细节：**a 路取第 $i$ 块，b 路取第 $i-1$ 块**，两段区间相邻且有重叠，所以每条压缩条目实际融合了 $2m$ 个 token，但相邻条目共享一半内容——净效果仍是长度压缩到 $1/m$，同时避免“块边界信息被切断”。权重由数据驱动（学习出来的软池化），不是固定平均。

### 2）Lightning indexer：选 top-$k$ 压缩块

压缩后条目数仍是 $L/m$（1M 上下文仍有 25 万条），所以需要选择。indexer 是一个**极轻量的并行评分器**：

- indexer key 也用同样的压缩操作得到 $K^{\text{IComp}}$（维度 $c^I=128$，64 个 indexer head）；
- query 走**低秩**路径：$\mathbf{c}^Q_t=\mathbf{h}_t W^{DQ}$（$d_c$ 维），再上投影出多 head 的 indexer query；
- 打分：

$$I_{t,s}=\sum_{h=1}^{n^I_h} w^I_{t,h}\cdot\operatorname{ReLU}\big(\mathbf{q}^I_{t,h}\cdot K^{\text{IComp}}_s\big),\qquad \mathbf{w}^I_t=\mathbf{h}_t W^{w}$$

- 取 top-$k$：

$$\mathcal{C}^{\text{SprsComp}}_t=\Big\{C^{\text{Comp}}_s \;\Big|\; I_{t,s}\in\operatorname{Top\text{-}k}(I_{t,:})\Big\}$$

$k$ 在 V4-Pro 中为 1024，V4-Flash 为 512。注意：indexer 打分在 **FP4** 下计算，是让 1M 上下文可用的关键工程点。

### 3）Core attention：共享 KV 的 MQA

选中 $k$ 个压缩条目后，每个条目**同时充当 K 和 V**（MQA），query 从同一个压缩 latent 上投影：

$$\mathbf{o}_{t,i}=\operatorname{CoreAttn}\big(\text{query}=\mathbf{q}_{t,i},\ \text{key}=\mathcal{C}^{\text{SprsComp}}_t,\ \text{value}=\mathcal{C}^{\text{SprsComp}}_t\big)$$

这里有一个不太常规的设计：**head 维度 $c=512$，query head 数 $n_h=128$，但只有 1 个 KV head**。把“头数”和“KV 维度”解耦，KV cache 就不会随头数膨胀。

### 4）分组输出投影（Grouped Output Projection）

因为 $c\cdot n_h$ 很大（Pro：$512\times128$），直接投影回 $d$ 太慢。于是先把 $n_h$ 个输出分成 $g=16$ 组，每组投到 $d_g=1024$ 的中间维，再合并投到 $d$。这只是一次纯工程上的降本。

---

## 三、HCA：压缩率极高的 dense 注意力

HCA 的压缩机制与 CSA 相同，只是更激进：

| | CSA | HCA |
|---|---|---|
| 压缩率 | $m=4$ | $m'=128$ |
| 路数 | 双路（a/b 重叠） | **单路，无重叠** |
| 压缩后条目数（1M ctx） | ~250K | **~7.8K** |
| 是否稀疏 | top-$k$ 选块 | **不稀疏，全看** |
| 每 token 开销 | $O(k\cdot c)$ + indexer 打分 | $O\big((L/m')\cdot c\big)$ |

压缩公式退化为：

$$S_{m'i:m'(i+1)-1}=\operatorname{Softmax}_{\text{row}}\big(Z_{m'i:m'(i+1)-1}+B\big),\qquad C^{\text{Comp}}_{i}=\sum_{j=m'i}^{m'(i+1)-1}S_j\odot C_j$$

**为什么 HCA 不选 top-$k$？** 因为 128 倍压缩后条目已经足够少（7.8K），dense 计算的绝对开销可以接受；而“全看”保证了**全局覆盖不依赖 indexer 选对**——这正是 CSA 的风险所在。代价是分辨率很粗（一个条目代表 128 个 token），因此不能单独使用。

---

## 四、两者如何组合

| | DeepSeek-V4-Flash（43 层，$d$=4096） | DeepSeek-V4-Pro（61 层，$d$=7168） |
|---|---|---|
| 前 2 层 | **纯滑动窗口** | **HCA** |
| 之后 | CSA / HCA **交错** | CSA / HCA **交错** |
| CSA 的 $k$ | 512 | 1024 |
| $n^I_h$ / $c^I$ | 64 / 128 | 64 / 128 |
| HCA 的 $m'$ | 128 | 128 |
| $n_h$ / $c$ / $d_c$ | 64 / 512 / 1024 | 128 / 512 / 1536 |
| 输出分组 $g$ / $d_g$ | 8 / 1024 | 16 / 1024 |
| SWA 窗口 $n_{\text{win}}$ | 128 | 128 |

设计逻辑很清楚：**层间交替**让每个 token 在不同层分别获得两种视角：细粒度检索（CSA）和粗粒度的全局覆盖（HCA）。前几层的特殊处理（Flash 用纯窗口、Pro 用 HCA），则用于避免早期表示在尚未建立全局表征时就被压缩损失。

> 对比 NSA（DeepSeek 2025）：NSA 把「压缩、选块、局部窗口」做成**同一个层内的三条并行分支 + 门控融合**；V4 则把类似思想拆分到**不同层**，每层只有一种注意力算子。后者硬件实现更简单：每层只需一种 kernel，无需在一个 kernel 里融合异构分支。

---

## 五、共同的两项附加设计

<details>
<summary><b>点击展开：滑动窗口分支 / Attention Sink / 归一化 / 部分 RoPE</b></summary>

1. **额外滑动窗口分支（$n_{\text{win}}=128$）**：由于压缩块是因果的，query 只能看**之前的**压缩块，它**看不到自己所在块内的其他 token**；而近期 token 对语言建模最关键。因此每层额外保留 128 个**未压缩** KV，与压缩条目拼在一起参与 core attention。

2. **Attention Sink**：每个 head 一个可学习 sink logit $z'_h$ 加到 softmax 分母：

$$s_{h,i,j}=\frac{\exp(z_{h,i,j})}{\sum_k \exp(z_{h,i,k})+\exp(z'_h)}$$

   允许总注意力质量 $<1$（甚至接近 0），缓解“必须关注点什么”的强制归一化问题。

3. **Q/KV per-head RMSNorm**：core attention 之前对 query 和压缩 KV 做 RMSNorm，直接抑制 attention logit 爆炸——所以 V4 不再需要 QK-Clip。

4. **部分 RoPE**：只对最后 64 维加 RoPE。因为 KV 同时充当 K 和 V，输出天然带**绝对**位置信息，所以在输出上再施加位置 $-i$ 的 RoPE，使输出携带**相对**位置。

5. **KV cache 的异构精度**：RoPE 维用 BF16，其余维用 FP8（体积几乎减半）；indexer 的 QK 路径用 FP4。合计下来，KV cache 约为 BF16 GQA8 基线的 **~2%**（1M 上下文）。

</details>

<details>
<summary><b>点击展开：训练时怎么“引入”稀疏（Two-stage）</b></summary>

- 先用 **dense 注意力 warmup 1T token**（此时也还没开稀疏）；
- 序列长度从 4K → 16K → 64K → 1M 逐步扩；
- **到 64K 才引入稀疏**，并先用一个短阶段**单独 warmup lightning indexer**，之后大部分训练都在稀疏模式下进行。
- 换句话说：稀疏不是从头训练的，而是“稠密打底 + 后期切换 + indexer 预热”，这是 DSA 系列一贯的做法。

</details>

---

## 六、效果（论文给出的数字）

| 指标（1M 上下文，对比 DeepSeek-V3.2） | V4-Pro | V4-Flash |
|---|---|---|
| 单 token 推理 FLOPs | **27%** | **10%** |
| KV cache 体积 | **10%** | **7%** |

对比常见基线（BF16 GQA8、head dim 128）时，V4 的 KV cache 在 1M 上下文下可降到约 **2%**。

---

## 七、代价与隐含风险

1. **压缩会损失信息**：$m=128$ 的 HCA 条目非常粗，细节几乎完全依赖 CSA 层与 128 token 的窗口。这也是必须交错而非单用的原因。
2. **indexer 可能选错**：CSA 的 top-$k$ 选择一旦漏掉关键块，该层就失效；HCA 层相当于“保险”，提供全局兜底。这种“鲁棒性靠架构混合获得”的设计值得借鉴。
3. **短文本收益有限**：即使 $k$ 已从 V3.2 调小，压缩、indexer 打分这些固定开销在几千 token 的场景下仍是纯成本。
4. **强工程耦合**：FP4 indexer、FP8+BF16 混合 KV、异构 KV cache、contextual parallelism、定制 kernel，缺一不可——算法与实现是一体设计的。

> 说明：以上内容基于该技术报告 HTML 版（arXiv:2606.19348v1）的 §2.1–2.4、§2.3（CSA/HCA 全部公式）与 §4.2.1（模型配置）等段落，我并未逐行读完全文（约 1400 行中读了核心的约 500 行）；权重细节请以官方开源实现 `DeepSeek-V4-Pro/inference` 为准。
