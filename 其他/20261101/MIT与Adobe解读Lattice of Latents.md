# MIT与Adobe解读Lattice of Latents

## 🧑‍💻 User

解读一下mit * adobe的 Lattice of latents

---
## 😀 默认助手 (7)

# Lattice of Latents（MIT CSAIL × Adobe）解读

**论文**：*Latent Lattice Language Models* (LLLM)，arXiv:2611.21608，2026-11
**作者**：Shivam Duggal（MIT CSAIL，Adobe 实习期间完成）、Zongze Wu、Richard Zhang、Eli Shechtman（Adobe）、William T. Freeman、Antonio Torralba（MIT CSAIL）

---

## 一句话概括

标准 LLM 每个 token 只有**一条**“活跃计算状态”沿深度流动（残差流）。这篇论文问：能不能给**每一层**再配一条**沿时间递归**的“水平”状态，让它持续存在、并始终影响这一层的计算？

答案是能，而且收益很大：**参数量固定**的 406M 模型，验证困惑度从 15.41 降到 14.40（相当于 1.5× 大、40 层的 Transformer），且推理 FLOPs 几乎不变（0.71 → 0.72 GFLOP/token）。

---

## 1. 动机：换一个“加算力”的轴

现有提升单 token 计算的路线，本质都是**在同一条残差流上多做运算**：

| 路线 | 代表 | 做法 | 代价 |
|---|---|---|---|
| 加深/循环 | Universal Transformer、looped LM | 深度方向多跑几遍 | 每层自带 KV cache 增长 |
| 连续隐空间推理 | Coconut、CODI、PonderLM-2 | 上一步的 $h_t^N$ 喂回下一步输入 | 隐思维当成额外 position → KV 变长 |
| 残差流增强 | Hyper-connections、mHC、attention/value residual | 把残差流加宽成多条、或重路由 | 只在**深度方向**加宽，层仍然没有“自己的状态” |

作者的说法是：这些都在增加 residual stream 要**算**的东西；而他们要增加的是**计算容量（computational capacity）**——模型同时维持多少个活跃计算状态。

**关键观察**：单个 $h_t^\ell$ 一身兼四职——通过 query 读记忆、通过 K/V 写记忆、通过 MLP 更新自己、顶层解码输出。记忆（KV cache）是只追加的、被动的，而所有主动计算都挤在这一条流上。这就是可以加东西的地方。

---

## 2. 核心图景：一个二维网格

把模型想成一个网格：

- **垂直轴（深度）**：$h_t^\ell$，每层把下方层的结果往上推，这就是原来的残差流；
- **水平轴（时间）**：新增 $r_t^\ell \in \mathbb{R}^{d_r}$，**每个 Lattice 层各有一条**，只在本层内沿时间递归。

$$h_t^{\ell-1}\ \longrightarrow\ h_t^{\ell}\quad(\text{vertical, through depth}), \qquad r_{t-1}^{\ell}\ \longrightarrow\ r_t^{\ell}\quad(\text{horizontal, through time})$$

论文把层分成三段 **E / L / D**（early / Lattice / late），只有中间的 **L 块**带水平潜变量（实验主配置为 `E1/L20/D1` 或 `E4/L16/D4`，$d_r=256$）。这样一来：

- 水平潜变量是**定长状态**，不增加 token 位置、不增加 KV cache 条目；
- 它的作用是**控制/引导（to condition）**垂直流的计算，而不是替代注意力做序列混合。

这两点区分，是它与所有 concurrent work 的分界线。

---

## 3. 机制 A：水平潜变量如何“起作用”（How they act）

所有作用都通过 **FiLM**（Feature-wise Linear Modulation）完成，读入 $\hat r_t^\ell=\mathrm{Norm}(r_t^\ell)$：

**① 调制注意力 Q/K/V（也因此调制 KV cache 的写入）**

$$q_t^\ell = \big(W_q^\ell \hat h\big)\odot\big(1+\gamma_q(\hat r_t^\ell)\big)+\beta_q(\hat r_t^\ell),\qquad \gamma=\tanh(W^\gamma \hat r),\ \beta=W^\beta \hat r$$

乘性增益 $1+\gamma\in(0,2)$ 有界，$\beta$ 是加性偏移；$q,k,v$ 各有独立、**零初始化**的 $W^\gamma,W^\beta$。因为被调制的 $k_t^\ell,v_t^\ell$ 会**写进该层的 KV cache**，所以这一条潜变量同时塑造了“记忆的写入”和“记忆的读取”。

**② 调制 SwiGLU MLP**：给 gate 和 up 的预激活各加一个零初始化偏移 $\beta_{gate}(\hat r),\beta_{up}(\hat r)$。

**③ （可选）调制解码**：仅在最顶层 Lattice 层的水平潜变量上，与最终垂直潜变量投影到共享读出空间再相加。只在垂直宽度被压到极窄（$d_{model}=256$）时启用。

> **重要的工程性质**：所有注入映射都零初始化 ⟹ **初始化时 LLLM 与同宽同深的普通 Transformer 完全等价**，水平潜变量只能靠训练“长出来”。这让从头预训练非常稳定。

---

## 4. 机制 B：水平潜变量如何被更新（How they are updated）

### 4.1 基础更新：仿射递归（可并行扫描）

为了让训练仍然是 token-parallel + teacher forcing，递归必须能写成**精确的仿射变换**（系数只依赖当前层输入，不依赖上一状态）：

$$\Delta_t^\ell=\mathrm{softplus}(W_\Delta n_t^\ell+b_\Delta),\quad g_t^\ell=\exp\!\big(-e^{a^\ell}\odot\Delta_t^\ell\big),\quad c_t^\ell=\mathrm{SiLU}(W_r n_t^\ell+b_r)$$
$$r_t^{\ell}=g_t^\ell\odot r_{t-1}^{\ell}+(1-g_t^\ell)\odot c_t^\ell,\qquad n_t^\ell=\mathrm{Norm}_{in}(h_t^{\ell-1})$$

形式上是 Mamba 式的门控线性递归（$r_0^\ell$ 是可学习初始状态，$a^\ell$ 是逐通道 log 衰减率），因此**训练时可以用 associative scan 一次扫完整个序列**。但角色完全不同（见第 6 节对比）。

### 4.2 三个增强

基础更新只会“积分历史”，对上一状态不做任何**非线性**变换，而且只能通过 $h_t^{\ell-1}$ 看到当前 token。于是加了三样：

| 增强 | 作用 | 是否保持并行扫描 |
|---|---|---|
| **input injection (`inj`)** | 把 token embedding $h_t^0$ 零初始化地直接注入 $\Delta_t^\ell$ 和 $c_t^\ell$，让每层潜变量不必依赖残差流“还记得原始 token” | ✅ 保持（系数仍只依赖当前步输入） |
| **vstream（深度读出流）** | 一条纯深度方向、底到顶的非线性流：$s_t^\ell=s_t^{\ell-1}+W_{s\uparrow}\mathrm{SiLU}(W_{s\downarrow}[\mathrm{Norm}(\hat r_t^\ell),\mathrm{Norm}(s_t^{\ell-1})])$，读出改为 $\tilde r_t^\ell=\hat r_t^\ell+\mathrm{Norm}(s_t^\ell)$。补上“同一步内跨层通信”，但**不加任何跨时间依赖** | ✅ 保持 |
| **Jacobi refiner（跨时间非线性反馈）** | 把**顶层**潜变量在 $t-1$ 的状态（经零初始化 SwiGLU）加到**底层**潜变量在 $t$ 的更新里，构成跨时间非线性闭环。它破坏单遍前向，于是用 Jacobi 迭代近似：跑 $J=3$ 遍（J3，≈2.6× FLOPs），每遍并行跨 token，反馈取上一遍的结果 | ❌ 不保持（训练需多遍） |

推理端的调节方式很巧妙：J3 训练的 checkpoint 在推理时**可以改成逐 token 顺序 rollout**，退化回基础 FLOPs（0.72 GFLOP/token），但代价是 PPL 从 14.03 掉到 14.73 —— 这个 gap 论文承认存在，并指出按 PonderLM-2 的做法“训练时随机化 Jacobi 步数”可以消掉。

---

## 5. 实验：数字怎么读

### 5.1 Transformer 骨干（20B FineWeb-Edu tokens，约 400M 参数）

| 模型 | 参数 | GFLOP/tok (train/infer) | FineWeb-Edu ↓ | Pile ↓ | LAMBADA(OAI) ↓ |
|---|---|---|---|---|---|
| Base-24L, $d$=1024 | 406.7M | 0.71 / 0.71 | 15.410 | 26.276 | 41.172 |
| LLLM (945, 256) | 406.5M | 0.72 / 0.72 | 14.545 | 25.031 | 38.835 |
| LLLM (908, 256) inj+vs | 405.6M | 0.72 / 0.72 | **14.400** | **24.100** | 38.513 |
| LLLM-410 J3 (945,256) | 406.9M | 1.85 / 1.85 | **14.026** | 24.107 | **37.531** |
| ↪ 同模型顺序 rollout | 406.9M | 1.85 / **0.72** | 14.733 | 25.461 | 38.737 |
| Base-40L（更深） | 609.1M | 1.11 / 1.11 | 14.400 | 24.234 | 38.624 |
| LLLM (1024,1024) | 603.0M | 1.10 / 1.10 | **13.704** | **24.200** | **37.012** |

**怎么评价**：
- 405M 的 LLLM 在 FineWeb-Edu 上**打平 609M 的 40L Transformer**（14.400 vs 14.400），参数少 33%、前向算力少 35%，且 Pile / LAMBADA 两个变体都更好（只有 Nemotron-CC 略差）。
- 同样 600M 时，把容量分给“垂直 + 水平”优于单纯加宽或加深（13.704 vs 14.653/14.400）。
- 下游 9 任务零样本准确率：45.46 → 47.67（+2.21），J3 → 48.69（+3.23）；5-shot 46.19 → 49.38。
- **最戏剧化的是 GSM8K-Aug 微调**：均值 36.02 → 48.10（+12.08），GSM8K 本体 29.7 → 44.9。而且 40L Transformer 与 inj+vs LLLM 预训练 PPL 相同（14.400）、零样本均值也几乎相同（47.36 vs 47.38），GSM8K 却差 **10.1 分**（33.5 vs 43.6）——说明“预训练困惑度”与“可微调性”已经解耦，这可能是这篇里最值得深挖的现象。
- 30B tokens 更长训练下趋势保持（400M 级：FineWeb-Edu 降 5.4%，LAMBADA 降 8–11%）。

### 5.2 与残差流增强的关系：不是替代，是正交

400M / 20B tokens，全部 iso-parameter：

| 配置 | FineWeb-Edu PPL ↓ |
|---|---|
| Base Transformer | 15.41 |
| + HC (hyper-connections) | 15.28 |
| + mHC | 14.93 |
| + value residual | 14.69 |
| + x0（input residual） | 14.34 |
| **+ Lattice（单独）** | **14.47** |
| HC + x0 | 14.22 |
| **Lattice + HC + x0** | **13.61**（全场最佳，比原版低 11.7%） |

单独看，Lattice 强于 HC / mHC / value residual，仅次于 x0；关键在于**增益会叠加**（HC: 15.28→14.21，HC+x0: 14.22→13.61）。这是因为前者沿**时间**搬运信息，后者沿**深度**重排信息，两者正交。

### 5.3 递归骨干（GDN / Mamba-2 / Triadic GDN / 混合，约 405M，10B tokens）

- 在**每一个** native state size（16K/32K/64K/128K/256K）上都降低 PPL：GDN −1.2~2.6%，Mamba2 −0.6~2.2%，Triadic GDN −1.1~2.1%，hybrid −0.3~1.0%。
- **64K Lattice GDN (16.05) 胜过 256K 纯 GDN (16.11)** —— 用 1/4 的递归状态打败 4× 状态；Triadic 同理。
- 下游 9 任务在 30 组配对中 **29 组更好**（唯一退步是 hybrid 128K 五样本 −0.22）。

这里的实现方式是：固定 backbone 的 native memory 不动，只用 FiLM 去调制所有“控制记忆读写”的量（GDN 的 $q,k,v$、衰减 $\alpha$、写强度 $\beta$、输出门；Mamba-2 的 $C,B,x,\Delta,z$；Triadic 额外的路由因子）。

---

## 6. 机制分析：增益来自哪里

**① 消融证明“历史”才是关键。** 把 $r_t^\ell$ 换成从 embedding 或残差流算出的**无状态** FiLM 信号（同参数量）：input-conditioned 只到 16.29，而带递归历史的 Lattice 到 15.63（+MLP 调制）。也没人 MLP 调制在无状态时反而**有害**，在有历史时才有效——即增益主要来自“积累的时间状态”，不是“多了个条件通路”。

**② 与短卷积对比。** 宽度 4 的静态卷积 15.87，动态卷积 15.52（+5.8M 参数）；Lattice 用**少 6.8M 参数**达到 15.49，且两者可叠加 → 14.99。区别在于卷积只看固定窗口，递归看整段历史。

**③ 记忆几何：它让 GDN 更“会用”记忆。** 对每个 head 的 $S=U\Sigma V^\top$ 度量：熵有效秩 $r_{ent}$、稳定秩 $r_{stable}$ 下降 9.6~18.3%、10.9~15.0%，而查询对齐 $G_1=d_k(u_1^\top q)^2/\|q\|^2$ 上升 33.5~67.4%（256K 时 8.0× → 13.3× 于随机）。也就是：**写得更集中、读得更对准主方向**。这解释了“为何用小 4× 的状态也更强”——不是存得多，而是用得好。这是全文最有物理直觉的一段。

<details>
<summary><b>训练配置速查（点开）</b></summary>

- 骨干：LLaMA 式 decoder，GPT-NeoX tokenizer（V=50,304），pre-RMSNorm，RoPE 2k 上下文，SwiGLU（ffn=2752），**untied** head；注意力固定 16 heads × 64 dim = 1024，与 $d_{model}$ 解耦，方便扫 $d_{model}\in\{256,512,908,932,945,1024\}$。
- Lattice：`E/L/D` 切分（主配置 E1/L20/D1，另测 E4/L16/D4）；$d_r=256$（400M 级），$d_r=d_{model}$（(512,512)、(1024,1024) 配置）；FiLM 的 $\gamma$ 在每头内按 4 个通道组共享，$\beta$ 逐通道。
- 优化器：AdamW ($\beta$=0.9/0.95)，wd 0.1（bias / norm gain / `A_log` / `dt_bias` 不衰减），grad clip 1.0，峰值 LR 1e-3，cosine → 10%，2% warmup。
- 训练规模：**8 张 GPU**（每卡 bs 8 × grad-accum 8 × 8 卡 = 512 序列 × 2048 = ~1.05M tokens/step），10B/20B/30B tokens = 9,537 / 19,074 / 28,611 步。bf16，FlashAttention-2，梯度检查点；门控线性 carry 扫描与 FiLM 用 fp32 保证数值稳定。
- 递归骨干：22 层 attention-free 栈，用 `flash-linear-attention` v0.4.1 的原生 kernel，E1/L20/D1（hybrid 为 E1/L9/D1，共 18 条潜变量）。

</details>

---

## 7. 它和已有工作的真正区别（一句话对照）

| 对照对象 | 它们的递归/多流是什么 | Lattice 的差别 |
|---|---|---|
| Hyper-connections / mHC / attention residual / value residual | 沿**深度**加宽或重路由同一条残差流 | 沿**时间**给每层一条伴随状态；层在 token 之间**没有**自己的状态 |
| Mamba / GDN / hybrid SSM | 递归状态是**序列混合器**（替代或补充注意力） | 注意力（或 backbone 原生记忆）仍是混合器；水平潜变量只做“伴随状态”，条件化读写 |
| Coconut / CODI / PonderLM-2 | 把**同一个**垂直潜变量在时间上循环（$h_t^0=h_{t-1}^N$） | 每层一条独立潜变量，且**不增加** token 位置 / KV 条目 |
| Full-Bandwidth Transformer / T2MLR / Recirculation | 单条 top→bottom 反馈通路，回馈的是**垂直**表示 | 一个 **lattice** 的水平状态；且 Jacobi 施加在水平潜变量上（论文实测：vertical 回馈 16.94→15.36，Lattice 回馈 15.52→15.09，**两者叠加** 14.92，互补） |
| NextLat | 不改架构，只加辅助目标 | 显式加递归状态 |

---

## 8. 我的解读与保留意见

**为什么可能真的 work（作者的因果链，我认为逻辑闭合）**
1. 单个 $h_t^\ell$ 同时承担读/写/更新/解码，是**瓶颈**；
2. 给每层一条只做“控制信号”的定长状态，等于把“**当前该以什么方式读写记忆**”这件事从垂直流里剥离出来，交叉熵压力会把它训练成一个历史相关的 soft router；
3. 证据链对得上：无状态 FiLM 增益小 → 有历史才有效；谱更集中、query 更对齐主方向 → 记忆利用效率提升；用 1/4 状态赢 4× 状态的纯模型；
4. 工程上零初始化 + 仿射递归可并行扫描，让它**几乎免费**（0.71→0.72 GFLOP/token，不加 KV）。

**需要保留的地方**
- **规模**：全是 400–600M、10–30B tokens、8 张 GPU 的实验室规模。论文自己承认 20B/30B 已超 Chinchilla 最优，但“Lattice 的增益会随规模缩小、甚至与 J3 的额外算力互相抵消”这件事没有任何 >1B 的证据。这是最大的不确定项。
- **iso-parameter 的实现方式**：主要靠**缩窄** $d_{model}$（1024→945/932/908）来腾参数。这其实是在跟“更窄但带记忆的残差流”比，而不是与同宽 Transformer 比；作者用 Fig. 8 的 (vertical, horizontal) 配置网格部分回应了这点，但最优分割（$d_r$ 该多大、Lattice 块该占几层）只做了很浅的扫描，他们也承认这是“重要的调参轴”。
- **J3 的算力账不算干净**：14.03 的好成绩要用 2.6× FLOPs；退回到等 FLOPs 的顺序 rollout 就掉到 14.73（仍优于基线，但优势大幅缩水）。而“训练时随机化 Jacobi 步数即可消除 gap”只是引用别人的结论，本文没有亲自验证。
- **递归骨干的下游数字是 post-hoc 选优**：每个 state budget × shot 设置下，从 3 种耦合里按 9 任务均值挑最好的一个，作者自己明确提示“应读作最佳耦合的增益，而非某个预设耦合的增益”。
- **长上下文/外推未测**：全部 2048 上下文。定长递归状态在长序列上是否会饱和、与 RoPE 外推如何交互，是开放的。
- **推理侧的真实开销**：FLOPs 几乎不变，但每层多一个 $d_r$ 状态的读写 + 每层 FiLM 的小矩阵乘，实际是**带宽/延迟**问题而非算力问题；论文没有给 wall-clock 或 decode latency。对 batch 小、memory-bound 的 decode 阶段，这可能比 FLOPs 数字更值钱。

**如果让我押一句**：这篇的真正贡献可能不是“又一个架构 trick”，而是把**“per-layer persistent state”**立成了一个与 width / depth / memory / residual-stream 并列的、可独立扩展的轴——并且给出了一个罕见的具体证据：它改善的不是“存多少”，而是“**多会用**”（记忆几何那节）。这个视角对线性注意力/SSM 这类“状态很大但利用不充分”的架构，短期内的实用价值可能比对纯 Transformer 更大。
