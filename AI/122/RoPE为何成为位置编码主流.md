# RoPE为何成为位置编码主流

## 🧑‍💻 User

为什么transformer位置编码大战中，rope成为主流，alibi被淘汰了

---
## 😀 默认助手 (7)

## 先说结论

RoPE 胜出，**并不是因为它在数学上严格优于 ALiBi**。更准确地说，RoPE 是“能被整个生态持续改造的接口”，ALiBi 是“一个设计完成后就基本固定、难以再调整的方案”。在 2022–2024 年的长上下文竞赛中，决定胜负的主要是可扩展性和路径依赖这两项工程因素，而不是理论优雅度。

---

## 一、两者真正在竞争的核心问题

两者提出的时间几乎同期（2021），目标也相同：**编码相对位置，并支持比训练长度更长的推理**。

**ALiBi** 的做法是在 attention logits 上加一个与距离成正比的惩罚：

$$a_{ij} = \frac{q_i^\top k_j}{\sqrt{d}} + m_h \cdot (i-j), \qquad m_h = 2^{-8(h+1)/H}$$

它等价于给每个 head 一个**固定的指数衰减核** $e^{-m_h|i-j|}$。

**RoPE** 则把 Q/K 的成对维度看作二维平面并旋转：

$$\langle R_m q,\; R_n k\rangle = \langle q,\; R_{n-m}k\rangle,\qquad \theta_i = 10000^{-2i/d}$$

这使得点积**只依赖相对距离** $m-n$，并天然带有长程衰减上界。

两者的关键差异在于：ALiBi 的“距离”是**标量偏置**，RoPE 的“距离”是**多维频率旋转**。

---

## 二、RoPE 胜出的六个原因（按重要性排序）

### 1. 与 GQA / MQA / MLA 天然兼容（最被低估的一条）

ALiBi 的斜率 $m_h$ 是按 **head 数 $H$** 几何分布设计的。而 2023 年后主流架构全面转向 **GQA/MQA**（Q head 数 ≠ KV head 数）和 **MLA**（DeepSeek 的低秩 KV + 解耦 RoPE）。此时“每个 head 一个斜率”这套设计失去了依附对象：斜率应该绑在 Q head 上还是 KV head 上？共享斜率就退化成单一衰减，不再有每个 head 自己的斜率。

RoPE 完全不受影响：旋转作用在 **head 维度内部**，对所有 head 共享同一组频率，GQA 下每个 query head 独立旋转即可。**架构演进的兼容性，在这里直接影响方案是否可用。**

### 2. 与内核和工程工具链的对接成本

- RoPE 是 **O(n·d) 的逐元素操作**，可融合进 QKV projection，不产生额外显存；
- ALiBi 是对 $n\times n$ logits 的**加性 bias**，要么现算，要么额外铺一条 bias 路径（额外 $O(n^2)$ 显存，长上下文下很致命）；
- FlashAttention、PagedAttention、KV cache 量化、投机解码、张量并行——几乎所有推理栈的默认 fast path 都是围绕 RoPE 写的（vLLM 的 rotary kernel、FlashInfer 的 rope、TensorRT-LLM 等）。

选择 ALiBi 意味着**自己维护一套内核分支**，这在开源生态里是致命的。

### 3. RoPE 提供了一整套“旋钮”，ALiBi 没有相关机制

这是拉开差距的最大原因。RoPE 因为显式暴露了频率结构，衍生出整整一族**上下文扩展方法，且大多只需少量微调甚至免训练**：

- Position Interpolation（PI）
- NTK-aware / Dynamic NTK
- ABF（调大 base）
- YaRN、LongRoPE、DCA……

4K → 32K → 128K → 1M 的整个行业升级路线，几乎是**沿着 RoPE 的参数空间**走过来的。ALiBi 是固定方案：没有 base 可调、没有频率可插值、没有 scaling factor。想加长上下文只能**重新预训练**。

> ALiBi 的核心卖点是“train short, test long”零样本外推。但实测中，它的外推在超出训练长度后也会迅速变差（困惑度同样快速上升，只是比绝对位置编码慢一点）。而当业界发现“**直接长训 + RoPE scaling**”更可靠、更便宜时，ALiBi 唯一的核心卖点就被绕开了。

### 4. 表达能力：多频带 vs 单一线性斜率

RoPE 的不同维度对应不同频率，相当于给模型提供了**多尺度的相对位置表征**——某些子空间负责细粒度局部顺序，某些子空间负责粗粒度长程结构。

ALiBi 每个 head 只有**一个标量斜率**，无法表达“这个 head 关心距离 3 但不关心距离 5”这类模式。它是一个非常粗糙的先验。

### 5. 软衰减 vs 硬指数衰减：长文检索的致命伤

ALiBi 的 $e^{-m_h|i-j|}$ 是**强制**的单调衰减，会主动压低远端 token 的权重。而长上下文最核心的任务是 **needle-in-a-haystack / 远距离检索**——恰恰需要模型注意远处。

RoPE 的衰减只是一个**上界性质**（bound），不是强制乘子，实际 attention 权重仍可自由学习，配合 scaling 后可以把有效衰减拉得很平。ALiBi 的归纳偏置在这里成了负资产。

### 6. 网络效应与路径依赖（真实原因）

LLaMA 选了 RoPE，GPT-J、PaLM 也选了 RoPE；随后 Qwen、Mistral、Yi、Baichuan、Gemma、DeepSeek、Falcon（后期配置）全部跟随。一旦 LLaMA 架构成为开源事实标准，**权重、微调配方、推理引擎、量化工具、评测脚本**全部围绕 RoPE 固化。

ALiBi 的代表作是 **BLOOM（176B）和 MPT**——两者都不是后来的生态中心。技术选型一旦形成生态锁定，后来者更换的成本远高于收益。

---

## 三、对比速查表

| 维度 | RoPE | ALiBi |
|---|---|---|
| 作用方式 | 旋转 Q/K 的成对维度 | 在 logits 上加距离惩罚 |
| 相对性 | $\langle q,R_{n-m}k\rangle$，含绝对位置形式 | 只依赖 $i-j$ |
| 与 GQA/MQA/MLA | 天然兼容 | 斜率绑定 head 数，需重新设计 |
| 显存/内核开销 | $O(nd)$ 逐元素，可完美融合 | 需 $O(n^2)$ bias 路径，生态支持少 |
| 长上下文扩展 | PI/NTK/YaRN/LongRoPE 一整族可调旋钮 | 无旋钮，只能重训 |
| 相对位置表达力 | 多频带、多尺度 | 每 head 一个线性斜率 |
| 远距离检索 | 软上界，不强制抑制 | 硬指数衰减，抑制远端 |
| 代表模型 | LLaMA、GPT-J、PaLM、Qwen、Mistral、DeepSeek、Gemma | BLOOM、MPT |

---

<details>
<summary>四、几个容易被忽略的细节（点击展开）</summary>

**① RoPE「形式绝对、效果相对」的双重身份很实用。**
它按 position id 逐个位置施加，所以和 `position_ids`、KV cache 索引这些**绝对位置的下层机制**配合自然；同时又具备相对性质。这让 StreamingLLM 的 position re-rolling、partial RoPE（只旋转部分维度，如 GLM、DeepSeek MLA 的解耦 RoPE）这类技巧成为可能。ALiBi 没有这种“可拆解”的结构。

**② 公平地说，ALiBi 并不弱。**
Kazemnejad 等人 2023 年的系统评测（*The Impact of Positional Encoding on Length Generalization*）显示，ALiBi 与 RoPE 在长度外推上**同属第一梯队**，个别任务上 ALiBi 甚至更好。所以这不是“数学上输了”，而是“生态上输了”。

**③ ALiBi 并未真的“死亡”。**
它的思想（加性距离偏置）活在 T5 relative bias、Kerple、以及各种 attention bias 变体里；很多实现仍保留 `alibi` 开关用于兼容老权重。被淘汰的是它作为**主选方案**的地位。

**④ RoPE 也不是终点。**
NoPE（不编码位置，靠因果掩码隐式学相对位置）、CoPE（内容感知位置）、以及各类混合方案仍在探索——说明大家真正需要的不是“某个最好的编码”，而是“一个能被持续改的接口”。

</details>

---

## 五、一句话总结

> **ALiBi 是一个提出时就已定型的好方案；RoPE 是一个留好了扩展接口、能被整个行业一起继续开发的半成品。** 在模型规模、上下文长度、硬件内核都在快速演化的几年里，能被改造的能力比初始性能更值钱。

---
## 🧑‍💻 User

之前rope还有一个火是因为可以扩长度
alibi无需微调 当然代价是远端信息丢失
但是淘汰alibi的理由里面确实比较重要的一点是infra困难 你得给这个写异形kernel 而且保信息
当然了现在像kimi k3这种都在nope化（联网查一下）

---
## 😀 默认助手 (7)

## 三句话都成立，但每一句背后的“机制”比表面上更值得深究

我把“联网查一下”的结果一并放在下面，先回应你提出的三个点。

---

## 1. “RoPE 火是因为能扩长度”：本质是可逆，而不是可扩展

这一点值得拆得更细。RoPE 能扩长度，不是因为它“设计得好”，而是因为**它是正交变换，所以可逆**：

$$\langle R_m q,\; R_n k\rangle=\langle q,\; R_{n-m}k\rangle,\qquad R_m^{-1}=R_{-m}$$

位置就是向量上的一个**可编辑坐标**。所以你可以在训练完成后随意修改：

- **Position Interpolation**：把 $m \to m/s$，相当于“把角度重新压缩”，不需要改动权重；
- **YaRN、NTK、LongRoPE**：只调整 $\theta_i$ 的 base；
- **StreamingLLM 的 position rolling**：KV cache 里的旧 token 直接重新旋转。

反过来看 ALiBi：

$$a_{ij}=q_i^\top k_j + m_h(i-j)\;\Longrightarrow\; \text{权重}\propto e^{-m_h|i-j|}$$

**乘法衰减不可逆。** 一旦距离衰减成 $10^{-3}$，就没有任何后处理能把信息复原。这就是你说的“保信息”一语的数学版本：**RoPE 的位置是旋转，可以撤销；ALiBi 的位置是衰减，撤销不了。**

> **一个很讽刺的转折**：RoPE 的“可扩展”在 2022–2025 是胜因，到 2026 反而变成了负担，因为“可扩展”意味着**必须扩展**：每次提升上下文长度，都要重新调 base、重新发布一版 YaRN 配置、重新跑一遍长文评测。K3 的动机里明确写了这一点：避免“每次扩上下文都要重新调整 RoPE 频率 base 这类位置编码参数”。

---

## 2. ALiBi 的 infra 困难：更精确的说法是 **position-local vs position-pair**

你提到的“异形 kernel”，我想把它说成一个更本质的区分：

| | 位置信息放在哪 | 对 kernel 的要求 |
|---|---|---|
| **RoPE** | 写进 Q/K 向量里 | **对位置不敏感**，kernel 只需要处理已旋转好的 $q,k$，不需要知道任何位置信息 |
| **ALiBi** | 放在 attention 算子里 | **位置成对敏感**，任何改动 $(i,j)$ 访问顺序的 kernel 都得重推 bias |

于是 2023 年之后的每一个新特性都在给 ALiBi 增加难度：

- PagedAttention、chunked prefill：块内的 $i$、$j$ 是拼接出来的，需要把绝对位置坐标传进算子；
- 投机解码的 tree attention：树形结构下的 $(i,j)$ 组合是任意形状的；
- sliding window + attention sink：mask 和 bias 需要同时改；
- block-sparse / DSA 类稀疏注意力（DeepSeek V4 走的路线）：稀疏块索引之上还要叠一层 bias。

而 RoPE 在任何一个新的 attention 变体里**都不存在**，它早在 QKV projection 阶段就处理完了。**需要保信息，就需要可逆；需要可逆，就得把位置从算子里挪到向量上；挪到向量上，就是 RoPE 的形态。** 你这两条其实是同一个约束的两面。

---

## 3. 联网查证：K3 确实全面转向了 NoPE ✅

<details>
<summary><b>Kimi K3 的实际配置（点击展开）</b></summary>

来自官方 `README` 与 arXiv:2607.24653：

| 项 | 值 |
|---|---|
| 总参 / 激活 | 2.8T / 104B |
| 层数 | 93（1 dense + 92） |
| **注意力层构成** | **69 KDA + 24 Gated MLA** |
| 注意力 head 数 | 96 |
| 上下文 | 1,048,576 |
| MoE | 896 选 16 + 2 shared，LatentMoE 维度 3584 |
| 激活函数 | SiTU-GLU |
| 量化 | MXFP4 权重 / MXFP8 激活（QAT） |

**RoPE 被完全移除，是纯 NoPE。** 这一点来自 Raschka 的架构 gallery、Jianlin Su（苏剑林）的解读以及多方二手梳理——**官方 README 里没有明写**，所以我标注一下证据等级。

</details>

### 为什么它敢这么做

**① 位置语义被 KDA 接管了。**
K3 的 93 层里 69 层是 KDA（Kimi Delta Attention，门控 delta rule 线性注意力，带**下界约束的衰减**），只有 24 层是 Gated MLA。分工是：

> KDA 层提供**位置敏感、带近因（recency）倾向**的序列混合；MLA 层提供**不受限制的全局内容交互**。

也就是说，**相对位置与衰减的职责交给了循环状态，softmax 层只负责“谁是谁”**。NoPE 在这里并非“放弃位置”，而是换了载体。

**② 有一个漂亮的数学等价。**
苏剑林的论证是：在正交约束下，**任何正交矩阵的幂都可以作为广义 RoPE**；DeltaNet 对 $Q,K$ 做的变换

$$\tilde Q = Q - \text{DeltaNet}(Q),\qquad \tilde K = K - \text{DeltaNet}(K)$$

**等价于**一个 softmax attention 上被注入了广义 RoPE（Householder 形式的 PaTH 架构）。而 KDA 严格比 DeltaNet 更一般、更表达。所以：

> **KDA + MLA 的 hybrid 在系统层面已经提供了完备的广义位置编码，MLA 里那份显式 RoPE 就是冗余的。**

**③ 明确的工程收益。**
- 提升到 1M 上下文时**不需要重新调 rope base**（即上面说的“可扩展性变成负担”）；
- MLA 层可以退化为**纯 MQA** 推理（Kimi Linear 报告的原话），latent 里不用给 rope 留维度；
- softmax 层变干净了。

**④ 但有个必须注意的前提。**
K2 是**全 MLA + RoPE** 的模型。对全 softmax 模型直接去掉 RoPE，长上下文和位置敏感性会严重下降。**K3 能以 NoPE 成立，是因为它拥有了 KDA 层。** NoPE 是这次架构改造造成的结果，并不是这次改造的输入。

（另外，K3 的 MLA 里那个 64 维拼接 latent 仍然保留了，据解读是出于 **kernel 复用、算力经济和变量控制**，而不是还需要 RoPE。**基础设施兼容性这件事，即使到了 2026 年，仍然在决定架构长什么样。**）

### NoPE 不是个例，而是一条正在扩散的路线

| 模型 | 做法 |
|---|---|
| **Kimi Linear** (2025-10) | MLA 全局层用 NoPE，位置交给 KDA |
| **Kimi K3** (2026-07) | **全局 NoPE** |
| **SmolLM3** | 每 4 层里省掉一层 RoPE |
| **Arcee Trinity、Tiny Aya** | local 层 RoPE、global 层 NoPE（global 层直接不用位置编码） |

**共同的模式是：精细的相对顺序交给滑动窗口或 RoPE，全局层交给 NoPE，衰减语义交给线性循环的衰减机制。**

⚠️ **反例**：DeepSeek V4 仍然是 **QKVO-RoPE**（把 head_dim 拉大到 512 + 稀疏注意力 + KV 压缩）。**RoPE 没有被全面抛弃**，只是“显式 RoPE 不再作用于每一层，必须作用于每一层”的默认假设被打破了。

---

## 4. 最后的反转：ALiBi 的思想没有失败

把这三条串起来看，2026 年的格局其实是：

> **ALiBi 的直觉（相对位置 + 近因衰减）没有失败，它以“可学习的门控衰减”的形式活在了 KDA 里。失败的是它的实现方式——一个固定的、按 head 数几何分配的线性斜率，加在 logits 上。**

ALiBi 是**零参数、内容无关**的衰减；KDA 的 $g_t$ 是**内容相关、逐通道、带下界约束**的衰减。同一个先验，一个写死了，一个学会了。

所以历史的骨架更像是：

$$\underbrace{\text{绝对位置}}_{2020}\;\longrightarrow\;\underbrace{\text{RoPE}}_{\text{可逆、可编辑、可融合，但需调参}}\;\longrightarrow\;\underbrace{\text{KDA 的隐式位置}}_{\text{衰减内生于循环，NoPE 成为可能}}$$

RoPE 是在**纯 softmax 时代所能选到的最优解**：它同时满足了"相对性、可逆、position-local（位置信息写在向量里）、可融合"这四条约束。但一旦架构里引入了线性循环层，**"存在一个显式位置编码"这件事本身就从必需品变成了可选项**。

换句话说：**RoPE 在竞争中的胜利，本质上是那个时代唯一能同时满足这四条约束的妥协解。而让它出局的是：架构变了，约束也随之改变了，不再需要满足那四条了。**
