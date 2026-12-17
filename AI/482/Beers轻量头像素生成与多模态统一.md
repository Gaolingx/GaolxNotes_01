# Beers轻量头像素生成与多模态统一

## 🧑‍💻 User

帮我看看 arxiv 2612.03216 并查看他的开源代码 . 为什么vlm只需要一个简单的轻量头就能直接还原出来像素？.这是否对原生统一多模态是进一步发展？ 对于推理图像来说是属于什么路径

---
## 😀 默认助手 (7)

我先去核实这篇论文是否存在，再谈技术问题。

论文存在。我继续获取全文，查看其方法细节和代码链接。

## 一、先核实：论文与代码都是真实存在的

我读了 arXiv HTML 全文（452 行，100% 覆盖）、GitHub README，以及 Hugging Face 模型卡。仓库文件树 API 返回 403，没能逐文件核对。

| 项目 | 情况 |
|---|---|
| 论文 | **Beers: Unlocking Pixel-Space Generation in Pretrained Vision-Language Model**，arXiv:2612.03216 [cs.CV]，2026-12-02 |
| 团队 | 百度 **ERNIE Team** + 杭电 / 上交 / 中科院自动化所 / 哈工深 |
| 代码 | `github.com/ernie-research/Beers`（30 stars），**训练代码已于 2026.11 放出** |
| 权重 | HF `ernie-research/Beers-base` / `Beers-CPT` / `Beers-SFT`（5B，BF16，Apache-2.0，`trust_remote_code`） |
| 基座 | **Qwen3-VL-4B-Instruct**（ViT 和 LLM 都原封不动保留） |
| 规模 | 4B backbone + **0.5B 像素预测头**，无 VAE、无独立 diffusion 主干 |
| 训练 | 5 个 stage、310K steps，Megatron-Bridge/LM/Energon + FlashMask，vendored 在 `3rdparty/` |

代码里几个有意思的细节：训练配方目录叫 `recipe/transfusion/conf/hi-umm/stage1..stage_sft.yaml`（**Transfusion 血统**），而模型类名叫 `cheers_v2`（**Cheers 的直接后继**）。HF 仓库里还附带一个 `flux2_vae.py`——那是论文 Table 6 做 latent-vs-pixel 对照实验留下的痕迹，SFT 权重本身不用 VAE。

---

## 二、为什么一个 0.5B 的头就能直接吐出像素？

先把“轻”说准确：它**不是线性探针**。头部结构是这样的：

| 模块 | 块数 | 干什么 |
|---|---|---|
| Low-Res Head | 4 × Transformer | 在 $(h/m)\times(w/m)$ 粗网格上处理，投影到 $m^2\times 1024$ |
| Spatial Rearrange | 无参数 | 还原到 $h\times w$ 网格，每 patch 1024 维 |
| HiGate + 瓶颈残差 | 门控 | 融合浅层 patch 细节，残差支路 $1024\to 64\to 1024$ |
| High-Res Head | 6 × Transformer | 每 patch 投影到 $3p^2$ 个 RGB 值 |
| RGB-Patch Refinement | 3 × Transformer | 跨 patch 修缝，零初始化（初始为恒等） |
| Unpatchify | 无参数 | 拼成 $\hat{\mathbf{x}}_0$ |

共 **13 个 block、~0.5B**，约为 4B 主干的 1/8。所以“轻”是**相对于它替换掉的 20B 级 diffusion 主干**而言，不是绝对小。真正的机制有五条：

### 1. 目标是 $x_0$-prediction，不是 $\epsilon$-prediction——这是最关键的一条

$$x_\sigma=(1-\sigma)x_0+\sigma s_N\epsilon,\qquad \mathcal{L}_{\mathrm{gen}}=\mathbb{E}\left[\frac{\mathrm{MSE}(\hat{\mathbf{x}}_0,\mathbf{x}_0)}{\max(\sigma,0.05)^2}\right]$$

在**像素空间**做 $\epsilon$-prediction，网络要输出的是白噪声——熵最大、无结构，必须靠大容量去“记”。而 $x_0$-prediction 让网络**永远只需要输出一张接近自然图像的东西**，目标落在一个极低维的流形上。这个换目标（引自 Li & He 2026《Back to basics》）是把“像素空间不可训”变成“像素空间很便宜”的前提。换句话说：**输出维度是 $H\times W\times 3$，但输出的有效自由度远小于这个数。**

### 2. 条件均值这个函数本身就是“两段式”的，两段都不难

最优解是 $\hat{\mathbf{x}}_0=\mathbb{E}[x_0\mid x_\sigma,c]$：

- $\sigma\to 0$：$\hat{\mathbf{x}}_0\approx x_\sigma$，**几乎就是恒等映射**。一块 skip connection 就够。
- $\sigma\to 1$：$x_\sigma$ 已无信息，$\hat{\mathbf{x}}_0\approx\mathbb{E}[x_0\mid c]$，即“文本条件下的数据集均值”——极低频、低秩（“天空在上面是渐变蓝”）。
- 中间 $\sigma$：需要“语义引导的细节补全”，而这正是**预训练 ViT 的 patch 特征已经编码好的东西**。

所以头只需要干两件低阶事：把 backbone 的 hidden state 投影回 RGB 基，以及用邻域 patch 上下文消掉拼接缝。两件事都不吃容量。论文 Appendix 的消融很干净地印证了这点：去掉那 3 个 refinement block，OneIG 英文文本渲染从 0.275 掉到 0.095，中文从 0.616 掉到 0.455——**头部的主要工作确实是“修缝”，不是“合成”**。

### 3. 大部分算力被 unshuffle 提前吃掉了

backbone 在 $(h/m)\times(w/m)$ 上跑，token 数少 $m^2$ 倍。分辨率放大交给**无参数的 rearrange + 一个小线性层**，而不是交给 transformer。这是“轻”的结构性来源。

### 4. 细节不必由头“生成”，可以从高分支“取”

HiGate 的 detail residual 直接来自**噪声图在 ViT 加位置编码之前的浅层 patch embedding**。这些高频信息本来就躺在输入里（低噪声时），头不需要重新合成纹理。ViT 被 OCR 训练得很锋利（Qwen3-VL OCRBench 88.1），它的 patch 特征本身就携带了细粒度空间信息。

### 5. 主干没冻死，只是被“温柔地”一起调

Stage 2 起全参数端到端训练，但 **ViT 学习率只有 $10^{-5}\to10^{-6}$**。这意味着 head 的轻量，是靠“主干被轻微共适应”换来的，不是纯读出。如果严格冻结，头大概需要大得多。

---

## 三、反直觉的那一点：Dimension Bottleneck 不是技巧，是**证据**

<details>
<summary><b>展开：为什么“把残差压到 64 维”反而是整篇论文最有信息量的实验</b></summary>

在像素空间直接训练时，高频信息太丰富，门控 $g(\mathbf{l}_i)$ 会**狂开残差通路**——论文称之为 “generation shortcut”。诡异之处在于：门控在**采样最开始**（输入还是纯噪声时）权重最高，然后急剧下降（Fig. 4）。纯噪声里根本没有可复制的细节，这说明门控学到的不是“取细节”，而是“绕过主干直接抄”。

$$ \mathbf{a}_i=W_{\mathrm{up}}\,\phi\!\left(W_{\mathrm{down}}\operatorname{LN}(\mathbf{e}_i)\right),\qquad \mathbf{z}_i=\operatorname{LN}\!\left(\mathbf{l}_i+g(\mathbf{l}_i)\operatorname{LN}(\mathbf{a}_i)\right) $$

把 $W_{\mathrm{down}}/W_{\mathrm{up}}$ 做成 $1024\to 64\to 1024$（16× 压缩）后，行为变成“**起点低、随去噪推进而抬升**”——这才是正确行为：早期靠语义，晚期靠细节。

这条结论的价值超出 Beers 本身：它说明**像素空间生成的瓶颈不是容量，而是信息路由**。一旦高频旁路容量过大，模型就会用它替代推理。“轻量头”能成立，前提是**细节通路必须被限速**。这个观察对任何 pixel-space UMM 都成立，是比 SOTA 数字更有嚼头的东西。
</details>

---

## 四、对“原生统一多模态”算进一步发展吗？——**算，但是“收敛式”的一步**

把 UMM 谱系摆开看，Beers 站在最“极简”的一端：

| 路线 | 代表 | 多模态计算共享程度 | 代价 |
|---|---|---|---|
| A. VLM 条件扩散 | BLIP3-o / MetaQuery | 低（外挂主干） | 不算真统一 |
| B. 双编码器/双专家 | Janus-Pro / BAGEL / SenseNova-U1 | 中（结构分离） | 参数翻倍 |
| C. 共享 Transformer（AR+diffusion） | Transfusion / Show-o2 | 中高（改目标） | 需大改架构 |
| **D. 共享表征 + 轻量头（latent）** | **Cheers** | 高 | 仍需 VAE |
| **D′. 共享表征 + 轻量头（像素）** | **Beers** | **最高（到像素端）** | 采样贵 |
| E. encoder-free 纯像素 | Tuna-2 / PixelUMM | 最高 | 丢掉预训练视觉先验 |

**是发展的四个理由：**

1. **把 VAE 也去掉了。** 这是 D 相对 C 的关键增量。而且给出了干净对照（Table 6/7）：纯像素训练在 OneIG 文本渲染上 **0.778 vs latent 0.566（EN）**、0.851 vs 0.768（ZH），因为 VAE 的高频压缩对文字是致命的。代价是对齐略降（0.762 vs 0.783）——latent 的语义空间有全局正则作用。**“要不要 VAE”这个问题第一次有了同预算、同数据的定量答案**，而且答案是“看任务”：要文字和细节就去掉，要全局对齐就留着。这个 trade-off 本身就是贡献。
2. **4.5B 打 20B。** OneIG EN 0.545 vs Qwen-Image 0.539，LongText EN 0.963 vs 0.943，Qwen-Image-Bench EN overall 48.58 vs 48.48。在 UMM 同类里是 SOTA。
3. **“生成是理解的延伸”有了实证。** U-only 0.604 → U+G **掉到 0.529** → U+G+M **回到 0.615（反超）**。Mask I2I 不是数据增强，是**任务桥**：它强制“局部视觉上下文 → 像素”这条通路，正好是编辑所需的。
4. **零样本多轮编辑自发涌现。** 只用单轮编辑数据训到 Stage 3，模型已经能做“把后续编辑都设成黄色”，然后“把车改成（那个颜色）”——把约束留在 KV cache 里，把结论渲成像素。这是 in-context 的视觉推理闭环。

**但要泼三盆冷水（按论文自己的数字）：**

- **“nearly fully preserving understanding” 偏乐观。** MMBench 85.1→82.0（−3.1）、RealWorldQA 70.9→66.8（−4.1）、**OCRBench 88.1→82.7（−5.4）**。掉的恰是细粒度感知——而那正是像素生成最依赖的能力。MathVista 反升到 74.6，但这个指标跟生成无关。更像是“ViT 被生成任务征用了一部分”，而不是“双向增益”。
- **编辑是明确短板。** ImgEdit overall **3.66**，落后 UniSpace 4.28、TUNA-2 4.09。拆开看很有意思：指令遵循 $G_{SC}$ 8.38(CN)/8.25(EN) **反而最强**（好事，说明 backbone 的理解确实被完整继承了），但感知质量 $G_{PQ}$ 6.56/6.45 **明显最弱**（UniSpace 7.00/7.06）。**瓶颈完全在“渲染质感”，不在“理解”**。这恰好印证了架构分工：backbone 管懂，head 管画，画是短板。
- **推理成本没有披露。** 默认 75 步 Euler，每步都要在 2048² 上跑完整 4B ViT + 4B LLM + 0.5B head 的 full attention。没有 latency / FLOPs 对比，这是 pixel-space diffusion 的固有税。另外缺一个**头大小的 scaling 曲线**——“轻量头足够”目前是单点观察，不是定律。

还有一个诚实的注脚：论文说“fully sharing multimodal computation”，但理解走**因果注意力**、生成走**目标图内双向注意力**。所以严格说是“共享权重 + 切换 mask”，不是字面意义的同一次 forward。这个区别在讨论“原生”时不该被抹掉。

---

## 五、对“推理图像”来说，它属于哪条路径？

“推理图像”有两种读法，我分别给定位。

### 读法 A：生成即推理（reasoning-intensive generation）

**Beers 属于 “generation-as-rendering”（生成作为渲染）路径，不属于 “generation-as-search”（生成作为搜索）路径。**

- **它有的**：文本 CoT 在 backbone 里自由进行 → head 一次性把结论渲染成像素；多轮编辑天然是“上下文累积式推理”，中间状态活在 KV cache 里。这条路线的哲学是**“想清楚，再画”**。
- **它没有的**：中间表征是**连续的、不可枚举的**。没有离散 token，就没有 test-time 的候选枚举、回溯、自我修正、verifier 打分、RL 回路。它更像**前馈渲染器**，不是**迭代求解器**。

**证据很硬：OneIG 的 Reasoning 子项只有 0.252（EN）/ 0.234（ZH），是所有类别里最低的一项**，远低于 Text（0.778）、甚至低于 Style。也就是说，**“推理型生成”恰恰是 Beers 最弱的地方**。它擅长的是“照描述精细渲染”，不是“照约束组合推理”。

### 读法 B：图像作为推理载体（visual reasoning via image）

那 Beers 的坐标是 **路径 D 中的“闭环最紧”一支**：理解与生成共用同一套权重和同一套表征，生成可以直接吃推理的中间状态，不需要跨模型序列化。这是它相对 A 路线（LLM 规划 → 调 diffusion）的结构性优势——**没有 tokenization 的信息损耗，也没有跨模块的接口税**。

但要真正走向“推理图像”，Beers 这条路线还缺三块拼图：

<details>
<summary><b>展开：要对齐到推理型生成，还差什么</b></summary>

1. **可离散化的中间态。** 现在 $\hat{\mathbf{x}}_0$ 是连续预测，没有“第 3 步想到这里”这种可读节点。要么在 backbone 里显式产出计划 token（Beers 的多轮编辑已经是雏形），要么给像素 patch 加 VQ 旁路做可枚举的中间表示。
2. **验证/回溯回路。** pixel-space 天然能把中间渲染图**喂回自己的 ViT**（同一套编码器！）做自检——这是 Beers 架构上白送的能力，但论文没用。Tuna-2 / PixelUMM 也在这里留了空白。这其实是这条路线最被低估的潜力：**生成器的输出，恰好是理解器的合法输入，且无需任何转换**。
3. **推理型基准。** 论文只在 OneIG / Qwen-Image-Bench / LongText / ImgEdit / GEdit 上评，全部缺 WISE、T2I-ReasonBench、RISE 这类“组合/世界知识/反事实”基准。Reasoning 那 0.25 的分数已经暗示了风险。

</details>

---

## 六、一句话总结

**Beers 的“轻量头”之所以够用，是因为 $x_0$-prediction 把目标从“白噪声”换成了“自然图像”，这个目标的有效自由度极低；头真正要做的只有“投影回 RGB 基 + 修缝”两件低阶事，其余语义来自 backbone、细节来自浅层残差。**而它能成立的前提不是“头小”，而是 **Dimension Bottleneck 把细节旁路限速到 16× 压缩**——否则门控会在纯噪声上就开始抄近路，整条语义通路被架空。论文最有价值的部分不是 SOTA 数字，而是这个“像素生成的瓶颈是信息路由而非容量”的发现。

对原生统一多模态这是**收敛式推进**：把 VAE 也删掉，证明“统一可以做到只加一个输出头”，并用同预算对照给出“要文字就去 VAE、要全局对齐就留 VAE”的定量答案。但它付出的税也很清楚——**理解掉 5 个点的 OCR、编辑质感垫底、推理型生成只有 0.25、采样成本未披露**。它统一得很漂亮，但统一的是“渲染”，还不太是“思考”。
