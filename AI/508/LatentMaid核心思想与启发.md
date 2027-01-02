# LatentMaid核心思想与启发

## 🧑‍💻 User

latentmaid（《Exploring the Design Space of VAEs for Diffusion-Based Image...》）的核心思想是什么？是怎样启发出这个想法的？

---
## 😀 默认助手 (7)

## 先说结论

我查了一圈公开来源（arXiv 检索 API、arXiv 页面搜索、Semantic Scholar 自动补全、OpenReview、Crossref、Hugging Face Papers、Brave/Bing），**目前没有检索到标题为《Exploring the Design Space of VAEs for Diffusion-Based Image Generation》的公开论文条目**；但 `KBlueLeaf/LatentDragon-F32C128` 的模型卡里明确写着 **"An arXiv paper is coming soon."**，所以这个标题应该对应还没挂出（或刚挂、尚未被索引）的论文。

可核对的公开一手材料是：GitHub 仓库 `KohakuBlueleaf/LatentDragon`（README、`docs/`、`configs/`）、三个 Hugging Face 模型卡（`KBlueLeaf/latentmaid-vae`、`KBlueLeaf/LatentMaid-F8C16-Nested4-alpha`、`KBlueLeaf/LatentDragon-F32C128`），以及模型卡评论区里作者（Shih-Ying Yeh / KohakuBlueleaf，Kohaku Lab）本人的回复。下面按这些材料总结"核心思想"，并给出可追溯的启发谱系；凡是我从代码/配置推断而非论文原文的，会标明。

<details>
<summary>我检索过的来源（可展开）</summary>

- arXiv API：`ti:"design space"` + `abs:VAE/autoencoder`、`all:"latent diffusion"`、按作者 `au:"Yeh Shih-Ying"`（到 2026-10 为止全部 10 篇，无此篇）、`ti:VAEs` 最近 100 篇（最近到 2612.22347，无此篇）——都没有。
- Semantic Scholar `paper/autocomplete`：`Design Space of VAEs`、`latentmaid`、完整标题 → `matches: []`。
- Crossref、OpenReview `notes/search`、Hugging Face papers 搜索（`LatentMaid` → `[]`）→ 无。
- Brave 搜索 `"Design Space of VAEs"` → 只有 LiteVAE、EDM、DiffuseVAE 等旧论文；搜 `latentmaid VAE` → 只有该 GitHub 仓库和三个 HF 模型页。
- `kblueleaf.net` 的 sitemap / pubs / posts → 没有这篇论文；作者主页的近期论文列表只到 2026-10（TT-VidT、Trinity、World Editing 等）。

</details>

## 核心思想

一句话：**别把 VAE 当生成模型来设计，而是把它当成"给扩散模型供给 latent 的表示层"，然后沿若干条正交的设计轴做系统性消融，并且用架构选择把这些轴的代价都压下来。** 从公开材料看，这几条轴是：编码器/解码器的非对称性、下采样倍率 × latent 通道数、latent 的形态（identity / KL / VQ / nested）、以及训练损失与 GAN 配方。

### 1. 非对称设计：轻编码器 + 重解码器

LatentMaid 的基本 block 是

$$
x + \mathrm{SwiGLU}\bigl(\mathrm{DepthwiseConv}_{3\times3}(\mathrm{RMSNorm}(x))\bigr)
$$

即把一次完整卷积分解为「depthwise 3×3 混合空间 + SwiGLU MLP 混合通道」，norm 逐位置做，无 attention、无 group norm。编码器阶段是「pixel-unshuffle 降采样 → 1×1 投影 → 若干 block」，解码器用 pixel-shuffle 镜像回来。F32C128 的 82.0M 参数里编码器只有 10.2M、解码器 71.8M，而且 63M 参数放在解码器最低分辨率的两个 stage——**因为那里算力最便宜**。作者在 HF 评论区还专门说过：Qwen-Image 2.0 那类 "Global Skip Connection" 并不需要，LatentMaid 的 pixel-shuffle + linear 已经做了同一件事；真想跳过整个 resblock 列表，说明 hidden state 本身有问题（所以他做了 DragonScale 的 unit-row 权重）。

仓库里发布的 `configs/ae/arch/latentmaid/2222.py`、`0222.py`、`0022.py` 就是"block 放在 f1/f2/f4/f8 哪些尺度"的消融布局（解码器统一用 SD-VAE 卷积解码器）——这大概是论文里那张设计空间表的一条边。

### 2. latent 是一个可扫的轴：identity / KL / nested / VQ

- **identity**：不加 KL，编码器输出就是 latent；**KL**：只有方差被正则，权重可以到 $10^{-6}$ 甚至 0（F32C128 就是 $10^{-6}$，后验很窄，模型卡直接建议用 `posterior.mode()`）。
- **nested**：同一 VAE 同时支持通道前缀 $8/16/32/64$。训练时按样本轮换 mask（`masks[(offset + i) % count]`，mask 随 latent 传到解码器输入），KL/VQ loss 仍覆盖整个 latent；eval 用全通道，validation 会为每个宽度单独解码报指标。**这是把 Matryoshka Representation Learning / nested dropout 的思路搬到 VAE 的通道维度**，让一个权重覆盖多种 "latent 带宽"，下游扩散模型自己挑宽度——对应 SD3/FLUX 从 4→16 通道、FLUX.2 到 32 通道这条趋势。
- **KohakuVQ**（离散 latent）见下。

### 3. KohakuVQ：把 SimVQ 的线性码本推广成小的 MLP 码本

仓库里唯一明确引用的文献是 SimVQ（Zhu et al. 2024, arXiv:2411.02038）。KohakuVQ 写码字为

$$
c_k = s \odot f_\theta(b_k),\qquad f_\theta(b) = W_2\,\sigma(W_1 b + \beta_1) + \beta_2
$$

$B$ 是 $N\times d$ 的低维基（$d\approx 8\text{–}16$，且可训练），$f_\theta$ 被所有 code 共享——SimVQ 是 $d=D$、$f$ 线性、$B$ 冻结的特例。这样解决了 SimVQ 的三条限制：$d<D$ 时线性投影不满秩、线性映射会把高斯基映成单一高斯椭球、基必须冻结否则塌缩。参数量从 $ND$ 降到 $Nd+dh+hD$（65536×256 的码本约 1.6M vs 16.8M），并配一个 inverse-VQ loss 把没人选中的码拉回数据附近；partition / RVQ / hyper codebook 都在同一个网格上表达。

### 4. 训练配方与"latent 正则项"也是设计轴

MSE + LPIPS-VGG + DINOv3 特征损失（带随机平移）、PatchGAN hinge critic + adaptive weight（来自 taming）、EMA、fp16+fp32 权重；F32C128 在 200k 步里从 50k 步起加 critic 并**冻结编码器**——先让 latent 定型，再让解码器变锐。仓库还带了一批可插拔的 latent 项：VA-VAE 的 VF loss（`self_vf`）、FCMAE 式掩码重建（`mae`）、Semantic JEPA、以及把残差/单行权重归一化的 DragonScale——这些项的共同目的是让 latent 更"可扩散"、更语义化。

### 5. 结构性红利：局部性 → 可分块/流式推理

因为 block 全是局部算子（depthwise 3×3），每个输出位置感受野有界，模型自己声明 `reach`，所以 tiled / staged-tiled / streaming 解码与整图解码一致；视频版把时间轴换成 causal temporal conv、首帧做 keyframe、支持 chunk 级 `forward_stream` 且结果与整段 forward 相同。这是"架构选择换来的能力"，而不是事后优化。

### 数字上它想说明什么

F32C128（32× 下采样、128 通道，1024² 变 32×32 的 latent）在 ImageNet 256 上 rFID 0.30、PSNR 28.38、SSIM 0.808、LPIPS(VGG) 0.103；对照表里 SD-VAE f8c4 是 0.63、FLUX.1/SD3 f8c16 是 0.176、FLUX.2 f8c32 是 0.11、VA-VAE f16c32 是 0.28、DC-AE f32c32 是 0.69、Qwen-Image 是 1.459。也就是说：**token 数更少（32× 下采样）的同时，重建质量追到大通道数 VAE 附近，而编码器/解码器的算力和参数都显著更省**。

## 这个想法是怎样被启发出来的

公开材料里没有一个"灵感时刻"的叙述，但从引用、配置和提交历史能拼出清晰的谱系：

| 来源 | 被借走的部分 |
|---|---|
| LDM / SD-VAE（f8c4 KL、SD-VAE 卷积解码器） | 直接 baseline 与"解码器保持 SD-VAE 式卷积"的选择 |
| FLUX.1/SD3 f8c16、FLUX.2 f8c32、VA-VAE f16c32、DC-AE f32c32、Qwen-Image 等 | 设计空间的"坐标"：下采样率与通道数的前沿；rFID 对照表就是按它们摆的 |
| VQGAN / Taming Transformers | hinge GAN + adaptive weight + LPIPS 的配方 |
| SimVQ（Zhu et al. 2024） | KohakuVQ 的出发点，以及"码本塌缩"这个问题定义（README 唯一引用） |
| Matryoshka Representation Learning / nested dropout | nested latent（通道前缀 + per-sample mask） |
| 作者前作 `HakuLatent` / `EQ-SDXL-VAE`（复现 EQ-VAE, arXiv:2502.09509）与 HDM（arXiv:2509.06068） | "图像 ↔ latent" 训练代码库和 VAE/latent 正则的研究惯性；LatentDragon 是 HakuLatent 的续作 |
| Qwen-Image 2.0 的 GSC、DC-AE 等近作 | 作者在 HF 评论里对"skip connection 到底要不要"的正面回应——这指向"结构收益应该来自 block 设计（unit-row 权重、pixel-unshuffle），而不是补丁式 skip" |
| 一致性/流式需求（视频分支、tiling、caching） | 选局部算子（depthwise 3×3 + MLP）而非 attention/group norm 的工程动机 |

在我看来，最核心的"启发"其实是**换问题**：以往 VAE 论文问的是"重建得多好"，LatentMaid 问的是"对扩散模型而言，latent 的形状/宽度/离散化、编码器解码器的分工、局部性，各自值多少"。上述每个设计轴都对应仓库里可以跑的 config（`configs/ae/arch/latentmaid/*`、`*_nested`、`vq`、`*_video` 等），这很像论文里"设计空间探索"的实验网格。

## 需要保留的不确定性

- 论文正文我目前拿不到（模型卡只说 arXiv 即将发布），所以：**论文自己的核心论断、哪个消融算"主结果"、nested/KohakuVQ 在真实扩散训练里的下游收益**，我无法核对；以上"核心思想"是从仓库文档、模型卡数字和作者评论重建的。
- `LatentCloud-F32C128` 也提到 "Limitations: the latent is not regularised toward any semantic structure"，说明"用语义结构正则 latent"（VA-VAE / Semantic JEPA 那条线）在项目里仍是探索项，未必是论文的结论。
- 如果你能贴一下论文链接或 PDF（或告诉我它是挂在 OpenReview 还是 arXiv 哪一天），我可以按原文把上面的"核心思想"和"启发来源"部分对齐到具体章节与实验。

---
## 🧑‍💻 User

KohakuBlueleaf 的 LatentMaid（开源在 LatentDragon 仓库里，也对应他 2026 年 9 月的 OpenReview 论文《Exploring the Design Space of VAEs for Diffusion-Based Image...》），核心思想和灵感来源其实非常干净利落：

1. 核心思想：把 Encoder 彻底做轻、做「严格局部」，把空间重建的重活留给 Decoder
LatentMaid 抛弃了传统 SD-VAE 那种又重、感受野又大、还带全局 Attention 和 GroupNorm 的卷积 Encoder，改用极简的局部残差块：
先通过 Pixel-Unshuffle 把空间维折叠进通道，再用 1×1 投影，后面只堆叠：
x + SwiGLU(DepthwiseConv3x3(RMSNorm(x)))
整个 Encoder 全是轻量局部操作（逐点 RMSNorm + 局部 3×3 深度卷积 + 逐位置 SwiGLU MLP），物理上保证了每一个 Latent 位置只依赖一块有界的局部感受野（Bounded Receptive Field）；而复杂的空间融合与高清重建则交给后面的 Decoder（可以是镜像 Pixel-Shuffle Decoder，也可以直接配传统 SD-VAE 卷积 Decoder）。同时它还能无缝接 KL、Nested 多宽度嵌套通道，或者离散的 KohakuVQ 码本。

2. 是怎么启发出这个想法的？
这个思路顺着大琥珀之前研究「扩散模型到底需要什么样的 VAE 设计空间」（包括之前的 LDMAE）一路推演出来的：
① 痛点在于传统 VAE Encoder 的全局 Attention、深层大感受野和 GroupNorm 会把远处像素的信息偷偷纠缠进局部 Latent 里，破坏 Latent 空间的局部性，下游扩散模型学起来反而更累、局部编辑也容易互相牵连；
② 以往很多工作试图通过外挂一个辅助的「局部性正则 Loss（Auxiliary Locality Loss）」去硬压 Encoder，大琥珀的想法是与其靠 Loss 亡羊补牢，不如直接从架构的归纳偏置（Inductive Bias）下手——在 Encoder 里彻底禁用全局混合组件，天然锁死跨空间依赖，完全省掉辅助局部性 Loss。

3. 顺带白嫖到的工程红利
因为 Encoder 的感受野半径（model.reach()）是严格有界且可精确计算的，不仅编码速度极快，还天然支持数学上精确等价的分块 Tiling（Exact Tiling）和视频流式编解码，不会像带 GroupNorm/全局 Attention 的传统 VAE 那样切块一拼就出现接缝色差。

---
查看对应的实验提供证据支撑

---
## 😀 默认助手 (7)

## 先定位论文

我在 OpenReview 的 API 里找到了这篇论文（必须用 `notes/search` 才绕得过页面验证）：

| 项目 | 值 |
|---|---|
| 标题 | *Exploring the Design Space of VAEs for Diffusion-Based Image Generation* |
| Forum ID | `h7BZ1FS4Oa`（https://openreview.net/forum?id=h7BZ1FS4Oa） |
| 作者 | Shih-Ying Yeh（Comfy Org）, Daniel Z Kaplan（realiz.ai）, Xuehai Wang（Karolinska）, Yi Li（NTU）, Jia-Hua Lee（NTHU） |
| 状态 | **ICLR 2027 Conference Withdrawn Submission**（2026-09 投稿，约 2026-11 撤稿） |
| TLDR | "We explore some open design questions surrounding AE for LDM Design." |

摘要里与证据直接相关的几句（原话）：

> "Latent diffusion models often retain VAE encoder architectures introduced by early LDM systems … We revisit the encoder from an efficiency perspective, and study how the computation should be allocated with regard to operations and resolution stages. We introduce **ABCRP** and **LatentMaid**: encoders built from pixel unshuffle, RMSNorm, and a depthwise + SwiGLU residual block. The design **keeps spatial effects in the decoder** and uses only local, lightweight components in the encoder, **explicitly restricting cross-spatial dependencies in the encoder without requiring an auxiliary locality loss**. At CFG=1, ABCRP with standard residual blocks achieves the best generation quality in our study (**17.68 gFID**), while LatentMaid achieves **18.32 gFID** with **89% fewer encoder FLOPs** than the SD-VAE baseline and increasing measured encoder throughput by **approximately 3×** … All code has been uploaded as supplementary material."

<details>
<summary>关于可访问性（为什么不能给出论文表里的逐行数字）</summary>

- `openreview.net/pdf?id=h7BZ1FS4Oa`、`/notes?forum=`、`/attachment` 全部被 OpenReview 的 Cloudflare/Turnstile 验证挡住了（403）；浏览器 pane 打开 OpenReview 会超时；Wayback、urlscan、jina reader、scholar.archive 都没有快照。
- arXiv、Semantic Scholar、Crossref、HF Papers、Brave 都检索不到这篇（撤稿 + 未上 arXiv）。
- 所以下面引用的"论文数字"只来自摘要，其余来自 OpenReview 摘要里说的那份 supplementary code（即 `KohakuBlueleaf/LatentDragon` 仓库）和已发布的三个 HF 模型卡的**实测表格**。

</details>

---

## 证据 1：轻而局部的 Encoder 不伤生成质量，成本大降

| 数字 | 值 | 出处 |
|---|---|---|
| 下游扩散 gFID（CFG=1） | **ABCRP 17.68（全研究最佳）**；**LatentMaid 18.32** | OpenReview 摘要 |
| 相对 SD-VAE encoder 的 FLOPs | **−89%** | OpenReview 摘要 |
| Encoder 实测吞吐 | **约 3×** | OpenReview 摘要 |
| F32C128 参数/算力 | encoder **10.2M / 9.4 GMACs**；decoder **71.8M / 29.0 GMACs**（256×256 时）；decoder 的 72M 里 **63M 堆在最低分辨率的两个 stage** | `KBlueLeaf/LatentDragon-F32C128` 模型卡 |
| F32C128 编码/解码速度（256px, b=16, compiled, RTX 5090） | encode **3,601 img/s**（0.8 GiB）vs decode **978 img/s**（1.3 GiB）→ encoder 约 **3.7×** | 同上 |
| F32C128 重建（ImageNet 256, 50k） | rFID **0.30** / PSNR 28.38 / SSIM 0.808 / LPIPS-VGG 0.103 | 同上 |
| 对照（同一张表） | SD-VAE 0.63、SDXL-VAE 0.67、DC-AE f32c32 0.69、Qwen-Image 1.459、VA-VAE f16c32 0.28、FLUX f8c16 0.176、FLUX.2 f8c32 0.112 | 同上 |
| 训练步吞吐（4×RTX 5090, 真实 ImageNet, 256px） | `f8 KL, MLP encoder, SD-VAE decoder` **137.1 → 233.9 img/s（1.71×）**；对照 `SD-VAE` recipe **79.3 → 129.5 img/s（1.63×）** → 同一训练 recipe 下 MLP encoder 方案约 **1.8×** | `docs/performance/README.md` |

**"计算该怎么分配"这条轴上的 ablation 也在仓库里**：`configs/ae/arch/latentmaid/2222.py`、`0222.py`、`0022.py` 分别是「MLP block 放在 f1/f2/f4/f8」「f2/f4/f8」「f4/f8」的编码器布局（解码器固定 SD-VAE）；`configs/ae/arch/latentdragon/f32c128.py` 里明确写了 encoder 各 stage 的宽度/块数，以及「encoder 约 10M、decoder 约 72M」。这和摘要里 "study how the computation should be allocated with regard to operations and resolution stages" 对得上。

---

## 证据 2：局部性是架构给的，不需要辅助 locality loss

**代码里能直接验证"哪些操作算跨越空间"：**

- `src/latentdragon/model/nn/reach.py`：
  ```python
  # These read every position of the input, so no finite overlap is exact
  NONLOCAL = (AttnBlock, nn.GroupNorm)
  ```
  也就是说，**Attention 和 GroupNorm 被显式判为「读全体位置」**（GroupNorm 的均值/方差跨空间统计，确实会把远处像素混进局部 latent）；而 LatentMaid 的 block 只用逐位置 RMSNorm/LayerNorm。
- `src/latentdragon/model/nn/blocks.py`：
  - `BasicBlock.spatial_reach = kernel_size // 2`（3×3 depthwise → **每个 block 只向两侧各看 1 个 cell**）；
  - `BasicResBlock.spatial_reach = 2`（SD-VAE 式双 3×3 残差块）；
  - 3D 版 `BasicBlock3D.spatial_reach = 1, temporal_reach = 2`（causal 时间卷积）；
  - `BasicBlock.masked()` 的注释写得很直白："forward as a sparse conv over the kept cells; **only the mixer crosses cells** … The norm must be per position."——即**跨 cell 的唯一操作就是那个 3×3 depthwise conv**。
- 配置层面对照：`configs/ae/arch/latentmaid/2222.py` 的 encoder 是 `"norm": "rms", "attn": None`；而同一配置的 SD-VAE decoder 是 `"norm": "group32", "attn": [0,1,0,0,0]`——baseline 里的非局部组件（GroupNorm + attention）正好是 LatentMaid encoder 去掉的东西。

**"不用辅助 loss"这一点：**

- 摘要原文就是 "explicitly restricting cross-spatial dependencies in the encoder **without requiring an auxiliary locality loss**"。
- 仓库的 latent 正则可插拔项在 `src/latentdragon/latent/` 里：`self_align.py`（VA-VAE 的 VF loss）、`jepa.py`（Semantic JEPA）、`mae.py`（FCMAE 式掩码重建）、`state_terms.py`——**里面没有 locality loss**。
- F32C128 的训练目标也只有 `MSE 1.0 + LPIPS-VGG 0.1 + DINOv3 ViT-B 250 + KL 1e-6`（模型卡 Training 一节），没有任何局部性正则项。

**这里缺的一块（我拿不到）**：论文里应该有一张「SD-VAE + auxiliary locality loss（你的"LDMAE"那类）vs. 架构内建局部性」的对照表，以及 locality 的量化 probe（比如扰动一个像素看 latent 变化范围）。这些数字在 PDF 里，我目前读不到——这是最值得你拿 PDF 去核对的一处。

---

## 证据 3：有界 reach → 精确 tiling / streaming、无接缝

**定义在 `docs/concepts/inference.md`，写得比论文摘要还清楚：**

> "A tile is exact when it is fed every cell its kept region depends on. `model.reach()` returns that distance … `spatial` is **None when the path holds attention, group norm or a block that declares no reach, because those read every position**. `tiled` then **refuses unless `overlap` is set, and with `overlap` the result is an approximation that can show seams.**"

配合 `reach.py` 的 `NONLOCAL` 和 `blocks.py` 的 `spatial_reach`，整条逻辑是：
- `model.reach()` 把每个 block 声明的 `spatial_reach` 按所在分辨率累加（$\text{reach} = \sum_b r_b \cdot s_b$），
- 解码时给 tile 多喂 `reach.spatial` 个 cell 就**数学上等于整图解码**；带 attention/GroupNorm 的路径 `spatial=None`，因此只能近似、会出接缝（这正是你说的"传统 VAE 切块一拼就出现接缝色差"在代码里的机制）。
- 我按配置手算：F32C128 的 5 个 encoder stage 各 2 个 block、每块 reach=1 cell，折算到 latent grid 约 **4 个 latent cell** 的感受野半径；`latentmaid-vae`（f8c4，f1/f2/f4/f8 各 2 块）约 **3.75 个 latent cell**——**与分辨率无关的常数**。

**对应的实验脚本 `experiments/decode/strategies.py` 是专门为这个主张设计的：**

- 随机 latent + 未训练小模型（`CONV_IMAGE` / `MLP_IMAGE` / `VIDEO` 三套布局），把 `tiled`、`staged_tiled`、`streaming`、`streaming_tiled` 以及 `stream_encode` 的结果逐个和 `full` 比，打印 `max_abs` 差与 `head_calls`；
- 文件头注释："**floating point noise is the expected result for an exact strategy**"；
- 并且**故意放了 overlap 不足的对照组**（如 `{"name": "tiled", "tile": [96, 96], "overlap": 2}`，以及 `tile_t` 的 `overlap_t: 1`，还有纯 `tiled` 不给 overlap）——用来显示「给足了 reach 就是浮点噪声、给少了就明显偏离」。
- 另外 `docs/concepts/inference.md` 里也说了 `Reach.temporal` 是 causal（只看过去帧），视频版因此能 `streaming`。

**模型卡上的旁证：** F32C128 卡写着 "The network is fully convolutional and **nothing in it reads a statistic of the whole image**, so it runs at any resolution that is a multiple of 32"，并给出 256/512/1024 的吞吐/显存表；而 `latentmaid-vae` 那个（decoder 是 SD-VAE conv，带 GroupNorm + attention）就不具备这个性质——**exact tiling 从 encoder 到 decoder 都成立，要以 F32C128 这种 "encoder+decoder 全 LatentMaid" 的配置为准**。

---

## 一句话小结

三条主张在公开材料里的支撑强度是：

1. **"轻 encoder 够用"** — 强：摘要的 gFID（17.68 / 18.32）、−89% FLOPs、3× 吞吐，加上 F32C128 卡上的参数/算力/速度/rFID 全套实测。
2. **"局部性靠架构不靠 loss"** — 机制可完全在代码里核对（`NONLOCAL=(AttnBlock, GroupNorm)`、逐块 `spatial_reach`、无 locality loss 项、训练目标里没有局部性正则）；但与 auxiliary locality loss 的**对照实验数字**只在 PDF 里，我读不到。
3. **"有界 reach → 精确 tiling/streaming"** — 强：`docs/concepts/inference.md` 的判定规则 + `experiments/decode/strategies.py` 的对照设计 + 模型卡的"无全局统计、任意分辨率"陈述。

如果你能把那份 OpenReview PDF（或截图）给我，我可以把上面每一条对上论文的具体表号/行号，特别是 **SD-VAE baseline 的 gFID**、**auxiliary locality loss 的对照实验**，以及 **local editing / 下游扩散训练细节** 这几块——这些目前只有摘要级信息，我没法替你核实。
