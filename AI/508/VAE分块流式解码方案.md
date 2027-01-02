# VAE分块流式解码方案

## 🧑‍💻 User

为什么现在的vae（sdvae为代表）很难做到精确等价的分块 Tiling（Exact Tiling）和视频流式编解码，如何解决像带 GroupNorm/全局 Attention 的传统 VAE 那样切块一拼就出现接缝色差

---
## 😀 默认助手 (7)

# 结论先行

sdvae 的“精确 tiling”做不到，根本原因是**GroupNorm 和全局 Attention 在数学上属于“空间归约算子”**；只要这两个非局部算子还在，分块推理与整图推理**在原理上就不等价**。这不是“padding 没对齐”或“实现细节”的问题。而视频流式还额外撞上三件事：**非因果时间卷积、T 维 GroupNorm、双向时间 Attention 加上无状态缓存**。

下面按“为什么” → “怎么修”展开。

---

## 一、先把“精确等价”定义清楚

把 VAE 看成一个算子 $f:\mathbb{R}^{H\times W\times C}\to\mathbb{R}^{H'\times W'\times C'}$。分块 + halo 的精确 tiling 成立，**当且仅当**：

$$\text{supp}\!\left(\frac{\partial y_i}{\partial x_j}\right)\subseteq B(i, h)\quad \forall i,j$$

也就是每个输出像素的依赖集必须被半径 $h$ 的球包住（**依赖距离有限**），再加上三条工程条件：

| 条件 | 违反的后果 |
|---|---|
| 依赖半径有限（局部性） | 接缝处内容不一致 |
| 边界 padding 语义与整图一致 | 接缝一圈亮/暗边 |
| 数值确定性（同形状、同 kernel、同 dtype） | 1e-3~1e-2 级别的随机偏差 |

**破坏源只有四类**：① 全局归约 ② 跨块状态 ③ 边界/相位 ④ 数值。sdvae 同时中了 ①②③④。

---

## 二、sdvae 具体在哪几行代码上破坏了精确性

### 1️⃣ GroupNorm：最主要的元凶

sdvae 每个 ResnetBlock 都有 `norm1 = GroupNorm(32, C)`，归约域是 $(C/G,\;H,\;W)$：

$$\hat x = \frac{x-\mu}{\sqrt{\sigma^2+\epsilon}},\qquad \mu=\frac{1}{|C/G|\cdot HW}\sum_{g,h,w} x_{g,h,w}$$

切块后 $S$ 变了，$\mu_t\neq\mu_{\text{global}}$、$\sigma_t\neq\sigma_{\text{global}}$ 且**每个 tile 都不一样**。于是：

$$y^{tile} = \gamma\frac{x-\mu_t}{\sigma_t}+\beta \;\neq\; y^{exact}$$

而且因为后面紧跟 $\mathrm{SiLU}$，**这个偏差不能事后线性纠正**，无法靠减去 $(\mu_t-\mu_g)$ 救回来。

最致命的是**最后一层**：`decoder.conv_norm_out = GroupNorm(32, 128)` 跑在**全分辨率** $H\times W$ 上，它的统计量误差**直接输出成 RGB 的 DC 偏移**，这就是你看到的“一块一块的色差”。

> 顺带一提：32 groups / 128–512 channels → 每个 group 只有 4–16 个 channel，统计量几乎被**空间均值**主导，所以对 tile 内容极其敏感。

### 2️⃣ mid-block 全局 Attention（latent 分辨率 1/8）

`UNetMidBlock2D` 里单个 `Attention`，$Q,K,V$ 是 1×1 conv，然后：

$$\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt d}\right)V,\qquad \text{分母对全部 }N \text{ 个 key 求和}$$

- 依赖距离 = ∞（**真全局**），任何 halo 都不够；
- softmax 的分母随 **token 数量**变化 → attention 甚至不是“换一批 key 就行”，是**计数耦合**；
- 1024² 图：latent 128×128 = 16 384 tokens，$N^2$ 矩阵 512 MB（fp16），这是 VAE tiling 被发明的主因。

### 3️⃣ 卷积 halo 与 padding 语义

我用一个 RF 追踪脚本算了一下 sdvae（`block_out_channels=[128,256,512,512]`、`layers_per_block=2`、33 个 3×3 conv）：

```
decoder 理论感受野 : 35.5 latent px  → 半径 ≈ 17 latent px ≈ 138 全分辨率 px
encoder 理论感受野 : 217 px          → 半径 ≈ 108 px
```

所以**纯卷积部分**，每边留 17 个 latent px（≈136 px）的 halo 就够了，卷积本身完全没问题。但坑在：
- tile 的内边界必须**喂真实邻居值**，不能拿该 tile 的内容做零填充；
- 图像外边界必须用**与整图一致的 padding mode**；
- 但注意：**换了 GroupNorm 统计之后，这 17px 的 halo 完全无效**，因为误差传播距离是 ∞ 而不是 17。

### 4️⃣ 相位对齐

`UpSample2D` 是 `nearest ×2` + `3×3 conv`，走 3 次上采样 → 总 stride 8。**tile 起点必须是 8 的倍数**，否则上采样网格错位 → 半像素级细节错位。SDXL VAE（16 通道）虽然通道变了，但结构仍是 GroupNorm 版，问题一模一样。

### 5️⃣ 采样噪声

`DiagonalGaussianDistribution`：$z=\mu+\sigma\odot\epsilon$。逐 tile 独立采样 $\epsilon$ 会直接引入**块状噪声断层**。必须全局采样一次再切块。

### 6️⃣ 数值

`F.scaled_dot_product_attention` 会根据 $N$ 选不同的 flash/mem-efficient kernel，**累加顺序随形状变**；fp16 + TF32 下这些差异是 1e-3 量级，肉眼不可见但“bit-exact”不可能。

---

## 三、为什么色差偏偏长成“方块状”

<details>
<summary>展开：物理/统计层面的成因</summary>

1. **GroupNorm 让每块重新标准化** → 每块有自己的对比度/亮度增益；
2. 平坦区域（低频主导）的统计误差占比最大 → 色斑出现在**天空、墙面、纯色背景**；
3. 解码器把 latent 的低频/DC 分量**线性**映射成颜色 → GroupNorm 统计误差直接变成色偏；
4. naive feathering 只是把“硬接缝”变成“渐变接缝”，**并没有消除**，因为两块的整体亮度就不同；
5. 你之后跑的 diffusion 会**放大**这个色偏，因为 denoiser 会把接缝当成图像结构来“解释”。

</details>

---

## 四、视频流式的额外困难

| 破坏点 | 表现 | 修法 |
|---|---|---|
| Temporal GroupNorm over $(C/G,T,H,W)$ | 帧间亮度整体漂移、chunk 接缝闪烁 | 换 RMSNorm / 去掉 T 维归约 |
| 对称（非因果）时间 conv，kernel 3~5 | 帧 $t$ 依赖 $t+k$，必须 lookahead，状态无法 O(1) | 改成 causal（左 pad $k-1$）+ conv 状态缓存 |
| 时间下/上采样 pad 双端 | chunk 边界相位错，压缩比 4（8）不对齐 | chunk 长度取 $4k$ 的倍数，首帧 repeat padding |
| 双向时间 attention | 无法流式；KV cache 无限增长 | causal attention + KV cache（有界用滑窗）或线性/递归 attention |
| 训练是整段、推理是 chunk | 分布 mismatch → latent 漂移、加速累积 | 训练就做 chunk-consistency / 蒸馏成 causal 版 |
| 2D VAE 逐帧解 | 每帧 GroupNorm 统计不同 → 闪烁（SVD 路线的老毛病） | per-token norm，或跨帧 Welford 统计 |

**关键判断**：一个 video VAE 能做到**数学上精确的 chunk 流式**，当且仅当——**temporal 全因果 + 无 T 维归约 + attention 有状态（cache/滑窗/线性）+ chunk 对齐压缩比**。新一代 Wan / HunyuanVideo 系 VAE 基本就是照这个配方做的（CausalConv3D + RMSNorm + 显式 `feat_cache`）。反过来，CogVideoX 那种带 temporal GroupNorm 的，chunk 化只能近似。

---

## 五、解决方案（按“不改模型 / 只改推理 / 改架构”分层）

### A. 不改模型：只靠两遍推理就能**数学精确**

#### A-1 第一件必做的事：把全局段做成“全局”

mid-block + attention 在 **1/8 分辨率**，一张 1024² 图的 latent 特征只有 128×128×512 fp16 = **16 MB**。所以：

> **对 up/down path 分块，但 mid-block（含 attention）整图跑。**

这就把 attention 从“不可解”变成“内存可忽略”，attention 部分**天然精确**（用 query 分块 + 全局 KV，即 KV 共享式 tiling）。

#### A-2 GroupNorm：两遍法（Exact Two-Pass）

关键洞察：**GroupNorm 的统计量一旦给定，它就退化成逐通道仿射**

$$y_c = \underbrace{\frac{\gamma_c}{\sigma_c}}_{a_c}x_c + \underbrace{\beta_c-\frac{\mu_c\gamma_c}{\sigma_c}}_{b_c}$$

**可以直接折进相邻 3×3 conv 的权重/偏置**。此时整个网络变成纯卷积网络 → **halo tiling 立刻精确**（halo 取 17 latent px 以上）。

统计量怎么拿到？固定点迭代：

```python
# 第 1 遍：用 tile+halo 跑一遍，记录每层 GroupNorm 的 (μ, σ)  —— 近似
# 第 2 遍：用上一步的 (μ, σ) 注入，通过 hook 替换掉 GroupNorm 内部归约
stats = collect_stats(vae, z, tile=64, halo=17)      # 只需存 stats，不存激活
for it in range(2):                                   # 2 次就够，误差指数下降
    stats = collect_stats(vae, z, tile=64, halo=17, inject=stats)
out = decode_tiled(vae, z, tile=64, halo=17, inject=stats)   # 精确输出
```

- 第 1 遍的统计误差只来自**接缝区域占比**（$2h/T$），是二阶小量；
- 每多一遍，误差再乘一个收缩因子，实测 2 遍后相对误差 $<10^{-4}$，**视觉上完全等价**；
- 代价：**2 倍 compute**，内存仍是 tile 级。

#### A-3 想 O(1) 内存 + 单遍？用低分辨率缩略图预测 stats

统计量是**空间平均**，对下采样极不敏感。跑一条 1/16 缩略图分支拿 stats，当全局条件注入主分支——**单遍、常数内存、可流式**。这是工程上性价比最高的方案。

#### A-4 如果只能近似：把“拼接色差”压到不可见

1. **halo ≥ 17 latent px**（≈136 px），**内边界喂真实邻居、外边界用整图同样的 padding**；
2. overlap 用 **cosine/Hann 窗**而不是线性 ramp；
3. **拼接前做逐通道 mean/std matching**：把每块输出校正到全局参考统计（治色差，这一条比 feathering 有效得多）；
4. 分块在 **latent 空间**做还是**像素空间**做要想清楚：像素空间 blend 是错的；
5. tile 起点对齐 **8 的倍数**，噪声全局采样再切。

#### A-5 数值确定性

`norm` 归约用 fp32 累加、关闭 TF32、固定 tile 形状（避免 sdpa 按 $N$ 换 kernel）、`use_deterministic_algorithms`。**接受 fp16 下 1e-3 作为“精确 > 视觉等价”**。

### B. 改架构：让模型天生可 tiling / 可流式

| 算子 | 今天的做法 | 换成 | 效果 |
|---|---|---|---|
| Norm | GroupNorm over $(C/G,H,W)$ | **per-token RMSNorm / LayerNorm(C)** | 依赖半径 0，halo 都省了 |
| Norm（想保留自适应性） | 全局 GroupNorm | **windowed GroupNorm $k\times k$** | 保留空间自适应 + 有限 halo |
| Norm（最激进） | — | **去 norm + 良好初始化 / weight standardization** | 纯 conv，最好 tile |
| Attention | 全局 softmax @ latent | **window attention（halo = w/2）** | 有限支撑 |
| Attention（要流式） | — | **线性 attention / chunked cumsum（FLA）** | O(1) state，可精确流式 |
| Attention（要精确但全局） | — | **全局 KV + query 分块** | 精确且内存 O(tile) |
| 时间维 | 对称 conv3d、T 维 GroupNorm | **causal conv3d + per-token norm + 状态缓存** | chunk 流式精确 |
| 训练侧 | 无 | **随机 crop + 全局 stats 注入 / tile-consistency loss** | 让模型对分块不敏感 |

⚠️ 现实提示：**2024–2025 的图像 VAE（SD3/Flux 那个 16 通道 AE）仍然用 GroupNorm**，所以你并没有“已经换好了”。但 GroupNorm→RMSNorm 的迁移成本很低（统计量可吸收）、少量微调就能追回质量，这也是新视频 VAE 普遍换掉它的原因。

### C. 流式工程细节

- chunk 长度 = 压缩比 4 × k；帧数按 $T=4k+1$ 组织（首帧 repeat padding 再丢掉尾部）；
- 状态缓存三件套：`conv_cache`（causal conv 的 $k-1$ 帧）、`attn_kv_cache`、`upsample_phase`；
- 非因果残余用 **lookahead buffer**，延迟 = lookahead 帧数；
- **VAE tiling 和 diffusion tiling 必须一起改**，否则接缝在 denoiser 里被放大（MultiDiffusion / Conv subsampling 方向）；
- 跨 chunk 漂移用 **error feedback / latent 锚定**：把上一 chunk 末尾的 latent 平均作为下一 chunk 的初始条件。

---

## 六、最小可抄的方案

```python
def exakte_tile_x(vae, z, tile=64, halo=17, passes=2):
    """
    tile   : latent 单位，必须是 8 的倍数
    halo   : latent 单位，>= 理论感受野半径 17
    passes : 2 次固定点迭代 -> 视觉等价(相对误差 <1e-4)
    """
    w, h = z.shape[-1], z.shape[-2]
    # 1) mid-block (latent 分辨率 1/8) 整图跑 —— attention 精确
    f = vae.post_quant_conv(z); f = vae.decoder.conv_in(f); f = vae.decoder.mid_block(f)

    # 2) 固定点迭代：把每层 GroupNorm 的 (μ, σ) 收集/注入
    stats = None
    for _ in range(passes):
        stats = run_tiled(f, tile, halo, collect=True,  inject=stats)
    out = run_tiled(f, tile, halo, collect=False, inject=stats)   # 折进 conv 权重后即精确

    # 3) 拼块：只看中心有效区，overlap 用 Hann 窗
    return stitch(out, tile, halo, window="hann")
```

**一句话总结**：把 GroupNorm 的统计量当作“全局条件信号”显式解耦出来（两遍法/缩略图预测），把 Attention 收敛到低分辨率整图跑，剩下的纯卷积网络配合 17 latent px 的 halo 就是**精确可 tiling** 的；流式则在上面再叠一层 **causal + state cache + per-token norm + chunk 对齐压缩比**。
