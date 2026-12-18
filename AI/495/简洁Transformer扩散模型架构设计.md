# 简洁Transformer扩散模型架构设计

## 🧑‍💻 User

你觉得如果要基于此设计一个架构更简洁的transformer based diffusion model
怎么设计更好？
假设我现在是把text, nosiy image, time通通concat到sequence的single stream transformers
甚至没有adaLN

---
## 😀 默认助手 (7)

## 一句话结论

你的“text + noisy image + time 全 concat 成一条序列”= DiT 论文里的 **in-context conditioning**，本身不算差（SD3/Flux 的 joint attention 就是它的多流版本）；**真正在拖后腿的是“没有 adaLN”**。

DiT 原论文的消融在这一项上的差距很大：

- 在 400K steps 时，**in-context 的 FID 是 adaLN-Zero 的近两倍**；
- adaLN-Zero 还是四种方案里 GFLOPs 最低的（adaLN-Zero 118.6 对 in-context 119.4 对 cross-attn 137.6，DiT-XL/2, 256²）；
- 论文原话：“the conditioning mechanism critically affects model quality”，并且 init（zero-init gate）也很关键。

而且“时间怎么进”和“文本怎么进”是两个独立决策，证据强度完全不同，应该分开看。

---

## 1. 把两个决策拆开看

### 1.1 时间条件：token 是最弱的载体

softmax 注意力只能做 **凸组合 + 加性混合**，而 diffusion 里 $\sigma$ 需要的是 **逐通道的乘性增益**（几乎相当于根据噪声水平换一套网络）。要用一个 token 间接实现这一点，只能让 4096 个图像 token 每个都去读它、再靠后续 FFN 重建 gain，样本效率很差。

**adaLN 的原理**就是直接用 FiLM 给每个 block 注入时间信息：

$$\big(\beta_1,\gamma_1,\alpha_1,\beta_2,\gamma_2,\alpha_2\big) = W\,\mathrm{SiLU}(t_{\text{emb}})$$

$$h \leftarrow h + \alpha_1 \odot \mathrm{Attn}\!\big(\mathrm{Norm}(h)\odot(1+\gamma_1)+\beta_1\big),\quad h \leftarrow h + \alpha_2 \odot \mathrm{FFN}\!\big(\mathrm{Norm}(h)\odot(1+\gamma_2)+\beta_2\big)$$

$\alpha$ 零初始化后，整个 block 就是恒等映射（adaLN-Zero），这是深层网络的关键。

**但你说得对，原版 adaLN 确实太贵**：DiT-XL 里每块一个 `Linear(d, 6d)` 的线性层**占了全模型约 1/3 的参数**（PixArt-α 实测 27%）。所以正确的做法是 **adaLN-single**，并非“不用 adaLN”：

$$\bar S = f(t_{\text{emb}}) \ \text{只算一次},\qquad S^{(i)} = \bar S + E^{(i)}$$

其中 $E^{(i)}$ 是每个 block 的一个可学习的 $(6,d)$ offset。PixArt-α 的实测：adaLN 833M → adaLN-single **611M（−26%）**，显存 29GB → **23GB（−21%）**，视觉质量持平。

> 关键点：**adaLN-single 既是更小的，也是更简单的**，并非“为了效果而牺牲简洁”。它还可以省掉 time token 本身以及相应的 mask 逻辑。如果从零训练，就不需要 PixArt 那套 re-parameterization；它只是为了对接预训练权重，直接 zero-init 即可。

### 1.2 文本条件：你的 concat 可以留

三种文本注入方式：

| 方案 | 代码复杂度 | 质量（≤1B） | 质量（>2B） | 备注 |
|---|---|---|---|---|
| **concat 单流 joint attention** | 最低 | 与 cross-attn 相当 | 略逊 | 文本也能“看到”图像，有利于文本渲染与编辑 |
| **cross-attention**（PixArt-α / Lumina / Sana） | 中（多一个模块 + key mask） | 相当 | 相当 | 序列更短、换 encoder 简单、text token 不进 FFN |
| **double-stream MMDiT**（SD3 / Flux） | 高（文本与图像各一套 QKV + FFN） | 不需要 | 最好 | SD3 的消融显示双流更好 |

如果要把单流 concat 做对，就需要补齐三项配套条件（缺一项就会出现性能退化）：

1. **padding mask**：短 caption 的 pad token 必须被屏蔽，否则会作为内容进入 attention 计算；
2. **modality embedding**：给文本和图像各加一个可学习向量（共享权重时必须明确区分模态）；
3. **CFG dropout**：10% 的概率把文本换成**一个可学习的 null token**（不要用空序列，否则 softmax 容易得到 NaN），并且 mask 保持一致。

当 token 数很大时，纯单流 concat 缺少强有力的公开证据；但在 0.5–1B 规模，这里完全够用。如果真的想更简洁，**就采用它，只是不要用 token 注入 time**。

---

## 2. 推荐配置：clean single-stream v2

| 组件 | 选择 | 理由 |
|---|---|---|
| 潜空间 | 冻结 SD/Flux VAE + patch 2×2 | 1024² → 64×64=4096 tokens；不要省掉 VAE 改用像素 patch（token 数会变成 64 倍） |
| 文本编码器 | 冻结 T5-XXL（或小规模 Flan-T5-L/base）+ 一个 `Linear` 投影到 $d$ | 最大且 $0$ 成本来源 |
| 时间 | 正弦特征 → MLP → **adaLN-single**（共享 + 每块 offset） | 见 1.1 |
| block | RMSNorm → joint attn → FFN，**SwiGLU**，无 bias，**QK-norm**，**zero-init gates** | 现代标配，QK-norm 允许更高学习率 |
| 位置编码 | 图像 **2D axial RoPE**，文本 1D RoPE / 不加 | 分辨率外推，尺寸、显存都比 learned abs pos 更省 |
| 输出 | 只解图像 token；最终 norm 也带 adaLN + 一个 `Linear` | 最后层的调制别漏 |
| 目标函数 | **rectified flow / velocity matching**，logit-normal $\sigma$ 采样，10% 文本 drop | $x_\sigma=(1-\sigma)x_0+\sigma\epsilon,\ v=\epsilon-x_0$，$\mathcal L=\|v_\theta-v\|^2$ |

参考尺寸（不含 VAE/文本编码器）：

| | 层数 | d | heads | 参数量 | 说明 |
|---|---|---|---|---|---|
| S | 12 | 768 | 12 | ~90M | 先跑通验证结构 |
| M | 24 | 1024 | 16 | ~310M | 主力配置 |
| L | 28–36 | 1536 | 24 | ~0.8–1.1B | 上大模型后再考虑双流 |

```python
class JointDiTBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv  = nn.Linear(d, 3*d, bias=False)
        self.qk_norm = RMSNorm(d // heads)
        self.o    = nn.Linear(d, d, bias=False)
        self.ffn  = SwiGLU(d, int(d * 8 / 3))        # 无 bias
        self.E    = nn.Parameter(torch.zeros(6, d))  # adaLN-single 的每块 offset

    def forward(self, h, mod, rope, attn_mask):
        # mod: (B, 6, d)，同一条样本所有 block 共用
        sh1, sc1, g1, sh2, sc2, g2 = (mod + self.E).unbind(1)
        x = self.n1(h) * (1 + sc1[:, None]) + sh1[:, None]
        h = h + g1[:, None] * self.attn(x, rope, attn_mask)
        x = self.n2(h) * (1 + sc2[:, None]) + sh2[:, None]
        h = h + g2[:, None] * self.ffn(x)
        return h

    def attn(self, x, rope, mask):
        B, N, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k = self.qk_norm(q), self.qk_norm(k)
        q, k = rope(q), rope(k)                   # 图像用 (h,w) 2D 位置
        q, k, v = (t.view(B, N, self.heads, -1).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(a.transpose(1, 2).reshape(B, N, D))


class DiTLite(nn.Module):
    def forward(self, x_t, sigma, txt, txt_mask):
        img = self.patchify(x_t) + self.pos                      # (B, N_img, d)
        z   = torch.cat([self.txt_proj(txt), img], dim=1)        # [text | image]
        z   = z + self.modality_emb                              # 2 个可学习向量
        mask = torch.cat([txt_mask, img_ones], dim=1)
        t_emb = self.time_mlp(fourier(torch.log(sigma)))         # (B, d)
        mod = self.mod_linear(F.silu(t_emb)).view(-1, 6, d)      # 只算一次
        for blk in self.blocks:
            z = blk(z, mod, self.rope, mask)
        z_img = z[:, self.n_txt:]                                 # 只解码图像
        return self.unpatchify(self.head(z_img * (1 + mod[:, 1]) + mod[:, 0]))
```

---

## 3. 从你现有设计修改，按 ROI 排序

1. **加 adaLN-single，删掉 time token** —— 一天工作量，收益最大（论文里这一步就是 FID 减半级别）。
2. **文本三件套**：padding mask / modality embedding / CFG null token。
3. **2D RoPE + QK-norm**，去掉 learned absolute pos。
4. **换 rectified flow + logit-normal $\sigma$ 采样**（不需要 SNR weighting），$\log\sigma$ 而不是 $t$。
5. **最终 norm 也要被调制**，所有 gate 零初始化（模型一开始就是恒等）。
6. 如果要上到 1B+：再考虑 MMDiT 双流（文本/图像各一套 QKV+FFN，共享注意力）。**不要一开始就做**。

<details>
<summary>训练配方与常见坑（点开）</summary>

- **EMA**（0.9999）必须，采样用 EMA 权重；DiT 报告学习率 warmup、weight decay 都不需要，但 QK-norm 下可以更放心用大学习率。
- **$\sigma$ 采样**：logit-normal($\mu=0,\sigma=1$) 或在 log-SNR 上均匀；高分辨率训练时做 shift。
- **多分辨率/宽高比**：RoPE 天然支持，直接随机采 aspect bucket，不要 cramming。
- **文本 mask**：`-inf` 打在 key 上；padding 位置不要作为 query 参与统计（可选）。
- **CFG drop 实现**：一个 shape `[1, 1, d]` 的 null token 广播 + 全 1 mask，别用空序列。
- **文本 encoder 免费增强**：把 CLIP pooled 或 T5 平均池化拼进 `t_emb` 再一起做 modulation（SD3 的做法），几乎零成本改善对齐。
- **验证路径**：先在 256² 类条件 ImageNet 上从零训练一个小 DiT-Lite，几十个 step 就能看出 adaLN-single 是否比你的 time-token 版更好，再切 T2I。
</details>

<details>
<summary>什么时候值得把架构再“变复杂”</summary>

- **延迟敏感**：换 16 通道 VAE + patch 1，或更激进的 32× 压缩 autoencoder + 线性注意力（Sana 路线）。
- **文本渲染/细粒度对齐要求高**：上 double-stream MMDiT（SD3/Flux 路线）。
- **超大模型（>3B）**：加 post-norm（sandwich norm）、更细的 $\sigma$ 条件、register token 等，这时才需要。
</details>

**一句话：单流 concat 留着，把 time 从 token 换成 adaLN-single，加上 RoPE/QK-norm/rectified flow，你就能得到一个既比现在简单（更少参数、更短序列）又更强的东西。**
