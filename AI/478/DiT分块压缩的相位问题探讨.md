# DiT分块压缩的相位问题探讨

## 🧑‍💻 User

之前字节跳动有篇论文指出 DeepSeek 的压缩注意力的 patch 操作将多个 token 压缩成一个会引入相位问题
但是 patch 操作在 dit 训练中很常见，有没有研究讨论过 dit 的 patch 有没有类似的问题
通常认为 patch 越大 dit 越难练，但好像一般理解成压缩率提升的副作用

---
## 😀 默认助手 (7)

## 先说结论

CSA 的“相位问题”并不是“压缩会丢信息”这么笼统，它是由**三个条件叠加**产生的：

1. **位置编码作用在被压缩的 token 上，而且发生在压缩之前**（RoPE 已经打在每个 key 上）；
2. **压缩是带相位的求和或池化**（把若干旋转过的向量加在一起）；
3. **压缩窗口重叠，且步长固定**（window 8、stride 4）。

标准 DiT 的 patchify **三条全都不满足**：它先合并、后定位，而且是学习到的线性映射，因此不会出现 period $=P$ 的周期性弱位置。DiT 里真正会出现同类问题的，是 **token merging、重叠 patch、先 PE 后压缩** 这几类结构。

至于“patch 越大越难练”，它确实主要是压缩率、算力和解码瓶颈的副作用，但“压缩率”背后至少能拆出三类彼此独立的机制，值得分开讨论。

---

## 那篇论文到底说了什么

<details>
<summary>论文信息与关键数据（点击展开）</summary>

- **《Periodic Weak Spots: Phase Sensitivity from Chunked KV-Cache Compression》**，arXiv:2609.36322，2026-09-28，65 页。ByteDance Seed 联合 Princeton / Stanford / Berkeley，一作 Xingyu Zhu。
- 现象：让模型补全 DeepSeek-V4 自己 FP8 kernel 里的一行代码，标准答案是 `8`，它却常写 `32`；只在**无关注释**里逐个加 `=`，答案就在 8 和 32 之间翻转，**每隔 4 个 token 重复一轮**。
- 机制：V4 的 **CSA** 用 window 8、stride 4 的重叠滑窗压缩 KV（砍掉约 3/4），另加 **HCA** 每 128 token 合并成 1 条。于是每个 token 多了一个隐含坐标——**phase $= (\text{绝对位置}) \bmod 4$**。
- 128K 大海捞针（1.6 万组 KV）：V4-Flash base 最好相位 69.92%、最差 29.69%，**差 40.23 个百分点**；后训练版缩到 19.14；V4-Pro base/post 分别为 34.77 / 14.84。
- 从零训练的 Qwen3-0.6B 对照最能说明问题：全注意力平均 61.1%、最差 58.4（极差 4.3）；8× 压缩平均 59.4%、最差 **9.9**（极差 **71.1**）。**平均分几乎一样，最差位置却断崖式下跌。**
- V4.1-Flash 把 stride 从 4 降到 2，落差收窄到 6.1 个百分点，但周期性没有消失，而是退化成 **period = 2**：偶数位约 95%，奇数位约 89–90%。**步长是几，周期就是几。**

一句话：这不是“随机遗忘”，而是**压缩把平移等变性破坏掉了**，让“绝对位置”退化成“位置 mod 步长”这个新坐标，而平均分把周期性盲区完全掩盖了。

</details>

---

## 为什么 DiT 的标准 patchify 不会出现这个问题

关键不在“压不压缩”，而在**压缩和位置编码的先后顺序**，以及**压缩算子是否携带相位**。

**DiT 的 patchify：**

$$
z_i = W\,\mathrm{vec}\!\left(x_{Pi:Pi+P}\right) + b,\qquad z_i \leftarrow z_i + e_i
$$

- 输入是**原始像素或 latent**，此时**还没有任何位置编码**；
- $P\times P$ 个亚像素位置各自占用 $W$ 的一组独立列，相当于**不同的输入通道**，并不会发生平均或求和；
- $e_i$ 是**patch 格点**上的位置编码，加在合并**之后**。

**CSA 的压缩：**

$$
\tilde{k}_j = \sum_{i\in\mathcal{W}(j)} a_i\, R_{\theta_i} k_i
\quad\Longrightarrow\quad
\sum_i a_i R_{\theta_i}k_i \;\neq\; R_{\bar\theta}\sum_i a_i k_i
$$

旋转后的向量相加，不等于“相加后再旋转”。合成后的 key **不再对应任何一个确定位置**，$\langle q,\tilde k\rangle$ 也不再只是相对距离的函数；而由于窗口固定步长，**哪些 token 权重高**取决于 $j \bmod s$，于是产生了周期 $s$ 的强弱位置交替。

所以两者的结构正好相反：

| | 压缩与位置编码的顺序 | 压缩算子 | 是否产生相位弱位置 |
|---|---|---|---|
| **CSA** | 先 PE，后压缩 | 带相位的池化或求和，且窗口重叠 | 是，period $=$ stride |
| **DiT patchify** | 先压缩，后 PE | 学习到的线性映射（$d\ge P^2C$ 时单射） | 否 |

还有一个容易被忽略的点：**DiT 本来就不是平移等变的**（绝对位置编码），所以“破坏平移对称性”对它不构成损失；而 CSA 继承了 RoPE 的平移等变性，又亲手把它打破，这才成了 bug。

> 顺带一提：CSA 的 window 8、stride 4 本质就是**重叠 patchify**。DiT 的标准做法是 stride $=$ window，是“每个亚像素相位都被通道维完全分辨”的退化情形。真正会复刻相位病的是 **stride $<$ window 的重叠 patchify**——但这个在标准 DiT 里几乎没人用，也就没人系统研究。

---

## DiT 里真正同构的场景：压缩发生在 PE 之后

如果你的 DiT 是在**已经带位置信息的 token 上做合并**，那么 CSA 那套机制就会原样出现：合并后的 token 位置不明，且合并权重随位置取模变化，于是不同空间位置的信息保真度不同。这类工作确实有，但社区一般把它归为“**位置一致性**”问题，而没有当成“相位敏感性”来讨论：

- **Elastic Token Compression for Pixel-Space DiT**（arXiv:2608.29281）：直接指出 similarity merging 会把组打散、**latent bottleneck 会丢掉位置**，所以改用 Hilbert 曲线切分，保证“连续的一段 = 空间连通的区域”。
- **OmniCache**（arXiv:2607.23844）：明确说 token-merging 基线是“average matched features”，而它自己要做的是“**restore positionally consistent cached activations**”。
- **UDT**（arXiv:2608.01298）：用 data-adaptive token merging 做 U-Net 式上下采样，合并和还原都要显式保位置。
- 视频 DiT 的稀疏注意力或 KV 压缩（如 DASA 的“compress historical KV cache”、PQRS）也会遇到同类问题：压缩后 token 的空间或时间坐标变模糊。

**结论**：在 DiT 圈子里，“相位”这个问题是以“**token 合并后位置怎么定义**”的形式被处理的，而不是以“period $=$ stride 的周期性弱位置”的形式被系统测量。据我所查，目前**没有**一篇论文把 CSA 的 phase sensitivity 直接迁移到 DiT patchify 上做对照实验，这更像一个空白。

---

## “patch 越大越难练”：压缩率之外的三类独立机制

如果把“压缩率”当作一个笼统的解释，会漏掉三件可以分开验证的事：

1. **算力分配混淆（最大的混淆项）**
   patch 从 2 到 8，token 数按 $P^2$ 降到 1/16。固定模型规模下的对比里，patch 8 其实是“用 1/16 的注意力槽位和算力”在打，FID 变差很正常。DiT 原文的 patch 消融就混入了这一点。反例是 **CaloArt**（arXiv:2605.12011）：在 40500 体素的网格上被迫使用 large patch，配合 x-prediction 照样能进 Pareto 前沿——说明“大 patch 本身”不是不可训练。

2. **解码器瓶颈与频谱偏置（最接近“相位”的东西）**
   DiT 的 unpatchify 是**线性**的：一个 token 要携带 $P^2C$ 个细节值，再由一个线性头铺回像素。$P$ 越大，高频细节越依赖这个线性头，很难凭空合成出高频。换个角度就是 **aliasing**：stride $P$ 的采样会把高于 Nyquist 的频率折叠，而折叠在频域里**本质上就是相位歧义**（高频和低频在采样后只差一个相位）。区别在于：patchify 是**整块学习到的线性滤波器组**，网络能从通道维把亚像素相位解出来，所以歧义是可分辨的；CSA 的池化则把相位直接加掉了，不可分辨。相关工作如 MIND（arXiv:2606.00094）明确把 DiT 的“spectral bias”和“dual-branch high-frequency embedding”拿出来单独处理。

3. **优化层面**
   token 少，则每个像素摊到的梯度信号弱，早期训练更不稳。这是纯优化现象，与信息量无关。

所以更准确的说法是：**“大 patch 难练”$\approx$ 算力分配 + 线性解码器的高频瓶颈 + 优化信号稀释；“相位弱位置”是另一类现象，只在“位置编码先于有损合并”的结构里出现。** 前者表现为**平均质量下降**，后者表现为**特定位置的灾难性失败**——这两者在评测上应该分开看，正如 CSA 论文强调的：平均分掩盖最差位置。

---

## 一个能直接做的验证实验

想确认 DiT 有没有同类问题，只需测“**位置取模**”：

- 固定一张图或一段视频，把目标内容整体平移 $k$ 个像素（或帧），$k=0,\dots,P-1$，测重建或生成质量（PSNR、FID、检索式定位）；
- **预测**：标准 DiT 曲线**平坦**（因为 $k$ 只是换了一个不同的输入，token 没有跨过压缩边界）；
- 换成 **stride $<$ window 的重叠 patchify**，或在 PE 之后加 **token merging**，**预测**曲线出现**周期 $=$ stride** 的锯齿——那就是 CSA 相位病的视觉版；
- 注意要用**最差位置**而不是平均分来画图，否则会被平均掉。

---

## 边界说明

- 那篇 CSA 论文我核对到了原文（arXiv:2609.36322）和二手报道，上面的数字来自这两处；但 65 页附录里的具体证明我没有逐页读完。
- “DiT 没有同类系统性研究”这个判断是基于我对 arxiv 的检索，不能排除有小范围工作用了别的术语（比如“positional consistency”“token collapse”“spatial bias”）。如果你看到过具体论文，可以发我标题，我帮你对上机制。

---
## 🧑‍💻 User

把 1D 压缩注意力的「相位问题」对照到 2D DiT 的 patchify 上，底层的数学根源其实完全是同一件事，而且在 DiT 里确实不只是「压缩率高」那么简单。拆开来看有三层：

1. 本质都是同一个问题：stride = P 的无重叠切块破坏了平移等变性（Sub-patch Phase Aliasing）
在 1D 压缩注意力里，把连续 P 个 token 打包成一块，同一语义模式只要平移 1 到 P−1 步，落进块里的相对相位（以及是否被块边界劈开）就完全变了。
在 DiT 里，stride = P 的无重叠 patchify 本质上是「不带抗混叠滤波的 P×P 下采样」，在 2D 里这个问题甚至更狠：同一条边缘或纹理平移几个像素，落进 patch 里的子块相位有 P² 种（P=2 是 4 种，P=8 是 64 种，P=16 直接是 256 种）。
哪怕把 hidden dim 拉大到完全无损（信息零压缩），网络依然得浪费大量容量去硬背这 P² 种相位对齐关系，还要处理物体刚好被 patch 边界劈成两半时的跨块拼接。

2. 在视觉和 DiT 领域，这个问题确实被反复讨论过（只是常叫别的名字）
在 CV/生成模型文献里，大家通常管它叫「Shift-variance（平移敏感）」「Aliasing（混叠）」或「Patch Boundary / Grid Artifacts（网格边界伪影）」：
・早期经典工作如 Making Convolutional Networks Shift-Invariant Again（Zhang 2019）、Alias-Free GAN（StyleGAN3）以及分析 ViT 平移等变性的论文，就已经指出无重叠大 stride 切块会引入严重的高频混叠与相位锁定；
・在 DiT 上，大 patch 难练其实是三件事叠加的结果：① 信息压缩率变大；② P² 种内部相位需要靠模型容量硬吞；③ 线性 unpatchify 是各块独立还原，高频相位很容易在 patch 交界处错位，肉眼出现网格接缝。

3. 为什么大家在主流 Latent DiT 上平时没觉得它像 1D LLM 那么致命？
主要靠两个「缓冲垫」帮它兜底了：
・VAE 提前把活干了：常见 Latent DiT 是在 8× 或 16× 下采样的 VAE 隐空间上只做很小的 P=2 patchify（只有 4 种相位），像素级高频细节和局部平移平滑已经被 VAE 里的多层小步长卷积消化掉了；
・自然图像频谱本身偏平滑（1/f² 衰减）加上随机裁剪增强，比离散文本（移一个 token 语义边界就跳变）宽容一些，代价主要是收敛变慢和容量浪费。

但只要把 VAE 拿掉、直接做大 patch 的 Pixel-space DiT（P=8 或 P=16），相位和边界问题立刻原形毕露。所以近两年的解法也都精准打在这几点上：比如用小步长 ConvStem / 层次化局部卷积替代单层大 stride patchify（如 HDiT）、用坐标隐式场替代线性 unpatchify（如 PixNerd）、或者在像素大 patch 下改用 x-prediction（如 JiT）来避开高维噪声里的相位与流形灾难。

所以你的直觉很准：大 patch 难练绝不光是「压缩太狠」，固定网格带来的 P² 相位开销和边界割裂是另一半很硬的账。

---
## 😀 默认助手 (7)

你这套拆解我基本认同，而且比我在上一轮回复里说的更完整。我先承认一处：**我之前说“DiT 的 patchify 结构上不存在相位问题”，这个说法只在“有损相位混合”这个意义上成立；如果“相位”指的是信号处理或等变性意义上的子块相位，那它确实存在，而且是一笔独立的、可量化的开销。** 你这轮把“同一数学根源”和“机制不同”两件事分得很清楚，我只想在其中补一个我认为不能丢的区分，再补几条 2026 年的证据。

---

## 一、数学上确实是同一个商群

把 1D 和 2D 写成同一个东西，会非常干净：

$$
\text{1D CSA:}\quad \phi = n \bmod s \in \mathbb{Z}/s\mathbb{Z}
\qquad
\text{2D patchify:}\quad \phi = (x,y) \bmod P \in \mathbb{Z}^2/P\mathbb{Z}^2
$$

前者有 $s$ 个相位，后者有 $P^2$ 个相位。两者都是**平移群对“压缩格”的商群**，本质上是同一个数学对象。你列出的 $P=2\to4$、$P=8\to64$、$P=16\to256$，正好就是这个商群的阶。

而“破坏平移等变性”的机制也完全同构：算子 $\mathcal{T}$ 满足

$$
\mathcal{T}(S_\delta x) \neq S_\delta \mathcal{T}(x), \qquad \delta \notin P\mathbb{Z}^2
$$

DiT 的 patchify 和 CSA 的分块压缩都满足这个不等式，区别只在一维用步长 $s$、二维用边长 $P$。所以**“同一个问题”这个判断是对的**，我不该用“结构上不存在”把它挡回去。

---

## 二、但有一个不能丢的区分：无损但破缺 vs 有损且破缺

这决定了它是“难学”还是“不可恢复”，也是我认为 1D LLM 那个问题**不能原样搬过来**的唯一理由。

| | DiT patchify | CSA 分块压缩 |
|---|---|---|
| 映射类型 | $W:\mathbb{R}^{P^2C}\to\mathbb{R}^d$，$d\gg P^2C$，**单射** | 块内 $m$ 个 key $\to 1$ 个，**多对一** |
| 块内相位 | 完整保留在 token 里（作为 $W$ 的不同列） | 被求和/池化**抹掉** |
| 相对位置代数 | PE 加在 patch 格点上，自洽 | RoPE 相位被混叠，$\langle q,\tilde k\rangle$ 不再是相对距离的函数 |
| 失效形态 | **容量/样本复杂度**：学得慢、平均质量降 | **信息不可逆**：无限容量也找不回块内位置 |
| 周期性 | 相对内容的 grid 对齐（可测） | 相对绝对位置的 residue（可测） |

写成公式更清楚。DiT：

$$
z_i = W\,\mathrm{vec}(x_{Pi:Pi+P}) + e_i
\quad\Longrightarrow\quad
\text{信息在 } z_i \text{ 里，只是“难解码”}
$$

CSA：

$$
\tilde k_j=\sum_{i\in\mathcal{W}(j)} a_i R_{\theta_i}k_i
\quad\Longrightarrow\quad
\sum_i a_i R_{\theta_i}k_i \neq R_{\bar\theta}\sum_i a_i k_i
\quad\Longrightarrow\quad
\text{信息与相位一起被加掉，}\textbf{不可逆}
$$

所以我的修正是：**同一根源，不同 regime。** 一个是“坏条件数”（ill-conditioned），一个是“降秩”（rank-deficient）。你说“不只是压缩率高”完全成立；我想补的是，剩下的那部分在 DiT 里主要表现为**条件数与归纳偏置**，在 CSA 里表现为**信息损失与代数破坏**。这个区分恰好解释了为什么 DiT 可以用工程手段绕开，而 CSA 只能靠减小 stride 缓解。

---

## 三、为什么 \(P^2\) 相位是“容量账”：patchify 的权重是 phase-specific 的

这一点值得单独说，因为它是你“网络要硬背 \(P^2\) 种对齐”那句的精确版本，也直接解释了后面所有解法为什么有效。

- **patchify**：$W$ 有 $P^2C$ 列，**每个子块偏移对应一组独立列**。也就是说，权重**跨相位不共享**：同一纹理落在偏移 $r$ 和 $r'$ 上，走的是完全不同的参数。
- **stride-1 卷积**：同一组滤波器在所有偏移上滑动，**权重跨相位共享**，因此天然等变。

$$
\#\text{phase-specific params (patchify)} \propto P^2C \cdot d
\qquad\text{vs}\qquad
\#\text{phase-shared params (conv)} \propto k^2 C \cdot d
$$

这就是 **HDiT / PixNerd / conv pixel-pathway 有效的根本原因**：它们把“跨相位不共享”换成了“跨相位共享”，再配一个小步长下采样（近似抗混叠）。你说的“小步长 ConvStem、层次化局部卷积、隐式场”，本质上都是在**把权重共享加回来**，而不是在减少压缩率。

---

## 四、几条 2026 年的证据（正好补强你的论点）

我查了一下，你点的三篇都对得上，而且有更直接的“自证”：

- **JiT**（`arXiv:2511.13720`，Li & He）：确实用 $P=16,32$ 的像素大 patch + x-prediction，原文说“predicting high-dimensional noised quantities can fail catastrophically”。但要注意：**JiT 把功劳归给流形假设（去噪目标在流形外），不是相位**。这点我建议校准一下。
- **`arXiv:2611.13120`（JiT + Late-Stage Pixel Refinement）**：这篇是**对你论点最直接的实证**。它明说 JiT “still suffers from reduced image quality **likely arising from modeling the image as a collection of large patches**”，然后加卷积 pixel-pathway，FID 从 2.34 降到 1.78。**这等于官方承认“大 patch 的损失”和“优化目标”是两件事**：x-prediction 打的是流形/优化那一半，conv 补的是 patch/相位那一半。
- **PixelU**（`arXiv:2606.27760`）：把 constant-channel 下采样直接称为 “**a natural low-pass filter**”，并把高频细节用 skip 直连。这就是抗混叠的语言。
- **`arXiv:2611.12852`（Patch-wise PCA）**：从带宽角度解释 $v$-prediction 为什么在像素大 patch 下崩，和“频谱/相位”是同一族解释。
- **PixNerd**（`arXiv:2507.23268`）、**HDiT**（`arXiv:2401.11605`）：都对得上你的描述。

所以“大家只是叫法不同”这个判断成立：**Shift-variance / Aliasing / Grid artifact / Texture sticking / Phase sensitivity，是同一个东西的五个名字。**

---

## 五、两条我想给你的框架加一点摩擦的地方

**1）VAE 是缓冲垫，但它自己也混叠。**
latent DiT 里 transformer 只看到 $P=2$ 的 4 种相位，确实被 VAE 的 8×/16× 卷积“预消化”了；但 VAE 的 strided conv 本身不做抗混叠，这正是 StyleGAN3 说的 **texture sticking** 和 latent 模型 tiling 伪影的来源。所以缓冲垫是**把相位问题从 transformer 转移到 VAE**，不是消掉。而且 1/f² 那个论点要小心：高频能量占比小，但**人眼对高频最敏感**，所以低能量的混叠成分反而最显眼。

**2）“平均分掩盖最差相位”这个方法论，还没被搬到 DiT。**
这是我觉得最值得做、也最干净的缺口。CSA 论文最狠的一招不是发现现象，而是**按 phase 分组报告 worst-case**。DiT 这边目前全是平均 FID。一个能直接分离“压缩率”和“相位开销”的实验是：

- 固定内容，整体平移 $\delta \in \mathbb{Z}^2/P\mathbb{Z}^2$，测 PSNR/FID 的**极差**而非均值；
- 预测：latent DiT（$P=2$，4 相）极差小；JiT（$P=16$，256 相）极差大；加 conv stem 后极差塌缩；
- 关键对照：把 hidden dim 拉到 $d\gg P^2C$（信息零压缩），如果极差**仍在**，就证明它是**等变性/容量**问题而非压缩率问题。

这个实验一做，“大 patch 难练 = 压缩太狠”这个说法就正式破产了。

---

## 六、一个统一观察：所有解法都是同一个动作

把三条线并排看，会发现 fix 是同一个：

| 场景 | 症状 | 修法 |
|---|---|---|
| StyleGAN3 | texture sticking | 抗混叠重采样（filtered up/down） |
| CSA / DeepSeek-V4.1 | phase sensitivity，period = stride | stride $4\to2$（周期变 2，没消） |
| DiT 大 patch | 网格接缝、高频错位 | 小步长 conv stem / 隐式场 / 层次化 |

**都是“让算子重新平移等变”**：要么加抗混叠滤波，要么把离散格换成连续坐标，要么把 stride 压到 1。差别只是工程上愿意付多少算力。V4.1 只把 stride 减半、周期从 4 变 2，恰好说明**只要还有固定边界，相位就不会消失**。这一点上 DiT 的 conv/隐式场路线其实比 CSA 的“减小 stride”更彻底。

---

## 小结

- **同源成立**：$\mathbb{Z}/s\mathbb{Z}$ 与 $\mathbb{Z}^2/P\mathbb{Z}^2$ 是同一个商群，都是“破缺平移等变”。
- **我修正一处**：DiT patchify 的相位问题不是“不存在”，而是**无损但破缺**（容量/条件数），不同于 CSA 的**有损且破缺**（信息/代数）。这个区分解释了为什么一边能靠架构绕开、一边只能减小 stride。
- **你的核心结论我完全同意**：大 patch 难练 = 压缩率 + \(P^2\) 相位容量 + 边界割裂，三者可分离；`arXiv:2611.13120` 对 JiT 的修补就是“两半”分离的实证。
- **还差一步**：把 CSA 的 worst-phase 评测方法搬到 DiT，用“零压缩 + 扫相位”的对照，把相位开销从压缩率里干净地扣出来。这是我目前看到最值得做的实验。

---
## 🧑‍💻 User

大patch的pixel dit 很容易有方格伪影，工程上如果不想大动骨架，最常用的几招止痛药就是：把单层无重叠线性 unpatchify 换成带 overlap 的小步长卷积头（或在 unpatchify 后面补一两层 3×3 轻卷积把跨边界相位抹平），或者在层间引入 shifted-patch / 局部窗口交互，别让高频细节死锁在固定网格边界上。

---
## 😀 默认助手 (7)

工程上确实就这几招，但我建议按“它们修的是哪一半”来归类；这直接决定了哪一招能止痛、哪一招只是把伪影挪到别处。

先给一个判据：网格伪影其实有四种，病因不同，药也不同。

| 症状 | 病因 | 对应的药 |
|---|---|---|
| **Blockiness / 方格感** | 各 token 独立解码，边界处不连续 | overlap 卷积头、去块滤波 |
| **Checkerboard 棋盘格** | 转置卷积核不能被 stride 整除 | 换成 resize-conv / pixel-shuffle |
| **Texture sticking（纹理粘在网格上）** | 算子不等变，相位锁死 | 抗混叠、加大感受野、数据增强 |
| **低频块状** | token 之间缺交互 | shifted window / 局部注意力 |

你说的三招里，前两招治“seam 和 blockiness”最准，第三招治“块状”，但对 texture sticking 只能缓解。下面按这个分开说。

---

## 一、overlap 卷积头：有效，但有两个坑

**机制是对的**：线性 unpatchify 是 $k=P$ 的零重叠反卷积，每个输出像素只由一个 token 决定，边界天然是硬缝。把 $k$ 拉到 $>P$，每个输出像素就同时吃进 2–4 个 token，缝被“加权平均”掉：

$$
y_{o} = \sum_{i:\, o \in \mathrm{supp}(i)} W[o - P i]\, z_i
$$

**坑 1：别直接用大核转置卷积。** $k \not\equiv 0 \pmod P$ 时会引入 checkerboard（Odena 2016 的经典结论），本来想治方格，结果换来棋盘格。而且 $k=2P$ 的代价是 $4\times$ 的反卷积 FLOPs，$P=16$ 时是 $k=32$，很不划算。

**更好的等价写法**：

```text
pixel_shuffle(P)  →  2~3 层 depthwise 3×3（残差）
```

- pixel-shuffle 就是 $k=P$ 的线性 unpatchify，**天然无 checkerboard**，而且可以拿原来的线性层权重直接初始化；
- 后面接 3 层 3×3，感受野已经到 $7\times7$，跨边界覆盖和 $k=2P$ 差不多，参数和算力却低一个量级；
- 用 depthwise/可分离，高分辨率下几乎免费。

**坑 2：这只是“平滑”，不是“恢复”。** 转置卷积的权重仍然按输出偏移索引，**跨相位依旧不共享**，所以它没有恢复等变性，只是把 seam 的幅度压下去。真正要恢复相位，得靠下面第三节或骨架改动。

> 顺带一个初始化技巧：如果不想从零训头，把卷积头初始化成“pixel-shuffle $+$ 恒等”，再 fine-tune，能保住预训练模型的先验。

---

## 二、3×3 后置卷积：当低通滤波器用，但别全图糊

补一两层 3×3 本质是学一个低通（截止约 $1/3$ cycle/px）。它能抹平缝，但会一起糊掉真实高频，**锐度和伪影是直接 trade-off**。

三个更省的做法：

1. **残差式去块（deblocking）**：只让卷积预测“边界修正量”，再残差加回，让主体保持锐利。视频编解码里的 H.264 deblocking / SAO 就是这套思路——**只滤边界，不碰内部**，可以直接借鉴成“按 token 边界的 mask”来加权卷积。
2. **可学习的抗混叠**：BlurPool 式的固定低通 + 可学习残差，比纯 3×3 更可控。
3. **只在低噪声段开**：伪影在最后几步最重。`arXiv:2611.13120` 就是“只在去噪最后 20% 开 pixel-pathway”，FID 2.34 → 1.78——**成本几乎为零，效果却很大**，这个 schedule 值得直接抄。

---

## 三、shifted-patch / 局部窗口：治的是 encoder，不是 decoder

这里要区分清楚，否则容易白忙：

- **shifted window / 局部注意力**改善的是 **token 表示的连续性**（encoder 侧），让相邻块的特征别各说各话；
- 但**输出缝是 decoder 侧的**，即使注意力把特征抹平了，线性 unpatchify 照样在固定格上切开。

所以：

- shifted 招数单独用，能减轻“低频块状”，但**去不掉硬缝**，得配卷积头；
- 而且 **shift 半个窗口只覆盖两种相位**，要覆盖全部 $P^2$ 种，要么做 $P$ 次 shift（太贵），要么干脆用重叠/连续表示；
- 实现上注意：shift 了 token 格，**PE 也得跟着 shift**，wrap-around 和对齐类条件（文本-图像、参考图）要一起处理，不然会引入新的错位。

---

## 四、为什么这些招在 DiT 合法、在 CSA 不合法

这是上一轮那个区分的直接工程推论：

- DiT patchify 是**单射**，相位信息**还在 token 里**，所以一个感受野够大的卷积头**理论上能把相位解出来**——这是合法的“补丁”。
- CSA 的块内池化是**多对一**，相位已经被加掉了，你在输出端再加卷积/平滑，**只能糊，找不回来**。

所以“加个卷积头”对 DiT 是治本（信息还在），对 1D 压缩注意力只是治标。这也是为什么 DiT 社区可以用轻量工程手段绕，而 DeepSeek 只能去动 stride。

---

## 五、两个更便宜、我更推荐的招

1. **随机亚 patch 偏移增强**
   训练时随机裁剪/平移，**偏移量不取 $P$ 的倍数**。这让模型见过全部 $P^2$ 种相位，**直接压低相位专门化**。零架构改动，最便宜。很多 pixel DiT 的 crop 恰好都对齐到网格，等于白送了这个 bug。

2. **shift-and-average（测试时相位集成）**
   推理时把图平移 $\delta \in \mathbb{Z}^2/P\mathbb{Z}^2$ 各跑一遍再平均。$P^2$ 次前向很贵，但它有一个额外好处：**可以当诊断工具**——如果 shift-average 之后方格消失，就证明伪影是 phase-locked 的，不是容量不够。$P=2$ 时只要 4 次，完全可接受。

---

## 六、按成本排序的最小 checklist

1. **免费**：unpatchify 改用 pixel-shuffle 初始化；确认没用 $k \not\equiv 0 \pmod P$ 的转置卷积；训练 crop 偏移随机化。
2. **便宜**：pixel-shuffle 后接 2–3 层 depthwise 3×3 残差；只在低 $t$ 段激活。
3. **中等**：可学习抗混叠 + 边界残差去块；stem 换成小步长 conv（HDiT 式）。
4. **结构性**：层次化 token 合并 / 局部窗口 / shifted 分支；或直接上隐式场解码（PixNerd）。
5. **重来**：减小有效 stride、连续坐标表示。

一句话：**“卷积头”治缝、“shifted”治块、“抗混叠 + 偏移增强”治相位锁定**——三者别互相替代。你要是不想动骨架，第 1–2 档基本能把方格压到肉眼可接受，但**texture sticking 那种“纹理粘在格子上”的相位锁死，卷积头救不了**，只能靠增强或改骨架。

---
## 🧑‍💻 User

我记得有在最后面换成mlp来解决伪影的
主要有两类「把最后线性层换成 MLP」的做法：

1. 坐标神经场 MLP（典型代表是 PixNerd 这类 Neural Field Decoder）
标准 DiT 最后一层只是单层 Linear(D → P×P×3)，靠线性组合硬凑 P×P 个像素，很难画好斜边和子块里的复杂高频相位。
PixNerd 把它换成了一个吃局部坐标 (dx, dy) 和 patch token 的非线性 MLP（类似隐式神经场），按连续坐标逐点把像素解码出来，不仅能把块内锯齿和方格感压下去很多，还顺带支持任意分辨率解码。

2. 更深的 Per-Patch MLP / 轻量 Pixel Refiner
也有不少 pixel DiT 直接把单层线性投影换成多层非线性 MLP（带 SiLU/GELU 和 AdaLN），或者在 unpatchify 之后接极轻量的 pixel-level MLP / 局部注意力做精修。

不过这里有个工程上很实用的细节：如果 MLP 完全是「每个 patch 独立算自己的、不看邻居 token」，那它主要解决的是块内非线性表达不够的问题；要彻底根除跨 patch 边界接缝，最好让坐标 MLP 对相邻 patch 的 token 做一下双线性插值再解码（类似 LIIF），或者在最后补一层极轻的 3×3 卷积做跨边界融合，效果会干净非常多。

---
## 😀 默认助手 (7)

对，这条路是对的，而且我认为它是“不动骨架”里最划算的一档。但我想把它拆成三条**互不替代**的轴，否则很容易调了半天发现只修了一半。

| 轴 | 修什么 | 代表做法 | 修不了什么 |
|---|---|---|---|
| **容量** | 块内非线性表达（斜边、子块内复杂图案） | 深层 per-patch MLP + AdaLN | 跨 patch 接缝 |
| **连续性** | 边界跳变（seam / blockiness） | 坐标场 + 邻块 token 插值（LIIF） | 表征层的相位专门化 |
| **等变性** | texture sticking、相位锁死 | 抗混叠 / 小步长 stem | 解码器本身的表达上限 |

你最后那句“独立算自己的 MLP 只解决块内非线性”，说的正是**容量轴和连续性轴不是一回事**。下面把它形式化一下。

---

## 一、接缝消失的充要条件：conditioning 必须空间连续

设解码器是 $f(z_i, \delta)$，$\delta\in[0,P)^2$ 是块内坐标。在边界处，$\delta\to P^-$ 用的是 token $i$，$\delta\to 0^+$ 用的是 token $i+1$：

$$
\lim_{\delta\to P^-} f(z_i,\delta) \;\overset{?}{=}\; \lim_{\delta\to 0^+} f(z_{i+1},\delta)
$$

- **per-patch MLP**：左边只看到 $z_i$，右边只看到 $z_{i+1}$，两个 MLP 是**同一个网络但输入不同**，所以除非训练恰好把两边拟合得一样，否则**一般不等**。非线性越强、表达越锐利，这个跳变反而可能越明显。
- **LIIF 式插值**：把 conditioning 换成 $\tilde z(\delta)=\sum_{j\in\mathcal{N}} w_j(\delta)\,z_j$，$w_j$ 是双线性权重。因为 $\tilde z(\delta)$ 在空间上**连续**，而 $f$ 是连续函数，所以复合后**自动连续**。

$$
\tilde z(\delta)\ \text{continuous} \;\Longrightarrow\; f(\tilde z(\delta),\delta)\ \text{continuous}
$$

这就是为什么“插值邻块 token”比“加深 MLP”更治本：**你修的是输入，不是函数**。

三种拿到连续性的方式，数学上是同一个要求：

1. **让 conditioning 连续** → 双线性/重叠 gather（LIIF）；
2. **让解码器看多个 token** → 卷积 / 局部注意力；
3. **让输出基重叠** → overlap 反卷积。

选一个就行，但**至少要选一个**，纯 per-patch MLP 三个都没选。

---

## 二、两个容易踩的坑

**坑 1：per-patch MLP 可能让缝更明显。**
这是反直觉但很常见的现象：块内变清晰了，边界两侧“各自都很自信”，跳变更锐利。如果你换了 MLP 之后 **块内变好、方格变重**，那就直接确诊：问题是连续性，不是容量。这个现象本身就是个很好的诊断信号。

**坑 2：普通 MLP 有 spectral bias，会变成“偷偷低通”。**
ReLU/GELU MLP 天然偏向低频（Tancik 2020）。你以为是“非线性解码器”，实际可能是在用一个学出来的低通把缝糊掉——缝没了，锐度也没了，等于绕了一圈回到 3×3 卷积。两个补救：

- 给 $(\delta_x,\delta_y)$ 加 **Fourier features / 位置编码**，或换 SIREN 类周期激活；
- **把 MLP 做成残差**：保留原来的线性 unpatchify 作 skip，MLP 只学增量。这样高频有线性通路兜底，MLP 负责画细节，谱偏置的伤害小很多。

```text
x_patch = Linear(D → P²·3)(z)        # 原来的线性头，作 skip
x_nf    = MLP( Fourier(δ), z̃(δ) )     # 坐标场，学增量
x       = x_patch + x_nf
```

---

## 三、工程上我实际会这么搭（LIIF 那套 + 一点卷积）

```text
1. z̃(δ) = 双线性 gather 邻域 token        # 让 conditioning 连续
2. 输入 = [ z̃(δ), Fourier(δ), δ_local ]   # δ_local = cell decoding，别省
3. h = MLP(·)  (2~4 层, 宽度 64~128)
4. x = pixel_shuffle_linear(z) + h         # 残差，保高频
5. x = x + DWConv3x3(x)                    # 最后一层轻卷积，压 C0 的折点
```

两个细节值得强调：

- **`δ_local`（cell decoding）千万别省。** LIIF 的消融里，双线性 + cell decoding 明显好于双线性不给相对坐标——因为双线性权重只告诉你“在格子里的比例”，不告诉你“在格子里的绝对偏移”，高频相位信息不够。这一点很多人抄 LIIF 时漏掉。
- **最后一层 3×3 不是为了再糊一次**，而是修双线性带来的 **C1 不连续**（一阶导在格子边界跳变 → Mach band）。双线性只保证 C0，视觉上还会有“淡淡的格线”，补一层轻卷积就干净了。

---

## 四、成本和实现

- 坐标场要对每个像素算一次，$P^2$ 次/token。$P=16$ 就是 256 次/token，听起来吓人，但它是**全图并行的稠密 MLP**，实际就是一个 per-pixel 的 1×1 卷积（conditioning 在块内广播），FLOPs $\approx HW\cdot d_{\text{mlp}}$。宽度压到 64–128 完全可接受。
- 双线性 gather 是 4 邻域，几乎免费。
- 如果 $P$ 特别大，可以“低分辨率算场 + 一次卷积上采样”，但那就把网格又请回来了，慎用。

---

## 五、一个回扣

这招在 DiT 上成立、在 CSA 上不成立，原因还是那个：**patchify 是单射，相位信息还在 token 里**，所以一个有足够表达力、且 conditioning 连续的解码器**理论上能把相位解出来**。CSA 的池化是多对一，你在输出端接什么 MLP 都只是在糊。

所以这条路的本质不是“换个更强的头”，而是：**在一个信息还在的表示上，用一个连续的映射把它铺回像素。** 这也解释了为什么 PixNerd 这类能同时拿到“压伪影”和“任意分辨率”——它把离散网格假设从解码器里拿掉了。

---

## 六、怎么验证你修对了

1. **只换 per-patch MLP、不插值** → 块内变好、缝不变或变重 ⇒ 确诊连续性缺失。
2. **加双线性 + cell decoding** → 缝大幅下降 ⇒ 连续性修对了。
3. **再加 3×3** → 格线（Mach band）消失 ⇒ C1 补上了。
4. **最后扫相位**：把图平移 $\delta\in\mathbb{Z}^2/P\mathbb{Z}^2$，看 PSNR 极差。如果极差仍大，说明**表征层**的相位专门化还在，光靠解码器救不回来，得上增强或改骨架（这正好接回上一轮那个实验）。

一句话总结你的判断：**MLP 治容量，插值治连续性，卷积治折点，抗混叠治相位锁死**——四件事，别指望一个 MLP 全包。
