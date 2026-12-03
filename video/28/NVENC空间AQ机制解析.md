# NVENC空间AQ机制解析

## 🧑‍💻 User

nvenc的Spatial AQ到底是什么机制，开启之后我发现低码率下假设屏幕一半区域文字滚动另一半静止不动，aq strength拉高话会发现那不动的一半屏幕也会模糊，这是正常现象吗（都是p3 present+2pass half res+no bframe+no lookahead）？

---
## 😀 默认助手 (7)

## 结论：正常现象，不是 bug——而且原因和大多数人的直觉正好相反

你看到的“静止的一半也跟着糊”完全符合 NVIDIA 对 Spatial AQ 的**官方定义**。关键在于：**NVENC 的 Spatial AQ 和 x264 的 psy-AQ 方向相反**——它会把 bit 从高细节区域抢走，分给平坦区域，而不是用来保护细节。

---

## 1. Spatial AQ 到底在做什么

NVIDIA NVENC Programming Guide §8.5.1 原文：

> Spatial AQ mode adjusts the QP values based on spatial characteristics of the frame. Since the **low complexity flat regions are visually more perceptible to quality differences than high complexity detailed regions, extra bits are allocated to flat regions of the frame at the cost of the regions having high spatial detail.** Although spatial AQ improves the perceptible visual quality of the encoded video, the required bit redistribution results in PSNR drop in most of the cases.

拆开讲三件事：

- **粒度**：驱动在编码 pass 里按块（MB/CTU 级，具体粒度未公开）算一个 QP offset，叠加在 Rate Control 给出的帧级 QP 之上，每块的差分会以 `cu_qp_delta` / `mb_qp_delta` 写进码流。
- **方向**：低方差（平、纯色、渐变、大片背景）→ **降 QP、加 bit**；高方差（文字、边缘、纹理）→ **升 QP、减 bit**。这跟 x264 的 `aq-mode=1/2`（保护细节/暗部、饿死平坦区）是**反的**。NVIDIA 的假设是“人在平坦区更容易看出带块/banding”，这在摄像头拍天空时成立，在屏幕内容文字上就不成立。
- **强度**：`aqStrength` 1（最温和）~15（最激进），**未设置时由驱动自动选择**；FFmpeg 里 `-aq-strength` 默认 8，并且官方文档写明它**只在 `-spatial-aq 1` 时生效**。

<details>
<summary>为什么“强度拉高”会让静止区遭殃：零和再分配 + 关键帧冻结（点开）</summary>

**a) AQ 是零和再分配**

帧/GOP 的 bit 预算由 RC 定死，AQ 只是改变块间分配：

$$\sum_i R_i(QP_i + \Delta QP_i) \approx R_{\text{target}}$$

所以“某块变好”必然对应“另一块变差”。`aqStrength` 越大，$\Delta QP$ 的动态范围越大，两块之间的差距越极端。

**b) “静止”不等于“低复杂度”**

你那半屏如果放的是文字/UI/表格，它的**空间方差很高**（大量高频边缘）。Spatial AQ 完全不看时间维度——它不知道这块静止不动，只知道“这块很难编”，于是判定为“可以省 bit”，`QP ↑`。

**c) 损伤是在 IDR 打进去的，然后在 P 帧被“冻住”**

这是最关键的一环：

1. IDR/I 帧整帧 intra 编码，AQ 的 QP map 全量生效 → 静态那半的文字边缘被高 QP 削掉高频（模糊 + ringing）。
2. 之后的 P 帧，静态区域被 ME 找到零运动完美匹配 → **skip 直接复制参考帧**。它复制的是“已经被削过的参考帧”，糊是嵌在参考里了。
3. 更糟的是**正反馈**：参考帧已经糊了，编码器想把细节补回来需要大量 bit，而 QP（进而 $\lambda$，$\lambda \propto 2^{(QP-12)/3}$）越高、skip 的 RD 代价 $J = D + \lambda R$ 越便宜 → 编码器更倾向于继续 skip → 细节永远补不回来。
4. 于是**整个 GOP 期间这半屏一直糊**，直到下一个 IDR 重新洗牌。

所以你观察到的“越拉高越糊”是单调的、稳定的、不会自愈的——这正好是 IDR 冻结模式的指纹。

**d) 你给的那串参数，一个都帮不上忙**

| 参数 | 对这件事的影响 |
|---|---|
| `p3` | 只是 preset（ME/分区/搜索深度），不影响 AQ 的 QP map |
| `2pass half res`（multipass 低分辨率第一遍） | **只喂 RC 的复杂度统计**，AQ 是编码 pass 里用 CUDA 在全分辨率输入上算的，两者不相干 |
| 无 B 帧 | 帮助不大。B 帧的价值是整体码率效率，无 B 时同码率下 IDR 更惨，反而放大问题 |
| 无 lookahead | 帮助不大。没有前视就不会有自适应 IDR/自适应 B，也无法让 temporal 类分析拿到未来帧；但 spatial AQ 本身**不需要** lookahead，所以它照样按上面的逻辑做事 |
</details>

---

## 2. 先花 3 分钟自证，确认是不是 AQ

<details>
<summary>两个实验就能定位（点开）</summary>

**实验 A：只看第一帧**

```bash
ffmpeg -i in.mp4 -frames:v 1 -c:v hevc_nvenc -preset p3 -rc constqp -qp 24 -spatial-aq 1 -aq-strength 15 out_idr.hevc
```

单独输出一帧 IDR，对比 `-spatial-aq 0`。如果静态半屏在这一帧就已经糊了 → 100% 是 intra 阶段的 AQ QP map 干的，后面的 P 帧只是“保鲜”。

**实验 B：强度扫描，看是否单调**

固定码率+固定 GOP，只改 `-aq-strength 1 / 4 / 8 / 12 / 15`，截取静态半屏同一个 crop 做对比。单调恶化 = AQ；非单调或有突变 = 另有原因（比如 RC 在抢预算、或 split-frame encoding 介入）。

**实验 C：确认参数真的生效**

`-aq-strength` 在不加 `-spatial-aq 1` 时是**完全无效**的（FFmpeg 文档明确写了作用条件是 spatial-aq enabled）。有些 GUI 会把这两个选项拆开放，容易只改了强度没开开关。
</details>

---

## 3. 怎么调（按性价比排序）

<details>
<summary>方案清单（点开）</summary>

**① 屏幕内容直接关掉 Spatial AQ（首选）**

```bash
-c:v hevc_nvenc -preset p3 -spatial-aq 0
```

纯文字/UI/表格场景，NVENC 的 spatial AQ 的设计前提（平坦区更敏感）不成立，它在客观上就是在拿你的文字细节去换背景的平滑度。真要开，对 text 内容实测一般 **1~4** 就到底了，8 以上基本是净损失。

**② 用 `-qmax` 给 AQ 上钳制**

AQ 的 per-block offset 是在 RC 的帧级 QP 之上叠加的，把上限压住能限制它把细节砸烂的程度：

```bash
-qmin 18 -qmax 30
```

代价是总码率不变的前提下，滚动文字那半会更惨——但至少损失是“均匀分布”而不是“整块冻糊”。这是取舍，不是免费午餐。

**③ 试试 Temporal AQ —— 这条正好对症**

NVIDIA 文档 §8.5.2 说 temporal AQ 干的事是：

> adjusting QP for regions which are **constant or have low motion across frames but have high spatial detail**, such that they become **better reference for future frames**.

字面意思就是“给静止但高细节的区域多分 bit，让它成为更好的参考帧”——精确命中你静止的那半屏。它和 spatial AQ 的偏好方向相反，所以可以试着 **spatial AQ 调低 + temporal AQ 开**：

```bash
-spatial-aq 1 -aq-strength 3 -temporal-aq 1
```

注意两个坑：temporal AQ 会让 GOP 内帧大小波动变大（I/P 偏大、B 偏小），严格 CBR / 单帧 VBV 场景要慎用；它走 CUDA 预处理，要查 `NV_ENC_CAPS_SUPPORT_TEMPORAL_AQ`。另外 `aqStrength` 只作用于 spatial，temporal 没有强度旋钮。

**④ 放开 B 帧 / lookahead（如果延迟允许）**

伤害集中在 IDR。同码率下，B 帧 + lookahead + `b_ref_mode middle` 能把整体编码效率提上来，IDR 分到的相对预算更宽裕，AQ 造成的绝对损伤就小。你现在是极低延迟配置（无 B、无 lookahead），这是在用质量换延迟——如果场景不是硬实时，这是最划算的一档。

**⑤ 别指望换 preset 或 multipass 解决**

p1~p7、`multipass` 的档位都不会改 AQ 的 QP map。要改 QP map 只能改 AQ 本身或钳 QP 范围。
</details>

<details>
<summary>一个容易被忽略的额外嫌疑：Split Frame Encoding（点开）</summary>

如果你实际用的是 `-tune ll` 或 `-tune ull` + `p3`，且**帧高 ≥ 2112**（比如 4K），驱动会在多 NVENC 显卡上**自动启用 Split Frame Encoding**（把帧切成水平条带分给多个 NVENC 并行），而你那张 preset 表里 LL/ULL 的 p1~p4 都是 “Yes”。NVIDIA 自己写得很直白：*"Though the feature improves the encoding speed it degrades quality."* 这会带来横向条带状的画质不均匀，容易被误认成 AQ 的问题。

用 `-tune hq`（或干脆不指定 tune，走驱动默认 HQ）时 p3 不会触发 SFE，可以排除。
</details>

---

## 一句话总结

> NVENC Spatial AQ = “按空间方差把 bit 从高细节块搬给平坦块”。你静止的那半屏如果是文字/UI，就是高细节块，它被判定为“该省”；叠加“静止区在 P 帧被 skip 冻结、IDR 损伤不可逆”的机制，就越拉强度越糊。**这是设计行为，不是故障。** 对屏幕内容，spatial AQ 基本都是负收益；想保细节就关它或压到 3 以下 + `-qmax` 钳制，想专门救静止细节就靠 temporal AQ（NVIDIA 文档里它就是为这个场景写的）。

Sources: [NVENC Video Encoder API Programming Guide §8.5](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvenc-video-encoder-api-prog-guide/index.html) · [FFmpeg Codecs — nvenc](https://ffmpeg.org/ffmpeg-codecs.html#nvenc)

---
## 🧑‍💻 User

为什么游戏画面可以感觉到色块情况（avc/hevc）显著改善（复杂运动部分倾向于模糊、高频部分震铃而不是大面积量化色块

---
## 😀 默认助手 (7)

## 一句话

你看到的不是“多了 bit”，而是**错误的形状变了，并且更明显的问题被修好了**：色块（blocking/banding）是**平坦区的低频/DC 量化误差**，而 NVENC Spatial AQ 恰好把 bit 集中到平坦区；剩下的 bit 缺口落在高方差区，那里的误差被硬截断成**高频损失 + Gibbs 振铃**——也就是模糊和振铃。游戏画面是这种“错误形状置换”收益最大的内容类型。

---

## 1. 色块为什么会“显著改善”

### 1.1 色块的主要成因是平坦块的低频误差

H.264/HEVC 的量化步长：

$$q = 2^{\frac{QP-4}{6}}$$

在一个**平坦块**里，真实信号的标准差 $\sigma$ 远小于 $q$：相邻块的真实 DC 几乎相同，但量化把它们各自拉到不同的 $q$ 台阶上，重建后就是**平台状色阶**。当 $q$ 大到跨越若干 JND 步长时，边界台阶就可见，观感就是“大面积量化色块 / banding”。

关键点：**色块不是“detail 区 bit 不够”造成的，而是“平坦区的 DC 和低频被量化得太粗”造成的。**这两件事的成因完全不同。

### 1.2 Spatial AQ 的 bit 资金流向正好覆盖第一个原因

回看 NVIDIA 那句原文：*“extra bits are allocated to **flat regions** of the frame at the cost of the regions having high spatial detail.”*

QP 降低 6，$q$ 减半，平台阶跃的幅度约减半；QP 降 12，$q$ 降到 1/4。天空、雾、单色墙面、bloom 光晕这类区域，原本是 banding 的主要来源，进入 AQ 后 DC 和低频 AC 被保留下来，梯度连续了，平台就消失了。

### 1.3 色度 4:2:0 会进一步放大这种感觉

“色块”在观感上主要来自**色度**：chroma 是 4:2:0 子采样，一个 chroma 样点对应 2×2 的 luma，因此色块在视觉上的**面积会翻倍**，而且人眼对**亮度**的对比敏感度远高于**色度**，banding 在色度上表现为“大片同色但边缘有硬台阶”，最容易被注意到并觉得难以接受。

AQ 的 offset 作用在 luma QP 上，再通过 `qp_cb_offset`/`qp_cr_offset` 与 HEVC 的 chroma QP 映射表传递到色度。因此保护平坦 luma，同时会保护平坦 chroma；色块减少得比亮度伪影减少更明显。

<details>
<summary>为什么游戏画面的“平坦区”特别多、特别典型（点开）</summary>

- 天空盒、雾、体积光、bloom 光晕、DOF 焦外：**渐变型平坦**，是 banding 的天然放大器
- 大面积纯色材质、低多边形墙面、UI/HUD 底板
- 后处理链（color grading、tonemap）把原本 16bit 的渲染结果压到 8bit，**人为制造出 banding 的雏形**，编码器再踩一脚就明显可见
- 反过来：这些区域的**空间方差极低**，AQ 的 activity 判据一眼就把它们标成“该加 bit”

也就是说，游戏画面里“最容易被看出色块的地方”和“AQ 最愿意给 bit 的地方”高度重合，这一重合很少出现在自然视频里（真实拍摄的天空 hmm，其实也有，但游戏多得多）。
</details>

---

## 2. 为什么 bit 被抢走的那部分变成“模糊 + 振铃”，而不是“块”

这里有五个机制叠加，每个都在把“块状误差”改造成“平滑的频域误差”。

<details>
<summary><b>(a) 高方差区相邻块的 DC 本来就不同 → 没有可看的边界阶跃</b>（点开）</summary>

块效应之所以“块”，是因为**块边界两侧重建值出现不一致的台阶**。这需要两个条件：真实信号在边界两侧近似相等 + 量化让它们分叉。

在复杂纹理/高运动区，信号本身在块内就在剧烈变化，边界两侧的真实 DC 差值远大于量化误差本身。误差被淹没在信号里，**没有形成阶跃**，因此不呈现块状。误差表现为能量缺失，视觉上就是“糊”。
</details>

<details>
<summary><b>(b) 硬截断 = 砖墙低通 → 强边缘周围 Gibbs 振铃</b>（点开）</summary>

量化会把 $|c| < q/2$ 的系数**直接压成 0**，这是一个**硬截止**（brick-wall）而非平滑衰减。对含强边缘的变换块，硬截止会在空间域产生 Gibbs 过冲/下冲，幅度大致是边缘跳变的 5~10% 量级。

这解释了为什么“高频部分震铃”：游戏的强边缘是**合成出来的干净锐边**（HUD 文字、几何轮廓、高光边缘、镜面反射线），对比度高、宽度窄，正是最擅长激发振铃的信号形态。而且 HEVC 的变换块可以到 32×32，振铃会被摊开得**更宽但幅度更低**——看起来像“边缘周围一圈灰色的晕”，而不是整齐的方块格。
</details>

<details>
<summary><b>(c) 高 QP 下编码器会主动选择“大块 + 少系数”的平滑解</b>（点开）</summary>

这是最容易被忽略的一条：高 QP 时 RD 优化会倾向于：

| 决策 | 高 QP 下的选择 | 视觉后果 |
|---|---|---|
| 变换尺寸 | 32×32（HEVC）/ 8×8 满块（AVC） | 误差在更大范围内摊平 → 平滑坡而非小块格 |
| 预测模式 | 大块 DC / planar 帧内预测 | 平台 → 但被 planer 变成渐变 |
| 残差 | 只剩 1~2 个低频系数 | 整体亮度被校正，纹理全丢 → 糊 |
| 分区 | 大分区 + skip/merge | 直接抄预测块，细节不再更新 |

所以“高 QP”的结果不是“把图像切成很多方块”，而是“**用少量低频系数去逼近一个复杂块**”——这个逼近的最优解天然就是平滑的。
</details>

<details>
<summary><b>(d) 去块滤波和 SAO 会按 QP 均值自动加强，恰好作用在 AQ 抬 QP 的地方</b>（点开）</summary>

HEVC/AVC 的 in-loop deblocking 判据里，滤波强度由**边界两侧 QP 的均值**决定：

$$Q_{P,\text{avg}} = \frac{Q_{P,P} + Q_{P,Q} + 1}{2}$$

AQ 让高方差区 QP 升高 → 该区域边界 $Q_{P,\text{avg}}$ 升高 → **去块滤波自动变强** → 边界被抹得更狠。也就是说 AQ 抬 QP 的同时，还“激活”了专门消除块效应的滤波器，两者叠加，块效应几乎不可能显现。

再叠加 HEVC 的 SAO（band offset 正是为对抗平坦区 banding 设计的），色度/亮度的平台跳变又被修一遍。

这解释了为什么**HEVC 的观感比 AVC 更偏“涂抹”**：HEVC 有更大的 CTU/变换 + SAO + 更强的去块，天生把误差推向“平滑”这一侧；AVC 在低码率下更容易残留 8×8 网格感。
</details>

<details>
<summary><b>(e) 运动区会“累积式”变糊——和静态区的“冻糊”机理不同</b>（点开）</summary>

上一轮聊过静态区是 **IDR 打进去 + skip 冻结**。运动区是另一套：

1. 复杂运动 → ME 匹配差 → 残差大 → 但 QP 被 AQ 抬高 → 残差被粗量化
2. 重建 = 预测（已糊的参考帧）+ 粗糙低频校正 → **参考帧本身在恶化**
3. 下一帧又基于这个更糊的参考 → 误差沿时间**滚动累积**

但注意：这种累积在视觉上是“运动模糊/柔化”，因为每一帧的运动补偿把前帧的糊**沿着运动轨迹搬运**，形成连续拖影，而不是每帧独立的方块闪烁。人眼对运动中的连续拖影有极强的容忍（真实摄像机的运动模糊就是这个样子），但对**每帧位置固定的硬边色块**极其敏感。这是“改善能被感觉到”的感知学基础。

顺带说：你现在**没有 B 帧**，复杂运动区的预测质量本来就弱于有 B 的场景，残差更大、更依赖粗量化——这也让“糊”比“块”更容易成为主导伪影。
</details>

---

## 3. 为什么眼睛判定这是“改善”（而 PSNR 通常变差）

把两类误差的“感知价格”列出来就一目了然：

| 误差形态 | 典型位置 | 感知价格 | 原因 |
|---|---|---|---|
| 平坦区平台/色块 | 天空、雾、墙面 | **极高** | 大面积、空间连续、静止，视觉系统专门检测这种低频不连续 |
| 平坦区 banding | 渐变、bloom | **高** | 同上，且色度 4:2:0 放大 |
| 纹理丢失（糊） | 草地、粒子、布纹 | **低** | 纹理掩蔽：复杂纹理自身就在降低掩蔽阈值 |
| 运动区模糊 | 复杂运动 | **极低** | 运动掩蔽 + 与真实运动模糊同构，大脑判定“正常” |
| 边缘振铃 | 锐利轮廓 | **中低** | 只在强边附近、幅度有限，且常被“锐利感”误认成清晰 |

NVIDIA 自己写得很直白：

> Although spatial AQ improves the perceptible visual quality of the encoded video, **the required bit redistribution results in PSNR drop in most of the cases.**

所以：

- **PSNR / VMAF 分数可能下降**，尤其 PSNR（它不建模掩蔽效应）
- **主观观感显著上升**（尤其游戏这种“平坦区权重极高、动态内容掩蔽极强”的素材）
- 这就是为什么 NVIDIA 建议“PSNR 评测时应该关掉 AQ”

---

## 4. 为什么是“游戏”特别吃这一套，而上一轮的屏幕文字却吃亏

同一个机制，两种结果，差别只在**内容的方差分布**：

| 素材 | “平坦区”占比 | “高细节区”是什么 | AQ 的净效果 |
|---|---|---|---|
| 游戏画面 | 极高（天空/雾/材质/后处理） | 高频噪声状：粒子、TAA 抖动、细节纹理、动态模糊——**感知上可丢弃** | **大赚**：救回了最明显的色块，损失几乎不可见 |
| 桌面 / 文字 / UI | 中等（背景） | 锐利的小字号笔画——**感知上不可丢弃**（信息载体） | **亏**：色块本来就不明显，损失直接落在“能不能看清字”上 |
| 自然视频 | 中（天空、皮肤） | 细节纹理 + 胶片颗粒 | 小赚（颗粒也是可丢弃的） |

换句话说：**AQ 的“高价错误”和“低价错误”在你这两种素材里，正好是反过来分配的。** 游戏里被牺牲的是“本来就不该花 bit 的东西”（抖动噪声、颗粒、快速运动中的纹理），屏幕上被牺牲的是“唯一重要的东西”（文字笔画）。

<details>
<summary>还有一个隐藏加分项：源端的 dither / grain 其实是 AQ 的“免费燃料”（点开）</summary>

现代游戏渲染链几乎一定带 dither（8bit 输出的 TAA 抖动、film grain、噪声化 bloom）。这些是**高频、零信息量**的信号，但会显著抬高块的 activity 估计。

结果就是：AQ 把这些“假细节”判成高方差、抢走它的 bit——**这正是最优决策**，因为它确实一分钱信息都不值。反过来说，如果你玩的游戏 grain 很重，AQ 的收益会比你想象的还大一点。

同样的逻辑也解释了为什么“胶片颗粒重的电影”开 AQ 观感不错：颗粒是最廉价的 bit 消耗品。
</details>

---

## 5. 实操：怎么把这套机制用到最满，以及在哪停

```bash
# 游戏 / 高帧率动态内容：AQ 是正收益，可以开到中高
-c:v hevc_nvenc -preset p5 -tune hq \
  -spatial-aq 1 -aq-strength 8 \
  -qmin 16 -qmax 34 \
  -bf 3 -b_ref_mode middle -rc-lookahead 20

# 桌面 / 文字 / 代码 / 直播带聊天框：AQ 是负收益，关掉或压到 1~3
-c:v hevc_nvenc -preset p5 \
  -spatial-aq 0
```

几点判断依据：

1. **`aq-strength` 的甜点通常低于你的直觉。** 8 是默认值，但对游戏已经偏激进；超过 10 之后，平坦区的收益进入边际递减（banding 已经消失），而高细节区的损失是线性的——净收益可能反转。自己做 6/8/10/12 的扫描。
2. **用 `-qmax` 给“低价错误”封顶。** AQ 会无节制地抬高高方差区的 QP，把“可接受的糊”推成“结构崩溃”。封住上限后，扁平区的改善基本不受影响（它靠的是 QP 下调）。
3. **想验证是不是 AQ 干的**：找一段纯渐变天空的静止镜头，数一下色阶台阶数量（`-spatial-aq 0` vs `1`）；再找一段草丛近景，看高频能量（`ffmpeg -vf "signalstats"` 或直接目视）。两个方向的变化应该是**反向**的——如果同向，说明另有原因（比如 RC 在改整体 QP 而不是 AQ 在重新分配）。
4. **量化评测选 SSIM / VMAF，别用 PSNR。** PSNR 会把 AQ 的收益判成损失，因为它假设误差均匀分布、无视掩蔽。

---

## 回到你的两个观察

- **“色块显著改善”** = AQ 把 bit 移到了平坦区，$q$ 减半，DC/低频被保住，加上 4:2:0 色度连带被救，banding 源头被掐掉。
- **“复杂运动糊、高频振铃而不出块”** = 高方差区的误差在信号里被淹没（没有边界阶跃可看）+ 硬截断系数的 Gibbs + 大变换块/DC 预测的平滑最优解 + 去块滤波按 QP 均值自动加强 + 运动掩蔽。**块效应需要“平坦 + 边界 DC 分叉”才能出现，而这恰恰是 AQ 现在重点保护的区域。**

一句话收尾：**AQ 并没有减少错误总量，它只是把错误从“视觉系统专门盯着的低频不连续”搬到了“视觉系统主动忽略的高频缺失”。** 游戏画面在这笔交易里是赚的；文字画面是亏的——同样是 15 档强度，一边是免费的，一边是致命的。
