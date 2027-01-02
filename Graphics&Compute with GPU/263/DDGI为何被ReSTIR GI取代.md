# DDGI为何被ReSTIR GI取代

## 🧑‍💻 User

为什么ddgi最开始是rtxgi1.0 方案，但是被弃用了（restir gi），这玩意不是本质就是把积分倒过来算吗

---
## 😀 默认助手 (7)

## 先说结论

你的直觉对了一半：**确实是同一个积分**，但 DDGI 失败的原因并不在于“积分方向”，而在于它给出的**表示**：为了能缓存，它把积分结果截断成了一张很粗的表；而且这种截断哪怕采样数趋近无穷，偏差也不会消失。ReSTIR GI 做的工作，是不预积分、直接把样本本身当缓存对象。

（顺带纠正一个事实：RTXGI 2.0 在 2024 年去掉 DDGI 后，实际引入的是 **NRC + SHaRC**（world-space radiance cache）；ReSTIR GI 位于 **RTXDI 2.0** 中。这两件事属于同一次方向调整：放弃 irradiance probe grid。）

---

## 一、同一个积分，截断位置不同

两边要算的都是：

$$L_o(x,\omega_o)=\int_{\Omega^+} f_r(x,\omega_i,\omega_o)\,L_i(x,\omega_i)\cos\theta_i\,\mathrm{d}\omega_i$$

**DDGI 的做法是把结果压进一张表**：每个 probe $p$ 存一张默认 $8\times8$ 的 octahedral irradiance 图，另存 $16\times16$ 的 mean/mean² 深度图；着色时对周围 8 个 probe 插值，再用 Chebyshev 上界做可见性加权：

$$E(p) \;\approx\; \Pi^{\text{oct}}_{8\times 8}\!\left[\int_{\Omega^+} L_i(p,\omega)\cos\theta\,\mathrm{d}\omega\right]$$

**ReSTIR GI 的做法是不压**：一条 BRDF 采样的光线打到的次级表面，被当成一个“光源样本”存进 reservoir；它在像素和帧之间按权重 $\hat p/p$ 重新采样：

$$w_i=\frac{\hat p(y_i)}{p_i(y_i)},\quad W=\sum_i w_i,\quad y^* \sim w_i,\qquad \mathbb{E}\big[\hat p(y^*)W\big]=\int \hat p$$

差别在于：**前者把积分结果投影到一个低阶函数族上，后者只在样本池里重新选择样本。** 所以前者天然带有不可消除的偏差，后者只要权重计算正确，就能收敛到路径追踪的真实结果。

---

## 二、DDGI 的三处硬截断（都是永久偏差）

| 截断 | 具体做法 | 后果 |
|---|---|---|
| **角度** | 每 probe 只存 $8\times8$ octahedral map（约 64 texel 铺满球面，角度分辨率约 25°–45°） | 小面光源、窄高光、接触阴影全被抹平；GI 只剩“朝哪侧亮一点”程度的方向性；等效于极低阶 SH 的效果 |
| **空间** | 固定世界空间 grid，8 个 probe 插值 | 网格尺寸卡死场景尺度；泄漏光、probe 落进几何、网格 popping；需要额外做 relocation / classification 打补丁 |
| **可见性** | 用 mean/mean² 深度 + Chebyshev 不等式求**上界** | 这只能给出“最坏情况下的漏光概率上界”，并非真实可见性；因此薄墙漏光、柔和假接触阴影是结构性的，并非调参问题 |

可以形式化地说：即使你给它无限采样、无限时间，它收敛到的也不是 $E$ 本身，而是 $E$ 在“$8\times8$ octahedral、grid、Chebyshev”这三个投影算子的像，$\Pi E \ne E$。

再加一条：**多 bounce 通过 probe 反馈自己完成**（读取上一帧的 probe irradiance 来给二次命中着色），每串一次就再叠加一层角度截断误差，还要另外做能量归一化。

---

## 三、非误差层面的问题其实更致命

- **它名字里就写着 diffuse**。存的是 irradiance，用余弦核卷过一遍，光泽和反射根本用不上。2020 年以后对引擎的要求是：同一笔 GI 预算要同时支持漫反射和镜面反射，而 DDGI 天生做不到。
- **成本尺度不随屏幕变化**：probe 数 × 每 probe 光线数，随**场景体积**变化。大开阔世界会导致网格爆炸、内存爆炸；小室内场景又会造成浪费。ReSTIR 的成本 $\propto$ 像素数，并且天然“哪热闹算哪里”。
- **与现有管线不一致**：RTXDI 已经实现了 ReSTIR DI，再叠加 GI 只需要增加一个 reservoir 和同一套邻域偏移、时间复用机制；DDGI 则需要一套独立的 compute pass、octahedral 打包、texture array 和每像素 8 次查表，相当于一条单独的渲染流程。

---

## 四、“倒过来算”这个直觉对在哪

对在两点，但都不是“积分方向”：

1. **采样域的转置**：DDGI 是“**方向压粗、空间铺细**”（每个空间点一个很糊的方向函数）；ReSTIR 是“**方向留全、空间交出**”（一条完整路径，复用靠像素×历史帧组成的重采样池）。究竟是哪一维做粗、哪一维做细，两者正好互换。
2. **累积与选择的差别**（这一点更有意思）：DDGI 把 $N$ 个样本平均进一个缓存项，也就是 accumulate 之后必然要 compress，而 compress 就要选一个有限的基；ReSTIR 则从 $M$ 个候选里**按权重选出一个**。选不需要基——reservoir 能携带任意复杂的样本，只要能算 $\hat p$ 和 $p$，因此它能做到无偏，也能支持任意 BSDF；根源就在这里。

所以更准确的说法是：**差的在于“积分之后要不要压成一个低阶表示”，而不是“积分朝哪个方向”**。

---

<details>
<summary><b>五、ReSTIR 的代价（不是白来的）</b>——点开看</summary>

- 每个像素都需要一条 path tracing 射线，成本 $\propto$ 像素数；而 DDGI 每像素只需 8 次纹理采样。
- reservoir、历史 buffer 和 motion vector：运动时有 lag/ghosting，disocclusion 时需要回退处理，还有 reservoir 拒绝采样带来的能量损失。
- 它自己也有偏差：RTXDI 的 known issues 里明确写着 ReSTIR PT 的 spatial pass 有 bias；Jacobian 用 G-buffer 近似、次级表面被当成 Lambertian（所以焦散基本无法解析）、低 roughness 的镜面上要 MIS 混回原始信号。
- 因此仍然需要 denoiser。

</details>

<details>
<summary><b>六、DDGI 没死，死的是那个“表示”</b>——点开看</summary>

- RTXGI v1.x 的 DDGI 已被移到独立归档仓库 `RTXGI-DDGI`；2.0 官方原话是“replacing traditional probe-based irradiance caching with a **world-space radiance cache**”。
- 注意用词：仍然保留**世界空间缓存**这个想法，只是内容换了——从“余弦积分后、角度截断的 irradiance”改成“带方向的 radiance 样本”（SHaRC；`SHARC_ENABLE_SH_ENCODING` 还能再加一点方向编码），并且是**配合重采样**使用的（RTXDI 的 cache resampling，默认传播深度 2）。
- 便宜、视角无关、能多视角复用（VR 双眼）、不需要逐像素光追、与 denoiser 解耦——这些优点在移动、主机和低端设备上依旧有吸引力。Unity APV 那一类 SH probe 也是同一个思路，并没有被淘汰。

</details>

**一句话**：DDGI 死于“用一个被三处截断的函数去近似积分结果”，并非死于“缓存”；ReSTIR 赢在“不预积分、保留完整样本、在时空样本池里做重要性重采样”，而非把积分倒过来算。

---
## 🧑‍💻 User

DDGI：噪声低，但有空间偏差，所以它很便宜，为什么DDGI不需要重型时空降噪器

---
## 😀 默认助手 (7)

## 一句话

**DDGI 的降噪器就是它自己的表示。** 噪声在**世界空间的探针缓存**里被抹掉（长时间 EMA + 解析插值核），而不是在**图像**上被后处理掉。屏幕空间降噪器贵（贵在 G-buffer、运动矢量、几何一致性判断、时域拒绝），DDGI 根本不做这些——它直接用“糊”换掉了“噪声”，而且糊得心甘情愿，因为它的信号本来就是低频的。

---

## 1. 噪声不在像素里，在缓存里

这是最关键的一点。逐像素路径追踪的观测量就是像素颜色本身，$N=1$ 时方差直接出图，所以噪声是**图像域白噪声**，只能靠空间/时域邻域去猜。

DDGI 的观测量是探针里的 irradiance 值，而像素颜色是**确定性插值**：

$$L(x)=\frac{\sum_{j\in\mathcal{N}(x)} w_j\, E(p_j)}{\sum_j w_j}$$

没有任何随机数、没有重要性采样、没有 reservoir。**像素处的方差是 0。** 方差只存在于探针那 64 个 texel 里——一个比像素少几个数量级的自由度集合。于是“降噪”这件事被搬到了缓存空间去 amortize，而且没人要求它锐利。

---

## 2. 世界空间缓存 → 重投影是恒等映射

这条是被低估的免费午餐。屏幕空间时域复用（TAA / ReSTIR 的 temporal pass / 任何降噪器）之所以“重”，全在于那个 **motion vector 重投影**：

- 像素会动、会遮挡（disocclusion）、会视差，重投影是不可靠的
- 于是要 rejection、要 clamp history、要修 ghosting
- 有效历史只能攒 8–32 帧
- **摄像机一转，屏幕上所有像素同时失效**

DDGI 的缓存原点是**世界空间固定点**。重投影算子就是单位阵，不存在遮挡问题：

```
E_probe ← mix(E_probe, E_frame, α)      # α 典型 0.05–0.2，等效历史 5–20+ 帧
```

- 不需要 motion vector
- 不需要 disocclusion 回退
- **摄像机旋转完全不造成任何失效**
- 可以随便攒，`stale`/`hysteresis` 参数手动调

**这是“降噪器”最贵的那一块，DDGI 的花费是 0。**

---

## 3. 空间滤波核是解析的、免费的

DDGI 的“spatial filter”就是那个 8 探针三线性 + octahedral 双线性。它等价于一个**宽度巨大的、无 edge-stopping 的 fixed bilateral**——但代价是几次纹理 fetch。

对比屏幕空间降噪器为什么必须重：
- 它的核必须**自适应**（沿法线/深度/亮度剪裁），否则跨边缘糊掉
- 所以它需要 G-buffer、法线、深度、motion vector、方差估计、甚至网络
- 它的核还必须**时域不稳定地重算**，每次都在赌

DDGI 不需要判断“哪里该糊”——它**全程都糊**，而且这个“糊”是几何一致的、temporally stable 的。

---

## 4. 它的信号本来就是低频的：bias 就是降噪器

$$E(p)\approx \Pi^{\text{oct}}_{8\times8}\Big[\int_{\Omega^+}L_i(p,\omega)\cos\theta\,\mathrm{d}\omega\Big]$$

- 余弦核卷积 → 天然低通
- 8×8 octahedral → 角分辨率 ~25–45°
- 8 探针插值 → 再低通一层

这三层下来，**噪声所在的频谱位置，信号本来就是空的**。所以你可以无限地糊而不损失信息——降噪器想做的“在保信号前提下压噪声”，在 DDGI 里退化成“随便糊”。

**换句话说：它不是“噪声低所以不需要降噪器”，而是“它把会带噪声的那部分信号先扔掉了”。** 噪声低是 bias 的副产品，不是省下来的红利。

---

## 5. 自由度、方差、无重尾

- **未知数少**：探针数 × 64 × 3 通道，比 1080p 像素少几个数量级；同样光线预算摊到每个自由度上，样本多得多
- **采样是 QMC/低差异序列**（螺旋/固定方向），误差更像 smooth bias 而非 white noise
- **无重尾**：irradiance 积分里 $\cos/\pi$ 有界、没有多 bounce 乘性 throughput → **没有 firefly**，不需要 clamp
- **自适应分配**：variability（探针 irradiance 的相对标准差）驱动的分层更新，等于“离线渲染的自适应采样”，而且决策点只在探针层面，非常便宜
- 插值把 8 探针 × 4 texel ≈ 32 个独立样本平均 → 再掉一层方差

---

## 6. 它换到的是什么（以及代价）

| | 屏幕空间路径追踪 | DDGI |
|---|---|---|
| 噪声在哪 | 像素（图像域白噪声、重尾） | 探针 texel（低频、有界） |
| 重投影 | motion vector，脆弱 | 恒等映射，免费 |
| 空间核 | 必须自适应的 bilateral + G-buffer | 固定三线性，free |
| 时域历史 | 8–32 帧，受遮挡限制 | 几十帧，无限增长 |
| 失效模式 | 噪声 | **漏光 / 糊 / lag / probe popping** |
| 可调性 | 噪声只能靠“糊一点” | bias 是确定的，参数能压 |

**这就是 bias-variance 的交换：DDGI 用 bias 把 noise 买到零。** 代价是漏光、没有接触阴影、没有高光——一旦你想要高频，噪声立刻回来，就得配重型降噪器了。

---

<details>
<summary><b>反证：什么时候 DDGI 也“需要”降噪器</b>——点开看</summary>

- DDGI 的 specular/高光扩展没法做——因为存 radi­ance 的高频，方差就回来了
- **RTXGI 2.0 换成 SHaRC / NRC 之后就必须配降噪**：SHaRC 每个体素只存一个 radiance 样本（不是低阶函数），噪声立刻出现；NRC 还得拿网络去学方差。RTXDI 系列一直带 NRD。
- 规律很清楚：**缓存的内容从“低阶函数”变成“单个样本”，噪声就回来了，降噪器也就回来了。**

</details>

---

**所以“便宜”不是被“低噪声”解释的，而是被“低维低秩”解释的**：DDGI 算的是一个几千自由度的低通场，总光线数只有逐像素路径追踪的百分之一量级，每像素只做 8 次纹理 fetch，而它愿意付出的代价就是——糊。
