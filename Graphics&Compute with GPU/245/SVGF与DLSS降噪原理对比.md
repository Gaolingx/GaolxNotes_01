# SVGF与DLSS降噪原理对比

## 🧑‍💻 User

查了下资料，REBLUR 与 RELAX 不同，它并不依赖多轮方差引导的 À-trous 作为主要空间重建方式。能不能用画图工具讲解传统svgf/nrd（relax/reblur/sigma）和新的dlssrr denoiser的工作原理，我想知道TemporalFilter/Spatial Filter里面到底都做了什么（先思考下比如History Validation怎么防止坏sample传播 历史拒绝条件有哪些 antilag怎么解决的 temporal权重怎么混 spatial滤波里面几何信息怎么来 方差估计历史重建怎么做 À-trous 多尺度滤波中滤波核干了什么 新一代神经网络降噪器优势等等，最后总结传统denoiser 的设计更偏向用时间稳定性和空间模糊换取低噪声，而新一代更重视根据局部信号和历史可信度决定应该保留多少信息）
你可以对照 NVIDIA NRD v4.18.1 的 RELAX、REBLUR 源码以及原始 SVGF 论文、RTXPT的GitHub主仓。

---
## 😀 默认助手 (7)

你的判断是对的。我把 10 张图直接画在浏览器页面里了（上面依次是图①～⑩，页面可上下滚动）。我核对了 NRD 的 `master`（版本 4.18.1，2026-11-25，`Include/NRD.h` 里 `NRD_VERSION_BUILD 1`）与 `v4.18.0` tag 的源码；4.18.x 中 `Shaders/` 已经扁平化到仓库根目录。同时对照了 SVGF 2017 原论文的 Falcor 参考实现 `Source/RenderPasses/SVGFPass`，以及 RTXPT 1.9 的 `Docs/Design.md`、`Rtxpt/ProcessingPasses/DenoisingGuidesBaker.hlsl`。

先给结论：

- **RELAX** 是 SVGF 的直系后代：12-tap 历史验证、8-bit `historyLength`、二阶矩方差、`HistoryFix`、`HistoryClamping`、`AntiFirefly`，然后多轮 **À-trous**；方差直接参与空间滤波的亮度权重。
- **REBLUR** 确实不是靠 À-trous：它是 **accumSpeed + 多 pass Poisson blur（PrePass/Blur/PostBlur）+ 独立 TemporalStabilization**；没有把逐像素 variance 喂给空间核；重点在 specular **virtual motion**（hit distance、curvature）。
- **SIGMA** 是阴影/半透明专用：penumbra 大小决定 Poisson 模糊半径，历史默认只有 5 帧。
- **DLSS RR** 是另一条路线：不是“更好的 SVGF”，而是把 radiance + guides + motion vectors 一起送进一个神经网络，**denoise 与 upscale 一次完成**，历史可信度由训练得到。

---

## 1. 总览：显式滤波 vs 学习式重建（图①）

传统 SVGF/NRD 的逻辑是显式的概率模型：

- 输入是 noisy irradiance + G-buffer（depth、normal、roughness、material ID、hit distance）+ motion vectors；
- 重投影 → 历史验证 → 时间 EMA → HistoryFix 补冷启动 → 空间滤波 → 亮度稳定/anti-lag；
- 目标是把 Monte Carlo 方差压下去，同时尽量不跨边；代价是模糊、滞后/拖影、参数多。

DLSS RR 的逻辑是学习式重建：

- 输入是 noisy radiance + 一组 guide buffers：diffuse albedo、specular albedo、normal、roughness、depth、主 motion vectors、specular motion vectors（由 hit distance 推导的镜像反射点）；
- 单个网络内部处理时间反馈，直接输出 denoised + upscaled；
- 从离线高 spp 真值学习“该信历史多少、该保留多少高频”；单模型替代 AO/GI/阴影/反射多个手工 denoiser；代价是黑盒、需要 RTX/Tensor Core、可能 hallucinate。

---

## 2. SVGF：时间 + moments + 方差引导 À-trous（图②）

SVGF 的时间滤波：

$$n=\min(32,n_{\text{prev}}+1),\qquad \alpha=\max(\alpha_{\min},1/n)$$

$$m_1\leftarrow \mathrm{lerp}(m_1,L,\alpha_m),\qquad m_2\leftarrow \mathrm{lerp}(m_2,L^2,\alpha_m)$$

$$\sigma^2=\max(0,m_2-m_1^2)$$

重投影验证在 Falcor 里非常直白：

- 屏幕外直接拒绝；
- depth 偏差满足 $|z-z'|/(\mathrm{fwidth}_z+10^{-2})>10$ 就拒绝该 tap；
- normal 偏差满足 $\|n-n'\|/(\mathrm{fwidth}_n+10^{-2})>16$ 就拒绝；
- 4 个 bilinear tap 分别判定，有效的重新归一化；全无效时用 3×3 cross-bilateral 尝试找回；仍无 → `historyLength=0`，$\alpha=1$，当前样本权重 1。

空间滤波的 edge-stopping：

$$w_z=\exp\!\left(-\frac{|z_c-z_p|}{\phi_z\|\Delta x\|}\right),\quad \phi_z=\mathrm{fwidth}_z\cdot step$$

$$w_n=\mathrm{saturate}(n_c\cdot n_p)^{\phi_n}$$

$$w_l=\exp\!\left(-\frac{|L_c-L_p|}{\phi_l\sqrt{\sigma^2}}\right),\quad \phi_l=\phi_{\text{color}}\sqrt{\sigma^2}$$

$$w=w_z w_n w_l,\qquad \hat c=\frac{\sum w c}{\sum w},\qquad \hat\sigma^2=\frac{\sum w^2\sigma^2}{(\sum w)^2}$$

关键直觉：**方差大 → $\phi_l$ 大 → 容忍更大的亮度差 → 更敢 blur；方差小 → 亮度一差就拒绝 → 保边。** 方差本身用 $w^2$ 归一化，是“加权平均的方差”公式。

---

## 3. 时间滤波：History Validation、权重、Anti-lag（图③④）

### 3.1 History Validation 想解决什么

核心不是“有没有 motion vector”，而是**每个 tap 是否仍然落在同一表面、同一分布上**。坏历史不能直接进入 EMA，否则会通过时间累积反复复制。

按源码归纳，拒绝/降权条件有这些：

1. **有效域**：屏幕外、sky tile、`denoisingRange` 之外、`gResetHistory`、split-screen、checkerboard 当前帧无数据。
2. **重投影失败**：surface MV 重投影越界；specular 的 virtual motion 重投影失败。
3. **表面不一致**：plane distance 超过阈值、normal 夹角/背面、material ID 不匹配、roughness 不匹配（spec）。
4. **footprint 无效**：taps 全无效 → 硬 reset；部分有效 → 只对有效 tap 归一化，并同时缩短历史。
5. **specular 置信度不足**：VMB（virtual motion）的 hit-distance 一致性、prev-prev normal/roughness、曲率/视差过大 → 降低 `virtualHistoryAmount`，必要时 fallback 到 surface motion。
6. **局部统计不符**：亮度超过局部 mean ± σ 范围 → color box clamp / history reset / firefly suppressor。

源码细节：

- **SVGF**：4-tap bilinear；depth 用 fwidth 10σ，normal 16σ；无效 tap 丢弃；可 3×3 bilateral 找回；`n≤32`。
- **RELAX**：`loadSurfaceMotionBasedPrevData` 检查 12 个 CatRom tap + 4 个 bilinear tap；plane distance 阈值 = `disocclusionThreshold × frustumSize × slopeScale`，slopeScale 在掠射角更严格（`lerp(0.05, 1, NoV)`）；还要过 material ID、backface 法线；**12 个全 valid 才允许 CatRom**，否则用有效 bilinear tap 的自定义权重。`footprintQuality < 1` 时 `historyLength *= sqrt(footprintQuality)`，避免“1 个有效 tap 假装 30 帧历史”。
- **REBLUR**：2×2 surface footprint + 2×2 virtual footprint；8-bit `fbits` 记录每个 tap 的遮挡有效位；normal 阈值约 `cos(89°)`（小 parallax 略放宽）；spec 用 hit-distance、roughness、parallax、prev-prev 置信度；`surfaceHistoryConfidence` 与 `virtualHistoryConfidence` 分别限制两条历史。

为什么能防止坏 sample 传播：**无效 tap 根本不参与插值；部分有效时重新归一化并缩短历史；置信度低时 `maxFrameNum = maxAccum × confidence` 下降，新样本权重大；clamp 把历史能量压回局部分布；仍不符就 reset。** 坏历史要么进不来，要么只能占很小权重（图③）。

### 3.2 Temporal 权重怎么混

通用形式：

$$c_t=(1-w)h+w c_{\text{current}},\qquad w=\frac{1}{1+N}$$

- **SVGF**：$N=\min(32,N+1)$，$\alpha=\max(\alpha_{\min},1/N)$；颜色和 moments 用各自的 α。
- **RELAX**：`historyLength` 是 8-bit（0..255），默认上限 30 帧/0.5 s；慢历史

  $$\alpha_{\text{slow}}=\max\!\left(\frac{1}{N_{\max}+1},\frac{1}{\text{historyLength}}\right)$$

  fast history 默认 6 帧；颜色和二阶矩用同一 α；每个 À-trous pass 把 `historyLength` 减 1。
- **REBLUR**：`accumSpeed` 6-bit 分别存 diff/spec（0..63），默认上限 30 帧；`nonLinear = 1/(1+accumSpeed)`；还有 `GetAdvancedNonLinearAccumSpeed` 的收敛参数（默认 `s=1, b=0.2, p=0.8`）；fast history 6 帧；roughness 高时走 responsive accumulation，临时减少累积帧数。
- **SIGMA**：history 3-bit（0..7），默认只稳 5 帧（0.084 s）；`historyWeight = h/(1+h)`。

### 3.3 Anti-lag 怎么解决

问题：历史与当前差异大时继续用长历史 = **拖影/滞后**；差异阈值太小 = 历史不断被打断 = **闪烁/噪点**。所以 anti-lag 不是简单“缩短历史”，而是用局部统计量检测 mismatch，再连续地 clamp / 加速 / reset，避免硬切换。

- **SVGF**：最简单，$\alpha_{\min}$ 给历史权重设下限，代价是仍有轻微滞后。
- **RELAX `HistoryClamping`**（独立 pass）：
  1. 用 5×5 邻域求 responsive/fast history 的 mean、σ（YCoCg 每通道），构造 `color box = mean ± kσ`（默认 `fastHistoryClampingSigmaScale=2.0`），并用中心 fast history 扩展上下界；
  2. 把 slow history 钳进 box，得到 clamping factor；
  3. **history acceleration**：沿 fast/slow 的颜色差方向把 slow history 向当前 noisy 输入推，推进量 ∝ clamp 程度（默认 `accelerationAmount=0.3`），并限制不能越过 noisy 输入，防过冲；
  4. **history reset**：若 $|L_{\text{slow}}-L_{\text{noisy}}|$ 超过空间 σ + 时间 σ，则按比例 lerp 回 noisy（默认 `spatialSigmaScale=4.5`、`temporalSigmaScale=0.5`、`resetAmount=0.5`）；
  5. 二阶矩修正：$M_2 \mathrel{+}= L_{\text{out}}^2 - L_{\text{old}}^2$。
- **REBLUR `ComputeAntilag`**：TA 里比较 history luma $h$ 与当前局部分布 $a$，先算 σ；再算归一化差异 $d$，`antilag = 1/(1 + d·accumSpeed/magic)`（mode 2），历史权重再乘 antilag。随后 `TemporalStabilization` 用 5×5 luma moments 再钳一次：$L_{\text{history}}\to \mathrm{clamp}(\text{mean}\pm\sigma\cdot\text{scale})$，乘 `stabilizationStrength` 后与当前帧再 lerp；另有 firefly suppressor 限制 luma 相对 history 的增长。
- **SIGMA**：history 先 clamp 到 $[m_1-\sigma,m_1+\sigma]$；`antilag = 1 - sqrt(|ΔL|)`；`historyLength *= antilag`。

---

## 4. 空间滤波：几何信息、方差、HistoryFix、À-trous（图⑤⑥）

### 4.1 空间滤波里的几何信息从哪来

不是额外的“几何 pass”，就是 G-buffer + 相机矩阵现算：

- 用 `viewZ` 和像素 UV 通过 `gFrustum`/`gUnproject` 重建 view-space/world-space 位置（RELAX 的 `GetCurrentWorldPosFromPixelPos`、REBLUR 的 `Geometry::ReconstructViewPosition`）；
- **plane distance**：$\left|\langle X_s-X_c,N_c\rangle\right|$，即 sample 到“中心像素切平面”的距离；RELAX 的 À-trous 用硬阈值 `gDepthThreshold * viewZ`（默认 0.003），REBLUR 用 `planeDistanceSensitivity=0.02` 的平滑权重；
- **normal**：$N_c\cdot N_s$ 的夹角/幂次；
- **roughness**（spec）、**hit distance**（决定反射 lobe 的物理尺度与 specular virtual motion）、**material ID**（`CompareMaterials`，默认 `minMaterial` 4）；
- spec 还要把 view vector 一起用于法线权重（`GetSpecularNormalWeight_Atrous`），因为高光 lobe 对视角敏感。

### 4.2 方差估计与历史重建

- **SVGF**：颜色和 $m_1,m_2$ 各自 EMA；$\sigma^2=\max(0,m_2-m_1^2)$；$n<4$ 时用 7×7 cross-bilateral 空间 moments（方差 ×4/n）；À-trous 前 3×3 Gaussian 预滤波；滤波时方差按 $w^2/(\sum w)^2$ 传播。
- **RELAX**：TA 直接存“颜色 + 二阶矩 $L^2$”；À-trous 输出
  $$\hat c=\frac{\sum w c}{\sum w},\qquad \hat\sigma^2=\frac{\sum w^2 M_2}{(\sum w)^2}$$
  并作为方差使用；spec 若采样为 0 且重投影置信度低，会注入 `specularVarianceBoost`（默认 0）；亮度权重 $\phi_l=\phi_{\text{Lum}}\sqrt{\hat\sigma^2}$（diff 2.0 / spec 1.0）。
- **REBLUR**：没有把 variance 传给空间核；`TemporalStabilization` 在 5×5 邻域算 luma mean/σ，只用于 anti-lag 和 history luma clamp；空间核用 plane/normal/roughness/hitT/accumSpeed 的权重。
- **HistoryFix**：当 RELAX `historyLength ≤ historyFixFrameNum`（默认 3）或 REBLUR `accumFrame < 3` 时，给刚 disocclude/刚 reset 的像素补历史：
  - RELAX：稀疏 5×5 cross-bilateral；步长 `r = round(14/(1+historyLength))`，约 3～7 px；权重 = plane + normal（diff 用 $(\max(0.01,N_c\cdot N_s))^8$；spec 用 spec normal + roughness）+ material；不加亮度权重；结果写入 fix buffer，下一次 `HistoryClamping` 把它当 responsive history 拷回 slow history 并跳过 clamp。
  - REBLUR：稀疏 5×5（跳角），stride 随帧数增大；权重 = material + normal + plane + hit distance + `(1 + accumSpeed)`；修完再做 anti-firefly 与 fast-history variance clamp。
  
  它不是 inpainting，只是用小邻域空间加权给冷启动像素“种”一段初始历史，减少第一帧噪点/闪烁；如果几何权重失误会把邻域结构吸进来。

### 4.3 À-trous 核到底在干嘛

- SVGF：5×5 binomial 核（1D `[1,4,6,4,1]/16`），5 个 level，`step = 1,2,4,8,16`，总支撑约 ±62 px。
- RELAX：3×3 Gaussian（中心 0.44198²≈0.1953、边 0.1233、角 0.0778，和=1），`step = 1<<i`，默认 5 pass，最多 8 pass（2–8 clamp）。
- 每一步：
  - 权重 = `kernel × edge-stopping`（plane / normal / roughness / 亮度 / material），都以**中心像素**为参考，再归一化；
  - 小 step 去高频噪声；step 翻倍产生“洞”并在大范围取样（dilation），相当于无降采样的金字塔；
  - 几何/亮度权阻止跨边；方差大 → 亮度容忍大；大 step（>4）加随机偏移减小 ringing；
  - 每 pass `historyLength - 1`（RELAX）；最后一 pass 写输出。
- 为什么快：每 pass 固定小核，用 step 翻倍获得大感受野，复杂度是 $O(kN)$，不是 $O(r^2N)$。

REBLUR 的对比（图⑥下半）：

- 8-tap Poisson disk（`g_Special8`），rotator 每帧/每像素旋转；MirrorUv + Gaussian 权重；
- 半径由 `hitDistFactor`、`nonLinearAccumSpeed`、`roughness`、`maxBlurRadius`（默认 30）决定；spec 还按 lobe angle 截断；spec 用 world-space bent reflection basis，diffuse 可用 screen-space；
- pass：PrePass（可选，默认 30/50 px）+ Blur + PostBlur（radius ×2、fraction ×0.5），是**半径缩放**，不是 step 翻倍的 À-trous；
- 权重：plane / normal / roughness / hit distance / material / gaussian / `minHitDistanceWeight`；**没有 variance 项**；luma 稳定在独立的 `TemporalStabilization` 里做。

---

## 5. 源码级流水线与默认值（图⑦⑧）

<details>
<summary><b>展开：RELAX / REBLUR 的 Dispatch 顺序与默认参数</b></summary>

**RELAX**（`Source/Relax.cpp`）：

`ClassifyTiles → HitDistReconstruction → PrePass → TemporalAccumulation → HistoryFix → HistoryClamping → [Copy → AntiFirefly] → À-trous ×5 → SplitScreen`

- PrePass：可选 8-Poisson 预模糊（diff 30 / spec 50 px），也为 spec 找 `hitDistForTracking`；
- TA：SMB 12-tap CatRom / 4-tap bilinear + VMB；`historyLength` 0..255；存 color + 二阶矩；fast 6 帧；输出 spec reprojection confidence；
- HistoryFix：`historyLength ≤ 3` 时稀疏 5×5；
- HistoryClamping：5×5 fast-history 均值/σ → color box；acceleration / reset；二阶矩修正；
- AntiFirefly：3×3 RCRS（邻域 min/max luma，越界就替换成最近端）；
- À-trous：3×3 Gaussian，step 1,2,4,8,16…；亮度权重 `exp(−ΔL/(φL√var))`；最后 pass 写 out。
- 默认：30 帧/0.5 s、fast 6、`historyFixFrameNum=3`、`atrousIterationNum=5`、`phiL` 2.0/1.0、`lobeAngleFraction=0.5`、`roughnessFraction=0.15`、`fastHistoryClampingSigmaScale=2.0`。

**REBLUR**（`Source/Reblur.cpp`）：

`ClassifyTiles → HitDistReconstruction → [PrePass] → TemporalAccumulation → HistoryFix → Blur → PostBlur → TemporalStabilization → SplitScreen`

- PrePass：可选 8-Poisson（diff 30 / spec 50 px）；
- TA：`accumSpeed` 0..63（diff/spec 各一）；8-bit `fbits` 记录 2×2 surface / 2×2 virtual 遮挡位；SMB + VMB；virtual motion 用 hitDist + curvature；fast history；firefly suppressor；
- HistoryFix：`accumFrame < 3` 时稀疏 5×5；
- Blur / PostBlur：8-tap Poisson；半径 f(hitDistFactor, nonLinearAccumSpeed, roughness, maxBlurRadius)；PostBlur radius ×2、fraction ×0.5；
- TemporalStabilization：5×5 luma moments → antilag + history luma clamp + stabilizationStrength。
- 默认：`maxAccumulatedFrameNum=30`、fast 6、`historyFixFrameNum=3`、`maxBlurRadius=30`、`minBlurRadius=1`、prepass 30/50、`historyFixBasePixelStride=14`、`fastHistoryClampingSigmaScale=2.0`。

**SIGMA**（`SIGMA_TemporalStabilization.cs.hlsl` / `SIGMA_Blur.cs.hlsl`）：`historyLength` 3-bit、默认稳 5 帧（0.084 s）；5×5 moments → σ；2×2 plane 验证、4 tap 全 valid 才 CatRom；history clamp 到 $[m_1-\sigma,m_1+\sigma]$；`antilag=1−√|ΔL|`；空间上先 dense 5×5 Gaussian、再 sparse Poisson，模糊半径由 **penumbra** 大小决定；权重含 backface、plane distance、`saturate(penum/estimatedPenumbra)`；两个 pass（FIRST_PASS=1/0）。

</details>

---

## 6. DLSS RR：接口、训练与优势（图⑨）

RTXPT 1.9 里的实际接线（`Docs/Design.md` + `DenoisingGuidesBaker.hlsl`）：

- 路径分解最多 3 层（shadow/diffuse/specular 等）；每层的 guides 按 throughput 混合成一套；**depth 和 motion vectors 不能混合，取 dominant layer**；DLSS-RR 只跑一次，而 NRD 是每层一个实例再合成。
- 输入颜色 = delta-path radiance + 每层 noisy radiance 求和；guides：diffuse albedo、specular albedo、normal、roughness、depth、main MV、spec MV；spec MV 由主 pass 记录的 specular hit distance 求镜像反射点，再投影到上一帧；还做 5×5 的 specHitT 邻域预滤波。
- DLSS-RR 通过 Streamline 调用，**denoise + upscale 一次完成**（render resolution → display resolution），D3D12 下可与下一帧 path tracing 异步重叠；SHaRC 为它提供更干净的 indirect 信号；guide floor 只需 1e-4（比 NRD demodulation 容忍近黑 albedo）。
- 公开的模型/训练信息：单个 AI 网络替代多个手工 denoiser；训练数据量是 DLSS 3 的 **5×**；用离线高 spp 渲染图当真值；能识别 GI/AO/阴影/反射等光照模式，决定何时用时间/空间数据，并保留高频；DLSS 4 的 Ray Reconstruction 换成 Transformer 模型（公开说法是更多参数/算力、跨帧 attention）。NVIDIA 没有公开逐层结构/损失函数细节，所以应把它当黑盒接口来理解，而不是“可读源码的算法”。

为什么新一代更强：

1. **联合决策**：所有 guides 一起看，不是手工权重连乘；
2. **学到的历史可信度**：时间反馈在网内，可学出比固定阈值更复杂的 reject/clamp；
3. **单模型多效果**：不再为 AO/GI/shadow/reflection 各调一套 denoiser；
4. **denoise + upscale 联合**：高频保留与重建一起优化，减少 ringing/ghosting；
5. **先验**：从数据里学到光照/材质相关性，可在更低 spp 工作（RTXPT 支持 0.75/0.5/0.25 sub-sampling + SHaRC）。

代价：需要 RTX/Tensor Core、驱动与 Streamline；黑盒、缺 variance/history 等可调参数，难 debug；可能 hallucinate 细节；guide/MV 质量差时会错；时间响应由训练决定。它仍然依赖好的 noisy signal、path decomposition 和 spec MV——RTXPT 为此做了 PSR（Primary Surface Replacement）、多层 guides、`DenoisingGuidesBaker`。

---

## 7. 总结：设计哲学的分水岭（图⑩）

| 维度 | SVGF / RELAX / REBLUR / SIGMA | DLSS Ray Reconstruction |
|---|---|---|
| 目标 | 降低 MC 方差、时间稳定；denoise only | 从低 spp 直接重建最终画面；denoise + upscale |
| 时间 | 显式验证 + EMA + historyLength/accumSpeed + clamp/anti-lag | 网内循环历史，motion/guides 条件化；信谁、信多少由训练得到 |
| 空间 | 固定核：À-trous / Poisson / penumbra blur + 手工 edge-stopping | 学习到的自适应核/注意力（公开细节有限） |
| 方差 | 显式 moments/variance；RELAX 驱动空间核，REBLUR 只稳 luma | 不暴露 variance，由数据和训练目标驱动 |
| 优势 | 可解释、可控、无需训练、跨硬件、便宜 | 单模型多效果、保留高频、联合 upscale、低 spp 可用 |
| 局限 | 模糊细节、拖影/滞后、参数多 | 黑盒、需 Tensor Core、可能幻觉、依赖 guides/MV |

**传统 denoiser：用「时间稳定性 + 空间模糊」换「低噪声」。**

**新式 denoiser：根据「局部信号 + 历史可信度」学习「应该保留多少信息」。**

<details>
<summary><b>展开：源码 / 论文索引</b></summary>

- NRD 4.18.x：`Shaders/RELAX_TemporalAccumulation.cs.hlsl`、`RELAX_HistoryFix.cs.hlsl`、`RELAX_HistoryClamping.cs.hlsl`、`RELAX_Atrous.cs.hlsl`、`RELAX_AntiFirefly.cs.hlsl`；`REBLUR_TemporalAccumulation.cs.hlsl`、`REBLUR_HistoryFix.cs.hlsl`、`REBLUR_Blur.cs.hlsl`、`REBLUR_Common_SpatialFilter.hlsli`、`REBLUR_TemporalStabilization.cs.hlsl`；`SIGMA_TemporalStabilization.cs.hlsl`、`SIGMA_Blur.cs.hlsl`；`Source/Relax.cpp`、`Source/Reblur.cpp`；`Include/NRDSettings.h`（默认值）。
- SVGF 2017：Schied et al., *Spatiotemporal Variance-Guided Filtering*, HPG 2017；Falcor `Source/RenderPasses/SVGFPass/` 下的 `SVGFReproject.ps.slang`、`SVGFAtrous.ps.slang`、`SVGFFilterMoments.ps.slang`、`SVGFCommon.slang`。
- RTXPT 1.9：`Docs/Design.md`；`Rtxpt/ProcessingPasses/DenoisingGuidesBaker.hlsl`；`Rtxpt/NRD/NrdIntegration.cpp`；`README.md`。
- DLSS RR 公开说明：NVIDIA GeForce News “DLSS 3.5 Ray Reconstruction”、NVIDIA Blog “Rays Up: Decoding AI-Powered DLSS 3.5 Ray Reconstruction”。

</details>

---
## 🧑‍💻 User

将html内容输出到对话中

---
## 😀 默认助手 (7)

下面是完整、可直接保存为 `.html` 打开的页面源码（与浏览器里画好的 10 张图一致）：

```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>SVGF / NRD vs DLSS Ray Reconstruction — 图解</title>
<style>
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:#0a0f1c;color:#e7ecf7;font-family:"Microsoft YaHei","PingFang SC",Arial,sans-serif}
body{width:451px;overflow-x:hidden}
::-webkit-scrollbar{width:0;height:0}
.slide{width:451px;height:743px;padding:12px 12px 8px;overflow:hidden;position:relative;border-bottom:2px solid #1c2946;display:flex;flex-direction:column;gap:6px}
h1{font-size:16px;margin:0 0 1px;color:#fff}
h2{font-size:11.5px;margin:0;color:#9fb4d8}
.sub{font-size:10px;color:#8ea4c9;line-height:1.35}
.flow{display:flex;flex-wrap:wrap;gap:4px;align-items:center}
.node{background:#12203a;border:1px solid #2c4c80;border-radius:6px;padding:4px 6px;font-size:10.2px;line-height:1.3;color:#dbe8ff}
.node.hot{background:#2a1638;border-color:#7a3aa8;color:#f4dcff}
.node.ok{background:#0f2a24;border-color:#2b7a68;color:#d6fff5}
.arrow{color:#5f7fb5;font-size:11px}
.box{border:1px solid #253757;background:#0f1729;border-radius:8px;padding:7px 8px}
.box.blue{border-color:#2b4f86;background:#0d1a30}
.box.purple{border-color:#6a3a91;background:#1b1029}
.box.green{border-color:#2b6f62;background:#0c211d}
.box.warn{border-color:#8a5a20;background:#241a0c}
.t{font-size:11px;font-weight:700;color:#fff;margin-bottom:2px}
.txt{font-size:10.3px;line-height:1.42;color:#c7d5ee}
.small{font-size:9.4px;line-height:1.38;color:#9db0d0}
.mono{font-family:Consolas,"Cascadia Mono",monospace;font-size:9.7px;line-height:1.42;color:#d8e6ff;white-space:pre-wrap}
.f{font-family:Cambria Math,Consolas,serif;font-size:10.3px;line-height:1.48;color:#e9f1ff}
.tag{display:inline-block;background:#1d2e4f;color:#a8c8ff;border-radius:3px;padding:0 4px;font-size:9px;margin-right:3px}
.row{display:flex;gap:6px}
.col{flex:1;min-width:0}
ul{margin:2px 0 0 14px;padding:0}
li{font-size:10.1px;line-height:1.4;color:#c7d5ee;margin:0 0 1px}
.k{color:#ffd479}
.g{color:#7ee0c1}
.p{color:#e0a5ff}
.b{color:#8cc4ff}
hr{border:0;border-top:1px solid #22314e;margin:2px 0}
.big{font-size:12.3px;font-weight:700;line-height:1.4}
.footer{position:absolute;bottom:4px;right:8px;font-size:8px;color:#4f6285}
</style>
</head>
<body>
<div id="deck">

<!-- ① -->
<section class="slide">
  <h1>① 两条重建路线：显式滤波 vs 学习式重建</h1>
  <div class="sub">同一个 noisy path-traced 输入，传统 denoiser 与 DLSS Ray Reconstruction 的处理哲学完全不同</div>
  <div class="box blue">
    <div class="t">传统 SVGF / NRD（RELAX · REBLUR · SIGMA）</div>
    <div class="flow">
      <span class="node">noisy sample<br>+ G-buffer</span><span class="arrow">→</span>
      <span class="node">重投影<br>历史验证</span><span class="arrow">→</span>
      <span class="node">时间累积<br>EMA + moments</span><span class="arrow">→</span>
      <span class="node">HistoryFix<br>补历史</span><span class="arrow">→</span>
      <span class="node">空间滤波<br>À-trous / Poisson</span><span class="arrow">→</span>
      <span class="node">亮度稳定<br>anti-lag</span>
    </div>
    <div class="txt" style="margin-top:5px"><span class="tag">输入</span>irradiance（diff/spec）+ depth、normal、roughness、materialID、hit distance、motion vectors → <span class="tag">输出</span>denoised，不上采样</div>
    <div class="small" style="margin-top:3px">显式概率模型：<span class="k">用时间换取等效样本数</span>，<span class="k">用空间模糊换取方差下降</span>；每个权重和阈值都人工设计，可调试、可解释，但细节会被抹平、运动处易拖影。</div>
  </div>
  <div class="box purple">
    <div class="t">DLSS Ray Reconstruction（DLSS 3.5 / 4）</div>
    <div class="flow">
      <span class="node hot">noisy radiance<br>+ guide buffers</span><span class="arrow">→</span>
      <span class="node hot">单一神经网络<br>内部循环历史</span><span class="arrow">→</span>
      <span class="node hot">denoised<br>+ upscaled</span>
    </div>
    <div class="txt" style="margin-top:5px"><span class="tag">guides</span>diffuse albedo、specular albedo、normal、roughness、depth、motion vectors、specular motion vectors（由 hit distance 推导）</div>
    <div class="small" style="margin-top:3px">在离线高 spp 真值上端到端训练：<span class="p">学习“该信历史多少、该保留多少高频”</span>；单模型替代 AO/GI/阴影/反射多个手工 denoiser；denoise 与 upscale 一次完成。黑盒、需 Tensor Core、可能幻觉。</div>
  </div>
  <div class="box warn">
    <div class="t">三个容易混淆的点</div>
    <ul>
      <li><span class="b">RELAX</span> 才是 SVGF 直系：12-tap 历史验证 + 二阶矩方差 + HistoryFix + HistoryClamping + 多轮 <b>À-trous</b>；方差直接驱动空间核。</li>
      <li><span class="b">REBLUR</span> 不是 À-trous：<b>accumSpeed + Poisson 多 pass 模糊 + TemporalStabilization 亮度钳制</b>；重点在 specular virtual motion（hit distance / curvature）。</li>
      <li><span class="b">SIGMA</span> 是阴影/半透明专用：penumbra 大小决定 Poisson 模糊半径；历史很短（默认 5 帧）。</li>
    </ul>
  </div>
  <div class="big" style="color:#fff;margin-top:2px">一句话：传统 = 手工设计的“时间 + 空间”低通；新式 = 学出来的“局部信号 + 历史可信度”自适应重建。</div>
  <div class="footer">NRD 4.18.x · SVGF 2017 · RTXPT 1.9</div>
</section>

<!-- ② -->
<section class="slide">
  <h1>② SVGF (2017)：原始公式与流程</h1>
  <div class="sub">HPG 2017, Schied et al.；Falcor 的 SVGFPass 是论文参考实现。RELAX 直接继承这套“时间 + moments + 方差引导 À-trous”骨架。</div>
  <div class="flow">
    <span class="node">重投影<br>4-tap 验证</span><span class="arrow">→</span>
    <span class="node">时间累积<br>color + m1,m2</span><span class="arrow">→</span>
    <span class="node">方差预滤波<br>3×3 gaussian</span><span class="arrow">→</span>
    <span class="node">À-trous 5×5<br>×5 levels</span><span class="arrow">→</span>
    <span class="node">modulate<br>albedo</span>
  </div>
  <div class="box blue">
    <div class="t">Temporal：重投影验证 + EMA</div>
    <div class="f">n = min(32, n_prev + 1)　（有效重投影时；否则 n=1, α=1）<br>α = max(α_min, 1/n)　　moments 用 α_m<br>m1 ← lerp(m1, L, α_m)　　m2 ← lerp(m2, L², α_m)<br>σ² = max(0, m2 − m1²)</div>
    <div class="small" style="margin-top:3px"><span class="k">验证</span>：4-tap bilinear footprint；depth 偏差 / fwidth &gt; 10、normal 偏差 / fwidth &gt; 16 的 tap 丢弃；有效 tap 重新归一化。全无效时 3×3 cross-bilateral 找回；仍无 → 历史长度 0，当前样本权重 1。<br><span class="k">冷启动</span>：n &lt; 4 时用 7×7 cross-bilateral 空间 moments，σ² ×= 4/n。</div>
  </div>
  <div class="box green">
    <div class="t">Spatial：5×5 À-trous（edge-stopping 的乘积）</div>
    <div class="txt">kernel 1D = [1, 4, 6, 4, 1]/16 的外积；5 个 level：step = 1, 2, 4, 8, 16，总支撑约 ±62 px。</div>
    <div class="f" style="margin-top:3px">φ_z = fwidth(z)·step　　w_z = exp( −|z_c − z_p| / (φ_z·‖Δx‖) )<br>w_n = saturate(n_c·n_p)^φ_n<br>w_l = exp( −|L_c − L_p| / (φ_l·√σ²) )，φ_l = φ_color·√σ²<br>w = w_z·w_n·w_l<br>ĉ = Σ w·c / Σ w　　σ̂² = Σ w²·σ² / (Σ w)²</div>
  </div>
  <div class="box warn">
    <div class="t">方差到底控制了什么？</div>
    <div class="txt">亮度项的分母是 <span class="k">φ_l = φ_color·√σ²</span>。σ² 大（噪声区）→ 分母大 → 容忍更大的亮度差 → 更敢 blur；σ² 小（已收敛/细节区）→ 分母小 → 亮度一差就拒绝 → 保边。方差本身也用 <span class="k">w²</span> 归一化，这是“加权平均的方差”公式：Var(Σwᵢxᵢ/Σwᵢ)=Σwᵢ²σᵢ²/(Σwᵢ)²。</div>
  </div>
  <div class="small">SVGF 没有 HistoryFix、没有基于 fast-history 的 HistoryClamping、也没有 specular virtual motion；这些是 RELAX / REBLUR 后来补的工程化部件。</div>
  <div class="footer">SVGF · Falcor SVGFPass</div>
</section>

<!-- ③ -->
<section class="slide">
  <h1>③ History Validation：坏 sample 怎么被挡住</h1>
  <div class="sub">不是“有没有 motion vector”，而是逐 tap、逐条件判断历史是否仍是同一表面 / 同一分布</div>
  <div class="box blue">
    <div class="t">验证管线（RELAX / REBLUR 通用思路）</div>
    <div class="txt">
      <span class="tag">1 有效域</span>screen bounds、sky tile、denoising range、gResetHistory、split-screen。<br>
      <span class="tag">2 重投影</span>surface MV → 上一帧 UV；specular 另算 virtual motion：用 reflection hit distance + curvature（thin-lens）求“虚像点”，再 reproject。<br>
      <span class="tag">3 tap 判据</span>plane distance <span class="b">|prevViewZ − prevWorldPos.z|</span> vs <span class="b">disocclusionThreshold × frustumSize × slopeScale</span>（NoV 小则更严；disocclusionThreshold 默认 0.01，alternate 0.05）；normal 夹角；roughness；material ID；spec 还要 hitT / prev-prev normal+roughness。<br>
      <span class="tag">4 footprint</span>RELAX/SVGF 4/12-tap：<b>全部 valid → CatRom / bicubic</b>；<b>部分 valid → bilinear 自定义权重（无效 tap 权重=0，再归一化）</b>；<b>全无效 → n=1 硬 reset</b>。SVGF 还允许 3×3 cross-bilateral 找回。<br>
      <span class="tag">5 confidence</span>footprintQuality、surface / virtual history confidence、prev-prev 测试 → <span class="k">maxFrameNum = maxAccum × confidence</span>；低置信度直接缩短历史。<br>
      <span class="tag">6 clamp</span>RELAX HistoryClamping；REBLUR TemporalStabilization 亮度钳制；SVGF α_min。历史能量不允许超过局部统计上界。
    </div>
  </div>
  <div class="row">
    <div class="box" style="flex:1">
      <div class="t b">SVGF</div>
      <div class="small">4-tap bilinear；depth 用 fwidth 10σ、normal 16σ；无效 tap 丢弃并归一化；可 3×3 bilateral 找回；仍无 → n=0, α=1；n ≤ 32。</div>
    </div>
    <div class="box" style="flex:1">
      <div class="t g">RELAX</div>
      <div class="small">12 个 CatRom tap + 4 bilinear；plane test 随 NoV/parallax 缩放；全 12 valid 才 CatRom；footprintQuality &lt;1 时 <b>historyLength × √quality</b>；spec 有 VMB confidence 与 SMB fallback。</div>
    </div>
  </div>
  <div class="box warn">
    <div class="t">REBLUR 的差异</div>
    <div class="txt">surface 2×2 + virtual 2×2 footprint；用 8-bit <span class="k">fbits</span> 记录每个 tap 的遮挡有效位；normal 阈值 cos(89°)（小 parallax 略放宽）；spec 用 hit-distance / roughness / parallax / prev-prev 置信度；<span class="k">surfaceHistoryConfidence</span> 与 <span class="k">virtualHistoryConfidence</span> 分别限制 surface 与 virtual 两条历史。没有独立 variance 通道。</div>
  </div>
  <div class="box green">
    <div class="t">为什么这能防止坏 sample 传播</div>
    <div class="txt">无效 tap 根本不参与插值；部分有效时只对有效 tap 归一化，并同时缩短历史（别让 1 个有效 tap 假装 30 帧历史）；置信度低时 max frames 下降，新样本权重大；clamp 把历史能量压回局部分布；仍不符就 reset 成当前样本。<span class="k">坏历史要么进不来，要么进来也只能占小权重。</span></div>
  </div>
  <div class="footer">RELAX_TA · REBLUR_TA · SVGFReproject</div>
</section>

<!-- ④ -->
<section class="slide">
  <h1>④ Temporal 权重怎么混 + Anti-lag</h1>
  <div class="sub">所有传统 denoiser 的时间滤波都是“指数滑动平均（EMA）”，区别在历史帧数怎么算、怎么缩短、怎么钳制</div>
  <div class="box green">
    <div class="t">基本形式</div>
    <div class="f">c_t = (1 − w)·h + w·c_current　　w = 1 / (1 + N)　　（N 越大，历史权重 1−w 越大）</div>
    <div class="txt" style="margin-top:2px"><span class="tag">SVGF</span>N = min(32, N+1)；α = max(α_min, 1/N)，颜色与 moments 各用 α / α_m。<br><span class="tag">RELAX</span>historyLength 8-bit（0..255）；慢历史 30 帧（0.5 s），fast 历史 6 帧；α_slow = max(1/(maxFrames+1), 1/historyLength)；每个 À-trous pass historyLength −1。<br><span class="tag">REBLUR</span>accumSpeed 6-bit 分别存 diff/spec（0..63）；nonLinear = 1/(1+accumSpeed)；慢 30 帧、fast 6 帧；max frames × confidence；roughness 高时走 responsive accumulation。<br><span class="tag">SIGMA</span>3-bit historyLength（0..7）；默认只稳 5 帧（0.084 s）；penumbra 驱动空间滤波。</div>
  </div>
  <div class="box warn">
    <div class="t">Anti-lag = “历史还像现在吗？”</div>
    <div class="txt">差异大时继续用长历史 = <span class="k">拖影 / 滞后</span>；差异阈值太小 = 历史不断被打断 = <span class="k">闪烁 / 噪点</span>。所以 anti-lag 不是简单“缩短历史”，而是用局部统计量检测 mismatch，再连续地 <b>clamp / 加速 / reset</b>，避免硬切换。</div>
  </div>
  <div class="box blue">
    <div class="t">RELAX：HistoryClamping（独立 pass，5×5 邻域）</div>
    <div class="txt">1）用 5×5 邻域求 <b>responsive/fast history</b> 的均值与 σ（YCoCg 每个通道）；构造 <b>color box = mean ± kσ</b>（默认 k=2.0），并用中心 fast history 扩展下上界。<br>2）把 slow history 钳进 box；得到 clamping factor ≈ 被钳掉多少。<br>3）<b>history acceleration</b>：把 slow history 往当前 noisy 均值的方向推（沿颜色差向量投影），推进量 ∝ |fast − slow| × clamp 程度；并限制“不能越过 noisy 输入”，防过冲 / 放大噪声（默认 accelerationAmount 0.3）。<br>4）<b>history reset</b>：若 |L_slow − L_noisy| 超过 空间 σ + 时间 σ，则按比例 lerp 回当前 noisy 输入（默认 spatialSigmaScale 4.5、temporalSigmaScale 0.5、resetAmount 0.5）。<br>5）最后修正二阶矩：M2 += L_out² − L_old²。</div>
  </div>
  <div class="box">
    <div class="t">REBLUR：ComputeAntilag + TemporalStabilization</div>
    <div class="txt">TA 阶段：h vs 当前局部分布 a，先算 σ；<span class="mono">d = |h − clamp(a, ±σ)| / max(h, clamp(...))</span>；<span class="mono">antilag = 1 / (1 + d·accumSpeed/magic)</span>（mode 2）；历史权重再乘 antilag。随后 TemporalStabilization 用 5×5 luma moments 再钳一次：<span class="k">L_history → clamp(mean ± σ·scale)</span>，并乘以 stabilizationStrength；亮度用 stabilized history 与当前帧再 lerp。另有 firefly suppressor：luma 不得超过 history·(相对强度上限)。</div>
  </div>
  <div class="small"><span class="g">SIGMA</span>：history 先 clamp 到 [m1−σ, m1+σ]；antilag = 1 − √|ΔL|，然后 historyLength ×= antilag。共享思路：<span class="k">用局部方差决定“允许多大差异”，再用差异大小连续压低历史权重。</span></div>
  <div class="footer">RELAX_HistoryClamping · REBLUR_Common · SIGMA_TS</div>
</section>

<!-- ⑤ -->
<section class="slide">
  <h1>⑤ 方差估计 &amp; History 重建</h1>
  <div class="sub">方差 = “这个像素有多不确定”；HistoryFix = “新露出的像素别从 1 帧开始”</div>
  <div class="box blue">
    <div class="t">Variance / moments 在四家里的位置</div>
    <div class="txt"><span class="tag">SVGF</span>颜色与 m1,m2 各自 EMA；σ² = max(0, m2 − m1²)；n&lt;4 用 7×7 cross-bilateral 空间 moments；À-trous 前 3×3 gaussian 预滤波；滤波时方差按 <b>w² / (Σw)²</b> 传播；φ_l ∝ √σ²。<br><span class="tag">RELAX</span>TA 直接存“颜色 + 二阶矩（luma²）”，同一 α 一起 lerp；À-trous 输出 <b>color = Σw·c / Σw，var = Σw²·M2 / (Σw)²</b>；spec 若采样为 0 且重投影置信度低，注入 specularVarianceBoost；亮度权重 φ_l = phiLum·√var（diff 2.0 / spec 1.0）。<br><span class="tag">REBLUR</span>没有把 variance 传给空间核；TemporalStabilization 在 5×5 邻域算 luma mean/σ，用于 anti-lag 和 <b>history luma clamp</b>；空间核靠 plane / normal / roughness / hitT / accumSpeed 权重。<br><span class="tag">SIGMA</span>5×5 moments σ，用于历史钳制；history 只有 3 bit。</div>
  </div>
  <div class="box green">
    <div class="t">History Fix / 历史重建（RELAX、REBLUR 都有）</div>
    <div class="txt"><b>触发</b>：RELAX <span class="k">historyLength ≤ historyFixFrameNum</span>（默认 3）；REBLUR <span class="k">accumFrame &lt; historyFixFrameNum</span>（默认 3）。这些像素刚 disocclude 或刚被 reset，历史只有 1~2 帧。</div>
    <div class="txt" style="margin-top:3px"><b>RELAX</b>：稀疏 5×5 cross-bilateral；步长 <span class="k">r = round(historyFixBasePixelStride / (1 + historyLength))</span>，默认 14 → 约 3~7 px；权重 = plane distance + normal（diff: pow(max(0.01, Nc·Ns), 8)；spec: spec normal weight + roughness）+ material；<b>不加亮度权重</b>；边缘 mirror；结果写入 fix buffer，下一次 HistoryClamping 把它当 responsive history 拷回 slow history，并跳过 clamp。</div>
    <div class="txt" style="margin-top:3px"><b>REBLUR</b>：稀疏 5×5（跳角），步长随 <span class="k">1/(1+frameNum)</span> 增大；权重 = material + normal + plane + hit distance + (1 + accumSpeed)；修完后再做 anti-firefly 与 fast-history variance clamp。</div>
  </div>
  <div class="box warn">
    <div class="t">它在干嘛 / 不干嘛</div>
    <div class="txt">它用邻域有效像素的 <b>空间加权平均</b> 给 disocclusion 像素“种”一段初始历史，让下一帧 TA 不必从 1 帧重新累积 → 减少第一帧噪点和闪烁。它不是 inpainting，也不恢复细节；如果 plane/normal/material 权重失误，会把邻域结构吸进来，所以 stride 和 edge-stopping 很关键。</div>
  </div>
  <div class="small">一句话：SVGF/RELAX 的方差是<b>空间核的输入</b>；REBLUR 的方差只服务于<b>时间稳定</b>；HistoryFix 是两者共有的“disocclusion 冷启动”补丁。</div>
  <div class="footer">RELAX_HistoryFix · REBLUR_HistoryFix</div>
</section>

<!-- ⑥ -->
<section class="slide">
  <h1>⑥ À-trous 核 vs REBLUR 的 Poisson blur</h1>
  <div class="sub">RELAX 用多尺度 3×3 À-trous；SVGF 用 5×5；REBLUR 根本不用 À-trous</div>
  <div class="row">
    <div class="box green" style="flex:1.15">
      <div class="t">SVGF 5×5 核（binomial，/256）</div>
      <div style="display:grid;grid-template-columns:repeat(5,27px);gap:2px;margin:3px 0">
        <div style="background:#163524;text-align:center;font-size:7.5px;padding:2px 0">1</div><div style="background:#1a422b;text-align:center;font-size:7.5px;padding:2px 0">4</div><div style="background:#1d4f31;text-align:center;font-size:7.5px;padding:2px 0">6</div><div style="background:#1a422b;text-align:center;font-size:7.5px;padding:2px 0">4</div><div style="background:#163524;text-align:center;font-size:7.5px;padding:2px 0">1</div>
        <div style="background:#1a422b;text-align:center;font-size:7.5px;padding:2px 0">4</div><div style="background:#225e3d;text-align:center;font-size:7.5px;padding:2px 0">16</div><div style="background:#2a744b;text-align:center;font-size:7.5px;padding:2px 0">24</div><div style="background:#225e3d;text-align:center;font-size:7.5px;padding:2px 0">16</div><div style="background:#1a422b;text-align:center;font-size:7.5px;padding:2px 0">4</div>
        <div style="background:#1d4f31;text-align:center;font-size:7.5px;padding:2px 0">6</div><div style="background:#2a744b;text-align:center;font-size:7.5px;padding:2px 0">24</div><div style="background:#338a59;text-align:center;font-size:7.5px;padding:2px 0">36</div><div style="background:#2a744b;text-align:center;font-size:7.5px;padding:2px 0">24</div><div style="background:#1d4f31;text-align:center;font-size:7.5px;padding:2px 0">6</div>
        <div style="background:#1a422b;text-align:center;font-size:7.5px;padding:2px 0">4</div><div style="background:#225e3d;text-align:center;font-size:7.5px;padding:2px 0">16</div><div style="background:#2a744b;text-align:center;font-size:7.5px;padding:2px 0">24</div><div style="background:#225e3d;text-align:center;font-size:7.5px;padding:2px 0">16</div><div style="background:#1a422b;text-align:center;font-size:7.5px;padding:2px 0">4</div>
        <div style="background:#163524;text-align:center;font-size:7.5px;padding:2px 0">1</div><div style="background:#1a422b;text-align:center;font-size:7.5px;padding:2px 0">4</div><div style="background:#1d4f31;text-align:center;font-size:7.5px;padding:2px 0">6</div><div style="background:#1a422b;text-align:center;font-size:7.5px;padding:2px 0">4</div><div style="background:#163524;text-align:center;font-size:7.5px;padding:2px 0">1</div>
      </div>
      <div class="small">RELAX 用 3×3 Gaussian：中心 .1953、边 .1233、角 .0778（和=1）；step 1,2,4,8,16；默认 5 pass，最多 8。</div>
    </div>
    <div class="box blue" style="flex:1">
      <div class="t">每一步在干嘛</div>
      <ul>
        <li>权重 = kernel × <b>edge-stopping</b>（plane / normal / roughness / luma / material），都以<b>中心像素</b>为参考，再归一化。</li>
        <li>小 step 去高频噪声；step 翻倍产生“洞”并在大范围取样（dilation）；相当于无降采样的金字塔。</li>
        <li>几何/亮度权重阻止跨边；σ² 大 → 亮度容忍大；大 step 加随机偏移减小 ringing（RELAX）。</li>
        <li>每 pass historyLength −1；最后一 pass 写输出。</li>
      </ul>
    </div>
  </div>
  <div class="box warn">
    <div class="t">REBLUR：8-tap Poisson disk，多次半径/朝向不同的 blur</div>
    <div class="txt"><b>采样</b>：g_Special8 的 8 个 Poisson 点；rotator 每帧/每像素旋转；屏幕外 MirrorUv；Gaussian 权重 offset.z。<b>半径</b>：blurRadius = saturate(radiusScale·√areaFactor)·maxBlurRadius·smc；areaFactor = hitDistFactor·nonLinearAccumSpeed（PrePass 只用 hitDist）；spec 还要按 lobe angle 截断。<br><b>kernels</b>：diffuse 可用 screen-space；spec 用 world-space <b>bent reflection basis</b>（反射方向 + 法线，各向异性），在反射 lobe 内采样。<br><b>passes</b>：PrePass（可选，默认 30/50 px）+ Blur + PostBlur（radius ×2，fraction ×0.5）——是<b>半径缩放</b>，不是 step 翻倍的 À-trous。<br><b>weights</b>：plane distance（0/1 阈值）、normal 夹角、roughness、hit distance（exp）、material、minHitDistanceWeight；<b>没有 variance 项</b>。TemporalStabilization 另行处理 luma 稳定。</div>
  </div>
  <div class="small">为什么 RELAX 适合 À-trous、REBLUR 适合 Poisson：RELAX 更依赖方差驱动与多尺度几何保边；REBLUR 更强调 specular 的 hit-distance 追踪与“物理上在 lobe 内”的模糊，所以用世界空间 Poisson 核 + 多 pass 半径。</div>
  <div class="footer">RELAX_Atrous · REBLUR_Common_SpatialFilter</div>
</section>

<!-- ⑦ -->
<section class="slide">
  <h1>⑦ 源码级流水线（NRD 4.18.x）</h1>
  <div class="sub">RELAX / REBLUR 在 NRD 里各自是一组 compute pass；下面按源码 Dispatch 顺序列出</div>
  <div class="box blue">
    <div class="t">RELAX（Source/Relax.cpp）</div>
    <div class="flow" style="margin:3px 0">
      <span class="node">ClassifyTiles</span><span class="arrow">→</span><span class="node">HitDistRecon</span><span class="arrow">→</span><span class="node">PrePass</span><span class="arrow">→</span><span class="node">TemporalAccumulation</span><span class="arrow">→</span><span class="node">HistoryFix</span><span class="arrow">→</span><span class="node">HistoryClamping</span><span class="arrow">→</span><span class="node">AntiFirefly</span><span class="arrow">→</span><span class="node">À-trous ×5</span><span class="arrow">→</span><span class="node">SplitScreen</span>
    </div>
    <ul>
      <li><b>PrePass</b>：可选 8-Poisson 预模糊（gDiffBlurRadius 30 / gSpecBlurRadius 50）；也为 spec 找 hitDistForTracking。</li>
      <li><b>TA</b>：SMB 12-tap CatRom / 4-tap bilinear + VMB（virtual motion）；historyLength 0..255；存 color + 二阶矩；fast history 6 帧；spec 输出 reprojection confidence。</li>
      <li><b>HistoryFix</b>：historyLength ≤ 3 时，5×5 稀疏 cross-bilateral 补历史。</li>
      <li><b>HistoryClamping</b>：5×5 fast-history 均值/σ → color box 钳 slow history；history acceleration；reset；二阶矩修正；把 fix 数据拷回。</li>
      <li><b>AntiFirefly</b>：3×3 RCRS（邻域 min/max luma，越界就替换成最近端），只在本 pass 前 Copy。</li>
      <li><b>À-trous</b>：3×3 Gaussian 核，step 1,2,4,8,16…；权重 = plane threshold × normal × roughness × exp(−ΔL/(φL√var)) × material；每 pass historyLength−1；最后 pass 写 out。</li>
    </ul>
    <div class="small">默认：30 帧 / 0.5 s；fast 6；historyFix 3；atrous 5；phiL diff 2.0 / spec 1.0；lobeAngleFraction 0.5；roughnessFraction 0.15；fastHistoryClampingSigmaScale 2.0。</div>
  </div>
  <div class="box warn">
    <div class="t">REBLUR（Source/Reblur.cpp）</div>
    <div class="flow" style="margin:3px 0">
      <span class="node">ClassifyTiles</span><span class="arrow">→</span><span class="node">HitDistRecon</span><span class="arrow">→</span><span class="node">PrePass</span><span class="arrow">→</span><span class="node">TemporalAccumulation</span><span class="arrow">→</span><span class="node">HistoryFix</span><span class="arrow">→</span><span class="node">Blur</span><span class="arrow">→</span><span class="node">PostBlur</span><span class="arrow">→</span><span class="node">TemporalStabilization</span><span class="arrow">→</span><span class="node">SplitScreen</span>
    </div>
    <ul>
      <li><b>PrePass</b>：可选 8-Poisson 预模糊（diff 30 / spec 50 px）；spec 还用于 hitDistForTracking。</li>
      <li><b>TA</b>：accumSpeed 0..63（diff/spec 各一）；fbits 8-bit 记录 2×2 surface / 2×2 virtual 遮挡位；SMB + VMB；virtual motion 用 hitDist + curvature；fast history；firefly suppressor。</li>
      <li><b>HistoryFix</b>：accumFrame &lt; 3 时，5×5 稀疏 cross-bilateral（跳过角，stride 随历史缩短而增大）。</li>
      <li><b>Blur / PostBlur</b>：8-tap Poisson；radius = f(hitDistFactor, nonLinearAccumSpeed, roughness, maxBlurRadius)；PostBlur radius ×2、fraction ×0.5；spec 用 world-space bent reflection basis。</li>
      <li><b>TemporalStabilization</b>：5×5 luma moments → antilag + history luma clamp + stabilizationStrength；把 accumSpeed 打包进 InternalData。</li>
    </ul>
    <div class="small">默认：maxAccum 30；fast 6；historyFix 3；maxBlurRadius 30 / min 1；prepass 30/50；historyFixBasePixelStride 14；fastHistoryClampingSigmaScale 2.0；maxStabilized 63。</div>
  </div>
  <div class="small"><span class="k">重点</span>：RELAX 的 variance 直接进入 À-trous 的亮度权重；REBLUR 的 variance 只在 TemporalStabilization 里用。REBLUR 的 TA 重心是 specular virtual motion（hit distance / curvature）与 fbits 遮挡位。</div>
  <div class="footer">NRD v4.18.0 tag / master 4.18.1</div>
</section>

<!-- ⑧ -->
<section class="slide">
  <h1>⑧ SIGMA：阴影 / 半透明专用</h1>
  <div class="sub">不是通用 GI denoiser；输入是 shadow + translucency + penumbra，空间尺度由 penumbra 大小决定</div>
  <div class="flow">
    <span class="node">ClassifyTiles<br>SmoothTiles</span><span class="arrow">→</span><span class="node">TemporalStabilization<br>history 0..7</span><span class="arrow">→</span><span class="node">Blur FIRST_PASS=1<br>dense 5×5 + sparse Poisson</span><span class="arrow">→</span><span class="node">Blur FIRST_PASS=0<br>sparse Poisson</span><span class="arrow">→</span><span class="node">SplitScreen</span>
  </div>
  <div class="box blue">
    <div class="t">TemporalStabilization（SIGMA_TemporalStabilization.cs.hlsl）</div>
    <div class="txt"><b>historyLength</b>：3-bit（0..7），和 viewZ 一起打包；默认 maxStabilized 5 帧，accumulationTime 0.084 s（很短，避免拖影）。<br><b>局部统计</b>：5×5 邻域、同类 backface、Gaussian 权重 → m1、m2 → σ = sqrt(m2−m1²)。<br><b>重投影验证</b>：2×2 bilinear footprint，逐 tap plane distance 与 disocclusionThreshold 比较；4 个全 valid 才允许 CatRom，否则自定义权重 bilinear。<br><b>clamp</b>：history 钳到 [m1−σ, m1+σ]（σ 随 history 长度缩放：lerp(TS_SIGMA_SCALE, 1, 1/(1+h))）。<br><b>anti-lag</b>：antilag = 1 − √|historyClamped.x − history.x|；historyLength ×= antilag。<br><b>混合</b>：historyWeight = h/(1+h)；result = lerp(historyClamped, current, 1 − min(stabilizationStrength, historyWeight))。</div>
  </div>
  <div class="box green">
    <div class="t">Blur：penumbra 驱动的两 pass 空间滤波（SIGMA_Blur.cs.hlsl）</div>
    <div class="txt"><b>尺度</b>：blurRadius = GetKernelRadiusInPixels(penumbra, pixelSize, tileValue)；<span class="k">penumbra 越大，采样范围越大</span>；FIRST_PASS=1 是 dense 5×5 Gaussian + sparse Poisson，FIRST_PASS=0 是 sparse Poisson。<br><b>权重</b>：!IsBackfaced(penum)、Gaussian(distance / penumbra)、plane distance（geometryWeight）、<span class="k">saturate(penum / estimatedPenumbra)</span>（防止 umbra 漏进宽 penumbra）。<br><b>penumbra 通道</b>也一起滤波：权重 pixelSize/(pixelSize + penum·SIGMA_PRESERVE_SHADOWS_IN_PENUMBRA)，偏向更小的 penumbra；lit sample 不参与 penumbra 半径重建。<br><b>tile 早退</b>：CanSkipTemporal / CanSkipSpatial，平滑区域直接跳过。</div>
  </div>
  <div class="box warn">
    <div class="t">设计取向</div>
    <div class="txt">SIGMA 不用 variance 驱动空间核，而是用 <b>penumbra（阴影半影宽度）</b> 作为物理尺度：接触硬化处小核、软阴影处大核；历史只有 5 帧，优先响应速度而非长累积。它和 RELAX/REBLUR 的“通用 irradiance”路线不同，是专用信号 denoiser。</div>
  </div>
  <div class="footer">SIGMA_TS · SIGMA_Blur · SIGMA_Common</div>
</section>

<!-- ⑨ -->
<section class="slide">
  <h1>⑨ DLSS Ray Reconstruction：接口、训练、优点</h1>
  <div class="sub">不是“更好的 SVGF”，而是把 denoise + upscale + 历史融合一起学成一个网络</div>
  <div class="box purple">
    <div class="t">RTXPT 1.9 的实际接线（Docs/Design.md + DenoisingGuidesBaker.hlsl）</div>
    <div class="flow">
      <span class="node hot">noisy radiance<br>（最多 3 层求和）</span><span class="arrow">→</span><span class="node hot">guides：diff/spec albedo<br>normal、roughness</span><span class="arrow">→</span><span class="node hot">depth、MV<br>+ spec MV（hitT 镜像点）</span><span class="arrow">→</span><span class="node hot">Streamline<br>DLSS-RR</span><span class="arrow">→</span><span class="node hot">denoised<br>+ upscaled</span>
    </div>
    <div class="txt" style="margin-top:3px"><b>路径分解</b>：shadow / diffuse / specular 等 layer 的 guides 按 throughput 混合成一套；depth、MV 取 dominant layer；<b>DLSS-RR 只跑一次</b>（跑 3 次太贵），而 NRD 是每层一个实例再合成。<br><b>specular MV</b>：用反射 hit distance 求镜像反射点，再投影到上一帧；DenoisingGuidesBaker 里还做 5×5 的 specHitT 邻域预滤波。<br><b>guide floor</b>：DLSS-RR 比 NRD 更能容忍近黑 albedo（NRD demodulation 需要更高下限），这里 floor 仅 1e-4；DLSS-RR 通过 Streamline 调用，<b>denoise + upscale 一次完成</b>（render res → display res），D3D12 下可与下一帧 path tracing 异步重叠。</div>
  </div>
  <div class="box blue">
    <div class="t">公开信息里的模型与训练</div>
    <div class="txt">NVIDIA 公开说法：单个 AI 网络替代多个手工 denoiser；训练数据量是 DLSS 3 的 <b>5×</b>；用离线高 spp 渲染图当真值；能识别 GI/AO/阴影/反射等光照模式，决定“何时用时间数据、何时用空间数据”，并保留高频；DLSS 4 的 Ray Reconstruction 换成 <b>Transformer</b> 模型（更多参数/算力、跨帧 attention，公开材料称稳定性与细节更好）。<br><span class="k">注意</span>：NVIDIA 没有公开逐层网络结构/损失函数细节，能确认的是输入输出接口、训练范式和公开效果；不要把它当成“可读源码的算法”。</div>
  </div>
  <div class="box green">
    <div class="t">为什么新一代更强（以及代价）</div>
    <div class="row">
      <div class="col"><b class="g">优势</b><ul>
        <li><b>联合决策</b>：所有 guides 一起看，不是手工权重连乘；</li>
        <li><b>学到的历史可信度</b>：时间反馈在网内，可学出比固定阈值更复杂的 reject/clamp；</li>
        <li><b>单模型多效果</b>：不再为 AO/GI/shadow/reflection 各调一套 denoiser；</li>
        <li><b>denoise + upscale 联合</b>：高频保留与重建一起优化，减少 ringing/ghosting；</li>
        <li><b>先验</b>：从数据里学到光照/材质相关性，可在更低 spp 工作（RTXPT 用 0.75/0.5/0.25 sub-sampling + SHaRC）。</li>
      </ul></div>
      <div class="col"><b class="k">代价</b><ul>
        <li>需要 RTX / Tensor Core、驱动与 Streamline；</li>
        <li>黑盒：没有 variance / history 长度等可调参数，难 debug；</li>
        <li>可能 hallucinate 细节；guide / MV 质量差时会错；</li>
        <li>时间响应由训练决定，不能按游戏逐项 hand-tune；</li>
        <li>仍依赖好的 noisy signal、path decomposition、spec MV（RTXPT 做了 PSR / 多层 guides）。</li>
      </ul></div>
    </div>
  </div>
  <div class="small">输入对比：NRD 吃 irradiance + GBuffer + MV；DLSS-RR 吃 radiance + 更完整的 guides（albedo/normal/roughness/depth/MV/spec MV）并输出最终画面。DLSS-RR 不是“去掉 denoiser”，而是把 denoiser 换成学习式重建器。</div>
  <div class="footer">RTXPT Design.md · DenoisingGuidesBaker · NVIDIA blog</div>
</section>

<!-- ⑩ -->
<section class="slide">
  <h1>⑩ 总结：设计哲学的分水岭</h1>
  <div class="sub">传统 denoiser 更像“手工概率滤波器”；新式 denoiser 更像“学习式重建器”</div>
  <div class="box blue">
    <div class="t">对比表</div>
    <table style="width:100%;border-collapse:collapse;font-size:9.6px;line-height:1.38;color:#c7d5ee">
      <tr><td style="width:18%;color:#8ea4c9;padding:2px 3px"></td><td style="width:41%;padding:2px 3px;color:#8cc4ff;font-weight:700">SVGF / RELAX / REBLUR / SIGMA</td><td style="padding:2px 3px;color:#e0a5ff;font-weight:700">DLSS Ray Reconstruction</td></tr>
      <tr><td style="color:#8ea4c9;padding:2px 3px">目标</td><td style="padding:2px 3px">降低 MC 方差、保持时间稳定；denoise only</td><td style="padding:2px 3px">从低 spp 直接重建最终画面；denoise + upscale 一次完成</td></tr>
      <tr><td style="color:#8ea4c9;padding:2px 3px">时间</td><td style="padding:2px 3px">显式验证 + EMA + historyLength/accumSpeed + clamp/anti-lag</td><td style="padding:2px 3px">网内循环历史；motion/guides 条件化；信谁、信多少由训练得到</td></tr>
      <tr><td style="color:#8ea4c9;padding:2px 3px">空间</td><td style="padding:2px 3px">固定核：À-trous / Poisson / penumbra blur + 手工 edge-stopping</td><td style="padding:2px 3px">学习到的自适应核 / 注意力（公开细节有限）</td></tr>
      <tr><td style="color:#8ea4c9;padding:2px 3px">方差</td><td style="padding:2px 3px">显式 moments / variance；RELAX 驱动空间核，REBLUR 只稳 luma</td><td style="padding:2px 3px">不暴露 variance；由数据和训练目标驱动</td></tr>
      <tr><td style="color:#8ea4c9;padding:2px 3px">优势</td><td style="padding:2px 3px">可解释、可控、无需训练、跨硬件、便宜</td><td style="padding:2px 3px">单模型多效果、保留高频、联合 upscale、低 spp 可用</td></tr>
      <tr><td style="color:#8ea4c9;padding:2px 3px">局限</td><td style="padding:2px 3px">模糊细节、拖影/滞后、参数多；换场景要重调</td><td style="padding:2px 3px">黑盒、需 Tensor Core、可能幻觉、依赖 guides/MV 质量</td></tr>
    </table>
  </div>
  <div class="box green">
    <div class="t">两句话记住</div>
    <div class="big" style="color:#8cc4ff">传统：用「时间稳定性 + 空间模糊」换「低噪声」。</div>
    <div class="big" style="color:#e0a5ff;margin-top:4px">新式：根据「局部信号 + 历史可信度」学习「应该保留多少信息」。</div>
    <div class="txt" style="margin-top:5px">传统方法假设样本无偏但方差大：<b>多帧平均 + 邻域加权</b> 降方差；几何只用来决定“不跨边”；历史默认可信，除非固定规则拒绝。<br>新方法假设自然图像/光照有强先验：网络可以<b>从 guides 和上下文推断细节</b>；历史可信度是学出来的，不是固定阈值；代价是可能“编”出不存在的细节。现实中两者常并存：NRD 胜在可控/跨平台，DLSS-RR 胜在 RTX 路径追踪的最终画质。</div>
  </div>
  <div class="box" style="padding:5px 7px">
    <div class="t">源码与论文索引</div>
    <div class="small">NRD 4.18.x：Shaders/RELAX_TA、HistoryFix、HistoryClamping、Atrous、AntiFirefly；Shaders/REBLUR_TA、HistoryFix、Blur、TemporalStabilization、Common_SpatialFilter；Source/Relax.cpp、Reblur.cpp；Include/NRDSettings.h（默认值）。<br>SVGF 2017：Schied et al., HPG；Falcor Source/RenderPasses/SVGFPass（SVGFReproject / SVGFAtrous / SVGFCommon）。<br>RTXPT 1.9：Docs/Design.md；Rtxpt/ProcessingPasses/DenoisingGuidesBaker.hlsl；Rtxpt/NRD/NrdIntegration.cpp；README。</div>
  </div>
  <div class="footer">NRD · SVGF · RTXPT</div>
</section>

</div>
</body>
</html>
```
