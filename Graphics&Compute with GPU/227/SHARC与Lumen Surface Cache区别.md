# SHARC与Lumen Surface Cache区别

## 🧑‍💻 User

nvidia sharc与lumen surface cache区别

---
## 😀 默认助手 (7)

## 先澄清一个前提

你问的两个缩写名称相近，但属于**不同层级的东西**，直接比较容易产生偏差。下面先明确它们分别指什么：

<details>
<summary>两个“是谁”的确认（不展开可跳过）</summary>

- **SHARC = Spatially Hashed Radiance Cache**，即 NVIDIA-RTX 开源的 `NVIDIA-RTX/SHARC` 库（shader-only，配套 RTXGI SDK 集成，2024 年 3 月建仓）。仓库自述原文：*“a technique aimed at improving signal quality and performance in the context of path tracing. The SHARC operates in world space and provides a radiance value at any hit point.”* 它和 ADI 的 SHARC DSP、SHARC 分子动力学程序**完全无关**。
- **Lumen Surface Cache**：UE5 Lumen 的“场景表面自动参数化 + 光照缓存”，官方文档原文：*“Lumen generates an automatic parameterization of the nearby scene's surface called the Surface Cache. It is used to quickly look up lighting at ray hit points in the scene.”*

</details>

## 一句话结论

> **SHARC 和 Lumen Surface Cache 并非同类替代品：** SHARC 是**叠加在路径追踪器上的“命中点辐射度记忆化缓存”**，可见性仍由真实 BVH 求出，它只负责**提前终止路径 + 时间降噪**；Lumen Surface Cache 是**Lumen 的“代理场景”本身**，既是光照缓存，也**充当光线求交的几何与材质来源**，因此它还承担“屏幕外/远景可见性”这一职责。

在 Lumen 里，**真正与 SHARC 角色对应的是 Radiance Cache / Screen Probe 体系**（以及 MegaLights 的屏幕空间辐射度复用），而非 Surface Cache。这一点是理解两者差异的核心。

## 机制对照

### SHARC 的工作方式

SHARC 是一个**世界空间、相机中心的哈希体素网格**，键是“世界位置 → 多级（对数分层）体素坐标的哈希”，因此分辨率随距离相机远近自动衰减：

$$\text{key} = \text{Hash}\big(\lfloor p / s \cdot 2^{\,\text{level}(p)} \rfloor\big),\qquad \text{level}(p) \propto \log_{b}\big(|p - p_{cam}|\big)$$

体素绝对尺度由 `sceneScale` 控制（`levelBias` 只改近处层级分配），所以**与屏幕分辨率无关**。三个 pass：

```text
Update   (RT,   ~1/25 像素 ≈ 4% 路径)  → 稀疏采样写缓存，每个路径段独立累积
Resolve  (CS,   每元素一次)           → 跨帧时间累积 + stale 条目淘汰 + 清零
Render   (RT,   正常追踪)             → 命中点查缓存，成功即提前终止路径
```

关键工程细节如下，均摘自官方 Integration Guide：

- 三张 buffer：`hash entries` 8 B + `accumulation` 16 B + `resolved` 16 B = **40 B/体素**，默认 $2^{22}$ 元素 ≈ **160 MiB**（开启 `SHARC_ENABLE_SH_ENCODING` 后 64 B/体素 ≈ 256 MiB）。
- 命中缓存**不等于**“可信”：路径段短于体素尺寸要**继续追**；glossy 还需用锥角判据：
$$2L\sqrt{\frac{0.5a^{2}}{1-a^{2}}} \;\le\; s_{\text{voxel}} \quad (a = \text{roughness}^{2})$$
- 有 `SHARC_ENABLE_RESPONSIVE_LIGHTING`（手电类瞬变光源，牺牲累积换取响应）和方向性 SH 编码两个可选项。
- 静态相机下健康占用率约 **10–20%**（`HashGridDebugOccupancy()` 可查），过高说明哈希碰撞或该加大元素数。
- 它**不提供任何几何/可见性信息**：墙后就是墙后，泄漏来自体素比几何粗，而非“代理几何不含这面墙”。

### Lumen Surface Cache 的工作方式

它按**表面**组织，不按空间组织：

```text
离线：Mesh Cards（默认 12 张/网格，可改 Max Lumen Mesh Cards）→ 抓取 albedo/normal/emissive/depth
运行时：per-mesh atlas（分辨率按网格在画面中的贡献分配）→ 逐 texel 算直接+间接光照（跨帧摊销）
消费：屏幕探测/反射光线命中卡片 → 直接查该 texel 的 radiance，作为该点的入射光照
```

它同时是 Lumen 的**求交代理**（这也是它与 SHARC 最大的结构性差异）：SWRT 下 Lumen Scene 由卡片 + 距离场构成，覆盖相机前 200 m（`Lumen Scene View Distance` 可到 800 m）；HWRT 下默认仍用 Surface Cache 光照，追求最高质量才切 `Ray Lighting Mode = Hit Lighting for Reflections`（逐命中点真评估）。覆盖不到的网格在视图里标**粉色**，即“不打光、反射里全黑”。

## 差异矩阵

| 维度 | NVIDIA **SHARC** | Lumen **Surface Cache** |
|---|---|---|
| 本质角色 | 路径追踪的**加速 + 降噪缓存** | Lumen 的**代理场景 + 光照缓存**（双重身份） |
| 缓存键 | 世界位置 → 哈希体素（多级对数网格） | (mesh, card, texel) → 表面参数化坐标 |
| 缓存内容 | 仅 radiance（+ 样本数、可选方向性 SH） | 材质属性（albedo/normal/emissive/depth）**和** 累积光照 |
| 分辨率由谁决定 | 到相机距离（view-adaptive、自动粗化） | 网格重要性/屏幕占比 + 卡片布局 |
| 是否提供几何/可见性 | **不提供**，求交永远走真实 BVH | **提供**，卡片即求交几何（近似的“远景世界”） |
| 是否需离线预处理 | **不需要**，纯运行时 + 纯 shader | **需要**（Mesh Cards；skeletal/spline/程序化网格只能退化处理） |
| 数据来源 | 复用你的 path tracer 稀疏采样 | 表面抓取（Nanite 多视图光栅化）+ 直接光 + 间接光 | 
| 更新预算与收敛 | 每帧 ~4% 像素；`staleFrameNumMax` 控制淘汰 | tile/重要性预算摊销；`Final Gather Lighting Update Speed` 控制追赶速度 |
| 关键失效模式 | 体素比几何粗 → 薄墙泄漏；高光/近镜面失真；快速变光滞后；哈希碰撞 | 卡片覆盖不足（粉色区）；轮廓泄漏/远景发糊；小物体被剔除；相机快速移动时 Lumen Scene 追赶不及 |
| 内存量级 | 定值（默认 160 MiB @ $2^{22}$），与场景规模无关 | 与**纳入 Lumen Scene 的网格表面积**成正比，随世界规模增长 |
| 空间覆盖 | 相机中心 clipmap，远处无限粗化（理论上无硬边界） | 硬边界：200–800 m，超出只有屏幕追踪；HWRT 另配 Far Field（默认 10 km，需 HLOD1） |
| 与渲染器耦合 | **极低**（任意 RT 管线可插，三 pass 改写） | **极高**（Nanite、距离场、VSM、Lumen 场景更新、流送） |
| 视角相关性 | 世界空间，可跨相机复用；仅分辨率分配隐含视点 | 世界/物体空间，完全 view-independent |

## 四个“理念级”差别（比参数更重要）

<details>
<summary>1. 键的选择：哈希空间 vs 表面参数化</summary>

SHARC 以**位置**为键：$O(1)$ 查表、无需预处理、动态几何随便动；代价是**碰撞**、空体素浪费、以及“体素永远不如几何细”。Lumen 以**表面**为键：零碰撞、分辨率可精确投到脸上（卡片的 texel 网格），代价是**必须事先知道表面长什么样**（离线卡片 + 抓取同步），且卡片是轴对齐盒面的粗近似。

**一句话**：SHARC 用“空间换通用性”，Lumen 用“预处理换保真度与覆盖面”。
</details>

<details>
<summary>2. 是否吞掉可见性 —— 决定了二者的能力上限</summary>

SHARC **完全不碰可见性**：所以它不会产生“代理几何和真实几何不一致”这类错误，也不会有轮廓泄漏那种典型 Lumen 味的问题；但它**在屏幕外什么也帮不上**——相机转过去那些区域照样要真追踪、照样噪。

Lumen Surface Cache **把可见性也一起近似了**：这既是它能做“屏幕外 GI / 远景反射 / 200 m 外的天空遮蔽”的原因，也是粉色区、薄墙漏光（墙建议 ≥10 cm）、单网格建模失效这些限制的根源。**代价和收益是同一件事。**
</details>

<details>
<summary>3. 时间性：像素覆盖驱动 vs 重要性驱动</summary>

SHARC 的收敛是���**屏幕像素覆盖**推进的（每帧随机挑 4% 像素），所以“没被扫到的屏幕区域”靠 Resolve 的历史值撑着；瞬变光要 `SHARC_ENABLE_RESPONSIVE_LIGHTING` 才跟得上。

Lumen 的收敛由**场景重要性 + 抓取节流**驱动，所以典型症状是“相机快移时 Lumen Scene 落后于视野，GI poppin 再追上来”，以及 `Final Gather Lighting Update Speed` 这类可调追赶速度的旋钮。
</details>

<details>
<summary>4. 可移植性：库 vs 管线</summary>

SHARC 只交付 shader 头 + 三 pass 范式，任何自有 path tracer（离线渲染器、RTX Remix 类模组、自研引擎）都能插入；它甚至不规定你的直接光、采样器、降噪器。

Lumen Surface Cache 是 UE 渲染器的一个**内部阶段**，你无法把它拿到别的引擎——因为它的正确性依赖整体的 Nanite 抓取、全局距离场、虚拟阴影图、Lumen 场景流送。它是“UE 的解决方案”，不是“一个可复用的缓存组件”。
</details>

## 最后一条容易被忽略的对应关系

<details>
<summary>Lumen 里“最像 SHARC 的东西”是谁（附验证方式）</summary>

- **SHARC ≈（Lumen Radiance Cache + Screen Probe 体系）的位置**：都是以稀疏探针/条目在世界空间做时间累积、被消费为“命中点的入射辐射度”。而 Surface Cache 更像是“**求交加速结构 + 材质图集**”，其光照是“被缓存的对象”而非缓存机制本身。
- 因此判断标准很简单：
  - 问“**光追到哪去了、那里长什么样**” → Lumen Surface Cache（几何代理）。
  - 问“**这条路径太长太吵，能不能提前收尾**” → SHARC / Radiance Cache（辐射度记忆化）。
- 想自己确认 Lumen 侧细节，可用的观察入口：`r.Lumen.Visualize.CardPlacement 1`、View Mode → Lumen → Surface Cache、`r.LumenScene.FarField=1`。我上面对 Lumen 内部（如 per-mesh atlas 的 texel 预算、Radiance Cache 的探针组织）的表述属于**公开资料的定性描述**，具体数值随 UE 版本变化，建议以你所用版本的 ProfileGPU/`r.Lumen.*` 实测为准。

</details>

## 选型建议

| 你的情况 | 更该用哪个 |
|---|---|
| 自己写 path tracer，痛点是噪声和路径深度、想 60 fps 出可接受画质 | **SHARC**（可直接插，约 160 MiB 起） |
| 需要屏幕外 GI、远景、无预处理的动态世界，且已在 UE5 | **Lumen Surface Cache**（配合 `Max Lumen Mesh Cards`、`Lumen Scene Detail`、`Final Gather Lighting Update Speed` 调优） |
| 想要“卡片式代理可见性”但不在 UE 里 | 借用 SHARC 做辐射度，几何代理得自己搞（NDF/卡片 BVH） |
| 场景有大量薄壁/叶片/近镜面 | SHARC 需开 SH 编码 + 锥角判据，仍会糊；Lumen 需 HWRT + Hit Lighting，代价高 |

**一句话记法**：SHARC 缓存的是“**空间这一点的光**”，Lumen Surface Cache 缓存的是“**这块表面的光，并且这块表面就是场景本身**”。前者是优化，后者是表示。
