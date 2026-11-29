# Unity HDRP FPTL光照机制解析

## 🧑‍💻 User

unity hdrp fptl( Fine Pruned Tiled Lighting)光照是什么

---
## 😀 默认助手 (7)

## HDRP 的 FPTL（Fine Pruned Tiled Lighting）

**FPTL = Fine Pruned Tiled Lighting（精细剪枝分块光照）**，是 HDRP 中用于**前向渲染路径（Forward）**下的**逐像素光源剔除**技术。简单说：它是「分块光照（Tiled Lighting）」的升级版，在传统 Tile-based 基础上多做了一层精细的**剪枝（Pruning）**，以减少每个像素需要计算的光源数量。

---

### 1. 要解决的核心问题

前向渲染的每个像素，理论上都要遍历场景中所有相关光源，复杂度就是：

$$
\text{Cost} = \text{Pixels} \times \text{Lights}
$$

HDRP 支持大量实时光源（点光、聚光、矩形面光），全遍历会带来大量无意义的光照计算。分块光照的思路是：把屏幕划分成 $16\times16$ 像素的 tile，先算出每个 tile 影响到的光源列表，让该 tile 内所有像素只循环这些光源。

### 2. 传统 Tiled 的不足 & “Fine Pruned” 的含义

普通 Tiled 光照只做一次**粗粒度剔除**：用光源的包围球/包围盒与 tile 的屏幕矩形做相交测试，相交就算“影响该 tile”。

问题在于，tile 内的光源其实只覆盖了 tile 的一小部分区域，导致**过度保留（over-conservative）**：一个 tile 里可能保留了 10 个光源，但每个像素真实只被 1~2 个光源照到，其余仍是白算。

FPTL 的“**Fine Pruned（精细剪枝）**”正是在此基础上做第二级剪枝：

| 阶段 | 粒度 | 做法 |
|---|---|---|
| 粗剔除 | 每个 tile | 光源 AABB 与 tile 视锥/包围盒相交测试 |
| 精细剪枝 | tile 内的光源条目 | 进一步按光源在 tile 内的实际覆盖范围排序/筛选，把明显不相关的条目裁掉 |

最终每个 tile 得到一个**紧凑、排序过的光源索引列表**，`tile` 内像素遍历时提前 break（因为列表按重要性/覆盖排序），显著减少无效迭代。

### 3. HDRP 中的实际配置位置

在 HDRP Asset 的 **Lighting** 区域：

- **Light Loop Mode / Light Cluster** —— HDRP 用 **Light Cluster（光源聚类）** 结构承载这套数据。
- **Cluster Resolution** 一般固定为 $16\times16$ 像素分块（可调）。
- **Maximum Lights per Cell**（每 cell 最多光源数）—— 决定每个 tile 光源列表的上限，超出的光源会被丢弃（会有光照缺失）。
- **FPTL 只在 Forward 渲染路径下生效**。Deferred（延迟）路径用的是 per-pixel 光源索引列表，不使用 FPTL。

> 注：不同 HDRP 版本（尤其是 2021 → 2022 → 2023 → HDRP 17/Unity 6）UI 名称有调整，例如早期版本在 Lighting 下直接有 “FPTL” 相关设置，较新版本合并到 Light Cluster / 光源循环设置里。

### 4. 优缺点

**优点**
- 相比逐像素全遍历，大幅降低分支和采样次数，前向路径下性能显著提升。
- 内存较小：按 tile 存索引列表，而不是每像素存列表。
- 对大量小范围点光/聚光（街灯、灯泡、粒子光）效果最好。

**缺点**
- **“分块”导致的边缘伪影**：tile 边界处的剔除是按 tile 判断的，可能出现 tile 内部分像素未被正确列入光源，或光源在 tile 边缘出现 pop（通常需要靠保守的包围体测试缓解，代价是剪枝不够彻底）。
- **每条光源列表有上限**：`Maximum Lights per Cell` 超出后光源直接被丢弃 → 光照场景复杂时会出现明显的“某个光源突然不亮”。
- **Deferred 路径不用它**：如果项目用 Deferred，讨论 FPTL 意义不大。
- 相比 Clustered（3D 视锥体分簇 / Light List 变体），FPTL 是 2D 屏幕分块，深度方向不区分，纵深上叠很多光源时仍偏保守。

### 5. 与相关概念的区别

- **Tile-based（普通）**：只做 tile 级剔除。
- **FPTL**：tile 级 + 精细剪枝，HDRP 前向的主方案。
- **Clustered / 3D Cluster**：在屏幕 XY 之外再沿 Z 切分，剔除更精确，但数据结构更大、构建成本更高（HDRP 旧版本有过相关实验，现代版本主要用 FPTL + Light Cluster）。
- **Deferred per-pixel light list**：延迟路径的方案，剔除精度高，但受 G-Buffer 带宽限制。

---

### 一句话总结

FPTL 是 HDRP **前向渲染**下的一套**分块（16×16 tile）光源剔除 + 精细剪枝**的光照调度方案：先用光源包围体与 tile 求交做粗剔除，再在 tile 内进一步筛选排序，生成紧凑光源索引列表供像素着色器循环使用，用**少量内存换取大幅减少无效光照计算**，代价是每条列表有上限、可能出现 tile 边界伪影、且只在 Forward 路径生效。

如果你想要具体某个 HDRP 版本（比如 Unity 6 / HDRP 17）里的确切面板路径和参数调优建议，告诉我版本号我可以细说。

---
## 🧑‍💻 User

联网查查这种多光源策略和ue5.6之后的megalight实现有什么区别

---
## 😀 默认助手 (7)

I'll look up current information on both HDRP FPTL details and UE 5.6's MegaLights implementation to give you an accurate comparison.

The official Epic docs page fetched successfully. Let me read it.

Excellent — this is the authoritative source. Let me read the rest of the technique overview.

I now have the authoritative Epic docs. Let me also check a couple of key details on the MegaLights shader implementation (reservoir/denoiser specifics) to ensure accuracy.

搜索引擎被反爬拦截，但 Epic 官方 MegaLights 文档已经完整拿到。为了补充性能参数和实现细节，我再直接抓取官方文档的其余页面。

联网查到了 Epic 官方的 MegaLights 文档（`dev.epicgames.com/documentation/en-us/unreal-engine/megalights-in-unreal-engine`），下面基于官方原文 + HDRP 侧已知信息做对比。

> **说明**：DuckDuckGo / Google / Bing 均返回反爬验证页，无法做二次检索；因此本文关于 MegaLights 的内容全部来自 Epic 官方文档（已读完全文 Technique Overview / Performance / Scalability / Limitations 章节），HDRP FPTL 部分来自以往知识，标注了少量需自校的点。

---

## 一句话结论

**两者根本不是同一个层级的东西。**

- **FPTL** 是**「空间加速结构」优化**：不改光照数学，只改「哪些光源要参与计算」。本质是**保守的分块剔除表**，质量恒定、开销随光源数增长。
- **MegaLights** 是**「蒙特卡洛采样 + 降噪」重写**：直接换了整条直接光照管线，把「遍历所有光源」换成「每像素固定几条射线去采样最重要的光源」。**开销恒定、质量随光源数下降**。

Epic 官方原话正好是这两个的反面：

> *"Where Deferred Shading has a constant lighting quality, the GPU cost increases with the number of lights. Whereas, MegaLights have constant performance, but the quality depends on the lighting complexity at a given pixel."*

而 FPTL 完全属于前者的阵营 —— 它是「Deferred/前向质量恒定」谱系里的效率补丁。

---

## 1. FPTL 的本质：剔除（Culling）

```
所有光源 ──► [粗剔除: 光源AABB ∩ tile] ──► [精细剪枝: tile内二次筛选] ──► 紧凑索引列表
                                                                              │
                                                     pixel shader 遍历列表（有上限，可 break）
```

关键特征：

- **确定性（deterministic）**：同样的场景、同样的相机 → 同样的光照结果，**零噪点、零闪烁**。
- **零延迟信息**：没有时间累积，没有历史帧依赖，相机/光源动起来不会 ghosting。
- **成本模型**：$O(\text{pixels} \times \text{lights per tile})$，**仍然随光源数线性增长**。
- **质量打折扣的地方**：`Maximum Lights per Cell` 溢出 → **光源被直接丢弃、直接不亮**（硬性截断，而非降质）。这是 FPTL 最痛的缺陷。

---

## 2. MegaLights 的本质：随机采样（Stochastic Sampling）

Epic 官方定义（Technique Overview 原文）：

> *"MegaLights is a **stochastic direct lighting technique**, which solves direct lighting through **importance sampling of lights**. It traces a **fixed number of rays per pixel** towards important light sources. If a light source is hit by a ray then that light's contribution is added to the current pixel."*

管线拆解：

| 阶段 | 做什么 |
|---|---|
| **Downsample** | 按 `r.MegaLights.DownsampleMode` 降采样 |
| **Tile Classification** | `TileClassificationMark`（共享自 StochasticLighting 框架，与 Lumen FG 共用） |
| **Light Culling（能量)** | 与 Lumen 共享 `r.LightCulling.*`，**按估计能量剪枝**，低于 `MinSampleWeight` 的光源跳过 |
| **Sample Generation** | 每像素固定 `r.MegaLights.NumSamplesPerPixel` 个样本 |
| **Ray Guiding** | 关键创新：**主动把更多样本导向"可能有影响"的光源**，把更少样本导向"大概率被遮挡"的光源；但仍会**周期性采样被遮挡光源**以检测它是否重新可见 |
| **Trace** | 先打短程 **SSS（屏幕空间）射线**抓小细节 → 出屏/被挡/超长则接 **HW Ray Tracing**（可选 VSM） |
| **Denoiser** | 从随机噪声重建高质量直接光（这也引入了 blur / ghosting 风险） |

配套的 **能量剪枝**与 Lumen 共用同一套 CVar：

$$
w_{\text{light}} = f\big(\text{Intensity}, \text{Distance}, \text{AttenuationFalloff}\big) < \texttt{MinSampleWeight} \Rightarrow \text{cull}
$$

`r.LightCulling.LightAttenuationFalloff` 可以收紧光衰减范围 —— **用"切掉一部分光能量"换取质量和性能**，这是 HDRP 里完全不存在的取舍维度。

---

## 3. 核心对比表

| 维度 | **HDRP FPTL** | **UE5.6+ MegaLights** |
|---|---|---|
| **技术范式** | 空间分块剔除（acceleration structure） | 随机重要性采样 + 降噪（Monte Carlo） |
| **处理的粒度** | $16\times16$ **tile** | **per-pixel**（降采样后 per downsampled-pixel） |
| **成本随光源数** | **线性增长** | **基本恒定** ✅ |
| **质量随复杂度** | **恒定**（但溢出即丢光） | **下降**（噪点/模糊/ghosting）⚠️ |
| **确定性** | ✅ 完全确定 | ❌ 随机、需时域降噪 |
| **是否有噪点** | 无 | 有（降噪后残留） |
| **是否有 ghosting** | 无 | 有（复杂场景加剧） |
| **光源数上限** | **有硬上限**（per cell），超出直接不亮 | 无硬上限，只是降质 |
| **阴影** | Shadow Map / Ray-traced 阴影（分离 pass） | **采样射线即自带软阴影**，RT 或 VSM 二选一 |
| **面光源（Area Light）** | HDRP 支持但成本高 | **原生支持软阴影面光**，是主要卖点 ✅ |
| **体积雾/半透** | 独立 pass 处理 | **同一套采样框架统一处理**（共享 froxel volume）✅ |
| **渲染路径耦合** | 仅 **Forward**（Deferred 不用 FPTL） | **要求 Deferred**（官方明确：**不兼容 Forward Renderer**）✅ 有趣的镜像 |
| **硬件要求** | 纯光栅，无特殊要求 | **HW Ray Tracing + SM6 + wave ops**；仅 PS5/XSX/PC，**不支持移动/Switch/上代主机** |
| **典型失效模式** | tile 边界伪影、cell 溢出丢光 | BVH 简化导致的漏光/自阴影、降噪模糊、ghosting、非轴对齐物体射线开销 |
| **首要优化手段** | 调 cell 分辨率 / 上限、Trim Lights | **收紧光源 bounds、合并小光源为大面光、避免光源嵌入几何体** |

---

## 4. 三个最本质的思想差异

**① 「精确排除」vs「概率近似」**

FPTL 的哲学是：*把不该算的排除掉，剩下的**精确**算*。所以它的精度是二值的 —— 光源**要么在列表里精确计算，要么被丢弃**。
MegaLights 的哲学是：*所有光都可能重要，那就**按重要程度分配采样预算***。它用「采样数」这个连续变量替代了「在/不在列表」这个布尔变量。因此**从"丢光"变成了"变糊"** —— 这是体验上巨大的改善，但依然是 trade-off。

**② 「空间局部性」vs「能量重要性」**

FPTL 的剪枝依据是**几何相交**（光源包围体与 tile 相交吗）。这是纯空间判据。
MegaLights 的剪枝依据是**能量**（这个光源对这个像素的贡献估计有多大），与 Lumen 共享 —— 这是**辐射度量学判据**。一个在屏幕空间相交但能量极弱的光源，FPTL 会算它，MegaLights 会直接扔掉。

**③ 谁承担「阴影」**

FPTL 下光照和阴影是**两个独立问题**（先算 shadowmap/shadow ray，再算 light loop）。
MegaLights 中**阴影是光照采样本身的一部分** —— 射线打不到光源就是没光，天然的软阴影。这就是它「reduce the cost of dynamic shadowing」甚至「reduce the cost of unshadowed light evaluation」的原因（官方原文明确说了后半句，很多人会忽略）。

---

## 5. FPTL 的「下一代」其实不是 MegaLights

如果需要对应关系：

- **MegaLights 的直系前身是 Lumen 的 Stochastic Direct Lighting / RIS（Resampled Importance Sampling）+ 各类 ReSTIR 系方法**，不是 tiled lighting。
- **HDRP 侧真正的对应物是「硬件光追 + RTXDI / 采样式直接光」**，Unity 的 HDRP 有 Raytracing 支持，但没有内建可对标 MegaLights 的完整 stochastic direct lighting + denoiser 方案。
- 从「tiled → 采样」这条演进线看：`Tiled → Clustered → FPTL(剪枝优化) → Stochastic/ReSTIR(换范式)`。FPTL 是第一条线的终点，MegaLights 是另一条线的产物。

---

## 6. 实际选型建议

| 场景 | 建议 |
|---|---|
| 移动端 / Switch / 上代主机 | 只能 FPTL 这类光栅方案 |
| 需要绝对稳定、零噪点的画面（竞技、VR、UI 密集） | FPTL 的确定性是优势 |
| PC/次世代主机 + 大量动态点光/面光（街景、室内设计、大量射灯） | MegaLights 收益巨大 |
| 强方向光（太阳）为主的室外 | Epic **自己建议**：方向光继续用 Deferred + VSM，只把弱光交给 MegaLights（`r.MegaLights.DirectionalLights` 默认关闭） |
| 需要 Forward 管线（MSAA、VR） | MegaLights **不支持**，无解 |
| 项目已有 Lumen HWRT | MegaLights 边际成本低（共享 RT Scene）✅ |

---

<details>
<summary><b>⚠️ 关于 UE 版本：MegaLights 的版本归属（点击展开）</b></summary>

需要澄清一点：**MegaLights 首次作为 Experimental 特性在 UE **5.5** 引入**，5.6 是它成熟度与性能大幅改进的版本（也是被广泛讨论的版本），官方文档 URL 目前指向最新版。如果你是想确认「5.6 相对 5.5 具体改了什么」，这部分我这次没能通过检索拿到可靠的 changelog（搜索引擎全部被拦截），建议直接看 5.6 Release Notes 的 Rendering 章节。上面的技术描述对 5.5/5.6/5.7+ 均成立。

</details>

<details>
<summary><b>📌 FPTL 部分需你自校的细节（点击展开）</b></summary>

以下内容来自我的既有知识而非本次联网核实，HDRP 各版本 UI 差异较大，请以你的版本为准：

- FPTL 仅用于 **Forward** 路径 —— 这点基本确定。
- "Fine Pruned" 的具体剪枝算法细节（是否做了光源覆盖排序、是否用保守 AABB）—— 各版本实现有变化，Unity 未公开完整算法文档。
- `Maximum Lights per Cell` 的确切命名在不同 HDRP 版本里可能已合并到 Light Cluster 设置下。

如果你能告诉我 HDRP 版本号，我可以针对性地核对。

</details>

---

**核心记忆点**：FPTL 是「**少算**」（剔除），MegaLights 是「**少算但估算得更聪明**」（采样）。前者保精度丢光源，后者保光源丢精度 —— 而玩家对「一个灯不亮」的感知，远强于对「有点糊」的感知，这就是 MegaLights 路线的根本合理性。

---
## 🧑‍💻 User

那对比mobile管线的实现有什么区别（urp）

---
## 😀 默认助手 (7)

I'll research URP's mobile lighting path (Forward+, per-Object Light limits) to make this comparison accurate rather than from memory.

The page is minified into huge lines. Let me fetch cleaner text versions instead.

好的，官方确认了 Forward+ 的机制。我再抓取「Light limits in URP」页面，这是移动端光源限制的关键权威来源。

官方确认了关键的移动端光源上限数字。我再抓取 Light component 的 per-pixel/per-vertex 说明与光照设置页，补齐细节。

我已经拿到三份官方文档源（Forward+/Forward 路径说明、Light limits、Universal Renderer 设置）。现在补最后一份关键文档：URP Asset 的 Additional Lights 设置（Per Object Limit 与 Rendering Path 判定）。

联网拿到 4 份 Unity 官方文档（Forward/Forward+ 路径、Light limits、Universal Renderer、URP Asset），下面基于原文对比。

---

## 结论先说

**URP 移动端根本不在「多光源策略」这个赛道里。** 它有三档方案，其中真正的移动端默认方案是**「按 GameObject 全遍历 + 硬上限」**——这比 FPTL 还要原始一代：

| URP 方案 | 剔除机制 | 移动端可用 |
|---|---|---|
| **Forward（移动默认）** | 无空间剔除，**per-Object 全遍历 + 硬裁剪** | ✅ 主力 |
| **Forward+** | **屏幕 2D tile 分块**（几乎就是 FPTL 的简化版） | ⚠️ 可行但非默认 |
| **Deferred / Deferred+** | per-pixel G-Buffer 光源列表 | ❌ TBDR 基本不可用 |

所以问题的真正答案是：**URP 移动端的默认光照策略，是 FPTL 的「史前版」；而 Forward+ 才是 FPTL 的「同时代同族兄弟」。**

---

## 1. URP Forward（移动端默认）：per-Object 硬上限

Unity 官方 *Light limits in URP* 原文：

> *"If you use the default **Forward** rendering path, the Universal Render Pipeline (URP) has a maximum of **9 lights for each GameObject**: **1 Main Light**, which is a per-pixel light by default... **8 Additional Lights**, which are also per-pixel lights by default. You can set them as per-vertex lights instead."*
>
> *"There are also the following limits per camera: Desktop and console: **256** Additional Lights / **Mobile: 32** Additional Lights / **OpenGL ES 3.0 and earlier: 16** Additional Lights."*

这套机制的本质：

```
每个 GameObject（Renderer）
    ├─ 收集影响它的光源
    ├─ 按某种重要性排序
    ├─ 只取前 N 个（Per Object Limit 滑块，默认 4，上限 8）
    └─ 在同一个 shader pass 里 for 循环 N 次
         └─ 第 N+1 个及以后的光源 ──► 直接不存在
```

**三个致命特征：**

1. **完全没有空间剔除**。判据是「光源包围体是否与 GameObject 包围盒相交」——粒度是**整个物体**，不是 tile、不是 pixel。
2. **Per Object Limit 是硬截断**（URP Asset → Lighting → Additional Lights → Per Object Limit）。一个 100 米长的大地面被 30 个灯照亮，仍然只看得到 4~8 个。
3. **unshadowed 也一样贵**。因为循环次数固定，不投影的灯也要付 BRDF 计算成本。

### 它带来的典型画面 bug

| 现象 | 原因 |
|---|---|
| 大网格上出现「灯光的矩形边界」 | 单一物体被切到不同灯集，网格顶点处光照不连续 |
| 走过一串路灯，某盏灯突然亮/灭 | 灯进/出该物体的前 N 名排序 |
| 地板上一块块方形的光斑消失 | 该物体 Additional Lights 名额耗尽 |
| 策划把 20 个灯堆一个房间，只有 4 个生效 | 硬上限，无任何降级缓冲 |

这就是为什么 Unity 官方文档在 **Forward+ 页面**直接写明：*Forward+「reduces the number of lights Unity calculates for each GameObject」*。

---

## 2. URP Forward+：这才是 FPTL 的同族

Unity 官方 *Forward and Forward+ rendering paths* 原文：

> *"The **Forward+** rendering path is similar to the Forward rendering path, but there's **no limit to the number of lights that can affect each GameObject**. There's still a limit on the number of lights visible per-camera... Unity **divides the screen into tiles**, then identifies which lights affect which tiles. When Unity calculates the lighting for a GameObject, it uses only the lights that affect **the tile the GameObject is in**."*

原文同时明确：

> *"Unity **ignores** the following settings if you select the Forward+ rendering path: Additional Lights in the URP Asset / Main Light in the URP Asset / **Additional Lights > Per Object Limit** in the URP Asset..."*

**与 HDRP FPTL 的对应关系：**

| 项目 | URP Forward+ | HDRP FPTL |
|---|---|---|
| 分块粒度 | 屏幕 tile | 屏幕 $16\times16$ tile |
| 剔除依据 | 光源影响 ∩ tile | 光源 AABB ∩ tile |
| 剪枝层级 | 单级（tile 即完成） | **两级（粗剔除 + Fine Pruned 精细剪枝）** |
| per-cell 光源上限 | 有（受 forward+ light buffer 限制） | 有（`Maximum Lights per Cell`） |
| Per-Object 上限 | **取消**（这是改善重点） | 本来就没有 |
| 渲染路径 | Forward+ 专用 | **HDRP Forward 专用** |

> ⚠️ **两者都在 Forward 系路径下生效，都不与 Deferred 共存** —— 这条规律在 Unity 两套管线里一模一样。

**URP Forward+ 相对 FPTL 少的那一层，就是「Fine Pruned」。** FPTL 的额外精细剪枝在 tile 内再筛一遍光条目、排序、提前 break；URP Forward+ 停留在「tile 级光源列表」这一层，所以它每个 tile 的列表更臃肿，`light loop` 迭代次数更多。

---

## 3. 三方横向对比（这是重点）

| 维度 | **URP Forward（移动默认）** | **URP Forward+** | **HDRP FPTL** | **UE MegaLights** |
|---|---|---|---|---|
| **剔除粒度** | **整个 GameObject** | 屏幕 2D tile | 屏幕 2D tile + 精细剪枝 | **per-pixel 采样** |
| **per-object 光源上限** | **9（1+8）硬上限** | 无 | 无 | 无 |
| **per-camera 上限** | **Mobile 32** / ES3 16 / PC 256 | 有（light buffer 上限） | 有（cell 上限） | 无硬上限 |
| **成本随光源数** | **物体内线性**（但被 N 截断） | tile 内线性 | tile 内线性 | **基本恒定** |
| **确定性** | ✅ | ✅ | ✅ | ❌（随机 + 降噪） |
| **光源超限后果** | **灯直接消失**（最严重） | 灯被丢弃 | 灯被丢弃（cell 溢出） | **变糊/噪点**（最温和）|
| **大网格光照连续性** | ❌ 明显接缝 | ✅ 改善 | ✅ | ✅ |
| **移动端可用** | ✅ 主力 | ⚠️ 可行非默认 | ❌（HDRP 不支持移动） | ❌（不支持移动） |
| **面光源软阴影** | ❌ | ❌ | HDRP 支持但贵 | ✅ 原生 |
| **硬件要求** | 极低 | TBDR 可用 | 桌面/主机 | HW RT + SM6 |
| **Forward+ 依赖** | — | — | — | — |
| **与 MSAA 共存** | ✅ | ✅ | ✅ | — |

---

## 4. 关键洞察：移动端的硬约束是什么

对比下来，**移动端（TBDR）的三条铁律**决定了它不可能走 MegaLights 路线：

**① 带宽是第一成本，不是 ALU**

移动 GPU 是 Tile-Based Deferred Rendering（TBDR），片上的 tile memory 极小。任何需要「读回 G-Buffer」「多次铺 HDR 附件」「全屏额外 pass」的方案，带宽成本都会爆炸。
- 这就是 URP 官方在 *Universal Renderer* 文档里反复警告的：
  > *"On mobile devices, the **After Transparents** option can lead to a **significant improvement in memory bandwidth**... When this occurs, Unity **stores the contents of the Color Buffer in the main memory, and then loads it again**... The impact increases **significantly when MSAA is enabled**."*
- **Deferred / MegaLights 的 G-Buffer 与多 pass 结构在移动上是天然禁区。**

**② 没有硬件光追**

MegaLights 官方明确：仅 PS5 / XSX / 支持 HW RT 的 PC，**不支持 mobile / Switch / 上代主机**。移动端的采样方案无从落地。

**③ 硬上限思维 vs 降级思维**

移动端预算极紧，引擎设计哲学是「**保证恒定成本，宁可丢掉你也不能掉帧**」。所以 URP Forward 用了最粗暴的硬上限 `9 lights / GameObject`。这在桌面看是 bug，在移动上是 feature —— **它让最坏情况可预测**。

而 MegaLights 是反过来的：**恒定成本，接受质量下滑**。两者目标居然一致（成本恒定），但实现路径完全相反（硬丢弃 vs 软降质）。

---

## 5. 演化脉络（把四次回答串起来）

```
      成本可预测性优先 ◄──────────────────────► 画质可扩展性优先
              │                                        │
    ┌─────────┴──────────┐                  ┌──────────┴─────────┐
    │                    │                  │                    │
URP Forward        URP Forward+         HDRP FPTL          UE MegaLights
per-Object        屏幕tile剔除          tile + 精细剪枝      per-pixel 采样
硬上限9灯          取消object上限        cell上限            降噪换上限
(移动端唯一解)     (移动端可选)         (桌面/主机Forward)   (次世代主机/PC)

         ◄── 剔除（Culling）路线 ──►  │  ◄── 采样（Sampling）路线 ──►
```

**每一代做的都是同一件事：把「剔除粒度」从粗到细推进，从而推迟「光源被丢弃」的那一刻。**

- URP Forward：粒度 = 物体 → 9 灯就丢
- URP Forward+ / HDRP FPTL：粒度 = tile → 一个 tile 内几十灯才丢
- MegaLights：粒度 = pixel → **根本不丢，只是变糊**

**「丢光源」这个失效模式，在这条演进线上被一步步推向无限远。** 这就是为什么 MegaLights 的体验提升是质变而非量变。

---

## 6. 实战选型

| 你的情况 | 该用哪个 |
|---|---|
| 纯移动端、低中端机、开 MSAA、VR | **URP Forward**，把 Per Object Limit 调好（默认 4，能省则省），用 well-managed light budget |
| 移动端但要「一个房间很多灯」+ 中高端机 | **URP Forward+**（注意 `Main Light` / `Additional Lights` 设置全部失效，别白调） |
| 桌面 URP 项目 | 优先 Forward+，比 Deferred 更省带宽、MSAA 友好 |
| 桌面 HDRP 项目 | FPTL（Forward）或 Deferred，视 MSAA 需求 |
| 次世代主机 / 高端 PC + 海量动态面光 | **MegaLights**（但别用 Forward，官方不兼容） |
| 移动端想上「采样式光照」 | 目前无成品方案，只能自研精简版（如移动 ReSTIR + 极低采样数），风险高 |

---

<details>
<summary><b>📌 官方文档依据与未核实项（点击展开）</b></summary>

**本次联网核实（Unity 官方文档，已读原文）：**
- Forward / Forward+ 路径机制、tile 分块、`Per Object Limit` 被 Forward+ 忽略 → *Forward and Forward+ rendering paths in URP*
- 9 灯上限（1 Main + 8 Additional）、per-camera 上限 256/32/16 → *Light limits in URP*
- Rendering Path 选项、Depth Priming 在 TBDR 上的限制、After Transparents 的带宽影响 → *Universal Renderer asset reference*
- `Per Object Limit` 滑块语义、`Additional Lights: Per Vertex/Per Pixel/Disabled`、`Ignore this setting if Forward+` → *Universal Render Pipeline asset reference*

**MegaLights 部分**来自上一轮已核实的 Epic 官方文档（*MegaLights in Unreal Engine*），本次未重复抓取。

**未核实 / 来自既有知识，请自行校验：**
- URP Forward 的默认 `Per Object Limit` 具体默认值（我记忆中为 4，滑块上限 8）—— 官方 spine 文档未给出默认数字，请以你的 URP Asset 实际显示为准。
- Forward+ 的 tile 尺寸与内部 light buffer 上限的具体数值，Unity 未在用户手册公开（在 `ForwardLights.cs` / URP 源码中）。
- URP Forward 光源排序的具体算法（距离 vs 屏幕占比）Unity 未文档化。

</details>
