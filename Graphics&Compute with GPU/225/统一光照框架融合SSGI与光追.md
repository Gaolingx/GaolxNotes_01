# 统一光照框架融合SSGI与光追

## 🧑‍💻 User

难道就没有一种可以把ssgi、ssr、rtr、ddgi在一个统一框架中完美融合的框架吗
让直接光间接光，无论是屏幕空间还是来自rt的都能很好的共存，并智能的去调度各自的能力 不浪费光追算力 也能很好的利用sst的特性 不打架 并且能稳定的收敛到一个最优解
类似lumen的finalgather

---
## 😀 默认助手 (7)

## 先给结论

你所描述的这个东西，**在数学上是存在的，在工程上只有“近似正确的版本”，而且各家都在朝同一个抽象收敛**。

关键要转变认识：不要把这四者当成“四个可以叠加的特效”，而应当把它们看成**同一个渲染方程积分的四个估计器（estimator），它们各自有偏差、各自有定义域、各自有成本**。只要在“积分层”合并，就不会冲突；一旦在“像素层”合并（$L = L_{SS} + L_{RT}$、`lerp(ssgi, rtgi, mask)`），就必然冲突。

你说“类似 Lumen 的 Final Gather” —— **Lumen 的 Final Gather 恰恰就是“统一框架”这件事本身的原型**：它把所有射线都归约成一句 `radiance along ray`，命中之后统一去一个**辐射度缓存**取值，而屏幕空间、Surface Cache、HWRT 只是这句话背后的**回退链（fallback chain）**。SSGI 不是一张要拿去混合的图，它是**缓存的写入者**。这是整个设计里最核心的一招。

---

## 一、先说清楚：它们为什么一定会“冲突”

| 冲突机制 | 具体表现 | 修法 |
|---|---|---|
| **双重计能** | SSGI 结果再乘 AO，或 RTGI 与 SSGI 相加 | 全链路只允许一次 $f_r \cos\theta$ 求值、一次可见性项 |
| **定义域不同却当同一层** | SSR 只有屏幕内支撑，RT 有全场景，混合后出现硬边/接缝 | 用 MIS 权重而不是 alpha，见 §2 |
| **BRDF 近似不一致** | SSR 走 split-sum，RT 走 MC 采样，粗糙度中间段能量对不上 | 统一到同一套 BRDF 采样 + 预滤波远场作为“粗糙度上限” |
| **远场假设不一致** | DDGI 的天空/雾、Surface Cache 的 sky、屏幕外的反射探针各说各话 | 远场只允许**一个**权威源（World Radiance Cache 或 sky），其余降级为它的 LOD |
| **时间域互相污染** | SSGI 历史与 RTGI 历史分别 reproject，clamp 阈值打架 | 单一历史缓冲 + 单一 clamp（在 cache 层做，不在像素层做） |
| **延迟管线边界** | 半透明/前向物体拿不到 SS 数据 | 让缓存成为唯一契约，前向物体查缓存即可 |

本质：**你在对同一个被积函数做两次独立估计，然后把两个有偏估计相加**。这在统计上必然过能量或欠能量。

---

## 二、正确的心智模型：一个积分，多个提议分布

渲染方程：

$$L_o(x,\omega_o) = L_e(x,\omega_o) + \int_{\Omega} f_r(x,\omega_i,\omega_o)\,L_i(x,\omega_i)\,(\omega_i\cdot n)\,d\omega_i$$

每个技术本质是选了一个**提议分布** $p_k$ 和一个**被积域** $\Omega_k$：

- **SSR/SSGI/SST**：$p_{SS}$ 支撑在屏幕内可见几何上，方差极低但支撑窄（off-screen 直接丢）
- **HWRT/RTR**：$p_{RT}$ 支撑全域，方差高、成本高
- **DDGI**：$p_{DDGI}$ 是极低频、极便宜的“宽核”提议，几乎零方差但偏差大
- **远场/天空/预滤波探针**：$p_{far}$，作为粗糙度大于阈值时的解析解

正确的合并是 **MIS**，不是加法：

$$\hat L = \sum_k \sum_j w_k(x_{k,j})\,\frac{f_r\,L_i\,\cos\theta}{p_k(x_{k,j})},\qquad \sum_k w_k \equiv 1$$

用 balance heuristic：

$$w_k(x) = \frac{p_k(x)}{\sum_m p_m(x)}$$

这里有个非常漂亮的推论：**SSR 不再是“反射效果”，它只是“对镜面方向、屏幕内那个精确命中点，提供了一个近乎 delta 的高质量提议”**；当光线飞出屏幕，$p_{SS}(x)=0$，权重自动交给 $p_{RT}$ 或 $p_{cache}$，**接缝在数学上消失了**，不需要任何 mask 或 fade。

现代实现用 **RIS/ReSTIR（GRIS）** 把这个式子工程化：

$$\hat L = \sum_{i=1}^{M} W_i\, f(x_i)\,\hat L(x_i),\qquad W_i=\frac{1}{M}\sum_{j=1}^{M}\hat p_j(x_i)$$

$M$ 个候选样本可以**分别来自不同技术**，重采样时用各自的 pdf 加权 —— 这就是“异构技术无偏融合”的标准答案（GRIS 处理了 reservoir 之间的相关性，避免朴素 MIS 的偏差）。**“智能调度”在数学上就是“选择提议分布”，而“不浪费光追算力”就是“让 RT 只做那些缓存答不好的样本”。**

---

## 三、统一框架的四个支柱

### 3.1 支柱一：统一辐射度查询接口 + 回退链

这一条直接消灭 SSGI / SSR / RTR / DDGI 的**边界**。所有技术都只是这条链上的一个 provider：

```hlsl
// 唯一出口：沿射线取辐射度。调用方永远不知道命中的是谁。
RadianceSample QueryRadiance(Ray r, float tMax, uint lobe)
{
    RadianceSample s;

    // L0: 屏幕空间追踪（短射线、镜面/近距、高质量、近乎零方差）
    if (ScreenTrace(r, tMax, s))              return s;

    // L1: 世界空间辐射度缓存 / DDGI 探针（低频、近零方差、有偏）
    if (WorldCache.Sample(r, s))              return s;

    // L2: 硬件光追（全域、高方差、真几何）
    if (TraceSceneHW(r, tMax, s))             return s;   // 未命中则落 L3

    // L3: 远场唯一权威（sky / height fog / 预滤波环境 + BRDF LUT）
    return FarField(r, lobe);
}
```

要点：

- **一条射线只产生一个结果**，绝不返回“SS 结果 + RT 结果”让上层混合
- **回退顺序不是按“技术先进程度”，而是按“方差/偏差/成本”**：屏幕 → 缓存 → 光追 → 解析远场
- 上层拿到的是**同一个量的估计**，所以可以放心地去噪、可以放心地做 MIS

> 这就是 Lumen 的骨架：`Screen Traces → (Surface Cache / World Radiance Cache) → HWRT → Far Field`。SSGI 在这个结构里的身份是 **screen-space radiance cache 的写入者**，而 Final Gather 的射线去读它。**读写分离，天然不冲突。**

### 3.2 支柱二：统一缓存 —— DDGI 只是“最粗的那一级 LOD”

这是最容易做错的地方。DDGI 常被当成“另一套 GI 系统”，其实它是**同一套辐照度场的粗粒度表示**。把它和屏幕探针、世界缓存放到**同一个多级结构**里：

| 级别 | 载体 | 分辨率/更新 | 扮演角色 |
|---|---|---|---|
| **L0** | 屏幕空间探针（Screen Probe Radiance Cache） | 每帧、低分辨率、1–4 条射线 | 高频、屏幕内、可被最终 gather 复用 |
| **L1** | 世界空间哈希网格缓存 / 神经缓存 | 时间切片（每帧更新 1/N） | 中频、跨帧摊销、抗遮挡变化 |
| **L2** | DDGI 探针网格 / SDF 全局场 | 每帧部分更新 | 低频、极便宜、大范围“底噪” |
| **L3** | 天空 / 雾 / 预滤波环境图 | 解析 | 远场解析解 |

**关键规则：同一像素只允许从“一个级别”取主能量，其余级别只参与 MIS 权重**，且**粗级别的值必须由细级别训练的**（自顶向下 feed、自底向上 aggregate），否则两级各自为政就会冲突。

这里有一个必须说清的偏差问题：**缓存是偏的**。Surface Cache 用的是卡片几何，不是真几何；DDGI 用的是探针插值。所以“收敛到最优解”实际上要收敛到**一个自洽的不动点**（cache 的 fixed point），而不是 ground truth：

$$L^{(n+1)} = \mathcal{C}\big[\,\mathcal{Q}[L^{(n)}]\,\big]$$

如果你把 HWRT 和 Surface Cache 混着喂，这个迭代就会有**两个不动点**，表现为闪烁/呼吸。**要么全用同一几何表示（都走 HWRT + 真几何，UE 5.4+ 的方向），要么让粗级别严格只作为细级别的“预条件”，不参与最终能量分配。** 这是最重要的一条经验。

### 3.3 支柱三：统一采样 —— 用“射线分派”（dispatch）做智能调度

“智能调度”在实现层不是 if-else 写在 shader 里，而是**按射线属性分桶 + 由统一估算器决定每条射线的采样预算**：

| 判据 | 走哪条 | 理由 |
|---|---|---|
| 交点深度在屏幕内 + 射线短 | **SST** | 零方差，几乎免费 |
| 粗糙度 < 0.15，镜面 lobe | **SSR（随机化）+ RT 兜底** | 屏幕内精确，屏幕外交给 RT |
| 粗糙度中段 | **RT + 缓存复用** | split-sum 失效区，必须真采样 |
| 粗糙度 > 0.4 | **世界缓存 / DDGI，不发射线** | 高频细节对该 lobe 不可见，打光追纯浪费 |
| 历史置信度低（disocclusion、光源变动、相机快移） | **提高预算** | 花在刀刃上 |
| 历史置信度高、方差估计低 | **降到 0–1 spp，重用 reservoir** | 省算力 |
| 距离 > 缓存有效半径 | **降级到 L2/L3** | 远场高频无意义 |

配套的基建：

- **D3D12 Work Graphs / SER**：让 SST、RT、缓存更新、去噪各自成为独立 node，由 GPU 动态分发 —— 这是“异构调度不浪费”的现代硬件答案（也解决了波前占用率问题）
- **时空 reservoir 复用（ReSTIR GI）**：一条 RT 样本被历史与邻域复用 N 次，等效于把 RT 算力摊薄
- **每帧只更新 1/N 的缓存单元**（DDGI 的经典做法），把连续收敛成本平摊到帧

### 3.4 支柱四：统一收敛 —— 收敛判据必须是“误差”，不是“帧数”

稳定收敛的核心不是“多打几条光线”，而是**预算分配器（budget allocator）**：

$$\text{rays}(x) \;\propto\; \sqrt{\operatorname{Var}[\hat L(x)] \cdot \text{importance}(x)} \;/\; \text{cost}(x)$$

- $\operatorname{Var}$ 用**去噪器自己的残差估计**来近似（例如 SVGF/时空滤波的 variance buffer，或 history 长度反比）——这几乎是免费的
- $\text{importance}$ 用**最终像素贡献**（亮度 × BSDF 峰值）近似，让暗部/低贡献像素少打光
- **clamp 值与 history 长度联动**：history 越长 clamp 越紧，防止“幽灵”；反之放开，防止“糊”

这样收敛行为是**能量单调的**（每帧只可能补足欠采样，不会过冲），才谈得上“稳定”。

---

## 四、现成方案盘点：最接近你描述的东西

<details>
<summary><b>展开：五条路线的定位与差距</b></summary>

**1. Lumen / UE 5.4–5.6（最接近“生产可用”）**
- Screen Probe Radiance Cache + Surface Cache + HWRT + Final Gather 的四级回退，**已经是你描述的结构**
- 「不打架」靠的是**读写分离**：SSGI 写缓存，Final Gather 读缓存
- 「智能调度」靠的是**粗糙度/距离驱动的降级 + 自适应追踪**
- 现存短板：反射那条链（SSR / reflection captures / Lumen rough reflections）历史上仍是“层叠式”的；直接光还是 VSM，尚未和间接光统一到一个估算器里。UE 5.5+ 的 World Radiance Cache / Megalights 在补这一块

**2. Radiance Cascades（Sannikov, 2024）—— 数学上最“完美融合”的**
- 核心：把屏幕空间 GI、探针、光追统一成**区间层级（interval hierarchy）**，用**透射率合成的可加性**做 merge：
$$L_{[a,b]} = L_{[a,m]} + T_{[a,m]}\,L_{[m,b]}$$
- 这恰好是“不重复计能”的严格数学形式：合并的是**互不重叠的区间**，而不是两个独立估计
- 屏幕空间版和 3D 版同一套公式，DDGI 就是层级里最粗的那一层
- 短板：工程化程度低，动态场景与去噪整合还在探索

**3. ReSTIR（DI / GI / PT）+ GRIS —— 采样层最“无偏”的**
- 异构候选统一进 reservoir，用 MIS 权重合并，**直接消除“SS 和 RT 打架”的统计根源**
- 短板：它只解决“采样”，不解决“缓存与 LOD”，需要和 §3.2 结合

**4. NRC / NTC（神经辐射缓存）—— 表示层最“统一”的**
- 所有技术退化为**为同一个神经 latent 场产生训练样本**；着色时只查这个场
- 这是“一个框架”最彻底的形态：SS/RT/DDGI 都只是数据源
- 短板：训练稳定性、收敛保证、A/硬件友好度，目前只在离线/半离线可用

**5. RTXGI / DDGI 2.0 + NRD —— 最“能落地”的低频底座**
- 适合当 §3.2 里的 L2 级，而不是当独立 GI 系统

</details>

---

## 五、为什么“完美”不可能 —— 但“正确”是可能的

必须直说三件事：

1. **屏幕空间的信息缺失是不可恢复的**。SST 只能提供屏幕内可见的辐射度，off-screen 的部分只能靠缓存/光追**猜**。所以任何“融合”都是“用有偏的远场去补不可见区”，偏差不可能为零。
2. **缓存的偏差决定了收敛的不动点**。你能做到的是**自洽**（无接缝、无双重计能、能量随帧单调收敛），而不是“等于 path tracing 的参考解”。工业上的正确做法是：**让缓存误差成为唯一的系统性误差源，并且它随更新帧数单调下降**。
3. **“完美融合”的正确表述是**：$$\text{统一} = \text{统一积分器} + \text{统一回退链} + \text{统一缓存} + \text{MIS 采样} + \text{误差驱动预算}$$ 这五件事做到，你就能得到你列出的**全部**性质：共存、不浪费算力、用足 SST、不打架、稳定收敛。

---

## 六、如果你要自己搭：最小可行架构

```
[G-Buffer + 法线/粗糙度/深度/速度]
            │
    ┌───────┴────────┐
    ▼                ▼
[直接光可见性查询]   [间接光: 统一射线查询 QueryRadiance()]
  ├ VSM（远场）        ├ L0 Screen Probe Cache（低分辨率写）
  ├ SST（接触阴影）    ├ L1 World Radiance Cache（1/N 帧更新）
  └ RT Shadow（兜底）  ├ L2 DDGI / SDF 场
    │                └ L3 天空 / 预滤波环境
    ▼                ▼
   └─────► [RIS/ReSTIR 统一重采样，MIS 权重] ◄──────┘
                        │
              [单一历史缓冲 + 单一时空去噪]
                        │
              [误差驱动预算回授 → 下一帧射线分派]
```

预算建议（1080p、60fps、目标 ~2ms GI）：
- Screen probes：1/16 屏幕面积，每 probe 1–2 rays，命中即读缓存
- World cache：每帧 1/8–1/16 单元更新
- HWRT：仅“缓存置信度低 + 中粗糙 + 高贡献”的像素，占比 10–20%
- DDGI：仅作为 L2 预条件与 off-screen 兜底，不直接参与最终能量

---

**一句话回答你的问题**：有 —— 但它的名字不是“某四个技术的融合体”，而叫 **“带多级辐射度缓存的、MIS 采样的、单积分器的全局光照”**。Lumen 的 Final Gather 是它目前最完整的一次工程实现；Radiance Cascades 是它在数学上最干净的表达；ReSTIR/GRIS 是它在采样上最无偏的解法。把这三者的思想叠起来，就是你想要的那个“不打架、稳定收敛”的框架。

---
## 🧑‍💻 User

我认为我们描述的东西不仅存在理论上的实现空间，而且实际上很可能是实时渲染 GI 下一阶段应该发展的方向。

但我想先区分一个非常关键的问题：
**你要的不是一个把 SSGI、SSR、RTR、DDGI 简单叠加起来的 GI Pipeline，而是一个具有统一光传输状态、统一置信度模型和统一资源调度器的 Radiance Field / Final Gathering 系统。**
这两者差别非常大。

现在大多数引擎的做法是：
- SSR 负责屏幕空间反射。
- SSGI 负责屏幕空间间接漫反射。
- RTGI 负责补充屏幕空间不可见的信息。
- DDGI 负责低频、空间性的间接光照缓存。
- 最后通过 denoiser、temporal accumulation 和各种权重混合起来。

问题是，这些技术实际上并不处于同一个抽象层次。
SSR/SSGI 是可见性受限的 Screen-space Estimator，RTR 是 World-space Visibility / Transport Estimator，DDGI 是经过空间和时间滤波的 Irradiance Cache。
直接把它们混合，必然会遇到重复计数、能量不守恒、时域不稳定和置信度不一致的问题。
我觉得真正的解法应该从 Lumen 的 Final Gathering 思路出发，但还要再往前走一步。

其实 Lumen 已经实现了这个方向的一部分
Lumen 的关键不在于它使用了哪一种 Ray Tracing，而在于它把不同的表示和采样方法组织成了一个统一的间接光照求解过程。

它的主要结构可以理解为：

```
                 Scene Representation
                         |
             +-----------+-----------+
             |                       |
       Screen Space              World Space
       Scene Depth               Lumen Scene
       Scene Color                Surface Cache
             |                       |
             +-----------+-----------+
                         |
                  Ray Generation
                         |
                 Screen Tracing
                         |
                  Hit / Miss ?
                    /       \
                  Hit       Miss
                   |          |
               Evaluate    Fallback
                          /       \
                     Software    Hardware
                       RT          RT
                          \       /
                           |
                     Radiance Cache
                           |
                    Screen Probe Gather
                           |
                    Final Integration
                           |
                      Temporal Filter
```

这里有几个特别重要的设计：

**第一，Screen Trace 是优先级最高的廉价路径，而不是一套独立 GI。**
先用屏幕空间获得高精度的当前视图信息，如果屏幕空间无法提供可靠结果，再 fallback 到更完整的场景表示。
Epic 文档明确描述了这种 Screen Traces → 更可靠的 RT 方法的结构。

**第二，Radiance Cache 和 Final Gather 是两个不同层次的问题。**
Radiance Cache 解决的是如何复用昂贵的辐射度查询。
Screen Probe Gather 则负责从当前接收表面出发采样、积分入射辐射度。
UE 甚至有一个 Irradiance Field Gather 模式，使用 World Space Radiance Cache probes 预计算 irradiance，再通过 probe occlusion 插值到像素。

这已经很接近你说的架构。
但是 Lumen 仍然有一些局限：
- Screen-space 的信息是 view-dependent 的。
- SSR 和 diffuse GI 的采样、滤波、历史记录并没有完全统一。
- Radiance Cache 不是一个能够无条件正确表示所有方向性、频率和遮挡关系的通用缓存。
- 不同路径的误差和偏差不能简单地用一个 confidence 数值解决。

所以我认为应该继续抽象。

## 我会设计一个 Unified Radiance Transport Framework
核心思想：
**不要让 SSGI、SSR、RTR、DDGI 直接输出最终颜色，而是让它们成为一个统一 Radiance Query System 的不同数据源和求解器。**
1. 它需要一个统一 Scene Representation
首先必须有一个统一的场景表示层。

它可以同时维护：
| 表示                   | 擅长的事情           |
| -------------------- | --------------- |
| GBuffer / Depth      | 当前视图的高精度几何      |
| Screen Color Pyramid | 当前帧可见表面的辐射度     |
| TLAS / BLAS          | 精确三角形可见性        |
| SDF / Voxel          | 廉价的空间可见性查询      |
| DDGI Probes          | 低频空间 irradiance |
| Radiance Cache       | 方向性辐射度复用        |
| Surface Cache        | 世界空间表面材质和辐射度    |

注意：这些不是互相替代的。
例如，Screen Space 的 Scene Color 可以提供非常精确的当前可见表面辐射度，但不能保证屏幕外的几何和光源不存在。
因此，统一的是数据接口和物理语义，而不是把所有数据压进同一种纹理或体素。

2. 统一 Radiance Query
这是整个框架最关键的地方。
假设我们需要查询一个方向的辐射度，可以存在多个候选结果：

**Candidate 0 — Screen Space**
SSR / SSGI / Screen Probe
低延迟、当前帧精度高、视图依赖

**Candidate 1 — Cached Radiance**
DDGI / Radiance Cache
复用成本低、空间连续性好、存在滞后

**Candidate 2 — Hardware RT**
Inline Ray Query / Ray Tracing Pipeline
几何可见性准确、成本高、可按需采样

**Candidate 3 — Software RT**
SDF / Voxel Tracing
成本相对低、覆盖广、几何近似

最后得到**Unified Result**
\\[ \hat L_i(x,\omega) = \mathcal{F}(C_0,C_1,C_2,C_3) \\]
但是这里不能直接做：
\\[ L = w_0L\_{SSR}+w_1L\_{DDGI}+w_2L\_{RT} \\]
因为这些候选结果并不一定是相互独立的光照贡献。

例如，SSR 和 RT 都可能命中同一块墙。如果直接相加，能量就重复了。
正确的处理应该是区分：
1. **替代性估计（Alternative Estimators）**：多个方法都在估计同一段光传输，只能选择或校正，不能重复相加。
2. **互补性贡献（Complementary Contributions）**：不同方法确实代表不同的光传输路径，可以累加。

3. Adaptive Sampling Scheduler
这是我认为最值得研究的部分。
不是每个像素、每条光线都应该得到相同的 RT 预算。
我们可以为每个 Radiance Query 建立一个状态：
\\[ Q=(x,\omega,\rho,\sigma,c,t,v) \\]

其中：
- \\(\rho\\)：粗糙度。
- \\(\sigma\\)：当前估计的不确定性。
- \\(c\\)：置信度。
- \\(t\\)：历史数据年龄。
- \\(v\\)：运动和可见性变化程度。

Scheduler 根据这些状态决定是否需要：
- 直接复用 Screen Space。
- 查询 DDGI。
- 更新 Radiance Cache。
- 发射 Inline Ray Query。
- 进行更精确的 Hit Shading。
- 使用时空 Reservoir 复用其他像素的样本。

举几个例子：
| 场景          | 合理的调度策略               |
| ----------- | --------------------- |
| 静态墙面漫反射     | DDGI / Radiance Cache |
| 当前屏幕内的高精度反射 | SSR 优先                |
| 屏幕外的镜面反射    | RT                    |
| 动态物体附近的间接阴影 | RT 提高采样预算             |
| 运动模糊、高粗糙度区域 | 降低精确反射采样              |
| 快速运动的相机     | 降低旧历史数据权重             |
| 屏幕空间命中不可靠   | RT fallback           |

这里可以引入一个很重要的目标：
\\[ \max\_{\mathcal{S}} \frac{\Delta E\_{\text{error reduction}}} {\Delta C\_{\text{GPU}}} \\]
也就是在有限 GPU 预算下，让每一条新增 Ray 带来最大的误差下降。
这比简单地根据 roughness 或 distance 决定是否追踪要合理得多。

4. Unified Spatiotemporal Reservoir
这里我会引入 ReSTIR。
ReSTIR 的核心价值不只是减少 Ray 数量，而是允许不同像素、不同时间的样本进行复用。
NVIDIA RTXDI 已经提供了 ReSTIR DI、ReGIR、ReSTIR GI 和 ReSTIR PT 等算法。ReSTIR GI 尤其值得关注：它将次级表面转化成间接光照样本，再通过时空 Reservoir Resampling 提高有效采样数量。

但我觉得可以进一步发展：
**把 Reservoir 从单纯的 Path Sample Cache 扩展成 Radiance Query Cache。**
例如一个 Reservoir 不仅保存样本，还可以携带：
```
struct RadianceReservoir
{
    // Spatial information
    float3 position;
    float3 normal;

    // Radiance information
    float3 radiance;
    float3 direction;

    // Sampling information
    float weightSum;
    uint sampleCount;

    // Validity information
    float confidence;
    float variance;
    float age;

    // Temporal information
    uint surfaceID;
    uint materialID;
    uint sourceType;
};
```
这里的 `sourceType` 可以是 Screen、RT、DDGI、SDF 等。
当然，实际的 Reservoir 不能仅仅保存最终辐射度，然后随意交换不同来源的结果。必须保留 target function、proposal PDF、visibility 和 Jacobian 等必要信息，保证重采样估计器的正确性。
否则就会引入难以察觉的 bias。

## 最重要的事情：不要把 Diffuse 和 Specular 混成一个 Radiance Cache

我认为这是统一框架中容易被忽略的一个问题。

漫反射和镜面反射的空间、方向频率特性差异很大。

**Diffuse Transport**
低频、空间连续、适合 Probe 和 Irradiance Cache。

**Specular Transport**
高方向性、视角相关、需要更精细的 Visibility 和 BRDF 采样。

所以我倾向于建立两个逻辑上的 Radiance Field：
**Diffuse Radiance Field**
- DDGI。
- SSGI。
- Screen Probe Gather。
- Multi-bounce Radiance Cache。
- RTGI。
**Specular Radiance Field**
- SSR。
- HWRT Reflections。
- Screen-space Reflection Cache。
- Directional Radiance Cache。
- ReSTIR GI / PT。
两者共享：
- Scene Representation。
- Geometry / Visibility。
- Material Evaluation。
- Temporal History。
- Sampling Scheduler。

但不强制共享同一套缓存格式。
特别是粗糙镜面反射：它本质上是一个具有有限方向带宽的辐射度积分，不应该直接拿低频 DDGI 的 irradiance 来替代。

## 我认为最值得研究的三个方向

| 方向                          | 研究重点                  | 价值          |
| --------------------------- | --------------------- | ----------- |
| Unified Radiance Cache      | 统一不同来源的辐射度查询          | 避免重复计算和缓存割裂 |
| Confidence-driven Scheduler | 根据误差收益动态分配 Ray Budget | 提高 RT 利用率   |
| Spatiotemporal Reservoir    | 跨空间、时间和求解器复用样本        | 减少实际 Ray 数量 |

其中我最看好第二个。

特别是你之前讨论过移动 GPU 上 Gather/Scatter、原子操作和硬件调度的问题，这里其实存在很有意思的联系：

Scheduler 可以不再是传统的每像素固定数量 Ray Dispatch，而是维护一个全局 Radiance Work Queue。

例如：

```
Radiance Query Queue
        |
        v
Classify Queries
        |
        +---- High Confidence ---> Cache Reuse
        |
        +---- Low Confidence ----> RT Queue
        |
        +---- Invalid History ---> Reconstruction Queue
        |
        +---- High Variance -----> Extra Sampling Queue
        |
        v
Budget Allocation
        |
        v
Dispatch / Inline Ray Query
        |
        v
Update Reservoir + Cache
        |
        v
Next Frame
```

甚至可以进一步做成 Persistent GPU Scheduler：

- 每个 Query 有自己的优先级。
- RT Work Queue 按照预估误差收益排序。
- Cache 更新和 Ray Tracing 共享预算。
- 不同工作类型按需分配 SM。
- 通过异步执行隐藏部分 RT 和材质查询延迟。

这与传统的固定分辨率 GI Pass 有很大区别。

## 我的最终判断

我们描述的系统可以称为 *Adaptive Unified Radiance Transport*。
它的核心不是融合四种 GI 技术，而是把它们降级为统一光传输求解器中的不同 Estimator。
真正统一的对象应该是：
1. Radiance Representation。
2. Visibility Representation。
3. Sampling / Resampling。
4. Confidence and Error Estimation。
5. Compute Budget Scheduling。
这五个东西统一了，SSGI、SSR、RTR、DDGI 才有可能真正共存，而不是每个模块各自算一份光照，再在最后进行各种妥协式 Blend。
我甚至认为，**下一代实时 GI 最有价值的创新点可能不是更快的 Ray Tracing，而是一个知道什么时候不需要 Ray Tracing、什么时候必须 Ray Tracing，以及应该把 Ray Tracing 用在哪里的系统。**

所以我想让你评估我们方案的可行性，推荐值得直接阅读的实现和资料

---
## 😀 默认助手 (7)

## 总评

你的方案在**架构层面是对的**，而且比大多数引擎现有的组织方式更正确。但我认为它现在是 **“正确的骨架 + 4 处缺失的形式化 + 2 处过于乐观的工程假设”**。缺的形式化恰恰决定了它能不能真的“不打架、稳定收敛”；而工程假设决定了它在移动端能不能落地。

| 你的设计 | 我的评估 | 关键问题 |
|---|---|---|
| 统一 Scene Representation（多表示并存） | ✅ 完全正确 | 无。这是唯一可行的做法 |
| 统一 Radiance Query + 候选 | ⚠️ 方向对，形式化不足 | 候选之间的关系不是一种，混用 MIS 会出 bias |
| Alternative vs Complementary 的区分 | ✅ 你抓到了核心 | 但需要三种合并工具，不是一种 |
| Adaptive Sampling Scheduler | ✅ 最有价值 | 目标函数缺 divergence 项；$\Delta E$ 必须在去噪后度量 |
| Unified Spatiotemporal Reservoir | ✅ 但风险最高 | 扩成 Radiance Query Cache 会破坏估计器正确性 |
| Diffuse / Specular 双场 | ✅ 强烈同意 | 但缺“带宽匹配”规则，中粗糙度会坏 |
| Persistent GPU Scheduler | ❌ 移动端不可行 | 全局原子 + work graph 在 TBDR 上是功耗灾难 |

下面是我认为**必须补的**部分。

---

## 二、四处必须补的形式化

### 2.1 SST 不是“无偏估计器”，它是“支撑截断的估计器”——所以要用**域分解**而不是 MIS

这是我认为你方案里最需要修正的一点。你把 SSR/SSGI 列为 `Candidate 0`，与 DDGI/RT 并列进 $\mathcal{F}(C_0,\dots,C_3)$。但它们在统计性质上根本不同：

- HWRT 的 miss 是**随机**的（方差）
- SST 的 miss 是**确定性**的（它是 $\Omega_{screen}$ 之外，$p_{SS}\equiv 0$）

对后者做 MIS 时，$w_{SS}$ 在 miss 处恒为 0，数学上没问题，但你会失去“物理上到底缺了多少能量”的信息，导致退化情况（屏幕边缘、薄物体）只能靠 clamp 掩盖。

**正确做法是按定义域做硬分割，而不是按估计器做加权混合：**

$$L_o = \underbrace{\int_{\Omega_{\text{near}}(\omega)} f L_i \cos\theta\, d\omega}_{A:\ \text{屏幕内，SST，1–2 spp}}
\;+\; \underbrace{\int_{\Omega\setminus\Omega_{\text{near}}} f L_i \cos\theta\, d\omega}_{B:\ \text{屏外/远场，cache 或 RT，0–1 spp}}$$

关键在 $\Omega_{\text{near}}$ 的定义：**它是方向相关的**，由沿方向 $\omega$ 到屏幕边界的距离给出：

$$t_s(\omega) = \min\big(t_{\text{exit screen}}(\omega),\ t_{\max}\big)$$

$t_s(\omega)$ 可以从 depth pyramid 一张图里 cheap 地算出来（这正是 Lumen/SSR 一直在用但没形式化的“ray length budget”）。

这样做的好处：

1. **双重计能在构造上不可能发生**（指示函数是硬划分）
2. 两边各自对**自己的子积分**无偏，所以整体无偏——不需要任何 confidence 去“补偿”
3. 它自动解释了为什么“屏外可以用 DDGI 糊弄”：$B$ 项的 integrand 经过多次弹射后已经被平滑，低频近似在这里是**合理的**，不是妥协
4. 它给了你一个明确的度量：$\int_{\Omega\setminus\Omega_{near}}$ 的立体角占比 = “这一帧我们有多少光传输是不可靠的”，这**就是**你最该拿去做调度置信度的那一个数

> 残留的 bias 只剩 SST 的厚度/背面假设（厚度近似、背面命中）。这个无法靠分域解决，只能靠 thickness 加厚 + 命中后二次验证。要明确把它列为唯一的已知 bias 源。

### 2.2 候选之间有**三种**关系，需要**三种**不同的合并工具

你只区分了 alternative / complementary。实际上要分三类：

| 关系 | 例子 | 工具 | 是否无偏 |
|---|---|---|---|
| **同一积分的替代估计**（点样本级） | SSR vs RT 命中同一墙 | **MIS**（balance/power heuristic）在**同一 measure**（接收点立体角）下 | 是 |
| **不同积分域** | 屏幕内 vs 屏外 | **硬分割 + 各自子积分** | 是 |
| **粗近似 + 细节** | DDGI/缓存 vs RT 采样 | **控制变量 / 残差估计** | 是（若近似项可解析积分） |

第三条是你方案里**完全缺失**的，也是最有价值的：

$$\hat L = \underbrace{\int f \cdot \bar L \cos\theta\,d\omega}_{\text{可解析求值}} \;+\; \frac{1}{N}\sum_i \frac{f L_i \cos\theta - f\bar L\cos\theta}{p(\omega_i)}$$

其中 $\bar L$ 是缓存的**低频可解析近似**（例如 SH 展开的辐照度、或拉普拉斯核卷积后的 radiance）。因为 $\int f\bar L\cos\theta$ 对 SH 是可闭式求值的（SH 与 GGX/余弦 lobe 的卷积是解析的），所以这一项**严格无偏**，而 RT 只负责估计**残差**——残差的方差比原积分小一到两个数量级。

这直接回答了你的核心诉求：“不浪费光追算力，也不让缓存和光追打架”——**光追不是去和缓存相加，而是去修正缓存的残差**。缓存越准，需要的 RT 越少；缓存有偏，偏差会被自动减掉。这是“cache 与 RT 共存”的最优数学形式，比 MIS 更省。

### 2.3 收敛性真正的开关：**cache-as-energy 还是 cache-as-guidance**

你担心“稳定收敛到最优解”。这个问题有一个干净的判据，我认为应该写成框架的一等公民：

> **缓存的值是否出现在期望里？**

- **cache-as-energy**：缓存直接贡献最终颜色 → 系统是带反馈的非线性迭代 $L^{(n+1)}=\mathcal{C}[\mathcal{Q}[L^{(n)}]]$，**允许存在多个不动点**，表现为闪烁、呼吸、双稳态。Lumen 大体在这条路上，闪烁问题就是它的代价。
- **cache-as-guidance**：缓存只用于（a）重要性采样的提议分布（b）射线预算分配（c）控制变量的基线 → 缓存**不出现在期望里**，系统**可证明收敛到无偏解**，唯一的不动点就是真解。

建议：**把每个信号上的这个开关显式化**，并默认：

| 信号 | 默认模式 | 理由 |
|---|---|---|
| 漫反射高次弹射 | cache-as-energy | 已平滑，偏差不可见，省算力 |
| 漫反射首次弹射（近场） | cache-as-guidance | 偏差可见，必须保真 |
| 光滑镜面 | cache-as-guidance | 方向性太强，缓存必偏 |
| 粗糙镜面 | cache-as-energy + 带宽匹配 | 见 2.6 |
| 直接光可见性 | guidance 只做排序 | 可见性必须精确 |

这个开关一确定，“稳定收敛”就从魔法变成了定理。**我认为这是你整个方案里最值得先做实的一件事，比调度器更优先。**

### 2.4 Confidence 不能是标量，也不能是“一个数”

你自己已经怀疑到这一点了，我把它推到底。缓存误差是**方向带限**的和**尺度局部**的，所以置信度至少是：

$$\text{conf} = \big(\beta(\omega, \text{band}),\ \sigma^2 \text{ 或 ESS},\ k \text{（有效路径弹射数/年龄）}\big)$$

而且 $\beta$ 与 $\sigma^2$ **必须分开**：方差可以被滤波消掉，偏差不能。把两者塞进一个标量，就会出现“高置信但系统性偏”的区域（经典表现：墙角过暗、室内漏光）永远拿不到预算。

两个可以直接落地、几乎免费的误差代理：

1. **多级缓存残差**：$\hat\beta \approx |L_{\text{fine}} - L_{\text{coarse}}|$。你的设计里本来就有 L0/L1/L2 三级，它们的一致性就是置信度。这在构造上是免费的。
2. **ESS（有效样本数）**：reservoir 的 $W\cdot\hat p$ 天然给出；$1/\text{ESS}$ 就是方差代理。

另外必须强调你代码里的一个纪律：**`confidence` / `variance` / `age` 只能进入预算决策，绝不能进入无偏权重计算**。一旦进了权重，你就从“无偏 + 高方差”滑到“低方差 + 不可控偏差”，而且 bug 会以极难定位的“轻微发灰”形式出现。

### 2.5 调度器目标函数缺两项

$$\max_{\mathcal{S}}\ \frac{\Delta E_{\text{perceptual}}}{\Delta C_{\text{GPU}}}$$

这个目标我完全同意，但要补两项，否则会得到错误的最优解：

**(a) $\Delta C$ 必须包含 divergence 成本。** 异构调度省的是射线数，付的是 SIMD 发散和占用率。同一 warp 里三种技术各走各的，实际成本可能超过“统一打三条同类射线”。所以真正的权衡是：

$$\Delta C = \underbrace{n_{\text{rays}} c_{\text{ray}}}_{\text{省下的}} + \underbrace{\Delta(\text{divergence}) + \Delta(\text{occupancy})}_{\text{付出的}}$$

这是为什么“megakernel vs wavefront”之争至今没有定论——两边都有反例。**你的调度器如果只看射线数，会系统性地过度调度。**

**(b) $\Delta E$ 必须在去噪后的结果上度量，并且决策必须空间相干。** 两个后果：

- 一条新射线的边际收益取决于**去噪器的响应**，不是样本方差。孤立的高方差样本会被邻域完全抹掉 → 收益接近 0。所以调度器要做 denoiser-aware 校准（经验做法：离线跑一遍“加一条射线 / 不加”的去噪后误差差，拟合一个便宜的收益模型）。
- **同一像素邻域内的射线必须走相近的技术路径**，否则去噪器会看到“混合了三个不同偏差分布的样本”，邻域统计失去意义，边缘和亮度都会坏。所以：**调度决策必须是 per-tile + 抖动（dither）的**，不能是 per-pixel 自由决策。这一条是很多自研 ReSTIR 系统翻车的原因，务必写进设计约束。

### 2.6 Specular 场的关键不是“分开”，而是**带宽匹配**

你主张 Diffuse/Specular 分开，我完全同意。但分开只是必要条件，真正决定成败的是：

> **缓存的角分辨率必须匹配查询时的 BRDF lobe 宽度。**

否则中粗糙度（$\alpha \approx 0.15\text{–}0.5$）会成为整个系统的死亡区：DDGI 的余弦辐照度描述不了 $\alpha=0.3$ 的 GGX lobe（能量和形状都错），而 split-sum 预滤波又会丢掉视角相关的高光形状。

做法：Specular 场做**粗糙度分级的预滤波辐射度缓存**，查询时 $\text{LOD} = f(\alpha)$，本质上就是把“实时环境预滤波”推广到“实时辐射度缓存预滤波”。同时：

- 用多散射 GGX 补能量（否则粗糙端系统性偏暗）
- 光滑端必须走 cache-as-guidance + RT，不能靠缓存外推

---

## 三、工程可行性：现实检验

### 3.1 移动端：Persistent GPU Scheduler 不可行

移动 GPU 是 **TBDR + 片上 tile memory + 功耗墙**。全局 work queue 意味着：

- 全局原子计数 → 每次跨 SM 同步都是 DRAM 往返 + 功耗
- 无 Work Graphs，无可靠的 persistent kernel（移动驱动不保证）
- 带宽（不是 FLOP）是瓶颈 → scatter/gather 随机写缓冲比多算几次更贵

**替代架构（我建议你按这个设计，它保留了你的语义但换了执行模型）：**

```
[1/8 分辨率低成本分析 pass]  ← depth 梯度 / 速度 / 历史年龄 / 粗糙度 / 屏幕覆盖
              │
   [per-tile 预算表] 8x8 或 16x16 tile，2–3 bit 技术标签 + 预算档位
              │
   [tile 内 subgroup ballot/popc 压缩]  ← LDS 计数，不碰全局原子
              │
   [indirect dispatch 链 / multi-draw indirect]  ← 代替 work graphs
```

要点：**决策在粗粒度上做、确定性、可复现**。代价是失去“全局最优排序”，收益是能跑在移动端且不抖。对移动来说这笔交易永远划算。

（顺带：你之前关心的 Gather/Scatter 与原子——在这个架构下退化成“tile 内 compaction”，用 `subgroupBallot` + `popc` + `lds` 前缀和即可，全程不出片上存储。）

### 3.2 桌面端：Work Graphs 值得用，但别当第一版

D3D12 Work Graphs 2024 才落地，且只在 Windows/DX12；主机各有各的等价物，引擎层需要抽象。**第一版请用最土的办法**：多趟 indirect dispatch 链（dispatch args buffer 串联），它 90% 的收益、0% 的可移植性问题。等你的调度策略稳定了再换 Work Graph。

### 3.3 分阶段路线（按“可验证收益”排序）

| 阶段 | 内容 | 预期收益 | 风险 |
|---|---|---|---|
| **P0** | 统一 `QueryRadiance` 接口 + 硬回退链；SSGI 改为**缓存写入者**；单一多信号去噪器 | 立刻消除接缝和双重计能，画质提升明显 | 低 |
| **P1** | 域分解 $\Omega_{\text{near}}/\Omega_{\text{far}}$ + $t_s(\omega)$ 预算 | 屏幕边缘/薄物体质量，消除 clamp 疤痕 | 低 |
| **P2** | Specular 粗糙度分级缓存 + 多散射能量补偿 | 中粗糙度区间质量 | 中 |
| **P3** | ReSTIR DI → ReSTIR GI（严格按 GRIS 存 target/pdf/解，加 shift mapping） | 射线数 ↓ 2–4× | **高**（bias 风险最高） |
| **P4** | 控制变量 / 残差估计（SH 基线 + RT 估残差） | 同画质下 RT 预算 ↓ | 中高（需解析积分） |
| **P5** | 静态 per-tile 调度器（相干 + 抖动） | 预算利用率 | 中 |
| **P6** | 动态队列 / Work Graphs / learned proposal | 研究项 | 高 |

**P0+P1+P2 就能得到一个明显强于市面多数引擎的系统**，而它们都不需要 ReSTIR，也不需要调度器。我建议你把“调度器”从最看好降级到 P5——因为它依赖前面所有阶段的误差模型，前面不做完，它就没有可靠的输入。

### 3.4 工程量的诚实估计

这是一个 **GI 引擎 + 一个去噪器家族 + 一个执行调度器**，不是 feature。3–5 人年量级，且 60% 的时间会花在“去噪器调参 + 找 bias”上，而不是架构。这也是我建议你**把研究精力压在两件事上**：域分解（P1）和控制变量（P4）——这两个是“数学上一旦对了就不会错”的部分，而调度器和 reservoir 是“永远在调”的部分。

---

## 四、阅读清单

> 说明：标题/年份是我凭记忆给的，个别会议名值得再核一遍；标 ★ 的是**必须精读**，标 ◇ 的是可以只读某一节。

### Tier 0 — 先把估计器数学打牢（1–2 周，不可跳过）

- ★ **Veach, "Robust Monte Carlo Methods for Light Transport Simulation" (PhD thesis, 1997)** — 只读第 9 章。MIS 的 balance / power heuristic 推导,以及“为什么必须同一 measure”。你 §Unified Result 的对错全靠这一章。
- ★ **PBRT v4（在线免费）** — `Monte Carlo Integration` + `Estimating the Integrand` + 采样域变换那几节。**重点：Jacobian / 立体角 vs 面积测度的转换**。SST→RT 的命中点测度不一致是你最可能埋 bias 的地方。
- ★ **Talbot, Cline, Egbert, "Importance Resampling for Global Illumination" (2005)** — RIS 原始论文。比 ReSTIR 好懂十倍，先看这个再看 ReSTIR。
- ★ **Křivánek & Gautron, "Radiance Caching for Efficient Global Illumination Computation" (2005) + Křivánek 博士论文的 error metric 章节** — 你的 “confidence 模型” 的真正前身，20 年前就系统解决了。特别是他如何用**梯度 + 谐波平均距离**定义每个 cache point 的有效半径——这基本就是你需要的方向/尺度局部置信度。

### Tier 1 — 直接对标你要做的架构

- ★ **Wright & Narkowicz, "Lumen: Real-time Global Illumination in Unreal Engine 5", SIGGRAPH 2021 Advances in Real-Time Rendering.** 加上 UE5 源码里的 `Lumen*` 系列（`LumenScreenProbeGather`、`LumenRadianceCache`、`LumenReflections`）+ 官方 *Lumen Technical Details* 文档。
  - **读法**：不要读“它用了什么 RT”，要读**读写分离**的边界在哪、screen probe 分辨率/射线数/回退顺序。
- ★ **Epic 后续的 Lumen Radiance Cache 演讲（UE 5.4–5.6 期间的 Unreal Fest / SIGGRAPH Advances）** — 这是 world-space radiance cache 与 irradiance field gather 的一手描述。找最新的那版。
- ★ **Alexander Sannikov, "Radiance Cascades" (2024) + 他的 2D/3D 实现** — 我认为这是**你最该动手复现**的东西。它用区间层级 + 透射率合并，把“多级 probe / 屏幕空间 / 光追”统一成一个可运行的求解器，代码量在千行级。它对你“不打架”的诉求给出了一个**构造性证明**。
- ◇ **Majercik, Marrs, Shirley, "Dynamic Diffuse Global Illumination with Ray-Traced Irradiance Fields", JCGT 2019** + **RTXGI 源码** — 读它的 probe update 调度和时间切片，你的“分摊”思想在这里有成熟实现。
- ◇ **Godot 4 的 SDFGI 源码（开源）** — 规模小、单一积分器、多级 probe、可读性极好。工程上手价值远超论文。

### Tier 2 — 采样与复用（P3 阶段再读）

- ★ **Lin, Kettunen, Bitterli, Pantaleoni, Jakob, Novák, "Generalized Resampled Importance Sampling: Foundations of ReSTIR", SIGGRAPH 2022** — **这篇是你“统一异构候选”的数学核心**。你对 `sourceType` 复用会引入 bias 的直觉是对的，这篇给了正确条件。
- ★ **Ouyang et al., "ReSTIR GI: Path Resampling for Real-Time Path Tracing", HPG 2021**
- ◇ **Lin, Yuksel, Wyman, "ReSTIR PT", SIGGRAPH 2022** — 只读 **shift mapping / reconnection Jacobian** 那一节。
- ◇ **Bitterli et al., "Spatiotemporal Reservoir Resampling…", SIGGRAPH 2020**（DI，入门）
- **NVIDIA Falcor** 里的 ReSTIR 实现，可跑可改。

### Tier 3 — 缓存、表示、去噪

- ◇ **Müller, Rousselle, Novák, Keller, "Real-time Neural Radiance Caching for Path Tracing", SIGGRAPH 2021** + **Hadadan, Chen, Zwicker, "Neural Radiance Caching for Real-Time Global Illumination", EGSR 2021** — 后者更贴近你的“实时缓存”场景。
- ◇ **Müller, Rousselle, Keller, Novák, "Neural Control Variates", ECCV 2020** — **对应我 2.2 的“控制变量”路线**，值得早读。
- ★ **Ramamoorthi & Hanrahan, "An Efficient Representation for Irradiance Environment Maps", SIGGRAPH 2001** — SH 与余弦 lobe 的解析卷积，是我 2.2 里“可解析积分基线”的工具。
- ◇ **Cigolle et al., "A Survey of Efficient Representations for Independent Unit Vectors", JCGT 2014**（octahedral）
- ★ **Heitz et al., "Multiple-Scattering Microfacet BSDFs with the Smith Model", SIGGRAPH 2016** + **Turquin, "Practical multiple scattering compensation for microfacet models" (2019)** — Specular 场粗糙端的能量守恒，不做这个你的 specular 场必偏暗。
- ◇ **Lagarde & de Rousiers, "Moving Frostbite to PBR"** — split-sum 的误差在哪、探针怎么用，讲得最实在。
- ◇ **Schied et al., "Spatiotemporal Variance-Guided Filtering", HPG 2017** + **NVIDIA NRD（开源）** — NRD 的多信号联合去噪架构值得直接抄。
- ◇ **Hachisuka et al., "Multidimensional Adaptive Sampling and Reconstruction for Ray Tracing", SIGGRAPH 2008** — 你的“per-query 误差模型”的经典前身。

### Tier 4 — 调度与 GPU 执行（P5–P6 之前读）

- ★ **Aila & Laine, "Understanding the Efficiency of Ray Traversal on GPUs" (2009)** 与 **Laine, Karras, Aila, "Megakernels Considered Harmful" (HPG 2013)** — **必须成对读**。这是你调度器里 divergence 成本的定量依据，也是“异构调度到底划不划算”的唯二硬证据。
- ★ **Yuriy O'Donnell, "FrameGraph: Extensible Rendering Architecture in Frostbite", GDC 2017** — 你的“统一资源调度器”其实已经有一个成熟范式了，很多人不知道去找它。
- ◇ **D3D12 Work Graphs 规范 + GDC 2024 相关演讲**（P6 再上）
- ◇ **Merrill & Garland, "Single-pass Parallel Prefix Scan with Decoupled Look-back" (2016)** — 预算 compaction 的标准做法。
- ◇ **Arm：Immortalis 系列 ray tracing 白皮书 + Mali 最佳实践**；**PowerVR 的 TBDR 架构文章** — 移动端约束的权威来源。

### 参考实现合集（按“可读性 ÷ 规模”排序）

1. **Godot 4 SDFGI**（小而全）
2. **Sannikov Radiance Cascades**（数学最干净）
3. **Falcor**（ReSTIR 全家桶）
4. **RTXGI**（DDGI + 调度）
5. **NRD**（去噪架构）
6. **UE5 Lumen**（工业级，读局部而非整体）

<details>
<summary><b>几个我认为被高估 / 容易走偏的点</b></summary>

- **“堆更多 ReSTIR 变体”**：ReSTIR 解决的是采样效率，不解决缓存 LOD 和表示统一。没有缓存层的 ReSTIR 会在粗糙反射和大范围 GI 上撞墙。
- **“用一个 confidence 标量 + 一个去噪器解决一切”**：会得到“静态帧很漂亮、一动就抖、墙角永远过暗”的经典结果。
- **“先把 Persistent GPU Scheduler 做出来”**：在没有可靠误差模型之前，调度器没有可排序的输入，只会把噪声按错误的方式重新分配。
- **“用机器学习端到端替代这一切”**：在你有 path-traced reference 和可信误差分解之前，学到的只会是当前 pipeline 的偏差。

</details>

---

## 五、我建议你先做的**一个实验**（比读十篇论文有用）

搭一个最小场景，对同一帧输出五组结果：只开 SST、只开 cache、只开 RT、全开（你的融合）、path-traced reference。然后输出：

- **signed error map**（不是绝对值）→ 直接看到“哪里过能量、哪里欠能量”
- **每技术的 variance map 与 bias map 分开统计**
- 按 $\alpha$、距离、屏幕覆盖率、运动量分桶统计误差

这三张图会**直接生成你 confidence 模型的真值标签**，也会立刻显示你方案里哪一块是瓶颈。我几乎可以肯定，你会发现瓶颈在**中粗糙度 + 屏幕边缘 + 高频遮挡变化**这三处——而不是在你原本最关注的地方。

---

## 最后一句话判断

你的核心洞察——“下一代实时 GI 最有价值的创新不是更快的 RT，而是知道什么时候不需要 RT、把 RT 用在哪里”——**我完全同意，而且我认为它可以被更强的形式表述**：

> 下一代实时 GI 的核心不是**更快的估计器**，而是**一个知道自己错在哪里的缓存**。缓存一旦能自报误差，射线预算、技术选择、去噪强度、收敛判据全部变成同一个问题的不同侧面。

而“知道自己错在哪里”最便宜的实现，恰恰是我在 2.2 / 2.4 里说的那两件小事：**多级缓存残差当误差代理** + **可解析基线当控制变量**。这两个都不需要新硬件，也不需要一个 persistent scheduler，但它们是让你整套体系“真的收敛”而不是“看起来收敛”的关键。
