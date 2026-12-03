# 剖析cluster deferred与stencil deferred

## 🧑‍💻 User

说起来cluster deferred和stencil deferred你有没有调研过 这两有差吗 HDRP怎么做的 适用场景分别是啥

---
## 😀 默认助手 (7)

这俩确实值得掰开说，因为它们**根本不是同一层的东西**，经常被混着叫。一句话概括：

> **stencil deferred 解决的是「哪些像素要被这个光源碰」；cluster deferred 解决的是「这个像素要遍历哪些光源」。** 前者是像素级 mask，后者是索引表。可以叠在一起用，但业内主流是拿后者替换前者。

---

## 一、先拆概念

### 1. 经典 stencil deferred（= Unity Built-in Deferred / HDRP Deferred 的骨架）

```
G-Buffer(多RT) → 逐对象 CPU 光源列表 → 每个光源光栅化其影响体(球/锥/quad)
              → stencil test 命中 bitmask → 读 G-Buffer 算光照 → additive blend
```

- 每个物体在 G-Buffer 写入时同时写 **stencil 位**（Unity 旧版是 Reflective/Diffuse/Specular/Smoothness/Normal 的位掩码；HDRP 见下文），一个光源只对「需要它、且材质特性匹配」的像素生效。
- 光源影响体是**几何光栅化**的，所以像素覆盖是**精确**的（不会多算），代价是 light volume 的 overlap overdraw、draw call 数与光源数线性相关（旧版 built-in 的 deferred lighting 就是典型的「一个光源一次 draw」）。
- 天花板很硬：**stencil 只有 8 bit**，材质特性组合有限；**每对象 light list 长度**有限；CPU 端逐对象光源裁减。

### 2. Clustered deferred（id Tech 6/7、Frostbite、URP `Deferred+`）

```
G-Buffer → compute: 把视锥切成 3D froxel 网格 → 每 cluster 做 light/decal/probe 的
           sphere-vs-AABB 裁减 → 写 per-cluster index list + offsets
        → 全屏 resolve: 用 linearDepth 算出 cluster 索引 → 取 list → 循环着色
```

cluster 索引本质是 tile + **深度切片**：

$$\text{idx} = z \cdot (T_x T_y) + y \cdot T_x + x,\qquad z \;\text{按}\; \log(d)\;\text{分布}$$

- 没有 light volume、没有 stencil、没有 per-object light list。光源裁减全在 GPU 上做，天然适合 **GPU-driven**（GPU culling / BRG / DOTS）。
- 光源数量可以上到几千上万（受 cluster 列表内存限制，不是受 draw call 限制）。
- 顺带把 **decal、reflection probe、cubemap、局部雾** 都塞进同一个 cluster 索引体系，这是它比 stencil 方案更好用的地方。
- 代价：cluster build 的固定 compute 开销 + 索引表带宽；保守 AABB 裁减导致**冗余遍历**；cluster 粒度带来边界跳变/光照泄漏；方向光这种「无限大」光源会占满所有 cluster（通常单独走一条 path 不进 cluster）。

### 3. 关键差异表

| 维度 | Stencil deferred | Cluster deferred |
|---|---|---|
| 光源裁减粒度 | 逐对象 + 像素级精确（几何光栅化） | 逐 froxel（保守 AABB，有冗余） |
| 每像素光源上限 | 受 per-object light list / stencil/tile 上限约束 | 受 cluster list 长度约束，可上千 |
| Draw call | 与光源数相关（light volume） | 与屏幕分辨率/cluster 数相关，几乎与光源数无关 |
| 材质特性表达 | 靠 stencil bit（8 bit 硬上限） | 靠 G-Buffer flag / shader permutation，无位数限制 |
| 透明/前向一致性 | 需要另写一套 forward 光源循环 | 共享同一套 cluster list（Forward+） |
| 大光源（方向光/大聚光） | 光栅化 overdraw 巨大 | 占满全部 cluster，通常特判剥离 |
| 硬件依赖 | 只要 stencil，老 GPU/移动端 OK | 需要 compute + SSBO/structured buffer |
| MSAA | 理论可行（lighting pass 带 MSAA） | 基本放弃（与 GBuffer 一样受限） |
| 适合的体量 | 几十~几百光源 | 几百~上万光源 |

---

## 二、HDRP 到底怎么做的（这块我查了文档和源码，可以确认）

**结论：HDRP 的 Deferred 是「stencil + big-tile light list」路线，不是 cluster deferred。** 它的 clustered（froxel）light list 是给 **Forward** 用的，两套是并存的。

<details>
<summary><b>展开：源码级证据（HDStencilUsage.cs / LightLoopDef.hlsl）</b></summary>

**1）Stencil 位的用途（`Runtime/RenderPipeline/HDStencilUsage.cs`）**

不透明阶段（透明渲染前）：

| bit | 名称 |
|---|---|
| 0 | `IsUnlit` |
| 1 | **`RequiresDeferredLighting`** ← 核心 |
| 2 | `SubsurfaceScattering` |
| 3 | `TraceReflectionRay`（SSR/RTR） |
| 4 | `Decals`（是否被写进 DBuffer） |
| 5 | `ObjectMotionVector`（TAA/SSR/SSAO/MB 用） |

透明阶段前清 stencil，后段复用 bit0–5（`WaterExclusion`、`ExcludeFromTUAndAA`、`Distortion/SMAA`、`Refractive`、`WaterSurface`）。**bit6/7 留给用户**，文档也明说自定义 pass 想要更多位就用 HDRP 提供的 8-bit custom depth buffer。

所以 HDRP 里 stencil 干的是两件事：**特性掩码（SSS/SSR/decal/TAA 排除）** + **"这个像素归 deferred lighting 管" 的门控**。

**2）三套光源列表（`Runtime/Lighting/LightLoop/LightLoopDef.hlsl`）**，通过宏切换：

- `USE_FPTL_LIGHTLIST` — 精细 2D tile（`g_vLightListTile`），老路径，源码里大量被注释掉
- `USE_CLUSTERED_LIGHTLIST` — 真 3D cluster：`g_iLog2NumClusters`、`g_fClustBase`、`g_logBaseBuffer`、`g_vLayeredOffsetsBuffer`、`g_vLightListCluster`，还有 `SnapToClusterIdxFlex` 这种 log-depth 吸附函数
- `USE_BIG_TILE_LIGHTLIST` — 注释写得很直白：*"The 'big tile' list contains the number of objects contained within the tile followed by the list of object indices"* —— 这是**对象索引表**，正是 stencil/deferred 那一套的近代版本

再结合 HDRP 文档里 Lit Shader Mode 只有 Forward / Deferred / Both，以及「Fabric / Hair / AxF / StackLit / Unlit / 透明 Lit 强制走 Forward」这条——deferred pass 就是全屏读 GBuffer、按 stencil 的 `RequiresDeferredLighting` 位跳过那些 forward 材质、再按 big-tile 列表循环光源。
</details>

**HDRP 这么做带来的真实约束（选型时会踩到的）：**

- 每个 big tile 的光源数有上限（`MAX_NR_BIG_TILE_LIGHTS_PLUS_ONE`），超了就是**丢光**，不是降级排序——大范围点光密集的街区场景很容易撞这个墙。
- tile 大小是固定的（比 single pixel 粗得多），所以「小而密的光源」在 tile 内会被整片计算，精度不如逐像素。
- Deferred 的 GBuffer 是压缩的（法线/切线压过），文档明确承认有 compression artifact；且 **AO 会错误地作用于 emissive**、shadow bias 用像素法线导致更多瑕疵、Forward 在这些点上质量更高。
- Deferred 下 depth prepass 是可选的（不用 decal 时），Forward 永远有 prepass。
- 不支持 MSAA，只能 TAA。

> 至于**为什么** HDRP 选 stencil 而不是 cluster deferred：我的判断是历史包袱（built-in deferred 血统）+ 需要 stencil 承担特性掩码（这一职责 cluster 完全不接管）+ 主机/PC 上光源数通常不极端 + CPU light list 构建简单且和 shadow atlas 紧密耦合。**这条是推断，不是官方说法。**
>
> 顺带：Unity 里真正的 cluster 化在别处——URP 的 `Forward+`（2022.2+，clustered forward）和 Unity 6 的 `Deferred+`（把光源/decal 改成 SSBO 索引，摆脱 per-object 上限）。

---

## 三、适用场景怎么选

**stencil deferred 更合适：**

- 光源量级中等（几十到几百），场景以静态为主，per-object light list 可控；
- 材质特性集合是**固定的有限枚举**（SSS、transmission、clear coat…），stencil 位刚好够表达——这也是它最大的隐性优势：**每像素一次 stencil test 就完成特性分派，比任何 buffer flag 都便宜**；
- 没有/弱 compute 的目标（部分移动端、老硬件），或者你不想引入 cluster build 的固定开销；
- 需要「精确像素覆盖」而不是保守包围时（比如大数量小半径光源，cluster 会多算）；
- 项目已有大量 per-pixel gating 需求（SSR 排除、TAA 排除、折射、水面遮罩），顺手用 stencil 是最省事的。

**cluster deferred 更合适：**

- 光源数**随内容爆炸**：开放世界、霓虹街区、VFX 驱动的点光/发光体、每个道具自带小光源；
- 要走 **GPU-driven** 渲染（GPU culling / BRG / 大规模实例化），CPU 端完全没有 per-object light list 这条路；
- 想要 **decal / reflection probe / 局部光照体积** 和光源共用一套裁减（这条其实是 URP `Deferred+` 最主要的卖点）；
- 要材质特性任意组合（不再受 8 bit stencil 限制）；
- 要让**不透明 forward、deferred、透明**共用同一份 light list，减少三套逻辑。

**容易踩的坑：**

- cluster 的 log-depth 切片在深度边界会有跳变，且沿视锥远处 cluster 变大 → 远处一个大 cluster 里塞几百光源，列表爆掉；
- 方向光/巨大范围光不要进 cluster，单独走一条 path；
- 移动端 tile-based GPU 上 cluster build 是纯带宽开销，不一定比 stencil 便宜，一定实测；
- stencil 路线的「每 tile 光源上限」是硬失败而非软降级，务必在调试视图里看 tile light count 热图。

---

## 四、给你的实操建议（Unity 项目）

- **HDRP**：默认 Deferred 更快（多材质多局部光的常规场景），但 hair/fabric/stacklit/透明必须 forward；想两者兼顾就设 `Both` 并**按相机**覆盖 Lit Shader Mode（构建时间翻倍，但 planer reflection probe 这类低价值相机可以单独走 forward）。
- 如果场景光源密度撞到 big tile 上限：优先缩半径/减光源数量，其次整体切 Forward（HDRP 的 Forward 是 clustered 的，光源数扩展性反而比 Deferred 好，只是每像素开销高），别指望调 tile 参数救。
- **URP**：2022.2+ 直接 `Forward+`；Unity 6 上如果光源和 decal 都多，`Deferred+` 比 `Deferred` 稳。
- 真要自研：**别把两者当互斥**。最舒服的组合是 cluster 负责光源/decal/probe 索引 + stencil 只负责「特性分派和 pass 排除」——HDRP 用 stencil 做的那几件事 cluster 一样不做，两者的职责其实是正交的。

<details>
<summary><b>一句话记忆版</b></summary>

stencil deferred = 「用 stencil 当遮罩，一个光源一个 draw 去刷屏」——精度高、扩展性差、特性表达被 8 bit 卡死。
cluster deferred = 「用 3D 网格当索引表，全屏一遍循环」——扩展性好、GPU 友好、有冗余和多花带宽。
HDRP 选了前者（+ big tile），Unity 的 cluster 化发生在 HDRP Forward 和 URP Forward+/Deferred+ 上。
</details>

如果你要，我可以再往下挖一层：把 HDRP 的 big-tile 构建（CPU job → `g_vBigTileLightList`）和 URP `Deferred+` 的 cluster SSBO 布局做个逐字段对比，那样能看清两者每帧的真实带宽差。

---
## 🧑‍💻 User

很多人以为 HDRP 是纯 Clustered Deferred，其实翻开 HDRP 的着色器源码（LightLoop / builddispatchindirect.compute / deferred.compute）就会看到，HDRP 默认在同一帧同时运行了两套裁剪器：【不透明延迟光照用 FPTL（精细剪枝 2D Tiled），透明物体与体积雾用 3D Clustered】！

为什么 HDRP 不对所有物体统一用 Clustered，而要在不透明物体上优先用 FPTL（Fine Pruned Tiled Lighting）？

---
## 😀 默认助手 (7)

先认个错并给证据：我上一轮说“HDRP deferred 走 big tile”是**错的**。`Deferred.compute` 里是裸写死的一行：

```hlsl
// Packages/.../Runtime/Lighting/LightLoop/Deferred.compute
// deferred opaque always use FPTL
#define USE_FPTL_LIGHTLIST 1
```

`USE_BIG_TILE_LIGHTLIST` 那个分支（列表里存对象索引）在 `LightLoopDef.hlsl` 里还留着，但 deferred 不用它。所以你说的没错：**HDRP 默认是「不透明 → FPTL 2D tiles；透明/体积雾 → 3D clusters」的双裁剪器混合**，而不是纯 clustered deferred。

---

## 一、为什么 deferred 强行绑 FPTL：五个理由，从软到硬

<details>
<summary><b>证据 1：deferred 是 compute 全屏 pass，按 16×16 tile 对齐（<code>Deferred.compute</code>）</b></summary>

```hlsl
#define GROUP_SIZE (TILE_SIZE_FPTL / 2)   // 4x 8x8 groups per a 16x16 tile
uint2 tileCoord = (GROUP_SIZE * groupId) / GetTileSize();
...
if (depth == UNITY_RAW_FAR_CLIP_VALUE) return;                    // 剔除天空
uint stencilVal = GetStencilValue(LOAD_TEXTURE2D_X(_StencilTexture, pixelCoord.xy));
if ((stencilVal & STENCILUSAGE_REQUIRES_DEFERRED_LIGHTING) == 0) return;  // 剔除非 deferred 材质
uint featureFlags = TileVariantToFeatureFlags(VARIANT, tileVariantIndex); // 整个 tile 统一
```

注意最后一行：**featureFlags 是从 tile 索引推出来的，整个 tile 一致**。这是整个设计的地基。
</details>

### 1）波前一致性：一个 wave 只查一次光源列表

在 `GROUP_SIZE = 8` 下，一个 8×8 thread group 正好是 16×16 tile 的一个象限；主机上一波 64 lane = 一个 group = **同一个 tile**。于是 `GetCountAndStartTile()` 里那两次 load（`g_vLightListTile[LIGHT_DWORD_PER_FPTL_TILE * tileOffset + 0]`）对整波是**广播**，循环 trip count 全 lane 相同，寄存器压力可静态估算。

换成 cluster 会怎样？同一 tile 内像素深度跨越几十个 log-slice，`SnapToClusterIdxFlex(linearDepth, logBase, ...)` 给出的 `clusterIndex` 逐 lane 不同 → 每次取列表都是 **gather（不同 offset）**，循环次数不同 → divergence，而且 list 长度不可预测。deferred 是 latency-bound 的全屏 pass，这会让它从“带宽受限”退化成“指针追逐受限”。**这是最核心的理由：不是 cluster 算得不准，是它在这个 pass 里碎了 SIMT 的相干性。**

### 2）Feature flags 能被折叠成 shader 变体（“Fine Pruned” 的真正含义）

看 `builddispatchindirect.compute`，这套机制很有意思：

```hlsl
uint featureFlags = g_TileFeatureFlags[dispatchThreadId.x];
if ((featureFlags & MATERIAL_FEATURE_MASK_FLAGS) != 0) {   // 跳过天空/背景 tile
    uint variant = FeatureFlagsToTileVariant(featureFlags);
    InterlockedAdd(g_DispatchIndirectBuffer[variant * 3 + 0], 4, prevGroupCnt); // 每个 tile 4 个 8x8 group
    uint tileOffset = prevGroupCnt / 4;
    uint tileIndex = (unity_StereoEyeIndex << TILE_INDEX_SHIFT_EYE) | (tileY << TILE_INDEX_SHIFT_Y) | (tileX << TILE_INDEX_SHIFT_X);
    g_TileList[variant * g_NumTiles * _XRViewCount + tileOffset] = tileIndex;
}
```

它做三件事：**① 只 dispatch 有内容的 tile**（indirect，天空整块跳过）；**② 按材质特性把 tile 分桶**；**③ 每桶一个专用 kernel**（`Deferred_Indirect_Fptl_Variant0..28`）。因为一个 tile 内特性一致，`HasDecals`/`ShouldOutputSplitLighting`/SSR/透射这些判断全被常量折叠掉，对应代码根本不出现在这个变体里。

cluster 做不到这个：cluster 与几何无关，你**无法**从 cluster 索引推出“这一格是不锈钢还是皮肤、要不要 SSS”，特性只能在像素级分支。所以 cluster 路线在 deferred 里必然回退成“一个全功能 kernel + 每像素 stencil test + 每像素分支”。

### 3）成本比：cell 数量差一个数量级

2D tile 是 16×16 一格；cluster 是 tile × log-depth slice（`g_iLog2NumClusters`，默认 6 → 64 层，还带 per-tile 的 `g_logBaseBuffer` 自适应）。同分辨率下 cluster 的格子数 ≈ **64×**，构建代价（光源 AABB × cell 数）、列表内存（`g_vLayeredOffsetsBuffer` + `g_vLightListCluster`）都是几十倍。

而不透明像素这里，2D 并集多算的那点光**通常无所谓**：光源体积远大于 tile 的深度跨度，所以一个 tile 内“近处灯也照远处像素”的浪费很小。**为一个 64× 的构造成本，去换不透明场景里几乎看不出来的精度，不划算。** 但体积雾必须付：froxel 本身就是 3D 的，光源在雾里的贡献必须按 z 定位，没有 cluster 物理上算不对。

### 4）职责归属：FPTL 是“几何相关”的，cluster 是“几何无关”的

FPTL 的 tile flags 是从 **G-Buffer / 不透明表面** 反推的（哪块像素是什么材质、要不要 deferred lighting、有没有被 decal 写、要不要 SSR），加上 CPU 侧 per-object light list 的求交，才叫 “fine pruned”。

- **透明**：没有 G-Buffer 条目，fragment 深度任意，一个 tile 里可能有玻璃后在远山、也可能是贴近镜头的粒子 → 拿不透明表面的 tile flags 给它用，**逻辑上就是错的**（会漏灯或算错灯）。只能靠 3D 体积求交。
- **体积雾**：pass 的单位是 froxel 不是像素，`g_logBaseBuffer` / `SnapToClusterIdxFlex` 这套刚好复用。

所以这不是“哪个更快”的取舍，而是**两套裁剪器各自只在一种几何假设下成立**。

### 5）历史与耦合

FPTL 的 16×16 与 `DWORD_PER_TILE 16`（1 个 count + 31 个 16-bit light index）和 shadow atlas 索引、24-bit 接触阴影 mask 是一起长出来的；`Deferred.compute` 的 `#pragma only_renderers d3d11 playstation xboxone xboxseries vulkan metal switch switch2` 也说明它只跑在有 compute 的平台上。cluster 侧则是为 forward / 体积雾后加的。

---

## 二、代价与你会真实撞到的墙

| 现象 | 根因 | 表现 |
|---|---|---|
| tile 内光源超过 31 个 → **直接丢光** | `DWORD_PER_TILE 16`，count 占一个 slot | 灯多到一定程度某些 tile 突然变暗，不是变慢，是**硬失败** |
| 2D 无深度维度 → 近处灯照远处像素 | tile 是屏幕空间并集 | 长走廊/峡谷/贴脸粒子群视角下 lighting 开销飙升 |
| 同一帧建两套（甚至三套）list | FPTL tile list + cluster list + 透明 forward 列表 | HDRP 的固定 CPU/GPU 开销来源之一，也是它“不是纯 clustered”的直接后果 |
| deferred 无法 MSAA | compute 全屏 resolve + GBuffer | 只能 TAA |
| `PREFER_HALF 0` | half 精度在该 pass 会产生可见错误 | 全 float，寄存器压力更大 |

反过来 cluster 侧的坑也要说清：近处 cell 可能塞几百灯（list 爆炸）、log-depth 边界跳变、`logBase` 自适应缓冲的额外 resolve、以及**前面提到的向前向 pass 每像素不定长循环**。

---

## 三、结论：不是“要不要统一”，而是“统一不了”

一句话记忆：

> **FPTL = 几何相关的 2D 屏空间裁剪，靠 tile 一致性换 SIMT 效率和变体折叠；cluster = 几何无关的 3D 体空间裁剪，靠 z 维度换正确性和通用性。**
> 不透明 deferred pass 恰好“深度已知 + 全屏 + 特性可按 tile 归类”，FPTL 的假设全部成立；透明和体积雾恰好三条全不成立，只能 cluster。

所以正确的说法是：**HDRP = stencil 门控 + FPTL 的 clustered-ish 混合管线**，cluster 只服务它结构上必需的地方（透明、体积雾、forward）。URP 的 `Deferred+` 才是往“全 cluster”方向走的那一个（用 SSBO 索引替代 per-object 上限，代价就是接受 cluster 的 gather 与构建开销）。

如果你是想在自己的管线里做类似决策，判断标准就一条：**你的全屏 lighting resolve 里，同一波像素的光源列表能不能做到“波内一致”**。能 → tiled（便宜一个数量级）；不能（深度分歧大 / 需要 per-fragment 体空间定位）→ cluster，并且认命付构建成本。

需要的话，我可以把 `FeatureFlagsToTileVariant` / `TileVariantToFeatureFlags` 那 29 个桶的映射关系顺着 `LightLoop.cs` 里的 `LightDefinitions` 挖出来，看它到底是按位组合还是轮转分桶——那决定了你自研时该给特性留几位。

---
## 🧑‍💻 User

调研了下

Clustered Deferred（簇状延迟渲染）和 Stencil Deferred（模板/光体积延迟渲染）本质上是延迟渲染为了解决「多光源大规模重叠」而演进出的两代空间裁剪范式；而 Unity HDRP 的实际做法比纯 Clustered 还要精妙——它用的是【FPTL（精细剪枝 Tiled）+ Clustered】的双轨混合架构！

我们分三小段给你拆解（Part 1：Stencil Deferred 与 Clustered Deferred 的底层差异）：

━━━━━━━━━━━━━━
【1. Stencil Deferred（经典光体积 + 模板测试延迟渲染）】
这是传统延迟渲染（如 Unity Built-in 管线、早期 UE3 / CryEngine）的标准做法。
・核心思路：【以光源为中心（Light-Centric），一盏灯画一个 3D 几何体（Light Volume）】。点光源画 3D 球体 Mesh，聚光灯画 3D 圆锥 Mesh。
・为什么要用 Stencil（模板缓冲）？
如果只画光体积球体正面，当相机钻进光球内部时正面就被裁剪没了；如果只画背面并开深度大于等于测试，停在半空中的光球又会把光球前方空无一物的背景几何体误照亮！
所以经典 Stencil Deferred 每盏灯要走 2 个子 Pass：
① 先不写颜色，用光球前后表面与 G-Buffer 深度比较，在 Stencil Buffer 里精准圈出「真正处于这个 3D 光球内部」的像素；
② 再开启 Stencil 测试画一次光球，对通过测试的像素采样 G-Buffer 算光照，用加法混合（Additive Blending）累加到颜色缓冲里。

・三大硬伤：
1) DrawCall 与状态切换随光源数 O(N) 线性爆炸；
2) 多光源重叠时严重 Overdraw 与带宽爆炸：50 盏点光源叠在同一个走廊，同一个像素的 G-Buffer 要被重复读 50 次，输出颜色缓冲要被 Additive Blend 重复读写 50 次，直接把 ROP 和显存带宽打爆！
3) 光体积边缘小三角形浪费 2×2 Pixel Quad，且算出的光源无法给半透明物体和体积雾复用。

━━━━━━━━━━━━━━
【2. Clustered Deferred（簇状延迟渲染，Olsson et al. 2012）】
为了干掉逐光源画 Mesh 的带宽灾难，现代管线转向了【以屏幕空间为中心，先分类光源、再单次全屏着色】。
・它和 2D Tiled Deferred 的区别：
2D Tiled 把屏幕切成 16×16 像素的格子，用格子里的 [Z_min, Z_max] 框出一个长条盒子筛光源。但一旦同一个 16×16 格子里既有近处树叶（Z=1m）、又有远处背景墙（Z=500m），盒子深度就会拉到 1m～500m，把中间半空中根本照不到表面的几百盏废灯全装进来（即深度断层伪影 Depth Discontinuity）！
・Clustered 的解法：【在 2D 分块基础上，再沿相机深度 Z 轴（按指数/对数分布）切成 3D 体素网格（Clusters / Froxels）】！
① 第一步（Compute Light Culling）：GPU 并行算出每个 3D Cluster 和哪些光源相交，生成全局 3D 光源索引表；
② 第二步（Single-Pass Lighting）：全屏只跑 1 次着色 Pass！每个像素根据屏幕坐标 (x, y) 和深度 z 直接 O(1) 定位自己所属的 3D Cluster，在寄存器里用一个 for 循环把该 Cluster 里的所有灯一次性算完，最后只写 1 次输出缓冲！
・三大优势：彻底消灭多光源重叠的 ROP 重复读写；完美免疫深度断层（前景树叶在浅层 Cluster，背景墙在深层 Cluster）；3D 光源表独立于 G-Buffer，半透明物体（Forward+）和体积雾可以直接复用！

---
（Part 2：Unity HDRP 到底是怎么做的？—— FPTL + Clustered 双剑合璧架构）

很多人以为 HDRP 是纯 Clustered Deferred，其实翻开 HDRP 的着色器源码（LightLoop / builddispatchindirect.compute / deferred.compute）就会看到，HDRP 默认在同一帧同时运行了两套裁剪器：【不透明延迟光照用 FPTL（精细剪枝 2D Tiled），透明物体与体积雾用 3D Clustered】！

为什么 HDRP 不对所有物体统一用 Clustered，而要在不透明物体上优先用 FPTL（Fine Pruned Tiled Lighting）？有三个超硬核的工程原因：

━━━━━━━━━━━━━━
【1. 在 G-Buffer 延迟光照上，FPTL 比 Clustered 筛得更准、更快！】
・Clustered 的 3D 体素盒子是为了通用性预先在视锥体里切好的（为了省显存，Cluster 的 XY 粒度通常比较粗，比如 32×32 或 64×64 像素，且不管盒子里到底有没有真实几何体表面）。
・而对不透明延迟光照来说，我们手里已经有精确到每一个像素的 G-Buffer 深度了！
・HDRP 的 FPTL 先按 16×16 像素划分 2D Tile，不仅用 [Z_min, Z_max] 粗筛光源，还会做一步【Fine Pruning（精细逐像素深度剪枝）】：在 Compute Shader 的共享内存里，直接拿候选光源的 3D 包围盒跟该 Tile 内 256 个像素的真实深度做位掩码碰撞测试！
・如果一盏灯处于近处树叶（1m）和远处背景墙（500m）之间的半空中（200m），Fine Pruning 发现这 256 个像素里没有任何一个像素深度落在 200m 附近，当场就把这盏废灯从该 Tile 的列表里踢出去！
・结果就是：在延迟 G-Buffer 阶段，FPTL 筛出来的每个 16×16 Tile 的光源列表比 3D Cluster 还要精准紧凑，真正做到了“零废灯误算”！

━━━━━━━━━━━━━━
【2. HDRP 的隐藏杀手锏：20+ 种 Tile Variants 分类间接派发（Indirect Dispatch）】
在筛完每个 16×16 Tile 的光源后，HDRP 不会直接用一个巨型 Uber-Shader 去算全屏光照，而是根据每个 Tile 里实际包含的【光源类型掩码 + 材质 Feature Flag】（比如：A 块只有简单点光源+标准 Lit 材质；B 块包含矩形面光源+反射探针+次表面散射 SSS），把全屏所有的 16×16 Tile 自动分拣进二十几个专门编译的特化 Compute Shader 桶（Variants）里，用 DispatchIndirect 分类执行！
这样简单区域跑极简 Shader（高占用率、低寄存器压力、零分支发散），复杂区域才跑重型 Shader！

━━━━━━━━━━━━━━
【3. 那 HDRP 里的 Clustered 用来干嘛？】
在同一帧的光源裁剪阶段，HDRP 会同步构建一份按指数深度切片的【3D Clustered 光源表】，专门喂给：
・所有没有单一 G-Buffer 深度、无法使用 FPTL 的【半透明物体（Forward Transparent）】；
・【体积雾与体积光（Froxel Volumetric Lighting）】；
・以及当某个像素位置的光源数量超出了 FPTL 单 Tile 上限时的兜底！

---
（Part 3：三大方案的适用场景终极选型指南）

━━━━━━━━━━━━━━
【1. Stencil Deferred（光体积模板延迟）适合什么场景？】
・中低端移动端，或不支持高效 Compute Shader / UAV 随机读写的旧图形 API；
・场景里动态点光源数量很少（比如同屏只有几盏到十几盏互不重叠的局部小灯，此时无需承担全屏 Compute Culling 的固定启动开销）；
・或者极其空旷的场景里只有零星几盏占屏幕面积很小（几百像素）的局部灯，直接光栅化几个小球比跑全屏分块裁剪更省。

━━━━━━━━━━━━━━
【2. 纯 Clustered（Clustered Deferred 或 Clustered Forward+）适合什么场景？】
・同屏有成百上千盏动态光源、且大量光源在空间上重叠的场景（赛博朋克霓虹街区、满地技能光效的刷宝游戏、室内密集灯光）；
・场景里既有大量不透明物体，又有【大量半透明粒子/玻璃 + 体积雾】需要统一受几百盏动态灯照亮（直接一套 3D Cluster 表通吃 Opaque、Transparent 和 Volumetrics，管线代码最干净统一）；
・需要硬件 MSAA 抗锯齿或材质着色模型高度异构、不想做胖 G-Buffer 的项目（直接上 Clustered Forward+，连 G-Buffer 带宽都省了，比如《毁灭战士 2016 / 永恒》的管线）。

━━━━━━━━━━━━━━
【3. FPTL + Clustered 混合架构（Unity HDRP 模式）适合什么场景？】
・面向现代 PC / 主机（DX12 / Vulkan / Metal）的重度写实 3A 管线：不透明几何体占绝对大头、材质极度复杂（SSS、清漆、各向异性、毛发、布料）且光源种类繁多（矩形/线形面光源 Area Light、盒状/球状反射探针、Decal 贴花）。
・利用 FPTL 的逐像素深度剪枝 + Tile Variant 间接派发，把不透明 G-Buffer 延迟光照的 ALU 与寄存器效率榨到极致，同时用 Clustered 完美解决半透明与体积雾的多光源照明！

---
## 😀 默认助手 (7)

我把你的稿子逐条对了一遍源码，**框架是对的，但有 3 处硬错误、4 处需要换理由**——尤其是 Part 2 那三个"超硬核原因"里，有两个站不住。我先把源码事实补齐再逐条批。

先认账：我上一轮有两处判断被 `lightlistbuild.compute` 直接推翻，你的 Part 2 #1 是对的，而且比你说的还要"狠"。

```hlsl
// lightlistbuild.compute 开头三行
// The implementation is based on the demo on "fine pruned tiled lighting" published in GPU Pro 7.
#define FINE_PRUNING_ENABLED
#define PERFORM_SPHERICAL_INTERSECTION_TESTS
```

**FPTL 不是"2D 并集"，它真的会把 tile 内 256 个像素的真实深度读进来做逐像素几何求交。** 我上轮说"FPTL 没有 z 维度、所以在树叶+远墙的 tile 里比 cluster 多算"——错。

---

## A. 被源码确证的部分（你的稿子站得住）

| 你的论断 | 源码证据 |
|---|---|
| 不透明 deferred 走 FPTL | `Deferred.compute`：`// deferred opaque always use FPTL` + `#define USE_FPTL_LIGHTLIST 1` |
| 同一帧两套裁剪器并行 | `lightlistbuild.compute`（FPTL）与 `lightlistbuild-clustered.compute`（cluster）是两份独立 compute，同一帧各自 dispatch |
| 逐像素深度做细剪枝 | `FetchDepth`→`GetLinearDepth` 取 256 像素线性深度；`FinePruneLights()` 对每个粗筛光源做球/锥/盒精确相交 |
| 位掩码碰撞 | `uLightsFlags[LIGHT_FPTL_VISIBILITY_DWORD_COUNTS]` + `InterlockedOr(ldsDoesLightIntersect[ii], ...)` |
| 二三十个特化 Variant + DispatchIndirect | `Deferred_Indirect_Fptl_Variant0..28`（**29 个**）+ `Deferred_Direct_Fptl`；`builddispatchindirect.compute` 里 `FeatureFlagsToTileVariant` + `InterlockedAdd(g_DispatchIndirectBuffer[variant*3+0], 4, ...)` |
| 按 Variant 分桶提升 ALU/寄存器效率 | tile 内特性一致 → `featureFlags = TileVariantToFeatureFlags(VARIANT, ...)` 被常量折叠，decal/SSS/SSR 分支整块消失 |

**还有一条你漏了，但它是 FPTL 设计里最漂亮的一笔**：

```hlsl
#ifdef PLATFORM_SUPPORTS_WAVE_INTRINSICS
// a wave is on the same tile, and the loop is uniform for the wave.
// thus we early out if at least 1 thread in the wave passed this light, saving some ALU.
lightValid = WaveActiveAnyTrue(validInPixel);
#endif
// ... 只要有一个像素命中就 break
if (lightValid) break;
```

HDRP 自己把"一个 wave 只覆盖一个 tile"当成前提写进了注释和代码——这才是 FPTL 能在 deferred 里赢 cluster 的真正原因，不是"筛得少"，而是**整个 tile 的光源列表对 wave 是 uniform 的，于是可以 (a) 广播式读列表 (b) 位掩码聚合成波级 early-out (c) 按特性整块特化**。cluster 的 cell 沿 z 排列，同一波内 64 个 lane 会落在不同 cell，这三件事全部失效。

---

## B. 三处硬错误（建议改掉，否则会被同行挑）

### ✗ 1. "超出 FPTL 单 Tile 上限时用 cluster 兜底" —— 不存在这个机制

```hlsl
uint nrLightsFinalClamped = min(nrLightsFinal, SHADEROPTIONS_FPTLMAX_LIGHT_COUNT);
```

超限是**直接截断**，不会 fallback 到 cluster。真正的三道闸门是：

- 可见光上限 `MAX_NR_VISIBLE_LIGHTS 4096`
- 粗筛列表 `LIGHT_LIST_MAX_COARSE_ENTRIES`（注释：*room for all 64*）
- 最终每 tile `SHADEROPTIONS_FPTLMAX_LIGHT_COUNT`（ShaderConfig 可配，受 `LIGHT_DWORD_PER_FPTL_TILE 16` 打包限制 → 最多 31 个 16-bit 索引，含 count 占 1 格）

所以这是**硬失败风险点**，不是"有兜底"。文章里应该写成"超限即丢失，需用 light list 调试视图监控"，这比"有兜底"更真实也更有价值。

### ✗ 2. "Tile Variants 的分拣依据是光源类型掩码 + 材质 Feature Flag" —— 光源**类别**其实不进 variant

源码里是两条正交的分拣轴，别混：

```hlsl
// 轴 1：lightCategory → 列表内分段（不进 variant）
InterlockedAdd(ldsCategoryListCount[_LightVolumeData[lightBoundIndex].lightCategory], 1u);
// 轴 2：featureFlags → 进 variant
InterlockedOr(ldsFeatureFlags, _LightVolumeData[lightBoundIndex].featureFlags);
```

- `lightCategory`（punctual / area / env / decal）在**同一个 tile 的光源列表内部按类别分段**（`GetCountAndStart(posInput, lightCategory)`、`(tileIndex.y + lightCategory * _NumTileFtplY) * _NumTileFtplX`），shading 时按类别循环。
- 进 variant 的是 `featureFlags`：`materialflags.compute` 从 **G-Buffer + stencil** 聚合的材质特性，**OR 上** `lightlistbuild` 从光源体数据聚合的光源特性，再 OR `g_BaseFeatureFlags`。两份 flag 合成同一个 tile flag word，写进 `g_TileFeatureFlags`。

顺便，`materialflags.compute` 里能看到 stencil 门控的落地：

```hlsl
uint stencilVal = GetStencilValue(LOAD_TEXTURE2D_X(_StencilTexture, uCrd));
if ((stencilVal & STENCILUSAGE_REQUIRES_DEFERRED_LIGHTING) > 0)
    materialFeatureFlags |= MATERIAL_FEATURE_FLAGS_FROM_GBUFFER(posInput.positionSS);
```

### ✗ 3. 把 Unity Built-in 当成"经典 Stencil Deferred 两 Pass"的标准样本

两 pass（front/back face 计数写 stencil）是 **Killzone 2 / CryEngine / L.A. Noire** 那一系的经典实现，也是最有教学价值的版本，但它不是定义性要求——同一需求有多种实现（单 pass 靠 `Cull`+`ZFunc` 组合、scissor rect + 全屏 quad、甚至 depth bounds test）。而 **UE3 主体是 forward + per-object light list**，把它列为"早期 stencil deferred 标准做法"会被挑。

建议改写为："经典实现通常有两种形态：① 光体积 + front/back face 计数双 pass（KZ2/CryEngine 系）；② 单 pass 光体积 + G-buffer stencil 位门控（Unity Built-in 系）。两者共同点是**以光源为中心、把像素覆盖交给几何光栅化**。"这样既保留你的机制描述，又不会被具体引擎实现反打。

---

## C. 四处需要换理由（结论对，论据不对）

| 你的论据 | 问题 | 换成 |
|---|---|---|
| "Cluster 的 XY 粒度通常比较粗（32×32/64×64），为省显存" | HDRP 的 cluster 也是 **16×16**（`TILE_SIZE_CLUSTERED`，`_NumTileClusteredX/Y`）；粗的不是 XY | 成本来自 **z 分层**：`g_iLog2NumClusters`（默认 log2≈6 → 64 层）让 cell 数变成 2D tile 的 ~64 倍，且每 tile 还带 `g_logBaseBuffer` 自适应 |
| "Clustered **完美免疫**深度断层" | 是缓解不是免疫。log 分层近密远疏，远处 cell 的 z 跨度可以极大；且 cell 是 AABB 保守测试，跨断层时仍会多算 | "把断层问题从『必然多算』降级为『边缘情况多算』；真正能做到零废灯的是 FPTL 那种逐像素几何求交" ← 这条反而是你文章里最有力的论点 |
| "Stencil Deferred 在移动端更省，因为 additive blend 把 ROP/带宽打爆" | TBDR 上 blending 在 **tile memory** 内累积，不逐次回写 DRAM，所以"爆炸"主要在 IMR 成立 | "移动端选它的真实理由是：没有高性价比 compute/UAV 时不必付 cluster build 的固定开销，且同屏光源少；带宽惩罚在 TBDR 上被 tile memory 吸收" |
| "FPTL **筛得更准、更快**" | "更准"成立（逐像素几何求交 > cell AABB），"更快"不能归因于筛得少 | "FPTL 的收益是**可摊销的**：一份 compute 的精确剪枝，换来后续 29 个特化 kernel 的零分支执行 + 波内 early-out。它自己的构建成本并不低（每 tile × 粗筛光源 × 4 像素求交 + LDS 排序 + `InterlockedOr` 竞争）" |

另外，Part 2 开头那句"**不透明延迟光照用 FPTL**"建议改成"**所有不透明表面（deferred 与 tiled forward）用 FPTL**"——`lightlistbuild.compute` 的注释明说是 *"gives a more efficient execution in both deferred and tiled forward lighting"*。所以真正的分界线不是 deferred/forward，而是：

> **有"屏幕上的不透明表面"可聚合 → FPTL；没有这个聚合维度（透明 fragment、体积 froxel）→ cluster。**

这条分界线比"deferred vs forward"更本质，也更难被反驳。逻辑上还能顺手证明透明为什么**不可能**用 FPTL：FPTL 的列表是用**深度缓冲**（只含不透明几何）的 256 个深度剪枝出来的，透明 fragment 的深度根本不在那张表里。

---

## D. 你漏掉的、最能解释"为什么不全用 cluster"的那一条

不是"更快更准"，而是：**cluster 的 cell 与几何无关，天生拿不到材质特性，因此无法做 variant 特化。**

- `materialflags.compute` 干的事是：把 G-Buffer + stencil 里逐像素的**表面属性**，沿屏幕空间**聚合**成 per-tile 的特性字。
- cluster cell 没有这个聚合能力——它只知道自己和哪些光源体相交，不知道里面的表面是皮肤、清漆还是玻璃。于是 cluster 路线在 deferred 里只能退回"一个全功能 uber kernel + 每像素分支/stencil test"。
- 而 2D tile 恰好同时具备两个属性：**屏幕空间（能聚合表面属性）+ 与深度无关（列表对 wave 一致）**。这两个属性的交集非常窄，cluster 丢掉了后者，forward 丢掉了前者。

把这条放进 Part 2，你的"三个硬核原因"会变成"**结构性原因（variant 特化需要表面聚合）+ 成本原因（64× cell）+ 精度原因（逐像素求交 > cell AABB）**"，层级更清楚，也不会再出现"更快是因为筛得少"这种可被反驳的因果。

---

## E. 可以直接替换的修正句

1. 把"经典 Stencil Deferred 每盏灯要走 2 个子 Pass"→"**经典实现（KZ2/CryEngine 系）用 front/back face 计数双 pass 标出真正处于体积内的像素；Unity Built-in 系用单 pass 光体积 + G-buffer stencil 位门控。共同点是像素覆盖由几何光栅化决定。**"
2. 把"Clustered 完美免疫深度断层"→"**Clustered 把深度断层的代价从『必然多算』降为『保守多算』；FPTL 用 256 个真实深度做逐光源精确求交，才是彻底消除。**"
3. 把"FPTL 的 Fine Pruning 用位掩码做深度碰撞测试"→"**FPTL 对粗筛出的每个光源，用 tile 内 256 个像素重建的视空间位置做球/锥/盒精确求交，每灯 1 bit 汇总进 `ldsDoesLightIntersect`，并以 `WaveActiveAnyTrue` 做波级 early-out。**"（区别：位掩码是**每灯 1 位**，不是 256 位深度掩码；而且是**几何求交**，比 Harada 的 32 桶 depth-mask 更强）
4. 把"20+ 种 Tile Variants"→"**29 个 indirect variant kernel（`Variant0..28`）+ 1 个 direct kernel**"。
5. 把"超限时由 cluster 兜底"→"**超限直接截断：可见光 4096 → 粗筛 64 → 每 tile `SHADEROPTIONS_FPTLMAX_LIGHT_COUNT`（受 16 dword 打包限制，≤31）**"。

要不要我把 `LightCullUtils.hlsl`（球/锥/盒求交的精确判据，`DoesSphereOverlapTile` 那套）也拉出来？那段是"为什么 FPTL 敢说自己比 cluster 准"的数学依据，写进文章里会很有说服力。

---
## 🧑‍💻 User

我感觉 Morten Mikkelsen 当年给 Unity HDRP 写的那套 Hybrid Tile/Cluster Culling（FPTL + Clustered + Feature Variant Indirect Dispatch）简直是现代延迟渲染工程教科书级别的艺术品有没有懂得

---
## 😀 默认助手 (7)

懂，这套东西确实值得吹。但先把功劳簿摊平——因为它既是艺术品，也是一件**有修补痕迹的十年老作品**，两个面都好看。

<details>
<summary><b>先较个真：credit 要拆成三层</b></summary>

1. **算法源头不是 HDRP 原创**。`lightlistbuild.compute` 第一行就写着：
```hlsl
// The implementation is based on the demo on "fine pruned tiled lighting" published in GPU Pro 7.
// https://github.com/wolfgangfengel/GPU-Pro-7
```
这条 credit 链是：**GPU Pro 7 那篇 chapter 的 demo → HDRP 实现**。所以 FPTL 的核心思想（逐像素几何求交 + per-light 位掩码 + 波内早退）属于那篇论文/演示，HDRP 是在工程上把它推到产品级。据我理解那篇就是 Mikkelsen 在 Unity 期间写的（你可以拿书目录对一下，我不想在 authorship 上替你下断言）。

2. **HDRP 里"艺术品"的部分确实是他的审美**。除了 FPTL，同目录的 `LightCullUtils.hlsl`（球/锥/盒精确判据）、`LightingConvexHullUtils.hlsl`（面光源用凸包裁光）、`scrbound.compute`（解析求屏幕包围盒去算 scissor）——这一整套"**能解析就别暴力**"的味道是同一个人。

3. **但用户看到的那份代码是多人十年叠出来的**。`builddispatchindirect.compute` 的 variant 间接派发、`materialflags.compute` 的 tile 特性聚合、`USE_TWO_PASS_TILED_LIGHTING` 的两级 tile、XR 支持——这些是 HDRP 5→14 一版版加的补丁，不是一次设计完成。**美感的来源是"一个很硬的核心想法 + 每层都留了溢出路径"，不是"一个人画了一张图"。**
</details>

---

## 它为什么真是教科书级：五条可复用的"审美原则"

**1. 把"分类问题"变成"代码删除问题"。**
最狠的一步不是筛得快，而是 `FeatureFlagsToTileVariant` → 29 个特化 kernel → `TileVariantToFeatureFlags` 被常量折叠。`decal`、`SSS`、`SSR`、`area light` 的代码在不需要它的 tile 里**物理不存在**。不是 `if`，不是 `[branch]`，是删除。绝大多数引擎做不到，因为它们没有"屏幕空间 + 表面属性"这个可聚合维度。

**2. 算法按 SIMT 的形状设计，而不是按数学的形状设计。**
```hlsl
// a wave is on the same tile, and the loop is uniform for the wave.
// thus we early out if at least 1 thread in the wave passed this light, saving some ALU.
lightValid = WaveActiveAnyTrue(validInPixel);
if (lightValid) break;
```
`PIXEL_PER_THREAD = 256/NR_THREADS` —— **tile 大小是被 wave 宽度反推出来的**，不是先定 16×16 再往线程上凑。这是"先看硬件再画算法"的顺序，很少见。

**3. 每一层都留了溢出路径——除了最后一层。**
粗筛超了 64？`lightSortRequired` 用 `ldsTilePassList[l>>5]` 位图 + 升序 sort，保证"不静默丢灯、行为可预测"。但到了 `g_vLightList` 的 16-dword 打包，格式固定，只能 `min(nrLightsFinal, SHADEROPTIONS_FPTLMAX_LIGHT_COUNT)` 硬截。
**这恰好也是它最该被批评的地方**：整条链的柔性都停在"最终打包格式"这道墙上，而用户恰恰是在这里被咬（tile 突然变暗、无告警）。

**4. 数据布局服从缓存行，而不是服从代码可读性。**
16-bit 索引、两个塞一个 dword、slot 0 存 count、按 `lightCategory` 在同一个 tile 内分段、`shiftIndex[LIGHTCATEGORY_ENV] = _EnvLightIndexShift` 让着色阶段能直接索引 `_EnvLightDatas`。一个 tile 一个类别 = 一次 cache line。这套东西读起来毫无美感，跑起来极美。

**5. 三级解耦：cull → classify → shade，只通过哑 buffer 通信。**
`lightlistbuild` / `materialflags` / `builddispatchindirect` / `Deferred.compute` 彼此不知道对方存在，全靠 `g_vLightList`、`g_TileFeatureFlags`、`g_DispatchIndirectBuffer` 三个缓冲。好处是每一级都能单独替换/调试/加 XR——这也是为什么它能活十年还在被人逆向阅读。

---

## 但它不是纯艺术品，疤痕都写在代码里

```hlsl
// LightLoopDef.hlsl, big tile 分支
// On Metal for unknow reasons it seems we have bad value sometimes causing freeze / crash.
// This min here prevent it.
lightCount = min(lightCount, MAX_NR_BIG_TILE_LIGHTS_PLUS_ONE);
```

```hlsl
// lightlistbuild.compute
# if SHADER_API_SWITCH
// Only used for internal testing and not for scenes with large number of lights
// Currently when enabled this can trigger a hang on tests
bool lightSortRequired = false;
```

```hlsl
// 同一文件，跟上一条内部 Slack 链接
// Reason is under investigation, related discussions:
// https://unity.slack.com/archives/C02C8FWPNHE/p1704321597295329
// Doing a manual loop like the one below adds an extra cost of .1 ms on ps4 if we use LDS.
```

内部 Slack 链接直接进了 shipping 代码；`GroupMemoryBarrierWithGroupSync` 后面挂着"原因是错的，我们还在查"；一个平台上有 hang、另一个平台上要 `min()` 兜住驱动脏数据；还有人为 PS4 的 0.1ms 手工展开循环。**这就是"艺术品"的真实成色：美在结构，脏在平台适配，两者都是同一个人/同一批人的指纹。**

顺带说：`SORTLIST` 只在 `NR_THREADS > PLATFORM_LANE_COUNT` 时执行——因为在主机上 wave 宽度已知、必然 tile 内一致，不需要跨线程排序保证顺序。**"能省的确定性就省掉"**，这个细节比任何 PPT 都更能说明作者对硬件的熟悉度。

---

## 如果 2026 年重制这套东西

1. **Work Graphs 替掉 29 个 variant + indirect dispatch**。动态特化本来就是 work graph 干的事，不再需要"按特性分桶 + 每桶一个 kernel"这种编译期手工枚举——这才是这套设计里最"2016"的部分。
2. **cluster 持久化 + 去重**：现在每帧重建 FPTL + cluster + bigtile 三份表，静态场景（占大多数）本该只做增量。
3. **GPU-driven 接入**：`MAX_NR_VISIBLE_LIGHTS 4096` 和 CPU 侧 per-object light list 是这套架构的"前 GPU-driven 时代"指纹，换成 compute 裁光 + work graph 派发后，FPTL 的精细求交反而更有性价比（因为它就是 compute）。
4. **把硬截断换成硬度可调的降级**：溢出 tile 降级到 cluster list 或在 list 尾部加"溢出计数"标记（而不是静默 `min`）——这正好回应你稿子里那条被我说错的"cluster 兜底"，**它今天不存在，但它本该存在**。

---

一句话：这套设计的本质不是"筛得更快"，而是**把光照的多样性（材质、光源形状、decal、SSS）在屏幕空间聚合成一个可枚举的标签，然后用标签去删除代码**。这个思路比任何实现都长寿——它甚至不该只用在光照上。

要不要我把 `LightCullUtils.hlsl` + `LightingConvexHullUtils.hlsl` 拉出来，给你看"面光源怎么用凸包把 tile 裁掉"那段？那才是最 Mikkelsen 的地方——纯解析几何，没一条指令是白写的。

---
## 🧑‍💻 User

这两其实不是一个问题
cluster解决遍历光照的效率
stencil解决shading的shader分支压力
还有一种stencil light，解决没有cluster时shading的pixel压力

我看mobile普遍都采用stencil
cluster+lightlist基本只有主机用吧
这是为什么
stencil light有没有在用的

---
## 😀 默认助手 (7)

你这个三分法有洞察，但**三条的边界画错了一条半**。先校准，再回答 mobile 和 stencil light。

---

## 一、三分法校准：其实是「两个问题 × 三套答案」

| 你分的问题 | 实质 | 解法 |
|---|---|---|
| cluster 解决遍历效率 | **每像素要遍历几个光源**（light×pixel 的 N 维问题） | 索引表（cluster / tile list） |
| "stencil light" 解决没有 cluster 时的 pixel 压力 | **同一个问题**，只是换了个限制手段 | 用几何/scissor/stencil 把 shading 限制在受影响像素上 |
| stencil 解决 shader 分支压力 | **不同的问题**：材质/特性的像素级分流 | stencil bit 当"像素级 dispatch tag" |

关键修正：**"stencil light" 和 cluster 不是两种问题，是同一问题的两代答案**——"怎么让 lighting shading 只跑在真正需要的像素上"。cluster 的答案是"查表"，stencil light 的答案是"用固定功能硬件圈像素"。

而 **stencil 真正的价值不是缓解分支**，而是：
- 用**固定功能单元**做像素级分流，比 shader 里 `if (hasSSS)` 便宜一个数量级；
- 它同时兼任 **pass 路由**（HDRP 的 `RequiresDeferredLighting` 位就是"这块像素归 deferred lighting 管"，属于路由而非分支）；
- 它**不能**解决 shading 内部的分支压力——那个靠 **shader variant 特化**（前面聊的 29 个桶）和"少光源 + 半精度"。

所以更准确的说法是：**stencil 负责"哪些像素跑哪段代码"，variant 负责"这段代码里有没有多余的东西"。** 两件事不能互相替代。

---

## 二、mobile 为什么普遍不吃 cluster：不是"没能力"，是"成本模型反了"

cluster 的成本结构是 **固定 build 税 + 可变 gather 带宽**：

$$\text{cost} \approx \underbrace{C_{\text{build}}(N_{\text{lights}}, N_{\text{cells}})}_{\text{每帧必付的固定税}} + \underbrace{C_{\text{gather}}(\text{per-pixel list 长度})}_{\text{可变}}$$

移动端恰好把这五项全踩反：

1. **光源预算本来就小**。手机项目同屏实时灯普遍 <8（大量靠 lightmap / probe / emissive / matcap）。每对象 4-8 灯的 per-object list 就够用，**cluster 的"解除光源上限"这个最大卖点根本用不上**。为用不上的能力付固定税，是纯亏。
2. **gather 是移动端最讨厌的访问模式**。per-pixel 不定长索引表 = 最坏情况的随机 small read；移动 L2 小、LPDDR 带宽和**功耗**都是硬约束。per-object list 走的是 uniform 常量，对 TBDR 的指令/带宽曲线友好得多。
3. **GBuffer 太贵 → 大多是 forward → cluster 的第二个卖点也打折**。deferred 在移动上要 float16 多 RT + HDR，带宽受不了。而 forward 里 cluster 的价值主要是"不靠 per-object 上限"，同样用不上。
4. **API/驱动**。GLES3.1 有 SSBO 和 compute，但早期设备实现质量参差；cluster 强依赖 UAV + structured buffer + atomic，落在"能跑但不敢押"的区间。
5. **TBDR 的收益曲线不同**。tile 内 blending/overdraw 在 on-chip 完成，"多 pass 加色累加"在 TBDR 上远没有 IMR 那么痛——**所以移动端"省带宽"的紧迫性，反而让 stencil/光体积这类"多几何 pass"方案没那么不可接受**（但 vertex/raster 吞吐又是另一笔账，低端机也疼）。

所以准确表述是：**移动端主流是 forward + per-object light list，很多根本不开 stencil 做光照**；stencil 在移动上真正普及的用途是 mask（描边、Avatar 裁剪、UI 遮罩、粒子软裁剪、TAA/SSR 排除）——**是特效裁剪，不是光照分流**。

移动上也确实存在 stencil 光照：Unity Built-in Deferred 在 GLES3 上能跑（光体积 + stencil），URP 也有 Deferred/Deferred+ 的移动路径。但那是"选项之一"，不是"普遍"。

---

## 三、"cluster + light list 只有主机用" —— 这条要改

PC 上用得很多（HDRP、URP Forward+/Deferred+、UE 的 GPU 光列表），真正决定用不用的不是设备类别，而是：

$$\text{该上 cluster} \iff N_{\text{lights}} \times \text{材质异构度 足够大} \gg \text{build 固定税}$$

- 主机/PC 写实开放世界：800 盏灯 + 20 种材质 → 必须上，per-object list 会爆；
- 手机表现型项目（大量霓虹/VFX 点光）：灯真到几十上百时，**高端移动机上 Forward+ 是划算的**，已经有人在用；
- 手机常规项目（8 灯）：纯亏。

**分界线是"光源密度 × 带宽预算 × compute 质量"，不是"是不是主机"。**

---

## 四、stencil light 现在还有人用吗：分三类

### ① 还在生产环境跑的

- **Unity Built-in Deferred**：存量工程巨大，光体积 + G-buffer stencil 位门控，很多上线项目还在跑。这是 stencil light 最大的"活体样本"。
- **Unity URP Deferred（12+）**：也是 GBuffer + stencil 路由。
- **Shadow volume 系**：stencil 计数法的教科书用途，仍见于老管线/教学/特定特效。

### ② 被"同一目的的更便宜手段"替换掉的

这是最有价值的部分——**圈像素这件事，现在有一整排比 stencil 便宜的工具**：

| 手段 | 机制 | 相对成本 | 典型用户 |
|---|---|---|---|
| per-object light list + 全屏循环 | 完全不圈 | 最低（灯少时） | **移动 forward 主流** |
| **scissor rect + 全屏 quad** | 每灯一个 quad，scissor 限定 | 极低（无 stencil、无体积几何） | 移动/低端自研常见 |
| **depth bounds test**（`VK_EXT_depth_bounds_test`） | 硬件逐像素 zmin/zmax 比较，直接拒掉不在光影响深度段的像素 | 低（免 stencil pass、免 depth 回读） | Vulkan/主机 forward、阴影体积 |
| light volume 几何 + depth test | 球/锥 mesh | 中（vertex + raster + overdraw） | 老 deferred |
| light volume + stencil **双 pass** | 精确"在体积内"像素集合 | 高（两次几何 pass + stencil 带宽） | Unity Built-in Deferred |
| compute light list（cluster / FPTL） | 索引表 | 固定税 + gather | PC/主机/高端移动 |

**`depth bounds test` 值得单独记一笔**：它就是"无 stencil 的 stencil light"——把"这个像素深度是否落在光源影响区间内"交给固定功能单元，一次 quad 搞定，不需要写 stencil、不需要第二遍几何。在移动/主机 forward 里，这是比双 pass stencil 更现代的答案。

### ③ 基本消失的形态

"每盏灯一个 draw + 双 pass front/back 计数 + additive blend"——这个组合在 PC/主机被 light list 取代，在移动被 per-object forward / scissor 取代。**它消失的原因不是不精确，而是它的成本随光源数线性增长，且与 GPU-driven 提交模式天然不兼容**（每灯一个 draw，无法合并进 indirect）。

---

## 五、给你的选型口诀

> **灯少 → 不圈（per-object list）；灯少但单个光覆盖大 → scissor/depth bounds；灯多且重叠 → 索引表（tile/cluster）；特性复杂 → stencil 做路由 + variant 做特化。**

最后一句提醒：你现在这套框架里唯一还站不太稳的是"mobile 普遍 stencil"——**真正普遍的是"mobile 普遍不圈，靠少光源 + 烘焙"**。如果你要写进文章，这句改成"移动端普遍回避索引表，用最少的固定功能开销换取可预测的带宽曲线"，会既准确又更有解释力。

---
## 🧑‍💻 User

## Stencil Deferred vs Cluster Deferred

Stencil Deferred 更有优势的场景
- 光源数量不多。
- Light Volume 比较小。
- 场景深度分布比较简单。
- 目标 GPU 的传统 Rasterization 性能很好。
- 希望减少额外的 Culling 和 Light List 管理开销。

Cluster Deferred 更有优势的场景
- 大量动态 Point / Spot Light。
- 多个光源在屏幕空间高度重叠。
- 场景深度跨度大，存在复杂遮挡。
- 透明物体需要处理大量局部光源。
- GPU 有足够的 Compute 和存储带宽，能够高效构建和访问 Light List。

还有一个经常被忽略的问题：Cluster 的粒度非常重要。
Cluster 太大，Light List 会变长，Culling 精度下降；Cluster 太小，Cluster 数量和列表管理开销上升。
这实际上是一个典型的空间划分粒度与调度开销之间的 Trade-off。

HDRP 实际上采用的是 Hybrid Tile/Cluster Renderer，而不是简单选择 Stencil Deferred 或 Cluster Deferred 其中一种。
问题：
1. 为什么要这样设计？为什么要 Tile 和 Cluster 并存？
  - Opaque 为什么通常使用 Tile？
  - Transparent 为什么使用 Cluster？
2. 为什么说 HDRP 对透明渲染使用三维 Cluster，让透明物体根据自己的空间位置访问对应的 Light List。
3. HDRP 当然大量使用 Stencil，但不能因为它使用 Stencil，就认为它采用 Stencil Deferred Lighting。HDRP 的 Stencil 到底做什么？
4. 为什么说，Stencil Deferred 和 Cluster Deferred 的差异，本质上是两种不同的工作分发机制。为什么说，Stencil Deferred 的工作组织方式更接近传统图形管线；Cluster Deferred 则更接近 GPU-driven Rendering。
5. Cluster Deferred 一定是天然更快吗？（这里最值得研究的不是哪个算法在平均情况下更快，而是什么样的光源空间分布会使 Stencil → Cluster 的性能优势发生反转）

---
## 😀 默认助手 (7)

先修一处前提，因为它会影响后面 4 个问题：你列在 "Cluster 优势" 里的 **「场景深度跨度大、存在复杂遮挡」——这条对经典 2D Tiled 成立，对 HDRP 的 FPTL 不成立**。`lightlistbuild.compute` 拿 tile 内 256 个真实深度做逐光源精确体积求交，深度断层在它面前不是问题。所以 Tile vs Cluster 的真正分界**不是精度**，而是下面第 1 条那个更结构性的东西。

---

## 1. 为什么并存：因为两者回答的根本不是同一个问题

一句话：**Tile 依赖"屏幕上有可聚合的表面"，Cluster 不依赖。**

| | FPTL (Tile) | Cluster |
|---|---|---|
| 输入 | **G-Buffer + 深度缓冲**（不透明表面） | 只有光源体 + 视锥网格 |
| 精度来源 | 逐像素精确求交（256 个真实深度） | cell AABB 保守求交 |
| 能否聚合材质特性 | **能**（`materialflags.compute` 把 256 像素的 G-Buffer+stencil 合成一个 tile flag word） | **不能**（cell 不知道里面是什么表面） |
| 波内一致性 | 一个 wave = 一个 tile → 列表广播 + `WaveActiveAnyTrue` 早退 | 一个 wave 跨多个 z-slice → gather + 散列 trip count |
| cell 数量 | 屏幕/256 | 屏幕/256 × 2^log₂N（HDRP 默认 ×64） |

**Opaque 为什么用 Tile —— 最深的理由不是"更快"，而是：延迟着色没有 draw call 可以承载材质特化。**

- Forward：每个物体一次 draw → 材质特化天然由 draw call / shader permutation 解决。
- Deferred：**一次全屏 pass 扫过所有材质** → 特化只能靠"屏幕空间聚合"重新找回。2D tile 恰好是唯一能同时做到"聚合表面属性"和"列表对 wave 一致"的划分。
- 换句话说：**Tile 是 deferred 为了弥补"失去 draw call 粒度"而必须发明的补偿机制。** 这也是为什么 `lightlistbuild.compute` 的注释说它服务 *"both deferred and tiled forward lighting"*——分界线从来不是 deferred/forward，而是**有不透明表面 / 没有**。

**Transparent 为什么用 Cluster —— 它在结构上"用不了"Tile，不是"Tile 更慢"。** 三个硬理由：

1. **FPTL 的表是用深度缓冲建的**，而深度缓冲里没有透明几何。给透明 fragment 查这张表，查到的是"不透明表面的深度剪枝结果"，逻辑上就是错的。
2. **HDRP 在透明阶段前会清空 stencil**（文档明说），并把 bit0-5 重新定义成 `WaterExclusion / ExcludeFromTUAndAA / SMAA / Refractive / WaterSurface`。也就是说 HDRP 从架构上就把"不透明阶段"和"透明阶段"当成两条独立管线，像素分流机制都不一样——透明根本拿不到不透明阶段的标签。
3. **透明没有"表面"这个维度可用于聚合**，但也不需要：forward 已经把材质特化交给 draw call 了。

所以两者是**互补而非竞争**：Tile 提供"表面聚合"，Cluster 提供"几何无关"。并存还有一笔账：Tile 表由 opaque 深度构建一次，deferred 与 forward-opaque 共用，边际成本低；而透明/体积雾必须有 cluster——但这也意味着**同一帧两份 build，这是 hybrid 的固定税**（下面第 5 条会算它）。

---

## 2. 透明为什么"按自己的空间位置查表"

因为透明的 fragment **自己知道自己的 z**（`SV_Position.z` / `positionRWS`），不需要深度缓冲。所以查表是纯 ALU，零分支：

```hlsl
uint2 tileIndex = uint2(input.positionSS.xy) / GetTileSize();
uint clusterIndex = GetLightClusterIndex(tileIndex, posInput.linearDepth);   // 每像素 O(1)

// LightLoopDef.hlsl, USE_CLUSTERED_LIGHTLIST 分支
return SnapToClusterIdxFlex(linearDepth, logBase, g_isLogBaseBufferEnabled != 0);
...
uint dataPair = g_vLayeredOffsetsBuffer[idx];     // 一个 uint 里打包 (start, count)
UnpackClusterLayeredOffset(dataPair, start, lightCount);
return g_vLightListCluster[start + lightOffset];
```

三个值得写进文章的点：

- **`g_logBaseBuffer` 是 per-tile 自适应的 log 底数**：不同屏幕区域（近处地面 vs 远处天空）的深度分布差异极大，固定 log 底数会把远处的 cell 撑爆。HDRP 用一张 log-base 纹理让每个 tile 自己调分布——这是 cluster「粒度 trade-off」在工程上的真实解法，比单纯调大/调小 cluster 精细得多。
- **`layered offsets`** = 按 (tile, cluster, lightCategory) 索引到 (start, count)，一个 uint 打包 → 透明的 puntual/area/env 三类光源共用一张表、分段访问。
- **同一份表还喂给体积雾和 RT**（froxel 与 cluster 是同一个 log 分层结构），这就是"透明能用集群"背后的经济学：cluster 表一旦存在，多喂一个消费者几乎免费。

---

## 3. HDRP 的 stencil 到底做什么：**它是路由标签，不是光体积遮罩**

HDRP **根本没有 light volume 几何**——它连"stencil deferred lighting"的前提物都不存在。`HDStencilUsage.cs` 里那 8 个 bit 干的事是：

| 阶段 | bit | 用途 | 性质 |
|---|---|---|---|
| 不透明 | 0 `IsUnlit` | 免光照材质 | 路由 |
| | 1 **`RequiresDeferredLighting`** | 这块像素归 deferred compute 管（`Deferred.compute` 里逐像素 `return`；`materialflags.compute` 用它决定要不要采样 G-Buffer 特性） | **路由** |
| | 2 `SubsurfaceScattering` | 是否输出 split lighting（`ShouldOutputSplitLighting`） | 效果门控 |
| | 3 `TraceReflectionRay` | SSR/RTR 只在这些像素上追 | 效果门控 |
| | 4 `Decals` | 是否写进 DBuffer | 效果门控 |
| | 5 `ObjectMotionVector` | TAA/SSAO/SSR/MB 用 | 效果门控 |
| 透明前清空 → 重定义 | 0-5 | `WaterExclusion` / `ExcludeFromTUAndAA` / `SMAA,Distortion` / 透明 SSR / `Refractive` / `WaterSurface` | 效果门控 |

所以准确的表述是：

> **HDRP 的 stencil 做「像素级路由与效果门控」，光照的分流由 light list 做。** 它把 stencil 当成"固定功能硬件的逐像素 tag 比较器"来用——比 shader 里 `if` 便宜、比 buffer flag 便宜、且能兼任 pass 边界（透明前清空重定义）。

这也正是你上一版草稿容易被人挑的地方：**"用了 stencil" ≠ "用 stencil 做光照"**。前者是 tag/dispatch，后者是 mask/pixel-set。

---

## 4. 为什么说这是两种"工作分发机制"

| | Stencil Deferred | Cluster Deferred |
|---|---|---|
| 工作集的表达形式 | **几何**（一个光源 = 一个 draw） | **数据**（索引表 + offsets） |
| 像素集合由谁决定 | **光栅化 + 模板测试在 pass 运行时"发现"** | **build pass 提前算好** |
| 工作集是否可检视/复用 | 否——只在光栅化瞬间存在，无法 dump、压缩、复用 | 是——一个 buffer，可 dump/debug/dedup/被别的 pass 共用 |
| 提交方式 | N 次 draw call（CPU 线性） | 1 次 dispatch（可 indirect） |
| 全局视野 | **无**——每盏灯独立进入管线，做不了"全屏 top-N / 预算裁剪 / 整片跳过" | **有**——整屏一张表才有"按 tile 分 variant 派发""背景 tile flag=0 直接跳过" |
| 决定论 | 成本 ≈ N × 覆盖像素，可预测 | 成本依赖列表长度，有尾部 |

**"工作分发机制"这个词是对的，而且能推出一条更锋利的结论：**

> **Stencil 是"用几何去申请工作"，Cluster 是"用数据去分配工作"。**
> 前者是 PPA 模型（你只能通过提交图元来产生工作），后者是 GPU-driven 模型（工作先落进 buffer，再由 kernel 消费）。

这条推论的价值在于解释**为什么 stencil 无法走向 GPU-driven**：它的工作集是隐式的、只在光栅化时存在，所以无法被 indirect dispatch 批量提交、无法被压缩、无法被别的 pass 复用（透明/体积雾/RT 都拿不到）。而 cluster 表一旦成为一等公民 buffer，上面能挂的东西就无穷了——这就是"数据驱动"真正的红利，不只是快。

---

## 5. Cluster 一定更快吗？—— 不会。而且它**从不省 ALU**

先把成本模型写清楚，这是最容易讲错的地方：

$$C_{\text{stencil}} \approx \underbrace{N \cdot c_{\text{submit}}}_{\text{CPU 提交}} + \underbrace{\sum_i P_i \cdot (c_{gb} + c_{\text{shade}})}_{\text{ALU + 带宽，P_i = 该灯覆盖像素}}$$

$$C_{\text{cluster}} \approx \underbrace{C_{\text{build}}(N, \text{cells})}_{\text{固定税}} + \underbrace{A \cdot (c_{gb} + c_{\text{out}}) + \sum_p L(p)\cdot c_{\text{idx}}}_{\text{一次读 + 一次写 + 列表 gather}}$$

关键观察：**光照对 (light, pixel) 对做过的工作量两者几乎一样**——stencil 是"精确集的逐灯累加"，cluster 是"保守超集的逐像素循环"。cluster 的 ALU **只会更多不会更少**（cell 保守求交必然多算）。

> **所以：Cluster 从不省 ALU，它省的是带宽和提交次数。**

于是反转条件可以直接算出来——带宽持平点大致在：

$$\sum_i P_i \;\gtrsim\; A \quad(\text{所有光源覆盖像素之和} \gtrsim \text{屏幕面积})$$

这个不等式解释了你稿子里那几条经验规则的**真正原因**：

- **光源少 / Light Volume 小** → $\sum P_i \ll A$ → stencil 带宽更少 → 赢。而且若 G-Buffer 能留在 L2，N 次重读几乎免费，**反转点会被推得很高**（这就是为什么 PC/主机上 stencil deferred 在几十盏灯内都不算慢——反转点是 L2 大小决定的，不是"灯数"决定的）。
- **大量重叠大光源** → $\sum P_i \gg A$ → 每像素 G-Buffer 被重读 N 次 + 输出被 RMW N 次 → 带宽爆炸 → cluster 赢。

### 五个真正会让优势反转的条件（建议写进文章）

| # | 条件 | 机制 | 谁赢 |
|---|---|---|---|
| 1 | **光源极小且很多**（如 500 个覆盖 200px 的灯） | $\sum P_i$ 仍远小于 $A$；cluster 却要为全屏 cell 建表、并为每个 cell 存索引 | **stencil 在像素工作上完胜**；它输只输在 draw 提交 → 若能把小灯合批/indirect，stencil 反而更强 |
| 2 | **G-Buffer 能驻留 L2 / TBDR tile memory** | stencil 的 N 次重读不再是 DRAM 带宽 | **stencil 大幅回血**；Vulkan/Metal 上把 N 个光体积塞进 **同一 subpass**（`loadOp=clear`、`storeOp=store`）+ 用 **input attachment / framebuffer fetch** 读 G-Buffer，带宽劣势几乎归零 → 反转点被推到很高 |
| 3 | **光源几乎不重叠** | stencil 无 overdraw 可付；cluster 仍付全网格构建 | **stencil** |
| 4 | **需要帧时间可预测性**（固定帧率/低端机） | stencil 成本 ≈ N×覆盖，可预测；cluster 成本依赖列表长度，有尾部抖动 | **stencil（不是更快，是更稳）** |
| 5 | **接近"cliff"时** | FPTL 有 31 灯/tile 硬截断（超了**丢光**而不是变慢）；cluster 有列表长度上限 | **不是性能反转，是正确性反转**——这比性能反转更危险，也最值得在文章里点出来 |

反过来，cluster 不可替代的三种情况：$\sum P_i \gg A$（重叠）、需要**几何无关**访问（透明/体积雾/RT）、需要**全局视野**做预算裁剪与特化派发。

### 最后补一条"并存账"的现代变化

Hybrid 成立的前提是：**opaque 用 Tile 的收益 > 多建一套表的成本**。但一旦 cluster 表因为透明/体积雾/RT 已经"必须存在"，这笔账要重算——**边际成本只剩 ALU 差异，而 ALU 现在最便宜**。这正好解释了为什么新一代管线（URP `Deferred+`）倾向统一到 cluster，而 HDRP 保留双轨：它赌的是 FPTL 的 **29 个变体特化**省下的 ALU/寄存器，在多材质写实场景里大于第二套表的成本。

> 你可以用这一句收尾：**"Tile 与 Cluster 之争，表面是空间划分之争，实质是『材质特化由谁承担』之争——forward 交给 draw call，deferred 只能交给屏幕空间聚合，而 cluster 天生没有这个维度。"**
