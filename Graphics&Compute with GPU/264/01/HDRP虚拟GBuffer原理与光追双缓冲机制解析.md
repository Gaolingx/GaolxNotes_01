# HDRP虚拟GBuffer原理与光追双缓冲机制解析

## 🧑‍💻 User

0b366ecd-71ac-467f-b84c-f318bd4b6317--2056dea9-96f2-416e-9b14-d4ab59617af6.png 1932aa10-f9e7-46ba-8377-bc1e36fa3428--b8e95eb5-c500-4504-9c96-56e642c3c9d8.png a6460d5a-760f-407a-bbbd-d7f3f41616b3--2652952b-f058-4a9a-bd74-6f2b3e63923f.png c29bea60-a68f-4771-9a2a-db54fa5db17b--62f4884e-9d9f-4681-bad0-d34da925223e.png 能否讲解hdrp中的虚拟gbuffer有什么用，为什么raytracing用它，为什么ssgi/ssr要跑两个独立的raytracing gbuffer，独立维护一套材质不麻烦吗

![0b366ecd-71ac-467f-b84c-f318bd4b6317--2056dea9-96f2-416e-9b14-d4ab59617af6.png](assets/img-ec09f1e4-586c-4d7f-a1c7-9f9e79142012.png)

![1932aa10-f9e7-46ba-8377-bc1e36fa3428--b8e95eb5-c500-4504-9c96-56e642c3c9d8.png](assets/img-3e80c655-7870-4d54-922c-9bf923f7575c.png)

![a6460d5a-760f-407a-bbbd-d7f3f41616b3--2652952b-f058-4a9a-bd74-6f2b3e63923f.png](assets/img-86ab8329-c76f-4dbb-95c7-6ad37f29691b.png)

![c29bea60-a68f-4771-9a2a-db54fa5db17b--62f4884e-9d9f-4681-bad0-d34da925223e.png](assets/img-5157d18e-090d-4d7d-9027-4cb31c1fe994.png)

---
## 😀 默认助手 (7)

## 先把你这帧的 RT 路径摊开看

你贴的 Nsight GPU Trace 里，HDRP 这一帧的 raytracing 部分大概是这样组织的（耗时取自左上角的树）：

```
GBuffer (raster)                                  0.42ms
AO (Horizon/GTAO)                                 0.10ms
ShadowMaps
RaytracingReflection
  RaytracingReflectionDirectionGeneration         0.09ms   ← 只生成射线方向
  RaytracingDeferredLighting
    RT RayMarch GBuffer                           0.34ms   ← 反射用的虚拟 GBuffer
  RaytracingReflectionFilter (temporal/bilateral) 0.26ms
RaytracingIndirectDiffuse (RTGI)
  RaytracingIndirectDiffuseDirectionGeneration    0.08ms   ← 只生成射线方向
  RaytracingDeferredLighting
    RT RayMarch GBuffer                           1.51ms   ← GI 用的虚拟 GBuffer
      RT Ray Binding                              0.04ms
      RT GI Buffer RayGen                         0.88ms
      RT Deferred Shading                         0.25ms
  TemporalFilter / DiffuseFilter ×2 / Upscale     ~0.5ms
ScreenSpaceShadows
  RaytracingDirectionalLightShadow                1.19ms   ← 注意：这里没有虚拟 GBuffer
Deferred Lighting → Forward → Post
```

这正好就是你问的三件事的实例：**两份虚拟 GBuffer（反射一份、GI 一份），而且不是所有 RT 效果都有虚拟 GBuffer**。

---

## 1. 虚拟 GBuffer 是什么

普通 GBuffer（光栅 GBuffer）保存的是**相机可见面**的表面描述：albedo、normal（八面体编码）、roughness/metallic/specular、emissive + diffusion profile、motion vector，depth 另存一张。它对延迟光照、SSR、SSGI 都足够，因为这些算法的“命中点”一定在屏幕上。

**虚拟 GBuffer（RT GBuffer / Ray-spaced GBuffer）** 是同一套编码，但语义换了：

| | 光栅 GBuffer | 虚拟 GBuffer |
|---|---|---|
| 索引方式 | 屏幕像素 $(x,y)$ | 射线 / 像素的 ray 槽位 |
| 数据来源 | 光栅化相机可见面 | BVH 求交到的**任意命中面** |
| 命中点位置 | 一定在屏幕内 | 可能在屏外、背面、远处、被遮挡处 |
| 分辨率 | 全分辨率 | 由效果决定（GI 通常 1/2 甚至更低） |
| 生命周期 | 整个 defer/forward 阶段 | 只在该 RT 效果内部存活，可被 RenderGraph alias |
| 内容 | 表面材质描述 | 同编码的表面描述 **＋** hit distance / validity / 材质 flag / miss 标记 |

它之所以叫“虚拟”，是因为它**不对应屏幕上的几何**：closest-hit / ray-gen 在 BVH 里求交，把命中点“假装成相机可见面”按 GBuffer 的格式打包写出，后面的 `RT Deferred Shading` 再按正常 GBuffer 的方式解码、打光。

关键结构是 **trace → 打包 → shade → denoise → upsample → composite**，虚拟 GBuffer 就是 trace 和 shade 之间的衔接点。

---

## 2. 为什么 raytracing 需要它

### 2.1 屏幕 GBuffer 物理上不够用
RT 的命中点往往根本不在屏幕空间里（屏外反射、被遮挡面、二次弹射）。屏幕上那个 GBuffer 里没有它的数据，也没有办法在着色时去查询——只能由 BVH 命中时重新求值材质。这就是“必须能对任意命中点求值材质”的根本原因。

对比一下：**屏幕空间 SSR 可以不用虚拟 GBuffer**，因为它的命中点就是屏幕上的某个像素，直接读那张屏幕 GBuffer + scene color 即可。而 RT 反射的命中点可能全在屏外，必须自己造一份。

### 2.2 光照和材质求值必须解耦
HDRP 的光照是重型系统：light loop、面光源 LTC 积分、decal、reflection probe、light layers、阴影采样、diffusion profile / SSS、各种 Lit/Hair/Fabric 变体……而且 HDRP 的光照依赖**按屏幕 tile/cluster 组织的 light list**（截图里 GBuffer 下面的 `BuildLightList` 0.06ms）。ray-gen/closest-hit 里既没有屏幕 tile，也没有那套数据；命中点可能在屏外，只能改用另一套按世界位置组织的 light cluster（你截图里 Compute Queue 上那个很大的 `Build Light List` 很可能是它）。

所以 HDRP 的选择是：**closest-hit 只做“材质求值 + 自发光 + 打包”，真正打光放在后面的 compute 里复用主光路的 BRDF / light loop / 阴影代码**。好处：

- 视觉一致：GI 命中点的光照和屏幕上的 deferred lighting 是同一份代码，不会出现“GI 里亮度和直接光不匹配”。
- 寄存器压力：closest-hit 里塞完整 light loop 会让 occupancy 崩溃、wave 严重分化。
- 可复用：面光源、阴影、AO、decal 全部免费继承，不用在 RT pass 里重写一遍。

### 2.3 降噪和分辨率要求“信号可分离”
RTGI 要存的是入射辐照度，不是最终颜色：

$$L_{ind}(x)=\frac{1}{\pi}\int_{\Omega} L_i(x,\omega_i)\,(n\cdot\omega_i)\,d\omega_i$$

$$L_{diff}(x)=\rho_d(x)\cdot L_{ind}(x)$$

albedo 是高频信号，不能进 temporal accumulation / bilateral filter，否则会把纹理糊掉或产生 ghosting。所以流水线必须是：
虚拟 GBuffer 提供 normal/albedo（喂给 denoiser 做 edge-stopping）→ 光照结果单独存成 irradiance buffer → 低分辨率下累积/滤波 → upsample → 直到 Deferred Lighting 才乘 albedo。

如果直接在 closest-hit 里算出最终颜色，这个“材质 / 光照分离”就没了，降噪质量直接崩。

### 2.4 分辨率、预算、多后端复用
虚拟 GBuffer 让 GI 可以在 1/2 分辨率下 trace + shade + denoise；也可以把 `DirectionGeneration` 独立抽出来，让 screen-space march 和 BVH trace 共用同一套方向生成、过滤、合成代码（截图里的 `RaytracingReflectionDirectionGeneration` / `RaytracingIndirectDiffuseDirectionGeneration` 就是在做这件事）。甚至可以让“SSR 命中”和“RT 命中”的结果填进同一张 buffer，因为 buffer 只是结果存放点，不关心这条 ray 是谁追的。

---

## 3. 为什么 SSGI / SSR 各跑一份独立的虚拟 GBuffer

因为这两件事**除了“都要打光”以外，没有一处是一样的**：

| 维度 | RTGI | RTRR（反射） |
|---|---|---|
| 射线分布 | cosine-weighted 半球采样 | GGX 镜面 lobe，锥角由 roughness 决定 |
| 命中点着色目标 | 入射漫反射辐照度 $L_i$ | 按 roughness 预积分的镜面 radiance |
| 命中点需要的数据 | pos / normal / albedo / emissive | 同上 ＋ roughness 驱动 mip/cone 选择 ＋ hit distance |
| 时间累积 | temporal + diffuse bilateral + upsample | temporal + bilateral，粗糙度相关的 reject 阈值不同 |
| 分辨率 / 更新频率 | 常 1/2，可隔帧更新 | 常更高，要保留锐度 |
| 生命周期 | 只活在自己的块里 | 只活在自己的块里（截图里反射块在前，GI 块在后） |
| 开关 / 画质档 | 独立 Volume 开关与预算 | 独立 Volume 开关与预算 |

工程上还有几个具体理由：

1. **RenderGraph 内存 alias**：两份 buffer 各自只有几百 KB～几 MB，但生命周期不同，可以 alias 复用同一块显存；如果合并成一份，就必须强制延长生命周期、加 barrier、还要处理“GI 覆盖了反射数据”的依赖。
2. **独立降噪/历史**：两路的 temporal history、reject 阈值、bilateral kernel 都不同，历史 buffer 本来就必须是两份；虚拟 GBuffer 作为它们的输入，分开写会更自然。
3. **粗糙度语义不同**：反射的 hit lighting 需要按 roughness 选 mip/cone 做预滤波，GI 完全不需要；硬塞进同一份会导致反射拿不到 roughness 或 GI 被迫多存无用通道。
4. **可以独立开关**：只开反射不开 GI（或反过来）时，另一份 buffer 根本不分配、不 trace，不存在“白算一半”的问题。

但要注意：**它不是两套格式/两套材质**。两者用的是同一套 `EncodeIntoGBuffer` / `DecodeFromGBuffer` 编码（albedo / normal / specular / emissive / diffusion profile），只是 `SurfaceData` 里关注哪些字段、以什么分辨率写、后面接什么 denoiser 不同。

---

## 4. “独立维护一套材质不麻烦吗？”

直说：HDRP **并没有**为 RT 维护一套独立材质系统。麻烦被控制在“变体 + 编码对齐”这两点上，而不是“重写一遍 BRDF 和光照”。

### 共享的部分
所有光照材质最终都归一化成 `SurfaceData` + `BuiltinData`，由每个材质的 `GetSurfaceAndBuiltinData(...)` 产出。光栅路径和 RT 路径调的是**同一个函数**：

```hlsl
// closest-hit / ray-gen：只做材质求值 + 打包
SurfaceData surface;  BuiltinData builtin;
GetSurfaceAndBuiltinData(posWS, normalWS, tangentWS, uv, ..., surface, builtin);
EncodeIntoGBuffer(surface, builtin, gbuffer0, gbuffer1, gbuffer2, gbuffer3, depth);
// 额外写 hitDistance / validity 等 flag

// 后面的 RT Deferred Shading（compute）：完全复用主光路
DecodeFromGBuffer(...);
LightLoop(..., surface, builtin, shadowContext, ..., outRadiance);
```

所以“多出来的”其实只是一层很薄的 **材质 → GBuffer 打包壳**，材质库本身还是 HDRP/Lit、ShaderGraph、Hair 等那一套，光照代码也仍然只有一份。这也是为什么 GI 命中点的着色和屏幕上的 deferred lighting 能保持一致。

### 真正需要付出的代价（也是 HDRP 用户实际会遇到的）
- **变体爆炸**：每个可被光线追踪的材质都需要一份 RT 用的 closest-hit / prepass 变体（ShaderGraph 自动生成，但编译时间和包体都会增加）。
- **材质能力矩阵**：能光栅化不代表能正确 RT——alpha clip 需要 any-hit、双面材质、parallax/位移、细分、屏幕空间偏移、半透明材质都要降级或特殊处理；这比“多写一份 GBuffer”麻烦得多。
- **编码同步**：虚拟 GBuffer 的打包必须和主 GBuffer 的布局保持严格一致，靠统一的宏/结构体保证，改布局时要两边一起动。
- **带宽/延迟**：写一份 + 读一份 GBuffer 是多出来的 VRAM 流量（截图里那些 L2 miss / VRAM limit 提示一般就跟这个有关）。

### 作为对照的其他方案
- **inline shading**：在 closest-hit 里直接算光照，省掉 GBuffer 读写，但 light loop 需要的 cluster 数据和寄存器压力、降噪分离全都要自己解决，维护成本更高。
- **surface cache**（UE Lumen 那类）：世界空间、跨帧复用，但要额外做参数化和缓存管理，HDRP 走的是“每帧视图相关”的轻量路线。
- **根本不需要虚拟 GBuffer 的效果**：`RaytracingDirectionalLightShadow` / RT AO 只输出 visibility / shadow mask，然后在 Deferred Lighting 结合屏幕 GBuffer 使用——它不需要“命中点材质”，所以不写虚拟 GBuffer。你截图里它 1.19ms 却没有 RT GBuffer，就是这个原因。
- **RT 反射的 `Reflection Probes` vs `Hit Lighting` 模式**：probe 模式在命中点只采样反射探针、不做 deferred shading，直接跳过命中点光照；hit lighting 模式才需要虚拟 GBuffer。这就是 HDRP 为这笔成本留的退路。

---

<details>
<summary>从这帧 profiler 能直接读出的结论（可展开）</summary>

- 虚拟 GBuffer 这条路的**大头是 trace 本身**：GI 的 `RT RayMarch GBuffer` 1.51ms（13.9%），其中 `RT GI Buffer RayGen` 0.88ms，而真正的光照 `RT Deferred Shading` 只有 0.25ms。
- 也就是说，“拆出一份虚拟 GBuffer + 复用 deferred lighting”的**额外延迟/带宽成本远小于 trace 成本**，换来的是光照代码复用和视觉一致性，性价比是合理的。
- 反射那路只要 0.34ms，比 GI 便宜很多，因为反射的射线距离短、命中简单，而且可能需要 shade 的像素少/分辨率不同。
- `RaytracingDirectionalLightShadow` 1.19ms 里主要是 `Directional RT Shadow Trace`（0.94ms）+ temporal filter，它没有虚拟 GBuffer，只出 shadow mask。
- 如果我要压这帧，优先动 GI 的 ray count / 分辨率 / 是否 1 bounce，而不是去优化 `RT Deferred Shading`；另外 compute queue 上那个 8ms 级的 `Build Light List` 如果不是别的系统，就值得单独看一眼——RT 用的 3D light cluster 构建经常会成为隐性大项。

</details>

---

## 一句话总结

虚拟 GBuffer 的本质是**给“BVH 里的任意命中点”临时造一份和屏幕 GBuffer 同格式的表面描述**，让 RT 的“求交”和“打光”解耦，从而复用整条 deferred lighting / BRDF / denoiser 流水线；SSGI 和 SSR 各一份是因为两者的射线语义、分辨率、降噪和生命周期完全不同，但它们是**同一格式的两个实例**，不是两套材质系统——真正的维护成本在 shader 变体和“可光线追踪的材质约束”上，而不是在 BRDF/光照上。

如果需要，我可以接着把 `DirectionGeneration` 的蓝噪声/帧号采样、以及 RTGI 的 temporal reprojection 怎么用 hit distance 做 reject 展开讲一下。

---
## 🧑‍💻 User

这玩意为什么不用inline rayquery+bindless做，这样就能摆脱sbt和巨大的gbuffer pass了

---
## 😀 默认助手 (7)

## 先把问题拆成两件事

你说的 `inline ray query + bindless` 实际上同时想替换两类东西，但这两类东西能否被替换，答案完全不同：

| 你想替换的 | 真正的原因是 | inline RayQuery 能解决吗 |
|---|---|---|
| SBT / closest-hit / hit-group 变体 | 命中点着色由哪部分代码执行（按材质编译的 shader 和统一的大 shader 之争） | ✅ 能，且收益明确 |
| 虚拟 GBuffer pass | **延迟光照架构**（trace 与 shade 分离、降噪、复用 light loop） | ❌ 不能自动解决，需要靠“把光照 inline 进 trace”才能消除，而那是另一笔账 |

所以“上 inline RayQuery 就能摆脱 SBT”成立；“顺便把那遍 GBuffer 也省掉”不成立——除非你愿意放弃 HDRP 现在这套“命中点用完整材质 + 完整光照”的一致性目标。

---

## 1. 为什么 HDRP 现在用 SBT（不只是历史包袱）

**材质以 ShaderLab pass 的形式存在，而 closest-hit 正好就是这个材质的一个 pass。** 这一步对 Unity 的 shader 系统收益极大：

- Lit、Hair、Fabric、ShaderGraph 的 anisotropy、SSS、transmission、decal、tessellation、alpha clip 等**编译期 keyword**，全部原样复用；每个材质用自己的变体集编译出一个精简的 closest-hit。
- 寄存器分配按材质最优，命中不同材质时由硬件做 shader switch，不需要让所有 wave 都承担“最坏情况”。
- 与 raster pass 共用 `GetSurfaceAndBuiltinData()` 那份代码，**画质与光栅路径一致**。

反过来，inline ray query 想在有命中的 shader 里着色任意材质，面临 HLSL 没有虚函数的问题：不能“调用某个材质函数”，只能把所有材质的着色代码 inline 进一个 compute shader，再用一个按 material type 的大 switch + 动态分支选择。代价包括：

- 寄存器压力按最坏情况分配（RayQuery 对象本身还要占若干寄存器），occupancy 会下降；
- 同一个 wave 内命中不同材质会分化，各材质的寄存器需求差异被强行拉平；
- 编译时间和 icache 会大幅增加（尤其 HDRP 这种 uber shader 体系）；
- 或者你只能接受“简化材质”（材质缓存、查表 BRDF），那就失去了“RT 结果 = 光栅结果”的卖点。

**顺便看你的实际数据：** `RT Ray Binding` 只花 **0.04ms**（1.51ms 里的 0.4%）。SBT 的绑定和更新在这个 frame 里几乎可以忽略。真正的大头是 `RT GI Buffer RayGen` 0.88ms——那是**遍历 BVH + 材质求值 + 打包**的成本，inline 也一样要付。所以“摆脱 SBT”在你这帧能省下的上限是零点几毫秒，不是 1.5ms。

---

## 2. inline RayQuery 真正的收益和代价

**收益（真实存在）**

- 不需要 SBT、hit group 和状态对象，也少一套 RT shader 变体和对应的编译；
- 遍历可控：可以直接用 `Proceed` 循环做 alpha test，也能自行跳过透明、多命中或 early-out 首击遮挡（阴影这类短射线便宜很多）；
- 对**短射线 + 简单着色**（RT shadow、AO、低复杂度 GI）通常更快：无 shader switch，寄存器少，首击即停；
- 能天然接入 compute 管线，省掉“ray-gen dispatch + 材质 shader 切换”这一层抽象。

**代价（为什么不是免费的）**

- **inline 拿不到顶点属性**：只有 instanceID、geometryIndex、primitiveIndex、barycentrics；UV、normal、tangent、顶点色必须自己从 bindless 顶点缓冲里取，材质参数和纹理也要通过 bindless 或全局表按索引取。**所以 bindless 是前提条件，并非加分项。**
- 在 Unity 的生态里，这个前提条件恰好最难满足：SRP Batcher 是按材质 CB 绑定的模型，HDRP 的光栅路径依赖它；要改成“per-instance 表 → material index → 参数 + 纹理描述符 + 顶点描述符”的 GPU-driven 模型，等于要给 RT 单独建一套绑定体系（Unity 6 的 GPU Resident Drawer / BRG 才刚开始铺这条铁路基）。
- 想把**完整光照**也 inline 进去的话，light loop、light cluster、面光源 LTC、阴影采样全要出现在同一个 shader 里，寄存器压力会进一步恶化；而且你没法再“trace 半分辨率、shade 半分辨率、滤波、upsample”这样自由地拆开，因为光照和射线已经绑死了（除非你还是写一份 surface buffer，那就绕回虚拟 GBuffer 了）。
- 平台和驱动支持：inline ray query 需要 SM 6.5 / DXR 1.1 tier 1.1（Vulkan 是 `VK_KHR_ray_query`，Metal 是 intersection query），Unity 对 `RayQuery` 的支持比 `RaytracingShader` 晚得多，HDRP 要跨平台一套代码，短期内 SBT 这条路是“最熟的”。

---

## 3. 就算上了 inline RayQuery，虚拟 GBuffer 该留还得留

注意 HDRP 的虚拟 GBuffer 存在的原因跟 SBT **无关**，它是延迟光照架构的产物：

1. **光照复用**：命中点的光照要和屏幕上的 deferred lighting 走同一份代码、同一个 light cluster（你截图 compute queue 那个 `Build Light List` 就是给任意世界位置查光用的）。把这段代码搬进 trace shader 里不是不行，只是会承担前面说的寄存器代价。
2. **信号分离**：GI 存的是入射辐照度（不含接收端 albedo），才能做 temporal accumulation 和 bilateral 而不灼伤纹理；这要求“材质数据”和“光照结果”分阶段存在。
3. **后端可替换**：屏幕空间 SSR 和 RT 反射共用 direction buffer 和后续 filter 框架；buffer 是结果存放处，它不关心这条 ray 是 screen-space march 来的还是 BVH trace 来的。
4. **多分辨率与预算**：GI 半分辨率、反射更高、各自历史独立——要先有 surface buffer，才有“在哪个分辨率上 shade”的自由度。

顺便修正我上一轮的一个说法：**降噪用的主要是接收端（相机 GBuffer）的 normal/depth**；虚拟 GBuffer 里的 albedo/normal 主要服务于**命中点着色**（算出射 radiance：$\frac{1}{\pi}\rho_{hit}L_{direct}(hit)+\text{emissive}$），加上 hit distance / validity 给 temporal reject 用。

所以正确的“inline 化”中间形态是：

```
inline RayQuery 遍历  →  写 surface buffer（虚拟 GBuffer）  →  deferred shade
```

SBT 没了，但“GBuffer pass”还在。要连它一起消掉，才需要**完整 inline shading**，代价是上一节说的那些。而且从你的截图看，真要省的是带宽和 0.25ms 的 `RT Deferred Shading`，而 trace 本身（0.88ms ray gen）是谁都省不掉的。

---

<details>
<summary>业界对照 & HDRP 的实际走向（可展开）</summary>

**UE5 的做法正好是两种路线的分水岭：**

- Lumen HWRT 走的就是 **inline ray query（不用 SBT）**，但命中点要么查 surface cache，要么在 hit lighting 模式下跑一个受限的“material shader”（大 switch + 有限材质支持），而且 hit lighting 一直是可选的高成本档位。
- 需要“任意材质 + 完整光照”的地方，UE 仍然保留 SBT 式的全材质 closest-hit 路径（Global Tracing / 传统 RT 反射）。

**HDRP / Unity 的方向：**

- Unity 6.x 在推 GPU Resident Drawer / BRG / GPU-driven 绑定，这本质上是给 inline + bindless 补基建；inline ray tracing 更可能先落在 **RT shadow / AO / 低复杂度效果**上（短射线、简单着色，收益最直接）。
- RTGI 和 hit-lighting 反射因为要完整材质、完整光照和独立降噪，短期内大概率继续保留“surface buffer + deferred shade”的结构。
- 另外一个现实约束：HDRP 的 RT 已经是“全局数组 + 间接索引”取材质（Unity 的 SBT 不支持逐 hit 绑资源），所以 bindless 这块它其实不完全陌生；卡点主要在**材质着色代码能否 inline**，以及变体/编译管线。

**什么时候 SBT 会被 inline 真正干掉：**

- 阴影、AO、透明阴影、半透明命中：inline 明显占优（首击即停、alpha test 自己控循环）。
- 反射、GI 的 hit lighting：取决于你愿不愿意接受“简化材质”。如果要求与光栅像素级一致，per-material 的 SBT 编译仍然是实现成本最低的路。

</details>

---

## 结论

- **你的直觉方向是对的**——inline RayQuery 正在吃掉 SBT 的适用范围，但它吃掉的是“命中处理的分发机制”，不是“surface buffer → deferred shade 的架构”。
- HDRP 现在选 SBT 的核心理由是：**材质变体/关键字系统可以直接复用、寄存器按材质最优、与光栅画质一致、跨平台抽象成熟**；而在你这帧里 SBT 开销只有 0.04ms，优化优先级很低。
- 真正值得盯的是：`RT GI Buffer RayGen`（0.88ms，遍历 + 材质打包）、`RT RayMarch GBuffer` 整体 1.51ms、以及 compute queue 那个 8.18ms 的 `Build Light List`（如果那是 RT 用的 light cluster）——这些才是这个架构的成本主体，换 inline 也消不掉。
- 如果要压成本，正确的短期做法不是“换 inline”，而是：降低 GI 分辨率/射线数、用 reflection probe 模式替代 hit lighting、关掉不需要的 RT 效果、用廉价阴影替代 RT 阴影；而不是去优化 0.25ms 的 `RT Deferred Shading` 或 0.04ms 的 SBT binding。

---
## 🧑‍💻 User

当前这个warp occupancy看上去不高是正常的吗，黄色部分光追的那些pass只占了一点点

---
## 😀 默认助手 (7)

## 简要回答

这属于正常现象，而且你截图里其实已经给出了更具体的原因：`RT RayMarch GBuffer` 和 `RT GI Buffer RayGen` 的 **Top Issue #1 就是 `VRAM Limit`，Top Issue #2 是 `L2 Miss`**。也就是说，这段的主要瓶颈是 BVH 遍历加随机访存带来的 **memory/latency bound（内存/延迟受限）**，并非 issue bound（发射受限）或 occupancy bound（占用率受限）。低 occupancy 在这种 pass 里很常见，但它确实让这份内存延迟更难被隐藏。

---

## 为什么 RT 段的 SM Warp Occupancy 天然低

1. **寄存器**：HDRP 的 ray-gen 和 closest-hit 要完成完整材质求值（取 UV、法线、切线，采样纹理，做 alpha test，执行 keyword 分支），再加上 payload 和 SBT/RT 状态，寄存器用量一高，每个 SM 能驻留的 warp 数就少。
2. **SBT hit-group 切换**：命中不同材质要切换 shader，硬件需要保存和恢复 warp 状态，而且占用按各 hit shader 的寄存器需求来算；warp 在等待 hit 结果期间不算活跃。
3. **遍历延迟**：BVH 遍历是一条长依赖链，且伴随随机访存（对应 L2 Miss），warp 大量时间停在 `Long Scoreboard` 上；RT core 单次能推进的 ray 有限，正在执行的 warp 数上不去。
4. **小网格 + 短时长**：GI 是半分辨率、只有 1.51ms，反射只有 0.34ms；时间线上有 ramp-up/drain，pass 之间还有 barrier，这些都会把区间平均值拉低。
5. **队列争用**：compute queue 上这个 8.18ms 的 `Build Light List` 和 graphics queue 并行，会抢 SM 和带宽；面板里 `GPU Idle [19.1%]` 也说明帧内有不少没有任务可发射的空窗。
6. **统计范围问题**：`RT RayMarch GBuffer`（1.51ms）这个父标记里包含 `RT Ray Binding`、`RT GI Buffer RayGen`（0.88ms）、`RT Deferred Shading`（0.25ms）等子项，其中还有 `RenderGraphClear` 这类几乎不干活的空转项。对父范围取平均，必然比单独看 ray-gen 的那 0.88ms 低。

---

## 但“低 occupancy”本身不是结论

判断方法如下，需要看这几个指标的组合，而不是看柱子的绝对高度：

| 指标 | 怎么读 |
|---|---|
| `Eligible Warps Per Scheduler` | ≥ 1 说明调度器有可发射的 warp，低 occupancy 并不代表慢 |
| `Issued Warp / Issue Slot Utilization` | 高，说明没被 occupancy 卡住 |
| `RT Core Rays Cast` 的斜率 | RT 段内 rays/ms 上不去，且 Long Scoreboard 高，才是真的延迟没被隐藏 |
| Stall 分布 | `Long Scoreboard` 为主，说明是 memory latency bound；`Not Selected` 为主，说明 warp 其实够多；`Barrier`，说明同步问题 |
| `Achieved` 与 `Theoretical Occupancy` | achieved ≈ theoretical 且都低，说明是寄存器限制（HDRP RT shader 的常态）；achieved ≪ theoretical，说明是 tail/依赖/带宽问题 |
| `Waves Per SM` | RT 这类短 pass 可能只有 1–2 wave，tail 效应会把平均值拉崩 |

换句话说，occupancy 是**症状**，真正该问的是：这段里 RT core 和 L1TEX 有没有被喂饱？如果没有，是寄存器限制还是延迟限制？

---

<details>
<summary>这帧具体建议怎么框选和读数（可展开）</summary>

1. **不要框父标记**，直接框 `RT GI Buffer RayGen`（0.88ms）和 `RT Deferred Shading`（0.25ms）两段分别看：
   - ray gen 段应明显低（寄存器多，且延迟受限）；
   - `RT Deferred Shading` 是纯 compute，occupancy 应显著更高。如果两者一样低，说明被别的因素（队列争用、带宽、同步）压住了，不是 ray tracing 本身的问题。
2. **打开底部的 Per Shader Warp Occupancy**（那行写了 164 shaders），点开 ray gen 那个 `main: 0x...`，看它自己的 theoretical 和 achieved，以及 registers per thread 和 block limit。
3. **对照 `RT CORE Rays Cast`**：RT 段的曲线斜率是否接近硬件上限；如果 RT core 没吃满，同时 Long Scoreboard 高，就是典型的“warp 不够、延迟没藏住”。
4. **对照 `L2 Miss` 和 `VRAM bandwidth`**：Top Issue 已经是 `VRAM Limit`，那么优化方向应是减少随机访存（降低分辨率或射线数、减少每命中点的纹理采样、提升 ray coherence 或合并实例），而不是强行提高 occupancy。
5. **看 `Build Light List`（8.18ms，compute queue）**：它如果与 RT 段并行，会分走 SM，让 RT 段的 occupancy 看起来更低，同时它自己很可能才是这条时间线上真正吃满的部分，值得单独框出来看。

</details>

---

## 如果确认是延迟没藏住，可行手段

- **降低 RT shader 寄存器**：精简 hit 路径，确保光照不塞进 trace（HDRP 已经用 deferred shading 拆开了，但要检查 ray-gen 里有没有多余的 shadow/probe 代码）。
- **SER（Shader Execution Reordering，Ada+）**：对 incoherent 的 ray 能显著改善 warp 内一致性，本质是硬件替你重排来换取更好的延迟隐藏，目前 HDRP 默认不启用。
- **用 temporal 换单帧射线数**：降低 GI 分辨率、增加累积帧数、降低 bounce；反射改用 Reflection Probes 模式，省掉 hit lighting 的完整材质求值。
- **缩短 `Build Light List`**：它 8.18ms 的规模不像“顺手做的”，如果和 RT 并行，先看它是否真按帧需要重算，还是能降频或异步化。

---

## 结论

- 低是**正常**的：RT pass 寄存器用量大，受内存延迟限制，网格小且时长短，并且父标记里的空转子段拉低了平均值；Top Issue 也明确指向 `VRAM Limit` / `L2 Miss`，而不是 issue 槽位。
- 该看的不是 occupancy 的高度本身，而是 **eligible warps、issue slot、RT core 利用率、Long Scoreboard** 这四个指标的组合。
- 在你这帧里，RT 两段合计约 1.85ms，而 `ScreenSpaceShadows` 1.99ms、compute queue 的 `Build Light List` 8.18ms 更值得优先调查；occupancy 这一栏目前更像是“症状”而不是“病因”。

---
## 🧑‍💻 User

确实 你看后面那个光追阴影的pass它occupancy和rtcore raycast就好看很多（毕竟只跑可见性测试 寄存器和带宽压力确实小很多
另外你只看nsight好像利用率不怎么样，其实gpu功耗已经拉满了（5060ti 177/180w 比我跑ai训练都高

---
## 😀 默认助手 (7)

## 1. 光追阴影 pass 的 occupancy 明显更高，这是预期现象

两类光追 pass 的工作性质完全不同：

| | 阴影（`Directional RT Shadow Trace`） | GI/反射（`RT RayMarch GBuffer`） |
|---|---|---|
| 命中点做什么 | 只判断可见性：命中后立即返回遮挡标记 | 求值材质、取顶点数据、采样纹理、求值 BSDF、计算光照 |
| hit group 复杂度 | 极简：closest-hit 为空或只有一个 bool 返回值，any-hit 只在 alpha 裁切时触发 | 完整材质求值，再加上 SBT hit-group 切换和 payload |
| 寄存器数量 | 很少，十位数以内，因此 occupancy 可以升得很高 | 80–150+，occupancy 被寄存器数量直接限制住 |
| 内存访问模式 | 短距离遍历，几乎不访问材质和纹理，L2 压力小 | 长距离遍历，并伴随随机材质和纹理读取，导致大量 L2 miss |
| 性能瓶颈位置 | RT core、SM issue、any-hit | VRAM/L2 延迟（Top Issue 正是 `VRAM Limit` / `L2 Miss`） |

在截图里，阴影这一路的 Top Issue 也印证了瓶颈转移：它不再是 `VRAM Limit`，而变成了 `GPU Engine` / `RT Any Hit` 一类。**占用率更高，同时 RT core rays cast 也更理想**，说明这一段是“足够多的 warp 把 RT core 喂饱了”。

两个可以继续检查的点：

- **`RT Any Hit` 如果排在 Top Issue 里，就值得单独检查。** 光追阴影里 any-hit shader 几乎只在 alpha 裁切（植被、网格、铁丝网）时被调用；如果场景里这类材质多，any-hit 的调用频率可能比 traversal 还贵。这种 pass 恰好是最适合先更换为 inline ray query 的：首击 early-out，再手动做 alpha test，比 SBT any-hit 的开销更低，也不需要 SBT。
- 它还有三个 `Directional RT Shadow Clear Shadow/Velocity/Distance` 和后面的 `TemporalFilter`，说明它靠 **temporal 历史（distance buffer 做 reject）** 用单帧射线数换质量；它表现好，部分是“每像素一根短射线 + 历史累积”带来的。

粗略估算一下差距：全屏每像素一根阴影射线，0.94ms；GI 半分辨率再叠加命中点材质和光照，0.88ms。**折算成 rays/ms，阴影路约是 GI 路的 3–4 倍** —— 这正是“可见性测试架构”和“完整 hit shading 架构”的固有差距，不是 HDRP 写得不够好。

---

## 2. Nsight 利用率看着低、功耗却拉满，这两件事并不矛盾

关键在于：**Nsight 里的利用率是“按周期统计的槽位占用率”，它衡量的是时间占比，不是功率。**

- 功耗 = 电压 × 电流，取决于时钟、活动率和单元类型。在低 occupancy 的 RT 段里：
  - warp 大量时间停在 `Long Scoreboard` / `L2 Miss` 上，**SM issue slot 是空的**，因此 SM throughput 指标很低；
  - 但同一时刻 L1TEX → L2 → VRAM 的随机访问正在全速运行，RT core 正在逐节点遍历 BVH，寄存器堆因为“每线程寄存器数很多”也在耗电；
  - 时钟仍被 DVFS 尽量 boost 着，所以整卡功率会到接近功耗上限。
- 你的 Top Issue 就是 `VRAM Limit` + `L2 Miss`，这是典型的 memory-bound 能耗特征：**算力利用不足，但访存子系统和时钟功耗占满了。**
- 硬件层面：5060 Ti 是 180W TDP、448 GB/s GDDR7，177/180W 就是 **98% 贴功耗上限**，显存子系统本身就占板卡功耗相当大一块；这种小 TDP 卡在重负载下很容易到功耗上限。
- 还有一点不要忘记：**compute queue 上那个 8.18ms 的 `Build Light List` 是和 graphics queue 并行的**。两条队列同时把不同单元灌满，整卡功耗自然到上限；分析面板里 `GPU Idle 19.1%` 只是说明有 dispatch 空窗，并不代表功耗会下降（DVFS 有迟滞，而且空窗期间另一条队列可能正准备接上）。
- 跟 AI 训练比：训练 kernel 通常只让**一种**单元紧张（FMA/Tensor 或显存带宽其中一个），而这个帧同时占满 RT core、L1TEX、DRAM 和 SM 的功耗预算，功耗密度确实可能更高。另外，nvidia-smi 的 “GPU-Util” 只是“有 kernel 在跑”的占空比，几乎总是 100%，不能作为效率指标。

**结论是：你的瓶颈在功耗上限，不在 occupancy。** 在 180W 上限下，帧时间由“每帧焦耳”决定：

$$t_{\text{frame}} \approx \frac{E_{\text{frame}}}{P_{\text{cap}}}$$

你每省掉一焦耳的无效访存，帧时间就近似成比例下降；而且省电 → 时钟回升 → 还有一点超线性收益。这时把指标从“省多少 ms”换成“省多少 J/帧”更合理。

---

## 3. 接下来该验证什么

<details>
<summary>实验清单（可展开）</summary>

1. **确认是否真的 power throttle**：用 NVML 查看 `clocks_throttle_reasons` 是否含 `Power Cap`；用 `nvidia-smi dmon` 或 Nsight 记录帧内的 SM 时钟。如果时钟在 RT 段下降，就确定是功耗受限。做性能对比时**锁频测一次**（排除 DVFS 噪声），再解锁看真实结果。
2. **计量方式更换**：每次改动同时记录“帧时间 + 平均功率”，计算 $E_{\text{frame}}$。在功耗上限下，只看 ms 会漏掉真实收益。
3. **优先削减带宽，而不是削减指令**：
   - 虚拟 GBuffer 的精度和 RT 数量（half、quarter，以及减少通道）；
   - RTGI 的分辨率、射线数、bounce 数；
   - 材质采样数（命中点纹理读取，尤其是高分辨率纹理）。
4. **重点检查 `Build Light List`（8.18ms compute）**：如果它是 RT light cluster 构建，占用时间几乎覆盖整帧，最可能是“功耗消耗最大的一项”。看它能否降低频率（它是每帧重建还是可以跨帧）、减少光源数、或从并行改为错峰。
5. **光追阴影**：查 any-hit 是不是限制项（统计 alpha-test 实例比例）；可以试 inline ray query 或 opaque-only 阴影投射体；也可以试只对主光开 RT 阴影。
6. **反射**：hit lighting 改为 Reflection Probes 模式，可以直接省掉命中点材质求值那部分寄存器、带宽和功耗。
7. **一个反直觉实验**：功耗受限时，适当降低 occupancy 或限制线程数，有时反而因为功耗降低、时钟提高而实现净提速（小 TDP 卡上偶尔有效），可以测试一下边界。
8. **`GPU Idle 19.1%` 的来源**：检查是不是 pass 间 barrier、队列同步或 `Build Light List` 的依赖造成的空窗；这 19% 和功耗上限叠加，是帧时间浪费。

</details>

---

## 一句话总结

光追阴影的 occupancy 和 RT core 利用率正常，是因为它只判断可见性，寄存器和内存压力都小；而 GI/反射段属于 memory-latency bound，Top Issue 是 `VRAM Limit`/`L2 Miss`，occupancy 低只是症状。你看 Nsight 觉得“利用率低”，但 5060 Ti 已在 177/180W 功耗上限，功耗驱动于访存子系统和时钟，不取决于 issue slot —— 所以真正该优化的是**每帧焦耳**（先削减 `Build Light List` 和随机访存的能耗），而不是占用率。
