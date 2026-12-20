# 光追GI组合与HWRT依赖

## 🧑‍💻 User

restir gi+sharc+nrd是什么gi方案，依赖hwrt吗

---
## 😀 默认助手 (7)

## 一句话定位

**这不是某个引擎里的“单一 GI 方案”，而是一套“低光线预算的实时路径追踪”技术栈组合：**

| 层 | 作用 | 依赖 HWRT（DXR / VK_KHR_ray_tracing + RT Core）？ |
|---|---|---|
| **ReSTIR GI** | 对**间接光样本**做时空蓄水池重采样（reservoir resampling），把有效采样数提升一个数量级 | **是**（必须能 trace ray，工程上即硬件光追） |
| **SHARC** | Spatiotemporal Hardware-Accelerated Raytracing Cache，缓存并跨帧和跨像素复用 secondary ray 结果（ray/path cache） | **是**（名字就是 “hardware-accelerated”，面向 RTX 级 GPU） |
| **NRD** | NVIDIA Real-time Denoisers（ReBLUR / RELAX / SIGMA …），时域降噪库 | **否**（纯 compute shader 后处理），但没有光追信号就没意义 |

所以整体属于 **“实时路径追踪（RTGI / path tracing）路线 = 少样本光追 + 时域复用 + 强力降噪”**，而不是 SSGI、光照探针、lightmap 那一类方案。**整条管线实际上是强依赖硬件光追的**，只有 NRD 单看才不依赖。

<details>
<summary><b>三层各自到底在解决什么问题（展开）</b></summary>

**1. ReSTIR GI（Ouyang et al. 2021）**
- 针对**单次间接弹射**：每像素打 1~2 条光线得到样本，再把“方向 + radiance + 权重”打包成 reservoir，在屏幕空间和时域上做 RIS 重采样。
- 核心收益：$N$ spp 的噪声水平，却只要 ~1 spp 的光线成本（$\text{有效样本数} \gg \text{实际光线数}$）。
- 代价：需要 G-buffer、历史帧、motion vector、reservoir 失效检测（disocclusion、光照突变如开关灯）、可见性/深度法线校验；时域复用带来 latency 与“画面融化”风险。

**2. SHARC（NVIDIA, Wyman 等）**
- 重点在**“路径复用”而非“样本复用”**：把已经 trace 出来的 ray hit 及其后续结果缓存起来，跨帧、跨像素复用，使**多次弹射 / 更长路径**也能塞进实时预算。
- 常被描述为 free-path-reuse 的 ray cache，显存与带宽是主要成本，且依赖 RT 硬件做缓存缺失时的求交。

**3. NRD**
- 纯 SM 后处理，输入是 radiance（常拆 diffuse / specular）+ **hit distance** + viewZ + 法线粗糙度 + motion vectors，做时域累积 + 空间滤波 + 反照率解调。
- 它要求输入噪声**零均值、无偏**，所以和 ReSTIR 这种无偏重采样天然搭配；对大 firefly、时空相关噪声敏感。

</details>

## 组合关系上的一个关键区别

ReSTIR GI 和 SHARC **不是必须一起用，而是两种可互补也可互替的“省光线”手段**：

- ReSTIR GI ≈ **首弹间接光的样本复用**（attention 在 reservoir 与 MIS 上）
- SHARC ≈ **多弹路径的缓存复用**（attention 在 cache 驻留、命中率、显存带宽上）
- 常见组合方式：SHARC 提供便宜的多弹结果，ReSTIR 在首弹做重采样，最后统一送 NRD 降噪。
- 相反路线：不做 ray cache，而是和 RTXDI（ReSTIR DI）、path tracing + NRD 搭配（类似《赛博朋克 2077》RT Overdrive 的做法）。

所以如果你在某个项目/文档里看到 “ReSTIR GI + SHARC + NRD”，它多半是**论文对比、NVIDIA demo 级管线，或某引擎自研 RTGI 的内部命名**，不是官方的标准方案名。

## 工程上要提前想清楚的坑

1. **平台门槛**：需要 DXR 1.1 或 Vulkan RT，非 RTX/RDNA2+ 硬件直接不可用；主机有 RT 但预算低，SHARC 这类 cache 的显存/带宽会很难受。
2. **降噪器顺序**：一般是 `光追/ReSTIR → NRD 降噪 → TAA/DLSS 超分`，反过来会破坏时域假设。
3. **时域稳定性**：reservoir 与 denoiser 都有历史，光照突变、相机快速移动、屏幕外信息缺失会导致拖影/能量损失，需要失效检测与 clamp。
4. **无偏 vs 好看**：ReSTIR + NRD 的无偏性会被 denoiser 的 clamp 破坏，实际是“视觉收敛”而非数值收敛。
5. **没有 HWRT 的退路**：SSGI、DDGI/辐照度探针、lightmap、RTAO（仍需 RT）——但这些和上述栈不是同一质量档位。

一句话总结：**它是“硬件光追 + 时空重采样/缓存 + AI 无关的快速降噪”组成的实时动态 GI 管线，ReSTIR GI 和 SHARC 硬依赖 HWRT，NRD 不依赖但也离不开光追输入。**

---
## 🧑‍💻 User

是否还依赖bindless、dispatchrayindirect、inlinerayquery？
很多老引擎不支持这些特性

---
## 😀 默认助手 (7)

## 先给结论表

| 特性 | ReSTIR GI | SHARC | NRD |
|---|---|---|---|
| **硬件光追能力本身** | 硬性依赖 | 硬性依赖 | 不需要 |
| **Inline RayQuery** | 最适合但不是硬依赖（DXR1.0 raygen 也能实现） | 同上 | 无关 |
| **Bindless / 描述符索引** | 算法无关，但“RT + 任意材质”实际会被迫采用 | 同上，且 SHARC 更明显（缓存命中后对光照进行 deferred shading） | 无关 |
| **DispatchRaysIndirect** | **纯优化项**，固定全屏 dispatch 完全可行 | 优化项（cache miss 时压缩再发射） | 无关 |

一句话：**这三者都不是算法的硬依赖，但它们当中“硬依赖”的只有一个真正不可替代的基础——DXR 1.1 或 VK ray query 这类“能在 compute 里打光线”的能力。** 老引擎真正的障碍通常不是 ReSTIR/SHARC/NRD，而是**后台的 RT 后端 + G-buffer 完备性**。

<details>
<summary><b>逐项拆解（含“有没有替代路径”）</b></summary>

### 1. Inline RayQuery：对老引擎其实是“方便之门”，不是障碍

ReSTIR 最耗时的操作不是追踪完整路径，而是**每复用一次样本就要做一次可见性校验（reconnection / GRIS 的重新连接 shift）**：从当前像素向缓存样本位置发射一条极短的 shadow-ray 式射线，判断是否可见。这类“查一次是否被遮挡”的射线：

- 用 `RayQuery` 写在 compute shader 里最自然：无 SBT、无 hit group、无 RTPSO 变体爆炸、和现有 compute 管线混排、寄存器压力可控。
- 用 DXR 1.0 的 raygen + DispatchRays 也能做，但你要为“可见性测试”单独建 RTPSO/SBT，并承担 dispatch 开销与 SBT 布局的复杂度。

所以结论反直觉：**RayQuery 是往老引擎里加 RT 的省事方式**。真正的分叉点是：

- **只有 DXR 1.0 / 无 `VK_KHR_ray_query`** → 必须走 raygen + SBT 路线，工作量和材质兼容复杂度都会明显上升，SHARC 的“缓存缺失时求交”也会跟着变复杂。
- **有 DXR 1.1（SM 6.5）/ VK 1.2 + `VK_KHR_ray_query`** → 可以全 compute 化，老引擎接入成本会低不少。

### 2. Bindless：算法不要求，但会被材质系统推动

三个组件本身都不检查你是否 bindless。问题在于**光线命中之后**：

- ReSTIR 的 reservoir 里要存“命中点的材质/几何信息”，复用时还要重新读取材质参数；
- SHARC 缓存的 hit 信息需要在之后做 **deferred shading**，等于在任意帧、任意像素上按 hit 的 instance/geometry 索引去取材质。

两条路：

| 方案 | 要求 | 对老引擎 |
|---|---|---|
| SBT hit group 按材质/instance 分派 | DXR 1.0 即可 | 材质一多 → SBT 和 RTPSO 变体增加，性能与内存压力都明显 |
| **手动 bindless**：`StructuredBuffer<Material>` + `InstanceID/PrimitiveIndex → materialIndex` 查表 | 只需 SM 6.0 + 结构化 buffer，**不需要 SM 6.6 / Dynamic Resources** | 最推荐的老引擎做法 |
| 真 bindless：`ResourceDescriptorHeap[]` / `VK_EXT_descriptor_indexing` | SM 6.6 + Agility SDK，或 VK 扩展 + 运行时描述符数组 | 老引擎多数没有，但**可以退化到上一条** |

唯一真正麻烦的是**贴图**：材质贴图要按索引取，老引擎常见做法是 `Texture2DArray` + atlas/clipmap，或在描述符堆上「整堆绑定成一张表」（很多厂商能跑，但不属于规范行为）。这是实际工程中最耗时的一项，和 ReSTIR 无关。

### 3. DispatchRaysIndirect：只是优化，不是必须

ReSTIR GI 的射线数天然是**固定的**：每个像素固定发射 1~N 条候选 + 复用校验射线，用 `DispatchRays(width, height, 1)` 就能跑。需要 indirect 的只有这些场景：

- cache miss 压缩 / GPU 侧生成工作列表（SHARC 的 miss 队列类实现）
- 只对 reservoir 有效的像素追踪射线、tile 级剔除
- GPU-driven 管线里射线数由上游 pass 决定

平台细节（较容易踩坑）：

- **D3D12**：`ExecuteIndirect` 派发 `DISPATCH_RAYS` **需要 DXR 1.1**；DXR 1.0 只能固定 dispatch。
- **Vulkan**：`vkCmdTraceRaysIndirectKHR` 属于 `VK_KHR_ray_tracing_pipeline` 本体，不强制要求 maintenance1（maintenance1 才加 `TraceRaysIndirect2`）。

也就是说：**没有 indirect，你只是少了一个优化，不会导致方案跑不起来。**

</details>

## 老引擎落地的能力分级

<details>
<summary><b>按能力档位给出可行性判断（展开）</b></summary>

**T0：无任何 RT 后端（DX11 / VK1.0 / 光栅为主）**
→ 这套栈**整体不适用**。SHARC 完全没意义（它就是 RT 缓存），ReSTIR GI 的可见性校验没有替代物。只能退到 SSGI / DDGI 探针 / lightmap / RT 反射。

**T1：DXR 1.0 或 VK ray pipeline，无 RayQuery**
→ 可做，但要走 raygen + SBT。建议：
- ReSTIR 的可见性校验用单独一个极简 RTPSO（一个 miss + 一个 any-hit 或直接无 hit group 只用 miss 判定穿越），保持 SBT 扁平。
- 材质通过 **SBT 少数几档 + 材质参数表** 分派，别按每个材质建 hit group。
- 放弃 SHARC（缓存 + deferred shading 在无 RayQuery、无灵活材质访问时工程复杂度极高），改用 ReSTIR GI + NRD。

**T2：DXR 1.1 / VK ray query（SM 6.5+）**
→ 这是这套栈的**舒适区**：
- 全 compute 化：`RayQuery` 做候选 + 可见性校验，无 SBT 负担。
- 材质用「参数大 buffer + index 查表」的实现方式，不要求 SM 6.6 bindless。
- 固定 `DispatchRays`/compute dispatch，先别上 indirect；等 profiling 显示射线浪费再引入 compaction。

**T3：DXR 1.1 + SM 6.6 Dynamic Resources**
→ 可以原样实现论文/demo 的做法，SHARC 也能较自然落地。

</details>

## 一个最小可行骨架（T2 档）

```hlsl
// ReSTIR GI: 每像素少量候选 + reservoir 复用，可见性校验用 RayQuery
RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH |
         RAY_FLAG_SKIP_CLOSEST_HIT_SHADER> q;
q.TraceRayInline(sceneTLAS, RAY_FLAG_NONE, 0xFF, rayDesc);
q.Proceed();
bool visible = (q.CommittedStatus() == COMMITTED_NOTHING); // 到光源前无遮挡

// 命中材质：不用 bindless，用 instance→材质索引查结构化 buffer
Material m = gMaterials[gInstanceMaterial[instId]];
```

## 实践建议汇总

1. **先确认 RT 能力档位（DXR 1.0 还是 1.1），不要先纠结 bindless 和 indirect** —— 前者决定架构，后两者只是局部优化。
2. **bindless 可以用“手动 bindless”（结构化 buffer + 索引）替代**，真正难的是材质贴图索引，考虑 `Texture2DArray`/atlas。
3. **DispatchRaysIndirect 留到最后**：先固定 dispatch，profile 出射线浪费比例（通常 miss/无效像素占 30~60%）再决定是否做 compaction，收益通常在 10~25%。
4. **NRD 是最容易接入的一层**（支持 DX11/DX12/VK 后端，纯 compute），只要你已有完整 G-buffer + motion vector + hit distance；把它当作“本栈唯一可以先独立落地的部分”。
5. **SHARC 是最该被砍的一层**：它依赖 RT 缓存驻留 + 任意命中材质 shading，在老引擎里性价比最低；ReSTIR GI + NRD 已经能拿到大部分收益。

需要更具体的判断的话，可以说一下你手上引擎的 **图形 API 与最低硬件档位（DX12 版本 / DXR tier / Vulkan 版本与扩展）**，我可以直接给出“砍哪层、留哪层”的落地顺序。
