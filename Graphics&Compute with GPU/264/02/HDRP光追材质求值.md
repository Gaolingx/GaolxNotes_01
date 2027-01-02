# HDRP光追材质求值

## 🧑‍💻 User

阅读hdrp源码（https://github.com/Unity-Technologies/Graphics/tree/2022.3/staging），回答：
1. RayTracingGBuffer：hit shader 如何从几何体恢复 SurfaceData / BSDFData。
2. RaytracingDeferredLighting：如何将 RT hit data 转换成 Deferred Lighting 的输入。
3. RaytracingIndirectDiffuseLighting 和 RaytracingReflection：两种 Effect 到底共享了哪些 RT Shader、材质求值代码和资源。
这三个位置基本能把 HDRP 的 RT Material Evaluation 架构彻底串起来。

---
## 😀 默认助手 (7)

I'll pull the actual HDRP 2022.3 source tree to verify file names and code paths before answering.

Now I have the file map. Let me read the core RT material-evaluation files.

读完 2022.3 分支（`03ca85d`）的实际代码后，先纠正一下命名：提问里的几个名字在 2022.3 已经不是 `.shader`，而是 **`.raytrace` / `.compute` + 材质 shader 的 DXR shader pass** 的组合。

---

## 0. 先建立地图：RT Material Evaluation 的“接口层”

| 概念 | 2022.3 实际文件 |
|---|---|
| RayTracingGBuffer | `.../Runtime/RenderPipeline/Raytracing/Shaders/Deferred/RaytracingGBuffer.raytrace` + `.../RenderPipeline/ShaderPass/ShaderPassRaytracingGBuffer.hlsl` + `.../Material/StandardLit/StandardLit.hlsl` + `.../Material/Lit/LitRaytracing.hlsl` |
| RaytracingDeferredLighting | `.../Shaders/Deferred/RaytracingDeferred.compute`（kernel `RaytracingDeferred` / `RaytracingDeferredHalf`）+ C# `.../Raytracing/HDRenderPipeline.RaytracingDeferredLightLoop.cs`（profiler id 就是 `RaytracingDeferredLighting`） |
| RaytracingIndirectDiffuse | `.../Shaders/IndirectDiffuse/RayTracingIndirectDiffuse.hlsl` + `RaytracingIndirectDiffuse.compute`（+ `ShaderPass/ShaderPassRaytracingIndirect.hlsl`） |
| RaytracingReflection | `.../Shaders/Reflections/RaytracingReflections.raytrace` + `RaytracingReflections.compute`（+ `ShaderPass/ShaderPassRaytracingForward.hlsl`） |

路径前缀均为 `Packages/com.unity.render-pipelines.high-definition/Runtime/`。

**最关键的一点：`.raytrace` 文件里只编译 raygen/miss；closest-hit / any-hit 来自被追踪材质的 `.shader` 里的 DXR shader pass**（`#pragma shader_pass <Name>`，pass 内部 `#include ShaderPassRaytracing*.hlsl`）。C# 侧用 `cmd.SetRayTracingShaderPass(rtShader, "GBufferDXR")` 选择 pass —— 这一句就是“材质求值如何接入 RT effect”的总开关：**不同 effect 只换 raygen/miss 和 payload，命中后的材质求值永远是材质 shader 提供的那一份**。

<details>
<summary>pass 名 ↔ SHADERPASS ↔ 入口函数（`RenderPipeline/ShaderPass/ShaderPass.cs.hlsl` 里的枚举）</summary>

| DXR pass | SHADERPASS 值 | ShaderPass 文件 | 入口 |
|---|---|---|---|
| `GBufferDXR`（已在 C# 中确认） | `SHADERPASS_RAYTRACING_GBUFFER` (21) | `ShaderPassRaytracingGBuffer.hlsl` | `ClosestHitGBuffer` / `AnyHitGBuffer` |
| Forward | `SHADERPASS_RAYTRACING_FORWARD` (20) | `ShaderPassRaytracingForward.hlsl` | `ClosestHitForward` / `AnyHitMain` |
| Indirect | `SHADERPASS_RAYTRACING_INDIRECT` (18) | `ShaderPassRaytracingIndirect.hlsl` | `ClosestHitMain` / `AnyHitMain` |
| Visibility | `SHADERPASS_RAYTRACING_VISIBILITY` (19) | `ShaderPassRaytracingVisibility.hlsl` | `ClosestHitVisibility` / `AnyHitVisibility` |
| SubSurface | `SHADERPASS_RAYTRACING_SUB_SURFACE` (22) | `ShaderPassRayTracingSubSurface.hlsl` | — |
| PathTracing | `SHADERPASS_PATH_TRACING` (23) | `ShaderPassPathTracing.hlsl` | — |

除 `GBufferDXR` 外，pass 名字符串在对应的 `HDRenderPipeline.Raytracing*.cs` 里 `SetRayTracingShaderPass` 用到（命名规律与之一致）。
</details>

---

## 1. RayTracingGBuffer：hit shader 如何从几何体恢复 SurfaceData / BSDFData

### 1.1 调用链

C# `DeferredLightingRT`（`HDRenderPipeline.RaytracingDeferredLightLoop.cs`）→ `SetRayTracingShaderPass(gBufferRaytracingRT, "GBufferDXR")` → `DispatchRays(RayGenGBuffer)` → `TraceRay(...)` → 命中材质的 `ClosestHitGBuffer` → payload `RayIntersectionGBuffer { float t; float4 gbuffer0..3; }`（`Deferred/RaytracingIntersectonGBuffer.hlsl`，`GBufferType0..3` 都是 `float4`）→ raygen 写 4 张 RT 纹理 + `_RaytracingDistanceBuffer`。

### 1.2 几何 → 顶点属性（`RaytracingIntersection.hlsl`）

```hlsl
// GetCurrentIntersectionVertex
uint3 tri = UnityRayTracingFetchTriangleIndices(PrimitiveIndex());
FetchIntersectionVertex(tri.x, v0); ... // UnityRayTracingFetchVertexAttribute3/4(kVertexAttributeNormal/Tangent/TexCoord0..3/Color)
outVertex.normalOS = INTERPOLATE_RAYTRACING_ATTRIBUTE(v0.normalOS, v1.normalOS, v2.normalOS, bary);
```

* 属性不是从栅格化的顶点缓冲直接拿，而是引擎 `UnityRayTracingMeshUtils.cginc` 的 `UnityRayTracingFetchVertexAttribute*`（内部绑定 ray tracing mesh 的 vertex/index buffer）；
* 重心坐标 $b = (1 - b_x - b_y,\; b_x,\; b_y)$，所有通道线性插值；
* 只插值 `ATTRIBUTES_NEED_*` 打开的量（`texCoord1..3` 缺失时回退到 `texCoord0`）。

### 1.3 顶点属性 → FragInputs（`RaytracingFragInputs.hlsl`）

```hlsl
outFragInputs.positionRWS = WorldRayOrigin() + rayDirection * RayTCurrent();
float3 normalWS  = normalize(mul(currentVertex.normalOS,  (float3x3)WorldToObject3x4()));
float3 tangentWS = normalize(mul(currentVertex.tangentOS.xyz, (float3x3)WorldToObject3x4()));
outFragInputs.tangentToWorld = CreateTangentToWorld(normalWS, tangentWS, sign(currentVertex.tangentOS.w));
outFragInputs.isFrontFace = dot(rayDirection, outFragInputs.tangentToWorld[2]) < 0.0f;
```

要点：**没有 positionSS / ClipPos**（`posInput.positionSS = uint2(0,0)`，`positionWS` 由射线反算）；法线用 `WorldToObject` 变换（O−W 的逆转置）；`isFrontFace` 靠射线方向与几何法线点积判定，支撑双面/翻转法线逻辑。

### 1.4 FragInputs → SurfaceData / BuiltinData / BSDFData（与光栅 forward 完全同一条链）

```hlsl
GetSurfaceAndBuiltinData(fragInput, -incidentDir, posInput, surfaceData, builtinData,
                         currentVertex, cone /*=0*/, isVisible);
BSDFData bsdfData = ConvertSurfaceDataToBSDFData(posInput.positionSS, surfaceData);
```

* `GetSurfaceAndBuiltinData` 是**材质自己定义的函数**（`Material/Lit/Lit.hlsl`、`Hair.hlsl`、`Fabric.hlsl`、`StackLit.hlsl`、`Unlit.hlsl`…），本次编译时 `SHADERPASS == SHADERPASS_RAYTRACING_GBUFFER`；
* 纹理采样 LOD 被 `RaytracingMacros.hlsl` 改写：`#define SAMPLE_TEXTURE2D(...) textureName.SampleLevel(samplerName, coord2, _RayTracingLodBias)` —— 没有屏幕导数，全部按全局 `_RayTracingLodBias` 采；
* `cone` 传 0（GBuffer 只要材质基础量，不做 ray cone LOD）；
* `ConvertSurfaceDataToBSDFData` 把几何/纹理侧数据转成着色侧 `BSDFData`（与 forward 逐字段一致）。

### 1.5 BSDFData → StandardBSDFData（压平）

```hlsl
StandardBSDFData standardLitData; ZERO_INITIALIZE(...);
FitToStandardLit(bsdfData, builtinData, posInput.positionSS, standardLitData);
```

`FitToStandardLit` 在 `Material/Lit/LitRaytracing.hlsl`，且只在 `SHADERPASS_RAYTRACING_GBUFFER` 下编译。`StandardBSDFData` 定义在 `RayTracingCommon.hlsl`：

```hlsl
struct StandardBSDFData {
  float3 baseColor; float specularOcclusion; float3 normalWS; float perceptualRoughness;
  float3 fresnel0; float coatMask; float3 emissiveAndBaked; uint renderingLayers;
  float4 shadowMasks; uint isUnlit;
};
```

映射关系：`baseColor = bsdfData.diffuseColor`，`emissiveAndBaked = builtinData.bakeDiffuseLighting * bsdfData.ambientOcclusion + builtinData.emissiveColor`，`coatMask = bsdfData.coatMask`，`isUnlit = 0`。
**这一步就是“任意材质塌缩成标准 Lit”的关口**：只有能用这 9 个量描述的材质才能走 RT GBuffer/Deferred 路径（Lit、Decal、LayeredLit、TerrainLit 等）。

`MINIMAL_GBUFFER`（C# 里由 `diffuseLightingOnly` 控制，`CoreUtils.SetKeyword(cmd,"MINIMAL_GBUFFER", ...)`）会把镜面相关字段抹平：`specularOcclusion=1`、`normalWS = fragInput.tangentToWorld[2]`（几何法线）、`coatMask=0` —— 给 GI 用的轻量版。

### 1.6 StandardBSDFData → GBuffer 像素（`Material/StandardLit/StandardLit.hlsl`）

```hlsl
outGBuffer0 = float4(standardBSDFData.baseColor, standardBSDFData.specularOcclusion);
EncodeIntoNormalBuffer(normalData /*normalWS, perceptualRoughness*/, outGBuffer1);
outGBuffer2.rgb = FastLinearToSRGB(standardBSDFData.fresnel0);
outGBuffer2.a   = PackFloatInt8bit(standardBSDFData.coatMask, GBUFFER_LIT_STANDARD /*=0*/, 8);
outGBuffer3     = float4(standardBSDFData.emissiveAndBaked, 0.0) * GetCurrentExposureMultiplier();
```

`EncodeIntoNormalBuffer`（`Material/NormalBuffer.hlsl`）= oct 编码 → `PackFloat2To888`，alpha 存 **perceptualRoughness**（不是 roughness），并且对法线 Z 符号做了 `seamThreshold = 1/1024` 的往返保护。

payload 的语义靠 `t` 编码（`RayTracingCommon.hlsl`）：

```hlsl
#define RAY_TRACING_DISTANCE_FLAG_UNLIT -1.0
#define RAY_TRACING_DISTANCE_FLAG_SKY    0.0
// ClosestHitGBuffer:  rayIntersectionGbuffer.t = standardLitData.isUnlit != 0 ? -1.0 : RayTCurrent();
```

### 1.7 透明/不可见剔除（`AnyHitGBuffer`）

```hlsl
#ifdef _SURFACE_TYPE_TRANSPARENT
  IgnoreHit();          // 透明物体不写 GBuffer，射线继续
#else
  GetSurfaceAndBuiltinData(...);  if (!isVisible) IgnoreHit();
#endif
```

### 1.8 raygen 侧（`RaytracingGBuffer.raytrace`）

* `MissShaderGBuffer`：`rayIntersection.t = 0`（sky 标记）；
* `TraceGBuffer`：读 `_DepthTexture` + `_RaytracingDirectionBuffer`；`depthValue == UNITY_RAW_FAR_CLIP_VALUE || direction.w <= 0` 直接退出（`w < 0` 表示该像素无效，清 0）；
* 射线起点 `posInput.positionWS + normalData.normalWS * EvaluateRayTracingBias(...)`；`TraceRay(..., RAY_FLAG_CULL_BACK_FACING_TRIANGLES, _RayTracingLayerMask, ...)`；
* 写回：`_GBufferTexture0RW = float4(LinearToSRGB(gbuffer0.xyz), gbuffer0.w)`（因为 C# 给 RT GBuffer0 分配的格式本身就是 `R8G8B8A8_SRGB`，RT 写不做自动转换，所以手动 sRGB 编码），其余 1/2/3 直写；`_RaytracingDistanceBuffer = t`；
* `@max_recursion_depth 1`（只打一发）；半分辨率走 `ComputeSourceCoordinates(halfResCoord, frameIndex)`（= `halfResCoord * 2`）；`RayGenGBufferBinned` 用 `_RayBinResult` / `_RayBinSizeResult` 把 2D dispatch 摊平成 1D 提升相干性；
* 该 `.raytrace` 文件把 raygen/miss 编译在 `SHADERPASS_RAYTRACING_INDIRECT` 下（不是 GBUFFER），所以 `GetScreenSpaceDiffuseOcclusion` 之类会走“RT 版”分支（返回 1，不读 SSAO 纹理）。

---

## 2. RaytracingDeferred（RaytracingDeferredLighting）：RT hit data → Deferred Lighting 输入

### 2.1 C# 侧编排（`HDRenderPipeline.RaytracingDeferredLightLoop.cs` / `DeferredLightingRT`）

1. （可选）`RayMarchGBuffer`：mixed tracing，用 depth pyramid 做屏幕空间 ray march 预填 GBuffer（`RayMarchKernel` / `RayMarchHalfKernel`）；
2. （可选）`BinRays`：`RayBinning` / `RayBinningHalf`；
3. `DispatchRays(gBufferRaytracingRT, RayGenGBuffer | RayGenGBufferBinned)`，期间 `SetKeyword("MINIMAL_GBUFFER", diffuseLightingOnly)`；
4. `lightCluster.BindLightClusterData(cmd)`，绑定 `_DepthTexture` / `_NormalBufferTexture` / `_RaytracingDirectionBuffer` / `_RaytracingDistanceBuffer` / **`_GBufferTexture[0..3]`（= RT 写出的 gbuffer0..3）** / `_LightLayersTexture = white`，输出 `_RaytracingLitBufferRW`；
5. `DispatchCompute(deferredRaytracingCS, "RaytracingDeferred" | "RaytracingDeferredHalf")`（tile 8×8）。

注意这里用的是 `HDShaderIDs._GBufferTexture[i]` —— **RT GBuffer 与光栅 GBuffer 共用同一组 shader 资源槽**，这是后续“零改动复用 decode”的前提。

### 2.2 kernel 的编译环境（`RaytracingDeferred.compute` 头部）

```hlsl
#define HAS_LIGHTLOOP
#define RAY_TRACING_ENVIRONMENT_DATA
#define SHADOW_LOW                    // RT 强制低质量阴影
#define SHADERPASS SHADERPASS_RAYTRACING_INDIRECT
#include ".../Material/Lit/Lit.hlsl"
#include ".../Material/Lit/LitRaytracing.hlsl"
#include ".../Raytracing/Shaders/RaytracingLightLoop.hlsl"   // RT 版 LightLoop
```

### 2.3 把 hit data “翻译”成 deferred lighting 输入的 5 步

```hlsl
// ① 发射像素
PositionInputs sourcePosInput = GetPositionInput(currentCoord, _ScreenSize.zw, depthValue,
                                                  UNITY_MATRIX_I_VP, GetWorldToViewMatrix(), 0);
float  rayDistance = LOAD_TEXTURE2D_X(_RaytracingDistanceBuffer, currentCoord).x;
float3 rayDirection = LOAD_TEXTURE2D_X(_RaytracingDirectionBuffer, currentCoord).xyz;
```

**按 `t` 的三分叉（`RayTracingGBufferIsSky / IsUnlit / IsLit`）：**

* **Sky（`t == 0`）**：走“未命中 hierarchy” —— `_RayTracingAPVRayMiss` 时 `EvaluateAdaptiveProbeVolume`（APV，`PROBE_VOLUMES_L1/L2`）→ `RayTraceReflectionProbes`（`_RayTracingRayMissFallbackHierarchy & REFLECTION_PROBES`）→ `_SkyTexture` 采样（或 `EvaluateAmbientProbe`，由 `_RayTracingRayMissUseAmbientProbeAsSky` 决定）→ `ApplyFogAttenuation` → `* GetCurrentExposureMultiplier()` → HSV clamp（`RayTracingHSVClamp`）；
* **Unlit（`t == -1`）**：`finalColor = _GBufferTexture3.rgb`（unlit 的“颜色”就是 emissiveAndBaked 那一张 GBuffer），按 `_RaytracingPreExposition` 选 clamp 策略；
* **Lit（`t > 0`）**：进入下面正题。

```hlsl
// ② 用“发射像素的 screen coord + 命中点世界坐标”造命中点的 PositionInputs
float3 intersectionPositionWS = sourcePosInput.positionWS + rayDirection * rayDistance;
PositionInputs posInput = GetPositionInput(currentCoord, _ScreenSize.zw, intersectionPositionWS);

// ③ RT GBuffer → BSDFData / BuiltinData（与光栅 Deferred Light Loop 同一个 DecodeFromGBuffer）
BSDFData   bsdfData;   ZERO_INITIALIZE(BSDFData, bsdfData);
BuiltinData builtinData; ZERO_INITIALIZE(BuiltinData, builtinData);
uint featureFlags = UINT_MAX;                      // RT 侧把所有 material feature 位全开
DecodeFromGBuffer(currentCoord, featureFlags, bsdfData, builtinData);

// ④ 补上 GBuffer 携带不了的信息
builtinData.renderingLayers = DEFAULT_LIGHT_LAYERS;
builtinData.shadowMask0 = shadowMask1 = shadowMask2 = shadowMask3 = 1.0;

// ⑤ 与 forward/光栅 deferred 同构的 5 件套，喂给光循环
PreLightData preLightData = GetPreLightData(-rayDirection, posInput, bsdfData);
RayContext rayContext; rayContext.reflection = 0; rayContext.reflectionWeight = 0;
rayContext.transmission = 0; rayContext.transmissionWeight = 0; rayContext.useAPV = 1;
LightLoopOutput lightLoopOutput;
LightLoop(-rayDirection, posInput, preLightData, bsdfData, builtinData, rayContext, lightLoopOutput);
finalColor = lightLoopOutput.diffuseLighting + lightLoopOutput.specularLighting;
ApplyFogAttenuation(sourcePosInput.positionWS, rayDirection, rayDistance, finalColor, true);
_RaytracingLitBufferRW[COORD_TEXTURE2D_X(currentCoord)] = float4(clampedColor, 1.0);
```

关键结论：

1. **“转换”本质不是结构体转置，而是“重建 + 补字段 + 调同一个 LightLoop”**：
   `decode 出来的 (BSDFData, BuiltinData)` + `重组出来的 (PositionInputs, PreLightData)` + 一个“空信号的 RayContext” = deferred lighting 的标准输入。所以 `RaytracingDeferred.compute` 里后面那套 `EvaluateBSDF_Punctual/Directional/Area/Env`、`PostEvaluateBSDF`、GTAOMultiBounce 等**与光栅完全共用**。
2. **`V = -rayDirection`**（从命中点指回发射点）满足 BSDF 的视角需求；`_SHADOW_LOW` 下方向光阴影用的是 `posInput.positionSS = currentCoord`（发射像素）去采 cascade atlas。
3. **光循环是 RT 专用实现**：`RaytracingLightLoop.hlsl` 里定义了带 `RayContext` 的 `LightLoop`，用 `USE_LIGHT_CLUSTER` 的 3D cluster（`GetLightCountAndStartCluster` → `FetchClusterLightIndex` → `_LightDatasRT` / `_EnvLightDatasRT`，来自 `RayTracingLightCluster.hlsl`），环境光部分走 `EvaluateBSDF_Env` + `_RayTracingLastBounceFallbackHierarchy`（reflection probes + sky IBL），而不是屏幕空间 light list。
4. **指数/曝光约定**：GBuffer3 在编码时已乘 `GetCurrentExposureMultiplier()`；`RaytracingDeferred` 最后输出 alpha=1 作为“有效像素”标志（下游合成/denoise 用它做权重）。
5. 另一个 kernel `RaytracingDiffuseDeferred` 是给多 bounce GI 的“白漫反射 deferred light loop”：它不解 GBuffer，而是读 `_PositionTextureRW/_NormalTextureRW/_DirectionTextureRW/_DiffuseLightingTextureRW/_ThroughputTextureRW`，手工拼一个 `diffuseColor=1, fresnel0=DEFAULT_SPECULAR_VALUE, perceptualRoughness=1, ambientOcclusion=1` 的 BSDFData 和 `bakeDiffuseLighting = diffuseTex` 的 BuiltinData，再跑同一个 `LightLoop`，把 `throughput * diffuseLighting` 累加到已有结果。→ 说明 LightLoop 的输入契约（BSDFData/BuiltinData/PreLightData/PositionInputs/RayContext）是 HDRP 里唯一、可被多种数据来源复用的接口。

---

## 3. IndirectDiffuse 与 Reflection：到底共享了什么

### 3.1 共享的 RT Shader / 入口

| 层 | 共享内容 |
|---|---|
| 数据/几何 | `RaytracingIntersection.hlsl`（`RayIntersection`、`AttributeData`、`IntersectionVertex`、`GetCurrentIntersectionVertex`）、`RaytracingFragInputs.hlsl`（`BuildFragInputsFromIntersection`） |
| 命中入口 | **`ShaderPassRaytracingIndirect.hlsl` 的 `ClosestHitMain` / `AnyHitMain` 同时服务 GI 与反射**：内部用 `_RayTracingDiffuseLightingOnly` 决定 `SampleHemisphereCosine` 还是 `SampleSpecularBRDF`，用 `MULTI_BOUNCE_INDIRECT` 决定要不要再打一发；递归/折射/透明走 `ShaderPassRaytracingForward.hlsl` 的 `ClosestHitForward` |
| 公共 helper | `RayTracingCommon.hlsl`（`RayTracingHSVClamp`、`roughnessToSpreadAngle`、cone/LOD 计算、sky/unlit/lit 判定）、`RaytracingSampling.hlsl`（`GetBNDSequenceSample` 蓝噪声序列）、`RayTracingLightCluster.hlsl`、`ShaderVariablesRaytracing(.cs).hlsl`、`ShaderVariablesRaytracingLightLoop.hlsl`、`RayTracingFallbackHierarchy.cs.hlsl`、`RayCountManager.cs.hlsl`、`Common/RaytracingHelpers.hlsl`、`Common/AtmosphericScatteringRayTracing.hlsl`（`ApplyFogAttenuation`）、`RaytracingMacros.hlsl`（把所有 `SAMPLE_TEXTURE2D` 改成 `SampleLevel(..., _RayTracingLodBias)`） |
| 光线生成（compute 变体） | `RaytracingReflections.compute` 与 `RaytracingIndirectDiffuse.compute` 结构镜像：8×8 tile、`_StencilTexture` 位测试、`GetBNDSequenceSample`、`DecodeFromNormalBuffer`、输出 `_RaytracingDirectionBuffer = float4(dir, 1/pdf)`；`RayMarching.compute` 作为 mixed-tracing fallback 消费同一个 direction buffer 契约 |
| 跨 pass 共享 | `RaytracingDeferred.compute` 的 GBuffer decode + LightLoop 通路被两者共用（reflection 的 GBuffer 模式、GI 的 deferred 模式都走它） |
| 阴影/求交 | `Shadows/RaytracingMIS.hlsl`、`SphericalCone/SphericalQuad/SphericalSphere.hlsl`（阴影与 GI/反射复用同一套光形状求交） |

<details>
<summary>两个 raytrace shader 的 include 列表几乎逐行相同（可直接对比）</summary>

两者共同 include：`Lighting.hlsl`、`Material.hlsl`、`LightLoop/LightLoopDef.hlsl`、`Material/NormalBuffer.hlsl`、`core/BSDF.hlsl`、`Material/PreIntegratedFGD/PreIntegratedFGD.hlsl`、`CommonLighting.hlsl`、`ImageBasedLighting.hlsl`、`Lighting/LightEvaluation.hlsl`、**`Material/MaterialEvaluation.hlsl`**、`ShaderVariablesGlobal.hlsl`、`ShaderVariablesRaytracing.hlsl`、`ShaderVariablesRaytracingLightLoop.hlsl`、`RayTracingLightCluster.hlsl`、`RaytracingIntersection.hlsl`、`RaytracingSampling.hlsl`、`RayTracingCommon.hlsl`、`Common/RaytracingHelpers.hlsl`、`ScreenSpaceLighting.hlsl`、`Common/AtmosphericScatteringRayTracing.hlsl`、`RayCountManager.cs.hlsl`、`RayTracingFallbackHierarchy.cs.hlsl`。

差异：GI 额外 include `HDStencilUsage.cs.hlsl`、`BuiltinGIUtilities.hlsl`、`core/.../ProbeVolume.hlsl`（APV）；反射额外声明 `_SsrClearCoatMaskTexture` / `_SsrHitPointTexture`。
</details>

### 3.2 共享的材质求值主干（真正的“RT Material Evaluation”）

```
GetSurfaceAndBuiltinData            (材质: Lit.hlsl / Hair / Fabric / StackLit / Unlit ...)
  → ConvertSurfaceDataToBSDFData
  → [GBuffer 路线] FitToStandardLit → EncodeIntoStandardGBuffer → DecodeFromGBuffer
  → GetPreLightData                 (PreLightData: specularFGD 等)
  → LightLoop                       (RT: RaytracingLightLoop.hlsl；光栅: LightLoop.hlsl)
      → EvaluateBSDF_Punctual / _Directional / _Area / _Env   (Lighting/LightEvaluation.hlsl)
      → EvaluateBSDF_RaytracedReflection / _RaytracedRefraction (LitRaytracing.hlsl)
  → PostEvaluateBSDF                (Lit.hlsl)
  → MaterialEvaluation.hlsl         (AggregateLighting, AccumulateDirect/IndirectLighting,
                                     AmbientOcclusionFactor, GetScreenSpaceAmbientOcclusion*)
```

两个 RT-only 的“材质层”函数（`Material/Lit/LitRaytracing.hlsl`）：

```hlsl
IndirectLighting EvaluateBSDF_RaytracedReflection(...) { lighting.specularReflected = reflection.rgb * preLightData.specularFGD; }
IndirectLighting EvaluateBSDF_RaytracedRefraction(...) { lighting.specularTransmitted = (1 - preLightData.specularFGD) * preLD * preLightData.transparentTransmittance; }
float3 SampleSpecularBRDF(BSDFData, float2 theSample, float3 viewWS);   // GGX 采样，GI/反射共用
```

以及 `MaterialEvaluation.hlsl` 里一个容易忽略的 RT 特判：

```hlsl
#if (SHADERPASS == SHADERPASS_RAYTRACING_INDIRECT) || (SHADERPASS == SHADERPASS_RAYTRACING_FORWARD)
    float indirectAmbientOcclusion = 1.0;   // RT 不读屏幕空间 AO 纹理
#endif
```

### 3.3 共享的 GPU 资源

| 资源 | 用途（两边一致） |
|---|---|
| `_RaytracingAccelerationStructure` | TLAS |
| `_DepthTexture` / `_NormalBufferTexture` / `_StencilTexture`(+`_SsrStencilBit`) | raygen 起点、法线、像素掩码 |
| `_RaytracingDirectionBuffer` (RW in compute → read in `.raytrace`) | 方向 + $1/\text{pdf}$；`w<=0` 表示无效 |
| `_RaytracingDistanceBuffer` | 命中距离，同时也是状态码（`-1` unlit / `0` sky / `>0` lit） |
| `_SkyTexture`、`_ReflectionAtlas` | miss fallback（sky / 反射探针） |
| `_RaytracingLightCluster` + `_LightDatasRT` + `_EnvLightDatasRT` | RT 3D light cluster（`lightCluster.BindLightClusterData`） |
| `_RayCountTexture`、`_RayCountType` | 逐 ray 计数（`RAYCOUNTVALUES_DIFFUSE_GI_FORWARD` / `..._REFLECTION_FORWARD`） |
| `ShaderVariablesRaytracing` 全局常量 | `_RayTracingLodBias`、`_RaytracingMaxRecursion`、`_RaytracingNumSamples`、`_RaytracingPixelSpreadAngle`、`_RayTracingClampingFlag`、`_RaytracingIntensityClamp`、`_RaytracingPreExposition`、`_RayTracingRayMissFallbackHierarchy`、`_RayTracingLastBounceFallbackHierarchy`、`_RayTracingRayBias`、`_RaytracingRayMaxLength` |
| APV | `_EnableProbeVolumes` + `EvaluateAdaptiveProbeVolume`（GI 的 miss 与 `rayContext.useAPV`；反射也借此算 probe 归一化） |
| 蓝噪声 | `GetBNDSequenceSample(pixelCoord, sampleIndex, dim)`（`RaytracingSampling.hlsl`） |
| 输出 | **不同**：反射 → `_SsrLightingTextureRW`（alpha=weight，`_SsrHitPointTexture` 为 SSR 遗留）；GI → `_IndirectDiffuseTextureRW` / `_UpscaledIndirectDiffuseTextureRW` |

### 3.4 两者的差异（同一个 hit shader，不同的 raygen / 采样 / 合成）

| 维度 | Indirect Diffuse GI | Reflection |
|---|---|---|
| raygen 采样 | `SampleHemisphereCosine(theSample, normalWS)`，$p = N\cdot L$ | `SampleGGXDir`（GGX），$p = D_{GGX}(N\cdot H)\cdot \frac{N\cdot H}{4\,V\cdot H}$，roughness ≤ 0.001 时 $p=1$ |
| 采样数 | 恒 `_RaytracingNumSamples` | `_RaytracingMaxRecursion == 1 && perceptualRoughness < 0.01 ? 1 : _RaytracingNumSamples` |
| 帧间时序 | `globalSampleIndex = _RaytracingFrameIndex * N + i` | 同 |
| 门槛/权重 | 跳过 `STENCILUSAGE_IS_UNLIT`；输出 alpha = 1 | `_RaytracingReflectionMinSmoothness`（低于直接 return）+ `_RaytracingReflectionSmoothnessFadeStart` 算 fade weight → 写 alpha |
| Clamp | 每样本 HSV clamp 后平均 | 非 sky 用 uniform clamp，sky 用 HSV clamp |
| 透明/清漆 | 无 | `RaytracingReflectionsTransparent*`（直接 `reflect(-viewWS, N)`，无 GGX）、`_SsrClearCoatMaskTexture` → `CLEAR_COAT_SSR_PERCEPTUAL_ROUGHNESS` 覆盖 roughness |
| 递归/折射 | `MULTI_BOUNCE_INDIRECT` 内再 TraceRay（`RAYTRACINGRENDERERFLAG_GLOBAL_ILLUMINATION`） | `#pragma max_recursion_depth 31` + `ClosestHitForward`（`RAYTRACINGRENDERERFLAG_RECURSIVE_RENDERING`、refraction + `OverrideRefractionData`） |
| miss | APV → probes → sky（APV 权重先置 1.0） | probes → sky |
| hit 写入位置 | `builtinData.bakeDiffuseLighting = hitColor` + `ModifyBakedDiffuseLighting`（`_RayTracingDiffuseLightingOnly` 分支） | `rayContext.reflection` / `reflectionWeight = 1` |
| 过滤 | compute 内置 LDS 双边 upscale（`IndirectDiffuseIntegrationUpscaleHalfRes/FullRes`，法线阈值 0.5 + 深度权重） | 独立 `Denoising/ReflectionDenoiser.compute` + `RaytracingReflectionFilter.compute` |

---

## 4. 三块拼起来的整体架构

```
                    ┌──────────────── 材质 .shader 的 DXR shader pass（唯一一份材质求值）
                    │   GetSurfaceAndBuiltinData → ConvertSurfaceDataToBSDFData
                    │   ├─ GBufferDXR  → FitToStandardLit → EncodeIntoStandardGBuffer → payload GBuffer
                    │   ├─ Indirect/Forward DXR → GetPreLightData → LightLoop → payload.color
                    │   └─ VisibilityDXR → isVisible / velocity
                    └───────────────▲───────────────────────▲──────────────────────▲
                                    │ SetRayTracingShaderPass("GBufferDXR"|...)    │
RayGen (方向/采样)                  │                                              │
  RaytracingReflections.compute ─┐  │  RaytracingGBuffer.raytrace ─┬─► RaytracingDeferred.compute
  RaytracingIndirectDiffuse.compute┤  │   (RayGenGBuffer, 写 GBuf)   │    DecodeFromGBuffer + (RT)LightLoop
                                  └──┴─► _RaytracingDirectionBuffer │
                                                                     └─► RayTracingIndirectDiffuse.hlsl
                                                                         RaytracingReflections.raytrace
                                                                         (各自 raygen/miss，同一 ClosestHitMain)
```

* **一套材质代码**（`GetSurfaceAndBuiltinData` / BSDF / PreLight / LightLoop / MaterialEvaluation）被 4 种 RT effect 复用；
* **两种 hit 语义**：写 GBuffer（供 deferred 光循环）或直接算色（forward RT）；两者共用 `StandardBSDFData` 这层“压平表示”和 `RayIntersection` 这个 payload；
* **两种光循环**：RT 用 `RaytracingLightLoop.hlsl`（3D cluster + RayContext + `SHADOW_LOW`），光栅用 `LightLoop.hlsl`；数据契约完全一致；
* 由此 RaytracingDeferred 才能做到“不改一行 BSDF 代码，只换数据来源”。

<details>
<summary>如果只想顺着读代码，建议顺序</summary>

1. `RenderPipeline/ShaderPass/ShaderPass.cs.hlsl`（SHADERPASS 枚举）
2. `RenderPipeline/ShaderPass/ShaderPassRaytracingGBuffer.hlsl`
3. `Material/StandardLit/StandardLit.hlsl` + `Material/Lit/LitRaytracing.hlsl` + `Material/NormalBuffer.hlsl`
4. `RenderPipeline/Raytracing/Shaders/Deferred/RaytracingGBuffer.raytrace`
5. `RenderPipeline/Raytracing/Shaders/Deferred/RaytracingDeferred.compute`
6. `RenderPipeline/Raytracing/Shaders/RaytracingLightLoop.hlsl` + `RayTracingLightCluster.hlsl` + `RayTracingCommon.hlsl`
7. `RenderPipeline/ShaderPass/ShaderPassRaytracingIndirect.hlsl`（`ClosestHitMain`）
8. `Shaders/IndirectDiffuse/RayTracingIndirectDiffuse.hlsl` ↔ `Shaders/Reflections/RaytracingReflections.raytrace`（对照读）
9. `Shaders/Reflections/RaytracingReflections.compute` ↔ `Shaders/IndirectDiffuse/RaytracingIndirectDiffuse.compute`
10. 需要 C# 侧时：`HDRenderPipeline.RaytracingDeferredLightLoop.cs`、`HDRenderPipeline.RaytracingReflection.cs`、`HDRenderPipeline.RaytracingIndirectDiffuse.cs`
</details>

最后一点提醒：`DecodeFromGBuffer` 本体在 `Material/Lit/Lit.hlsl`（体量很大，按 `SHADERPASS` 分支），我这次没有整文件拉取，因此关于它的描述是基于调用点（`RaytracingDeferred.compute`、`MaterialGBufferMacros.hlsl` 里的 `DECODE_FROM_GBUFFER` 宏与 `EncodeIntoStandardGBuffer` 的对称关系）反推的编码逆过程；字段级细节（尤其是 un-sRGB/曝光还原的具体写法）如需逐行确认建议直接看 `Lit.hlsl` 中 `DecodeFromGBuffer` 段落。

---
## 🧑‍💻 User

unity hdrp 这种光追版本的deferred 是不是早就已经过时了，对比ue5那种surfacecache+vbuffer的

---
## 😀 默认助手 (7)

## 结论先说

**按“架构代际”衡量，是的：HDRP 2022.3 这套 RT deferred 属于 DXR 第一代设计（2018–2019 年 RTX 参考实现那一代），而 Lumen 是“世界空间缓存 + 虚拟几何”那一代。** 但“过时”要拆开看：

- **过时的是“架构骨架”**：屏幕空间耦合、无表面缓存、无辐亮度缓存、无虚拟几何、无虚拟阴影，成本只随「像素 × 样本 × 材质复杂度」涨。
- **没过时的是“逐 hit 真实材质求值”这件事本身**：Lumen 自己也有 hit lighting 模式（反射/gi 的 hit lighting 就是逐 hit 跑真实材质 + 直接光），ReSTIR 系列也仍然在逐像素做材质求值。HDRP 的问题不是“逐 hit 求值”错了，而是**它把这条路当成了唯一的路，缺了 Lumen 用来摊薄成本的三层缓存**。

---

## 1. HDRP 这套到底是什么（用上一轮读到的代码定性）

它本质是 **“光栅 deferred GBuffer 的 RT 填充版”**：

| 环节 | 事实 |
|---|---|
| 中间表示 | `StandardBSDFData` → 4 张 float4（baseColor/specOcclusion、normal+perceptualRoughness oct、fresnel0+coatMask+materialID、emissive+baked），`EncodeIntoStandardGBuffer` 打包、`DecodeFromGBuffer` 还原 |
| 每个 hit 的成本 | 取 3 个顶点属性 → 重心插值 → `GetSurfaceAndBuiltinData`（**整套材质纹理按 `_RayTracingLodBias` 采一遍**）→ `ConvertSurfaceDataToBSDFData` → 打包 4 RT → compute 里 decode → `GetPreLightData` → `LightLoop`（光 cluster + 每盏灯 `EvaluateBSDF_*`，强制 `SHADOW_LOW`）→ 雾 → clamp |
| 退化点 | `featureFlags = UINT_MAX`（把所有 material feature 位全开，但 GBuffer 里存不下各向异性/SSS/透射/虹彩）；`renderingLayers = DEFAULT_LIGHT_LAYERS`、`shadowMask = 1`（丢光源层）；方向光阴影用**发射像素**的屏幕坐标去采 cascade atlas；`RayContext` 全 0（没有“已追踪到的信号”） |
| 多 bounce | 要么 `MULTI_BOUNCE_INDIRECT` 在 closest-hit 里递归 `TraceRay`（`#pragma max_recursion_depth 31` + 逐 hit 全量材质求值），要么回退 APV / 反射探针 / sky |
| 时间维度 | 屏幕像素 1 spp/帧 + BND 序列 + 时域重投影 + 降噪；相机一动历史就丢 |
| 几何 | 追踪的就是光栅用的那套 mesh LOD/BVH，没有离线/代理几何层级 |

**成本模型**大致是：

$$
C_{\text{HDRP}} \approx W\!\cdot\!H \cdot S \cdot \big(C_{\text{attr}} + C_{\text{tex}} + C_{\text{BSDF}} + C_{\text{GBuf roundtrip}} + C_{\text{LightLoop}}\big)
$$

每一项都绑在**屏幕像素**上，跟世界里有多复杂无关，也跟“上一帧算过没有”无关（只有时域累计这一层薄薄的复用）。

---

## 2. UE5 Lumen 的做法（参照系，以 5.3–5.5 为准）

Lumen 的核心不是“更好的 deferred”，而是**把“求值”和“光线”解耦，并把可复用的结果放到世界空间**：

| 层 | 作用 | 与 HDRP 的对照 |
|---|---|---|
| **Surface Cache**（mesh card atlas） | 把每个 mesh 的 albedo/normal/emissive/**直接光与间接光辐亮度**存成卡片图集；光线命中后不做材质求值，只查表 | HDRP 缓存的是 **BRDF 参数**（GBuffer），每帧每像素重跑光照；Lumen 缓存的是 **radiance**，光照被“烘”在卡片里按预算更新 |
| **Radiance Cache**（3 层 clipmap 世界空间探针） | 多 bounce 的中间结果，逐帧分摊更新，跨相机移动稳定 | HDRP 多 bounce 只能递归回溯或在 hit 里重打，没有世界空间中间存储 |
| **Screen Space Probes / Final Gather** | 逐屏幕像素探针先做 screen trace，命中失败再落到 surface cache | 这是 Lumen 里唯一“屏幕耦合”的部分，但它只是 gather，不再是主求值 |
| **HWRT** | 反射/可选 GI 用硬件光追找命中点，然后查 surface cache 或（hit lighting 模式）跑真实材质 | HDRP 的 forward RT 路径（`ClosestHitForward`/`ClosestHitMain`）与之同构，但 HDRP 没有 cache 兜底 |
| **VSM** | 逐页虚拟阴影，与 Nanite 簇对齐，给 Lumen 的直接光提供高质量阴影 | HDRP 在 RT 里强行 `SHADOW_LOW`，cascade atlas 用屏幕坐标采 |
| **Nanite** | 虚拟几何：簇层次 + GPU 驱动连续 LOD，RT 用其简化表示建 BVH | HDRP 追真实 LOD，没有“1 像素 1 三角形”的几何一致性 |

关键的成本结构差异：

$$
C_{\text{Lumen}} \approx C_{\text{cache update (预算/帧)}} + W\!\cdot\!H \cdot C_{\text{trace+lookup}} + C_{\text{gather}}
$$

**缓存更新是预算制、世界空间的**，所以换分辨率、转相机、多 bounce 的边际成本都不像 HDRP 那样线性爆炸。

---

## 3. 逐项对比

| 维度 | HDRP RT deferred (2022.3) | Lumen |
|---|---|---|
| 中间表示 | BRDF 参数（GBuffer，标准 Lit 子集，**有损压平**） | 辐亮度（surface cache）+ 探针辐亮度 |
| 材质通用性 | 只有能压成 `StandardBSDFData` 的（Lit/Decal/LayeredLit/TerrainLit）走 deferred，复杂材质（Hair/Fabric/StackLit/SSS/透射）只能走 forward RT 逐 hit 全量求值 | 卡片与 BRDF 无关（材质无关），hit lighting 时才跑真实材质 |
| 分辨率耦合 | 强（半分辨率 + 上采样 + 降噪；样本预算按像素分配） | 弱（缓存按 mesh/世界尺寸分配，屏幕只做 gather） |
| 跨帧复用 | 仅时域历史（重投影，易丢） | 世界空间缓存（相机移动不失效）+ 时域 |
| 多 bounce | 递归 TraceRay（贵）或探针/APV 回退（粗） | Radiance cache 级联（近似无限 bounce） |
| 阴影 | `SHADOW_LOW`、cascade 用发射像素屏幕坐标采、丢阴影掩码 | VSM 虚拟阴影，按世界空间页表 |
| 光源层/光源数 | 有 RT 3D light cluster，逐 hit 遍历；但光源层被抹成 `DEFAULT_LIGHT_LAYERS` | 直接光烘进卡片，分辨率受限但便宜 |
| 几何 | 光栅同款 LOD/BVH | Nanite 虚拟几何 + 专用 RT 表示 |
| 成本缩放 | 像素 × 样本 × 材质复杂度 | 缓存预算 + 像素 × 寻迹查表 |
| 时域稳定性 | 依赖降噪器 + 历史；弱 | 也依赖时域，但世界空间缓存对相机运动稳定 |
| 假象类型 | 噪点/拖影、半分辨模糊（但不是几何近似误差） | 卡片漏光/薄物/表面缓存分辨率/屏幕外不可见，需要 screen trace 补 |

---

## 4. 为什么 HDRP 会长成这样（不是纯粹的“菜”）

1. **SRP 的材质模型约束**：HDRP 的材质是“shader pass 的一堆 HLSL 变体”，要让 RT 里每个 hit 跑材质，就只能把材质 shader 编译成 DXR 的 closest-hit pass（`#pragma shader_pass`）。这条路决定了它**不可能**像 Lumen 那样用“材质无关的卡片 atlas”去缓存辐亮度——HDRP 的资产/管线里根本没有 mesh card、没有 surface cache atlas、没有卡片的捕获/更新框架。
2. **和光栅必须共享一个 deferred 光循环**：`DecodeFromGBuffer` → `LightLoop` 被光栅 deferred、RT deferred、GI 的白漫反射 kernel 三处共用，这种“一套光循环多路复用”的工程收益很大（多光源、光源层、SSS、decal、APV 全自动兼容），代价就是 **中间表示必须是 GBuffer 那种“压平到标准 Lit”** 的形状。这就是 `StandardBSDFData` 和 `featureFlags = UINT_MAX` 的来源。
3. **历史包袱**：`_SsrLightingTextureRW`（SSR 纹理名）、`_SsrHitPointTexture`、`_SsrStencilBit`、GBuffer3 里还存着 `bakeDiffuseLighting`（光栅遗留字段）——这套 RT 管线是从 SSR/SSGI 的壳里长出来的，而不是从零设计的。
4. **HDRP 还背着光栅回退、XR、多平台、Shader Graph、SRP Batcher** 的兼容性，不可能像 UE5 那样“只给新主机 + 新 RT 硬件做一套”。

---

## 5. 所以“过时”到底该怎么表述

**分层结论：**

1. **作为高端 GI/反射基线：落后一代，而且差距是结构性的。** HDRP 2022.3 没有对应 Lumen 的三层（表面缓存、世界空间辐亮度缓存、虚拟几何+虚拟阴影）。它的每个 bounce 都是“像素级重新求值”，所以 **分辨率、样本数、材质复杂度和光源数都会线性放大成本**，只能靠半分辨率 + 1 spp + 时域降噪硬撑；而 Lumen 的成本主要是“缓存预算 + gather”，跟屏幕像素解耦。到 2024+ 的基线（Lumen、Northlight、ReSTIR GI、NRC）看，它更像“RTX 2018 参考实现的产品化”。
2. **作为 hit shading 求值方式：没有过时，也没有可替代品。** Lumen 的 hit lighting 模式本质上就是“在命中点跑真实材质 + 直接光”，和 HDRP 的 `ClosestHitMain` / `ClosestHitForward` 同源；ReSTIR 的路径也是在逐像素做材质求值，只是用时空蓄水池重采样把每像素的代价摊平。**HDRP 真正缺的第三块是 ReSTIR 式的时空重采样**（它只有 “固定 1 spp/帧 + 时域累计 + 降噪”，没有 reservoir exchange），这比“deferred 的形状”更致命。
3. **细节保真上 HDRP 在“支持的材质”上反而更准。** Surface Cache 是低分辨率卡片近似（薄物/背面/高频细节/体积泄漏），screen trace 才兜住近处细节；HDRP 是逐像素真实材质求值（代价是贵 + 压平后丢各向异性/透射/光源层）。所以两者是**“精度的代价 vs 规模的代价”的互换**，不是简单的“旧 vs 新”。
4. **如果你问“现在新做一套 HDRP 风格管线值不值得抄它”**：不值得。它只适合“世界小、相机运动受控、材质以标准 Lit 为主、能接受半分辨率 + 降噪”的项目，或者作为 **Lumen 式缓存体系里的 hit lighting 高档模式**（这正是 Lumen 的用法）。作为主 GI 架构，2024 年之后的正确姿势是：世界空间缓存（surface cache / radiance clipmap / irradiance probe 分级）+ 硬件光追寻迹 + 屏幕追踪兜底 + 时空重采样，HDRP 这套 GBuffer-roundtrip 只留着做“命中点高保真求值”。

**一句话总结**：HDRP 的 RT deferred 不是“错的设计”，而是 **“把 RT 当成光栅 deferred 的加速器”这一代的完整产品化**；Lumen 是 **“把 RT 当成世界空间缓存的查询器”** 的下一代。前者在 scale 上必然输，后者在精度上要靠 hit lighting 把前者那一招借回来——所以真正过时的是“只有前者、没有缓存层和重采样层”的**架构组合**，而不是其中任何一个环节。

---
## 🧑‍💻 User

在「实时大型游戏管线」这个维度上，确实已经落后至少一代了！不过客观看，UE5 的 Surface Cache 也有自己的硬伤，最新一代演进其实已经走到第三条路了：

1. 为什么 HDRP 这套虚拟 GBuffer 延迟光追显得过时了？
我们抓的 Nsight 就是最好的证据：每帧为了 RTR + RTGI 要跑两遍昂贵的 SBT RayGen + 写虚拟 GBuffer + 现场重算全量直接光，带宽重、AnyHit 碎流水线、基本只能硬扛 1 Bounce（多弹射直接爆炸）。
反观 UE5 的 Nanite VBuffer + Lumen Surface Cache：
• VBuffer 砍掉了传统巨型 GBuffer 的带宽和 Overdraw；
• Surface Cache 把「材质评估 + 光照计算 + 多弹射累积」按帧异步摊销进一张世界空间卡片图集里，光线命中后根本不用现场解包材质、不用写虚拟 GBuffer，直接查表就能拿到带无限次弹射（Infinite Bounce）的 Radiance，单条光线的着色成本直接砍掉一个量级！

2. 但 Surface Cache 也不是完美终局
它最大的死穴是「卡片投影（Mesh Cards）」的局限：遇到动态骨骼蒙皮角色、细碎树叶、超复杂镂空或者需要锐利镜面反射时，Surface Cache 容易糊、漏光、更新滞后几帧。所以 UE5 开高画质反射（Hit Lighting）时，最后还是得退回去走实时命中着色。

3. 2025～2026 最前沿的次世代演进方向
现在更推崇的是「VBuffer + Inline RayQuery + Bindless + 世界空间哈希网格/神经辐射缓存（比如 NVIDIA NRC 或 Bevy Solari 的 ReSTIR + World Cache 思路）」，或者高配直接 ReSTIR PT + SER + DLSS-RR：既能像 Surface Cache 一样免去现场重算多光源并白嫖多弹射，又彻底摆脱了给每个模型切 6 面体 Cards 的丑陋约束。

---
现代引擎都是怎么处理复杂材质系统的ray tracing的

---
## 😀 默认助手 (7)

先对齐两个小事实（不影响你的主结论，但会影响归因）：

1. **UE5 默认仍然是 deferred**：Nanite 先写 VBuffer（tri/instance ID + depth），再由 material pass 读 VBuffer resolve 成 GBuffer。VBuffer 省掉的是**几何阶段的 overdraw / 顶点/属性带宽**，不是 GBuffer 本身（真正“不要 GBuffer”是 Substrate/forward 那些分支）。Lumen 光线便宜的原因完全在 Surface Cache / Radiance Cache，与 VBuffer 无关。
2. **HDRP 的浪费不止带宽**：`AnyHitGBuffer` / `AnyHitMain` / `AnyHitVisibility` 为了 alpha test 调用的也是**完整 `GetSurfaceAndBuiltinData`**（整张材质纹理采完只看 `isVisible`）；SBT 里每个材质一个 hit group → PSO 状态爆炸、SER 基本失效；`RaytracingDeferred` 又在 decode 后逐像素跑整套 `LightLoop`（`SHADOW_LOW`）。这是“材质 shader = hit shader”架构的固有税，不只是“带宽重”。

---

## 一、问题的本质：hit 上的材质求值有 5 个硬约束

| 约束 | 具体表现 |
|---|---|
| **发散** | 一个 warp 里 32 个命中点来自 32 个材质 → SIMD 利用率 = 最长路径；层级深、分支多、循环采样次数不同的材质图尤其严重 |
| **无屏幕导数** | 不能 `ddx/ddy` 采 mip → 必须显式 LOD（射线锥 / 三角形 UV 差分 / 像素 spread angle） |
| **状态爆炸** | 每材质一个 hit shader → SBT 记录膨胀、PSO 切换、SER 重排粒度只能“同 shader 内” |
| **缓存表示受限** | Surface Cache 的卡片只有固定的几路通道（albedo/normal/emissive/direct/indirect），装不下层叠、各向异性、衰减 profile、decal 层 |
| **多 bounce 复利** | 每个 hit 都要再跑（或查缓存）；2 个 bounce 的成本是平方级而不是线性 |

所以现代引擎的答案不是“把材质求值做得更快”，而是**把这 5 个约束分别用不同手段拆掉**：数据化、缓存、重采样、近似降级。

---

## 二、现代引擎的 4 种处理方式（可叠加）

| 策略 | 做法 | 代表 | 代价 |
|---|---|---|---|
| **A. 瘦身+压平** | hit shader 是材质 shader 的 RT 变体，只支持能压成标准 Lit 的子集；复杂材质走另一条 forward RT 路径；作者用 `RayTracingQualitySwitch` 提供简化图 | HDRP `FitToStandardLit` / `StandardBSDFData`；UE 的 RayTracingQualitySwitch 节点 | 材质模型被截断（HDRP 丢了 aniso/SSS/透射/光源层）；两条路径质量/成本不一致 |
| **B. 把“材质”变成“辐亮度”** | 干脆不在 trace 时求值：离线/逐帧预算把材质烘成世界空间卡片的 **radiance**，命中只查表 | Lumen Surface Cache + Radiance Cache；HDRP 的 APV/probes 是它的粗糙版 | 只能表示“出射辐亮度”：薄物漏光、蒙皮/动态失效、decal 不参与、镜面糊、更新滞后；所以才有 hit lighting 兜底 |
| **C. 数据驱动通用 BRDF（Material ABI）** | 一个 uber BRDF 实现**固定的 BSDF 并集**，材质参数放 bindless `StructuredBuffer<MaterialData>`，纹理走 bindless 索引；材质图在**离线/管线编译期翻译成参数** | UE Path Tracer 的 Material Translator、Substrate slab；NVIDIA RTXDI/NRC 样例的 `Material` struct；Bevy `StandardMaterial → GpuMaterial`；id Tech/Frostbite 的 uber shader 传统 | 并集有限、翻译会丢节点、uber 指令多（靠分支/SER 缓解）——但**换来 SBT 只有 1 个 hit group + 完整 SER** |
| **D. 两阶段延迟命中着色** | trace 只产 hit 记录（`pos/normal/uv/bary/matID`），再**按材质/PSO 排序分桶**后分派完整材质 shader；或用 Work Graphs 自然分桶 | 业界“deferred hit shading”实践；D3D12 Work Graphs 的新样例；HDRP 的 RT-GBuffer 是它的**退化版**（不分桶、强制过 LightLoop） | 多一次 G-Buffer/记录往返（正是 HDRP 被你 Nsight 抓到的带宽）；但允许保留任意材质 shader |

关键认识：**B 和 C/D 是正交的，不是互斥。** 现代管线的典型形态是“分层”：

```
主可见 + 直接光      : raster/VBuffer + VSM/SM，全材质、全贴图
阴影 / 可见性射线    : 无材质，最多 opacity-mask（Ultra-light any-hit）
粗糙反射 / GI / 远场  : B（缓存 radiance；screen trace 兜近场）
镜面反射 / 透明 / 复杂材质近场 : C 或 D（hit lighting，uber BRDF 或分桶完整材质）
最高配               : PT + ReSTIR PT / NRC + DLSS-RR
```

---

## 三、逐项“硬 case”的业界处置

| 材质特性 | 主流做法 |
|---|---|
| **Alpha test / 树叶** | 单独编译一个只含 opacity 依赖链的 ultra-light hit shader（HDRP 现在跑的是完整材质，这是可优化点）；或把 alpha-test 几何拆到二级 BVH；`AnyHit` + `IgnoreHit` 是流水线碎片来源 → SER 重排收益最大 |
| **Deferred Decal / DBuffer** | **无法进缓存**（Lumen 明确不参与 GI）；hit lighting 里靠“把命中点投影进 decal volume + bindless decal 参数表 + cluster 剔除”重放；或离线烘进材质；屏空间后合成只对主可见有效 |
| **Hair / Fur** | 双散射近似 + LUT（Marschner/Kajiya-Kay 拟合）在 hit 里算；GI 走代理（发片/voxel）；UE Path Tracer 才有完整 hair BSDF（随机游走/多次散射） |
| **Skin / SSS** | hit 上用 pre-integrated/wrap 近似（便宜但“像塑料”）；真扩散只能在 screen-space/mesh-based 或 PT 的 random-walk 里；Lumen GI 对 subsurface 是近似 |
| **Transmission / 玻璃** | thin-surface 近似（Lumen translucency volume / surface cache 的模糊透射）；真折射要二次追踪或屏幕空间；PT 才无损，代价是 bounce 预算 |
| **Layered / 程序化 / 20+ 节点图** | 编译期翻译成有限层参数（Substrate 的 slab、Material Translator）；翻译不了的走 quality switch 简化版 / 不参与 RT；或者离线烘成参数纹理 |
| **Displacement / Nanite Tessellation** | hit 上求位移（贵）或用代理几何；Nanite 的 RT 表示本身也是简化过的 |
| **Skinned / 动态网格** | 卡片刻画不了（Lumen 靠 screen trace + 距离场）；RT 侧直接 refit/rebuild BLAS（HDRP 走的就是这条，代价是世界空间缓存失效） |
| **VT / 纹理流送** | 射线锥算显式 LOD + 把 RT 命中反馈进 VT 流送（否则 mip 选错 → cache 抖动、反射闪烁） |
| **Emissive / 自发光** | 进 RIS/ReSTIR 的光源列表或 surface cache 的 emissive 通道，与解析光统一 MIS |

---

## 四、执行层为什么收敛到 `Inline RayQuery + Bindless + SER`

你抓的 Nsight 恰好就是这个对比：

* **HDRP/SBT 模式**：`DispatchRays` → RayGen → TraceRay（SBT 查 hit group = 每材质一个 PSO）→ AnyHit 完整材质 → ClosestHit 完整材质 → 写 GBuffer → 再起一个 compute 做 decode + LightLoop。**每换一个 effect 就要换一套 raytrace shader，每换一个材质就换一个 hit group。**
* **现代模式（第三路）**：ray 变成 compute/pixel shader 里的**库调用**（`RayQuery`），没有 SBT、没有 PSO 切换、没有 raygen/miss 全链路；材质是 bindless 数据、hit shader 只有一个 uber BRDF（或 Work Graph 分桶）。于是：
  - **SER 可用**（控制流统一，重排后按 material ID / 纹理索引聚簇，缓存命中率和 SIMD 利用率上去）；
  - **光线类型可以自由混用**（同一 shader 里先阴影射线、再 GI 射线、再反射射线）；
  - **Deferred hit shading 的成本可控**（如果要保留完整材质 shader，就走 sort-and-dispatch 或 Work Graphs，而不是 HDRP 那种“统一 GBuffer + 统一 LightLoop”的硬延迟）。

UE5 的 Lumen HWRT 就是 **compute + inline ray query** 实现（`LumenHardwareRayTracing*`），不是 SBT raytrace shader —— 这本身就是“第二种架构已经赢了”的注脚。

---

## 五、2025–2026 的最新动向（把第三条路又往前推了一格）

| 技术 | 解决的是哪个约束 |
|---|---|
| **ReSTIR PT + Reconnection / GRIS** | 多 bounce 的复利 → 路径空间蓄水池重采样，“1 spp/帧”变“多候选/帧”，且仍逐 hit 求值 |
| **NRC（Neural Radiance Cache）** | 后续 bounce 的成本 → 小 MLP 拟合 $L(\mathbf{x}, \omega_o, r)$，只在 primary/浅层做真实材质求值 |
| **RTX Neural Materials（2025）** | **复杂材质图本身**：把一个多层/程序化材质离线训练成 MLP，hit shader 只跑 MLP → 解决“材质图复杂度/变体爆炸”，等价于把 C 的“并集 uber BRDF”推到“每材质神经网络” |
| **MegaLights（UE 5.5 exp）** | 直接光：ReSTIR 式随机光采样 + RT 阴影（inline ray query），不再逐 hit 遍历光 cluster |
| **Work Graphs / D3D12** | 分桶/延迟命中着色的负载均衡（D：不用 SBT 也能做“按材质分派”） |
| **RTX Mega Geometry / Nanite RT** | 几何侧：簇 BVH 增量构建，让“虚拟几何”真正进 RT |
| **DLSS-RR** | 降噪/时空重投影变成“指导”而非“修补”，缓解 1 spp 的低样本失真 |

---

## 六、收敛答案

现代引擎处理复杂材质系统的 RT，不是“给复杂材质写更快的 hit shader”，而是**四层同时降级**：

1. **表示层**：材质图在编译期被压成两种东西之一 —— **参数（Material ABI，bindless）** 或 **辐亮度（Surface Cache/Radiance Cache）**；真正 runtime 的“任意节点图”几乎不存在。
2. **执行层**：单 uber BRDF + bindless + inline ray query + SER/Work Graphs；**绝不为每个材质编译一个 SBT hit group**（HDRP 正在这条路上付税）。
3. **逼真度分层**：可见性射线只做 opacity、GI/粗糙反射查缓存、镜面/透明/近场才 hit lighting、最高配走 PT + NRC/ReSTIR PT。
4. **材质图级的 LOD**：`RayTracingQualitySwitch` / `MINIMAL_GBUFFER` / “subsurface → wrap” / “hair → dual scattering” —— 这类**艺术资产级的简化路径**是行业默认，不存在“一套材质图跑遍所有 RT 语境”。

所以你说的“第三条路”其实就是 **C + B + ReSTIR/NRC + inline RayQuery 的合流**：材质用数据（而非 shader 变体）表达、命中点成本靠缓存和重采样摊薄、几何靠虚拟化/簇 BVH、光线靠库调用而不是 SBT 全链路。HDRP 那套虚拟 GBuffer + SBT 逐材质 hit group 的问题是**四层里只做了“压平参数”半层，其余全靠蛮力**——所以落后一代的判断是成立的；而“逐 hit 材质求值”本身不会消失，只是会被压成“只在前几层 bounce、只对少数像素、只对少数材质”使用。
