# Unity支持内联光线查询与间接派发

## 🧑‍💻 User

unity 支持inline rayquery和indirect DispatchRays吗

---
## 😀 默认助手 (7)

我已经核实过了，两部分都支持，但**引入版本不同**，而且间接派发（indirect DispatchRays）的 API 形式与很多人预期的不一样。

## 结论速览

| 能力 | 是否支持 | 起始版本 | 运行时判断 | 关键 API |
|---|---|---|---|---|
| Inline ray query（`RayQuery`） | ✅ | 2023.1（仅 compute shader）；2023.2 起所有 shader stage | `SystemInfo.supportsInlineRayTracing` | `UnityRayQuery<>.TraceRayInline()` |
| Indirect DispatchRays | ✅ | **Unity 6（6000.0）** | `SystemInfo.supportsIndirectDispatchRays` | `CommandBuffer.DispatchRays(..., GraphicsBuffer argsBuffer, ...)` / `RayTracingShader.DispatchIndirect(...)` |

两者都要求 **DXR Tier 1.1**；在 Windows 上必须使用 DX12，文档明确对应的平台是 **DX12、Xbox Series、PS5**。在 2023.2 中这两项都不存在；我按 tag 对比过 `UnityCsReference`：`2023.2.0f1` 里没有间接派发，`6000.0.0f1` 里有了。

---

<details>
<summary><b>① Inline ray query：写法、限制、平台（点击展开）</b></summary>

**Shader 侧**（Unity 官方公告给出的写法）：

```hlsl
#include "UnityRayQuery.cginc"

// 二选一：强制 DXC 编译，要求 Shader Model 6.5+
#pragma require inlineraytracing
// 或：生成两个变体（推荐，可回退到传统做法）
#pragma multi_compile _ UNITY_DEVICE_SUPPORTS_INLINE_RAY_TRACING

RaytracingAccelerationStructure g_AccelStruct;

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    RayDesc ray;
    ray.Origin = worldPos + n * 0.01f;
    ray.Direction = dir;
    ray.TMin = 0;
    ray.TMax = 1e20f;

    UnityRayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> q;
    q.TraceRayInline(g_AccelStruct, RAY_FLAG_NONE, 0xFF, ray);
    q.Proceed();

    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        uint instID = q.InstanceID();
        uint primID = q.PrimitiveIndex();
        float3x3 o2w = (float3x3)q.ObjectToWorld3x4();   // 命中点属性要自己算
    }
}
```

要点：
- 推荐使用 `UnityRayQuery`（跨平台封装），而不是原生 `RayQuery`；后者只有 DXC/DX12 定义该对象，其他平台的编译器没有这个对象或名称不同。
- 在 2023.2 及以后，ray query 可以用于**任意 shader stage**（包括 raygen、closesthit 里也能用）；在 2023.1 中只能在 compute shader 里使用。
- **没有 hit shader 会被调用**。着色、属性插值（`UnityRayTracingFetchTriangleIndices` + 顶点 buffer）、alpha test 或 cutout 都要你自己处理；官方示例里直接注明“假设全不透明，cutout 不支持”。
- C# 侧先 `SystemInfo.supportsRayTracing` / `supportsInlineRayTracing`，再用 `ComputeShader.SetRayTracingAccelerationStructure` / `CommandBuffer.SetRayTracingAccelerationStructure` / `Shader.SetGlobalRayTracingAccelerationStructure` 绑定 RTAS，然后正常 `Dispatch`。

**平台现状**：官方当时的说法是“DXR1.1 的 Windows、Xbox Series、PS5”；Vulkan / Metal 的 inline RT 仍挂在 roadmap 上投票（不同 Unity 6.x 版本情况可能变化，**以 `SystemInfo` 标志实测为准**，不要只看版本文档）。

**和 HDRP 的关系**：HDRP 内置的 RT 效果（RTAO / RTGI / RT 反射 / RT 阴影 / path tracing）走的是**传统 ray tracing pipeline**（raygen + closesthit + SBT），**没有**改成 RayQuery。RayQuery 主要服务于你自己写的 compute 或 raster shader；而且这是引擎核心 API，URP 和 Built-in 同样能用（官方示例工程就是 Built-in 的）。

</details>

<details>
<summary><b>② Indirect DispatchRays：API 签名与 args buffer 布局（点击展开）</b></summary>

Unity **没有**公开 `DispatchRaysIndirect` 这个独立方法名；间接派发是 **`DispatchRays` 的重载**：

```csharp
// CommandBuffer（延迟执行）
public void DispatchRays(RayTracingShader rayTracingShader, string rayGenName,
                         GraphicsBuffer argsBuffer, uint argsOffset, Camera camera = null);

// 立即模式
public void DispatchIndirect(string rayGenFunctionName, GraphicsBuffer argsBuffer,
                             uint argsOffset = 0, Camera camera = null);   // RayTracingShader.DispatchIndirect
```

**argv（参数）buffer 的格式**：官方文档原文说，缓冲区里就是 **3 个整数表示 dispatch 维度 width, height, depth**（`argsOffset` 是字节偏移），且要求 $width \times height \times depth \le 2^{30}$；这和 compute 的 indirect args 是同一个思路，不是 D3D12 的 `D3D12_DISPATCH_RAYS_DESC`（SBT 地址由 Unity 自己管理，你拿不到也不该填）：

```csharp
var args = new GraphicsBuffer(GraphicsBuffer.Target.IndirectArguments, 3, sizeof(uint));
args.SetData(new uint[]{ 1920, 1080, 1 });

if (SystemInfo.supportsIndirectDispatchRays)
    cmd.DispatchRays(rtShader, "RayGen", args, 0, camera);
```

典型用途就是文档里描述的 GPU-driven：compute 里根据屏幕 tile 或 ray buffer 直接写出 `width/height/depth`，再 `DispatchRays`，CPU 完全不回读。

**做不到的事**：Unity 不暴露自定义 Shader Binding Table / raygen record / 多张 SBT（DXR 1.1 的 shader table 完全由引擎生成）。如果要做完全自定义的 SBT 或 `ExecuteIndirect` 多段 raygen，只能自己写 native plugin 直通 D3D12。

</details>

<details>
<summary><b>③ 实践注意事项（点击展开）</b></summary>

- **三个能力标志要分别查**：`supportsRayTracing`（整体）、`supportsRayTracingShaders`（raygen/hit/miss 管线）、`supportsInlineRayTracing`（RayQuery）、`supportsIndirectDispatchRays`（间接派发）。不要用 `supportsRayTracing` 一个值决定全部能力。
- **平台**：Windows + DX12；Vulkan / Metal / DX11 上这些通常是 `false`（Mac 和移动端基本放弃这条路线）。
- **RTAS 管理**：`RayTracingAccelerationStructure` 有 Automatic / Manual 管理模式的差异，Unity 6 配合 RenderGraph 后行为有调整（社区里有 Manual 模式下 inline RT 失效的反馈）。用自定义 RTAS 时不要和 HDRP 自管的那套混用。
- **HDRP vs 自定义**：HDRP 会把带 `HDRenderPipeline` tag 的材质自动加入它自己的 RTAS；你自己 `AddInstance` 的 RTAS 独立构建，互不影响，但两套都要付出 BVH 构建成本。
- **版本选择**：如果只需要 inline ray query，2023.2 及以上都可以；如果需要 GPU-driven 的间接派发，就必须上 **Unity 6 (6000.0)+**。

</details>

参考来源：
- Unity 官方公告 [Inline Ray Tracing Support in 2023.2](https://discussions.unity.com/t/inline-ray-tracing-support-in-2023-2/925289)（含 pragma、`UnityRayQuery`、平台范围）
- 官方示例工程 [INedelcu/InlineRayTracingShadows](https://github.com/INedelcu/InlineRayTracingShadows)
- API 文档：`SystemInfo.supportsInlineRayTracing`、`SystemInfo.supportsIndirectDispatchRays`、`CommandBuffer.DispatchRays`（间接重载与 3×uint 布局那段描述）
- 版本核对：`Unity-Technologies/UnityCsReference` 各 tag 下的 `Runtime/Export/Graphics/RenderingCommandBuffer*.cs`、`Runtime/Export/Shaders/RayTracingShader.bindings.cs`
