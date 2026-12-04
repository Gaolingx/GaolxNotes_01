# Unity2022.3为何不支持间接DispatchRays

## 🧑‍💻 User

什么叫unity2022.3不支持 indirect DispatchRays(?

---
## 😀 默认助手 (7)

## 先说明结论

这句话的重点不在“不支持”这个词，而在于 **“indirect”指的是什么**。它的真实含义是：

> Unity 2022.3 的 ray tracing C# API **只能接收 CPU 侧直接给出的 `width/height/depth` 三个整数**；它没有“从 GPU buffer 读取 dispatch 尺寸”的入口。因此，你无法用 GPU 上算出来的数量（比如逐帧变化的光线任务数）直接发起一次 DispatchRays。

这属于**引擎抽象层缺少一个 API**的问题，和你的显卡、驱动毫无关系。你的 4090 支持 DXR 1.1 的 `ExecuteIndirect` + `DISPATCH_RAYS`，但 Unity 没有把它暴露出来。

---

## 1. “Indirect DispatchRays”本来指什么

| 层级 | 普通（direct） | 间接（indirect） |
|---|---|---|
| D3D12 / DXR | `DispatchRays(pDesc)`，尺寸来自 command list 里的常量 | `ExecuteIndirect()` + `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS`，尺寸来自 GPU buffer（**需要 DXR Tier 1.1**） |
| Vulkan | `vkCmdTraceRaysKHR` | `vkCmdTraceRaysIndirectKHR`（`VK_KHR_ray_tracing_pipeline`） |
| 用途 | 你知道要发多少条光线 | 要发多少条光线**由 GPU 决定**（culling 结果、compact 后的任务列表、screen-space 活跃像素等） |

Unity 里对应的是 `RayTracingShader.Dispatch` / `CommandBuffer.DispatchRays`，它们只有 direct 版本。

---

## 2. 2022.3 的实际 API（已查证官方文档）

```csharp
// UnityEngine.Experimental.Rendering.RayTracingShader —— 注意：整个类还在 Experimental 命名空间下
public void Dispatch(string rayGenFunctionName, int width, int height, int depth, Camera camera);

// Rendering.CommandBuffer
public void DispatchRays(RayTracingShader rayTracingShader, string rayGenName,
                         uint width, uint height, uint depth, Camera camera);
```

`RayTracingShader` 的全部成员只有 `Dispatch`、`SetAccelerationStructure`、`Set*`（各种 uniform/buffer/texture）和 `maxRecursionDepth`，**没有任何 indirect 成员**。

对比一下同一份文档里 compute 的情况，差距非常明显：

```csharp
// 有 indirect 重载 —— 常规做法
public void DispatchCompute(ComputeShader cs, int kernel, ComputeBuffer indirectBuffer, uint argsOffset);
public void DispatchCompute(ComputeShader cs, int kernel, GraphicsBuffer indirectBuffer, uint argsOffset);
// 而 DispatchRays 只有 (uint width, uint height, uint depth, Camera)
```

所以准确的说法应该是：Unity 的 RHI 里根本没有“ray dispatch 的 indirect 命令”这条通道。不仅 ray tracing 没有，Unity 至今也没有公开任何通用的 `ExecuteIndirect` API，因此 `DispatchCompute` 那条 indirect 路径也因此是**特例**，并不是一个通用能力。

<details>
<summary>顺带一个细节：因为这个限制，连校验规则都变成 CPU 侧的了</summary>

文档里写：`width, height, depth` 必须大于 0 且 $w \times h \times d \le 2^{30}$。这个校验之所以能在 CPU 上做，恰恰是因为尺寸从来不需要经过 GPU。一旦引入 indirect，这个断言就必须挪到 GPU 侧或由你自行保证。
</details>

---

## 3. 这个限制在实践中会带来哪些影响

它真正影响的是 GPU-driven 渲染管线，并不是“能不能做光追”：

- **无法缩小 dispatch 网格**：culling 后只剩 5000 条光线，你仍要按 $1920\times1080$ 发 200 万线程，绝大多数线程在第一行就 `return`。虽然早退的线程成本低，但 wave 占用和 launch 开销仍然存在，而且在次级光线、Portal、GI 探针这类“稀疏但高频”的场景里，浪费会很明显。按照每个线程执行一次 `DispatchRaysIndex` 再进行比较的方式，开销会随分辨率线性增长，和数据量无关。
- **必须回读（readback）才能使用真实数量**：如果一定要准确数字，就得 `AsyncGPUReadback` → CPU → 下一帧调用 `Dispatch`，从而引入一帧延迟和同步风险，在 VR 里基本不可用。
- **不能把多个 pass 合并成一次 dispatch**：每增加一种光线类型，就要多一次 CPU 侧 `DispatchRays` 调用和一次 RT 状态切换。

---

## 4. 可以使用的替代方案（按推荐度）

**① 全尺寸 dispatch + GPU 端早退（最简单，多数项目足够）**

```hlsl
#pragma max_recursion_depth 1
StructuredBuffer<uint> _CompactJobs;   // compute 端 stream-compaction 的结果
uint _JobCount;                        // 只有 GPU 知道
RWTexture2D<float4> _Output;

[shader("raygeneration")]
void RayGen()
{
    uint idx = DispatchRaysIndex().x;  // 仍按 CPU 给的固定网格启动
    if (idx >= _JobCount) return;      // 真实数量在 GPU 上判断
    // ... TraceRay ...
}
```

**② 改用 compute + inline ray tracing（`RayQuery`），从而使用 compute 的 indirect 能力**

这是 Unity 里实现“GPU 决定光线数量”的标准解法：compute 有 `DispatchCompute(..., indirectBuffer, argsOffset)`，而 `RayQuery` 可以在 compute 阶段做 inline 追踪。

```hlsl
#pragma kernel TraceInline
#pragma require raytracing
RaytracingAccelerationStructure _Scene;
StructuredBuffer<RayJob> _Jobs;
uint _JobCount;

[numthreads(64,1,1)]
void TraceInline(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= _JobCount) return;
    RayQuery<RAY_FLAG_CULL_BACK_FACING_TRIANGLES> q;
    q.TraceRayInline(_Scene, RAY_FLAG_NONE, 0xFF, _Jobs[id.x].ray);
    q.Proceed();
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) { /* ... */ }
}
```

```csharp
// argsBuffer 里由 compute 写进 (groupCountX, 1, 1)，CPU 完全不参与
cmd.DispatchCompute(cs, kernel, argsBuffer, 0);
```

代价：`RayQuery` 拿不到 `[shader("anyhit")]`、miss shader 调度、`TraceRay` 的完整 SBT 语义，自发光和 alpha test 需要你自己在 compute 中实现；此外，用 `SystemInfo.supportsInlineRayTracing` 判断是否可用（性质是 ray tracing 支持集，建议实测确认）。

**③ persistent threads**：固定 `numthreads`，每个线程循环消费 job buffer，把不均衡隐藏在循环中，而不是隐藏在线程网格尺寸中。

**④ 升级引擎**：指望 2022.3 补齐这个能力不现实；这块 API 至今仍在 `Experimental.Rendering` 命名空间里，多年没有新增成员。是否在更新的版本里加入了 indirect 重载，我没有查到可信依据（Unity 6 的对应文档页我这次没取到），**需要你在自己使用的版本上另行核实**，不要直接假设它有。

---

## 5. 如何理解这个结论

如果你是在论坛、issue 或 HDRP 文档里看到这句话，那么它通常是在说同一件事：**HDRP 的 ray tracing 也没有把“由 GPU 计算出的光线数”直接接入 ray dispatch**。所谓的“不支持”并不意味着“光追不可用”，而是指“光追的 launch 尺寸必须由 CPU 决定，没有 indirect 路径”。换句话说，2022.3 上的光追是**固定分辨率驱动**的，而不是**工作负载驱动**的。

如果你能说一下是在什么场景下看到这句话的（HDRP 的 RTGI、自己写的 DXR pass，还是某个 Asset），我可以给出更具体的替代方案。
