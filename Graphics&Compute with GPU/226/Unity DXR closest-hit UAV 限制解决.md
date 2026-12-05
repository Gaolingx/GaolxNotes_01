# Unity DXR closest-hit UAV 限制解决

## 🧑‍💻 User

Unity 的 DXR 管线不允许材质 RayTracing pass 的 closest-hit 写 UAV，如何解决？

---
## 😀 默认助手 (7)

## 先说结论

Unity 禁止材质 RayTracing pass 的 closest-hit 写 UAV 是**有意设计的约束**，不是 bug，所以不要试图“绕过限制”，而应该**把写操作移出 hit shader**。有三条可用的路径，按推荐度排序：

1. closest-hit 只写 payload → **后续 compute pass 写 UAV**（HDRP 自己的做法）
2. 绕开材质 pass，**自建 `RayTracingShader`，把 UAV 写放进 raygen**
3. **DXR 1.1 Inline Ray Tracing（`RayQuery`）在 compute 里做**，compute 写 UAV 完全不受限

---

## 一、为什么这里会被禁止

材质 pass（ShaderLab 里 `Tags{"LightMode"="RayTracing"}` 或 Shader Graph 的 Ray Tracing master node）会被 Unity 编译进 HDRP 的 ray tracing library，成为某个 hit group 的 closest-hit。它受到三重约束：

| 约束 | 具体表现 |
|---|---|
| **payload 契约是固定的** | HDRP 只认 `RayIntersection`（`t` / `instanceID` / `primitiveIndex` / `barycentrics` / flags，按 uint 打包）。closest-hit 唯一合法的输出通道就是这个 payload |
| **同一个 hit group 被多个 ray type 复用** | 阴影、反射、GI、AO 共用同一份材质 RT 代码，而 shadow ray 用的是极简 payload（甚至走 any-hit）。closest-hit 里的副作用会被阴影射线一并触发，结果不可预测 |
| **绑定模型只给 raygen 留了 UAV 槽** | hit group 阶段暴露的只有 SRV / CB / 加速结构 + payload。HLSL 语法上可能编得过去，但运行时要么被裁剪，要么写入不生效，要么报 UAV binding 缺失 |

一句话概括设计意图：**hit shader 必须是无副作用（side-effect free）的纯函数，只负责“填 payload”**。

---

## 二、三条解法

### 方案 A：payload 只带索引 + 后续 compute 写 UAV（推荐，也是 HDRP 的做法）

思路是把 closest-hit 压缩成“只回传定位信息”，真正的写入放到 trace 之后的 compute pass。

```
DispatchRays  →  HitBuffer (RT, payload 落盘)  →  Compute Pass  →  RWTexture / RWStructuredBuffer
```

closest-hit 里只保留这些：

```hlsl
// 材质 pass 里的 closest-hit（不含任何 UAV 写）
void ClosestHit(inout HitPayload p, in BuiltInTriangleIntersectionAttributes attr)
{
    p.t           = RayTCurrent();
    p.instanceIdx = InstanceIndex();      // 注意：hit shader 里是 InstanceIndex()，不是 InstanceID()
    p.primIdx     = PrimitiveIndex();
    p.bary        = attr.barycentrics;
    // 不写 UAV，不做循环，不 TraceRay
}
```

然后 compute 里用 `instanceIdx` 去查你构建 RTAS 时维护的 `StructuredBuffer<InstanceData>` 反查材质，再写 UAV：

```hlsl
[numthreads(8, 8, 1)]
void ResolveHits(uint3 tid : SV_DispatchThreadID)
{
    HitPayload p = _HitBuffer[tid.xy];
    if (p.t < 0) return;
    InstanceData inst = _InstanceTable[p.instanceIdx];
    // 这里随便写 UAV，完全合法
    _OutAlbedo[tid.xy]   = inst.albedo;
    _OutObjectId[tid.xy] = inst.objectId;
}
```

要点：
- `InstanceIndex()` 是 hit shader 里能拿到的 **TLAS slot**（`InstanceID()` 只在 raygen / intersection 中有效），所以你必须自己维护 `InstanceID → 材质/数据` 的映射表，HDRP 内部也是这么做的
- payload 别塞材质数据，DXR 的 payload 通常只有 **32 字节（8 个 dword）**，塞爆会静默截断

---

### 方案 B：自建 `RayTracingShader`，把写操作放 raygen

如果你不需要走 HDRP 的材质管线（自定义效果、粒子追踪、体素化、photon mapping 之类），最干净的做法是自己掌控 raygen——**raygen 写 UAV 是允许的**，closest-hit 继续当纯函数。

```hlsl
// MyRays.raytrace
#pragma raytracing MyRayGen

RaytracingAccelerationStructure _RTAS : register(t0);
RWStructuredBuffer<uint>        _OutHits  : register(u0);
RWTexture2D<float4>             _OutColor : register(u1);
RWStructuredBuffer<uint>        _HitCounter : register(u2);

struct HitPayload { float t; uint instanceIdx; uint primIdx; float2 bary; };

[shader("raygeneration")]
void MyRayGen()
{
    uint2 idx = DispatchRaysIndex().xy;
    uint2 dim = DispatchRaysDimensions().xy;
    if (any(idx >= dim)) return;

    RayDesc ray;
    ray.Origin    = _WorldSpaceCameraPos;
    ray.Direction = /* 由 idx 生成 */ 0;
    ray.TMin      = 0.001;
    ray.TMax      = 1e27;

    HitPayload p = (HitPayload)0;
    p.t = -1;
    TraceRay(_RTAS, RAY_FLAG_CULL_BACK_FACING_TRIANGLES, 0xFF, 0, 1, 0, ray, p);

    // ✅ 所有副作用都在 raygen 里
    if (p.t > 0.0)
    {
        uint slot;
        InterlockedAdd(_HitCounter[0], 1, slot);
        _OutHits[slot] = (p.instanceIdx << 16) | (p.primIdx & 0xFFFF);
    }
    _OutColor[idx] = p.t > 0.0 ? float4(1, 0, 0, 1) : float4(0, 0, 0, 1);
}

[shader("closesthit")]
void MyClosestHit(inout HitPayload p, in BuiltInTriangleIntersectionAttributes attr)
{
    p.t           = RayTCurrent();
    p.instanceIdx = InstanceIndex();
    p.primIdx     = PrimitiveIndex();
    p.bary        = attr.barycentrics;
    // ❌ 这里什么都不写
}
```

C# 侧：

```csharp
var rtas = new RayTracingAccelerationStructure();
foreach (var r in renderers)
    rtas.AddInstance(r, subMeshIndex: 0, instanceMask: 0xFF);
rtas.Build();                                   // 场景变动时要重建

rtShader.SetAccelerationStructure("_RTAS", rtas);
rtShader.SetBuffer(0, "_OutHits",   hitsBuffer);   // passId 对应 #pragma raytracing
rtShader.SetBuffer(0, "_HitCounter", counterBuffer);
rtShader.SetTexture(0, "_OutColor", targetRT);

cmd.DispatchRays(rtShader, "MyRayGen", (uint)w, (uint)h, 1, camera);
```

注意 `SetBuffer` 的首参是 **`#pragma raytracing` 那个入口的 passId**，传错会静默无效。

---

### 方案 C：DXR 1.1 Inline Ray Tracing（`RayQuery`）在 compute 里做

这是“想要在命中点直接写 UAV”最直接的方案——compute shader 里写 UAV 没有任何限制，也不需要 DispatchRays / hit group。

```hlsl
#pragma kernel CSMain
RaytracingAccelerationStructure _RTAS;
RWTexture2D<uint4> _OutIds;

[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID)
{
    RayDesc ray = /* ... */;

    RayQuery<RAY_FLAG_CULL_BACK_FACING_TRIANGLES> q;
    q.TraceRayInline(_RTAS, RAY_FLAG_NONE, 0xFF, ray);
    while (q.Proceed()) { }          // 同步推进到 committed 命中

    uint4 res = uint4(0xFFFFFFFF, 0, 0, 0);
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        res.x = q.CommittedInstanceID();
        res.y = q.CommittedPrimitiveIndex();
        res.zw = asuint(q.CommittedTriangleBarycentrics());
        // ✅ compute 里写 UAV，随便写
    }
    _OutIds[tid.xy] = res;
}
```

代价与前提：
- 需要 **DXR 1.1 硬件**（RTX 20 系 / RX 6000 系及以上）
- 需要 SM 6.5 编译目标 + 你所用 Unity 版本对 `RayQuery` 的支持（不同版本开启方式不同，可能是 `#pragma require` 或某个 keyword，以版本文档为准）
- 失去 hit group 的材质抽象，所有材质分支得自己在 compute 里做 → 适合“自定义数据结构 + 大量随机写”的场景，不适合复用 HDRP 的 PBR 材质

---

## 三、选型对照

| 你的目标 | 选 |
|---|---|
| 只想在 trace 结果里附加几个自定义字段、ID buffer、debug 输出 | **A**（改动最小，和 HDRP 兼容） |
| 需要复用 HDRP 材质做自定义效果（材质 G-buffer 之类） | **A**（HDRP 的 deferred material shading 就是这个结构） |
| 完全自定义管线：粒子/体素/稀疏体积/photon | **B** |
| 命中后要做发散循环、大量随机原子累加 | **C**（或 B + raygen 累加） |
| 想在 any-hit 里写 | **做不到**。any-hit 连 payload 都不能写，比 closest-hit 更严 |

---

<details>
<summary><b>四、几个容易踩的坑（展开）</b></summary>

1. **payload 32 字节上限**：`float3 + float + uint + uint + float2` 已经 24 字节，再塞就截断。材质属性一律通过 `instanceIdx` 反查表拿，不要在 payload 里传。
2. **`InstanceIndex()` vs `InstanceID()`**：closest-hit / any-hit 里只有 `InstanceIndex()`（TLAS slot）；`InstanceID()` 只在 raygen 和 intersection shader 中可用。搞混会导致所有实例查到同一个材质。
3. **RTAS 生命周期**：`RayTracingAccelerationStructure.Build()` 后实例变动需要 `UpdateInstanceTransform` 或重建；每帧重建在大量实例时是明显开销。
4. **ray mask 与 `RAY_FLAG`**：阴影射线一般用 `RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH`，如果你的自定义 hit group 依赖完整的 closest-hit 逻辑，注意别被这个 flag 提前终止。
5. **Shader Graph 路径**：Ray Tracing master node 本身没有 UAV 输出口，只能输出到 payload 字段——所以用 Shader Graph 时方案 A 几乎是唯一选择。
6. **变体/关键字**：材质 RT pass 依赖 HDRP 的 Ray Tracing 支持开关，`#pragma raytracing` 的代码在未启用平台会被剥离；跨平台构建时记得加 `#ifdef` 保护，避免打包失败。
7. **不要用非确定性写入绕过**：即使在 closest-hit 里“看起来写进去了”，由于多 ray type 复用，阴影阶段的写入会污染结果，表现为间歇性花屏——这类 bug 极难定位，宁可改架构。

</details>

---

**一句话回答**：把 closest-hit 降级成“纯 payload 填充器”，真正的 UAV 写在 raygen（自建 `RayTracingShader`）或 trace 之后的 compute pass 里；若要彻底摆脱这条约束，用 DXR 1.1 的 `RayQuery` 在 compute shader 内联做射线求交。
