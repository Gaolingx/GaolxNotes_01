# Inline RayQuery Bindless间接光线追踪着色管线

## 🧑‍💻 User

使用ASCII画图讲解下inline rayquery+bindless+DispatchRaysIndirect的rthit shading pipeline

---
## 😀 默认助手 (7)

# Inline RayQuery + Bindless + DispatchRaysIndirect 的 RTHit 着色管线

先对齐一下术语：这里的 "RTHit shading" 我理解为 **命中后做完整着色的那一层**（DXR 里是 Closest-Hit Shader，Vulkan 里是 closest-hit stage）——下面所有图都以它为交汇点。

## 一、三件事各管一段（先建立心智模型）

| 组件 | 解决什么 | 生效位置 | 依赖 |
|---|---|---|---|
| `DispatchRaysIndirect` | 让 RT 的 launch 尺寸 / SBT 地址 **由 GPU 决定**，CPU 不参与 | 命令层 | DXR Tier 1.1 |
| Bindless（SM6.6 `ResourceDescriptorHeap[]`） | 去掉 per-pass / per-material 的绑定，用 **整数索引** 直接寻址描述符 | 着色器取值层 | SM6.6 或 descriptor-indexing |
| Inline `RayQuery` | 在 **任意 shader 里内联** 追光线，无 SBT 间接跳转、无递归栈 | 着色器控制流层 | SM6.5 / `GLSL_EXT_ray_query` |

一句话：**Indirect 决定"跑多少线程"，Bindless 决定"线程能摸到哪些资源"，RayQuery 决定"线程内部怎么追次级光线"。三者正交，可以自由组合。**

---

## 二、全局管线 ASCII

```text
CPU 侧（一帧只有 4 条 Dispatch，无 per-draw 绑定）
═══════════════════════════════════════════════════════════════════
 (1) Dispatch( TLASBuildCS,   [N] )     → 产出 TLAS   → bindless slot 0
 (2) Dispatch( CullSetupCS,   [M] )     → 写 RayWorklist  +  IndirectArgs
 (3)         DispatchRaysIndirect( argsVA )   ← 宽度/SBT 地址全在显存里
 (4) Dispatch( DenoiseCS,     [T] )     → 降噪 / 合成
═══════════════════════════════════════════════════════════════════
```

```text
GPU 侧
                                 argsVA
                                    │
        ┌───────────────────────────▼───────────────────────────┐
        │ IndirectArgs UAV（由 (2) 在显存里写好）               │
        │   Width  = 132894     ← GPU 数出来的，CPU 不知道      │
        │   Height = 1                                          │
        │   Depth  = 1                                          │
        │   RayGen/Miss/HitGroup SBT 地址 + stride              │
        └───────────────────────────┬───────────────────────────┘
                                    │  UAV barrier
                                    ▼
                        DispatchRaysIndirect
                                    │ 硬件展开 Width×Height×Depth 个线程
                                    ▼
        ┌─────────────────────────────────────────────┐
        │  RayGen                                      │
        │    i   = DispatchRaysIndex().x               │
        │    ray = RayWorklist[i]        ← bindless    │
        │    TraceRay( TLAS, …, ray )                  │
        └───────────────────┬─────────────────────────┘
                            │ 硬件 BVH 遍历（TLAS→BLAS→primitive）
                 ┌──────────┴───────────┐
              miss                     hit
                 │                      │
                 ▼                      ▼
          Miss shader        ┌──────────────────────────┐
          天空 / 环境光      │ SBT 查表选 HitGroup      │
                 │           │   IS  →  AHS  →  CHS     │
                 │           └────────────┬─────────────┘
                 │                        ▼
                 │        ╔════════════════════════════════════════╗
                 │        ║  CHS = RTHit Shading（本文重点）        ║
                 │        ║  A. 属性插值 P / N / UV                ║
                 │        ║  B. bindless 取材质与贴图              ║
                 │        ║  C. 直接光：shadow ray → RayQuery       ║
                 │        ║  D. 间接光：AO/反射 → RayQuery          ║
                 │        ║  E. bindless 写 UAV 输出               ║
                 │        ╚════════════════╤═══════════════════════╝
                 │                         │
                 └────────────┬────────────┘
                              ▼
                   G-Buffer / 光照结果 UAV
                              │
                              ▼
                   (4) DenoiseCS → Post
```

---

## 三、组件 A：`DispatchRaysIndirect`

### 1. 它在显存里读什么

```c
struct D3D12_DISPATCH_RAYS_DESC {           // 共 96 字节，放在 DEFAULT 堆 buffer 里
/* +0  */ D3D12_GPU_VIRTUAL_ADDRESS RayGenerationShaderRecordStartAddress;
/* +8  */ UINT64                      RayGenerationShaderRecordSizeInBytes;
/* +16 */ D3D12_GPU_VIRTUAL_ADDRESS MissShaderTableStartAddress;
/* +24 */ UINT64                      MissShaderTableSizeInBytes;
/* +32 */ UINT                        MissShaderTableStrideInBytes;
/* +40 */ D3D12_GPU_VIRTUAL_ADDRESS HitGroupTableStartAddress;
/* +48 */ UINT64                      HitGroupTableSizeInBytes;
/* +56 */ UINT                        HitGroupTableStrideInBytes;
/* +64 */ D3D12_GPU_VIRTUAL_ADDRESS CallableShaderTableStartAddress;
/* +72 */ UINT64                      CallableShaderTableSizeInBytes;
/* +80 */ UINT                        CallableShaderTableStrideInBytes;
/* +84 */ UINT                        Width;      /* ★ GPU 可写 */
/* +88 */ UINT                        Height;     /* ★ */
/* +92 */ UINT                        Depth;      /* ★ */
};
```

### 2. 为什么非要 indirect

```text
 传统 DispatchRays(1920,1080,1)              GPU-driven
 ────────────────────────────                ──────────────────────────────
 2,073,600 个 RayGen 线程                     CullSetupCS 压缩
 其中大量线程第一件事就是 miss/return          → activeRays = 132,894
                                              → args.Width = 132894
  
 想省线程只能 CPU 回读计数再发命令              → DispatchRaysIndirect(args)
 → CPU/GPU 同步，帧延迟 +1，无法做 GPU 驱动    → 一条命令，零回读
```

### 3. SBT 也可以被 GPU 换

```text
 IndirectArgs.Width        = 132894
 IndirectArgs.MissTable    = SBT_Outdoor.MissTable   ← 同一个 buffer 里改指针
 IndirectArgs.HitGroup     = SBT_Outdoor.HitGroup      就能切材质组/切 debug 视图
 IndirectArgs.RayGenRecord = SBT_Outdoor.RayGen
```

一个 Args 缓冲里放 **多套 SBT 描述**，CS 只改 8 字节地址 → 一次 dispatch 用不同 shader 组合。

---

## 四、组件 B：Bindless 的索引链

核心是 **"字符串（绑定）→ 整数（索引）"**，让 shader 里没有 `register(t0)`：

```text
 TLAS 命中（InstanceID 是硬件给的 16bit）
    │
    ▼
 InstanceBuffer[ InstanceID() ].matIdx          ← 一个 uint32
    │
    ▼
 MaterialBuffer[ matIdx ]                       ← StructuredBuffer<Material>
    ├── albedoSlot  : uint32   ──┐
    ├── normalSlot  : uint32   ──┤  这些是"槽位号"，不是资源
    ├── ormSlot     : uint32   ──┤
    ├── baseColor   : float3     │
    └── roughness   : float      │
                                 │
    ┌────────────────────────────┘
    ▼
 ResourceDescriptorHeap[ albedoSlot ]           ← SRV 描述符
    │  硬件在 TMU 里解引用（这才是 bindless 的本质）
    ▼
 Texture2D 实体
```

堆布局（整帧只 `SetDescriptorHeaps` 一次）：

```text
 Global Bindless Heap
 ┌───────┬─────────────────────────────────────────────────┐
 │ slot  │ 内容                                             │
 ├───────┼─────────────────────────────────────────────────┤
 │  0    │ SRV  TLAS                                       │
 │  1    │ SRV  RayWorklist                                │
 │  2    │ SRV  InstanceBuffer                             │
 │  3    │ SRV  MaterialBuffer                             │
 │  4    │ SRV  VertexBuffer / IndexBuffer                 │
 │  5    │ SRV  G-Buffer (albedo)                          │
 │  6    │ SRV  G-Buffer (normal+depth)                    │
 │  7…K  │ SRV  全部贴图（albedo/normal/orm/emissive）     │
 │ K+1…  │ UAV  输出 / 降噪中间缓冲                         │
 └───────┴─────────────────────────────────────────────────┘
        ▲
        └── shader 里靠整数下标访问，无需任何绑定
```

```hlsl
// 没有任何 register(tN) / register(bN)
RaytracingAccelerationStructure TLAS = ResourceDescriptorHeap[0];
StructuredBuffer<Instance>      Inst = ResourceDescriptorHeap[2];
StructuredBuffer<Material>      Mats = ResourceDescriptorHeap[3];

Instance I = Inst[InstanceID()];
Material M = Mats[I.matIdx];

Texture2D    albedo = ResourceDescriptorHeap[M.albedoSlot];
SamplerState samp   = SamplerDescriptorHeap[M.sampSlot];
float3 base = albedo.SampleLevel(samp, uv, 0).rgb * M.baseColor;
```

> ⚠️ 关键点：索引在 warp 内发散时，硬件会为每个不同索引各取一次描述符。这既是 bindless 的威力，也是它的代价——纹理随机采样会打散 TMU 一致性。

---

## 五、组件 C：Inline `RayQuery` 状态机

```text
                     q.TraceRayInline( TLAS, flags, mask, rayDesc )
                                    │
                                    ▼
                          ┌───────────────────┐
                          │     INITIAL       │
                          └─────────┬─────────┘
                                    │ q.Proceed()
                    ┌───────────────┴───────────────┐
                true│                               │false
                    ▼                               ▼
        ┌──────────────────────────┐      ┌──────────────────────┐
        │   CANDIDATE FOUND        │      │ 读取最终结果         │
        │  ┌────────────────────┐  │      │ q.CommittedStatus()  │
        │  │ NonOpaqueTriangle  │  │      │  = COMMITTED_*       │
        │  │ ProceduralPrimitive│  │      │  或 NOTHING_HIT      │
        │  └────────────────────┘  │      └──────────────────────┘
        └───────┬──────────┬───────┘
       Commit   │          │  Abort() / 不 commit
                │          └──────────► 回到 q.Proceed()
                ▼
        ┌───────────────────────┐
        │ COMMITTED （终态）    │  之后只能读 CommittedTriangle*，
        │ 不可再 Proceed        │  或读取 CommittedRayT
        └───────────────────────┘
```

与 `TraceRay` 的对照：

```text
 TraceRay() 路径                         RayQuery 路径（内联）
 ──────────────────────────────          ────────────────────────────────
 RayGen                                  RayGen / CHS / CS / PS
   └► [SBT 查表，间接跳转]                  └► q.TraceRayInline()
        └► IS  ─► AHS  ─► CHS                   └► while (q.Proceed())
             └► 可递归 TraceRay                       └► 你自己的 if/else
                                                          （alpha test、
 ✔ 动态分发、硬件管递归栈                                   程序化求交）
 ✔ 通用、字段齐全                        ✔ 无 SBT 跳转、可被编译器内联优化
 ✘ SBT 间接跳转 / 指令缓存不友好          ✔ 结果直接落寄存器，无栈
 ✘ 每级 hit 一个独立 shader 入口          ✘ 不可递归；透明/程序化要你手写
                                         ✘ 寄存器压力大 → 占用率下降
```

---

## 六、合体：RTHit Shading（CHS 内部）

这里是三件套真正交割的地方——**用 bindless 取材质，用 RayQuery 追次级光**：

```text
 CHS( 命中属性 H, 材质索引来自 InstanceID )
   │
   ├─[1] 属性插值
   │      P, N, T, UV, dPdx  ←  来自 AHS 的 Attributes + CommittedTriangleBarycentrics
   │      切线坐标系 TBN 就位
   │
   ├─[2] ★ Bindless 取材质（一行搞定，无状态切换）
   │      I = Inst[InstanceID()];  M = Mats[I.matIdx];
   │      albedo  = ResourceDescriptorHeap[M.albedoSlot];
   │      normalT = ResourceDescriptorHeap[M.normalSlot];
   │      rm      = ResourceDescriptorHeap[M.ormSlot];
   │
   ├─[3] 生成 BSDF（材质类型是 M.bsdfType，switch 或间接调用）
   │      f_r = EvalBSDF(M, N, T, V, L)
   │
   ├─[4] ★ 直接光循环：shadow ray 用 RayQuery
   │      for (light in Lights) {
   │          RayQuery q;                                  ← 每线程一个
   │          q.TraceRayInline(TLAS,
   │                RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH
   │              | RAY_FLAG_FORCE_OPAQUE,
   │                0xFF, shadowRay(P+N*eps, L));
   │          while (q.Proceed()) { /* 空转到底 */ }       ← 只问"有没有挡"
   │          vis = (q.CommittedStatus() == COMMITTED_NOTHING_HIT) ? 1 : 0;
   │          L_out += vis * f_r * NdotL / pdf;
   │      }
   │
   ├─[5] ★ 间接光：AO / 反射 也用 RayQuery（不递归 TraceRay）
   │      RayQuery r;
   │      r.TraceRayInline(TLAS, RAY_FLAG_NONE, 0xFF, reflRay);
   │      while (r.Proceed()) {
   │          if (r.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
   │              float a = AlphaAt(r, M.albedoSlot);      ← bindless 取 alpha
   │              if (a > 0.5) r.CommitNonOpaqueTriangleHit();
   │              else         r.Abort();
   │          }
   │      }
   │      if (r.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
   │          indirect = ReprojectOrGbufferFetch(r.CommittedTriangleBarycentrics());
   │
   └─[6] 输出（bindless UAV 下标 = DispatchRaysIndex()）
          Output[DispatchRaysIndex().x] = color;
```

**为什么 CHS 里偏用 RayQuery 而不是再 `TraceRay`：**

- 次级光线（shadow / AO）语义上就是"有没有挡 / 最近距离"，不需要完整 hit group 分发；
- 省掉一次 SBT 间接跳转 + 一层独立 shader 的寄存器上下文；
- 编译期可内联到 CHS，DXC 能把 `ACCEPT_FIRST_HIT_AND_END_SEARCH` 优化成一次硬件遍历就返回；
- 不会引入递归深度，`maxTraceRecursionDepth = 1` 就够。

---

## 七、GPU 时间轴与同步

```text
 GPU 单队列时间轴 ─────────────────────────────────────────────────────►

 [TLAS Build CS]──┐
                  │ UAV barrier (TLAS 写→读)
 [CullSetupCS]────┼──┐
                     │ UAV barrier  ★ 必须！args 由 GPU 写、GPU 读
                     ▼
              [DispatchRaysIndirect]
                     │
                     ▼
              [DenoiseCS] ──► [Post]

 注：DispatchRaysIndirect 的 args 是普通 buffer，不像 ExecuteIndirect 那样
     强制 INDIRECT_ARGUMENT state；但写入→读取之间必须有 UAV barrier，
     否则驱动/验证层会报竞态（部分驱动还会额外要求显式 state 转换）。
```

---

## 八、最小骨架代码

```hlsl
// ─── Setup CS：GPU 侧决定一切 ───────────────────────────────
[numthreads(64,1,1)]
void CullSetupCS(uint3 tid : SV_DispatchThreadID)
{
    uint n = 0;
    // …在 worklist 里压缩出真正要追的光线…
    if (tid.x == 0) {
        DispatchArgs args = ArgsBuffer[0];      // 从 CPU 初始化好的模板拷
        args.width  = g_ActiveRayCount;         // ★ 同样走 bindless 读
        args.height = 1;
        args.depth  = 1;
        ArgsBuffer[0] = args;                   // 之后 UAV barrier
    }
}

// ─── RayGen：只做"取活 + TraceRay" ──────────────────────────
[shader("raygeneration")]
void RayGen()
{
    StructuredBuffer<RayJob> jobs = ResourceDescriptorHeap[1];
    RayJob j = jobs[DispatchRaysIndex().x];
    RayDesc r = MakeRay(j.origin, j.dir);
    TraceRay(ResourceDescriptorHeap[0], RAY_FLAG_NONE, 0xFF, 0, 0, 0, r, j.payload);
}

// ─── CHS：RTHit shading 本体 ───────────────────────────────
[shader("closesthit")]
void RTHit(inout Payload p, in Attributes a)
{
    float2 uv = a.uv;
    Material M = Mats[Inst[InstanceID()].matIdx];              // bindless
    Texture2D alb = ResourceDescriptorHeap[M.albedoSlot];      // bindless
    float3 base = alb.SampleLevel(SamplerDescriptorHeap[M.sampSlot], uv, 0).rgb;

    // 次级光线：inline ray query，无 SBT
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(ResourceDescriptorHeap[0], RAY_FLAG_FORCE_OPAQUE,
                     0xFF, ShadowRay(a.P, a.N));
    while (q.Proceed()) {}
    float vis = q.CommittedStatus() == COMMITTED_NOTHING_HIT ? 1.0 : 0.0;

    p.color = base * vis * DirectLight(a.N) + IndirectAO(a.P, a.N);
}
```

```cpp
// ─── CPU 侧：一帧只有这些 ────────────────────────────────────
cmd->SetDescriptorHeaps(1, &gBindlessHeap);   // 一次，后面全是索引
cmd->Dispatch(cullSetup);
cmd->ResourceBarrier(uavBarrier(ArgsBuffer)); // ★
cmd->DispatchRaysIndirect(ArgsBuffer->GetGPUVirtualAddress());
cmd->Dispatch(denoise);
```

---

<details>
<summary><b>九、常见坑（点开）</b></summary>

1. **RayGen SBT 表只有一条记录**，`stride = sizeof(record)`，`size = stride`；写错这里典型的症状是"画面全黑但无报错"。
2. **alpha test 必须自己处理**：一旦用了不带 `RAY_FLAG_FORCE_OPAQUE` 的查询，`CANDIDATE_NON_OPAQUE_TRIANGLE` 分支里 **不 commit 就等于透明**。想省事就直接 `RAY_FLAG_FORCE_OPAQUE`，把 alpha test 前移到像素级或阴影用几何近似。
3. **`CommitNonOpaqueTriangleHit()` 之前**先读 `CandidateTriangleBarycentrics()` 算 UV，commit 之后再读是未定义顺序。
4. **`CommittedStatus()` 只在 `Proceed()` 返回 false 后**才有意义。
5. **`DispatchRaysIndirect` 要求 Tier 1.1**；`RayQuery` 也是 Tier 1.1。Tier 1.0 卡只能走 `TraceRay`。
6. **bindless 索引最好包一层 `NonUniformResourceIndex`**（unbounded array 写法时尤其必须；SM6.6 堆索引由编译器处理，但 warp 内发散照样打散 TMU）。
7. **寄存器压力**：CHS 里塞 RayQuery 循环会让 occupancy 掉一大截。shadow ray 用 `ACCEPT_FIRST_HIT_AND_END_SEARCH`，一次 `Proceed()` 就结束，别写成通用循环。
8. **args buffer 对齐**：8 字节对齐；放 DEFAULT 堆 + 允许 UAV，别用 UPLOAD（GPU 写不了）。
9. **不要在同一帧既 indirect 又 CPU 回读计数**，那就失去了 indirect 的全部意义。

</details>

<details>
<summary><b>十、Vulkan 对照（点开）</b></summary>

| D3D12 | Vulkan |
|---|---|
| `DispatchRaysIndirect(argsVA)` | `vkCmdTraceRaysIndirectKHR`（struct 内联）/ `vkCmdTraceRaysIndirect2KHR`（整块 desc 在显存，最贴近 D3D12 语义） |
| `D3D12_DISPATCH_RAYS_DESC` | `VkTraceRaysIndirectCommandKHR` / `VkTraceRaysIndirectCommand2KHR`（需 `bufferDeviceAddress`） |
| `ResourceDescriptorHeap[i]` | descriptor indexing（`runtimeDescriptorArray`）+ `VK_EXT_descriptor_buffer` 拿裸设备地址更彻底 |
| `RayQuery<FLAGS>` | `rayQueryEXT` + `rayQueryInitializeEXT / rayQueryProceedEXT / rayQueryGet*` |
| `ExecuteIndirect` + `DISPATCH_RAYS`（DXR 1.2） | 无等价物：Vulkan 不支持在间接命令缓冲里发 TraceRays |
| RT 结果写 UAV | 同样，注意 `VK_KHR_ray_tracing_maintenance1` 的 ray tiling 对移动 GPU 很有用 |

</details>

---

**一句话收尾**：`DispatchRaysIndirect` 把"发多少光线"交给 GPU，Bindless 把"每条光线能摸到什么"压成一个整数，Inline RayQuery 把"这条光线之后还要追什么"内联进同一个 shader——三者叠起来的效果是 **一个 CS 驱动的、零绑定的、单层递归的 RT 着色器图**，CPU 一帧只需要敲四条 Dispatch。

---
## 🧑‍💻 User

不过这套东西确实很依赖引擎的基建支持还有硬件尤其是驱动层面（vk我还得先担心一手bug

---
## 😀 默认助手 (7)

完全同意，而且这三件事的"基建税"差了好几个数量级。先把它们拆开看，你会发现问题不在"RT"，而在**引擎有没有为 GPU-driven + 无绑定设计过**。

## 一、三件套的真实依赖栈

```text
shader 里看起来只是几行：
   ResourceDescriptorHeap[matIdx]      DispatchRaysIndirect(args)      q.TraceRayInline(...)
            │                                    │                              │
            ▼                                    ▼                              ▼
 ┌───────────────────────┐        ┌────────────────────────┐      ┌──────────────────────┐
 │ 描述符池 alloc/defrag │        │  Pass Graph 支持        │      │  TLAS 生命周期管理    │
 │ RHI handle → uint32   │        │  "GPU 决定 extent"      │      │  build/refit 调度     │
 │ 材质系统整数化         │        │  args buffer 的 UAV     │      │  instance ↔ ECS 同步 │
 │ GPU 时间线式槽位回收   │        │  barrier 语义           │      │  scratch buffer 池    │
 │ 越界索引检测/验证      │        │  SBT 管理器 + 多套 SBT  │      │  feature chain 启用   │
 └───────────┬───────────┘        └───────────┬────────────┘      └──────────┬───────────┘
             │                                │                              │
             ▼                                ▼                              ▼
      ★★★ 最贵（月级）              ★★ 中等（周级）                ★ 最便宜（天级）
      且和引擎耦合最深              且只在你要 TraceRay 时才要       且**可以完全绕开 SBT**
```

关键结论只有一句：**`RayQuery` 让 SBT 整套基建变成可选项**。DXR 里 `DispatchRays` 逼你造 RTPSO + SBT + shader identifier 对齐那一堆；而 compute + inline ray query 只要 TLAS。你要是先担心驱动，这条路的暴露面小一个数量级。

## 二、成本 / 收益分布

```text
                 收益高
                    ▲
   RT 阴影/AO        │  ① CS + RayQuery 阴影/AO/单次反射   ┃  ③ 完整 DispatchRays + SBT + CHS
   材质 bindless     │     1~2 周 · 零 SBT · 风险最小        ┃     数月 · 引擎改造 · 驱动面最大
                    │ ─────────────────────────────────────╂────────────────────────────────
                    │  ② Bindless 材质表 retrofit          ┃  ④ DispatchRaysIndirect
                    │     数周 · 但它是 ①③④ 的公共前置      ┃     SBT 就绪后只需几天
                 收益低 └──────────────────────────────────────────────────────────────►
                          成本低                                        成本高
```

注意 ② 的位置很别扭：它收益不算爆炸，却是另外三个的公共前置。所以**只要决定走 RT，bindless 就得先做**，绕不过去。

## 三、建议的落地阶梯（每级都能单独上线、单独关掉）

```text
 L0  光栅 + CSM + SSGI                        ← 永远保留的 fallback，不删
  │
  ├─ L1  TLAS + Compute + RayQuery            ← 只做 shadow / AO / 单次反射
  │        不需要：RayGen、SBT、RTPSO、DispatchRaysIndirect
  │        需要：  TLAS 管理、feature chain、能读 instance data
  │        ⇒ 吃掉大部分视觉收益，同时把"驱动会不会炸"的赌注压到最小
  │
  ├─ L2  Bindless 材质表（顺带 raster 也受益）
  │
  ├─ L3  RayGen + SBT + DispatchRays          ← 只有当你确实需要
  │        程序化几何 / callable / 每材质独立 CHS / 多级 hit 时才上
  │
  └─ L4  CHS 内嵌 RayQuery + DispatchRaysIndirect   ← 最后再拿 GPU-driven
```

还有一句很实用的：**想要 GPU-driven 的收益，`DispatchIndirect` + RayQuery 就能拿到九成**，根本不用碰 `DispatchRaysIndirect`——后者的独特价值只有"GPU 换 SBT"，而那恰恰是你最不需要的东西。

## 四、Vulkan 的雷区（你担心得对）

Vulkan 的 RT 表面比 D3D12 大，因为 D3D12 把很多东西替你定死了：

| 雷区 | 表现 | 缓解 |
|---|---|---|
| `shaderGroupBaseAlignment` / `shaderGroupHandleSize` SBT 对齐 | 全黑、乱跳 shader、只在某厂商崩 | 严格按 `VkPhysicalDeviceRayTracingPipelinePropertiesKHR` 算 stride，SBT buffer 打 `SHADER_BINDING_TABLE_BIT_KHR` |
| `vkCmdTraceRaysIndirect2KHR` | 只有 `VK_KHR_ray_tracing_maintenance1` 才有，驱动覆盖窄 | 主路径用 `vkCmdTraceRaysIndirectKHR`（struct 内联），indirect2 当加速 |
| descriptor indexing 组合位 | `UPDATE_AFTER_BIND` + `PARTIALLY_BOUND` + `VARIABLE_DESCRIPTOR_COUNT` 任意两两组合都可能出错 | 开 robustness2 `nullDescriptor`，越界给白/黑而不是崩 |
| `VK_EXT_descriptor_buffer` | 和 GPU 侧 AS write 混用时偶发错乱 | 先不上，用普通 descriptor set 的 binding=0 unbounded array 过渡 |
| AS build/refit on GPU timeline | refit 连续多帧后 BVH 质量退化、剔除变慢 | 每隔 N 帧 full rebuild；scratch 走 `minAccelerationStructureScratchOffsetAlignment` |
| DXC → SPIR-V 降级 | `RayQuery` 在循环/warp 发散里编译出的代码诡异 | `spirv-val` 卡 CI，固定 DXC 版本，加 golden image 回归 |
| 移动/分块 GPU | ray query 慢到不可用 | 用 `VK_KHR_ray_tracing_maintenance1` 的 ray tiling，或直接 L0 |

真正救命的不是"我读懂文档"，而是 **VVL + GPU-AV + 多厂商 CI 的 golden image**。GPU-assisted validation 能把 bindless 越界索引直接抓出来——这是 bindless 唯一的可调试性来源，否则你面对的就是"某个材质偶尔黑一下"。

## 五、症状 → 病因速查

```text
症状                             最可能的病因
────────────────────────────────────────────────────────────────────────
贴图随机闪黑 / 材质错位          bindless 槽位在 GPU 还没用完时就被复用
                                 → 槽位回收必须跟 GPU 时间线，不是跟帧号
全黑、无 validation 报错         SBT stride/size 算错；shader 没进 SBT
RT 结果和光栅对不上              TLAS 里的 transform 和 instance buffer 不同步
                                 → refit 时忘更新 instance 描述
某些厂商崩溃 / 某些卡编译失败    device 创建时 feature chain 没逐级 query
                                 (AS → ray_query → descriptor_indexing)
只有开了 indirect 才有噪点       args buffer 少了 UAV barrier（layout 转换不够）
性能断崖                          RayQuery warp 内索引发散 + 没有
                                 ACCEPT_FIRST_HIT_AND_END_SEARCH
```

## 六、给你的实操建议

1. **别把三件套当一个决策**。它们是三个独立可开关的 feature，做成三条 cvar 链路：`r.RT.Mode=0/1/2`、`r.Bindless=0/1`、`r.RT.Indirect=0/1`。
2. **先上 L1（compute + RayQuery 阴影/AO）**，用一周验证你最担心的那批硬件/驱动到底行不行——这比先造 SBT 再发现某驱动崩要便宜得多。
3. **bindless 的槽位生命周期**是这套东西真正的 bug 温床，和 RT 无关。先把它做对（GPU 时间线回收 + 越界兜底），后面全都顺。
4. **`DispatchRaysIndirect` 放到最后**，而且要接受一个现实：它带来的复杂度（SBT 多套常驻 + GPU 写指针 + 调试时不知道跑了多少线程）经常大于它省下的那点线程开销。很多项目做了 GPU-driven RT，最后还是回到"CPU 知道尺寸 + `DispatchIndirect`"。
5. 保留 **L0 光栅路径**永远可跑。这既是 fallback，也是你在驱动炸了那一版能立刻发补丁的底气。

<details>
<summary><b>如果引擎 RHI 层还没有这些概念，改造的真正顺序（点开）</b></summary>

```text
 第 1 步  Descriptor 池 + 稳定资源 ID
            └─ 这是根，其它全建在它上面；也顺手治好 raster 的绑定开销

 第 2 步  Barrier/依赖系统加 "indirect args" 语义
            └─ 让 pass graph 知道 "A 写 args，B 以 indirect 读"

 第 3 步  Pass Graph 支持运行期 extent
            └─ 现在多数引擎的 pass 是 CPU 定尺寸的，这是硬约束

 第 4 步  TLAS/Instance 管理（和 ECS 对齐，双缓冲）

 第 5 步  SBT 管理器（只有 L3 需要）
            └─ 和 PSO 耦合、和热重载冲突，是引擎侧最脏的一块
```

工作量排序基本就是 1 ≫ 5 > 2 ≈ 3 > 4。所以**先做 1 和 4 就能跑通 L1**，5 可以无限期推迟。

</details>

总之你的直觉没错：这套管线在纸面上很优雅，落地时 80% 的痛苦来自引擎基建和驱动一致性，只有 20% 来自"光线追踪算法"本身。真要把风险压到最低，就是**用 RayQuery 这条路把 SBT 从需求列表里删掉**——删掉一个子系统，比调试一个子系统便宜得多。

---
## 🧑‍💻 User

这套 pipeline 的核心思想是：**用 Compute Shader 中的 Inline RayQuery 完成 BVH traversal 和 hit identification，再通过 Bindless Material System 获取完整材质资源，最后利用 DispatchRaysIndirect 将需要复杂 hit shading 的 ray 工作动态转交给传统 RT Pipeline。**

它实际上是在尝试把传统 RT Pipeline 拆成两个阶段：

1. **Traversal / Classification：** Compute Shader 自主控制射线遍历、筛选和任务生成。
2. **Hit Shading：** Ray Generation / Closest Hit Shader 负责复杂的材质求值。

这样可以避免让所有射线都进入庞大的 RT Shader Pipeline，同时保留传统 Hit Shader 的完整材质表达能力。

---
我的理解对吗？

---
## 😀 默认助手 (7)

## 结论：骨架是对的，收益归因和代价要修正三处

你的分阶段结构成立，而且它就是 **"GPU-driven raster" 那套思路搬到 RT 上**——合法性没问题。但有三处叙述会把后续设计带偏。

```text
 光栅 GPU-driven:  CS 剔除 ──► 压缩 DrawArgs ──► ExecuteIndirect(DrawIndexed) ──► VS/PS
 RT  GPU-driven:  CS 遍历 ──► 压缩 RayJob  ──► DispatchRaysIndirect          ──► RayGen/CHS
                    ↑ 结构完全同构
                    ↑ 唯一的不对称：光栅里被剔除的实例彻底不花钱；
                      RT 里被"保留"的射线要在阶段 2 重新遍历一次
```

这个不对称，就是你整套设计的成本中心。

---

## 修正一：CHS 的独占能力不是"材质表达力"

**同一份材质求值代码，放进 Compute Shader 一样能跑。** bindless 让贴图和参数都能取到，CS 里没有任何东西阻止你写满 PBR + 次表面 + 清漆。所以"保留传统 Hit Shader 的完整材质表达能力"这句话是不成立的——你并没有多得到表达力。

CHS 真正**独占**的只有三样：

| 能力 | 说明 | CS 能否替代 |
|---|---|---|
| **SBT 动态派发** | 每材质一个独立 entry point，硬件间接跳转，无 uber-shader 分支 | ❌ 不能（HLSL/SPIR-V 没有函数指针；只能 switch，编译器会炸寄存器） |
| **程序化几何**（IS + AHS） | 交给硬件遍历回调你的求交代码 | ❌ 不能（RayQuery 里要你手写，且不能参与 BVH 排序） |
| **硬件管理递归栈** | 任意深度 TraceRay | ⚠️ 不能，但你也应该避免递归 |

所以正确表述是：**保留"动态派发 + 程序化几何"能力，而不是"材质表达力"**。这个区别很关键——它意味着你还有第三条路（下面分支 B），不一定非要进 RTPSO。

---

## 修正二：重复遍历的税，以及你要选哪条分支

你的描述隐含了：阶段 1 已经拿到完整命中信息 → 阶段 2 再 `TraceRay` 一次来进入 CHS。**第二次遍历会把阶段 1 的结果全部丢弃重新算一遍**（同一根射线、同一棵 TLAS，结果必然相同）。

税不是 "2× 总成本"，精确地说是：

$$
\text{额外成本} = \alpha \cdot R \cdot c_t
$$

其中 $R$ 是总射线数，$\alpha$ 是需要完整着色的比例，$c_t$ 是单次遍历成本。**只多付"遍历"，不重付"着色"**——阶段 1 可以刻意做得很瘦（不算插值、不算切线、不采样贴图）。

三条可选分支：

```text
 ┌ 分支 A（你描述的）
 │  CS/RayQuery: 完整遍历 + 命中 → 分类 → worklist
 │       └─► DispatchRaysIndirect → RayGen → TraceRay（再遍历一次）→ CHS
 │  得：完整 CHS 语义（动态派发 / 程序化几何 / 递归）
 │  付：α·R·c_t 的重复遍历
 │
 ├ 分支 B（延迟着色，只遍历一次）
 │  CS/RayQuery: 遍历 + 命中 → 写 RT-G-Buffer（instID/primID/bary/UV/材质ID）
 │       └─► 按材质桶流压缩 → 每桶 DispatchIndirect → 材质着色 CS
 │  得：零重复遍历；材质代码能和 raster 的 deferred 着色器共用
 │  付：失去 SBT 动态派发，回到"每桶一个 shader"或 uber-shader
 │
 └ 分支 C（阶段 1 不遍历）
    CS: 只按"射线来源"分类（射线类型 / 源头材质 / 屏幕区域 / 距离上界）
         └─► 决定进不进 RTPSO → DispatchRaysIndirect → 真正的 TraceRay
    得：无重复遍历，分类极便宜
    付：分类精度有限，只能用它已经知道的信息
```

**分支 A 的缓解手段很有限**：可以用 `InstanceInclusionMask` 把实例分成 8 组，让第二次遍历在 TLAS 层剪掉大部分——但只有 8 个 bit，且 BLAS 内部遍历才是大头。现实收益大概 10~40%，治不了根。

---

## 修正三：真正的收益来源是 **occupancy 解耦 + 重排**

这是你叙述里最值钱但没点出来的东西：

```text
 混在一个 RTPSO 里：
   影子射线(1000 万根, 只问有没有挡)  ┐
   反射射线(10 万根, 全套 PBR + 虚拟贴图) ┘ 同一 pipeline
                    │
                    ▼
   寄存器分配取最坏情况（材质 shader 200+ regs）
   → 整个 pipeline 的 occupancy 被材质 shader 拖死
   → 那 1000 万根便宜射线也是低 occupancy 在跑
```

```text
 拆开之后：
   阶段1 瘦 CS  (≈40 regs, 高 occupancy)  ← 1000 万根影子射线跑得很爽
   阶段2 重 CHS (≈200 regs, 低 occupancy) ← 只有 10 万根进来
                    │
                    ▼
   各自按自己的最坏情况分配寄存器，互不拖累
```

另外两个常被忽略的收益：

- **重排/分桶**：阶段 1 可以按材质、实例、距离排序，让阶段 2 的描述符访问和 TMU 采样变得**一致**。这在 RTPSO 内部做不到——你无法控制硬件遍历产生的命中顺序。这是 bindless 的收益能被放大的关键。
- **降级边界**：第二阶段可以整体关掉（换近似着色），这是上一轮聊的驱动风险的实际保险丝。

---

## 什么时候值得拆：一个判据

设 $\beta = c_{sbt} + c_s$（进入 CHS 的总开销），$c_{\text{cls}}$ 为分类成本（含一次遍历），$\gamma \ge 1$ 为 occupancy 惩罚因子：

$$
T_{\text{all}} = R\big(c_t + \gamma\beta\big), \qquad
T_{\text{split}} = R\big(c_{\text{cls}} + \alpha\gamma\beta\big) + \alpha R\,c_t
$$

拆分的条件是 $T_{\text{split}} < T_{\text{all}}$，即：

$$
(1-\alpha)\,\gamma\beta \;>\; c_{\text{cls}} + \alpha c_t
$$

因为 $c_{\text{cls}} \ge c_t$，必要条件是：

$$
\gamma\beta \;>\; c_t \cdot \frac{1+\alpha}{1-\alpha}
$$

代入几个数看：

| $\alpha$（需完整着色的比例） | 需要满足 |
|---|---|
| 0.1 | $\gamma\beta > 1.22\,c_t$ |
| 0.3 | $\gamma\beta > 1.86\,c_t$ |
| 0.5 | $\gamma\beta > 3.0\,c_t$ |
| 0.9 | 几乎不可能划算 |

**判据：$\alpha$ 小 + 材质着色比遍历重得多 → 值得拆。** 典型成立场景就是次级射线（影子/AO/GI）占绝大多数、反射和透射占很少。如果连主射线都进这套（$\alpha = 1$），那就是纯亏一次遍历。

---

## 真正的设计工作在于 classifier

`needs_full_shading()` 这个函数才是这套架构的灵魂，也是你唯一能创造价值的地方：

| 分类依据 | 判"够用近似"的条件 | 替代做法 |
|---|---|---|
| 命中是否在屏内 | 是 | **从 G-Buffer 反投影直接取色**（最有效的一条） |
| 命中距离 | 远 | 用 probe / IBL / 球谐 |
| 材质类别 | 纯漫反射、无贴图 | 预积分辐照度 |
| 粗糙度 | 高粗糙 | 预过滤立方体贴图 |
| 历史收敛 | 帧间变化小 | 复用上帧（ReSTIR 类） |
| 屏幕空间 | 邻域已有相似射线结果 | 屏幕空间复用 |

"打到屏幕内已着色表面就反投影"这一条通常能干掉 50%+ 的 CHS 需求，比任何底层优化都值钱。

---

## 一个必须提前避开的地雷

**两个阶段的求交语义必须逐位一致**，否则 worklist 会包含"阶段 2 认为根本没命中"的射线 → 丢射线 → 黑像素/闪烁：

```text
 阶段1: TraceRayInline(RAY_FLAG_FORCE_OPAQUE)   ← 为了快，跳过 alpha test
         → 叶子几何算命中 → alpha=0.2 → 其实不该命中
         → 塞进 worklist
 阶段2: TraceRay(不带 FORCE_OPAQUE) → CHS 里 alpha test → 判定穿透
         → 继续遍历 → 最终 miss → 什么都没写
         ⇒ 这根射线的像素就是黑的
```

必须对齐的项：`RAY_FLAG_*`、`InstanceInclusionMask`、是否走程序化几何、alpha test 阈值、以及 **TLAS 在两次调用的同一帧内不可变**。

---

## 修正后的完整图

```text
                     ┌──────────────────────────────────────────┐
  阶段 1 (Compute)    │ 瘦 shader · 高 occupancy · 无 RTPSO       │
                     │                                          │
   for ray in RayList:                                        │
       q.TraceRayInline(TLAS, CHEAP_FLAGS, mask, ray)          │
       while (q.Proceed()) {}                                 │
       hit = {status, instID, primID, bary, t}                │
                     │                                          │
       if (needs_full_shading(hit, ray))   ← ★ 设计核心        │
            append(Worklist, ray + hit)      ← 为了语义一致      │
       else                                                │
            shade_cheap(hit) → Output                            │
                     └───────────────┬──────────────────────────┘
                                     │ 流压缩计数 + UAV barrier
                                     ▼
                     DispatchRaysIndirect(args)   ← 只负责"发多少"
                                     │
                     ┌───────────────▼──────────────────────────┐
  阶段 2 (RTPSO)     │ 重 shader · 低 occupancy · SBT 动态派发    │
                     │  RayGen: job = Worklist[DispatchRaysIndex]│
                     │          TraceRay(...)  ← 再遍历一次       │
                     │  CHS   : 完整材质求值                     │
                     └───────────────┬──────────────────────────┘
                                     ▼
                                  Composite
```

---

## 一句话

你的理解**架构层面正确**（这就是 GPU-driven 思路的 RT 版本），但要把三句话改掉：

1. ~~"保留完整材质表达能力"~~ → **"保留 SBT 动态派发与程序化几何能力"**（表达力 CS 本来就有）
2. ~~"避免所有射线进入庞大 RT Shader Pipeline"~~ → **"让便宜射线以高 occupancy 跑在瘦 CS 里，只让少数重射线进入低 occupancy 的 CHS"**（收益是 occupancy 解耦，不是遍历量）
3. 补上代价项：**额外成本是 $\alpha R c_t$ 的重复遍历**，所以这套只在 $\alpha$ 小、且着色远重于遍历时划算；若不满足，走分支 B（RT-G-Buffer + 材质桶间接派发，只遍历一次）。

顺带一句：这个架构的自然演化终点是 **Work Graph**——把"分类→着色"做成单次 dispatch 内的 producer/consumer，省掉参数缓冲和往返，也顺手消掉第二次遍历。但那样就彻底离开 RTPSO 了，是否值得取决于你有多依赖程序化几何。
