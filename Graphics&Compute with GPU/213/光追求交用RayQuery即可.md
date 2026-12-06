# 光追求交用RayQuery即可

## 🧑‍💻 User

我只是需要光追单元求交点是不是用inline rayquery就行了？

---
## 😀 默认助手 (7)

总体上是对的：如果你只是想用 RT 硬件做求交，拿到命中信息后由当前的着色器自己算出颜色，那么 `RayQuery`（inline raytracing）就是更合适的选择。只有当你需要“命中后跳转到另一个 shader 去执行”这种由 SBT 驱动的模型时，才该改用 `TraceRay` + RT pipeline。

## 判断标准

| 需求 | 选型 |
|---|---|
| 阴影、AO、单根反射、碰撞与可见性查询 | `RayQuery` ✅ |
| 在已有光栅管线的 pixel 或 compute shader 里插入一次求交 | `RayQuery` ✅ |
| 想要 `t`、barycentrics、instanceID、primID、object→world | `RayQuery` ✅ |
| 递归或自适应的材质分发，上百种 hit group 由硬件调度 | `TraceRay` |
| 需要 `CallShader`、`Multi-Hit` 组、AHS 驱动的复杂 alpha 逻辑 | `TraceRay` |
| 想让驱动帮你做 payload 与 scheduling 的抗发散优化 | `TraceRay` |

关键区别在于：使用 `TraceRay` 时，交点结果是“被 commit 到 payload 里”的；使用 `RayQuery` 时，交点结果是“出现在你手里的”。后者不经过 SBT，也不产生 continuation，因此省去了大量间接跳转开销，这正是简单的求交场景下 inline 通常更快的原因。

## 最小可用代码（DXR 1.1、SM 6.5）

```hlsl
RaytracingAccelerationStructure SceneBVH : register(t0);

// 可见性查询（阴影/AO）：只关心“有没有挡住”
bool Occluded(float3 o, float3 d, float tmax)
{
    RayDesc ray = { o, 0.001f, d, tmax };

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_ABORT
           | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> q;
    q.TraceRayInline(SceneBVH, RAY_FLAG_NONE, 0xFF, ray);
    q.Proceed();                       // Abort 后一次就够
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}
```

```hlsl
// 最近命中：拿 t / 重心坐标 / 实例
struct Hit { float t; float2 bary; uint inst; uint prim; };

bool ClosestHit(float3 o, float3 d, float tmax, out Hit h)
{
    RayDesc ray = { o, 0.001f, d, tmax };

    RayQuery<RAY_FLAG_CULL_BACK_FACING_TRIANGLES> q;
    q.TraceRayInline(SceneBVH, RAY_FLAG_NONE, 0xFF, ray);

    while (q.Proceed()) { /* 非不透明三角形在此决策，见下文 */ }

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return false;
    h.t    = q.CommittedRayT();
    h.bary = q.CandidateTriangleBarycentrics();
    h.inst = q.CandidateInstanceID();
    h.prim = q.CandidatePrimitiveIndex();
    return true;
}
```

注意：**不透明三角形由硬件在 `Proceed()` 内自动 commit**，不会让 `Proceed()` 返回 `true`。所以全不透明场景里 `while (q.Proceed()) {}` 实际只转一圈，没有额外损失。只有非不透明三角形和 procedural primitive 才会返回 `true` 来要求你做出决定。

## 自己实现 any-hit 的 alpha test

这正是 `RayQuery` 替代 AHS 的常见写法：取材质的 alpha 值，再决定是 commit 还是继续往下走。

```hlsl
while (q.Proceed())
{
    uint  inst = q.CandidateInstanceID();
    float2 b  = q.CandidateTriangleBarycentrics();
    uint3 tri = TriIndexBuffer[...];          // 用 primID 取顶点
    float2 uv = InterpolateUV(tri, b);
    if (SampleAlpha(inst, uv) > 0.5f)
    {
        q.CommitNonOpaqueTriangleHit();       // 命中，结束遍历
        break;
    }
    // 否则不 commit → 自动继续找下一个候选
}
```

`CommitNonOpaqueTriangleHit()` 的开销比“命中后调用 AHS、再由 AHS 返回 `IgnoreHit()`”低不少，但它会让整个 loop 变成有 texture fetch 的发散循环，所以在 alpha-test 密集的 foliage 场景里要注意 cache 和 occupancy。

## 几个容易踩的点

- `RayQuery` 对象**只能是函数内局部变量**，不能是全局变量或 `groupshared` 变量，也不能拷贝赋值，只能以 `inout` 形式传参。
- `TMin` 建议取一个小的正数（例如 `1e-3`），不要用 0，否则会产生自相交。
- `Direction` 不需要归一化；但如果不归一化，`CommittedRayT()` 返回的就是“几个 `Direction` 长度”的缩放值，二者会一起变化。
- 拿到法线后必须用 `CandidateObjectToWorld3x4()` 转回世界空间，否则实例变换会被忽略。
- 阴影和 AO 查询一定要加上 `RAY_FLAG_ACCEPT_FIRST_HIT_AND_ABORT`，并且可以考虑加 `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` 和背面剔除，性能差距非常明显。
- 需要 DXR Tier 1.1，也就是 `D3D12_RAYTRACING_TIER_1_1`。Tier 1.0 只有 `TraceRay`。Vulkan 侧对应 `VK_KHR_ray_query` 加上 `VkPhysicalDeviceRayQueryFeaturesKHR::rayQuery`，与 `VK_KHR_ray_tracing_pipeline` 是两套独立的 feature。

<details>
<summary>Vulkan / GLSL 等价写法</summary>

```glsl
#extension GL_EXT_ray_query : require

bool occluded(vec3 o, vec3 d, float tmax) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, topLevelAS,
        gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT,
        0xFF, o, 0.001, d, tmax);
    rayQueryProceedEXT(rq);
    return rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT;
}
```

最近命中的取值函数：`rayQueryGetIntersectionTEXT(rq, true)`、`rayQueryGetIntersectionBarycentricsEXT`、`rayQueryGetIntersectionInstanceCustomIndexEXT`、`rayQueryGetIntersectionPrimitiveIndexEXT`、`rayQueryGetIntersectionObjectToWorldEXT`。

非不透明命中在 `while(rayQueryProceedEXT(rq))` 里用 `rayQueryConfirmIntersectionEXT(rq)` commit，语义与 `CommitNonOpaqueTriangleHit()` 相同。若开启了 `rayQueryPositionFetchKHR`，还可以直接 `rayQueryGetIntersectionTriangleVertexPositionsEXT` 拿到三个顶点，省掉一次 index buffer fetch。
</details>

<details>
<summary>什么时候 inline 反而会变慢</summary>

- **材质极度异构**（几十种 BRDF 塞一个 megakernel）：instruction cache 抖动 + 寄存器压力上升，可能不如 SBT 分发。缓解办法是按材质 ID 分段 / wave 内排序 / 拆成多次 dispatch。
- **超长 payload 多跳路径追踪**：RT pipeline 的硬件调度能在命中高度发散时把不同 hit group 的工作重叠起来；而 inline 的 `while` 循环会串行阻塞同一波前。
- **需要 denoiser 之前的分层 G-buffer**：inline 在 compute 里写 UAV 更自然，但如果你的渲染器本来就是 RT pipeline 架构，混用两套反而增加维护成本。

实践上主流引擎（UE5 的硬件光追、Falcor、多个 demo）都是**以 inline 为主、pipeline 只在需要复杂材质分发时保留**，所以你这个判断基本可以直接落地。
</details>

如果你的场景里后续要扩展到多跳（比如反射里再打反射），建议直接在一个 compute shader 里写成迭代循环 + 栈，不需要退回 `TraceRay`；这也是 inline 模型的优势之一。需要的话我可以帮你设计那条多跳循环的栈结构。

---
## 🧑‍💻 User

对的，rt pipeline好像是你hit中之后跳到那个shader跑sbt时候才需要

---
## 😀 默认助手 (7)

对，这就是正确的思路。有两点可以再精确一下，后面选型时有用。

## 精修一：SBT 是“查表”，不是“跑一段叫 SBT 的 shader”

命中的流程其实是硬件做一次**间接调用**：

$$
\text{hitGroupIndex} = \underbrace{\text{InstanceContributionToHitGroupIndex}}_{\text{每个实例一个，CPU 设}}
+ \underbrace{(\text{多几何体 ? GeometryIndex : 0})}_{\text{BLAS 内细分}}
$$

再乘上 record stride，加上 `DispatchRays` 里的 `ShaderBindingTableRecordOffset`，从表里取出一个 **shader record**，然后才 `jmp` 到该 record 指定的 hit group（CHS + AHS + IS 三件套）。

所以本质是：**“命中目标 + 光栅化出的重心坐标”这种运行时才知道的数据，去索引一张 GPU 端函数指针表**。等价物就是 bindless + 动态间接调用，只不过这个索引是遍历硬件替你算出来的。

## 精修二：真正值得用 pipeline 的，不是“能跳转”，而是这四条

“命中后跳到一个 shader”这件事，inline 也能做到，就是你自己写 `switch (materialID)`。SBT 的真正价值在别处：

1. **每个 hit group 有独立的寄存器预算**。inline 模式下，32 条 lane 命中 32 种材质，编译器只能把所有材质代码并进一个 megakernel，寄存器占用取所有分支的最大值，occupancy 直接被最重的那个分支拖死。用 SBT 时，每种材质单独编译、单独占用寄存器。

2. **发散交给调度器，而不是靠谓词化执行**。inline 的一个 `while (Proceed())` 循环里，同一 wave 的不同 lane 走不同材质分支时，只能串行 predication；每次重跑一遍。而 hit shader 是可以被独立调度的 invocation，硬件能把它们重新打包。

3. **ray 的状态不占你调用者的寄存器**。payload 存在 continuation 里，硬件帮你保 origin、dir、payload；inline 模式下，这些全都要在你的 shader 里保持存活。

4. **shader record 里塞得下每个材质的常量**。等价于 D3D11 的 local root signature / shader record constants，等于“免费的、无 descriptor 的 per-material 参数”。inline 模式下，你得自己开一个 `StructuredBuffer<Material>` 全局查。

反过来，SBT 的代价也很实在：GPU 端表要自己构建，并使用 32 字节对齐的 stride；RTPSO 要包含 hit group 导出，还要维护 local root signature、`DispatchRays`，以及在场景变动时重建 SBT。求个交点完全没必要承担这些。

## 容易漏的三项：SBT 也负责这些

- **Miss shader** —— inline 里就是个 `if (!hit)` 分支，零成本。
- **Any-hit shader** —— inline 里就是 candidate 循环里不 `CommitNonOpaqueTriangleHit()`，见上一轮那段 alpha test。
- **Intersection shader** —— 这条最容易以为“必须上 pipeline”。其实不是：BLAS 里的 AABB 在 inline 下会以 `CANDIDATE_PROCEDURAL_PRIMITIVE` 返回，**你自己在调用方 shader 里算球的求交**，然后 `CommitProceduralPrimitiveHit(t)`。这就是 inline 版的自定义求交。代价是求交数学在每个候选 AABB 上都在你的 shader 里跑，几何复杂时会明显比专用 IS 慢。

<details>
<summary>混合使用是常态，不是妥协</summary>

成熟的渲染器通常这么切分，而不是二选一：

| 用途 | 手段 |
|---|---|
| 阴影、AO、可见性、软阴影采样 | inline + `ACCEPT_FIRST_HIT_AND_ABORT` |
| 单跳反射 / 折射，着色简单 | inline |
| 主光线 G-buffer（材质种类爆炸） | `TraceRay` + SBT |
| 多跳路径追踪，材质极异构 | `TraceRay`（或 inline 但按材质分段 dispatch） |
| 程序化图元（毛发、隐式曲面、粒子球） | 看候选密度：稀疏→inline 自己算，稠密→IS |

两套共用同一个 acceleration structure，蓝图、BLAS 也不必重建，所以在同一个帧里混用没有架构成本，只多编译几个 PSO。

</details>

一句话记法：**inline 是“我自己在 shader 里问 BVH 要一个交点”；pipeline 是“我把射线交出去，让硬件拿交点去查表分派材质”。** 你的需求属于前者。

---
## 🧑‍💻 User

为什么有人说rt pipeline尽量少用（
rt shader里面跑完整lit时候寄存器压力大导致warp occupancy低是正常现象吗

---
## 😀 默认助手 (7)

两个问题的答案连在一起，恰好是同一件事的两面。

# 一、“尽量少用 RT pipeline”这句话的实际含义

更准确的表述是：**不要默认走 RT pipeline 模型，inline 能覆盖就上 inline，SBT 是“有明确收益时才买”的东西。** 人们说的理由大致是以下几类：

## 1. 编译器被你切断了

`TraceRay` 是一次**不可内联的间接调用**。后果：

- 光栅化阶段，编译器尚能跨阶段做常量传播、死代码消除、寄存器复用；而 CHS 是独立编译的 `lib_6_x` 导出，看不到 ray-gen 里的任何信息。
- 资源访问全走 root signature / descriptor table 的间接寻址，无法常量折叠成直接访问。
- payload 的读写是“经过内存语义”的，编译器必须假设它会被别人访问，于是活不长得能优化掉。
- 结果：hit shader 里的代码密度普遍低于同等逻辑的 compute shader。

inline 模式下，遍历和着色在同一个函数体里，编译器能把 `Proceed()` 的延迟和其他数学指令**交错排布**，这是 inline 在简单查询上快一大截的根本原因，不是“少了一次跳转”这么简单。

## 2. 延迟隐藏模型不同，而 pipeline 的需求更苛刻

| | `TraceRay`（pipeline） | `RayQuery`（inline） |
|---|---|---|
| warp 状态 | 在调用点**挂起并换出**，命中后恢复 | 原地停留，`long scoreboard` 等结果 |
| 隐藏延迟靠 | **必须有别的 warp 顶上** → 硬性依赖 occupancy | 别的 warp **或** ILP 批量发射 |
| 能否多射线重叠 | 不能，每条 `TraceRay` 都是串行屏障 | 能，多个 `RayQuery` 对象可同时在飞 |

这就构成了一个矛盾：pipeline 要求较高的 occupancy 才能隐藏遍历延迟，而 RT 着色恰恰最不容易给出较高的 occupancy（见第二部分）。**低 occupancy + pipeline = 两面都差**；低 occupancy + inline 还能靠一次发 4~8 个查询把延迟填满。

## 3. AHS 让遍历的快速路径失效

一旦几何体挂了 any-hit shader，`RAY_FLAG_ACCEPT_FIRST_HIT_AND_ABORT` 用不了，遍历必须为每个候选都做一次 invocation + 状态保存与恢复。阴影和 AO 这类查询本来是 RT 里最便宜、量最大的部分，一旦使用 AHS，开销就会明显上升；这也是很多人把 alpha-test 几何单独拆 BLAS、用 inline 自己做 candidate 循环的原因。

## 4. SBT 与 RTPSO 的工程成本

这部分虽然不算性能问题，但实际使用时会带来很多麻烦：

- SBT 的 32 字节对齐、`InstanceContributionToHitGroupIndex` 维护、多几何体偏移；场景增删实例就要重建表。
- **RTPSO 排列组合增多**：hit group × 材质数 × 宏定义，编译时间和 PSO cache 体积都会迅速增大，进而引起首帧卡顿（这是很多项目把 pipeline 换成 inline 的直接原因）。
- Vulkan 侧更麻烦：还要 `vkGetRayTracingShaderGroupHandlesKHR` 抓 handle、自己拼 buffer、再做 shader group 偏移，出错时几乎没有报错信息。
- `DispatchRays` 是全局 launch，没法像 compute 那样按 tile 精细调度。

## 5. 厂商的实际建议

NVIDIA、AMD、Intel 三家在 GDC 和文档里的口径基本一致：**阴影、AO、单跳反射、可见性、稀疏查询 → 用 inline；只有在材质高度异构且着色很重、或需要多命中或可调用着色器时，pipeline 才更划算。** 所以“尽量少用”更接近“别把它当默认选项”，并非“它不好”。

pipeline 真正不可替代的场合只有四个：**异构重着色的寄存器隔离、专用 IS、Multi-Hit payload、CallShader。**

# 二、寄存器压力大、warp occupancy 低 —— 完全正常，而且往往该接受

## 这是 RT 的固有矛盾

RT 着色的两个本质特征方向相反：

- **需要的 live state 极多**：位置、法线、切线、UV、重心坐标、材质 ID、t、多个 SH/光照累加器，再套一层阴影查询。跑完整 PBR + 多光源循环，128~200 个寄存器非常正常。
- **工作负载极度发散**：相邻 lane 命中不同材质、不同光源集合、不同缓存行。

而 occupancy 的公式并不宽容（NVIDIA 每 SM 65536 个 32-bit 寄存器，最多 64 warps）：

$$
\text{warps/SM} = \min\left(64,\ \left\lfloor \frac{65536}{32 \cdot R} \right\rfloor\right)
$$

| 每线程寄存器 $R$ | warps/SM | 占理论上限 |
|---|---|---|
| 64 | 32 | 50% |
| 96 | 21 | 33% |
| 128 | 16 | 25% |
| 160 | 12 | 19% |
| 255 | 8 | 12.5% |

（实际还要扣掉驱动预留、按 8 个一组对齐。RDNA 的寄存器模型不同，但趋势一致。）

**所以“128 寄存器 → 25% occupancy”是数学必然，不是 bug。** 一个完整着色的 CHS 想留在 64 寄存器以内，基本只能靠把功能拆碎。

## 但真正该看的不是 occupancy

`achieved occupancy` 是个容易误导人的指标。该看的是：

- **warp stall reason 分布**——`long scoreboard`（等遍历/等纹理）占比高是 RT 的宿命；如果是 `LG throttle`、`MIO throttle`，说明是内存子系统堵了，加 occupancy 才有用。
- **是否有 local memory / spill**。这是关键分界线：

> **低 occupancy + 零 spill** ≫ **高 occupancy + 大量 spill**。

因为选项只有两个：寄存器不够，要么**降 occupancy**，要么**溢出到 local memory**；后者每次访问都是 L1/L2 往返，而且 RT 的发散访问下 local 命中率极差。所以预算 128~160 寄存器、25% occupancy、无溢出，是 RT 着色器的**健康状态**，不是病态。

- **rays in flight / RT core 利用率**。RT 硬件是按整个 GPU 的 in-flight 射线来饱和的，不是按 SM 的 warp 数。

## 降低寄存器压力的实用手段（按性价比排序）

<details>
<summary>展开：8 条具体做法</summary>

1. **把 CHS 拆成两段：CHS 只算 G-buffer 写 UAV，完整光照留给 deferred/compute 后处理。**
   这是投入产出比最高的一招，也是绝大多数商业引擎的实际做法。CHS 从 200 寄存器降到 60 以内，光照在 occupancy 友好的 compute 里跑，还能顺便做光源剔除。

2. **开启真正的 16-bit 类型**：`-enable-16bit-types`（SM 6.2+）+ `half`/`min16float`。UV、法线、权重、SH 这类量能用 `half` 就用，两个 half 塞一个寄存器，通常能省 20~30 寄存器。注意：不开这个开关，`min16float` 可能仍按 32 位分配，等于白写。

3. **缩短 live range**，别让编译器“帮你保存”。典型反例：算完重心坐标后立刻插值出所有属性，然后却把重心坐标活着带进整个光照循环。用完即弃，或者干脆重算一次（插值比一次 local 溢出便宜得多）。

4. **在源级别手动控制寄存器分配**：DXC 的 `-maxrregcount=N` 配合观察是否产生 spill，逐步试出最小可行值。

5. **拆光照循环**：多光源循环里只保留累加器和当前光源的少量参数；避免把“所有可见光源的索引数组”整段拉进寄存器。

6. **`[branch]` / `[flatten]` 要慎用**。`flatten` 会把两个分支的寄存器都要一份、live range 取并集；RT 里材质分支几乎总是发散的，该 `branch` 就 `branch`。

7. **wave 级早退**：`if (WaveActiveAnyTrue(lightAffects))`。RT 里 lane 之间常高度不相关，但对“整波都不需要这次阴影查询”的情况，能一次性砍掉一轮遍历。

8. **在 CHS 里打阴影用 inline `RayQuery` 而不是嵌套 `TraceRay`。** 递归深度 ≥ 2 会让 payload 和 ray stack 落内存，代价远大于 inline。

</details>

## 回到你上一个问题

这也解释了为什么“只求交点就该用 inline”：inline 让你能在一个 warp 内**先发 N 个查询再多路复用结果**，从而在低 occupancy 下依然把遍历延迟填住；而 `TraceRay` 把“能不能填住延迟”完全外包给了 occupancy，偏偏 RT 着色给不出高 occupancy。两个约束夹在一起，就是那句话的由来。
