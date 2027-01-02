# 光追AnyHit打断问题的业界方案

## 🧑‍💻 User

说起来anyhit在alphatest这种材质上反复打断光追pipe的问题现在大家都咋解决的

---
## 😀 默认助手 (7)

先给出结论：目前行业里的主流做法是让 alpha test 不再以 AHS（any-hit shader）的形式在 traversal 中反复触发，然后把问题分成两条路：能改造资产时，就把 cutout（alpha 镂空裁剪）状态交给硬件处理，其中 OMM 是主线；不能改造的部分，就通过几何、光栅化或 LOD 降级来绕开这个问题。“把 AHS 写快点”本身只能算补丁。

## 先弄清问题本质（为什么“打断 pipe”特别疼）

- 不绑定 AHS 时，traversal 全程在固定功能单元里完成：候选命中→深度比较→只保留最近的一个，不需要回到 SM。
- 一旦绑定 AHS，每个**候选命中**都要挂起 traversal、启动 AHS、等它返回 `IgnoreHit` 或接受后，再恢复遍历。代价 = 遍历挂起/恢复的延迟 + 调度 + divergence；而且候选命中数随 alpha 几何的“层层叠叠”线性上涨（树叶、树冠、栅栏、草）。
- 附带问题：AHS 里不能使用隐式导数（只能 `SampleLevel(0)` / `Load`）、每个命中要走一次 hit group 的 SBT 记录和根参数、和 CH 在同一个 PSO 里资源预算彼此牵连。

所以减少 AHS 调用次数，比优化 AHS 本身重要一个数量级。

## 全景

| 路线 | 做法 | 代价 / 局限 | 现状 |
|---|---|---|---|
| **Opacity Micromap** | 把 alpha 烘成每三角的 opaque/transparent/unknown 位图，硬件在 traversal 里直接查表，只有 unknown 才调 AHS | 需烘管线、增 AS 内存、静态几何限定 | DXR 1.2 / `VK_EXT_opacity_micromap`，NVIDIA 阵营事实标准 |
| **拆干净 + opaque flag** | per-geometry `OPAQUE`、删全透明三角形、opaque/cutout 分 BLAS | 改资产/管线，几乎没有画面损失 | 任何项目都该先做 |
| **远景/阴影降级** | `RAY_FLAG_FORCE_OPAQUE`、阴影代理网格、距离 LOD | 画面近似 | 标配 |
| **几何化 alpha** | alpha→mesh、叶形 mesh card、程序化叶子/草 + intersection shader 里测 alpha | 面数/内存涨，适合近景 | 植被 hero 资产常见 |
| **混合光栅** | 植被阴影走带 alpha test 的 shadow map / VSM；cutout 光栅进 G-buffer，RT 只管 opaque | 混合管线复杂度 | 大量项目实际这么干 |
| **降低单次 AHS 成本 + 调度** | 极简 AHS、bindless、SER / 硬件 TSU / ray sorting | 只缓解，不减调用数 | 标配 |
| **lazy alpha test** | 不绑 AHS，在 CH 里测 alpha，不合格就便宜地重打一发 | 密集时最坏 $O(N)$ 次重遍历 | 兜底/过渡 |

## 1. 主流答案：Opacity Micromap（OMM）

- 机制：每个三角形做 0–4 级细分（$4^4=256$ 个子三角），用 alpha 贴图 + cutoff 烘出三态（opaque / transparent / unknown）并 attach 到 BLAS。traversal 时 RT core 用重心坐标查表：opaque 直接当作不透明，transparent 直接跳过，只有 unknown 才回退到 AHS。
- 效果：把“每个候选一次 AHS”压成“只有 unknown 微三角才调一次”，剩下那点 AHS 调用不再压在 traversal 热路径上。NVIDIA 这边从 Turing 起的 RTX 全系可用；Alan Wake 2 这类标题是早期样板。
- 支持面：DXR 1.2 和 `VK_EXT_opacity_micromap`；实际落地目前以 NVIDIA 为主，AMD/Intel 的驱动支持要查，主机（RDNA）这边目前没有，所以主机项目的答案基本是后面几节那些。
- 历史经验：它只是“把 AHS 压到很少”，不是消灭；叶子卡片 alpha 高频、三角形又大时 unknown 比例可能不低。

<details>
<summary>OMM 的细节和坑（点开）</summary>

- **cutoff 是烘进去的**：改阈值或换 alpha 贴图要重烘；一般一个材质一个 cutoff。
- **静态限定**：OMM 挂在 BLAS 上，蒙皮、UV 动画、顶点动画、动态 LOD 都不能用；通常做法是静态 LOD 挂 OMM，动态部分继续 AHS 或几何化，别指望每帧重建。
- **格式**：1/2/4 bit 的 Opaque/Transparent/Unknown 编码（含“保留/未知”槽位），细分级别越高 unknown 越少、内存越大——这是 per-asset 要调的旋钮。
- **成本**：AS build 时间和内存都涨（植被密集场景几十 MB 级不稀奇），所以基本是离线烘、随资产走。
- **和几何 flag 互斥**：标了 `OPAQUE` 的几何不能挂 micromap；用 `FORCE_OPAQUE` 的 ray 也无视 micromap。
- **阴影射线同样受益**：shadow ray 走到 opaque 区域直接终止。
- 工具链：Agility SDK / DXR spec 有格式和 bake 参考，主流引擎和中间件也陆续有 bake 库；也可以自研（本质是三角形 UV→贴图采样→写状态，不难，难在管线接得干净）。
</details>

## 2. 在不上 OMM 时，也能获得大部分收益的预处理

- **per-geometry `OPAQUE` flag**（`D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE` / `VK_GEOMETRY_OPAQUE_BIT_KHR`）：不透明的部分别挂 AHS。
- **删掉全透明三角形**：烘资产时把 alpha 恒低于阈值的三角形删掉，或者把它塌缩掉；alpha 恒为 1 的三角形归到 opaque。植被卡片上大量“死区”。
- **分 BLAS / instance**：把 opaque 和 cutout 拆开（TLAS 里分开挂）。这既能帮助 traversal 提前剪枝，也能让 AHS 的 SBT 记录更集中。
- **LOD 降级**：远景直接 `RAY_FLAG_FORCE_OPAQUE` / `gl_RayFlagsOpaqueEXT`（字面意思：跳过所有 AHS，把 cutout 当实体），或者给植被做“不透明低模剪影”代理；阴影射线通常走代理即可。
- **阴影射线标准写法**：`RAY_FLAG_SKIP_CLOSEST_HIT_SHADER | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH`（Vulkan 侧 `gl_RayFlagsTerminateOnFirstHitEXT`）——不跳过 AHS，但接受的命中立刻结束遍历。
- **两个变体**：`CULL_OPAQUE` / `CULL_NON_OPAQUE` 把一次 traversal 拆成两趟（先 opaque 拿到 $t$，再拿 $t_{max}=t$ 打 cutout 那趟），适合 opaque 密集、cutout 稀疏的场景；也有人把 opaque 和 cutout 放两个 BLAS 这么干，代价是两趟遍历，需要实测。
- **量化基线**：先跑一版全部 `FORCE_OPAQUE` 的版本和正常版对比，用 PIX / Nsight 的 any-hit invocation 计数看 AHS 到底花多少——这一步能告诉你该投入多少精力。

## 3. 完全不用 AHS 的方法

- **几何化**：离线把 cutout 烘成真几何（“alpha→mesh”），或者直接用叶形 mesh card（多几个三角形换掉一张 alpha 图）。面数、内存都会增加，但 RT 侧完全干净。
- **程序化 primitive**：叶子、草、栅栏用一个 AABB + intersection shader，把 alpha 检查放进 intersection 里，不合格就不调用 `ReportHit()`——不产生 candidate hit，自然没有 AHS。代价是放弃硬件三角遍历，只适合特定图元。
- **阴影代理**：每个植被资产做一个 2–3 个三角形的不透明 silhouette 代理，阴影和远景用它。
- **混合光栅**：`cutout` 阴影走光栅化 shadow map / VSM（带 alpha test），光追只做 opaque；或者主视角 cutout 光栅进 G-buffer。很多画面里你根本看不出区别。
- **SDF/距离场类软件光追**：它们基本直接把 cutout 当实体，天然没有这个问题——因为本来就不精确。
- **lazy alpha test（兜底）**：cutout 几何标 OPAQUE、不绑 AHS，在 closest hit 里测 alpha，失败就偏移重打：

```hlsl
// 前提：该几何在 BLAS 里标了 OPAQUE，不绑 AHS
[shader("closesthit")]
void CH_AlphaTest(inout Payload p, in Attributes a)
{
    if (SampleAlpha(a.uv) < gCutoff)      // nearest / point sample（AHS/CH 都没有隐式导数）
    {
        float t = RayTCurrent();
        RayDesc r = RayDesc(WorldRayOrigin() + WorldRayDirection() * (t + kEps),
                            0.0, WorldRayDirection(), gTMax - (t + kEps));
        TraceRay(gScene, gRayFlags, gMask, r, ...);   // 需要开 recursion；或改用 RayQuery 循环
        return;
    }
    p.color = Shade(a);
}
```

  优点：调用次数从“每候选”变“每射线 1 次 CH + 偶尔重打”。缺点：重打是从 BVH 根节点重新开始遍历，密集穿叶子的场景（尤其阴影射线）最坏 $O(N)$，比 AHS 的“挂起再继续”还贵；所以要清楚它只适合稀疏场景或过渡期。

## 4. AHS 用都用了，把单次成本和打断的代价压下去

- **AHS 写得极简**：nearest/point、fp16、单通道 alpha、别在 AHS 里做 triplanar 之类的 UV 计算（UV 预烘或顶点里带）、阈值用 specialization constant。
- **SBT / 根参数瘦身**：bindless 取贴图，空 local root signature，别每次 AHS 都取一堆常量。
- **占用率**：AHS 的 occupancy 会被同一个 PSO 里最重的 shader 拖累；有的项目给阴影射线单独做一套瘦 PSO，值得用 occupancy/SASS 看一眼。
- **divergence 调度**：NVIDIA Ada 的 SER（DXR 1.2 的 `HitObject`/`ReorderThread` 那一套）、Intel 的硬件线程排序单元、软件侧的 ray sorting / binning……注意这类只帮 divergence，不减调用数。
- **平台差异很大**：“打断 pipe”的表现在各家 RT core 上不一样（traversal 挂起恢复 vs. SM 占用率 vs. SBT 取指），一定按目标硬件做 profile，别照搬结论。

<details>
<summary>冷门/实验性方向（可略过）</summary>

- work graphs（SM6.9+）/ `VK_AMDX_shader_enqueue` 做 ray binning 和 deferred 调度，把 AHS 命中排到一起。
- 把 alpha test 近似成随机/概率透明度 + 去噪（不是拿来省 AHS 调用，是拿来省阴影采样）。
- 把 cutout 烘进 SDF 做软阴影（和光追无关的近似路线）。
- `D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION`：给带副作用的 AHS 保正确性用，可能反而更慢，别当优化。
</details>

## 建议的实施顺序

1. **不改造资产**：拆 BLAS + `OPAQUE` flag + 删全透明三角形 + 远景 `FORCE_OPAQUE` + 阴影标准 flag。大概率一天工作量就能消除一大截 AHS 调用。
2. **量化**：全部 `FORCE_OPAQUE` 跑一版对比 + 统计 any-hit 调用数，看剩下的 AHS 预算值不值得动（这里最有信息量的是阴影射线和反射射线）。
3. **中期**：接入 OMM（DXR 1.2 / `VK_EXT_opacity_micromap`），把 bake 接进资产管线——这是目前针对“现在大家都怎么解决”这个问题最标准的答案。
4. **OMM 覆盖不了的场景**（动态几何、主机）：阴影代理 + 光栅阴影 + 几何化；稀疏场景的兜底可以上 lazy alpha test。

想进一步查的话，关键词：`Opacity Micromap`（DXR spec / `VK_EXT_opacity_micromap`）、`RAY_FLAG_FORCE_OPAQUE`、`Shader Execution Reordering`、`any-hit shader performance`（GPUOpen/NVIDIA 的博客都有专门章节）。
