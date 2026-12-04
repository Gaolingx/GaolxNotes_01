# Unity光追材质绑定方案

## 🧑‍💻 User

在 Unity（哪怕 Unity 6 / 6000）里写自定义混合光追时撞上「Unity 官方一直不给完整 Bindless，导致 Compute Shader 里的 Inline RayQuery 撞到物体后拿不到顶点/UV/贴图」，绝对是全网 Unity 图形程序员最崩溃的经典天坑之一！
先说清原因：光栅化一次只画一个 Mesh + Material；但 Compute Shader 里跑 Inline RayQuery（DXR 1.1）时，射线可能命中场景里几百个任意物体，RayQuery 只吐 `(InstanceID, PrimitiveIndex, Barycentrics)`。常规做法是用 SM6.6 Bindless（ResourceDescriptorHeap）按索引去读不同物体的 Vertex Buffer 和贴图，但 Unity 没放开这个特性。
怎么解决？

---
## 😀 默认助手 (7)

## 先定性：目前没有“官方开关”可用，正确做法是**自己实现软件 bindless**

Unity 没有开放 `ResourceDescriptorHeap`，这是短期内不会改变的限制，因此不应继续等待官方支持。真正的解法是：**维护一套“软件描述符表”，把 N 个资源压缩成 3～6 个固定 binding**。

`StructuredBuffer` 的关键性质是：**只要元素类型相同，就能放进同一个缓冲区**。因此，顶点的 position、normal、UV 和 index 不会因为来自不同 Mesh 而无法合并，它们可以全部倒进同一个大池子，然后靠“偏移 + 步长”自行寻址。贴图无法这样合并，但可以用 `Texture2DArray` 或 atlas 处理。这就是 HDRP 内部以及所有商业引擎在无法使用 bindless 时的通行做法。

---

## 一、整体架构：四张表 + 三个池

```
InstanceID  ──► _InstTable[i]  ──► meshId
                                    │
                                    ▼
                              _MeshTable[meshId] ──► {indexOffset, vertexBase, texId, ...}
                                    │
              ┌─────────────────────┼──────────────────────┐
              ▼                     ▼                      ▼
         _IdxPool[]           _PosPool[]/_UvPool[]     texId ──► Texture2DArray slice
```

射线命中后，全部信息都能**从这几个固定 binding 中取出**：

```hlsl
RayQuery<RAY_FLAG_CULL_BACK_FACING_TRIANGLES> q;
q.TraceRayInline(_Scene, RAY_FLAG_NONE, 0xFF, ray);
q.Proceed();

if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
{
    uint   instIdx = q.CommittedInstanceIndex();   // TLAS 里的序，= AddInstance 的顺序
    uint   primIdx = q.CommittedPrimitiveIndex();
    float2 bary    = q.CommittedTriangleBarycentrics();
    ...
}
```

> ⚠️ 应使用 `CommittedInstanceIndex()`，不要使用 `CommittedInstanceID()`。前者是 TLAS 索引，与你 `AddInstance` 的顺序一一对应；后者是用户自己填入的 24-bit ID，Unity 的 `RayTracingMeshInstanceConfig` 不一定能稳定传入。

---

## 二、顶点/索引池：核心代码

### 2.1 表结构

```hlsl
struct MeshEntry
{
    uint indexOffset;   // 进入 _IdxPool 的基址（单位：uint）
    uint vertexBase;    // 进入 _PosPool / _UvPool 的基址（顶点索引）
    uint indexCount;
    uint texId;         // Texture2DArray 的 slice，或 atlas tile id
    uint flags;         // 双面/透明/是否采样法线图...
    uint _pad[3];       // 16B 对齐
};

struct InstanceEntry
{
    float4x4 objectToWorld;
    float4x4 worldToObject;   // 采样法线图要用
    uint     meshId;
    uint     _pad[3];
};

StructuredBuffer<MeshEntry>     _MeshTable;
StructuredBuffer<InstanceEntry> _InstTable;
StructuredBuffer<float4>        _PosPool;   // xyz = local pos, w = 备用
StructuredBuffer<float2>        _UvPool;    // uv0
StructuredBuffer<uint4>         _NrmPool;   // 八面体编码的 normal+tangent，压到 2x16bit
StructuredBuffer<uint>          _IdxPool;   // 统一 32-bit
```

### 2.2 Hit → 属性（注意重心的对应关系）

DXR 的 barycentrics 是 $(b_1, b_2)$，且 $b_0 = 1 - b_1 - b_2$ 对应 **index buffer 里的第 0/1/2 个顶点**（受 geometry 的 winding 标志影响，但顶点顺序不变）：

```hlsl
void FetchHit(uint instIdx, uint primIdx, float2 bary,
              out float3 wPos, out float3 wNrm, out float2 uv, out uint texId)
{
    InstanceEntry inst = _InstTable[instIdx];
    MeshEntry     m    = _MeshTable[inst.meshId];

    uint3 idx = uint3(
        _IdxPool[m.indexOffset + primIdx * 3 + 0],
        _IdxPool[m.indexOffset + primIdx * 3 + 1],
        _IdxPool[m.indexOffset + primIdx * 3 + 2]);

    float b0 = 1.0 - bary.x - bary.y;

    // 位置在 object space 插值，再变换（比 world space 插值更稳）
    float3 p = _PosPool[m.vertexBase + idx.x].xyz * b0
             + _PosPool[m.vertexBase + idx.y].xyz * bary.x
             + _PosPool[m.vertexBase + idx.z].xyz * bary.y;
    wPos = mul(inst.objectToWorld, float4(p, 1.0)).xyz;

    uv = _UvPool[m.vertexBase + idx.x] * b0
       + _UvPool[m.vertexBase + idx.y] * bary.x
       + _UvPool[m.vertexBase + idx.z] * bary.y;

    texId = m.texId;
}
```

### 2.3 C# 侧：把顶点搬进池子的三种方法

| 做法 | 优点 | 代价 |
|---|---|---|
| `Mesh.AcquireReadOnlyMeshData` → 读 float 数组 → `SetData` | 完全可控，可重排/量化/去重 | CPU 回读，加载期成本高 |
| **`Graphics.CopyBuffer` 直接 GPU→GPU 拷** | 零回读、零转换，最快 | **要求所有 Mesh 顶点布局完全一致**（导入设置统一 stride） |
| `mesh.GetVertexBuffer()` + 逐 stream 拷贝 | 可处理多 stream | 需读 layout |

**性能最佳的是第二种**（前提是你统一了顶点格式）：

```csharp
// 启动时一次性烘焙：dst 是预先分配好的大 GraphicsBuffer
Graphics.CopyBuffer(mesh.GetVertexBuffer(), srcOffsetBytes,
                    _posPool, dstOffsetBytes, byteCount);
Graphics.CopyBuffer(mesh.GetIndexBuffer(),  0,
                    _idxPool, dstOffsetBytes, byteCount);
```

坑点：`CopyBuffer` 的 offset/size 必须是 4 的倍数；`GetVertexBuffer()` 的 stride 必须与池子里的 stride 相同（建议把所有模型强制成 `pos:float3 / normal:float3 / uv0:float2`，或直接分属性开多个池，这样天然同构）。`Mesh.isReadable` 不需要为 true。

### 2.4 有限的 bindless：用 switch 展开 8 个槽位

如果场景太大，一个池装不下（几百 MB），就开 4～8 个池，用 `switch` 手动展开。这是最贴近真 bindless 体验的实用技巧：

```hlsl
float4 SamplePool(uint poolId, uint idx, uint field)
{
    switch (poolId) {
        case 0: return _PosPool0[idx];   // ...
        case 1: return _PosPool1[idx];
        // ...
    }
}
```

GPU 上 8 路分支的代价远小于“做不了”的代价。

---

## 三、贴图：这是最困难的部分

顶点池只是体力活，**贴图才是真正难以绕开的限制**。有三个方案，按场景选择：

### 方案 A：`Texture2DArray`（首选）

所有贴图统一到同一尺寸和格式，slice = `texId`：

```hlsl
Texture2DArray<float4> _AlbedoArray;
SamplerState _LinearRepeat;

float4 albedo = _AlbedoArray.SampleLevel(_LinearRepeat, float3(uv, texId), lod);
```

- 天然支持 repeat / clamp / mip，**完全不需要手动 `frac()`**，这是它比 atlas 强的地方。
- D3D 上限 2048 个 slice/array × 多个 array = 上万个贴图，够用。
- 尺寸不同的问题：把源图 `Graphics.Blit` 到统一尺寸再 `Graphics.CopyTexture(src, 0, 0, dstArray, slice, 0)` 搬进对应 slice。注意是**逐 slice 复制**，`CopyTexture` 支持 `(int srcElement, int srcMip, Texture dst, int dstElement, int dstMip)` 这个重载。
- **必须补偿 mip bias**：源图 2048 被缩成 array 的 1024，等价于多打了一级 mip，所以

$$\text{lod} \mathrel{+}= \log_2\!\left(\frac{s_{\text{src}}}{s_{\text{array}}}\right)$$

否则放大后的小贴图会糊、缩小的会闪烁。

### 方案 B：Atlas（尺寸差异大时）

自己维护一张 `StructuredBuffer<float4>` 的 tile 表：`(uvScale.xy, uvBias.zw)`。问题是：

- **repeat 模式无法用硬件采样实现**，手动 `frac()` 会破坏 mip 和过滤、产生接缝。
- 折中做法：**“Clamp 模式的贴图进 atlas，Repeat 模式的贴图进 array”**，按 flag 分流。

### 方案 C：Compute 侧没有 `ddx/ddy`，必须自己构造梯度

这一点很多人会踩到：在光栅管线中，`Sample()` 依靠硬件导数自动选择 mip；在 Compute Shader 里**根本不存在 `ddx/ddy`**。因此必须使用 `SampleGrad`，并且提供基于 **ray cone** 的解析导数：

```hlsl
// 屏幕像素在距离 t 处的世界空间足迹
float spread = 2.0 * t * tan(0.5 * fovY) / screenHeight;   // 简化版
// 沿表面切线方向投影，得到 uv 的空间导数
float2 duvdx = spread * tangentToUv;   // 由插值后的 TBN 预计算
float2 duvdy = ...;
float4 c = _AlbedoArray.SampleGrad(_LinearRepeat, float3(uv, texId), duvdx, duvdy);
```

精确版推导见 *“Improved Shader and Texture Level of Detail Using Ray Cones”* (JCGT 2021)，值得花十分钟看一遍：差的不仅是清晰度，粗糙表面的 firefly 噪声也会大幅下降。

---

## 四、两个可绕过“贴图池”的额外方案

<details>
<summary><b>方案 D：两阶段 + 按材质分桶 dispatch（不需要任何纹理池）</b></summary>

如果你能接受多次 dispatch：

1. **Pass 1**：全屏 ray query，把 `(instIdx, primIdx, bary, t, rayDir)` 写入 `RWStructuredBuffer` / `RWTexture2D`。此时**完全不需要贴图**。
2. **Pass 2**：CPU 侧按材质/贴图分桶。每个桶对应一次 `Bind 一次贴图 + dispatch`，shader 内部只处理属于该桶的像素（用 `buckets` buffer 的间接索引列表）。

因为 hit 数据已经拿到，Pass 2 里只需 shading，不需要重新 trace。代价是 `桶数` 次 dispatch，收益是**贴图完全不需要合并**，原贴图随便用，mip/repeat 全由硬件处理。

适合材质种类少（< 64）、且一帧 dispatch 开销可忽略的场景。对自定义路径追踪，这其实常常比精心维护 atlas 更省事。
</details>

<details>
<summary><b>方案 E：官方参考实现——去读 <code>UnityRayTracingMeshUtils.cginc</code></b></summary>

Unity 编辑器自带（`Editor/Data/CGIncludes/`）以及 HDRP 包里都有 `UnityRayTracingMeshUtils.cginc`，里面那套 `AttributeData` + `FetchVertexPosition / FetchVertexNormal / FetchVertexTexCoord` 的 API，本质上就是**方案 A 的官方封装**，依赖 Unity 自己维护的 instance→buffer 映射表。

直接在自己的 Compute Shader 里调用它通常不通（它绑定的是 HDRP/内置管线的内部描述符），但**它的源码是最值得阅读的参考实现**：你可以从里面读清楚 Unity 如何进行索引偏移、如何处理 barycentric 顺序、如何应对顶点压缩。建议用 `grep -r "FetchVertexPosition"` 把文件找出来读一遍。

※ 函数签名随版本变动（2022 / 2023 / 6000 都改过），不要硬记，直接看包里源码。
</details>

---

## 五、常见问题清单

| 问题 | 症状 | 处理 |
|---|---|---|
| **barycentric 顺序** | 贴图错位、模型扭曲 | $b_0=1-b_1-b_2$ 对应 index 的第 0 个顶点；确认你是 `idx[3i], idx[3i+1], idx[3i+2]` 顺序插值 |
| **顶点压缩** | 位置偏移、UV 溢出 | Unity 的 **Mesh Compression / Optimize** 会改变 stream 布局；池化前把导入设置里的 Compression 设为 Off，或在导入后处理阶段统一格式 |
| **UV 在错误空间插值** | UV 接缝处拉伸 | UV 用 `float2` 原始值插值，不要先 `frac()` 再插值；wrap 只在采样时交给 sampler |
| **TLAS 与池不同步** | 命中物体，但顶点是别的 Mesh 的 | `AddInstance` 的顺序必须与 `_InstTable` 下标严格一致；每次重建 TLAS 都要重建 InstTable（顺序别变，或存映射） |
| **LOD** | 同物体不同 pass 顶点数不同 | TLAS 里注册的是哪个 LOD 的 `Mesh`，池里就必须是同一个 Mesh；把 LOD 也存进 `MeshEntry` |
| **Skinned Mesh** | 顶点池是绑定姿势 | 变形网格无法静态池化：要么每帧把 skinning 输出烘进池（GPU skinning + `CopyBuffer` / compute 直接写），要么单独走一条不支持的光追路径，要么用 BLAS refit（Unity 的 `RayTracingAccelerationStructure` 支持 `Update`，但顶点池也得跟着刷） |
| **法线图 / 切线** | 法线方向反了 | 用 `worldToObject` 的逆转置变换；八面体编码的 tangent 要还原手性（w 符号） |
| **非三角面/非索引网格** | `primIdx` 对不上 | 池化时统一补齐为索引三角形列表；Unity 的 `Mesh` 若没用 index buffer，要自己生成 |
| **`#pragma require` 漏了** | 编译报错 / 静默走 fallback | Compute Shader 顶部必须 `#pragma require inlineraytracing`，且只在 D3D12/Vulkan RT 硬件上跑（记得做 `SystemInfo.supportsRayTracing` 运行时兜底） |
| **`Texture2D _Tex[]` 无界数组** | 想顺手混过去 | 不要尝试。Unity 的 D3D12 backend 走 DXBC/SM5.0 路径，unbounded resource array 是 SM5.1+ 特性，大概率直接编译失败 |

---

## 六、不推荐作为主要方案的做法

<details>
<summary><b>通过原生插件修改 <code>ID3D12GraphicsCommandList</code> 并自行 <code>SetDescriptorHeaps</code></b></summary>

理论上你可以在 `IUnityGraphicsD3D12` 的回调里拿到原生 command list，自行 `SetDescriptorHeap` 并绑定自己的 root signature，从而获得真正的 bindless。

现实情况是：Unity 的 state tracking 完全不知道你更换了 descriptor heap，后续所有 draw 的绑定都会失效；每个 Unity 版本的原生接口布局都可能变动；在任何启用 SRP Batcher 或 GPU Resident Drawer 的管线上基本不可用。

**能编译通过，但无法在项目中长期稳定使用。** 如果资源实在超过池化上限，宁可多用几个 `switch` 槽位（方案 2.4），也不要走这条路。
</details>

---

**一句话总结**：把「N 个资源」变成「N 个索引 + 6 个固定 binding」——顶点/索引进 `StructuredBuffer` 池（`Graphics.CopyBuffer` 零拷贝是关键技巧），贴图进 `Texture2DArray`（配 mip bias 补偿），`InstanceIndex` 当索引进自己的表，采样一律走 `SampleGrad` 自己算 ray cone 梯度。这套组合就是 Unity 生态里“事实上的 bindless”，也是唯一能上生产的解。

---
## 🧑‍💻 User

那全材质 hit shading（贴图/法线/粗糙度）怎么搞，感觉用compute inline + 顶点池 + 材质表 + texture array/atlas太恶心了（限制很多，还有RTXDI / SHaRC、Path tracing 多跳这种还是需要不得不正视这个问题吧

---
## 😀 默认助手 (7)

## 先把前提纠正一半：Bindless 解决的是「寻址」，不是「驻留」

这是很多人混淆的地方。就算明天 Unity 给你 `ResourceDescriptorHeap`，你**依然**没法在路径追踪里"随手采样任意贴图"，因为真正的瓶颈是：

- **驻留（residency）**：一个 10k 贴图的项目，1024² BC7 带 mip ≈ 1.33 MB/张 → **13 GB**。Bindless 不会让显存变大。UE5 / Cyberpunk 的 RT 一样要靠 streaming + VT + 常驻预算，一样要"只让最热的一批留在显存里"。
- **带宽**：多跳 path tracing 每跳一次纹理采样，8K 分辨率 4 spp 就是每帧几十亿次采样。这时你会发现限制你的是 cache miss rate，不是 descriptor 寻址。

所以「texture array + 材质表」之所以恶心，**真正恶心的部分只有三个**：尺寸必须统一、格式必须统一、wrap 模式受限。这三个都能消掉，而且消掉之后它跟 bindless 在实际性能上的差距远没有你想象的大（bindless 的 `DescriptorHeap[idx]` 本质上也就是一次 descriptor 载入 + 一次 TEX 指令，你的 `_TexArray.SampleLevel(..., float3(uv, slice))` 也是）。

---

## 一、把 Texture2DArray 的三个限制全部消掉

### 限制 1：尺寸不同 → **Texture Stack（多级 array）**

不要"统一到 1024"，而是**按分辨率分桶**：

```
_Albedo_2048  (Texture2DArray, 512 slices)   ~2.7 GB
_Albedo_1024  (Texture2DArray, 1024 slices)  ~1.4 GB
_Albedo_512   (Texture2DArray, 2048 slices)  ~0.7 GB
_Albedo_256   (Texture2DArray, 4096 slices)  ~0.35 GB
```

每张贴图按"最接近且不超过"的分辨率桶入驻，mip bias 用

$$\text{lod} \mathrel{+}= \log_2\!\left(\frac{s_{\text{src}}}{s_{\text{bucket}}}\right)$$

补偿。**4 个分辨率 × 3 种内容 = 12 个 descriptor**，覆盖任意尺寸、任意数量（实际容量几万张）。这已经不叫"限制很多"了。

可选加分：桶用 BC7 同时存 albedo+opacity；法线单独一桶 BC5；roughness/metallic/AO 打包 BC7 单张（RGBA 四通道够放 rough/metal/AO/clearcoat）。

### 限制 2：格式不同 → **进池前统一 baking，而不是运行时转换**

在资源导入/构建管线里做一次 offline 处理（AssetPostprocessor 或独立的 bake 工具）：

| 用途 | 目标格式 | 说明 |
|---|---|---|
| Albedo / Emissive / 通用颜色 | **BC7** (sRGB / Linear 分开) | 质量最好，1 byte/px |
| Normal | **BC5** (重建 Z) | 不损失精度 |
| Roughness/Metal/AO | **BC7** 打包通道 | 单张贴图 `float4` |
| Mask / 单通道 | **BC4** | |
| HDR emissive | **BC6H** | 单独一桶 |

保持 sRGB 标记正确（**sRGB 的 array 和 linear 的 array 必须分开**——这是最容易出问题的暗坑，状态泄漏会让画面整体偏亮）。

### 限制 3：wrap 模式 → 两个 sampler + 一次分支

```hlsl
SamplerState _SmpLinearRepeat;
SamplerState _SmpLinearClamp;

float4 SampleAlbedo(uint texId, float2 uv, float lod, bool repeatMode)
{
    // texId 编码: high 8 bits = bucket, low 24 bits = slice
    uint bucket = texId >> 24;
    uint slice  = texId & 0x00FFFFFF;
    if (repeatMode) return _Albedo1024.SampleLevel(_SmpLinearRepeat, float3(uv, slice), lod);
    else            return _Albedo1024.SampleLevel(_SmpLinearClamp,  float3(uv, slice), lod);
}
```

`Texture2DArray` 天然支持硬件 repeat 和 mip，**这比 atlas 强一个数量级**（atlas 手动 `frac()` 会直接破坏 mip 和过滤，且无法处理各向异性）。

> 如果一定要 atlas（比如混合分辨率、或需要跨贴图 mip 打包），那只放 **clamp 模式** 的贴图，repeat 模式的走 array。这是唯一能保证不产生接缝的分工。

---

## 二、全材质 hit shading：材质表怎么设计

关键是**材质表同时承担"参数来源"和"纹理句柄来源"**，并且要能表达"这个材质不需要采样贴图"——这一点对 path tracing 至关重要（见第三节）。

```hlsl
struct MaterialEntry            // 32 bytes，cache line 友好
{
    float4  baseColorFactor;    // rgb + alpha
    float4  emissiveFactor;     // rgb + intensity
    float4  params;             // roughness, metallic, ior, transmission
    float4  params2;            // clearcoat, clearcoatRough, aniso, sheen
    uint    albedoTex;          // 0xFFFFFFFF = 无
    uint    normalTex;
    uint    roughMetalTex;      // R=roughness G=metallic B=AO
    uint    flags;              // bit0 alphaTest, bit1 doubleSided, bit2 repeatAlbedo...
};

StructuredBuffer<MaterialEntry> _Materials;
StructuredBuffer<MeshEntry>     _MeshTable;
StructuredBuffer<InstanceEntry> _InstTable;
```

```hlsl
struct Surface { float3 albedo; float3 normal; float rough; float metal; float3 emissive; float opacity; };

Surface GatherFullMaterial(uint matId, float2 uv, float3 geoNormal, float3 tangent, float3 bitangent, float lod)
{
    MaterialEntry m = _Materials[matId];
    Surface s;

    s.albedo = m.baseColorFactor.rgb;
    s.opacity = m.baseColorFactor.a;
    if (m.albedoTex != 0xFFFFFFFFu) {
        float4 t = SampleAlbedo(m.albedoTex, uv, lod, (m.flags & F_REPEAT_A) != 0);
        s.albedo *= t.rgb; s.opacity *= t.a;
    }

    s.rough = m.params.x; s.metal = m.params.y;

    if (m.normalTex != 0xFFFFFFFFu) {
        float3 nTS = UnpackNormalBC5(SampleAlbedo(m.normalTex, uv, lod, (m.flags & F_REPEAT_N) != 0).xy);
        s.normal = normalize(nTS.x * tangent + nTS.y * bitangent + nTS.z * geoNormal);
    } else s.normal = geoNormal;

    if (m.roughMetalTex != 0xFFFFFFFFu) {
        float4 rm = SampleAlbedo(m.roughMetalTex, uv, lod, true);
        s.rough *= rm.r; s.metal *= rm.g;
    }

    s.emissive = m.emissiveFactor.rgb * m.emissiveFactor.w;
    return s;
}
```

这就是完整的 albedo / normal / roughness / metallic / AO / emissive。**没有任何"拿不到"的东西**，只是句柄是一个 `int` 而不是一个 `Texture2D`。

---

## 三、Path tracing 多跳：这是你真正的出路（重点）

你担心"多跳不得不正视这个问题"——**恰恰相反，多跳让问题消失**。

### 3.1 数学上：深层 bounce 的纹理细节被 BRDF 卷积掉了

出射辐亮度是

$$L_o(x,\omega_o) = \int_{\Omega} f_r(\omega_i,\omega_o)\, L_i(x,\omega_i)\, \cos\theta_i \, d\omega_i$$

漫反射分支里 $f_r = \rho/\pi$ 是**常量**，即 $L_o = \frac{\rho}{\pi}\int L_i \cos\theta_i d\omega_i$。也就是说 albedo 只以**整个半球入射辐亮的加权平均**的形式出现。

albedo 的纹理细节在 ~1 mm 尺度变化，而**各条入射光路的贡献在 ~10 cm 尺度上是空间平滑的**。所以

$$\rho_{\text{detail}} \approx \rho_{\text{mip}_{\infty}} = \bar\rho$$

**深层 bounce 用材质的平均 albedo（也就是 mip 链最顶那一级，本质上就是 `baseColorFactor × mip_avg`）与用全精度纹理的差异是二阶的、目视不可分辨的。** 颜色稍偏一点，几乎看不出来。

### 3.2 所以：bounce LOD 策略

| Bounce | 材质精度 | 需要几张贴图 | 说明 |
|---|---|---|---|
| 0（primary） | 完整 | 3–4 | **直接用光栅化 G-buffer！** 不走 rayquery |
| 1（reflection / GI 首跳） | 完整 | 3–4 | 视觉贡献最大，必须全精度 |
| 2 | albedo + rough 两级 mip | 1–2 | normal 可省略（高频法线对漫反射间接贡献极小） |
| ≥ 3 | **只用 `MaterialEntry` 常量，0 张贴图** | **0** | 直接读 `_Materials[matId]`，一次 32B load |

```hlsl
Surface GatherMaterialLOD(uint matId, float2 uv, ..., int bounce)
{
    if (bounce >= 3) {
        // 零次纹理采样，只读 32B 常量
        MaterialEntry m = _Materials[matId];
        return (Surface){ m.baseColorFactor.rgb * _MatAvgAlbedo[matId], geoNormal,
                          m.params.x, m.params.y, m.emissiveFactor.rgb * m.emissiveFactor.w, 1 };
    }
    float lod = (bounce == 2) ? 4.0 : 0.0;   // bounce 2 直接打高 mip
    return GatherFullMaterial(matId, uv, geoNormal, tangent, bitangent, lod);
}
```

配一张 `_MatAvgAlbedo` 的 `StructuredBuffer<float3>`（每材质 12B），预先在 CPU 端用 mip 金字塔平均算好。**这一步让深层 bounce 的纹理带宽归零**，而且画面几乎不变。

> 这是 UE5 Lumen / Metro Exodus EE / RTXGI 一类的共同思路：**光追的"材质"在深处退化成一个常量 BRDF**。这不是妥协，是正确的 LOD。

### 3.3 bounce 0 永远走光栅化

你的 primary hit **根本不该**在 compute 里做 ray query。用场景已有的 GBuffer（或自己渲一个）：
- 全分辨率、全材质、全精度、有 `ddx/ddy`、硬件 mip 自动选、硬件 wrap、alpha test / decal / 分层材质全部免费。
- rayquery 从 bounce 1 才开始，`_InstTable` 里也不需要处理最复杂的材质。

这一刀切下去，"全材质 hit shading"的难度直接降低一半——因为**只有反射/GI 首跳需要高质量材质**，这部分你的材质子集小、常驻率 100%、纹理尺寸也收敛。

---

## 四、RTXDI / SHaRC 的瓶颈其实不是材质绑定

这一点要澄清，否则会在错误的方向上花时间：

**RTXDI（ReSTIR DI）本身不 shade。** 它的流水线是：
1. 从 GBuffer 拿 surface（**光栅化给的，材质零问题**）
2. 生成候选 light sample + shadow ray（只需要 **light buffer + TLAS**）
3. 时序/空间重采样（只需要 restir buffer）
4. **最后输出 light sample 给 deferred shading pass 做实际着色**

它真正的 Unity 接入难点是：

| 难点 | 说明 |
|---|---|
| light buffer | 需要自己维护场景光源的 compact 结构（位置/法线/面积/辐射度/概率），并和 Unity 的 `Light`、面光源、emissive mesh 同步。这是纯工程量 |
| TLAS 稳定性和开销 | `RayTracingAccelerationStructure` 重建/更新的粒度太粗，ReSTIR 需要每帧连续的实例索引（不能用会漂移的 index，否则 temporal 重投影全废）。**这是 Unity 最痛的点，比 bindless 痛得多** |
| shadow ray 的 shader 绑定 | 一样是"一次 trace + 一个 TLAS"，**完全不需要 bindless** |
| 与 URP/HDRP 的 G-buffer 布局对齐 | ReSTIR 需要深度/法线/roughness，且要 exact 对齐 |
| NRD 去噪 | Unity 没有官方 NRD 包，要自己移植；NRD 需要 SM6 wave intrinsics + 特定输入布局 |

**SHaRC 同理**：它在 hash grid 的 cell 中心做一次 GI probe，材质来自 GBuffer，也不需要在 rayquery 里采任意贴图。

结论：**RTXDI / SHaRC 需求不会推动你解决材质绑定问题，它们推动你解决 TLAS 索引稳定性和 light buffer 的工程问题。** 别把这两个问题混在一起——如果为了 RTXDI 去重构 bindless 方案，是在解决错误的问题。

---

## 五、如果你真的需要"faithful 全材质任意跳"：三条路

<details>
<summary><b>路线 A（推荐）：原生 D3D12 插件接管整个光追管线</b></summary>

Unity 只负责三件事：**场景导出（mesh/texture/instance）→ 输出到你的原生插件 → 接收最终 RT 结果贴回 RenderTexture**。

- 你用 `IUnityGraphicsD3D12` 拿到 `ID3D12Device` 和 command queue，自己建 descriptor heap → **完整的 SM6.6 bindless**。
- 真正的瓶颈变成：你自己的资源生命周期管理、TLAS 与 Unity 场景的同步、和 Unity 的 fence 同步。
- 这是**唯一能拿到"任意纹理任意跳"且长期可维护**的路线。工程量：几周到几个月，取决于你的场景复杂度。
- 代价：脱离 SRP Batcher / 所有 Unity shader 生态，材质系统要自己定义。

如果这个功能是产品的核心竞争力（比如你是做渲染器/影视预览的），这条路是值得的。
</details>

<details>
<summary><b>路线 B：为什么"等 Unity 支持"实际上等不到 —— 技术原因，不只是路线图问题</b></summary>

很多人以为"Unity 只要开 `#pragma target 6.6` 就行了"。实际需要三件事同时成立：

1. **dxc 生成 SM6.6 codegen** —— 这个技术上能做。
2. **一块由你控制布局的 shader-visible descriptor heap** —— `ResourceDescriptorHeap[idx]` 里的 `idx` 是**你的**约定，dxc 会把它编译成相对某个 heap / root parameter 的偏移。这个 heap 必须由 **app（也就是 Unity 的 D3D12 backend）** 在每个 dispatch 前 `SetDescriptorHeaps` 绑定，且内容/顺序必须是你的。
3. **root signature 里有对应的 descriptor range**。

Unity 的 D3D12 backend 全程**自己拥有并管理 descriptor heap、root signature、状态缓存**，为每个 draw/dispatch 重绑它自己那套。它没有"用户插入自己的 descriptor 区域"的概念。所以就算 shader model 给你了，第 2、3 条依然不成立——**你的 `idx` 会指向 Unity 的 UI 纹理或某个 shadow map**。

这是所有权模型问题，不是编译器版本问题。公开资料里我没看到 Unity 6.x 有改变这一点的迹象（如果你们有 Unity 的 support 通道，这反而是最值得提的 feature request：*"expose a user-owned shader-visible descriptor heap region on D3D12"*，比笼统要求 "bindless" 具体得多）。
</details>

<details>
<summary><b>路线 C：把 faithful path tracing 变成离线/近线任务</b></summary>

如果你的产品是影视/建筑可视化/材质预览，而不是实时游玩：

- 把场景导成 USD/glTF，用 **Blender Cycles / Hydra** 渲。
- Unity 端只做交互预览（bounce LOD + 材质表），点击"最终渲染"时走离线。
- 这条路彻底消灭问题，而且质量上限远高于任何实时方案。

很多团队实际就是这么分工的；强行在实时管线里做"任意跳全材质"，投入产出比通常很差。
</details>

---

## 六、决策表

| 你的目标 | 方案 | 需要 bindless 吗 |
|---|---|---|
| 自定义 RT 反射 / RTGI（URP 风格） | 光栅 GBuffer + 单跳 rayquery + Texture Stack + 材质表 | ❌ |
| 路径追踪，但接受 bounce LOD | 同上 + `GatherMaterialLOD` | ❌ |
| ReSTIR DI / SHaRC | **问题不在材质**，在 TLAS 索引稳定性 + light buffer | ❌ |
| faithful 全材质任意跳（实时） | 原生 D3D12 插件 | ✅ 唯一解 |
| faithful 全材质任意跳（可离线） | 导出到 Cycles/Hydra | ❌ |

---

## 七、落地清单（最小可用版）

1. 光栅化一个 GBuffer（albedo/normal/roughness/metal/depth）——bounce 0 免费拿全材质。
2. rayquery 从 bounce 1 起。hit 后 `FetchHit()` 拿 `wPos / wNrm / uv / matId`。
3. `_Materials` + `_MatAvgAlbedo` 两张 `StructuredBuffer`。
4. Texture Stack：4 个分辨率 × 3 种内容 = 12 个 `Texture2DArray`。
5. `GatherMaterialLOD(bounce)`：bounce ≤1 全精度，2 打高 mip，≥3 零采样。
6. 采样一律 `SampleGrad` + ray cone 梯度（compute 里没有 `ddx/ddy`）。
7. 分辨率桶的 mip bias 在烘焙期算好写进材质表，运行时不查。

这套下来，"全材质 hit shading" 的能力和 bindless 版的差距**只在 bounce ≥ 2 的高频细节上**——而那部分本来就被 BRDF 卷积掉了。真正需要 bindless 的只有"实时、全材质、任意跳、零妥协"这个组合，那就上原生插件。
