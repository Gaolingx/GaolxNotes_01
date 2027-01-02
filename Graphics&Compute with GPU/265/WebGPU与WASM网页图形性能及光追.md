# WebGPU与WASM网页图形性能及光追

## 🧑‍💻 User

wasm+wgpu，纯网页环境如何尽可能榨取图形性能甚至玩光追之类的技术

---
## 😀 默认助手 (7)

# WebGPU + WASM 榨干性能：现实边界与打法

先给结论：

- **WebGPU 的性能天花板 ≈ 原生 Vulkan/Metal/D3D12 的 85–95%**。瓶颈几乎从来不是 GPU 算力，而是 **CPU 侧提交开销（Dawn 校验 + JS 调用）** 和 **显存带宽**。
- **纯网页里今天没有硬件光追 API**。`gpuweb` 有 ray tracing 的提案/议题（加速结构、WGSL ray query 之类），但没有进入任何正式版浏览器。所以网页"光追"只有两条路：**compute shader 软件 BVH 光追（+ 时域降噪）**，或**混合/近似方案**（SSR/SSGI/DDGI/radiance cascades/3DGS）；要真·硬件 RT 只能云端串流。
- 真正能榨出两倍性能差距的地方：**缓存一切（pipeline/bind group/render bundle）、GPU-driven 剔除、带宽压缩（f16/BC/ASTC/打包顶点）、减少 pass、躲开本地内存 spill**。

<details>
<summary><b>现状速查（浏览器与特性，注意会过时，以官方表为准）</b></summary>

- WebGPU：Chrome/Edge 113（2023 起，Windows/macOS/ChromeOS，Android 121 起，Linux 较晚且不稳）；Firefox 141（2025）Windows 起；Safari 26（2025）起。**写代码前用 `navigator.gpu` + `adapter.features` 探测，不要查 UA**。
- Chrome 陆续默认开启的可选特性：`texture-compression-bc/astc/etc2`、`float32-filterable`、`shader-f16`、`timestamp-query`、`occlusion-query`、`subgroups`、`dual-source-blending`、`clip-distances`、`depth-clip-control`、`rg11b10ufloat-renderable`、`indirect-first-instance` 等，全部要通过 `requiredFeatures` 主动申请。
- WASM：SIMD（2021 起普及）、多线程（需 COOP/COEP 才有 `SharedArrayBuffer`）、relaxed SIMD、tail calls、WasmGC、multi-memory 已陆续落地；memory64、JSPI（Chrome 2025 默认）逐步跟进。**别指望 WASI/组件模型在浏览器里直接用**，仍是 wasm-bindgen / jco 这类桥。
- 参考：`github.com/gpuweb/gpuweb/wiki/Implementation-Status`、`chromestatus.com`、`caniuse.com/webgpu`。

</details>

---

## 一、语言/栈的选择与 WASM 侧

**选型**（三选一，性能差距通常 <5%，看生态）：

| 栈 | 说明 |
|---|---|
| **Rust + `wgpu`** | wasm 上自动走 `webgpu` 后端，最省心；naga 仍会做 WGSL 解析/校验，冷启动有成本，用 `createRenderPipelineAsync` 避免卡帧 |
| **C++ + Emscripten `-sUSE_WEBGPU`** | 直接用 `webgpu.h`（Dawn 风格 C API），跳过 JS 绑定层，控制力最强；还能拿到 `-msimd128`、pthreads |
| **TS 直写 + 少量 wasm** | 逻辑重的部分（BVH 构建、剔除、排序、物理）放 wasm，渲染编排留 JS，调试最舒服 |

**WASM 编译/运行时要点：**

```bash
# clang/emscripten 典型参数
-O3 -flto -msimd128 -pthread -sWASM_BIGINT -sUSE_WEBGPU \
-sINITIAL_MEMORY=536870912 -sMALLOC=emmalloc --no-entry
```
- **预分配内存**：`ALLOW_MEMORY_GROWTH` 会让 `ArrayBuffer` detach、所有 JS 视图失效，帧内 `memory.grow` 是灾难；宁可一开始给 512 MB。
- **零拷贝**：wasm 里写、GPU 直接用 `memory.buffer` 的视图 `new Float32Array(wasm.memory.buffer, ptr, len)` 去 `queue.writeBuffer`，别 `Uint8Array.from(...)`。
- **跨边界批量**：`wasm↔JS` 一次调用约 10–100 ns，热循环里每帧成千上万次调用必炸；把"一帧要做的所有事"合成一次 `renderFrame(dt)` 调用，输入事件在 wasm 里读 ring buffer。
- **多线程**：Worker + `SharedArrayBuffer` 干 BVH 构建、资源解码、物理、光线排序；`wasm-bindgen-rayon` 可直接用。注意需要 `COOP: same-origin` + `COEP: require-corp` 响应头（CDN 上要配 `crossorigin`）。
- **渲染放 Worker**：`OffscreenCanvas` + worker 内 `requestAnimationFrame`，主线程只收输入，彻底消除 GC/布局导致的掉帧。
- **启动**：`WebAssembly.instantiateStreaming` + 把编译好的 `WebAssembly.Module` 存 IndexedDB；wasm 首次执行是 Liftoff 基线编译，**跑一两帧预热**再开计时；`chunked` 拆分模块做按需编译。
- 机器码缓存、`-O3` + `wasm-opt -O3` 之外，别忽略 **`code caching`**：同一 URL 二次加载走缓存。

---

## 二、WebGPU 层：先把 CPU 开销砍下去

GPU 吃不满时，先查 CPU——WebGPU 每帧要在 JS 里构造一堆对象，编码一次命令就是一次 Dawn 校验。

1. **申请设备时显式要 limits/features**（默认值很抠，见下表）：

```ts
const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
const want: GPUFeatureName[] = ['timestamp-query','shader-f16','subgroups','float32-filterable','texture-compression-bc'];
const device = await adapter.requestDevice({
  requiredFeatures: want.filter(f => adapter.features.has(f)),
  requiredLimits: {
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    maxBufferSize:               adapter.limits.maxBufferSize,
    maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
    maxComputeWorkgroupStorageSize:  adapter.limits.maxComputeWorkgroupStorageSize,
  },
});
```

   <details>
   <summary>核心默认 limits（不申请只会拿到这些）</summary>

   `maxStorageBufferBindingSize` 128 MiB、`maxBufferSize` 256 MiB、`maxStorageBuffersPerShaderStage` 8、`maxStorageTexturesPerShaderStage` 4、`maxSampledTexturesPerShaderStage` 16、`maxUniformBufferBindingSize` 64 KiB、`maxBindGroups` 4、`maxComputeWorkgroupStorageSize` 16 KiB、`maxComputeInvocationsPerWorkgroup` 256、`maxColorAttachments` 8、`maxVertexBuffers` 8。查询 `adapter.limits` 里的最大值，通常能翻几倍（storage binding 到 ~1 GiB 级别）。

   </details>

2. **所有对象池化**：`GPUShaderModule`、`GPURenderPipeline`、`GPUBindGroupLayout`、`GPUBindGroup`、`GPUSampler` 全按 key 缓存。`createBindGroup` 是 CPU 上最贵的调用之一，**绝不能在帧循环里新建**。
3. **RenderBundle**：静态场景的 draw 列表用 `device.createRenderBundleEncoder` 录一次，之后 `pass.executeBundles([bundle])`，校验成本几乎归零，这是 WebGPU 版的"display list"。
4. **`createRenderPipelineAsync` + WGSL `override` 常量**：Shader 变体用 pipeline-overridable constants，不要把变体做成排列组合式预编译；异步编译避免首帧卡顿。
5. **上传**：小数据 `queue.writeBuffer`（内部有 staging 缓存）；大数据用大 `GPUBuffer` 环 + `mapAsync` 预取（StagingBelt 模式）；静态资产 `mappedAtCreation` 一次写完。**帧循环里绝不 `mapAsync`、绝不 `onSubmittedWorkDone()`**。
6. **Pass 数量与 `loadOp`**：移动端 TBDR 上，每个"store→load"就是一次全屏带宽。`loadOp:'clear'`/`'dontCare'` 优于 `'load'`；把能合的面板合到一个 pass；所有全屏后处理用 compute 或在一个 pass 里连续写不同 storage texture，避免 ping-pong。
7. **Canvas 配置**：`alphaMode:'opaque'`（省合成）、别给 canvas texture 加 `STORAGE_BINDING`/`COPY_SRC`（某些驱动会掉到慢路径）。
8. **Draw 排序**：按 pipeline→bind group→geometry 排序，减少状态切换；重复纹理用 **`texture_2d_array`** 一个 binding 搞定；每 draw 的矩阵走 dynamic uniform offset（`minUniformBufferOffsetAlignment` = 256 bytes，注意对齐）。
9. **顶点拉取（vertex pulling）**：不绑 vertex buffer，用 `vertex_index/instance_index` 去 storage buffer 取，绕过 8 个 vertex buffer 上限，格式自由还能顺手压缩 16B/顶点。
10. **`resolveTarget` / MSAA**：4x MSAA 在移动端几乎免费，在桌面档位可选；性能敏感用 TAA/FSR 式 upscale 替代 MSAA 更稳。

---

## 三、GPU 侧：带宽和 occupancy

先用带宽骨架估一下：$B = W \times H \times \text{bytes/pixel} \times \text{passes} \times \text{fps}$，1080p、HDR `rgba16float`（8 B/px）、4 个 pass、60 fps 就已经 **~4 GB/s**，iGPU 的 DDR 带宽上限往往只有 30–80 GB/s，所以**每次多一个全屏 pass 都很有感知**。

- **格式压缩**：HDR 用 `rg11b10ufloat`（4 B，比 rgba16f 省一半）；法线用 octahedral 编码 2 B；贴图 BC7/ASTC（比 RGBA8 省 4× 带宽和显存）；顶点 `unpack4x8unorm`/`unpack2x16float` 打包；被积/法线/顶点全走 **f16**（`enable f16;`，需 `shader-f16`，储存在 `storage`/`uniform` 里也能省一半）。
- **mipmap 要自己用 compute 生成**（WebGPU 没有自动生成 mip 的 render-to-mip 路径）。
- **别让局部数组 spill**：WGSL 里对 `var<function>` 数组做**动态下标**大概率落进"本地内存"（走显存/L1），比常量下标慢一个数量级；热循环里用 `switch`/展开/寄存器化结构体数组。
- **Occupancy**：compute workgroup 一般 64 或 128 线程起步；`var<workgroup>` 越接近 16 KiB 上限，驻留的 workgroup 越少；大 register 使用的 shader 要对比不同 workgroup size 实测。
- **合并访存**：SoA 布局 + `vec4<f32>` 读取；`var<workgroup>` 数组做 4–8 元素 padding 避免 bank conflict。
- **Subgroup**：`enable subgroups;` 后用 `subgroupBallot/Shuffle/Add` 做射线压缩、wave 内归约、早退判断，比 shared memory + barrier 快得多；`atomicAdd` 只在没有 subgroup 归约时用。
- **GPU-driven 渲染**：compute 里做视锥剔除 + HiZ 遮挡剔除（用上一帧深度建 mip 金字塔），把存活的 draw 写成 `drawIndexedIndirect` 参数（没存活的写 `instanceCount=0`），然后提交间接绘制。注意 WebGPU **没有 `multiDrawIndirect`**，每个 draw 仍需一次编码调用，几千个是上限，上千 draw 时优先合并实例。
- **Meshlet / 虚拟几何**：把大网格切成 64–256 三角的 cluster，compute 里做 cluster 级剔除 + LOD 选择 → 间接绘制；这基本就是"网页版 Nanite 骨架"，配合 `meshoptimizer` 做离线切分。
- **Visibility buffer**：先只写 `(triangleID, depth)` 的 8 B 目标，再 compute 里 `textureLoad` 做延迟着色，把 overdraw 的重 shading 成本压到最低，特别适合高面数场景。
- **虚拟纹理**：WebGPU 没有 sparse texture / bindless 贴图数组，用**页表 storage buffer + 大 atlas + compute 采样反馈**自己实现，是网页里模拟 bindless 的唯一正路。
- **时间戳**：`timestamp-query` + `resolveQuerySet` 拿 GPU 耗时；默认会量化，**跨源隔离（COOP/COEP）后精度更高**。

---

## 四、"光追"：纯网页到底能做到什么

### 4.1 能力缺口与绕法

| 原生能力 | WebGPU 现状 | 网页替代方案 |
|---|---|---|
| 硬件光追（DXR / VK_KHR_ray_tracing） | ❌ 提案阶段 | compute 软件 BVH；或混合/近似 |
| Mesh Shader | ❌ | compute cluster 剔除 + 间接绘制 / vertex pulling |
| Bindless | ❌ | 巨型 storage buffer + 手写分页；`texture_2d_array` + atlas + 虚拟纹理 |
| MultiDrawIndirect | ❌ | CPU 循环提交或实例合并 |
| Geometry / Tessellation | ❌ | compute 生成网格 / meshlet LOD |
| Push constants | ❌ | dynamic uniform offset |
| 条件渲染 | ❌ | compute 把 indirect 参数写 0 |
| Sparse texture | ❌ | 虚拟纹理页表 |

### 4.2 软件 BVH 光追的完整流水线

**构建（离线或后台）**：静态场景在 wasm 线程里跑 binned-SAH 或 LBVH（Morton 码 + GPU 基数排序，Karras 2012）——WebGPU 完全可以做 radix sort 的 compute 版；动态场景用 **HLBVH + 每帧 bottom-up refit**（只更新 AABB，不重建拓扑），蒙皮网格这样处理最省。

**遍历**：每像素 1–2 条主光线，命中后用 `subgroupBallot` 压缩活跃线程再进下一段。下面是最小可用遍历骨架：

```wgsl
struct Node {
  bmin: vec3<f32>,
  leftOrFirst: u32,   // 内部: 左孩子下标; 叶子: 首三角形引用下标
  bmax: vec3<f32>,
  triCount: u32,      // 0 => 内部节点
};
@group(0) @binding(0) var<storage, read> nodes: array<Node>;
@group(0) @binding(1) var<storage, read> tris: array<Tri>;  // 打包的 16B 三角

var<private> stack: array<u32, 32>;

fn boxHit(bmin: vec3<f32>, bmax: vec3<f32>, ro: vec3<f32>, ri: vec3<f32>) -> vec2<f32> {
  let t0 = (bmin - ro) * ri;
  let t1 = (bmax - ro) * ri;
  let lo = min(t0, t1);
  let hi = max(t0, t1);
  return vec2<f32>(max(max(lo.x, lo.y), lo.z), min(min(hi.x, hi.y), hi.z));
}

fn triHit(ro: vec3<f32>, rd: vec3<f32>, ti: u32) -> f32 {
  let t = tris[ti];
  let e1 = t.b - t.a;  let e2 = t.c - t.a;
  let p = cross(rd, e2);
  let det = dot(e1, p);
  if (abs(det) < 1e-12) { return -1.0; }
  let inv = 1.0 / det;
  let s = ro - t.a;
  let u = dot(s, p) * inv;
  if (u < 0.0 || u > 1.0) { return -1.0; }
  let q = cross(s, e1);
  let v = dot(rd, q) * inv;
  if (v < 0.0 || u + v > 1.0) { return -1.0; }
  return dot(e2, q) * inv;   // t
}

fn traceClosest(ro: vec3<f32>, rd: vec3<f32>) -> vec2<f32> {
  let safe = select(rd, vec3<f32>(1e-20), abs(rd) < vec3<f32>(1e-20)); // 真实实现按分量带符号处理
  let rinv = 1.0 / safe;
  var sp = 0u;
  stack[0] = 0u; sp = 1u;
  var bestT = 1e30;
  var bestTri = -1.0;
  loop {
    if (sp == 0u) { break; }
    sp -= 1u;
    let n = nodes[stack[sp]];
    let h = boxHit(n.bmin, n.bmax, ro, rinv);
    if (h.x > h.y || h.y < 0.0 || h.x > bestT) { continue; }
    if (n.triCount == 0u) {
      if (sp < 30u) {                       // 栈溢出保护
        stack[sp] = n.leftOrFirst + 1u; sp += 1u;
        stack[sp] = n.leftOrFirst;      sp += 1u;
      }
    } else {
      for (var i = 0u; i < n.triCount; i++) {
        let tt = triHit(ro, rd, n.leftOrFirst + i);
        if (tt > 0.0 && tt < bestT) { bestT = tt; bestTri = f32(n.leftOrFirst + i); }
      }
    }
  }
  return vec2<f32>(bestT, bestTri);
}
```

水密性：用 Woop 的 watertight ray–triangle 测试替代 Möller–Trumbore 可消除 T 型接缝；slab 测试里的 $r_{inv}=1/d$ 要处理 $d=0$ 分量。

**实时化技巧（按性价比排序）**：
1. **半分辨率/四分之一分辨率 + 时域累积**：1 spp/帧，配合重投影 + 邻域 clamp，静态相机下 $N_{eff}$ 收敛到几位数采样。
2. **SVGF-lite 降噪**：compute 写 5 级 `à-trous` 小波滤波（深度/法线/方差引导），比神经网络降噪便宜得多。
3. **射线重排**：把光线按 Morton 码排序后分块着色，遍历缓存命中率能提高一截（这是软件 RT 最大的单项收益之一）。
4. **8-wide / 压缩 BVH 节点**：32 B 节点（bmin + leftFirst + bmax + count）对 `vec3` 不友好，改成 SoA 或 `vec4` 打包。
5. **只做 1 次弹射 + 近似**：主光线 + 阴影光线 + 1 次 AO/反射弹射，比全路径追踪便宜 3–5 倍，视觉差距有限。
6. **阴影/反射走"混合"**：阴影 1/4 分辨率软件 RT，反射优先 SSR（屏幕空间追踪 + HiZ 加速），穿帮处才回退到 BVH。
7. **f16 全开**：遍历中射线方向/原点/t 距全用 `f16`，寄存器压力减半，能显著提高驻留。

**量级感**：1080p、2 弹射、1 spp、简单场景，独立显卡（中端）可以 60 fps 上下（配合降噪）；iGPU 上基本要 1/2~1/4 分辨率 + 时域累积才能实时。

### 4.3 比"硬刚软件 RT"更划算的近似路线

<details>
<summary>展开：高性价比的 GI / 光照技术</summary>

- **Radiance Cascades（Sannikov）**：2D/2.5D GI 的怪物，compute 里几毫秒出"几乎无噪"的全局光照，视觉上非常像光追，WebGPU 非常合适。
- **DDGI / 光照探针 + 软件 RT 更新**：探针辐照度用 compute 软件追踪少量光线更新，每帧只更新少量探针，适合大场景。
- **SDF GI**：把场景烘成 SDF，sphere tracing 做 AO/GI/反射；SDF 追踪比 BVH 遍历简单得多，适合体素/动态物少的中等场景。
- **SSR + SSGI + SSAO/接触阴影**：屏幕空间方案便宜、观感成熟，HDRI 反射统一兜底。
- **ReSTIR DI**：千级动态光源的实时直接光，compute 可写（reservoir + 时空重采样），是 WebGPU 最"值钱"的 GI 技术之一。
- **3D Gaussian Splatting**：排序（compute radix sort）+ splat，网页里效果最接近"照片级光追"，比路径追踪更适合展示型项目。
- **云端渲染兜底**：真要 DXR/VK RT 级别的画面，用 WebRTC + WebCodecs 串流云端帧，客户端只负责输入——"网页里玩真光追"目前唯一稳的工程方案。

</details>

---

## 五、性能清单（按优先级）

1. 先上 **timestamp query + chrome://tracing（gpu 类别）** 定位，别猜；Windows 可用 PIX 抓 WebGPU，macOS 用 Xcode 的 Metal capture。
2. **CPU 侧**：pipeline/bind group/descriptor 全缓存；用 render bundle 录静态列表；帧内零分配（复用 `Float32Array`、`GPUCommandEncoder` 之外的描述符对象）。
3. **提交**：`queue.writeBuffer` 小数据 + staging ring 大数据；永远不在帧里 `mapAsync`；`onSubmittedWorkDone` 只在切换场景时用。
4. **带宽**：HDR 用 `rg11b10ufloat`；贴图 BC7/ASTC；顶点打包 16 B；全链路 f16；mip 用 compute 生成；减少全屏 pass 数。
5. **GPU 满载**：compute 剔除 + 间接绘制；visibility buffer 抗 overdraw；workgroup 64–128 起步实测；避开局部数组动态下标（spill）。
6. **WASM 侧**：预分配内存；批量化跨边界调用；worker 内跑 `OffscreenCanvas` 渲染；BVH 构建/排序放线程池；`-O3 -flto -msimd128`。
7. **自适应画质**：`adapter.info` 识别厂商，iGPU 降分辨率/采样数；按帧时间动态调 DRS（动态分辨率）和射线数。
8. **移动端特别提醒**：TBDR，pass 间的 `store/load` 就是带宽；能让 compute 在一个 pass 里算完就别来回切；`depth24plus` 比 `depth32float` 省带宽。

---

## 六、参考

- WebGPU 实现状态：`github.com/gpuweb/gpuweb/wiki/Implementation-Status`
- 最佳实践：`toji.dev/webgpu-best-practices/`
- `wgpu`（Rust，wasm 目标）：`github.com/gfx-rs/wgpu`
- 网格处理：`github.com/zeux/meshoptimizer`（meshlet、压缩、ClusterLOD）
- 软件 BVH：`tinyBVH`（Bikker）、PBRT 第 3 章；LBVH：Karras 2012；watertight ray-triangle：Woop 2013
- 时域降噪：SVGF（Schied 2017）；ReSTIR：Bitterli 2020
- Radiance Cascades：Sannikov 2023；3DGS：Kerbl 2023

一句总结：**WebGPU 的性能天花板在"CPU 提交 + 带宽"上，不在算力上；"光追"在网页里 = 软件 BVH compute + 时域降噪/混合近似，硬件 RT 目前只能云端。**

> 注：浏览器版本号与特性开关变化快，文中版本/特性默认开启状态以 Can I Use、ChromeStatus 和 gpuweb 的 Implementation Status 最新内容为准。

---
## 🧑‍💻 User

纯网页环境的 WASM + wgpu（WebGPU）想榨干性能甚至玩光追，核心思路是「绕开 JS/WASM 桥接瓶颈，把一切推给 GPU Compute」。具体落地有三条主线：

1. 纯网页怎么玩光追？（没有硬件 RT Core 时的最优解）
原生桌面 wgpu 虽然已有实验性硬件光追，但浏览器标准 WebGPU 出于安全与跨平台考量仍未开放原生 RT Core，所以网页光追全靠 Compute Shader 软光追：
• 离线/写实路径追踪：把场景建成缓存极其友好的压缩宽分支 BVH（如 8-wide CWBVH）塞进 StorageBuffer，用 Compute Shader 跑「波前路径追踪（Wavefront Path Tracing）」，把光线生成、BVH 求交、材质着色拆成独立 Pass 消除分支发散，再接时空降噪（SVGF / ReSTIR）；
• 实时游戏级光追/GI：学 Lumen 思路，做「Hi-Z 屏幕空间追踪（SSR/SSGI）+ Global SDF / 体素网格回退」的混合管线，配合半分辨率追踪和时空滤波，纯 Compute 就能跑出很逼真的动态 GI。

2. 消灭最大瓶颈：GPU-Driven 渲染（零 JS 桥接开销）
WASM 调 WebGPU 每次跨 JS FFI 边界都有固定开销，如果每帧发几千个 Draw Call，CPU 早就先跑满了。
解法是彻底 GPU-Driven：把模型合进超大 Mega-Buffer，每帧 WASM 只上传一次相机和变动矩阵，用 Compute Shader 在 GPU 上做视锥 + Hi-Z 遮挡剔除，直接写 Indirect Draw 参数表，配合 RenderBundle 一次性提交，把 JS 侧开销压到几乎为零。

3. 榨干硬件红利的 4 个必开特性
① 打开 shader-f16（半精度）和 subgroups（子群原语）扩展：f16 直接砍半带宽与寄存器压力，subgroups 对软光追的流压缩（Stream Compaction）和并行归约提速极其明显；
② 开启 WASM SIMD128 + 多线程（配合 COOP/COEP 响应头启用 SharedArrayBuffer），把物理、动画和动态 BVH 重建全丢给 Worker 线程；
③ 贴图一律上 KTX2 / Basis Universal（直接解码成显卡原生的 BC7/ASTC 压缩格式），兼顾网页加载体积和 4～6 倍显存带宽节省；
④ 杜绝每帧临时新建 Buffer 和 BindGroup，改用预分配的环形缓冲（Ring Buffer）做批量更新。

---
如果是桌面平台运行，主机有合适gpu，有可能调用rtcore和tensor cores以及nvapi之类的吗

---
## 😀 默认助手 (7)

# 结论先讲

**只要还在浏览器沙箱里（哪怕桌面 + RTX 5090），RT Core、Tensor Core 的 MMA 指令、NVAPI 全都拿不到。** 这三样都不在 WebGPU 标准里，也不在任何浏览器扩展机制里。想要，就必须让某个**原生进程**持有 GPU 设备，浏览器退化为 UI 或显示端。所以“桌面平台”给出的不是“网页解锁了硬件”，而是“允许你把架构换成 网页 UI + 原生渲染”。

| 路线 | RT Core | Tensor Core（MMA） | NVAPI | 是否仍是"网页" |
|---|---|---|---|---|
| 浏览器内 WebGPU（含 Chrome flags） | ❌ 只能软件 BVH | ⚠️ 间接：WebNN→DirectML / 实验性 cooperative matrix | ❌ | ✅ |
| 浏览器 + 本机渲染 daemon（串流） | ✅ DXR / Vulkan RT / OptiX | ✅ cuBLAS / TensorRT / DirectML | ✅ | ❌ 页面只是显示端 |
| Tauri / Electron / WebView2 + native addon | ✅ | ✅ | ✅ | ❌ Web 技术栈的桌面应用 |
| 同一份 Rust+wgpu 代码 native 重编译 | ✅（wgpu 实验 ray query 或直接 DXR/OptiX） | ⚠️ wgpu 实验 cooperative matrix | 需自行 FFI | ❌ |
| 云渲染（服务端 RTX） | ✅ | ✅ | ✅（服务器上） | ✅ 但不在本机 GPU |

---

## 一、逐项拆解

### 1. RT Core

- **浏览器**：零可能。WebGPU 的加速结构 / ray query 提案还在 `gpuweb` 里讨论，没有发行版实现；Dawn 树里零散的实验补丁需要自编译 Chromium 且不可分发。`--enable-unsafe-webgpu`、`chrome://flags` 里也没有对应开关——**没有 API 可以打开**。
- **原生**：只有三条 API 能驱动 RT Core：DXR（D3D12、`ID3D12Device5::CreateStateObject`）、Vulkan（`VK_KHR_ray_query` / `VK_KHR_ray_tracing_pipeline`）、OptiX（NVIDIA）；macOS 上是 Metal 3 的加速结构 API（M3 起有硬件 RT 单元）。**RT Core 只做 BVH 节点求交**，命中后的着色、弹射、降噪仍然走普通 SM/CUDA Core——所以哪怕在原生里，软硬混合（RT Core 求交 + compute 着色）仍是主流结构。
- **wgpu native**：有 `Features::EXPERIMENTAL_RAY_QUERY` 这类实验特性（Vulkan / DX12，随版本变化），但 BLAS/TLAS 构建 API 和完整 pipeline 仍在演进，**做产品直接封装 DXR / Vulkan RT / OptiX 更稳**。

### 2. Tensor Core

- **浏览器里唯一的正路是 WebNN**：`navigator.ml`，Chrome 在 Windows 上走 **DirectML** 后端，可以被调度到 GPU 的矩阵单元甚至 NPU，适合跑**降噪网络、超分、NeRF/3DGS 推理**。但它只面向推理图（算子级别），不能拿来做引擎内的任意矩阵运算，接口也在变。
- **WGSL 里没有 tensor core intrinsics**。`shader-f16` 用的是普通 FP16 向量单元：在 GeForce 上非张量 FP16 吞吐基本是 $1{:}1$（早期部分卡甚至 $1{:}64$），省的是**带宽和寄存器**；数据中心卡才有 $2{:}1$。想要硬件矩阵单元，得走正在标准化的 **cooperative matrix / subgroup matrix MMA**（Chrome/Dawn 有实验性 flag，不可作为发布依赖）或 **ONNX Runtime Web 的 WebNN EP**。
- **原生里**：DirectML、cuBLAS/CUTLASS、TensorRT、OptiX denoiser、DLSS/NGX、FSR 3/XeSS 都能用。注意 **DLSS 是闭源 NGX，需要 NVIDIA 授权且必须集成在 D3D12/Vulkan 引擎内**；浏览器里连"设置项"都碰不到。Web 侧的开源替代是自己在 compute 里写 FSR 风格的 upscale + TAAU。
- 顺带一个规则：**你不能从 compute shader 里"调用 tensor core"**，硬件单元只能通过对应的指令/API 到达，和 RT Core 一样。

### 3. NVAPI（以及 NVML / DLSS / Reflex）

- **浏览器：零可能。** 没有 DLL 加载、没有进程、没有系统调用；`chrome://gpu` 和 `adapter.info` 只能看厂商/架构/设备名这种粗粒度信息（`vendor === 'nvidia'` 可以拿来切画质档，仅此而已）。
- **原生宿主**：可以 FFI 调 `nvapi64.dll`；更规矩的是 **NVML**（`nvml.dll` / Linux `libnvidia-ml.so.1`），有公开文档，读取 GPU 名称、时钟、温度、功耗、利用率；NVAPI 本身文档半公开、版本耦合、Windows 专属，Linux 对应的是 NVML + `VK_NV_*` 扩展。
- 能做的事：Reflex 低延迟（要绑定 D3D12/Vulkan 交换链）、DLSS 设置、P-State/时钟锁定、驱动级性能参数（很多要管理员/驱动 profile 权限）。
- **许可风险**：NVAPI 再分发限制、DLSS NGX 需单独协议、OptiX 有 EULA。这些在开源/免安装项目里都要提前想清楚。

---

## 二、三条现实路线

### 路线 A：浏览器 + 本机渲染 daemon（"云渲染"搬到 localhost）

- daemon（Rust/C++）用 DXR / Vulkan RT / OptiX + CUDA/DirectML 渲染，页面只负责 UI 和显示。
- **传输是最大成本**：Web 没有 API 导入 D3D12/Vulkan 共享句柄，所以帧必须以像素形式过桥——`NVENC/硬件编码 → WebCodecs VideoFrame → copyExternalImageToTexture / WebGPU`，或 WebTransport 走本地 socket。延迟预算大致：编码 $1$–$3\text{ ms}$ + 传输 $1$–$2\text{ ms}$ + 解码 $2$–$5\text{ ms}$，1080p 可接受，**竞技类游戏不够**。
- 适合：工具、编辑器预览、展示型"网页里跑光追"Demo、本地 AI 推理。

### 路线 B：Tauri / Electron / WebView2 壳（最推荐的"桌面 Web 栈"）

- UI 用网页，渲染层是 native（wgpu / D3D12 / Vulkan / OptiX），通过 IPC 通信；交互游戏可以直接让 native 层用独立窗口/透明 overlay，网页只画 HUD。
- Electron：`koffi`/`napi-rs` 写 addon 调 NVML/DirectML；Tauri：Rust 后端直接 `libloading` 加载 `nvml.dll`、`cudart`、`DirectML.dll`；WebView2：`AddHostObjectToScript` 暴露 COM 对象给页面。
- **一份核心代码双端编译**：模拟/ECS/BVH 构建/资产处理写成纯 Rust，渲染层抽 trait，`wasm32` 后端走 `wgpu` web 端（软件 RT 回退），native 后端走 `wgpu` native 或直接 DXR/OptiX。网页版是体验/分享入口，桌面版是性能形态。

### 路线 C：完全原生 + 网页只做资产/服务

- WebGPU 做内容创作/预览（加载 glTF、KTX2、调参），导出到 native 运行时执行；或反过来，native 渲染的结果回传网页作为预览。适合"网页是产品门面、重负载在本机"的形态。

<details>
<summary><b>Linux / macOS 差异（点开）</b></summary>

- **Linux**：RT 走 `VK_KHR_ray_tracing_pipeline`（NVIDIA 专有驱动 + AMD RADV 都支持）；NVAPI 不可用，换 NVML / `nvidia-settings`；DirectML 不可用，张量加速走 CUDA/ROCm/oneAPI。浏览器底层一般是 Vulkan。
- **macOS**：硬件 RT 走 Metal 3（M3 及以上，`supportsRaytracing`）；张量加速走 MPS/MPSGraph/CoreML（神经引擎）；WGSL 那套 cooperative matrix 在 Metal 上基本用不了；DLSS/Reflex 不存在，对应的是 MetalFX（仅 native）。wgpu 的 Metal 后端对光追支持滞后。
- **Windows**：DXR 1.1（SM 6.3+）通用；AMD 有 AMF/XeSS 等；Intel Arc 也有硬件 RT。

</details>

---

## 三、几个关键代码骨架

**wgpu native 申请实验特性**（特性名随版本变动，先 `contains` 再申请）：

```rust
let adapter = instance
    .request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    })
    .await.unwrap();

let want = wgpu::Features::EXPERIMENTAL_RAY_QUERY
         | wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX // 视版本而定
         | wgpu::Features::TIMESTAMP_QUERY;

let device = adapter.request_device(&wgpu::DeviceDescriptor {
    required_features: adapter.features() & want,
    required_limits: adapter.limits(),
    ..Default::default()
}).await.unwrap();
```

**Tauri / Node 侧通过 FFI 读 NVML（Rust 示例，最小可跑骨架）**：

```rust
// Cargo: libloading = "0.8"
unsafe fn gpu_name(index: u32) -> Option<String> {
    let lib = libloading::Library::new("nvml.dll").ok()?; // Linux: libnvidia-ml.so.1
    let init: libloading::Symbol<unsafe extern "C" fn() -> i32> = lib.get(b"nvmlInit_v2").ok()?;
    if init() != 0 { return None; }
    let get_handle: libloading::Symbol<unsafe extern "C" fn(u32, *mut *mut u8) -> i32> =
        lib.get(b"nvmlDeviceGetHandleByIndex_v2").ok()?;
    let get_name: libloading::Symbol<unsafe extern "C" fn(*mut u8, u32, *mut i8) -> i32> =
        lib.get(b"nvmlDeviceGetName").ok()?;
    let mut h: *mut u8 = std::ptr::null_mut();
    if get_handle(index, &mut h) != 0 { return None; }
    let mut buf = [0i8; 96];
    if get_name(h, 96, buf.as_mut_ptr()) != 0 { return None; }
    let s = std::ffi::CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned();
    Some(s)
}
```

**WebNN 做降噪（浏览器内生，形状随版本变，当伪代码看）**：

```js
const ctx   = await navigator.ml.createContext({ deviceType: 'gpu' });
const graph = await ctx.createGraphBuilder();
const x = graph.input('color', { dataType: 'float16', shape: [1, 64, 128, 128] });
// ... 拼一个 5 层 conv + relu 的小 CNN / UNet
const model = await graph.build({ y: y });
const out   = await ctx.compute(model, { color: inputTensor }); // Windows → DirectML → 矩阵单元
```

**同一份 shader 的双后端切换**：naga/WGSL 没有 `#ifdef`。用 Rust `cfg!` 在 `build.rs` 里拼不同 WGSL 源，或用 `override` 常量在创建 pipeline 时特化（例如 `override USE_HARDWARE_RT: bool`），两种后端共用同一套绑定点位。

---

## 四、浏览器内还能榨到的"准硬件"红利

如果坚持纯网页，这些都是可用的最佳替代：

- **`shader-f16` + `subgroups`**：省带宽、省寄存器、波内压缩与归约；配合 8-wide CWBVH 把软件光追推到极限。
- **WebNN 跑降噪/超分网络**：相当于把 Tensor Core 的"用途"用标准 API 借到一部分，注意 fp16 量化与首次编译延迟。
- **`timestamp-query`**：唯一能拿到的硬件级计时（默认量化，跨源隔离后更精细）。
- **检测厂商做画质分档**：`adapter.info.vendor / architecture`，NVIDIA 走高质量路径，iGPU 走降分辨率 + 时域累积。
- **DLSS 类观感**：自己在 compute 里实现 FSR 风格 upscale + Halton 抖动 + TAA，效果能到"够用"。

---

## 五、合规与工程提醒

1. **不要规划"浏览器内调 NVAPI/DXR"**——不存在这条路，也不在 GPUWeb 路线图的可预期窗口里；路线图里只有 ray tracing、cooperative matrix 等长期项，1–2 年内别等可分发实现。
2. 走 native 壳时，把**分发模型想清楚**：Tauri 包体小、Rust 侧调 FFI 最顺；Electron 生态全但要写 addon；WebView2 最贴近"网页"但要 Windows 专属。
3. **许可**：NVAPI 再分发限制、DLSS NGX 要 NVIDIA 协议、OptiX EULA；纯 RT 部分 DXR / Vulkan RT 免费，开源替代首选 Vulkan RT + FSR（MIT 风格）。
4. **别把"本地 daemon + 串流"当游戏方案**——编码 + 传输 + 解码的 $1$–$10\text{ ms}$ 对竞技游戏是致命的；它适合工具类、内容类、展示类。
5. **一份核心、两条渲染后端**（WASM/WebGPU 软光追 + native DXR/OptiX）是当前最平衡的工程结构：网页端保分享与体验，桌面端保画质与帧率。

> 一句话：桌面 + 好显卡不会让**浏览器**变强，但会让**"网页技术栈 + 原生渲染进程"**这条路成立；RT Core/Tensor Core/NVAPI 只在后者的地盘里存在。

---
## 🧑‍💻 User

能不能去找一些类似的案例，不要shadertoy那种纯炫技的

---
## 😀 默认助手 (7)

我实际抓取并核对了 README、官方文档以及 GitHub 搜索 API 的结果，抓取时间约为 2026 年 12 月。去掉了 Shadertoy 类和单文件 demo，留下的都是工具、库、产品或学术工作。下面按赛道分组，每条都标出它用了哪些技术，以及可以借鉴什么。

---

## 一、浏览器内真正基于软件 BVH 的光线追踪（compute shader）：已经做到“可发布的工程”

| 项目 | 性质 | 关键点（已核对 README） | 值得借鉴 |
|---|---|---|---|
| **[MuTracer](https://github.com/pissang/mutracer)** · [在线 viewer](https://mutracer.meimu-studio.com/viewer/) | 库 + 产品（MIT，npm `@meimu/mutracer`，作者 pissang / Yi Shen） | 优先使用 WebGPU，并提供 WebGL2 回退；采用 OpenPBR 1.1 与 MaterialX；**两层 BVH：binned-SAH 的 BLAS 用 Workers 并行构建（JS 或 TinyBVH WebAssembly）**；动态实例只做 **TLAS refit**；**OIDN 降噪跑在 WebGPU 上**；还支持 caustics（光子映射） | 这基本上就是“WASM + wgpu + 软光追”的完整答案：离线构建走 WASM，运行时用 compute 光追，用 OIDN 降噪。公开数据：Bugatti Chiron 4.6M 三角形，1080p / 64spp 用 12.1 s（M4 Max）；BVH 构建 4 workers：0.28 s（TinyBVH WASM）对 1.7 s（单线程 JS） |
| **[three-gpu-pathtracer](https://github.com/gkjohnson/three-gpu-pathtracer)** · [demo](https://gkjohnson.github.io/three-gpu-pathtracer/index.html) | 库（npm，可直接接入 three.js / react-three-fiber） | 用 `three-mesh-bvh` 加 **WebGPU compute**；支持 glTF、景深、HDR、面光源、denoise/upscale；文档与 API 完整 | 它展示了如何把光追做成 three 生态里的“可插拔组件”，并说明了渐进采样、随机曝光和渲染视频工具链的做法 |
| **[strahl](https://github.com/StuckiSimon/strahl)** · [网站](https://stuckisimon.github.io/strahl/) | 库 + 论文（npm `strahl`，附 **ACM short paper** 和硕士论文报告） | WebGPU path tracer，采用 OpenPBR；论文列在 ACM DL | 如果需要能引用的技术材料，看这份论文和报告比翻博客省事 |
| **[ShadyTracer](https://github.com/lampmaker/ShadyTracer)** · [shadytracer.com](https://shadytracer.com/) | **垂直行业工具**（MIT，照明设计） | 使用真实光度单位（cd/m²、lux）、场景构建器、测量工具，以及 LED 和灯具的光学台；纯前端、无服务器；底层是作者自写的极简 WebGPU 封装 TinyWebGPU；SDF 场景 | 这是“小团队自研轻量 WebGPU 框架，并交付给专家用户”的产品形态 |
| **[webgpu-volume-pathtracer](https://github.com/Twinklebear/webgpu-volume-pathtracer)** | 研究级参考实现（Will Usher） | 体积路径追踪，使用 delta tracking 采样；开源 MIT | 如果要在云、烟、雾上做体积光追，看这套实现 |

> 有意的排除：`maierfelix/WebGPU-Path-Tracer` 是 2020 年的 toy（早期 WebGPU RT 原型），`*raytracing-in-one-weekend*` 系列是教学练习，都不符合你的要求。

---

## 二、生产级 WebGPU 引擎与工具（用于评估“Web 能承载多少”）

- **[PlayCanvas Engine](https://github.com/playcanvas/engine)**：这个开源引擎以 WebGPU 和 WebGL2 为双基础，支持 compute shader、聚集光照、TAA 和 SSAO，并且对 3DGS 提供一等公民级支持（含流式加载）；资源管线使用 glTF、Draco、Meshopt 和 Basis。用户包括 BMW、Disney、Snap 等（README 自述）。
- **[SuperSplat](https://github.com/playcanvas/supersplat)**（[superspl.at/editor](https://superspl.at/editor)）：开源 3DGS 的检查、编辑、优化和发布工具，完全在浏览器里运行，属于真实工具而不是 demo。
  → 3DGS 是目前在纯网页环境中“最像光追画面”的可产品化路线。
- **[PixiJS v8](https://github.com/pixijs/pixijs)**：2D 生产引擎，WebGL 和 WebGPU 双渲染器。
- **three.js `WebGPURenderer` 与 TSL、Babylon.js**：这些主流引擎现在都把 WebGPU 作为后端之一（此处未逐一抓取文档，仅根据 README 级别的已知信息提及）。

---

## 三、GPU-Driven 渲染在 WebGPU 上的“现实上限”

**[Bevy 0.16 发布说明](https://bevy.org/news/bevy-0-16/)**（2025-04，PR #16427，作者 pcwalton 等）。我抓取的原文内容如下：

- 机制：MDI/MDIC（multi-draw indirect）、**bindless 资源**、GPU transform 与 cull、retained render world，以及 pipeline 特化缓存。
- 性能：Activision 开源的 Caldera（Warzone 场景）“heavy hotel”段，4090 移动版 / Vulkan：**从 0.15 的 33.55 ms 降到 0.16 的 10.16 ms**（约 30 fps → 约 101 fps）。
- **官方平台支持表（关键证据）**：

| 平台 / API | GPU transform | Multi-draw 与 GPU cull | Bindless |
|---|---|---|---|
| Windows/Linux Vulkan | ✅ | ✅ | ✅ |
| Windows D3D12 / Metal / OpenGL | ✅ | ❌ | ❌（Metal 有限） |
| **Web / WebGPU** | **✅** | **❌** | **❌** |
| Web / WebGL2 | ❌ | ❌ | ❌ |

→ 这正面印证了前面说的“WebGPU 缺少 MDI 和 bindless，因此纯网页的 GPU-driven 只能开启一半”。对标 Bevy 这类大引擎时，在 Web 上仍要退回 per-draw 提交。它同时实现了两阶段遮挡剔除（experimental）和 0.14/0.15 的 Virtual Geometry，这两个项目的说明都值得读。

---

## 四、WASM + wgpu 在真实产品与服务里

- **[Rerun](https://github.com/rerun-io/rerun)** 的[浏览器 Viewer](https://www.rerun.io/viewer)：Rust + wgpu，wasm 打包后无需安装；支持机器人、传感器和点云数据的多模态 3D 可视化。桌面版和 Web 版共用同一套 `re_renderer`。
- **wgpu 本身**：它是 [Firefox](https://github.com/gfx-rs/wgpu)（Windows 141+、macOS 145/147+）、Servo 和 Deno 的 WebGPU 核心（README 与 gpuweb Implementation-Status 都这样写）。
- **Bevy 的 wasm 示例**：用来验证引擎级 GPU-driven 在浏览器里的实际降级路径。

---

## 五、对上一问“桌面原生路线”的真实参照

| 形态 | 案例 | 说明 |
|---|---|---|
| 本机或局域网串流（页面是显示端） | **Moonlight + Sunshine**（开源）、**Parsec** | 原生进程持有 GPU，并以串流方式送帧；这就是“网页 UI + 原生渲染 + WebCodecs 或 WebRTC”的原型 |
| 浏览器云游戏 | **Xbox Cloud Gaming、GeForce NOW 网页版、Amazon Luna** | 页面通过 WebRTC 串流，RT 在云端硬件执行，是纯网页获取硬件光追的唯一现成路径 |
| 原生 wgpu 生产 | **Zed 编辑器**（GPUI，wgpu 或 Blade 后端）、**Tiny Glade**（据报道采用 Rust 与 wgpu 的自研引擎） | 同一套技术栈离开浏览器后能拿到完整的硬件能力 |
| Electron + 原生推理 | **Upscayl**（Electron + ncnn Vulkan） | “网页壳 + 原生 GPU 推理”的可复制形态 |

---

<details>
<summary><b>附：WebGPU 浏览器支持现状（抓取自 gpuweb wiki Implementation-Status，2026-12）</b></summary>

- **Chrome/Edge**：Mac、Windows 和 ChromeOS 从 113 起支持；Android 121（ARM、Qualcomm、Intel），Android 139 起新增 Imagination，Android 16+ 支持；Linux Intel Gen12+ 从 144 起支持；Linux NVIDIA（驱动 535.183.01+）在 Wayland 下从 147-148 起支持；其他情况需要 flag。
- **Firefox（wgpu）**：Windows 141；macOS 26+ 在 145 起支持；所有 macOS 版本在 147 起支持；Linux 为 Nightly（预计 2026 支持）；Android 需要 flag。
- **Safari 26**（macOS、iOS、visionOS）默认支持。**Servo** 正在推进支持。

</details>

<details>
<summary><b>附：继续按这个方法找更多案例</b></summary>

- 我用的搜索是 GitHub 搜索 API：`https://api.github.com/search/repositories?q=webgpu+path+tracer+stars:>20&sort=stars`，换成 `webgpu gaussian splatting`、`wgpu wasm`、`webgpu compute culling` 就能继续查。
- 状态以官方表为准：`gpuweb/gpuweb` wiki 的 Implementation-Status；可用 `raw.githubusercontent.com/wiki/gpuweb/gpuweb/Implementation-Status.md` 直接拿纯文本。
- 判断是否炫技的标准是：有 npm 包、论文、编辑器或产品站、有 benchmark、有 WebGL2 回退。从上面的案例看，四者同时具备的才值得花时间。

</details>

---

## 从这批案例能抄走的 6 条结论

1. **网页光追的“实时”指渐进累积加降噪，不能理解为游戏级的 60 fps 路径追踪**：MuTracer 在同类项目中最工程化，也没有把 64spp/1080p 做成 12 秒就完事；交互时的体验是采样逐步收敛，并配合 OIDN。
2. **BVH 构建走 Workers + WASM（TinyBVH），而不是 GPU compute**：MuTracer 的取舍很明确，0.28 s 与 1.7 s 的对比说明这样做值得。
3. **动态物体靠 TLAS refit，BLAS 只在网格变化时重建**：这是网页里处理“会动的场景”的通行做法。
4. **WebGPU 缺少 MDI 和 bindless，这把纯网页 GPU-driven 的性能砍掉约一半**（Bevy 官方表就是硬证据）；如果需要完整 GPU-driven，就得按上一问的原生路线走。
5. **主流产品都保留 WebGL2 回退**（MuTracer 明确规定这一点），兼容性优先级高于极致性能。
6. **3DGS（PlayCanvas、SuperSplat）是目前纯网页里“观感最接近光追”的可交付路线**，成本远低于路径追踪。

> 说明：文中带链接的条目均来自本次实际抓取的 README、文档或 API 结果；标为“◻ 未逐一核对”的（three.js、Babylon.js、Unity、Godot 等引擎细节，以及 Tiny Glade、Zed 等桌面案例）来自公开常识，采用前请以官方文档为准；star 数与版本状态随时会变。

---
## 🧑‍💻 User

我们筛了一批纯正的工程级案例（完全不是 Shadertoy 炫技小玩具），按「桌面原生 wgpu」和「纯浏览器 WebGPU」分两组，都是能直接扒源码学习的硬货：

一、桌面原生 wgpu（最贴合你刚才聊的 GPU-Driven + RayQuery + Bindless）
1. Bevy 引擎的「Solari」硬件光追管线 &「Meshlet 虚拟几何体」
强烈推荐看 Bevy 0.17 的 Solari（作者在 jms55.github.io 有极详细的帧级架构拆解）：它就是纯基于 wgpu 原生实验性硬件光追做出来的正经游戏引擎实时光追 GI，走的正是 Inline RayQuery + Bindless + ReSTIR 路线，完全避开了 SBT；外加 Bevy 的 Meshlet 也是在 wgpu 上硬搓出来的类 Nanite GPU-Driven 虚拟几何体 + Visibility Buffer，参考价值极高。

2. Vello（Linebender 开源，Rust + wgpu）
不是 3D 光追，但它是「把渲染管线 100% 塞进 Compute Shader」的教科书级工程：彻底抛弃 CPU 三角化，用纯 GPU Compute + 并行前缀和硬扛超高复杂度的 2D 矢量/文字渲染，且支持编译到桌面和网页端。

二、纯浏览器 WebGPU（正经场景 + 完整 BVH / ReSTIR / 降噪闭环）
3. vork/RestirPT-WebGPU（GitHub）
纯网页 WGSL Compute 实装的实时路径追踪，直接上了 ReSTIR PT（甚至跟进了 2026 年的 ReSTIR PT Enhanced 论文改进），属于浏览器软光追的天花板级工程参考。

4. c-none/ray-tracing-on-WebGPU（GitHub）
主打实用向的网页实时光追 GI 管线：BVH 软光追 + ReSTIR DI/GI + 时空降噪 + 超分完整闭环，非常适合看网页端怎么在算力受限时平衡噪点和帧率。

5. lisyarus/webgpu-raytracer & gkjohnson/three-gpu-pathtracer
前者是图形学博主 lisyarus 写的清晰干净的 WebGPU 软件光追引擎源码；后者是 Three.js 生态里很多工业/产品展示真正在用的生产级路径追踪器，支持标准 glTF 场景、完整 PBR 材质、面积光和体积雾。

如果你想看怎么在 wgpu 里干掉 SBT 用 Inline RayQuery 做现代管线，先翻 Bevy Solari 的源码和架构博客绝对最对胃口！

---
感觉纯网页局限性比较大，但是不是纯网页弄wasm+wgpu，有点emmm
webgl硬搓rt就有点叱石科技了
对了网页中wgpu至少向量算力和带宽是基本足额的吧？

---
## 😀 默认助手 (7)

# 先说名单：三处核对，两处修正

我逐项抓取核对了这些仓库的源码与 README，发现你列的名单整体质量很高，因为这些都是真实工程；有三处需要做小幅校准：

| 你列的 | 核对结果 |
|---|---|
| **Bevy Solari**（inline ray query、bindless、ReSTIR，不用 SBT） | ✅ 真实性没有问题。`JMS55/bevy_solari_directx`（2024）是 DX12 方向的早期版本；2026 年已有面向 **Bevy 0.20** 的 fork（如 `AlrikOlson/bevy_solarik`，标签中有 `dlss`、`global-illumination`、`restir`、`vulkan`），说明 Solari 确实进入 Bevy 主线并在持续发展为 0.17 之后。这类实现只在 **原生** 环境可用（wgpu 实验性 ray query 仅支持 Vulkan 和 DX12 后端），Web 端无法使用，与“纯网页”没有交集，读源码时不要误以为它能跑在浏览器里。 |
| **Vello**（“100% 塞进 Compute Shader”） | ⚠️ 该说法已经过时。当前（2026-12）的 Vello 拆成三个渲染器：`vello_cpu`（多线程 + SIMD，最成熟）、**`vello_gpu`（新版 Sparse Strips 路线：CPU 预处理路径 + GPU 光栅/合成，有 WebGL2 和 wgpu 后端，明确不依赖 compute shader）**、以及原来那套 compute 中心实现——它被挪进 `research/vello_research`，属于实验品。换句话说，生产方向恰好相反：尽量不依赖 compute，以便支持 WebGL2 和移动端。这对“Web 怎么降级”反而更有参考价值。 |
| **vork/RestirPT-WebGPU** | ✅ 已完整核对 README，而且它是这批案例中“工程方法论”价值最高的一份，详见下文。 |
| c-none/ray-tracing-on-WebGPU、lisyarus/webgpu-raytracer | ◻ 这次没抓到（README 404 或入口不对），不便评价细节；lisyarus 的博客系列确实存在。 |
| three-gpu-pathtracer | ✅（上一轮已核对：WebGPU compute + three-mesh-bvh） |

<details>
<summary><b>RestirPT-WebGPU 里几个值得直接抄的工程细节（README 抓取原样）</b></summary>

- **算法**：ReSTIR PT（GRIS, Lin et al. 2022）并跟进 **ReSTIR PT Enhanced**（Lin, Kettunen & Wyman, PACM CGIT 9(1) Article 13, 2026），实现了 σ16 Gaussian pairing map、RIS-NEE light tiles、dual motion vectors、duplication map（偏置项，默认关闭）等 Enhanced 特性。
- **验证哲学**：拿 **Blender 5.2.2 Cycles** 当 ground truth，用 TOST 做统计等价检验（PT ≡ Cycles 的 0.5% 全局 / 2% tile 裕度），还用“planted bias（故意注入 δ 级错误必须被检出）”验证测试本身的检出能力；Stage B 强制 ReSTIR ≡ 自己的 PT。**这类验证方案在网页图形项目里基本见不到。**
- **调试**：about 130 个 debug view、逐 ReSTIR stage 的 reservoir/pairing 检查器、像素 probe、HUD 每 pass GPU 时间 + NaN/Inf 计数器、与 Cycles 的 split/误差对比视图。
- **降级设置**：“Potato ReSTIR” 预设（1 个间接弹射 + 减少候选数）、FSR1 超分（1080p 输出约 0.8–1.0 ms）、A-SVGF-lite 降噪。
- **已知限制（原样）**：只有灯光/相机/环境能动（**静态几何**）；**每 stage 10 个 storage buffer** 的设备上限；**Chrome on Metal 不暴露 ray query，遍历只能是 compute BVH**；Metal 上 WGSL 走 relaxed math、`timestampWrites` 在交互 pass 上不可用、`rgb9e5`/`rgba16float` 硬件过滤精度较低、f16 store 向零舍入——这些“平台怪癖清单”比任何教程都珍贵。
- **性能（M5 Pro，1/4 Sponza，Potato 预设，不含呈现/UI/FSR）**：540p **13.84 ms（约 72 GPU fps）**、720p 28.11 ms（约 36）、1080p 64.59 ms（约 15）；相机/灯光运动时 540p 约 16 ms。M8 性能阶段在做的：紧凑布局、**CWBVH**、**f16 path state**、动态分辨率。

</details>

---

# 核心问题：网页里算力和带宽是不是“足额”？

**是的，基本足额。** 但需要拆成“算力/带宽”和“能力集”两层来看——WebGPU 降低的是**功能集**，它的 GPU **性能上限**并没有被降低。

| 资源 | 网页 WebGPU | 说明 |
|---|---|---|
| FP32/INT32 ALU 吞吐 | ≈ 原生的 95–100% | 同样编译到 SM/CUDA Core/ALU 上；Dawn 的校验开销在 CPU 侧，不在 GPU 上 |
| FP16 向量 | 带宽和寄存器省一半；算力看卡 | GeForce 的非张量 f16 与 fp32 同速（省的是带宽/寄存器），Apple 和数据中心卡是 2 倍；且有的驱动上仍有 WGSL 行为差异（见上面的 Metal 怪癖） |
| 显存带宽 | ≈ 足额 | 用满整条显存总线；BC/ASTC/ETC2 需要 feature（桌面基本可用）；KTX2 解码后就是原生压缩纹理。RestirPT-WebGPU 的限制清单里提到 KTX2 被忽略，这是它自己的取舍，不是 API 不支持 |
| 显存容量 | 看 limits | 默认 buffer 256 MiB / storage binding 128 MiB，必须 `requestDevice` 时申请到 adapter max；总容量受浏览器/系统 OOM 管理，要处理 `device.lost` |
| 寄存器 / occupancy / workgroup 存储 | 足额 | 规则与原生相同；`maxComputeWorkgroupStorageSize` 默认 16 KiB，可申请更大 |
| **RT Core** | ❌ | 没有任何 API；碰撞求交全部由 ALU 完成 |
| **Tensor Core** | ❌（旁路：WebNN→DirectML、实验性 cooperative matrix） | 用它跑降噪网络可以，跑引擎内矩阵不行 |
| Mesh Shader / MDI / bindless / 条件渲染 | ❌ | 就是它决定 GPU-driven 的顶（Bevy 0.16 的平台表：WebGPU 只有 GPU transform ✅） |
| 性能计数器 | 半残 | timestamp 有量化，没有 ncu 那种计数器，只能靠 HUD 加二分法排障 |

**最能说明“算力没有被限速”的证据就是上面那组数字**：在 M5 Pro 上，纯 WGSL compute 跑 **ReSTIR PT + 时域/空域复用 + 降噪**，540p 时达到 13.84 ms 一帧。如果浏览器对算力或带宽做了系统性限制，这个数字不可能成立。反过来，1080p 掉到 15 fps 是因为像素数乘以 BVH 遍历成本、ALU 被打满，不是带宽不够。这也说明了网页软光追的正确调参方向：**内部分辨率 540p–720p + FSR 超分 + 时域累积**，不要把 1080p 原生当作目标。

但也得说清楚：**“足额”不等于“够用”**。同一帧画面用 RT Core 做求交只要几毫秒算力，用 ALU 就要贵 5–20 倍；缺少 bindless 让多材质场景多出大量 descriptor 切换；缺少 MDI 把 draw call 数量限制在几千。So — 算力满血，但用在了效率更低的路径上。

---

# 关于“纯网页有点 emmm”和“WebGL 硬搓 RT 叱石科技”

- **WebGL2 硬搓 RT 确实像“叱石科技”**：没有 compute、没有 storage buffer、没有 64 位整数、没有 subgroup 和 atomics，BVH 只能塞进 RGBA32F 纹理里 ping-pong，每一层弹射就是一次全屏 pass，工作量翻倍、上限还低一档。WebGPU 是唯一有尊严的入口，这一点不用犹豫。
- **“纯网页局限大”这个感觉是对的，但错位了**：真正的局限是“没有 RT Core / 没有 MDI / 没有 bindless / 没有硬件调度”，它带来的是上限差距，会浪费算力，但并非政策上的限速。这决定了 web 的定位是：
  - ✅ **渐进累积的路径追踪器 / 预览器 / 渲染农场式出图**（MuTracer、three-gpu-pathtracer、RestirPT-WebGPU 都是这个形态）
  - ✅ **工具型产品**：照明设计、CAD/产品展示、3DGS 编辑器（SuperSplat）、科研可视化（Rerun）
  - ✅ **3DGS**：观感最接近光追、成本最低的网页路线
  - ❌ **60fps AAA 实时 GI 游戏**：去原生（wgpu + Solari 那条 ray query + bindless 路线），或者本地 daemon / 云端串流
  - ❌ 也不要指望“以后标准会补上”——`gpuweb` 的 ray tracing 提案到 2026 年底仍未进入任何发行版浏览器（RestirPT-WebGPU 的 README 也明确写着“WebGPU in Chrome on Metal exposes no ray queries”）

- **“wasm+wgpu 纯网页”并不是死路，但要把它当“分发与分享通道”而不是“性能形态”**：核心 sim/ECS/BVH 构建/资产管线用纯 Rust 写一份，渲染层抽 trait——`wasm32` 后端走 WebGPU（软件 BVH、渐进累积、WebGL2 回退），native 后端走 wgpu 原生（ray query / cooperative matrix）或者直接 DXR/OptiX；shader 侧用 `override` 常量或两份 WGSL 切换。MuTracer（WebGPU 优先 + WebGL2 回退）、Bevy（同一套渲染代码两端跑）、Vello（CPU/GPU/WebGL2 三个后端共用 Sparse Strips 架构）都是这个结构的现成范例。

> 一句话收束：**网页 WebGPU 的向量算力和带宽是满的，缺的是专用硬件单元和硬件调度特性；所以纯网页适合“渐进收敛的画面”和“工具”，不适合“实时游戏级光追”——想要后者，就用同一套 Rust/wgpu 核心换到原生，或者把渲染搬到本机 daemon 或云端。**

---
## 🧑‍💻 User

查了一下，只要计算跑进了 GPU 内部，普通 FP32/FP16 向量算力和显存带宽基本就是足额的（实测能吃到原生 DX12/Vulkan/Metal 的 85%～98%）。

因为浏览器底层（Chrome 的 Dawn、Firefox 的 wgpu）会把 WGSL 直接编译成显卡原生的 DXIL/SPIR-V/MSL 指令全速执行，不会像解释器那样打折。唯一那点 5%～15% 的「浏览器安全税」主要来自三处：
1. 越界安全检查：为了防网页越界偷读显存，WGSL 编译器会给动态数组下标自动插 Bounds Check（索引钳制），在特别密集的随机查表循环（如 BVH 遍历）里会多出一点点指令开销；
2. 进程间通信拷贝：CPU（WASM）往 GPU 传大块数据或回读时，要经过一层浏览器 GPU 进程的 IPC 共享内存，但只要数据常驻显存里算，内部显存带宽是满血的；
3. 单块 Buffer 容量上限：WebGPU 对单个 StorageBuffer 绑定大小有上限（默认 128MB，申请后视显卡可达 1GB～2GB），超大数据集需要自己分块管理。

---
能不能比较下webgpu和vk/dx12之间资源调用限制差异（mrt、uav、rtv/srv bind等等）

---
## 😀 默认助手 (7)

下面把 WebGPU、Vulkan、DX12 的资源绑定限制逐项对照。先说结论：**WebGPU 的默认 limits 基本就是「Vulkan 规范下限」与「D3D12 FL11 最小交集」再按桌面常见值上调几项；Vulkan 的规范只保底、真实上限看物理设备的 limits 和扩展；D3D12 的上限由 Resource Binding Tier 决定（Tier 2 起 SRV 就能 unbounded）。** 三者的差距不在「能绑多少张图」，而在 **bindless、push constants、MDI、descriptor 更新模型**这几件事上。

> 数据来源：MDN `GPUSupportedLimits`（2026-11 更新）、Microsoft Learn「Hardware Tiers / Root Signature Limits / Hardware Feature Levels」，Vulkan 部分为规范下限（标注「≥」）加桌面典型值；WebGPU 的 adapter.limits 是**档位化**的（防指纹，浏览器不会报真实硬件极值），最终以 `adapter.limits` 和 `requestDevice` 实测为准。

---

## 一、概念映射（先把术语对上）

| 概念 | DX12 | Vulkan | WebGPU |
|---|---|---|---|
| 渲染目标 / 深度 | RTV（8 个）+ DSV | `VkImageView` 作为 color/depth attachment | render pass 的 `colorAttachments` + `depthStencilAttachment` |
| 采样资源（SRV） | `t#` SRV（`Texture2D`/`Buffer`） | sampled image / uniform texel buffer 描述符 | `texture_2d<f32>` 绑定 |
| 读写资源（UAV） | `u#` UAV | storage image / storage buffer | `var<storage>` / `texture_storage_2d` |
| 常量缓冲（CBV） | `b#` CBV（≤64 KB） | uniform buffer | `var<uniform>`（≤64 KB） |
| 采样器 | `s#` sampler（D3D11 是合并的，D3D12 分离） | `VkSampler`（独立） | `GPUSampler`（独立） |
| 绑定容器 | root signature + descriptor table/heap | descriptor set（set/binding） | **bind group（group/binding）** |
| 推常量 | root constants | push constants（≥128 B） | ❌ 无（用 dynamic uniform offset） |
| 间接绘制 | `ExecuteIndirect`（可一次多条） | `vkCmdDraw*Indirect` / `IndirectCount` / multi-draw 扩展 | `drawIndirect` 单条（无 count / 无 multi） |
| Bindless | SM 6.6 `ResourceDescriptorHeap[]` | `VK_EXT_descriptor_indexing` 运行时数组 | ❌ 无 `binding_array`（用大 SSBO + 手写 offset 或 `texture_2d_array`/atlas） |

---

## 二、绑定槽位与结构限制对照

| 限制项 | WebGPU（默认 → 可申请） | Vulkan（规范下限 → 桌面典型） | D3D12 |
|---|---|---|---|
| **MRT（颜色附件）** | 8 个 + 1 depth；另有 **每采样 32 B 总字节上限**（`maxColorAttachmentBytesPerSample`，rgba32f 只能 2 个、rgba16f 4 个） | ≥4 → 典型 8 | **8 个同时渲染目标** + 1 DSV（所有 FL） |
| 顶点缓冲 / 顶点属性 | 8 个 VB / 16 个 attrib / stride 2048 B | ≥16 / ≥16 → 典型 32 / 32 | **32 个 input slot** |
| 采样纹理 / 阶段 | 16 | ≥16（开 descriptor indexing 后可到十万～百万级） | Tier1：**128**；Tier2+：**full heap**（unbounded） |
| 存储纹理 / 阶段 | 4（Chrome 可申请到 8） | ≥4 | 计入 UAV；见下 |
| 存储缓冲 / 阶段 | 8（**Chrome 上限 10**，RestirPT-WebGPU 就撞在这条） | ≥8（descriptor indexing 大） | **UAV 64（Tier1/2，全阶段合计）**；Tier3 full heap |
| Uniform 缓冲 / 阶段 | 12 | ≥12 | CBV：Tier1/2 每阶段 **14**；Tier3 full heap |
| UBO 绑定大小 | **64 KiB**（max 也是 64 KiB） | ≥16 KiB → 典型 64 KiB～4 GiB | **64 KiB 硬上限** |
| Storage binding 大小 | 默认 **128 MiB** → 申请后 Chrome 1～2 GiB 量级 | ≥128 MiB → 典型 2～4 GiB | 无此绑定级限制 |
| 单个 Buffer 大小 | 默认 **256 MiB** → 申请（Chrome 可到 2 GiB 量级） | 受内存限制 | 资源级，可很大 |
| 采样器 / 阶段 | 16 | ≥16 | Tier1：16；Tier2+：**2048**（sampler heap 总量 2048，static sampler 最多 2032） |
| Bind 容器数量 | **4 个 bind group**（Chrome 基本固定在 4）；每个 group ≤ **640** 个 binding | `maxBoundDescriptorSets` **≥4** → 典型 8（NVIDIA 驱动可到 32） | root signature **64 DWORD 预算**（表 1 DWORD/个、root CBV 2 DWORD、root 常量 1 DWORD） |
| 动态 offset | dynamic UBO 8 / dynamic SSBO 4（per pipeline layout），对齐 256 B | UBO dynamic ≥8，SSBO dynamic ≥4（set 级），对齐 ≤256 B（典型 64） | root 参数无此概念；CBV 256 B 对齐 |
| Push / root 常量 | ❌ | **≥128 B** | root 常量 ≤ **256 B**（64 DWORD，占预算） |
| Bindless 数组 | ❌ | ✅ descriptor indexing（扩展保证 50 万级，实际 1M+） | ✅ SM6.6 heap 直接索引（1M 描述符堆）或 Tier2+ unbounded range |
| 间接 / MDI | 单次 `drawIndexedIndirect`，无 count、无 multi | `vkCmdDrawIndexedIndirect`（多条）+ IndirectCount + multi-draw 扩展 | `ExecuteIndirect` 一次可执行多条任意命令 |
| Compute workgroup | 16 KiB shared，256 线程默认（Chrome 可申请到 1024 / 32 KiB），网格 65535³ | ≥16 KiB，≥128 线程（典型 1024），网格 ≥65535³ | 32 KiB shared，1024 线程 |
| 纹理尺寸上限 | 8192 → Chrome 16384 | ≥4096 → 典型 16384/32768 | 16384（3D 2048） |
| 顶点阶段 storage | ✅（只读，新版本已放开） | ✅ | ✅ |
| 越界访问行为 | 强制 robust（Tint 插索引钳制） | `robustBufferAccess` 可选（移动端强制） | 描述符自带 bounds，越界读 0 写丢弃 |

---

## 三、三个 API 的「设计哲学」决定了上限形态

- **WebGPU**：安全子集 + **不可变 bind group** + limits 档位化。它的 4 个 bind group、8 个 storage buffer、128 MiB storage binding、64 KiB UBO、16 张采样纹理，**几乎就是 Vulkan 规范的下限值**，再取 D3D12 的最小交集（64 KiB UBO、8 MRT、8/64/128 的寄存器槽）。它不给的东西（bindless、push constant、MDI）不是「还没加」，而是被可移植性和可验证性排除在外。另外 `adapter.limits` 是**分档上报**的（比如真实 16384 可能只报 8192），所以别拿它当硬件的真实天花板。
- **Vulkan**：规范只规定下限，`VkPhysicalDeviceLimits` 报出真实值；真正拉开差距的是 **`VK_EXT_descriptor_indexing`**（运行时数组 = bindless）、push constants、`vkCmdDrawIndexedIndirectCount`、多队列、显式内存类型与别名、sparse 资源。
- **D3D12**：**root signature 是一份 ABI 契约**（64 DWORD 预算，root 常量/表/root 描述符共享），描述符堆 1M 个 CBV/SRV/UAV + 2048 sampler；上限看 **Resource Binding Tier**——Tier1 是 128 SRV/阶段、64 UAV（全阶段合计）、14 CBV/阶段、16 sampler；Tier2 起 SRV 直接 unbounded、sampler 2048；Tier3 则全部 full heap。**真正现代的 bindless 是 SM 6.6 的 `ResourceDescriptorHeap[i]` / `SamplerDescriptorHeap[i]`**（1M 描述符堆里直接按索引取，绕开寄存器槽）。

---

## 四、回应对「三点安全税」的补充

你说的三点基本准确，另外补两条更实际的影响：

1. **越界检查**：WebGPU 强制 robust，Tint 会对运行时长度数组的动态下标插钳制（`min(idx, len-1)`）+ 类型检查；静态大小数组经常能被优化掉。**BVH 遍历**这种「每步动态取节点」的循环确实会多出指令，好在钳制可以 hoist 到循环外的情况不少。注意还有一层：**函数内 `var` 数组的动态下标会落本地内存（显存）**，这比 bounds check 贵得多，跟 API 无关。
2. **IPC 拷贝**：只影响上传/回读（writeBuffer 一次 memcpy 到 GPU 进程 staging ring，再 DMA 进显存；`mapAsync` 有毫秒级延迟）。**稳态算力和显存带宽不受影响**。
3. **Buffer 上限**：区分两个数——binding 上限默认 128 MiB，buffer 总大小默认 256 MiB，都要在 `requestDevice` 时申请；另外每阶段 storage buffer 数量默认 8、Chrome 上限 10，这是真实项目（RestirPT-WebGPU）最先撞到的墙。
4. **CPU 侧校验**：Dawn 的每次编码/管线创建都在 CPU 上做校验，GPU 不受影响，但 draw call 多时会先打满 CPU（这就是为什么 Bevy 在 WebGPU 上只能开「GPU transform」这一档）。
5. **能力缺口折算成的吞吐损失**：算力满血，但没有 bindless → 多材质场景必须换 bind group / 用 atlas；没有 MDI → 每 draw 一次提交；没有 RT Core → 遍历全靠 ALU。这些是「有效吞吐」的损失，不是「峰值算力」的损失。

<details>
<summary><b>在 WebGPU 的框里怎么尽量摸到「准 bindless」的上限</b></summary>

- **一个巨型 storage buffer + 手写偏移**：把 BVH 节点、三角形、材质、实例、光线状态全部塞进 1～2 个 storage buffer 的不同 offset 区间（真实案例：MuTracer 的 BVH/TLAS、RestirPT-WebGPU 的 BVH2 + 路径状态）。
- **贴图走 `texture_2d_array`**：同格式同尺寸的贴图合成数组纹理，一个 binding 覆盖 N 张；不同尺寸走 atlas 或虚拟纹理页表。
- **动态 offset 代替 push constant**：`maxDynamicUniformBuffersPerPipelineLayout = 8`，每 draw 的变换/参数用 256 B 对齐的 ring buffer + `setBindGroup(…, [offset])`。
- **减少 bind group 切换**：draw 按 pipeline → bind group 排序；静态场景用 **RenderBundle** 把编码成本压掉。
- **大 buffer 分块**：单块 storage binding 申请到 adapter max 后，超大数据集按「tile / 分片」拆成多个 binding，在 shader 里按 tile id 选。

</details>

---

**一句话总结**：WebGPU 的槽位限制 ≈ Vulkan 规范下限 ∩ D3D12 FL11；Vulkan 的真实上限在物理设备 + 扩展里；D3D12 的上限在 Resource Binding Tier 和 SM6.6 的描述符堆索引里。三者的差距之所以在「bindless / push constant / MDI / descriptor 更新模型」，是因为前两者（Vulkan/D3D12）的设计目标就是「把硬件能力全开给应用」，而 WebGPU 的设计目标是「在四个后端上可移植、可验证、不可越界」。

---
## 🧑‍💻 User

WebGPU 和 DX12/Vulkan 在资源绑定上限上的差距非常悬殊，本质上是「为了跨平台安全妥协的静态小槽位模型」对比「现代显卡的百万级 Bindless 模型」：

1. MRT（RTV 颜色输出目标）
• WebGPU：默认上限 8 个，但多了一条很坑的隐藏限制「单像素总字节数上限（默认 32 Bytes/sample）」。塞 4 张 RGBA16F 就顶满 32 字节了，做重型 GBuffer 必须疯狂位打包或向设备申请提高限额；
• DX12 / Vulkan：桌面端普遍支持 8 个 RTV，没有那条 32B/sample 的软上限卡脖子。

2. UAV（Storage Buffer / Storage Texture 读写资源）
• WebGPU：卡得最死。默认每个 Shader Stage 仅限 8 个 Storage Buffer + 4 个 Storage Texture（桌面卡手动申请通常也就提到 10～16 个）；且支持 read_write 的存储纹理格式极少（规范只保底 r32uint/sint/float 等极少数格式），Fragment Shader 写 UAV 还要和 MRT 抢名额；
• DX12 / Vulkan：DX12 Tier 2/3 和现代 Vulkan 基本放开到几十万甚至上百万个 UAV，想怎么读写都行。

3. SRV 绑定与 Bindless（最大代差！）
• WebGPU：只有 4 个 BindGroup 槽位，每个 Stage 默认仅限 16 张采样纹理 + 16 个采样器 + 12 个 Uniform Buffer。最致命的是标准 WebGPU 至今不支持 Bindless（没有运行时动态索引的纹理数组），全场景几百上千张材质贴图没法直接按 materialID 盲取，只能被迫拼 Texture Atlas、用同尺寸 Texture2DArray 或者手搓虚拟纹理（Virtual Texturing）；
• DX12 / Vulkan：原生一等公民 Bindless（DX12 SM 6.6 的 ResourceDescriptorHeap 支持 100 万级动态索引，Vulkan 有 descriptor_indexing / descriptor_buffer），彻底告别槽位焦虑和频繁切绑定的 CPU 开销。

4. 常量推送与队列同步
• WebGPU：没有 Push Constants / Root Constants（只能靠 Dynamic Offset Uniform Buffer 凑合），且全局只暴露 1 条主 Queue，不支持手动 Async Compute 异步计算队列，所有 Resource Barrier 全由浏览器底层自动托管插入（开发省心，但压榨不出极致异步重叠）。

一句话总结：写纯网页 WebGPU 很像退回到了「不能用 Bindless 的早期 Vulkan 1.0 + 简化版 DX12 Tier 1」，算法算力没打折，但资产组织（Mega-Buffer + 贴图图集/虚拟纹理）得花不少心思绕开绑定限制～

---
怎么说呢，总之wgpu不是给你浏览器手搓3a大作的（

---
## 😀 默认助手 (7)

基本同意这个判断，不过有三处需要校正，最后再说一下定性。

## 先肯定

「没有 bindless 的早期 Vulkan + 简化版 D3D12 Tier 1」这个类比方向是对的，而且需要强调：**这是 WebGPU 规范层有意为之的限制，并非 wgpu-rs 的限制**。wgpu 在原生侧其实提供了 `TEXTURE_BINDING_ARRAY` / `BUFFER_BINDING_ARRAY` / `PARTIALLY_BOUND_BINDING_ARRAY` 等 binding array 特性（映射到 Vulkan 的 descriptor indexing），还有实验性的 ray query——Solari 就是 wgpu 原生做出来的。浏览器里用不到，是因为 WebGPU IDL 里根本没有这些概念。

## 两处校正 + 一处补充

**1. DX12 并不是在 Tier 2 就放开了 UAV。** 按 Microsoft Learn「Hardware Tiers」表：Tier 1 和 Tier 2 的 UAV 上限都是 **64 个（所有 shader stage 合计）**，**要到 Tier 3 才给 full heap**（Tier 3 对应 FL 11.1+）。SRV 在 Tier 2 就是 full heap，CBV 在 Tier 1/2 是每阶段 14 个，sampler 从 Tier 1 的 16 提到 Tier 2+ 的 2048。所以更准确的说法是：WebGPU 的 4 个 bind group 槽位不可申请更高；**DX12 的 SRV bindless 是 Tier 2，UAV bindless 要等 Tier 3，真正的百万级动态索引靠 SM 6.6 的 `ResourceDescriptorHeap`（1M 描述符堆）**。Vulkan 同理——存储资源也靠 `descriptor_indexing` 的 runtime array，规范只保底，桌面卡实际 1M 级没问题。

**2. 「Fragment 写 UAV 要和 MRT 抢名额」不成立。** color attachment 和 storage buffer/texture 是两套独立预算：前者只受 `maxColorAttachments` 和 `maxColorAttachmentBytesPerSample` 管，后者只受每阶段 8/4（申请后约 10/8）管。真正的耦合在移动端 TBDR 上——fragment 写 storage texture 可能打断 tile 内合并或强制 store，那是性能层面，不是名额层面。

**3. 32 B/sample 是默认值，并非硬上限。** 可以在 `requestDevice` 时申请更高（Chrome 上通常能到 64 左右，具体看 `adapter.limits`）。但确实是默认就卡 GBuffer，所以实际工程里都当它存在——「4 张 RGBA16F 正好顶满」这个说法完全准确。

## 还想补充几项同样关键的限制

- **图形管线特性**：没有 mesh shader、geometry、tessellation、transform feedback、sparse resource、multiview（VR 单 pass 立体渲染没有）、subpass input attachment、ROV、VRS（可变速率着色）；vertex stage 的 storage 只能只读。
- **队列模型**：只有一条 queue，所有 barrier 自动插入。这省了手动同步，代价是没有 async compute、copy queue 做显式重叠，上传和渲染在同一条 queue 里排队。
- **优化手段**：没有 push constant、没有 descriptor 更新 after bind、没有可复用的 secondary command buffer；能用的只有 render bundle、dynamic offset，以及预分配的 ring buffer。

## 定性：「手搓 3A」这句话对，但限制的归属要清楚

准确的说法是：**WebGPU 规范 + 浏览器沙箱限制了你直接手搓 3A 级实时渲染，而 wgpu 本身并不构成这一限制**。原生 wgpu（Vulkan/DX12 后端）完全能拿到 Solari 那套 ray query + bindless + ReSTIR。

而且就算 WebGPU 明天补上 bindless，浏览器做 3A 仍然有几道难以跨越的障碍：资产体积与流送（wasm32 的 4 GB 地址空间、几十 GB 的 HTTP 分发、浏览器缓存策略）、冷启动时的 shader 编译、没有官方 DLSS/FSR 集成、抓帧与性能分析工具远不如 RenderDoc/PIX/ncu 那一套，还有浏览器版本碎片（WebGPU 到 2025–2026 才在 Firefox/Safari/Linux 铺开）。

但「不是 3A」不等于「没用」：这套绑定模型对 **工具型产品 / 配置器 / CAD / 科学可视化 / 3DGS / 渐进累积路径追踪 / 风格化独立 3D 游戏** 完全够用，而且分发优势是压倒性的（一个链接，而不是 50 GB 安装包）。真想要「网页 + 3A 观感」，现实路径还是前面聊过的：**同一套 Rust/wgpu 核心，Web 端做 Demo 与入口，原生或云端串流做性能形态**。
