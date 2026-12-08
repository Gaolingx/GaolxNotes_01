# Mali GPU的UAV读写限制

## 🧑‍💻 User

mali gpu对uav读写有限制吗

---
## 😀 默认助手 (7)

## 结论：有，但并非无法使用；它受一系列硬性上限和大量架构性代价限制

“UAV”是 D3D11/12 的叫法，在 Mali 上对应 **Vulkan 的 storage buffer/storage image**、**GLES 3.1 的 SSBO + image load/store**、**OpenCL 的 buffer/image**。Mali 全系支持这套东西的程度差别很大，下面分三层说：能不能用、能用到多大、用起来有什么坑。

---

### 1. 支持情况（这一层确实会不支持）

| 架构 | 代表型号 | UAV 能力 |
|---|---|---|
| Utgard | Mali-400/450/470 | **完全没有**。仅 GLES 2.0，无 compute、无 SSBO、无 image load/store |
| Midgard | T6xx/T7xx/T8xx | 有（T7xx 起 GLES 3.1 + compute；部分型号 Vulkan 1.0），原子操作、image 读写都有，但性能保守 |
| Bifrost | G31–G76 | 完整支持，Vulkan 1.1 |
| Valhall / 5th Gen | G57–G715、G1-xx | 完整支持，Vulkan 1.2/1.3，支持 descriptor indexing 等 |

另外两个容易误判的点：

- **D3D 特性级别**：如果你走 D3D11（或 ANGLE 转译），`FL9_3` 根本没有 UAV 和 compute，必须 `FL10_0+`；Mali 在 DX 生态里本就很少直接暴露，所以“UAV 不可用”通常出在 feature level 上，不在 GPU 硬件上。
- **驱动/API 选择**：同一个 Mali-G52 在 GLES 3.0 上下文下没有 SSBO；在 GLES 3.1、Vulkan 下才有。Android 上不少 App 仍运行在 ES 3.0 上下文。

---

### 2. 硬性上限（数量、大小、格式，必须运行时查询）

这些数值随型号和驱动版本变化，不要硬编码：

<details>
<summary><b>Vulkan 侧典型受限项</b></summary>

- `maxPerStageDescriptorStorageBuffers`、`maxPerStageDescriptorStorageImages`：移动端普遍偏小，**per-stage storage image 经常只有个位数**（$4$ 这类值很常见），远处不像桌面的 $8\sim64$。
- `maxStorageBufferRange`：Mali 常见 $128$ MB 量级，超大 buffer 需要分块。
- 格式：storage image 可用的格式必须查 `vkGetPhysicalDeviceFormatProperties` 里的 `VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT` / `..._ATOMIC_BIT`。规范强制支持的只有 R32G32B32A32/R32G32/R32 的 UINT/SINT/FLOAT 等少数几种；`R8/R16 UNORM`、`RGB10A2` 这类要靠 `shaderStorageImageExtendedFormats`，不一定有。
- `shaderStorageImageWriteWithoutFormat`：有的 Mali 驱动报 `false`，此时 shader 里**必须写 `layout(format=...)` 格式限定符**，否则编译/校验失败。
- `shaderBufferInt64Atomics`、`shaderImageInt64Atomics`：基本别指望，64 位原子操作在移动端普遍不支持。
- 采样数、多采样 UAV、以及某些 image atomic 的格式组合，也要逐项查 feature。
</details>

<details>
<summary><b>GLES 侧典型受限项</b></summary>

- `GL_MAX_VERTEX_SHADER_STORAGE_BLOCKS` / `..._FRAGMENT_...` / `..._COMPUTE_...`，以及 `GL_MAX_*_IMAGE_UNIFORMS`：Mali 上 fragment 阶段的 image 数量往往最小。
- `GL_MAX_SHADER_STORAGE_BLOCK_SIZE`、`GL_MAX_COMPUTE_WORK_GROUP_*`。
- 需要 `GL_ARB_shader_image_load_store` 等价能力（ES 3.1 核心）；ES 3.1 里 image 读写**必须**声明 `layout(binding, format)`。
</details>

---

### 3. 架构性限制（真正的重点，使用不当时性能会明显下降）

Mali 是 **TBDR（分块延迟渲染）** 架构，这带来一批“能用但行为和桌面不一样”的地方：

1. **片元着色器里写 UAV 代价高**。写 storage image/SSBO 会打断 tile 内的纯片上流程，驱动器可能需要 flush/resolve，并对后续读取插入等待。ARM 官方优化指南对此的立场很明确：片元阶段尽量用 **input attachment / framebuffer fetch（GL_EXT_shader_framebuffer_fetch）** 做读改写，而不是用 UAV。
2. **一致性要靠显式 barrier**。Mali 没有独立的 UAV cache 层级，数据走 L2；跨 pass、跨 dispatch 读写必须 `vkCmdPipelineBarrier` / `glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT)`，且 shader 里跨调用读写要 `coherent`/`volatile` 限定。barrier 插得过多会把 tile 流水打断，插得不够会读到旧数据。
3. **全局原子很慢**。32 位 SSBO/image 原子是支持的，但在 L2 上串行化，比桌面 GPU 差很多。常规做法：`subgroupAdd` 先做组内规约，再每个 workgroup 只发一次全局原子。
4. **同一 draw/dispatch 内读写同一块 UAV、或把某纹理同时当 attachment 和 UAV，都是未定义行为**。这条所有 GPU 通用，但在 Mali 上表现得尤其“看驱动脸色”（可能是花屏，也可能是随机旧值）。
5. **Midgard 老设备的额外坑**：`mediump` 精度问题（SSBO 里的高精度数据被降精度）、image 写入与 `gl_FragCoord` 相关优化冲突、以及历史驱动对 image load/store 的编译回退（性能断崖）。Bifrost/Valhall 好很多。
6. **顶点/几何阶段写 SSBO**：API 层允许，但 Mali 上顶点阶段的 SSBO 写会跟 geometry 的 tile 内存（Mali 上约 $180$ MB 的 varying 缓冲）抢带宽，且老驱动有 per-stage 绑定数限制，容易触发 `DEVICE_LOST`。

---

### 4. 引擎层常见的“限制”其实来自这里

- **Unity**：`SystemInfo.supportsComputeShaders` 在 ES 3.0 设备上为 false；UAV 相关上限看 `SystemInfo.maxComputeBufferInputsFragment` 等，若为 $0$ 就说明该阶段不能绑 UAV。移动端 GraphicsFormat 的 `R32_SFloat` 等是否可写也要用 `SystemInfo.IsFormatSupported(..., FormatUsage.LoadStore)` 查。
- **UE**：移动端 compute/UAV 基本要求 Vulkan 路径，ES3.1 路径只覆盖部分功能。
- 很多“Mali 不支持 UAV”的报障，最后定位到的是 **ES3.0 上下文**、**FL9_3** 或 **format 未开 LoadStore**，而不是 GPU 本身。

---

### 5. 怎么在设备上一分钟自查

```cpp
// Vulkan：打印真正生效的上限
VkPhysicalDeviceLimits lim = props.limits;
printf("SSBO/stage=%u  StorageImage/stage=%u  maxSSBORange=%llu\n",
       lim.maxPerStageDescriptorStorageBuffers,
       lim.maxPerStageDescriptorStorageImages,
       (unsigned long long)lim.maxStorageBufferRange);
// 格式是否可做 UAV
VkFormatProperties fp;
vkGetPhysicalDeviceFormatProperties(dev, VK_FORMAT_R8G8B8A8_UNORM, &fp);
bool ok = fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
```

```c
// GLES：直接读
GLint n; glGetIntegerv(GL_MAX_FRAGMENT_IMAGE_UNIFORMS, &n);
glGetIntegerv(GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS, &n);
```

也可以直接翻 [vulkan.gpuinfo.org](https://vulkan.gpuinfo.org) 上同型号 Mali 的真实上报值（搜 `Mali-G` 即可），比猜靠谱。

---

### 需要你补充的信息

为了给出更针对性的答案，能否说明一下：

1. 目标 API 是 **Vulkan / GLES 3.1 / D3D11(或 ANGLE) / OpenCL**？
2. 具体机型或型号（如 Mali-G52 MC2、G715）？
3. 遇到的是**功能不可用（编译/绑定失败）**，还是**能运行但出现花屏、数据错、掉帧**？

第 3 点尤其关键：前者通常是上限或格式问题，后者基本都是一致性和 barrier 问题，解法完全不同。
