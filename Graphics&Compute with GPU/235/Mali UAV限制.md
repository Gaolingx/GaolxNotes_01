# Mali UAV限制

## 🧑‍💻 User

mali gpu对uav读写有限制吗

---
## 😀 默认助手 (7)

## 先说结论

**功能上支持，但 Mali 作为 TBDR（Tile-Based Deferred Rendering）架构，UAV 读写有一整套“能实现，但受限甚至有代价”的约束。** 这些限制属于架构层面，并非 Mali 不支持。

先澄清概念：严格来说 **Mali 没有 DirectX 的 UAV**（Mali 不走 D3D 路径），你说的 UAV 在 Mali / Android 上对应的是：

| DX 概念 | Vulkan（Mali 主流 API） | GLES |
|---|---|---|
| UAV（Buffer） | Storage Buffer（SSBO） | `GL_SHADER_STORAGE_BUFFER` |
| UAV（Texture） | Storage Image | Image Load/Store |
| UAV 原子 | SSBO/Image atomics | `atomic*` |

下面按“是否支持、怎么受限、性能代价、怎么规避”四层说。

---

## 1. 各代 Mali 的支持情况

| 架构 | 代表型号 | SSBO | Image Load/Store | Vulkan |
|---|---|---|---|---|
| Midgard | T760/T860 | ✅（ES 3.1） | ✅ 但实现路径较窄 | ❌ / 极少数 |
| Bifrost | G31/G51/G71/G72/G76 | ✅ | ✅ 完整 | 1.0 / 1.1 |
| Valhall | G57/G77/G78/G68/G710/G715、Immortalis | ✅ | ✅ 完整 | 1.1 / 1.2 |

**Midgard 可用，但需要谨慎使用**：早期 T 系列对某些 image 格式的 load/store 有 bug 和慢路径，实际项目里通常只用 SSBO 或干脆不用。

---

## 2. 真正会带来麻烦的限制

<details>
<summary><b>A. 一致性：读写不自动可见（最常见的问题）</b></summary>

Mali 没有统一的硬件一致性域：**写入走 write buffer，读取走 texture cache**。所以：

- 同一次 dispatch / draw 内：写入后再读取同一地址，**必须**用 `memoryBarrier()` / `coherent` / `volatile`，否则可能读到旧值；
- 跨 pass / dispatch：必须插入 pipeline barrier（`vkCmdPipelineBarrier`），不能只依赖 `VkMemoryBarrier` 的“编译器已经排序”的直觉；
- `coherent` 在 Mali 上不一定免费，能不用就不用，优先使用显式 barrier。

GLES 里同理：`glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT)`。
</details>

<details>
<summary><b>B. 别名 / 反馈回路：不能一边当 RT 一边当 UAV</b></summary>

- **同一张 image 既做 framebuffer attachment 又做 storage image 读写**（feedback loop）：GLES 里是 *undefined behavior*，Vulkan 里技术上能用 `VK_IMAGE_LAYOUT_GENERAL` 跑通，但 Mali 上意味着**每个 draw 都要把 tile flush 到 DRAM，再 load 回来**，性能会大幅下降，并连带废掉 transaction elimination 和 AFBC 压缩。
- Storage image **不能是 MSAA**（Vulkan 要求 `samples = 1`）。
- 同一资源同时绑定为 sampled texture 和 storage image：Vulkan 允许，但 Mali 上会退化为非压缩、非最优路径。
</details>

<details>
<summary><b>C. 格式与原子能力有限</b></summary>

- storage image 的可用格式是**子集**，必须查 `VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT`；`rgb10a2`、`r11g11b10`、部分 3 分量格式通常不支持。
- 小格式（R8/RG8/RGBA16 等）依赖 `shaderStorageImageExtendedFormats` 特性。
- **图像原子操作只支持 `R32_UINT` / `R32_SINT`**（这是 Vulkan 规范的下限，Mali 也是这个水平）。`R32_FLOAT` 可以存但不能 atomic（需要 `VK_EXT_shader_atomic_float`，Mali 支持情况随驱动/型号变化，需要查询）。
- SSBO / shared memory 的 32 位整型原子是稳的；**64 位整型原子、float 原子在较多 Mali 上不可用**。
- SSBO 的对齐要求：std430 下 `vec3`、数组 stride 容易出错，默认标量对齐行为在移动端尤其要显式指定。
</details>

<details>
<summary><b>D. 数量上限（per-stage 描述符）</b></summary>

Mali 的 `maxPerStageDescriptorStorageImages` / `StorageBuffers` 比桌面小不少，具体数值随型号和驱动变化，**不要硬编码**，运行时查 `VkPhysicalDeviceLimits`。
</details>

---

## 3. 性能：这才是 Mali 上 UAV 的真正代价

TBDR 的价值在于“几何/像素数据留在 on-chip tile memory，不写回 DRAM”。而 **UAV 访问直接走 L2 / DRAM，完全绕过这个优化**：

- 片元着色器里读写 UAV：强制 tile 的 external load/store，外部带宽直接上升；
- 一个 dispatch 里大量随机 UAV 访问：Mali 的线程调度以 warp/wave 为单位，随机访问容易变成带宽瓶颈，此时算术单元利用率往往很低；
- 所以 Mali 上的经验法则是：**能用 compute + SSBO 顺序访问，就不要用 fragment + 随机 UAV**。

一个典型的反例是把后处理链做成“一堆片元 shader 互相读写同一张 RT”，这在 Mali 上会比“compute 串行 pass + SSBO”慢很多。

---

## 4. 实践建议

1. **优先使用 SSBO，而不是 storage image 做通用读写**：Mali 的 buffer 路径更稳定、无格式限制、atomic 能力更全。
2. **只写不读的 UAV 最快**；读多写少时，考虑“texture 采样 + buffer 写”的混合方案。
3. **pass 之间强制 barrier**，不要在同一个 pass 内让一个 invocation 写、另一个 invocation 读。
4. **避免在 fragment shader 里做 UAV 写**，尤其避免与当前 render target 发生别名。
5. 需要在片元里保存中间数据时，优先考虑 **PLS（`EXT_shader_pixel_local_storage`）**——Mali 支持，数据留在 tile memory，这是 TBDR 上“片元级读写”的正确做法。
6. 运行时查询能力，不要假定：

```c
VkFormatProperties fp;
vkGetPhysicalDeviceFormatProperties(physDev, VK_FORMAT_R32_UINT, &fp);
bool canStorage = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
bool canAtomic  = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT) != 0;

VkPhysicalDeviceFeatures f;
vkGetPhysicalDeviceFeatures(physDev, &f);
bool extFmt = f.shaderStorageImageExtendedFormats == VK_TRUE;
```

7. 用 **Arm Mobile Studio / Streamline** 查看 `External Read/Write Bandwidth` 和 `Tiles`：UAV 相关问题几乎总在这两个计数器上有直接表现。

---

## 需要说明的不确定性

具体数值上限（每 stage 的 storage buffer/image 数量、是否支持 float atomic、`shaderStorageImageExtendedFormats` 的具体格式表）**因 Mali 型号和驱动版本而异**，我给的是架构层面的规律，不能替代 `vkGetPhysicalDeviceProperties` / `vkGetPhysicalDeviceFormatProperties` 的运行时查询。如果你能提供具体型号（比如 Mali-G715）和 API（Vulkan / GLES），我可以把限制收敛到那一代的具体能力表。
