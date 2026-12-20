# 移动端GPU的64位原子支持情况

## 🧑‍💻 User

移动端gpu支持64位原子操作吗

---
## 😀 默认助手 (7)

## 一句话结论

**默认不支持。** 移动端 GPU（Mali、Adreno、PowerVR、Apple GPU）的原生原子 ALU 普遍是 **32 位**；64 位原子只能通过**可选扩展**获得，而且实际支持率很低、性能也差。所以工程上应当**按“不支持”来设计**，把 64 位原子的能力当成加分项，不要当成基线能力。

---

## 各 API 层的支持情况

| API | 64 位原子的支持方式 | 移动端实际可得性 |
|---|---|---|
| **OpenCL** | `cl_khr_int64_base_atomics` / `cl_khr_int64_extended_atomics`（核心规范只有 32 位原子） | 参差不齐：Adreno 多数支持；Mali-G 系列基本没有 OpenCL；PowerVR 部分支持 |
| **Vulkan** | `VK_KHR_shader_atomic_int64` + `shaderInt64` feature | 少数设备支持；Mali 多数 `shaderInt64=false`，直接没戏 |
| **Metal** | **不存在**。MSL 原子类型只有 `atomic_bool/int/uint/float` | 全部 Apple GPU：不支持 |
| **OpenGL ES 3.1 / 3.2** | `GL_EXT_shader_atomic_int64`（极少见），核心只有 32 位 | 基本不支持 |
| **WebGPU / WGSL** | 无 i64 原子类型 | 不支持 |
| **CUDA（Tegra 等）** | `atomicAdd(unsigned long long*)`，sm_35/sm_60+ | Tegra 可以，但 Tegra 不算典型“移动端” |

---

<details>
<summary><b>各厂商细节（以实测为准，驱动/固件版本差异很大）</b></summary>

- **Arm Mali（Bifrost / Valhall）**
  - Vulkan: `shaderInt64` 通常为 `false`，`VK_KHR_shader_atomic_int64` 基本拿不到 → 从硬件层面就不支持 64 位整数运算，谈不上原子。
  - OpenCL: Mali-G 系列（Bifrost 及以后）在 Android 上基本不提供 OpenCL 驱动，老 Mali-T 系列也没有可靠的 int64 原子。
  - 结论：**可以认为完全不可用**。

- **Qualcomm Adreno（5xx / 6xx / 7xx）**
  - 是移动端最可能有 64 位原子的厂商。OpenCL 驱动常列出 `cl_khr_int64_base_atomics`。
  - Vulkan 侧看具体驱动版本，`shaderInt64` 支持较好，但 `VK_KHR_shader_atomic_int64` 不一定出现在扩展列表里，必须实际测试。
  - 注意：即使支持，通常也是 **32 位 CAS 循环模拟**，高竞争下会严重降速。

- **Imagination PowerVR**
  - 部分型号支持 `cl_khr_int64_base_atomics`，Vulkan 扩展覆盖不稳定。设计上应按不支持处理。

- **Apple GPU（A 系列 / M 系列）**
  - MSL 没有 64 位原子类型，AGX 硬件也没有 64 位原子通路。
  - 通过 MoltenVK 跑 Vulkan 时同样拿不到 `shaderInt64`。

- **Tegra（Maxwell / Pascal / Volta / Ampere）**
  - 属于“嵌入式”，CUDA 的 64 位 `atomicAdd` 可用（sm_35+），但移动 SoC 里少见。

</details>

---

## 为什么移动 GPU 不做 64 位原子

1. **原子单元宽度 = 32 位**。移动 GPU 的 L2/内存控制器里的原子 ALU 通常是 32 位宽，64 位需要拆成两次操作再加锁。
2. **成本与良率**。移动端对面积/功耗极度敏感，64 位原子电路面积大、使用频率极低，厂商没有动力做。
3. **模拟路径代价高**。用 32 位 CAS 循环模拟 64 位原子：
   - 竞争低：约 2–4 倍开销；
   - 竞争高（直方图、全局计数器）：可能 **10–50 倍**开销，甚至出现活锁/饥饿（GPU 没有公平性保证）。
4. **实际需求可以用 32 位 + 归约解决**。绝大多数“需要 64 位计数器”的场景，本质是累加和，用**多桶 32 位原子 + 二次归约**既更快也更稳。

---

## 如何在自己的设备上确认

**Vulkan**

```bash
adb shell vulkaninfo | grep -iE "shaderInt64|shader_atomic_int64"
```

```cpp
VkPhysicalDeviceFeatures f{};
vkGetPhysicalDeviceFeatures(phys, &f);
bool hasInt64      = f.shaderInt64;
bool hasAtomicInt64 = hasInt64 && hasExtension("VK_KHR_shader_atomic_int64");
```

**OpenCL**

```c
size_t n = 0;
clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, 0, nullptr, &n);
std::string ext(n, '\0');
clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, n, ext.data(), nullptr);
bool has64 = ext.find("cl_khr_int64_base_atomics") != std::string::npos
          && ext.find("cl_khr_int64_extended_atomics") != std::string::npos;
```

**GLSL / SPIR-V**

```glsl
#extension GL_EXT_shader_atomic_int64 : require
// 若设备不支持，编译期就会失败 → 可以据此做运行时能力分支
```

**Metal**

```metal
// 没有 atomic_ulong 这个类型，写完编译器直接报错，不需要运行时探测
```

**WebGPU / wgpu**

```rust
// 名称随版本略有差异，大致是 SHADER_INT64 系列
let ok = adapter.features().contains(wgpu::Features::SHADER_INT64_ATOMIC);
```

> ⚠️ 关键提醒：**“扩展列表里有”并不等于“跑得快”**。一定要在目标机型上测吞吐，尤其是高竞争场景。

---

## 必须做 64 位累加时的替代方案（推荐顺序）

### 方案 1：多桶 32 位原子 + 归约（最推荐）

```glsl
layout(std430, binding = 0) buffer Buckets { uint bucket[64]; };

// 按 workgroup / lane 分桶，压低冲突
uint idx = gl_WorkGroupID.x % 64u;
atomicAdd(bucket[idx], 1u);
// 后续 pass 或 CPU 端把 64 个 uint 相加成 64 位总数
```

优点：只用 32 位原子、冲突率低、天然规避溢出（每桶上限 $2^{32}$ 通常够用）。

### 方案 2：workgroup 内先归约，再单次原子加

```glsl
shared uint sCount;
if (gl_LocalInvocationIndex == 0u) sCount = 0u;
barrier();
atomicAdd(sCount, 1u);          // shared 内存原子，便宜得多
barrier();
if (gl_LocalInvocationIndex == 0u)
    atomicAdd(globalCount, sCount);   // 每 workgroup 只做一次全局原子
```

把全局原子次数从 $N$ 降到 $N/\text{workgroupSize}$，通常这才是真正的性能来源。

### 方案 3：低位 + 进位双 32 位计数（只适合“最终只读总和”）

```glsl
uint old = atomicAdd(counter.lo, 1u);
if (old == 0xFFFFFFFFu) atomicAdd(counter.hi, 1u);  // 溢出进位
// 读取端：uint64 total = ((uint64)counter.hi << 32) + counter.lo;
```

读取端不是原子的（可能读到“进位前一瞬”的中间态），但用于最终统计通常可以接受。不适合“边写边精确读”。

### 方案 4：32 位全局自旋锁 + 64 位普通读写

```glsl
uint expected = 0u;
while (atomicCompSwap(lock, expected, 1u) != 0u) { expected = 0u; }
counter64 += 1;          // 非原子 64 位读改写
atomicExchange(lock, 0u);
```

**有死锁风险**：持锁线程若因分支发散/被抢占而不前进，在部分 GPU 上会卡死。仅在 workgroup 内、线程数可控时考虑。

### 方案 5：定点数 / 拆分精度

如果只是“统计量”，可以考虑 32 位定点（如 $Q16$）或分段累加，避免 64 位需求。

---

## 工程建议

1. **基线只能依赖 32 位原子**（global + local + image atomics），这是所有移动 GPU 都保证的。
2. **不要用“是否支持 64 位原子”来决定架构**，而是用多桶 / 归约把需求降维。
3. 如果确实有非 64 位不可的场景（如大规模精确直方图、跨 pass 的全局序号分配），
   - 优先考虑 **CPU 端或单独的 compute pass 归约**；
   - 或者做**双 shader 变体**：设备支持就编译扩展版本，否则走 32 位降级路径；
   - 一定要在 Adreno 和 Mali 两类主流机型上分别压测。
4. **测试矩阵建议**：Adreno 中高端 1–2 台、Mali-G 1–2 台、Apple A15/M 系列各 1 台，因为这三类的行为差异最大。
