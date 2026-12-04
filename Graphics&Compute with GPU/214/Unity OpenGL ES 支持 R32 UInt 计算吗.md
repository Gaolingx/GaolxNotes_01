# Unity OpenGL ES 支持 R32 UInt 计算吗

## 🧑‍💻 User

unity2022.3的OpenGLCore/GLES3 等是否支持 compute + R32_UInt LoadStore？

---
## 😀 默认助手 (7)

## 结论：支持，但必须满足三个条件

- **OpenGL Core**：桌面 Windows/Linux 需要 **GL 4.3+**（由 `ARB_shader_image_load_store` 提供，4.2 就已包含）才支持 compute；**macOS 的 OpenGL Core 最高只到 4.1，因此完全不支持 compute**。
- **GLES3**：只有 **ES 3.1+** 才有 compute（目前只在 Android 上有效；iOS 的 GLES 已废弃，实际只能使用 Metal）。很多只标明 "GLES3" 的设备实际上是 **ES 3.0**，运行时会直接失败。
- **`R32_UInt` 作为 UAV（LoadStore）**：在 GL/GLES 后端映射为 `layout(r32ui) uniform highp uimage2D`，属于 ES 3.1 规范要求的图像格式（`r32ui` 在 Table 8.27 里是必须支持的格式），因此理论上没有问题。

### 平台矩阵

| 图形 API | compute | `RWTexture2D<uint>` (r32ui) LoadStore |
|---|---|---|
| OpenGL Core 4.3+ (Win/Linux) | ✅ | ✅（依赖驱动，见下方「坑」） |
| OpenGL Core (macOS, 4.1) | ❌ | ❌ |
| OpenGL ES 3.1 (Android) | ✅ | ✅（但只保证 4 个 compute buffer / 4 个 image unit） |
| OpenGL ES 3.0 | ❌ | ❌ |
| WebGL 2.0 | ❌ | ❌ |

---

## 三个必须满足的条件

### 1) `R32_UInt` **没有** `RenderTextureFormat` 对应项，只能用 `GraphicsFormat` 创建

Unity 官方对照表里 `R32_UInt` 那一行的 `RenderTextureFormat` 列写的是 **unsupported**。也就是说，`new RenderTexture(w,h,24)` 或 `RenderTextureFormat.RInt` 这种写法拿不到无符号版本，必须使用 `RenderTextureDescriptor` + `GraphicsFormat`。另外，2022.3 里 `GraphicsFormat` / `FormatUsage` 还在 `UnityEngine.Experimental.Rendering` 命名空间下。

### 2) 只能是 `enableRandomWrite = true`，且禁用 mip / MSAA / sRGB

### 3) HLSL 类型必须写 `uint`

`RWTexture2D<uint>` 会被 HLSLcc 翻译成 `layout(binding=N, r32ui) uniform highp uimage2D`；如果你写 `RWTexture2D<float>` 去接 `R32_UInt` 纹理，HLSLcc 会生成 `r32f` 限定符，此时格式不匹配，在 GL 上属于未定义行为（通常表现为黑屏、全 0，或驱动报 `GL_INVALID_OPERATION`）。**反过来同理：不能把 `R32_UInt` 纹理当 `Texture2D`（float）采样**，必须用 `Texture2D<uint>`。

---

## 可直接运行的探测代码

```csharp
using UnityEngine;
using UnityEngine.Experimental.Rendering; // 2022.3: GraphicsFormat / FormatUsage 在这里

public static class UIntUavProbe
{
    public static bool TryCreateUIntUav(out RenderTexture rt)
    {
        rt = null;
        if (!SystemInfo.supportsComputeShaders) return false;
        // 注意：这个查询在 GL/GLES 后端历史上不完全可靠，只作初筛
        if (!SystemInfo.IsFormatSupported(GraphicsFormat.R32_UInt, FormatUsage.LoadStore)) return false;

        var desc = new RenderTextureDescriptor(64, 64, GraphicsFormat.R32_UInt, GraphicsFormat.None)
        {
            msaaSamples       = 1,
            useMipMap         = false,
            autoGenerateMips  = false,
            sRGB              = false,
            enableRandomWrite = true,
            dimension         = UnityEngine.Rendering.TextureDimension.Tex2D,
        };

        rt = new RenderTexture(desc) { filterMode = FilterMode.Point, wrapMode = TextureWrapMode.Clamp };
        return rt.Create();
    }
}
```

```hlsl
// R32UIntProbe.compute
#pragma kernel WriteUInt
#pragma kernel ReadBack

RWTexture2D<uint>            _Out;         // -> layout(r32ui) uniform highp uimage2D
RWStructuredBuffer<uint>     _Probe;       // 回读通道

[numthreads(8, 8, 1)]
void WriteUInt (uint3 id : SV_DispatchThreadID) { _Out[id.xy] = id.x + id.y * 1000u; }

[numthreads(1, 1, 1)]
void ReadBack (uint3 id : SV_DispatchThreadID) { _Probe[0] = _Out[uint2(3, 4)]; }
```

```csharp
// 期望 _Probe[0] == 3 + 4 * 1000 == 4003，否则就是该设备上有问题
var cs  = Resources.Load<ComputeShader>("R32UIntProbe");
var buf = new ComputeBuffer(1, 4);

cs.SetTexture(0, "_Out", rt);              cs.Dispatch(0, 8, 8, 1);
cs.SetTexture(1, "_Out", rt);
cs.SetBuffer (1, "_Probe", buf);           cs.Dispatch(1, 1, 1);

var arr = new uint[1];
buf.GetData(arr);
bool ok = arr[0] == 4003u;
```

---

<details>
<summary>⚠️ GL / GLES 上实际操作中会遇到的问题（建议展开）</summary>

1. **ES 3.1 的 image 必须是 immutable texture**：必须用 `glTexStorage2D` 创建（Unity 走 `RenderTextureDescriptor` 路径时会用 TexStorage；但如果手写 `GLSLPROGRAM` 或自己封装，就容易遇到问题）。
2. **`FormatUsage.LoadStore` 查询结果不可靠**：GL 后端只是查 `glGetInternalformativ` 的 `GL_IMAGE_FORMAT_COMPATIBILITY` 和内部表，个别 Mali/Adreno/PowerVR 驱动会报告支持但实际 `imageStore` 无效。**所以务必运行上面那段 probe kernel**，不要只信 `IsFormatSupported`。
3. **资源数量上限很小**：ES 3.1 规范最低只保证 `MAX_COMPUTE_IMAGE_UNIFORMS >= 4`、`MAX_SHADER_STORAGE_BLOCKS >= 4`（Unity 文档也明确说 GLES3.1 只保证 4 个 compute buffer）。**不要把每个 `uint` 单独放一个 buffer**，而应打包到 struct 里。
4. **原子操作**：ES 3.1 支持 `imageAtomicAdd`（仅 `r32i` / `r32ui`）。但 **Metal 不支持纹理上的原子操作**，所以如果还要兼顾 Metal，`InterlockedAdd(_Out[...])` 必须改走 `RWStructuredBuffer<uint>`。
5. **barrier 语义**：Unity 会在 UAV 到 SRV 的转换点自动插入 `glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT)`，但**两个 kernel 之间都以 UAV 身份访问同一纹理时，不能保证该屏障生效**。稳妥做法：一个 kernel 只写、另一个 kernel 只读，或在中途通过渲染管线采样一次来插入屏障。
6. **同一 kernel 内先 `imageStore` 再 `imageLoad` 同一地址**：GLSL 需要 `memoryBarrierImage()`，而 HLSL 侧无法表达（`GroupMemoryBarrierWithGroupSync` 翻译后不可靠），因此**建议直接避免这种写法**。
7. **CPU 回读**：对 `enableRandomWrite` 的 RT 调 `GetData` 在 GLES 上容易出错，推荐 (a) 通过 compute 输出到 `ComputeBuffer` 再 `GetData`，或 (b) `AsyncGPUReadback.Request(rt, ...)`。
8. **精度**：ES 3.1 里 `uint` 只有 `highp` 才是 32 位，`mediump uint` 是 16 位。手写 GLSL 时必须写 `highp uimage2D`（Unity 自动翻译会加）。
9. **OpenGL Core 在编辑器调试**：Windows 默认是 D3D11，GL 路径需要加启动参数 `-force-glcore` 才能测试；Android 则把 Graphics API 设为 OpenGLES3。
10. **`R32_UInt` 不能当颜色附件渲染**（`FormatUsage.Render` 可能为 false），只能作为 UAV 或 SRV，别拿它当 camera target。

</details>

---

<details>
<summary>💡 工程建议：是否需要把 GL/GLES 作为主要路径？</summary>

**建议不使用。** 现状是：

- 目标平台是 Android → 优先 **Vulkan**（Unity 2022.3 的 Vulkan 后端对 `R32_UInt` UAV 最稳定），GLES3.1 作为低端机回退，且必须通过 probe 检查。
- 目标平台是桌面 → **D3D11/D3D12** 或 Vulkan；OpenGL Core 仅在 Linux 有实际价值，Windows 上 `-force-glcore` 只用于调试。
- macOS → 只有 Metal 可用（GL 4.1 无 compute）。

**最稳的跨平台写法**：把 `uint` 的中间数据放在 `RWStructuredBuffer<uint>` / `ComputeBuffer`（SSBO，ES 3.1 也支持，且不受 `r32ui` 格式限定符问题影响），最后一步再拷贝/写入纹理。这样能绕开几乎所有 GLES 上的 image format 问题。

如果只是想做计数、前缀和、排序这类场景，其实完全可以全程只用 `ComputeBuffer` + `InterlockedAdd`，根本不需要 `R32_UInt` 纹理。

</details>

---

**一句话总结**：Compatibility 上 OpenGL Core（4.3+ / 非 macOS）和 GLES 3.1 都支持 compute + `R32_UInt` 的 LoadStore，但必须用 `GraphicsFormat.R32_UInt` + `enableRandomWrite` 创建、HLSL 侧写 `uint`/`Texture2D<uint>`，并且**不要只相信 `SystemInfo.IsFormatSupported`，要跑一次真实 probe kernel 验证**；而 macOS OpenGL、WebGL2 和 ES 3.0 设备直接不支持。
