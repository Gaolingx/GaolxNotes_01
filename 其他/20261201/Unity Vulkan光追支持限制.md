# Unity Vulkan光追支持限制

## 🧑‍💻 User

unity vulkan不支持光线追踪吗

---
## 😀 默认助手 (7)

**结论：是的，Unity 的硬件光线追踪在 PC 上不支持 Vulkan，只支持 DirectX 12（以及各主机平台的专用 API）。**

HDRP 官方文档（含最新的 HDRP 17.3 / Unity 6.3）写得很明确：

> “HDRP only supports ray tracing using the DirectX 12 API, so ray tracing only works in the Unity Editor or the Windows Unity Player when they render with DirectX 12.”
>
> “HDRP supports ray tracing for DirectX 12 and specific console platforms.”

因此，不能简单理解为“在 Unity 里用 Vulkan 也能跑光追”。实际情况是：

| 渲染管线 | 硬件光追 |
| --- | --- |
| Built-in RP | ❌ 完全不支持 |
| URP | ❌ 无硬件光追（只有屏幕空间类的替代效果） |
| HDRP | ✅ 仅 DX12（Windows / Editor / Player）+ 主机平台 |

### 为什么会产生“Vulkan 应该能支持”的印象

- Vulkan 本身有 `VK_KHR_ray_tracing_pipeline` / `VK_KHR_ray_query`，NVIDIA/AMD 驱动也都支持，**硬件层面是有的**；
- 但 Unity 的图形后端没有接入这些扩展，`SystemInfo.supportsRayTracing` 在 Vulkan 下返回 `false`；
- 在 Windows 上把 Vulkan 放在 Graphics API 列表第一位时，HDRP 的 **Realtime Ray Tracing** 虽然能勾上，但运行时不会真正生效，也不会生成加速结构（BLAS/TLAS）；
- macOS（Metal）同样没有 Unity 的硬件光追。

可以用下面这段代码快速验证当前环境：

```csharp
void Start()
{
    Debug.Log(SystemInfo.graphicsDeviceType);       // 需要是 Direct3D12
    Debug.Log(SystemInfo.supportsRayTracing);       // Vulkan 下为 False
    Debug.Log(SystemInfo.supportsRayTracingShaders);
}
```

<details>
<summary>如果你想让光追真正跑起来（DX12 检查清单）</summary>

1. `Edit > Project Settings > Player > Other Settings > Rendering`：关闭 **Auto Graphics API for Windows**，把 **Direct3D12** 拖到列表顶部（Unity 6 默认就是 DX12）；
2. HDRP Asset 的 `Rendering` 里勾选 **Realtime Ray Tracing**（会触发一次全量 shader 重编译）；
3. **关闭 Static Batching**（HDRP 光追 Play Mode 下不支持静态合批）；
4. Frame Settings：`Project Settings > HDRP` 里 `Frame Settings > Camera > Rendering > Ray Tracing` 打开（或对单个 Camera 开 Custom Frame Settings）；
5. 要用的效果，需先启用其光栅化版本（Screen Space Shadows / Reflections / Transparent SSR / SSGI）；
6. 打包必须是 **x86_64**，显卡驱动更新到最新；
7. 用 `SystemInfo.supportsRayTracing` 做运行时降级判断，缺失时回退到 SSR/SSGI。

</details>

<details>
<summary>如果目标平台只能用 Vulkan（Linux / Steam Deck / Android），怎么替代</summary>

- 用 **SSR / SSPR + SSGI** 等屏幕空间方案，再配合烘焙光照、Lightmap、**Adaptive Probe Volumes (APV)**；
- 用体积雾 / Light Probe 近似间接光；
- 第三方“软件光追”方案（如 H-Trace 这类屏幕空间追踪资产）在 URP/HDRP 上都能跑，跨平台无 API 限制；
- 真正的离线级效果只能在 DX12 下用 HDRP 的 **Path Tracer**（同样仅 DX12），适合出图而不是实时运行。

</details>

一句话总结：**不是“Unity 不推荐 Vulkan 光追”，而是 Unity 目前根本没实现 Vulkan 光追；要用 HDRP 的实时光追，Windows 上必须切回 DX12。**
