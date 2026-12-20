# Unity6资源描述符堆支持方案

## 🧑‍💻 User

unity6000支持ResourceDescriptorHeap吗，原生支持是否要修改引擎源码

---
## 😀 默认助手 (7)

# 结论先行

**Unity 6（`6000.x` 全系列，包括最新的 6000.7 / 7000 alpha 文档）都不支持 `ResourceDescriptorHeap` / `SamplerDescriptorHeap`，也没有任何公开的 bindless / SM 6.6 入口。** 如果要在 Unity 里获得“原生支持”，确实需要从引擎层入手；但 Unity 是闭源的，普通项目**改不了引擎源码**，只能走原生插件这条额外路径。

官方文档（6.0 与 6.7 版本措辞一致）对 DXC 的描述仍然只包括两个 keyword：

> "If you use the following shader keywords, Unity compiles shaders using the DXC compiler. DXC support ... is experimental, not supported on all platforms, and not ready for production use."
> 只有 `UNITY_DEVICE_SUPPORTS_NATIVE_16BIT`（16-bit）和 `UNITY_DEVICE_SUPPORTS_WAVE_*`（wave ops）。

也就是说，Unity 的 DXC 支持是“按特性开关、且在特定情况下启用”，而不是“开放 SM 6.6 编译目标”。

---

## 一、为什么不行：三层都缺

| 层 | Unity 现状 | 对 `ResourceDescriptorHeap` 的影响 |
|---|---|---|
| 编译器 | `#pragma target` 最高 5.0；SM6+ 特性通过 keyword 使用 DXC，没有 `-T xx_6_6` 这样的编译目标；跨平台仍要经过 HLSLcc / SPIRV-Cross | 写 `#pragma target 6.6` 会被当作 unknown target 拒绝；`ResourceDescriptorHeap[...]` 会被当成未声明标识符；即使 D3D12 能编译通过，GLSL / Metal 后端也无法翻译 |
| 资源绑定模型 | D3D11 风格的 **bindful**：每个 draw 分配固定 slot，SRP Batcher 给每个材质一个 CB，描述符由引擎内部按需写入 | 没有“全局 shader-visible heap + 描述符索引”这一层概念，也没有任何 C#/C++ API 能拿到某个纹理的 SRV descriptor index |
| 平台抽象 | RX12 / Vulkan / Metal / 主机 | `ResourceDescriptorHeap` 是 D3D12 + SM6.6 专属语法；要做“原生支持”必须在 Vulkan 用 descriptor indexing / runtime descriptor array、在 Metal 用 argument buffer 各做一套等价实现 |

还有一个更实际的问题：**即使能编译，也没有办法把编译结果交给 Unity**。DXIL 签名、PSO 创建、root signature 都在引擎的 D3D12 后端内部完成，Unity 没有“我提供 DXIL + root sig，你帮我建 PSO 并绑定到 Material”这样的 API。这是比编译器更难以绕过的限制。

---

## 二、三条可选路线

<details>
<summary><b>路线 A：原生插件（不改引擎，唯一现实可行的方案）</b></summary>

用 `IUnityGraphicsD3D12v7` 拿到 `ID3D12Device` / `ID3D12CommandQueue` / `ID3D12GraphicsCommandList`，然后全部由你自己接管：

1. 自己调用 DXC（`dxcompiler.dll`，`-T cs_6_6` / `-T ps_6_6`，`-enable-16bit-types` 可选）编译自己的 HLSL；
2. 自己创建 root signature + PSO + 一个 `D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV`（shader visible）堆；
3. Unity 的资源用 `Texture.GetNativeTexturePtr()` / `GraphicsBuffer` 拿到 `ID3D12Resource*`，**自己**为它在你的堆里建立 SRV —— 这一步是关键，绕过了 Unity 没有 descriptor API 的限制；
4. 用 `CommandBuffer.IssuePluginEventAndData` / `IssuePluginCustomBlit` 把 `SetDescriptorHeaps` + `SetGraphicsRootSignature` + `DrawInstanced` 插入 Unity 的 command list。

```hlsl
// 你自己的 .hlsl，只交给你的 DXC 编，不进 Unity 的 shader 管线
Texture2D    g_Tex  = ResourceDescriptorHeap[g_DescIdx];
SamplerState g_Samp = SamplerDescriptorHeap[g_SampIdx];
float4 main(float2 uv : TEXCOORD0) : SV_Target { return g_Tex.Sample(g_Samp, uv); }
```

必须注意的事项：

- **只在 D3D12 可行**，其它平台要单独写后端；
- 状态隔离：你改了 PSO / root signature / descriptor heap，**必须**在返回前不要指望 Unity 的状态，建议紧跟一次全状态重置；不同 URP 版本对此的宽容度不同，务必实测；
- descriptor 生命周期要自己管（延迟释放 + fence，避免 GPU 还在使用时就覆盖）；
- 完全不参与 SRP Batcher、Material 属性、Shader Graph、LightMode 等 Unity 体系，等价于在 Unity 里嵌了一个小引擎；
- 设备特性要求：`D3D12_FEATURE_SHADER_MODEL >= 0x66`（Win10 1903+ / Agility SDK 时代的运行时 + 较新的驱动）。
</details>

<details>
<summary><b>路线 B：改引擎源码（只有 source license 用户才可能实现）</b></summary>

需要修改的模块大致包括：shader 编译管线（增加 SM6.6 target、DXC 参数、HLSLcc / SPIRV-Cross 的降级或绕过）、D3D12 后端（全局 descriptor heap 的分配 / 回收 / 分页、绑定路径改造）、`IPlatformGraphics` 平台抽象层、SRP 侧的资源注册 API，以及新平台后端（Vulkan descriptor indexing、Metal argument buffer）。这是一个跨季度、多人投入的工程，而且每次 Unity 大版本升级都要重新适配。**不值得为这个特性单独做。**
</details>

<details>
<summary><b>路线 C：不加 bindless，也能达到 90% 的效果</b></summary>

如果你的目标是“减少 SetTexture / 减少材质数 / GPU-driven”，下面这些在 Unity 6 里就能直接用：

- **`StructuredBuffer<T>` + 索引**：把每实例数据塞进一个大 buffer，`_InstanceID` / 顶点属性里的 index 去取。这是 Unity 里最接近 bindless 的做法，而且全平台可用（buffer 索引不涉及 descriptor）。
- **`Texture2DArray` + slice index**：同规格贴图的“伪 bindless”，URP 的贴图阵列 / atlas 流程就是这么干的。
- **GPU Resident Drawer + `BatchRendererGroup`**（Unity 6 重点特性）：这才是 Unity 官方用来解决 draw call 与实例数据问题的方案，思路和 bindless 不同，但目标一致。
</details>

---

## 三、快速自查（30 秒验证）

在你的工程里放这段，D3D12 平台跑一下就知道结论：

```hlsl
#pragma target 6.6            // ← 大概率直接报 unknown/unrecognized target
Texture2D t = ResourceDescriptorHeap[0];   // ← 或报 undeclared identifier
```

或者看 `SystemInfo.graphicsDeviceType == GraphicsDeviceType.Direct3D12` 且 `SystemInfo.graphicsShaderLevel`——Unity 报出来的 shader level 最高就是 **50**（`#pragma target 5.0` 对应值），从来不会报 66。这一点本身就说明 Unity 的 shader model 抽象里根本没有 SM6.6 的位置。

---

## 四、一句话建议

如果只是想在项目里使用 bindless 风格的数据访问，请走**路线 C**；如果是渲染管线级别的追求（例如 GPU-driven、材质/贴图数量达到上万），就先评估**路线 A** 的插件方案，并接受“独立于 Unity 渲染体系”的代价；不要把希望寄托在“等 Unity 支持”或“改引擎源码”上——前者目前没有公开时间表，后者对绝大多数团队不成立。

> 说明：以上关于 Unity 未支持 SM6.6 的结论，基于 Unity 6000.0 与 6000.7 官方文档（`Set a shader to require GPU features` 页面）的实测核对；关于 D3D12 后端内部实现细节（HLSLcc / PSO 创建位置）属于基于公开资料与经验的推断，不同小版本可能有差异，若要做深度方案建议在目标版本上用 RenderDoc 抓帧确认绑定行为。
