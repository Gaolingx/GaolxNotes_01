# HDRP动态分辨率与硬改窗口区别及SW RT实现

## 🧑‍💻 User

hdrp中，使用drs切换渲染分辨率和直接硬改窗口大小+无边框全屏有什么区别，什么叫drs可以sw/hw实现

---
## 😀 默认助手 (7)

## 一句话结论

DRS 改变的是「**内部渲染分辨率**」：帧缓冲（RT）变小，但输出和交换链尺寸、窗口尺寸、显示模式、UI 分辨率都没变，最后再放大回输出分辨率。改窗口大小和无边框全屏改变的是「**输出分辨率本身**」：交换链、所有 RT、UI、后处理全部按新尺寸重建。

而 **SW/HW 指「谁来把低分辨率图像放大回输出分辨率」**：引擎自己的 shader pass（软件）还是交换链或显示硬件中的缩放单元（硬件）。

---

## 1. 两者改变的不是同一个分辨率

先明确三个概念，才能说清区别：

$$\underbrace{\text{renderRes}}_{\text{内部渲染分辨率}} = \underbrace{\text{outputRes}}_{\text{交换链/窗口分辨率}} \times s,\qquad s\in[0.25, 1.0]$$

| 层级 | 改窗口大小 | DRS |
|---|---|---|
| 内部渲染分辨率（color/depth/GBuffer） | 变 | **变**（±每帧） |
| 交换链（swapchain）尺寸 | 变 | 不变（`s` 生效在 present 前） |
| 窗口/屏幕尺寸、显示模式 | 变 | 不变 |
| UI（Screen Space Overlay Canvas） | 重新布局、变糊 | 通常仍是原生分辨率 |
| 屏幕空间效果（SSR/SSAO/Bloom/DoF/TAA） | 全部按新分辨率重置 | 按 `s` 缩放参数，**连续**变化 |

---

## 2. 「直接改窗口大小 + 无边框全屏」实际发生了什么

在 HDRP 里执行 `Screen.SetResolution(w, h, FullScreenMode.FullScreenWindow)`，会触发：

1. **销毁并重建交换链**，并连带所有 `RTHandles`、历史缓冲（TAA、TSAA、曝光自适应、彩色历史）、屏幕空间效果的 RT —— 通常造成一次明显卡顿（几十到几百 ms）。
2. **无边框全屏无法真正切换显示器模式**（Windows 下就是 DWM 合成中的一个全屏窗口）。如果 backbuffer 小于桌面分辨率，由 **DWM/显示控制器做二次缩放**：多一次全帧 copy、增加一帧延迟、通常是固定双线性，且**你无法选择 FSR/TAAU/STP**。
3. **UI 也一起被缩放**：Canvas 按新分辨率重新排版、文字变糊、点击坐标映射变化。
4. **后处理外观改变**：DoF 的像素半径、SSAO 采样半径、Bloom 扩散范围都按新分辨率计算，不同分辨率下画面观感不一致。
5. **TAA 历史不兼容**：分辨率一变历史缓冲就得重置，如果高频做，会持续闪烁或抖动。

> 本质上，「缩小窗口 + 无边框全屏」就像一种「乞丐版 DRS」：全程固定比例，会连 UI 一起变糊，没有自适应，而且每次切换都要重建全部资源。

---

## 3. 逐项对比

| 维度 | DRS | 改窗口大小 + 无边框全屏 |
|---|---|---|
| 变化的量 | 内部渲染分辨率（连续、每帧） | 输出分辨率（离散、需重建） |
| 切换成本 | 近乎零（只改 viewport + RT 引用） | 交换链/RT/历史缓冲重建，有卡顿 |
| 能否每帧自适应 | ✅ 可接 GPU 时间或目标帧率自动调 | ❌ 实践中只能放在菜单或加载时 |
| 放大由谁做 | SW：引擎的 upscale pass；HW：交换链硬件 | 由 DWM/驱动/显示器缩放（固定滤镜） |
| 放大滤镜可选 | ✅ Bilinear、Catmull-Rom、FSR、TAAU、STP、DLSS 等 | ❌ |
| UI、字体清晰度 | 通常保持原生分辨率 | 一起变糊，重新排版 |
| 后处理、屏幕空间效果 | 按 `s` 缩放，画面观感基本保持一致 | 视分辨率不同而变，可能出现效果偏差 |
| 显存占用 | 场景 RT 减少 | 全部 RT 减少（含 UI、后处理） |
| GPU 降负载范围 | 只降「3D 场景、后处理」部分 | 降得更彻底（含 UI、合成） |
| 宽高比 | 始终等于输出宽高比 | 可能被改变（拉伸或黑边） |
| `Screen.width` 语义 | **仍是输出分辨率**（经典问题） | 就是新分辨率 |
| 与 TAA、时间性效果 | 需要 upscaler 正确处理 jitter 和历史（HDRP 内建支持） | 每次切换历史重置 |
| 与 DLSS/FSR2 | 由 upscaler 接管分辨率控制，需按版本配合 | 一般不用 |

---

## 4. 「SW / HW 实现」的准确含义

HDRP 的 `DynamicResolutionHandler` 只负责**决定这一帧的 `s`** 并把相机 RT 建成 `outputRes * s`，剩下「怎么放大回输出分辨率」有两套机制：

### 软件实现（Software DRS）

```
渲染: GBuffer/Color  →  小尺寸 RT (outputRes * s)
                        ↓  upscale pass（引擎 shader）
输出:                    全尺寸 RT  →  Present
```

- 由于要在 **`DynamicResolutionHandler` 的 upscale filter** 里执行一次全屏 pass，因此多一次全屏读、写带宽（约 0.1–0.5 ms 量级）。
- **优点**：滤镜完全可控——Bilinear、Catmull-Rom、Lanczos、FSR 1.0、TAAU，Unity 6 里推荐 STP；可以和 TAA 共享 jitter，保证时间稳定性；可把 UI 留在 upscale 之后绘制，保持原生清晰。
- **缺点**：多一次 pass、多一块低分辨率 RT、所有平台都能跑但都不是"免费"的。

### 硬件实现（Hardware DRS）

```
渲染: 低分辨率内容  →  交换链（由显示硬件/交换链 scaler 拉伸）
                        ↓  无 shader pass
输出:                    显示器
```

- 放大由**交换链或显示控制器里的专用缩放硬件**完成。PC 上典型是 DX12 的 `IDXGISwapChain::SetSourceSize`（设置"源尺寸"，由硬件把源区域拉伸到输出尺寸）；主机（PS/Xbox）有专门的硬件 scaler。
- **优点**：**不额外消耗 GPU 带宽和 shader 时间**，几乎免费，占用很小。
- **缺点**：
  - 只能使用平台提供的固定滤镜（通常是双线性），**不能用 FSR/TAAU/STP/DLSS**；
  - **平台支持有限**：DX12 和主机上可行，DX11、Metal、多数 Vulkan 路径、移动端通常只有软件方案；
  - 一般要求独占全屏或特定交换链状态；
  - **UI 会被一起拉伸**（没有"放大后再画 UI"这一步），这是很多项目弃用 HW DRS 的主因。

<details>
<summary>展开：为什么 HW DRS 会"免费"（原理层面）</summary>

因为它把缩放放在**显示输出管道**里，而不是 GPU 的渲染管道里。GPU 只写低分辨率内容，显示控制器在扫描输出时做像素复制与插值。所以：

- 省掉一次全屏 pass 的读写带宽；
- 省掉高分辨率 backbuffer 的写带宽；
- 代价是：滤镜固定、时序控制受限、且缩放发生在"最后一刻"，某些平台对 `s` 的取值有对齐或范围限制。

</details>

### 两者小结

| | Software DRS | Hardware DRS |
|---|---|---|
| 谁放大 | 引擎 shader pass | 交换链/显示硬件 |
| GPU 成本 | 一次全屏 pass | ≈0 |
| 滤镜可选 | ✅ 多档 | ❌ 平台固定 |
| 平台 | 全平台 | DX12、主机等少数 |
| UI 原生清晰 | ✅ | ❌（通常一起糊） |
| 与 TAA、STP 配合 | ✅ 内建 | ❌ |

---

## 5. 实践建议

- **需要每帧自适应、保持 UI 清晰、需要配合 FSR/TAAU/STP** → 用 **DRS，且用 Software**。这是 HDRP 的常规做法。
- **只是想在菜单里"降档"，并且想连 UI 和后处理一起降负载** → 改分辨率或窗口大小，但**只在菜单或加载时执行一次**，不要每帧执行。
- **HW DRS** 适合主机或 DX12 独占全屏，且 UI 能单独渲染到另一个 layer 的场景；PC 通用项目一般不选它。
- 两者**可以叠加**，但要小心：`s` 会相乘，最终可能过糊，而且后处理参数是按 DRS 后的尺寸算的。
- 经典问题：开启 DRS 后，如果自定义 shader 或后处理用 `Screen.width/height`、`_ScreenParams` 取屏幕尺寸，就会和实际相机 buffer 尺寸不匹配。HDRP 里应使用 `_ScreenSize`（DRS 感知）或 `DynamicResolutionHandler.instance.GetScaledSize()`。

<details>
<summary>展开：HDRP 里开启 DRS 的关键步骤</summary>

1. **HDRP Asset（或 HDRP Global Settings）→ Rendering → Dynamic Resolution**：启用，并选择 **Software** 或 **Hardware**。
2. **相机**：`HDAdditionalCameraData.allowDynamicResolution = true`（Inspector 里的 Allow Dynamic Resolution）。
3. **提供 scaler**：调用 `DynamicResolutionHandler.SetDynamicResScaler(...)` 挂一个返回百分比或 min/max 的回调（常用做法是读取上一帧 GPU 时间，或直接用目标帧率做 PID 控制）；也可以在 Rendering Debugger 里强制指定比例做验证。
4. **选 upscale filter**（Software 模式）：Bilinear、Catmull-Rom、FSR、TAAU、STP 等。做时间性放大时要注意 jitter 与历史缓冲的配合，HDRP 已内建处理，但自定义 pass 需自己适配。
5. 注意 `Low Res Transparency`、`SSR`、`SSGI`、`Volumetric Clouds` 等屏幕空间特性会按 DRS 比例缩放，自写 shader 时要跟着缩放。

</details>

**一句话记法**：DRS 优先使用软实现、尽量不改动交换链；改窗口大小则本质上是改交换链，因此必须重建全部资源，并通常伴随 DWM 二次缩放和 UI 变糊。

---
## 🧑‍💻 User

手机gpu支持hw drs吗

---
## 😀 默认助手 (7)

## 直接结论

**不支持。** 就 Unity HDRP/URP 的 “Hardware Dynamic Resolution” 这条路径而言，移动端（Android/iOS）不在支持列表里；选择 Hardware 会回退到软件（Software）路径。

但需要把“GPU 不支持”和“设备不具备硬件缩放能力”分开看：**移动 SoC 上确实有硬件缩放单元（显示控制器/DPU、HWC 硬件合成器），只是它不在 GPU 里，Unity 也没有把它接进 HW DRS 的路径。**

---

## 1. Unity 的 HW DRS 采用哪种机制

它依赖**交换链级别的 “source size / 显示缩放” 接口**：

| 平台 | 机制 |
|---|---|
| PC DX12 | `IDXGISwapChain::SetSourceSize` |
| PS4/PS5 | 系统提供的硬件 scaler |
| Xbox One/Series | 硬件 scaler |
| Switch | 硬件 scaler |
| **Android (Vulkan/GLES)** | ❌ 无对应路径，回退 Software |
| **iOS/macOS (Metal)** | ❌ 无对应路径，回退 Software |

核心要求是：**在不重建 surface/swapchain 的前提下，让显示硬件把一块小尺寸源拉伸到全屏**。Vulkan 没有 `SetSourceSize` 这类标准扩展，`VkSwapchainCreateInfoKHR::imageExtent` 必须和 surface 的 `currentExtent` 一致；而创建小尺寸 swapchain 就要重建 surface，回到会卡顿的老问题。

> 具体回退行为以你使用的 Unity 版本的 URP/HDRP 文档为准，版本间有差异，但结论稳定：**移动端只有 Software DRS**。

---

## 2. 移动 GPU 到底有没有“硬件缩放”

有两层含义：

**① GPU 内部的缩放单元——没有。**
Mali/Adreno/PowerVR/Apple GPU 没有可编程或固定的“放大”硬件块。所谓“硬件放大”只会落到采样或合成阶段。

**② 显示子系统/合成器中的缩放单元——有。**

- **Android**：SurfaceFlinger + HWC（Hardware Composer）可按 layer 做缩放，DPU 也有 scaler。如果 app 的 buffer 比显示区域小，HWC 会直接拉伸该 layer，GPU 只需写小 buffer。
- **iOS**：`CAMetalLayer.drawableSize` 设得比 `bounds × contentsScale` 小，CoreAnimation/WindowingServer 在合成时放大，GPU 不会承担一次全屏 blit。

所以从能力上说，**移动端可以做到“渲染小分辨率 + 显示硬件放大”**，只是：

1. 它由系统合成器实现，**不是 GPU 提供的 API**；
2. Unity 没把它暴露为 HW DRS；
3. 改变尺寸仍要重建 native buffer，无法每帧微调。

---

## 3. 为什么移动端不提供这条路

| 原因 | 说明 |
|---|---|
| TBDR 架构 | 移动 GPU 是 tile-based，缩小分辨率主要省 tile 数、带宽。全屏 upsample pass 本身带宽不大，省那一次 pass 收益很小，**SW DRS 已经足够便宜** |
| Surface 重建成本 | Android 改 buffer 尺寸要 `setBuffersGeometry` 或重建 EGL/Vulkan surface，有黑帧或卡顿，**无法做成每帧自适应** |
| 收益小 | 移动端真正瓶颈是填充率、带宽、发热和降频，而 SW DRS 能直接解决；HW 路径只省“最后一步放大” |
| 滤镜不可控 | 移动端项目普遍需要 FSR/STP/锐化来弥补低分辨率，HW 路径的固定双线性反而更差 |
| 平台一致性 | 各厂商 HWC 行为不一致，无法依赖 |

---

## 4. 如果移动端确实需要硬件缩放

必须**自行实现 native 插件**，而且只能做“离散切换”，不能做每帧自适应：

```java
// Android：把 SurfaceView 的 buffer 尺寸设小，HWC 自动放大到 View 尺寸
surfaceView.getHolder().setFixedSize(renderW, renderH);
```

```objc
// iOS：把 drawableSize 设小，CoreAnimation 合成时放大
metalLayer.drawableSize = CGSizeMake(renderW, renderH);
```

实践中的推荐方式仍是 **`Screen.SetResolution`**：在 Android 上它本质就是 resize native window buffer，由合成器放大，等于“手动切换的 HW 缩放”，但会触发一次资源重建和卡顿；iOS 上基本无效或只是改渲染尺寸，需插件。

> 反过来说：Android 上“改分辨率”本来走的就是合成器缩放——所以你上一条问题里的“改窗口大小”在移动端反而更接近 HW DRS 的效果，只是不连续、UI 也会变糊。

---

## 5. 移动端（HDRP/URP）的实操建议

1. **直接用 Software DRS**，这是移动端唯一实际路径。
2. **放大滤镜选 FSR1、STP（Unity 6）或锐化双线性**，不要用裸双线性，否则低分辨率下画面会明显变糊。
3. **驱动信号优先用 GPU 时间或 ADPF/Adaptive Performance 的热与频率提示**，不要只看帧率阈值。
4. **比例区间要保守**（例如 `0.6–1.0`），移动端 DRS 抖动会被玩家感知为“画面呼吸”。
5. 若确实要“硬降档”（如省电模式、画质档位），使用 **`Screen.SetResolution` 或原生 buffer 缩放**，只在切档或加载时做一次。

<details>
<summary>展开：HDRP 在移动端的额外限制</summary>

- HDRP 官方不支持移动平台（Vulkan 移动端、Android/iOS 不在支持列表），HDRP 的 DRS 讨论实际只对 PC/主机有意义。
- 移动端项目通常使用 **URP**，其 DRS 配置在 `UniversalRenderPipelineAsset`（Enable Dynamic Resolution + Upscaling Filter）+ 相机 `allowDynamicResolution`。
- URP 移动端 DRS 常见问题：`Render Scale` 与 DRS 混用导致重复缩放；自定义 Renderer Feature 未按 `_ScreenSize` 缩放采样坐标而出现错位。

</details>

**一句话记法**：移动端 GPU 没有可用的硬件放大接口，只有 HWComposer/CoreAnimation 的合成缩放；Unity 的 HW DRS 走的是交换链 `source-size` 接口，移动端没有，所以选择 Hardware 会回退 Software。
