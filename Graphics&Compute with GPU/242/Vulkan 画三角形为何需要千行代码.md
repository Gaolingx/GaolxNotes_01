# Vulkan 画三角形为何需要千行代码

## 🧑‍💻 User

为什么vulkan画一个简单的三角形要1000+行

---
## 😀 默认助手 (7)

## 一句话回答

因为 **OpenGL 帮你做了的事，Vulkan 全部收回去让你自己做**。那 1000 行里，真正属于“三角形”的只有 3 个顶点坐标和 1 行 `vkCmdDraw(..., 3, 1, 0, 0)`；剩下的 ${\sim}1000$ 行是在**把这台机器从零启动成一台可编程的 GPU**。打个比方：OpenGL 是“开机就能用的电脑”，Vulkan 是“先自己写 bootloader”。

## 这 1000 行花在哪了

一个典型的 `vulkan-tutorial` 式 hello triangle（单文件、带验证层、支持窗口缩放）：

| 阶段 | 行数 | OpenGL 里的对应物 |
|---|---|---|
| instance、验证层、debug messenger | 100–150 | `glfwInit()` + `glfwCreateWindow()` |
| 枚举物理设备、挑队列族 | 60–80 | 无（驱动内部自动完成） |
| 逻辑设备 + 队列 | 40 | 无 |
| surface + swapchain（格式/呈现模式/尺寸协商） | 130–180 | `glfwSwapBuffers()` |
| image view | 40 | 无 |
| render pass + framebuffer | 80–120 | 无（默认帧缓冲） |
| shader module（读 SPIR-V） | 30–40 | `glCompileShader()` |
| **graphics pipeline** | **200–300** | 几十次 `glEnable`/`glVertexAttribPointer` |
| command pool / buffer / 录制 | 80–100 | 无 |
| semaphore + fence + frames-in-flight | 50–60 | 无（隐式同步） |
| 主循环 acquire/submit/present | 80–100 | `glClear` + `glDrawArrays` |
| 逆序销毁 ~30 个对象 | 50–70 | 无 |

合计大约 $950\sim1200$ 行。注意 pipeline 一项就占四分之一，因为它是**一次性把整条固定功能管线的状态全部固定下来**：shader stage、vertex input、input assembly、viewport/scissor、rasterizer、multisample、depth/stencil、color blend、dynamic state、pipeline layout —— 十几个 `VkXxxCreateInfo` 结构体。

## 真正的四个“不可省略”

<details>
<summary><b>1. 没有默认状态</b>（点开）</summary>

OpenGL 有大量“初始值恰好能用”的隐式状态：viewport 自动是全屏、depth test 关、blend 关、scissor 关。Vulkan 里这些**全是未定义或必须显式给出**——你不填 viewport，画面就是黑的，而且不会报错。同时每个结构体都强制带 `sType` + `pNext` 链，这是为了 ABI 兼容和扩展性的代价，纯样板代码。
</details>

<details>
<summary><b>2. 同步是你的责任</b></summary>

GL 的 `glDrawArrays` 之后驱动会自己保证正确性。Vulkan 里你要亲手写：`vkAcquireNextImageKHR` 的 image-available semaphore、`vkQueueSubmit` 的 render-finished semaphore、控制 CPU 不跑太快的 fence、以及 image layout transition barrier。少一个就是花屏、闪屏或崩溃——而且**验证层才是唯一告诉你错在哪的东西**，所以你还得把验证层代码写进去。
</details>

<details>
<summary><b>3. 显存和对象生命周期都归你</b></summary>

GL 的 buffer 由驱动托管分配。Vulkan 要 `vkGetPhysicalDeviceMemoryProperties` 查内存类型、挑 heap、`vkAllocateMemory`、`vkBindBufferMemory`，并且所有对象必须**严格按依赖逆序手动销毁**（毁错顺序 = 验证层报错或泄漏）。加上每个调用返回 `VkResult` 而不是抛异常，每个都要 `if (...) return false;`，这类检查本身就是几百行。
</details>

<details>
<summary><b>4. 窗口系统和着色器编译被踢出 API</b></summary>

Vulkan 核心规范里**没有“窗口”这个概念**，surface/swapchain 是两个扩展，平台相关代码要自己接（GLFW/GLFW 的 `glfwCreateWindowSurface` 已经帮你省了一点）。shader 也不能运行时编译 GLSL——必须离线 `glslc` 编成 SPIR-V，再在 CMake 里加构建步骤，顺便还得手写 vertex binding/attribute 描述去和 shader 的 `location` 对齐（GL 里 `glGetAttribLocation` 帮你做了）。
</details>

## 能压到多少行

完全可以。同样的三角形，换一套现代做法：

- **vk-bootstrap** 替代 instance/device/swapchain 选择 → 省 ~350 行
- **dynamic rendering**（`VK_KHR_dynamic_rendering`）代替 render pass + framebuffer → 省 ~100 行
- **VMA** 代替手动内存分配；hardcode 分辨率/格式、关验证层、不支持 resize → 再省 ~200 行
- 单个 push constant 代替 descriptor set

结果大约是 **250–350 行**，甚至 150 行以内（sokol_gfx 这种抽象层只要 30 行）。所以“1000 行”相当程度上是**教学代码写法**的产物：所有结构体拆成成员变量、所有函数单独拆开、所有错误都检查、加上注释。

## 怎么看待这个数字

值得强调的是：**这 1000 行是一次性成本**。第二个三角形只多 5 行，第一千个立方体也只多几行。你付出的代价换来的是 pipeline 可以在加载时预编译（驱动不再在 draw call 里做状态翻译）、显存布局可见（对 cache 友好）、多线程录制命令缓冲、以及跨平台行为可预测。

真正的问题不是“Vulkan 太长”，而是**第一个项目里没人把这些行封装成可复用的初始化层**——于是每加一个 demo 就重写一遍。等你把它们抽成 `Renderer::init()` / `PipelineBuilder` 之后，日常写业务代码的行数和 OpenGL 就一样了。

> 如果你的目标只是“画个三角形看结果”，用 OpenGL 或 WebGPU 吧，Vulkan 的前置成本对你不划算。Vulkan 的收益在场景复杂、需要精细控制性能、或者要做多线程渲染/移动端功耗优化的时候才兑现。

---
## 🧑‍💻 User

感觉如果再封装一层就相当于个mini RHI了？

---
## 😀 默认助手 (7)

## 是的 —— 而且这几乎就是所有引擎 RHI 的诞生史

UE 的 `RHI`、bgfx、`sokol_gfx`、The-Forge、wgpu/Dawn、Filament 的 Driver API…… 起点全是“我受够了在 demo 里重写同一万行 Vulkan 初始化”。从这个意义上说，**你只要开始封装，就已经在写 RHI 了**。

但有个关键区分，不然容易把“少写样板”和“做抽象层”混成一件事，而这两件事的难度差一到两个数量级。

## 三种“封装”，语义保留程度完全不同

| 层级 | 典型代表 | 你还在用谁的思维模型 | 主要收益 | 规模 |
|---|---|---|---|---|
| **初始化 / 易用性封装** | `vk-bootstrap` + VMA + `vk::raii` | Vulkan 语义一点没变 | 省 600 行样板、少踩坑 | 几百行就把你包起来 |
| **薄 RHI（单/多后端，接近 1:1）** | `sokol_gfx`、bgfx、Granite、The-Forge | 仍是 GPU 那套，但对象归一 | 跨后端、代码量骤降、可读 | 5k–20k 行 |
| **厚 RHI（自有对象模型）** | UE RHI + RDG、WebGPU / wgpu / Dawn | 换成 RHI 自己的世界观 | 平台无关、多线程、可校验 | 20k–100k 行 |

你现在想做的，通常落在**第一层和第二层之间**——业界有时叫 “Vulkan framework” 或 “RHI-lite”。Granite（Vulkan-only）就是这个路线的标杆：它不假装跨后端，只是把 Vulkan 用得舒服。

<details>
<summary><b>为什么“第一层”不等于 RHI：语义没变，只是变短了</b></summary>

`vk-bootstrap` 帮你选物理设备、建 swapchain，但你写 barrier 的时候脑子里还是 `VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL`。**你省的是打字量，不是认知负担。** 判断标准很简单：封装之后，你还需要知道 Vulkan 的多少细节才能写对？答案“几乎全部” → 那就是第一层，不是 RHI。
</details>

## 从“省行数”跨到“RHI”的门槛，是这四个硬问题

真正让 RHI 从“顺手”变成“一个项目”的，不是对象包装，而是**这几处语义冲突**：

<details>
<summary><b>1. 资源状态 / barrier —— 最难的一处，80% 的 RHI 都死在这</b></summary>

Vulkan 要手写 `ImageMemoryBarrier`；GL 是全自动；D3D12 要显式 `ResourceBarrier`；Metal 有 `MTLBarrier` 但粒度不同。RHI 必须选边：

- **手动（UE RHI 风格）**：暴露 `TransitionResource()`，灵活但要求使用者懂，封装等于没封装。
- **自动（WebGPU/Dawn/RDG 风格）**：在资源上声明 `usage`，由 RHI 推 barrier。写起来爽，但**推导必须保守**，保守就意味着多余的 barrier，性能悄悄流失；而且一旦推导错，就是随机花屏。

这也是为什么真正的生产力拐点其实是 **render graph**：把“这个 pass 读 A 写 B”声明出来，barrier 和 transient 内存别名全自动。UE 的 RDG、Frostbite 的 FrameGraph 就是这个。**很多人以为自己做的是 RHI，其实真正想解决的问题被 render graph 解决了。**
</details>

<details>
<summary><b>2. 描述符 / 绑定模型</b></summary>

Vulkan 的 descriptor set 要配 pool、要跟 pipeline layout 严格匹配、要处理 per-frame 更新与 in-flight 冲突——这是新手最容易写出同步 bug 的地方。RHI 一般都会包成 WebGPU 那种 `BindGroup`（自带 pool/ring 分配）或 D3D12 那种 root signature。顺带还要决定：**支不支持 bindless**？一旦支持，抽象层就要跟 Vulkan 的 `VK_EXT_descriptor_indexing` 绑死，跨后端就更难了。
</details>

<details>
<summary><b>3. PSO 的可表达性 —— 抽象必然有损</b></summary>

Vulkan 是 12 个 `VkXxxCreateInfo`，D3D12 是单个庞大 `D3D12_GRAPHICS_PIPELINE_STATE_DESC`，Metal 是 `MTLRenderPipelineDescriptor`。RHI 要设计一个**公共 `PipelineDesc`**：

- 取**交集** → 干净好移植，但丢掉 Vulkan 的一些能力（比如某个后端不支持的 state）。
- 取**并集** → 表达力强，但每个后端都要写“这个字段在我这儿无意义”的分支，代码开始腐烂。

这就是抽象泄漏的经典现场。
</details>

<details>
<summary><b>4. 内存、生命周期、帧节流</b></summary>

VMA 帮你解决显存分配，但**“什么时候能释放这个 buffer”**是另一回事（fence 到齐、frames-in-flight、延迟删除队列）。D3D12 还有 residency。再加上 swapchain 重建、present mode、可变刷新率、HDR——**最后这一公里永远是平台相关的**，任何 RHI 到这儿都会开个 `GetNativeHandle()` 后门。
</details>

## 悖论：单后端 RHI 往往是负收益

如果你是“只跑 Vulkan + 自己一个项目”，做一个**抽象 API** 的收益接近零，成本却很高：你在 Vulkan 之上加了一层，然后为了让性能回来，又不得不把这层的抽象泄露出去（expose barrier、expose descriptor set、expose pipeline layout）。**结果是一层既不省脑力也不省打字、还多了一处出错的地方的中间层。**

这层的合理形态应该是**“Vulkan 的舒适区扩展”**，而不是“Vulkan 的替代品”：

- 保留 Vulkan 对象，用 RAII 管生命周期（`vk::raii` / `vk::Unique*`）
- 用 builder 链式描述 pipeline（省掉那 12 个结构体）
- 用 arena + 延迟删除队列管内存与资源回收
- 用**一个** render graph 管 barrier 与 transient 资源
- 保留 `native()` 逃生口，随时能写裸 Vulkan

换句话说：**不要做“抽象的 RHI”，做“有主见的 Vulkan 框架”**。有主见 = 明确只支持 Vulkan 1.3 + dynamic rendering + timeline semaphore，砍掉一堆兼容分支，简单得多。

## 你会依次重新发明这些东西

当作路标，不是劝退：

| 你在第 N 层想解决的 | 已经有人做完了 |
|---|---|
| 初始化样板 | `vk-bootstrap` |
| 显存分配 | VMA / `vk_mem_alloc` |
| 资源延迟删除、frame pacing | Granite、The-Forge 里的 `Device`/`FramePacer` |
| barrier 自动推导 + 内存别名 | render graph（RDG / FrameGraph / Granite 的 `RenderGraph`） |
| 跨后端抽象 | bgfx、sokol_gfx、wgpu、Dawn、WebGPU |
| 想连 GPU 同步都不想管 | wgpu / Dawn |

所以实际路线通常是：**先抄 `vk-bootstrap` + VMA 的坑，再自己写 render graph，最后才考虑要不要抽象层**——绝大多数项目停在第二步就很舒服了。`sokol_gfx` 只有几千行却能用，就是因为它敢砍：只支持一个子集，不支持的就明说不支持。

## 一句话总结

是的，你封装出来就是个 mini RHI。区别只在于：**你打算把它做成“让 Vulkan 好用一点的框架”，还是“假装能换后端的抽象层”**。前者几百到几千行、一周能见效、几乎不亏；后者是几千到几万行、要一两个人年、并且会在你第一次需要异步计算队列、bindless、或者平台特有时彻底漏出来。

如果只做 Vulkan，选前者，然后把力气花在 render graph 上——**那才是让一万行 Vulkan 变成两百行的真正原因，而不是 RHI 那层壳。**
