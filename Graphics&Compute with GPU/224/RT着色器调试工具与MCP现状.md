# RT着色器调试工具与MCP现状

## 🧑‍💻 User

说起来，rdc是不是不能调试ray tracing shader来着（d3d12/vk），得上pix/nsight graphics，这两个profiler的mcp有没有参考方案

---
## 😀 默认助手 (7)

## TL;DR

- **对，rtc 这条路走不通，而且这是官方明确表态“永不支持”**——不是缺功能，是产品决策。
- 但要注意：**PIX / Nsight Graphics 解决的是“人肉单步调试 RT shader”，它们本身并不解决“自动化调试”**。这两个工具的 shader debugger 全是 GUI-only。
- **MCP 现状：Nsight 侧已经有几个社区实现（通过包装 `ngfx.exe` CLI），PIX 侧基本是空白**——因为 `.wpix` 是私有格式、没有公开解析器，也没有官方 CLI 抓帧器。

---

## 一、rdc 和 RT：官方原话比“不能调试”更狠

RenderDoc 文档 [Raytracing Support](https://renderdoc.org/docs/behind_scenes/raytracing.html) 写得很直白：

> The raytracing work itself will be **entirely opaque** and there will be no way to introspect any bindings, shaders, or what it is doing at even a basic or rudimentary level — RenderDoc **does not support debugging anything to do with raytracing in either Vulkan or D3D12**.
>
> At present there is **no plan to expand this support**, and this is a deliberate decision.

也就是说，rtc 抓到 RT 帧之后：`DispatchRays` 是个黑盒，看不到 TLAS/BLAS 内容、看不到绑定、看不到 SBT，更别说 shader 级调试。它的设计目标只有一个——“RT 之外的普通渲染工作照常可调试”。

还有两个经常被忽略的细节：

1. **NVIDIA 上连 Vulkan RT pipeline 都抓不到**，只能抓 ray query：
   > nVidia drivers do not support the necessary API functionality to support Vulkan capture of raytracing pipelines... you will not be able to capture raytracing pipeline work, **only ray query work**.
   
   这条其实是**最有价值的可利用点**（见第四节）。
2. rtc 依然可靠的部分：`DispatchRays` 之后写出的**资源内容是正确的**，所以可以拿 rtc 看 RT 的输入（TLAS instance desc、SBT 里的 buffer、GBuffer）和输出（denoise 前后的 target）。

---

## 二、profiler 能力对照

| 工具 | 抓 RT (DXR / VK) | RT shader 级调试 | 可 CLI 驱动 | 抓帧文件可解析 |
|---|---|---|---|---|
| RenderDoc | D3D12 黑盒 / VK 仅 ray query | ❌ | ✅ (Python API) | ✅ `.rdc` 有 Python API，最友好 |
| **PIX on Windows** | ✅ DXR 最完整（RTPSO 视图、TLAS/BLAS、DispatchRays 级 debug） | ✅ raygen/chit/miss/anyhit | ⚠️ 仅 `PIXBeginCapture` 程序化触发 | ❌ `.wpix` 私有 |
| **Nsight Graphics** | ✅ DXR + `VK_KHR_ray_tracing_pipeline` | ✅ | ✅ `ngfx.exe --start-frame-capture/--start-gpu-trace` | ⚠️ 靠 `ngfx-replay` 导出，非全量 |
| RGP (AMD) | ✅ | 波形级，非单步 | ⚠️ 部分 | ⚠️ |
| RRA (AMD Raytracing Analyzer) | ✅ **专做 TLAS/BLAS 结构分析** | ❌ | ⚠️ | ⚠️ |
| gfxreconstruct (LunarG) | ✅ VK RT 全支持 | ❌ | ✅ 纯 CLI | ✅ `gfxrecon-convert` → JSON |
| Aftermath / DRED | ✅（崩溃/挂死定位） | ❌（只给 shader + PC） | ✅ | ✅ |

**结论：能“调试 RT shader”的只有两个 GUI 工具；能“喂给 agent 结构化数据”的反而是一堆不做 shader debug 的工具。** 这两件事必须分开看。

---

## 三、MCP 现状盘点（这是你问题的核心）

搜了一圈 GitHub，现状大致是：

| 项目 | 语言 | 做法 | 状态 |
|---|---|---|---|
| `elliotttate/nsight-graphics-mcp` | Python | 包装整套 `ngfx*` CLI + Aftermath + NGFX SDK，**把 capture 索引进 SQLite 供 LLM 查询**，号称 105 个 tool | 最完整，但很新、star 数很小 |
| `xirreal/nsight-gpu-trace` | Rust | 专解析 GPU Trace capture → JSON CLI + MCP | 小而干净，可直接借鉴 |
| `scarletfantasy/nsight-graphics-mcp` / `vordhosbnbg/nsight-graphics-mcp` | TS / C++ | 同类包装 | 早期 |
| `halby24/RenderDocMCP`、`Linkingooo/renderdoc-mcp` | — | RenderDoc Python API 封装 | 可作为“capture 索引层”的范本 |
| **PIX MCP** | — | **没找到**（搜索结果全是 Pixelle / Pixoo 时钟屏之类噪音） | 空白 |

为什么 PIX 侧是空白，原因很硬：

1. **没有官方 CLI 抓帧器**。PIX 的自动化入口只有 `pix3.h` 里的 `PIXBeginCapture(PIX_CAPTURE_GPU, &desc)` / `PIXEndCapture`，而且需要 PIX 已 attach。
2. **`.wpix` 是私有格式**，没有公开 parser，也没有社区逆向出的稳定解析库。agent 拿到文件也只能干瞪眼。
3. **GUI 自动化极难做**。PIX 和 Nsight Graphics 都是 Qt 应用，Qt 的 UIAutomation 可访问性很差，靠 UIA 点按钮基本不可维护。

所以“给 PIX 写 MCP”的现实形态不是“包 CLI”，而是：**在你的 app 里埋探针 + 用 PIX 只做人肉确认**。

---

## 四、我建议的架构：instrumentation-first，profiler 兜底

不要让 agent 去驱动 GUI，让 **app 自己吐结构化数据**，profiler 只在需要人看的场合出场。四层：

**L1 编排层（进程/抓帧控制）**
```bash
# Nsight: 完全可脚本化
ngfx.exe --start-frame-capture --capture-name=f123 --frames=120 \
         --exe=MyApp.exe --args="-scene=rt"
# 或 GPU Trace
ngfx.exe --start-gpu-trace --exe=MyApp.exe ...

# PIX: 只能靠 app 内触发
# env PIX_CAPTURE_FRAME=120  → app 读环境变量，在第 120 帧调 PIXBeginCapture
```

**L2 提取层**——把二进制 capture 转成 agent 能吃的 JSON：
- Vulkan：`gfxrecon-convert --output-format json`。**这条路最被低估**：它完整支持 VK RT，能拿到 RTPSO 的 shader group 绑定、SBT、descriptor、`vkCmdTraceRays` 的全部参数，纯 CLI、纯 headless。
- D3D12：没有等价物，只能靠 L3 自建。
- Nsight：`ngfx-replay` 导出帧调试器的结构化数据（第三方 repo 就是干这个的）。

**L3 探针层（真正解决“RT shader 内部发生了什么”）**

RT shader 没法单步，但可以**自己造一个 printf**：绑一个 `RWStructuredBuffer` + 原子计数器，在 raygen/chit 里 dump ray 输入、payload、命中信息，跑一帧后 readback 成 JSON。

```hlsl
// 只在 debug 变体里编进去
RWStructuredBuffer<RayLog> gLog : register(u3);   // 8MB, StructuredBuffer
RWStructuredBuffer<uint>    gLogCount : register(u4);

void LogRay(uint2 px, RayDesc r, float t, uint inst, uint prim) {
    uint i;
    gLogCount.InterlockedAdd(0, 1, i);
    if (i >= MAX_LOG) return;
    gLog[i] = (RayLog)0;
    gLog[i].px = px; gLog[i].ray = r; gLog[i].t = t;
    gLog[i].instance = inst; gLog[i].prim = prim;   // 关键：哪个 instance 被命中
}
```

配套一个 MCP tool `dump_ray_log(frame_id, px_range)` 读回即 JSON。**能定位 90% 的 RT 疑难问题**：漏光是不是 ray t 范围错、阴影是不是 instance mask 错、自交是不是 offset 不够——这些本来就要靠“看某一条 ray 的实际数值”，而这正好是 agent 擅长的事，不需要 PIX 的单步器。

**L4 崩溃/挂死层（这块完全可自动化，很多人不知道）**
- D3D12：**DRED**（`D3D12_DRED_FLAG_*` + auto-breadcrumbs）能给出 RT shader 的 fault 记录，含 shader 和指令偏移。
- Vulkan：`VK_EXT_device_fault` + Validation Layer GPU-AV（支持 RT）+ `VK_NV_device_diagnostic_checkpoints`。
- NVIDIA：**Aftermath** GPU crash dump，`nv-aftermath-*` 工具可脚本化（上面那个 nsight MCP repo 就集成了）。

---

## 五、按 API 的落地清单

**D3D12 / DXR**
1. PIX 抓一帧人肉确认（RTPSO 视图 + TLAS 实例 + `DispatchRays` 级 shader debugger 是唯一能单步 raygen 的东西）。记得 `-Zi`、保留 PDB/DXIL。
2. 长期方案走 L3 探针 + DRED/Aftermath，全自动化。
3. 如果问题只是“某条 ray 打到了不该打的东西”，把 TLAS instance desc 也 dump 出来，在 CPU 上写个 10 行 BVH 遍历复现——比在 GPU 上猜快得多。

**Vulkan / KHR RT**
1. **把 RT pipeline 降级成 compute + `RayQuery`**：这是绕过一切工具限制的杀招。`RayQuery` 在 rtc 里是可调试的（NVIDIA 上甚至只能抓这个），你可以保留完全相同的 BVH 和 TLAS，只把 `TraceRay` 换成 `rayQuery.Initialize/Proceed/TraceRayInline`，然后在 rtc 里单步。
2. 需要看“真实 RT pipeline 的绑定状态”→ `gfxreconstruct` + JSON。
3. 需要 RT 波形/occupancy → Nsight Graphics GPU Trace 或 RGP。

---

## 几点风险提示

- 上面那些 MCP repo 全是**近几个月新建、个位数到十几个 star** 的项目，代码质量未经审计。它们会 `subprocess` 起 profiler 并读你的抓帧文件，建议**只读沙箱里跑，别在有 NDAs 的工程机上直接装**。
- 别指望“GUI + computer use”方案。Qt 的 UIA 可访问性大概会让 agent 在“点击 Shader Debugger 面板”这一步就卡死。
- `nsight-graphics-mcp` 那种“capture → SQLite 索引”的思路值得抄：**profiler 的原始输出永远不适合直接塞进上下文，必须有一层 schema 化的索引**，否则一个 GPU Trace 的 CSV 就几十 MB。

**一句话总结**：PIX/Nsight 解决“人眼单步”，MCP 真正该做的是“抓帧编排 + 结构化导出 + 自建探针”这三件事；RT shader 想自动化调试，本质上是**把 printf 工程做好**，而不是给 profiler 套壳。
