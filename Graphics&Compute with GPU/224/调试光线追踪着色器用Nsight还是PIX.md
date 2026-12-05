# 调试光线追踪着色器用Nsight还是PIX

## 🧑‍💻 User

调试ray tracing shader推荐nsight还是pix？

---
## 😀 默认助手 (7)

## 结论先行

**主要看两件事：你的 API 和显卡，以及你要调的是“渲染结果对吗”还是“这条 ray 为什么没命中”。**

- **在 D3D12、Vulkan 下，并且使用 NVIDIA 显卡** → **先用 Nsight Graphics**，它同时具备 RT 专属视图和可对 RT shader 做源码级单步的 Shader Debugger，是调试 RT shader 的主力工具。
- **在 D3D12 下，使用 AMD、Intel 显卡，或者面向 Xbox** → **PIX**（Nsight 在这种情况下根本跑不了）。
- **两个都用是常态**：Nsight 用来逐行单步和验证，PIX 用来检查 D3D12 资源、屏障和加速结构的具体内容，并做自动化捕获。

---

## 对比

| 维度 | Nsight Graphics | PIX |
|---|---|---|
| API | D3D12、Vulkan（含 Vulkan RT） | 仅 D3D12（以及 Xbox） |
| 硬件 | 仅 NVIDIA | 任意厂商（Win10/11） |
| RT 专属视图 | ✅ 加速结构查看、ray dispatch 统计、逐 shader 命中分布 | ✅ AS 查看器、逐 dispatch 资源绑定 |
| RT shader 单步 | ✅ 相对成熟（源码级、查看寄存器或 SASS） | ⚠️ 长期偏弱或有限，新版本在改善，需实测 |
| GPU crash 和 TDR 事后分析 | ✅ Nsight Aftermath（RT 场景很好用） | ⚠️ 用 PIX 的 GPU 捕获时间线间接定位 |
| 自动化/CI | 较弱 | ✅ `PIXBeginCapture` 程序化捕获，适合回归测试 |
| 捕获体积与速度 | 中等 | 大，RT 场景动辄 GB 级 |

<details>
<summary><b>为什么“单步调试”往往不是 RT 调试的瓶颈（展开）</b></summary>

RT shader 的 bug 有 90% 不在算术上，而在下面这些地方。这些用单步调试很难发现，用可视化更有效：

1. **加速结构（AS）本身错了**，例如 BLAS 的 `buildFlags`、triangle winding 或 transform 不一致，导致三角形不在你以为的位置。要先把 TLAS 或 BLAS 渲染出来看。
2. **实例变换和 instance mask 的问题**，例如矩阵没转置或没做 `row_major`、mask 位对不上、`InstanceID` 映射错。
3. **ray flags** 的问题（`FORCE_OPAQUE`、`CULL_*`、`SKIP_PROCEDURAL`），以及 `tMin` 和 `tMax` 取得了不合理的值（比如 `tMax` 给了 `INF`，但 `tMin` 是负数）。
4. **hit group 或 SBT 索引算错**，导致该进 closest-hit 的进了 any-hit，或者 miss shader 被调用。
5. **跨厂商实现差异**：水密性（watertightness）、退化三角形、精度。NVIDIA 上对，AMD 上错是完全可能的。

对应的低成本手段（比任何 profiler 都快）：把 `InstanceID`、`PrimitiveID`、命中距离或重心坐标直接输出成颜色；把“命中平面”画出来；先用一个“全部强制不透明加全命中”的 debug 模式验证 AS 和 SBT。

</details>

## 建议的工作流

1. **先做可视化输出**（5 分钟，跨厂商都能用）：用 `InstanceID`、`PrimitiveID` 或 `t` 上色，确认是“没命中”还是“命中了错的三角形”。
2. **用 PIX 抓一帧**（如果使用的是 D3D12）：检查 AS 资源内容、SBT 上传的数据、`DispatchRays` 的 descriptor table 有没有绑错。这类问题 PIX 看起来最直接。
3. **用 Nsight 做 shader 单步**（如果你有 N 卡）：在 Shader Debugger 里对 `raygen`、`closesthit`、`miss` 逐行查看，看 ray 的 `origin`、`direction` 以及返回值是否符合预期。记得带上 `-Zi` 并且嵌入 PDB（或用 `-Qembed_debug`/DXIL 调试信息）。
4. **N 卡和 A 卡各跑一次**：RT 的跨厂商差异是真实存在的，只有单卡验证不算通过。

<details>
<summary><b>其他值得放进工具箱的工具</b></summary>

- **RenderDoc**：D3D12 和 Vulkan 通用，跨厂商，抓帧快、轻量。RT 支持够用（能看到 AS、ray dispatch），但 shader 单步体验不如 Nsight，适合快速查看绑定。
- **AMD Radeon GPU Profiler (RGP)**：Vulkan 加 AMD 卡时的性能分析首选。
- **Radeon GPU Detective**：AMD 的 GPU crash dump，等价于 Aftermath。
- **Nsight Aftermath**：RT shader 导致 device removed 时，这是唯一能拿到“哪个 shader、哪条指令”的工具，值得单独接入。
- **DXC 或 SLANG 的 `-Zi` 加 `dxc -dumpbin`**：编译期确认 SBT 里 shader 的 identifier 和根签名是否预期一致。

</details>

## 一个坑

**工具能力会随版本变化很快**，尤其 PIX 的 RT shader 调试支持。在选定方案之前，请用你手头的具体版本抓一个最小的 RT demo（单个三角形加一次 `DispatchRays`）实测一遍“能不能进入 shader 并单步”，这能避免后续推进到一半才发现工具不支持。

如果你告诉我你的 **API、显卡、引擎（UE/自研/DXR 直接写）**，我可以给更具体的操作路径和该开哪些选项。
