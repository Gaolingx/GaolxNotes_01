# Nsight GPU Trace蓝屏FECS错误解决

## 🧑‍💻 User

nsight graphics gpu trace蓝屏 Graphics FECS Exception: UCODE Fatal Error
如何解决？

---
## 😀 默认助手 (7)

# Nsight Graphics GPU Trace 触发 “Graphics FECS Exception: UCODE Fatal Error” 蓝屏

## 先弄清这个错误是什么

| 术语 | 含义 |
|---|---|
| **FECS** | Front-End Context Switch，GPU 前端上下文切换**微控制器**（GPU 内的 ucode 固件处理器，负责 GR 引擎的 context switch / 抢占 / 时间片调度） |
| **UCODE Fatal Error** | 该微控制器的固件自身报了**致命异常**——即 GPU 引擎层面已经“死”了，不是普通的应用错误 |
| **对应 Xid** | Windows 事件查看器里 `nvlddmkm` **Event ID 13**（=Linux 的 Xid 13 “Graphics Engine Exception”），随后通常跟 Event ID 14 和一堆 **153 (TDR)** |

**关键结论：** 这不是“Nsight 用错了”那么简单，而是 GPU 收到了一条它无法执行/无法完成上下文切换的命令，固件直接 fatal。GPU Trace 的特殊之处在于它会让 GPU 进入**独占、禁用抢占、串行化**的性能采集模式，任何一点时序/命令流异常都会直接踩到 FECS。所以问题可能出在**驱动 bug、系统配置冲突、或硬件本身不稳**三者之一——必须分三步排查，不能只盯着 Nsight。

蓝屏代码也能帮助定位：

| Bugcheck | 含义 | 指向 |
|---|---|---|
| `0x119` VIDEO_SCHEDULER_INTERNAL_ERROR | GPU 调度器内部错误 | **最典型**，FECS/驱动层致命 |
| `0x116` VIDEO_TDR_ERROR | 2 秒超时未响应 | 采集负载过重 / 卡死 |
| `0x133` DPC_WATCHDOG_VIOLATION | DPC 卡死 | 驱动在中断里死等 |
| `0x1A` / `0x50` | 内存管理 / 页错误 | 显存或驱动内存损坏 |
| `0x3B` / `0x7E` | 驱动访问违例 | 驱动 bug |

---

## 第一步（5 分钟）：判断是“硬件/驱动不稳”还是“Nsight 特有”

这一步最重要，别跳过：

1. **先不用 Nsight**，用 3DMark Time Spy 压力测试 / OCCT VRAM / FurMark 跑 30 分钟。
2. 打开**事件查看器 → Windows 日志 → 系统 → 筛选来源 `nvlddmkm`**。
   - 如果**不打 Nsight 也出现 Event ID 13 / FECS Exception** → **硬件或驱动问题**，直接跳到「第四步」。此时折腾 Nsight 毫无意义。
   - 如果**只有开 GPU Trace 才复现** → 配置冲突或驱动 bug，做第二、三步。

---

## 第二步：环境清理（命中率最高）

GPU Trace 要求 GPU 处于**准独占**状态，下面这些是最常见的元凶，全部关掉再试：

| 项目 | 关闭方法 |
|---|---|
| **硬件加速 GPU 计划 (HAGS)** | 设置 → 系统 → 屏幕 → 显示卡 → 更改默认图形设置 → 「硬件加速 GPU 计划」**关** → **必须重启** |
| **窗口化游戏优化** | 同上页面 →「对窗口化游戏进行优化」关 |
| **内存完整性 / 内核隔离 (HVCI)** | Windows 安全中心 → 设备安全性 → 内核隔离 → 内存完整性 **关** → 重启（这个会直接干扰 Nsight 的内核态注入） |
| **VBS / 基于虚拟化的安全性** | 同上，一并关掉测试 |
| **所有 Overlay** | NVIDIA App 游戏内叠加、GeForce Experience、Steam、Discord、OBS、Xbox Game Bar、RTSS |
| **所有 GPU 监控/超频软件** | MSI Afterburner、RTSS、GPU-Z、HWiNFO、各类灯控软件（iCUE/ArmouryCrate 也会挂钩驱动） |
| **浏览器硬件加速 / Wallpaper Engine** | 关掉，别让别的程序占用 GPU |
| **非目标 3D 程序** | 只留被测应用，其他渲染程序全退 |

另外：

- **右键 → 以管理员身份运行** Nsight Graphics（必须）。
- **显示器一定要接在独显上**；笔记本请切到 **MUX / 独显直连**模式，BIOS 里**禁用核显**再测一次。
- 关掉 **NVIDIA 控制面板 → 管理 3D 设置 → 垂直同步/G-Sync**、以及「调试模式」之外的超频。

> ⚠️ GPU Trace 在 **Optimus 混合输出、虚拟机/GPU 直通、WSL、远程桌面、多卡/NVLink** 环境下**官方不支持**，这些场景下出 FECS fatal 属于“预期结果”，只能换机器。

---

## 第三步：版本匹配与干净重装（驱动 bug 占很大比例）

“UCODE Fatal Error”在很多情况下就是**驱动与 Nsight 版本不配套导致的驱动 bug**，换版本能直接绕过。

1. **对齐版本**：查 Nsight Graphics 当版 `Release Notes` 里 “GPU Trace requires driver **Rxxx** or later” 的最低驱动要求，然后：
   - Nsight Graphics 升到**最新版**；
   - 驱动升级到**比要求更高一个分支**（推荐用 **Studio 驱动**，比 Game Ready 稳）。二者**不要一个很旧一个新**。
2. **干净安装**：用 **DDU** 在安全模式下彻底卸载驱动 → 重启 → 装新驱动 → 重启。顺手卸掉其他 NVIDIA 开发者工具（旧版 Nsight Systems / VSE / 老版 Nsight Graphics），它们会注入冲突的 Vulkan/GL 隐式层。
3. **清理 Vulkan 隐式层残留**（老版本 Nsight / RenderDoc 残留会导致命令流损坏 → FECS 异常）：
   - 检查注册表 `HKCU\Software\Khronos\Vulkan\ImplicitLayers` 和 `HKLM\...`，删掉指向已不存在 DLL 的项。
4. **回退驱动验证**：如果最新驱动必崩，换**上一个分支**（例如 55x → 53x）测一次。能跑通就说明是驱动回归，直接按第五步报给 NVIDIA。

---

## 第四步：硬件与固件稳定性

FECS ucode fatal 是**典型的“显卡不稳”信号**，Nsight 只是把它逼出来了：

1. **恢复全默认频率**：Afterburner/驱动里所有核心/显存超频、`undervolt`、功耗墙修改全部还原；显存超频尤其容易触发 FECS fatal。
2. **BIOS 试验项**（逐项关掉测试，定位后可以再打开）：
   - 关闭 **Resizable BAR / Above 4G Decoding**（GPU Trace + ReBAR 有已知问题）
   - **PCIe 速率降到 Gen3**（Gen4/Gen5 + 竖装延长线/转接卡不稳是高频原因）
   - 关闭 **PCIe ASPM / 节能**
3. **供电与物理**：PCIe 12VHPWR/8pin 插到位、不要用一分二转接、电源余量足够、内存跑 XMP 时先关 XMP 排除系统整体不稳。
4. **更新主板 BIOS + 芯片组驱动**。
5. 如果 `0x1A`/`0x50` 为主，跑 **MemTest86** 和显存测试，出现报错基本可判 RMA。

---

## 第五步：Nsight 侧的规避与降载

在环境干净的前提下，用**最小采集配置**跑通，再逐项加回来：

```
GPU Trace 采集建议：
- 关闭 "Auto Performance" / 周期性采样 / 高级计数器全选
- 只勾选 1~2 个必需的 pass（如仅 GPU Workload / 仅 Frame Time）
- 缩短采集帧数（1~5 帧），避免长时间独占导致 TDR
- 优先用 "Launch Application" 而不是 "Attach to Process"
- 第一次先用 "Frame Debugger / API Inspector" 验证应用本身能被拦截（侵入性远低于 GPU Trace）
```

如果 Frame Debugger 也崩 → 注入层/驱动问题；只有 GPU Trace 崩 → 采集器与驱动组合的 bug，按下一步上报。

---

## 抓证据 & 上报 NVIDIA（要拿到真正修复只能走这条）

发生蓝屏后收集以下内容，发到 **NVIDIA Developer Forums → Nsight Graphics** 板块（或 Nsight 里 `Help → Report a bug`）：

```text
必附信息：
1. 蓝屏代码 + C:\Windows\Minidump\*.dmp（WinDbg 执行 !analyze -v，看是否 nvlddmkm.sys）
2. 事件查看器 nvlddmkm Event ID 13 / 14 / 153 的完整 XML
3. GPU 型号 / 驱动版本(nvidia-smi) / Nsight Graphics 版本 / Windows 版本(build)
4. 被测应用名 + 图形 API(D3D12/Vulkan/...)
5. 复现步骤 + 是否 100% 复现
6. （可选）BIOS 里把 TdrDelay 调到 10 秒，看是否能从蓝屏变成"采集失败"，有助于区分超时与真 fatal
   reg add "HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers" /v TdrDelay /t REG_DWORD /d 10 /f
```

---

## 兜底方案（如果短期内解决不了）

<details>
<summary>展开：替代工具与临时绕行</summary>

- **换机器做 GPU Trace**：找一台台式机 + 单张 Turing 及以上的独显（无核显、无 MUX、无转接卡），这是最省时间的做法。
- **只用 Nsight Systems**：看 CPU/GPU 时间线、调度、API 开销，不进入 GPU Trace 的独占采集模式，几乎不会触发 FECS。
- **RenderDoc / PIX**：做 API 层逐帧调试，侵入性低于 GPU Trace；PIX 对 D3D12 支持很好。
- **Nsight Graphics 的 Frame Debugger**：绝大多数“某帧为什么慢”的问题它就能回答，不必上 GPU Trace。
- 若你只是想要**性能计数器**，也可以在支持的机器上改用 **NVIDIA Nsight Compute**（计算）或 **DCGM/nvidia-smi** 采样。

</details>

---

## 最后

请补充三个信息，我能进一步缩小范围：

1. **蓝屏代码**（0x119 / 0x116 / 0x133 / 其他）？
2. **GPU 型号 + 驱动版本 + Nsight Graphics 版本**？
3. **是笔记本还是台式机？显示器接在独显上吗？**（这决定了是不是“压根不支持”）

经验上优先级排序：**HAGS / 内存完整性开着** > **驱动与 Nsight 版本不匹配** > **显存或 PCIe 超频/ReBAR 不稳** > **显卡硬件本身有问题**。前两项能解决七八成的案例。
