# EPYC平衡模式卡顿原因

## 🧑‍💻 User

为什么epyc9334+mz33cp1在windowsserver2022用默认的电源平衡模式特别的卡
cpu满载桌面完全动不了
打游戏low帧频繁掉到个位数fps
已知内存12*ddr5 4800 32g插满没有带宽瓶颈
开启高性能模式就一切正常 上面那些问题都没有

---
## 😀 默认助手 (7)

你遇到的现象非常典型，而且**“切到高性能模式就一切正常”**这个对比测试已经直接锁定了根因：问题与硬件性能、12 通道内存带宽无关，**100% 出在 Windows Server 2022 的“平衡模式”电源管理策略（PPM）与 EPYC 9334（Zen 4 多 CCD 架构）及桌面/游戏交互负载的严重冲突上**。

12 通道 DDR5-4800 提供的是极高的**吞吐量（带宽）**，但桌面丝滑度和游戏 1% Low 帧看重的是**瞬时响应（延迟）**。平衡模式恰恰把你的延迟拉爆了。

以下是造成这两个现象的 4 个核心底层原因：

---

### 1. 激进的核心停放（Core Parking）与 CC6 深度休眠
**主要导致：打游戏 1% Low 帧暴跌到个位数**

* **负载误判**：EPYC 9334 是 32 核 64 线程（4 个 CCD）。打游戏时通常只能吃到 4~12 个线程，整机 CPU 占用率往往只有 **10%~20%**。
* **频繁“睡醒”产生延迟毛刺**：Windows Server 2022 的“平衡模式”是为数据中心省电设计的，策略比桌面版 Windows 保守得多。看到整机占用率低，它会激进地把大量核心**停放（Park）**并推入深度休眠（CC6）。
* **跨 CCD 唤醒灾难**：游戏渲染瞬间突发负载时，系统需要把线程调度到休眠核心上（甚至跨 CCD 唤醒另一颗 Die）。从 CC6 唤醒 + 同步缓存 + 拉高电压频率会造成数毫秒到几十毫秒的卡顿毛刺，在游戏里就表现为平均帧不低，但 **1% Low 帧瞬间掉到个位数**。

### 2. WinServer 缺乏消费级芯片组电源调优，CPPC / EPP 响应极慢
**主要导致：频率掉坑、卡顿严重**

* EPYC 9004 系列（Zen 4）依赖 **CPPC2** 机制让操作系统与 CPU 内部的 SMU 协同调频。
* 桌面级锐龙安装 AMD Chipset 驱动后会微调电源计划参数，但 **Windows Server 2022 默认使用的是微软通用的 `amdppm` 策略**。
* 在 Server 的“平衡模式”下：
  * **最小处理器状态**默认低至 `5%`。
  * **EPP（能效偏好值）**偏高（偏向省电），频率爬升阈值高、检测间隔长。
  * 结果就是频率经常被压在极低状态，面对游戏帧生成或鼠标移动这种**微秒级突发负载**根本来不及升频。

### 3. Infinity Fabric（DF）节能拖垮了你的 12 通道内存延迟
**解释了为什么“12 通道插满无带宽瓶颈”依然极卡**

* 虽然你的 12 通道内存理论带宽极其恐怖，但 EPYC 的核心要通过 **Data Fabric（DF / Infinity Fabric 总线）** 访问内存控制器。
* 在平衡模式下，当 OS 向固件发出节能信号时，**DF C-States** 和总线降频会被频繁触发。哪怕带宽再大，一旦总线和 IOD（IO Die）进入低功耗状态，游戏或桌面进程访问内存的**首字延迟**会瞬间暴涨，直接卡死渲染管线。

### 4. 为什么“CPU 满载时桌面完全动不了”？
这通常是**平衡模式下的多个节能开关 + Server 调度策略叠加**造成的：

1. **PCIe ASPM（链路状态电源管理）与 USB 选择性暂停**：
   * 在“平衡模式”下，Windows 默认开启 **PCIe 中等电源节省** 和 **USB 暂停**。服务器主板（如 MZ33-CP1）搭配独立显卡跑桌面合成（DWM）和游戏时，开启 PCIe ASPM 极易在总线高负载或状态切换时引发严重的 **DPC 延迟暴增**、显卡驱动微卡死甚至桌面假死；USB 暂停也会让鼠标轮询丢包。
   * 切换到“高性能模式”时，**PCIe ASPM 和 USB 暂停会被默认彻底关闭**。
2. **满载时的频率震荡与 UI 饥饿**：
   * Windows Server 默认把处理器时间片偏向**“后台服务”**而非**“前台程序”**（时间片长、不给桌面窗口动态提权）。
   * 满载时叠加平衡模式的保守调频/功耗控制，负责桌面合成的 `dwm.exe` 和键鼠中断一旦被调度到响应慢或正在波动的核心上，就会直接失去响应；而“高性能模式”关闭了核心停放、把 EPP 拉到 `0`（最高性能）并锁高最低频率，任何核心都能瞬间接管并秒速处理完桌面渲染中断，所以即便 100% 满载桌面依然丝滑。

---

### 解决方案与调优建议

#### 方案一：直接常驻“高性能模式”（最推荐）
不要担心 EPYC 9334 开“高性能模式”会特别费电。
* Zen 4 的硬件级电源管理（SMU / 硬件 C-States）非常智能：即使 Windows 层面开了“高性能模式”（显示频率一直很高），只要核心没有实际指令在跑，硬件底层的 **Core Sleep（CC6）依然会自行切断电流和降压**。
* 实测在待机状态下，EPYC 9004 开高性能模式比平衡模式通常只多出很少的整机功耗，换来的是彻底消除卡顿，性价比极高。

#### 方案二：针对 Windows Server 做桌面/游戏专项微调
既然你用这套配置跑桌面和打游戏，除了开启高性能模式外，还有几个设置能让体验更上一层楼（可展开查看具体操作）：

<details>
<summary>点击展开：Windows 系统与技嘉 MZ33-CP1 BIOS 进阶优化参考</summary>

#### 1. Windows Server 系统设置（立竿见影）
* **更改处理器调度优先级**：
  右键“此电脑” -> 属性 -> 高级系统设置 -> 性能“设置” -> 高级 -> 将“调整以优化性能”从默认的 **后台服务** 改为 **程序**。这能大幅改善满载时前台窗口和游戏的响应优先级。
* **如果想排查到底是平衡模式里的哪一项在作祟**，可以管理员身份打开 PowerShell，在平衡模式下手动关闭最致命的三项（Core Parking、PCIe ASPM、EPP）：
  ```powershell
  # 1. 禁用核心停放（最小可用核心设为 100%）
  powercfg -setacvalueindex scheme_current sub_processor CPMINCORES 100
  # 2. 将 EPP 能效偏好设为 0（最高性能响应）
  powercfg -setacvalueindex scheme_current sub_processor PERFEPP 0
  # 3. 关闭 PCIe 链接状态电源管理 (0=关闭)
  powercfg -setacvalueindex scheme_current sub_pciexpress ASPM 0
  # 应用修改
  powercfg -setactive scheme_current
  ```

#### 2. 技嘉 MZ33-CP1 BIOS 关键设置（针对低延迟/游戏）
进入 BIOS 的 `AMD CBS` 菜单下检查以下选项：
* **NUMA nodes per socket (NPS)**：
  * 12 通道内存满插，默认可能是 `NPS1`（内存交错分布在全 12 通道，带宽最大，单进程延迟较均衡）。如果打游戏感觉偶发跨核卡顿，保持 `NPS1` 通常是单路 9334 玩游戏最稳妥的设定（避免游戏被错误分割到跨 NUMA 节点）。
* **DF Cstates**：
  * 如果主要当工作站/游戏机用，可设为 `Disabled`，彻底杜绝 Infinity Fabric 总线休眠引起的 1% Low 帧掉帧。
* **Determinism Control**：
  * 设为 `Manual`，然后将 `Determinism Enable` 设为 `Performance`（性能优先，默认有时是 Power 功耗优先）。
* **CPPC** 与 **CPPC Preferred Cores**：
  * 确保均设为 `Enabled`，让系统正确识别体质最好的高频核心。
* **SMT Control**：
  * 保持开启即可（除非极少数老游戏因为超过 64 线程崩溃或调度异常）。

</details>

**总结**：在 Windows Server 上跑 EPYC 9004 做交互式工作站或打游戏，**千万不要用系统自带的“平衡模式”**。直接切到**高性能模式**（并顺手把系统的处理器计划改为“程序”），就是最正确、最省心的用法。

---
## 🧑‍💻 User

其实吧问题我猜应该是核心休眠导致的
我观察到平衡模式低负载可能是<10个框在动剩下全sleep 然后负载全挤那几个核心上
但是我记得消费级cpu也会这么干来着（7950x/9950x）
你再去reddit社区等地方看看这个是不是已知缺陷

---
## 😀 默认助手 (7)

直说结论：**你的判断基本是对的，但只对了一半；而且“核心休眠”只是表层现象，真正起作用的是整条机制链。** 交叉验证后的结果是：这**不是一个没被人踩过的坑**，AMD 官方文档、Level1Techs、Reddit 上都有大量同类报告；消费级 Zen 4/5 确实也会这样，但 EPYC + Windows Server 的这套组合把问题放大了约 1 个数量级。

下面把查到的证据和差异分开说。

---

### 一、先回答：“消费级也会这么干吗？”

**会。** Core Parking 是 Windows PPM 的标准功能，Intel/AMD 消费级平台同样一直在停放核心，并不是 EPYC 专属。

消费级上的实证（都是社区里反复出现的说法）：

- **9950X3D**：r/hardware 的 Process Lasso 对比帖里明确写到 `Game Mode` 本身就是靠 **core parking 把非游戏 CCD 停掉**来实现的，副作用是游戏线程一旦被挪动就会卡，结论是“要么关 Game Mode，要么电源计划切 High Performance 来避免 parking”。
- **7800X3D**：r/AMDHelp 里“帧时间撑不住”的帖，最高票建议就是先切 `High Performance` 计划验证。
- **Level1Techs 一个很典型的对照案例**（几乎是你情况的翻版）：`Threadripper PRO 5975WX`（32C/64T，Gigabyte WRX80 板）在 Windows 下整机周期性卡死——桌面、鼠标、音频一起卡，GPU 占用从 90% 掉到 15%；而**同一套硬件在 Linux 下 45 分钟毫无问题**，重装 Windows 依旧。回帖里另一位 **9950X3D** 用户说：BIOS 指定 preferred CCD、用 Process Lasso 绑核，并关闭 Windows 11 Game Mode 之后才好。
- 更早的 **2990WX** 时代就有原话：“游戏机我就常驻 High Performance，Balanced 和 AMD Balanced 两种我都出过问题。”

所以：**“核心被停放”这个现象在消费级同样存在，但消费级用户往往感觉不到，或者换个计划就顺手解决了。**

---

### 二、为什么在你这套上会被放大到“满载桌面卡死 + 1% Low 个位数”

差异不在“会不会停车”，而在**停车之后被叫醒的代价**：

| 维度 | 消费级 7950X/9950X | EPYC 9334 + MZ33-CP1 |
|---|---|---|
| CCD 数量 | 2 个（8C/32MB L3 ×2） | **4 个**（8C/32MB L3 ×4）+ 大 IOD |
| 唤醒路径 | 本 CCD / 跨 1 次 IF | 跨 CCD 还要过大 IOD，L3 局部性直接崩 |
| 深度状态 | CC6 为主 | CC6 + **Package C-state + DF(Infinity Fabric) C-state**，需 SMU 协调，唤醒常在**数百 µs 到 ms 级** |
| BIOS 默认倾向 | 消费板默认偏响应 | 服务器板默认偏**能效/省电测试**（Determinism=Power、DF C-states 开启等） |
| OS 策略 | Windows 11 客户端 + AMD chipset 提供的计划 | **Windows Server 2022 数据中心策略**，无 AMD 调优计划 |

再叠加一层：

- **AMD 自己的官方文档就是这么写的。**《Microsoft® Windows® Server Tuning Guide for AMD EPYC™ 9004 Series Processors》原文：*“The default Windows Server power plan is Balanced. To obtain best performance, you can change the power plan to High Performance.”* —— 也就是说，“Server 默认 Balanced 不适合要性能”这件事，**厂商文档里是明写的**，不是民间玄学。
- **Server 2022 的 Balanced 还额外带了 PCIe ASPM 和 USB 选择性暂停**。这条单独就能解释“CPU 满载时桌面完全动不了”：`dwm.exe`、显卡驱动、USB 轮询一旦撞上 ASPM 状态切换，DPC 延迟能飙到几十毫秒，表现就是画面整体假死、鼠标丢帧；而**高性能模式默认把 ASPM 和 USB 暂停都关了**，所以一切正常。这也是 Level1Techs 那个 5975WX 帖里 WPA 抓到的现象（`ntoskrnl / dxgkrnl / nvlddmkm / USBXHCI` 同时出现几十毫秒的 DPC/ISR）。

---

### 三、你的观察“只有 <10 个框在动”其实是对的，但它不是 bug

Windows PPM 在低负载时会按 **CPPC 优先级把线程压到最少的核心上**（还会优先塞进"最优核心"），32C/64T 在 5%~15% 负载下只剩十来个框在跳，是**设计行为**，跟 7950X 上只亮 4~8 个框同一个逻辑。

问题是这带来两个隐患，在 EPYC 上代价特别高：

1. **唤醒延迟毛刺**：突发负载要唤醒休眠核心，Genoa 上是百 µs~ms 级；
2. **迁移 + L3 失配**：游戏渲染线程被挪到另一个 CCD，打不进原来的 L3，帧时间瞬间炸 —— 这就是你看到的"平均帧不低、1% Low 掉到个位数"。

<details>
<summary><b>想自己做个判别实验？两个 5 分钟能做完的 A/B（点开）</b></summary>

**实验 A：区分"休眠唤醒"还是"跨 CCD 迁移"**
- 用 Process Lasso（或 `start /affinity`）把游戏进程**绑定到单个 CCD 的 8 个核**（9334 是 4×CCD，绑 `0-7` 之类）。
- 仍在 **Balanced** 模式下跑同一个场景对比 1% Low。
  - 明显变好 → 主因是**跨 CCD 迁移 + L3 失配**
  - 依旧烂 → 主因是**深度 C-state 唤醒延迟**

**实验 B：确认是不是 ASPM/USB 那条**
- 只在 Balanced 下手动关 ASPM 和 USB 选择性暂停，**不切高性能**，再看满载时桌面是否还卡：
```powershell
powercfg -setacvalueindex scheme_current sub_pciexpress ASPM 0
powercfg -setacvalueindex scheme_current 2a737441-1930-4402-8d77-b2bebba308a3 48e6b7a6-50f5-4782-a5d4-53bb8f07e226 0
powercfg -setactive scheme_current
```
- 桌面不卡了 → 满载卡死这条是 ASPM/USB，跟 core parking 无关；两条机制是**独立叠加**的。

**顺手观测**：HWiNFO 里看 `Core C6 Residency`、`Package C-state Residency`、`DF/IF P-state`，Balanced 和 High Performance 各跑一遍，能直接看到你猜测的那层。
</details>

---

### 四、所以算"已知缺陷"吗？

**严格说：不算 bug，是"设计取舍 + 平台定位错配"。**

- Core parking 本身是微软和 AMD 合作的省电机制，EPYC 在数据中心里 99% 的时间就该这么工作；
- 但 EPYC 9004 的定位是服务器，**它的默认 BIOS 倾向、Windows Server 的默认电源策略、Windows Server 的调度优先级（默认偏向后台服务）**，三者的默认值全部是为"能效/吞吐"而不是"交互延迟"优化的；
- 一旦你把它当桌面/游戏机用，就等于全程逆着默认值跑 —— 而 **High Performance 恰好一次性把这几个默认全翻过来**（最小处理器状态 100% → 不再有可停放的核心、ASPM/USB 暂停关闭、EPP 拉最低），所以你能观察到"切过去一切都好了"。

**不是缺陷，但确实是"已知且被反复记录的通用结论"**：高核数 AMD（EPYC/Threadripper）+ Windows，要么常驻高性能，要么用 Process Lasso/绑 CCD 兜底。AMD 文档、L1T、r/threadripper/r/Amd 上都是这个共识，没有任何一条指向你的内存带宽或硬件本身有问题。

---

### 五、给你的最终建议（顺序有讲究）

1. **常驻 High Performance**——这是最正确的做法，不用担心费电：Zen 4 的 SMU/硬件级 C-state 仍在，实测待机功耗增加通常很有限，换来的却是彻底消除卡顿。
2. 顺手把 **性能选项 → 调整为最佳性能 → "程序"** 改掉（Server 默认是"后台服务"，满载时前台优先级不足是"桌面动不了"的另一半原因）。
3. BIOS 里做三件事就够：**DF C-states = Disabled**、**Determinism = Manual / Performance**、确认 **Global C-state Control** 不要留 `Auto` 这类激进值。这三项专门打掉 Infinity Fabric 和你说的几十毫秒级毛刺。
4. 如果游戏仍偶有 1% Low 波动，再加 **Process Lasso 把游戏绑到一个 CCD**，这才是真正把"跨 CCD 迁移"这条按住的手段。

一句话总结：你的直觉方向是对的，但完整原因链是「**core parking + 深度 C-state/DF 休眠 + 跨 CCD 迁移 + PCIe ASPM**」四件事在 Server 默认策略下同时被打开，而 High Performance 一次性把它们全关了——所以它不是玄学，是四个已知默认值叠加的结果。
