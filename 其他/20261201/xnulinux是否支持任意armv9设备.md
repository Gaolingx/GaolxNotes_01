# xnulinux是否支持任意armv9设备

## 🧑‍💻 User

开发者 losfair 发布开源项目 xnulinux，可将苹果 macOS 内核 XNU 作为可加载模块运行于未经修改的 arm64 Linux 内核上，macOS 与 Linux 进程在同一 CPU 上原生并行，无需虚拟机。

在 Ubuntu 内核加载 xnu.ko 即可启动 macOS 27 系统盘进入桌面，Safari、Finder 等应用正常使用。已在 Apple Silicon 上验证
https://github.com/AFK-surf/xnulinux

他这玩意支持任意armv9设备吗 还是依赖m芯片特性啥的

---
## 😀 默认助手 (7)

我把仓库、README 和 `docs/` 里几篇设计文档都翻了一遍（`docs/m2.md`、`docs/production.md`、`xnu-patches/include/linux64.h` 以及 machine layer 补丁）。结论是：**它既没有绑定 M 芯片的私有硬件 IP，但也不是“任意 armv9 设备都能跑”**。它更准确地说是绑定在 **Apple 的 arm64e/PAC 生态、4K 页宿主和 macOS 系统盘** 这三样东西上。

## 一、官方验证范围就是“Apple Silicon 上的 arm64 Linux 虚拟机”

README 的 Status 段说得很直白：*“Working, on an Apple Silicon Mac running an arm64 Linux VM (krunkit) with 1 to 6 hosted CPUs”*；Requirements 第一条是：

> *An arm64 Linux host with **PAC** (Apple Silicon M1 or later in a **VM**: krunkit for GPU access, or tart), **4K pages**, 16 GB of RAM (8 GB of it reserved for the hosted kernel).*

所以“已在 Apple Silicon 上验证”指的是**在 M 芯片上的 arm64 Linux 客户机里验证**，不是在裸机 Asahi 上验证。这点很关键，因为虚拟机里 Linux 看到的是 virtio 设备，Apple 的 SoC IP 并不参与。

## 二、它其实刻意做成了“非 Apple”的 machine layer

这一点是回答你问题的核心，`docs/m2.md` 里写得很清楚：

- XNU 的基座是 macOS-DroidVM 的 `k27` 树（`xnu-12377.121.6`），其 **4K 页 BCM2837 machine layer 本来就是非 Apple 的**：GIC + generic timer，**没有 monitor（PPL/SPTM）**，没有 AIC、没有 PMGR/SMC/Apple PMU、没有 iBoot；
- 启动用的 `boot_args` 和 ADT（Apple 设备树）由 `xnu-ko/adt.c` 现场构造；`/chosen`、`/cpus` 和空 `arm-io` 节点都是自己编写的；
- 中断、定时器、异常、TLB 全交给宿主：XNU 永远不写 `VBAR_EL1` / `TTBR1` / `TCR` / `MAIR` / `SCTLR`，只往 Linux `L0[511]` 里那段空着的 `L1[384..495]` 写自己的页表项；
- 设备全靠 `kexts/`：磁盘是 Linux 上的一个文件（`XnuDisk`），显示是一块 framebuffer（`XnuDisplay`），网卡走 Linux netdev（`XnuEthernet`），GPU 走 `XnuDrm` → `xnudrmd` → DRM 渲染节点（Venus），没有渲染节点就退到 lavapipe 跑在 CPU 上。

也就是说：**Apple 专有硬件驱动这一层被整个绕开了**。`docs/production.md` 的 GPU 一节甚至写了 “on a Linux machine with its own GPU it is that GPU's driver”，作者的意图明显是理论上可以移植。

## 三、但硬性前提把“任意 armv9”挡掉了

<details>
<summary><b>逐项看（点击展开）</b></summary>

| 前提 | 为什么 | 非 Apple armv9 的风险 |
|---|---|---|
| **PAC / arm64e** | 宿主 Linux 内核（Ubuntu 是 `pac-ret`+BTI）和 XNU 侧都用了 pointer auth，`docs/m2.md` 专门有一行“PAC keys：XNU kernel keys ↔ Linux kernel keys，world switch 每次进出交换” | PAC 在 Armv8.3+ 是**可选**扩展。Armv9 名字本身不保证实现，也不保证固件/内核启用。缺 PAC 时 `pac*` 会退化成 NOP 或 undefined，macOS 27 那套 arm64e 用户态会直接不稳或崩溃，不是“慢一点” |
| **4K 页宿主** | XNU 用的是 4K 页变体（`xnu-patches/0001` 里把 commpage 的 `USER_PAGE_SHIFT_64` 改成 `PAGE_SHIFT`），才能和 Linux 共用用户半区布局 | 大多数发行版 arm64 内核是 4K，通常没问题；但 **Asahi Linux 是 16K**，所以裸机 Asahi 这条路径实际上跑不了。`docs/production.md` 把“用宿主自己的 16K 粒度”列为**未来工作** |
| **大块物理连续内存** | XNU 需要一块连续 DRAM（`alloc_contig_pages` / CMA），8 GB 起 | 依赖 `CONFIG_CMA` 与启动时能切出这么大一块连续内存。PoC 阶段还要 `mem=` + 固定 `carve_base` + `nokaslr`，见 production.md 第 3 节 |
| **靠 kallsyms 找内核符号** | out-of-tree 的 `fki.ko` 通过 kallsyms 解析 `__get_vm_area_caller` 之类未导出符号 | 换内核版本/换发行版补丁（尤其 Ubuntu/Debian 差异、LTO、符号裁剪）就会失败，这也是它明确“against the newest generic kernel headers”做 CI 的原因 |
| **macOS 27 系统盘** | 必须由 Apple 安装器/Apple 虚拟化做出的磁盘，还要 `mk-macvm-disk.sh` 把 OS cryptex 并进 System 卷、`kc-amfi-platform.py` 改 AMFI 期望的平台版本、放宽 SIP | 这一步要**一台 Mac + Xcode**，且涉及 Apple 的虚拟化许可；和 CPU 是哪个 SoC 无关，但把“随便找台 armv9 板子”这条路堵死了 |
| **半成品状态** | SIP/AMFI 被 patch、trust cache 自己补、只能算 30 分钟压测、单次 boot 31–48 s | 目前是能演示的 PoC，不是产品 |

</details>

顺带一提：**“armv9”这个前提本身就跑偏了**。Apple M1/M2 大致是 Armv8.5/8.6 世代的核，连 SVE/SVE2、MTE 这些 v9 常见特性都不实现。这项目要的是 **PAC + 4K 页 + 一块大连续内存**，跟 v9 没什么关系；反过来说，一个实现了 PAC 的 Armv9 SoC 不会因为“是 v9”就更适合。

## 四、一句话判断

- **不依赖** M 芯片的私有硬件（无 AIC/PMU/SMC/iBoot/SPTM，machine layer 源自跑树莓派 4 的 4K 非 Apple 树，设备全被 kexts 顶替）——所以架构上没有“M 芯片专属”的硬编码；
- **依赖** Apple 的 arm64e/PAC 语义、4K 页宿主、大块 CMA、以及一台 Mac 来造系统盘——所以**现在不支持“任意 armv9 设备”**，非 Apple 的 PAC 板子（Snapdragon X、Ampere、Graviton 之类）理论上是最值得试的方向，但项目里**没有任何非 Apple 主机的验证记录**；
- 而且整个仓库是 2026-11-20 建的、三天内推到 773 star，**只有作者自己的截图/测速，没有第三方复现**，把它当“能演示的 PoC”看比较合适。

想自己判断一台机器行不行，先看这两个：

```bash
grep -m1 ^Features /proc/cpuinfo | grep -oE '\b(apa|api|pauth)\b'   # PAC 是否可用
getconf PAGESIZE                                                    # 必须是 4096
```
