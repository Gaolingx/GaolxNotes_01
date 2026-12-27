# 高通KGSL驱动解析

## 🧑‍💻 User

Qualcomm KGSL GPU Kernel Driver是什么

---
## 😀 默认助手 (7)

## 一句话定义

**KGSL = Kernel Graphics Support Layer（内核图形支持层）**，是 Qualcomm 自家 Adreno GPU 的 **Linux 内核态驱动**。它是用户态 Adreno 驱动（UMD，即 `libGLESv2_adreno.so`、`vulkan.adreno.so` 等闭源二进制）与 GPU 硬件之间唯一的内核入口，负责显存管理、命令提交和功耗控制。代码位于 Android 内核的 `drivers/gpu/msm/` 目录，主文件是 `kgsl.c`、`kgsl_device.h`、`adreno*.c`，对外暴露 `/dev/kgsl-3d0` 字符设备。

> 官方仓库（Qualcomm 于 2023 年后开源并托管）的描述很直接：*"Required to use hardware accelerated OpenGL, compute and Vulkan on Qualcomm Snapdragon targets."* 职责是 GPU 内存管理、命令提交、GPU 功耗管理、向用户态提供调试/性能剖析接口。

---

## 它在整个图形栈中的位置

```text
App / Game
   │  (EGL / GLES / Vulkan / OpenCL)
   ▼
Adreno 用户态驱动 UMD（闭源 blob：libGLESv2_adreno、libvulkan_adreno、libgsl）
   │  ioctl + mmap
   ▼
KGSL 内核驱动（/dev/kgsl-3d0）      ← 本文主角
   │  寄存器读写 / 环形缓冲 / 固件
   ▼
Adreno GPU（A5xx / A6xx / A7xx…）+ GMU 固件
```

对比一下就能理解它的定位：在桌面 Linux 上，这个位置通常是 `i915`、`amdgpu` 这类 **DRM 驱动**；而 KGSL 是在 DRM/GEM 体系之外自成一套的、Android 时代的私有框架（它的历史可以追溯到 Windows Mobile 时代的 MSM 平台），因此**上游 mainline 内核里没有 KGSL**。

---

## 核心职责（四件事）

| 职责 | 具体做什么 |
|---|---|
| **显存/内存管理** | 维护 GPU 页表（GPUMMU/TTBR）、按进程隔离地址空间；分配 GPU 缓冲（`kgsl_pool`、memdesc），并支持 import 外部 `dma-buf`；在较新的内核中改用 `gpuobj` 体系 |
| **命令提交** | 在环形缓冲（ringbuffer）上管理 IB（indirect buffer），接受 UMD 下发的 `GPU_COMMAND`，并配合 fence/timestamp 支持同步 |
| **功耗与时钟** | 控制 GPU 电源域和时钟的上电、下电，管理 A6xx+ 的 **GMU**（Graphics Management Unit，用于运行 GPU 侧固件），支持 `msm-adreno-tz` devfreq governor 动态调频，也支持 GPU 独立供电轨（如 `cx`、`gx`、`mx`） |
| **容错与调试** | 处理 GPU fault（缺页、非法地址）、输出 `gpu fault` 日志并抓取 snapshot/devcoredump；提供 sysfs 和 debugfs 节点用于查看频率和负载、dump 各进程显存 |

---

<details>
<summary><b>关键实现细节（ioctl 接口、子系统划分）</b></summary>

**1. 设备节点**
- `/dev/kgsl-3d0`：主 GPU 的 3D 上下文（多 GPU 核时还有 `kgsl-3d1` 等）
- `/sys/class/kgsl/kgsl-3d0/`：sysfs，可以读取 `gpu_model`、`gpu_clock`、`devfreq/cur_freq`、`gpu_busy_percentage`、`gpu_fault_count` 等
- `/sys/kernel/debug/kgsl/`：debugfs，其中按进程列出 mem 条目、context 等

**2. 主要 ioctl（`KGSL_IOCTL_*`）**
- `DEVICE_START`、`GETPROPERTY`：打开设备并查询能力
- `DRAWCTXT_CREATE/DESTROY`：创建 GPU 上下文
- `GPU_COMMAND`：提交命令（含 IB 描述、同步点）
- `GPUOBJ_ALLOC`、`MAP_GPUOBJ_FD`、`GPUOBJ_IMPORT`、`GPUMEM_ALLOC`：进行内存分配和 dma-buf 导入
- `SYNCSOURCE_CREATE`、`TIMELINE_CREATE/INCREMENT`：新版 fence/timeline 同步源（对应 Android 的 `sync_file`）
- `TIMESTAMP`、`PERFCOUNTER`：用于计时和性能计数

**3. 源码子系统骨架**

```text
drivers/gpu/msm/
├── kgsl.c                # 字符设备、ioctl 分发、进程/上下文管理
├── kgsl_device.h         # 核心数据结构（kgsl_device / kgsl_context）
├── kgsl_mmu.c            # GPUMMU 页表、IOMMU 集成
├── kgsl_pool.c           # 页池（减少分配延迟）
├── kgsl_sync.c           # fence / syncsource
├── kgsl_snapshot.c       # fault 时抓取现场
├── kgsl_pwrctrl.c        # 电源、时钟、频率
├── kgsl_pwrscale*.c      # devfreq governor 接口
├── adreno_gmu.c          # A6xx+ GMU 固件与消息队列
├── adreno_a6xx.c / a7xx.c# 各代硬件的寄存器与初始化
└── kgsl_trace.h          # ftrace 埋点
```

**4. 固件依赖**

`/lib/firmware/`（或 vendor 分区）下的 `a630_sqe.fw`、`a650_gmu.bin`、`a660_gmu.bin` 等二进制文件用于运行 GPU 侧的调度器和 GMU 微控制器。

</details>

<details>
<summary><b>KGSL、MSM DRM 与 freedreno 的关系（常见困惑点）</b></summary>

- **KGSL**：Qualcomm 用于生产环境的私有驱动，Android 手机（Snapdragon）默认使用它；配闭源 Adreno UMD。
- **MSM DRM（`drivers/gpu/drm/msm`）**：上游 mainline 的驱动，属于 DRM/KMS/GEM 框架；开源 Mesa **freedreno** 驱动通过它工作。它也能驱动同样的 Adreno、DPU 硬件。
- 历史上 Mesa 的 freedreno 其实**同时有一套 KGSL 后端**（`fd_kgsl.c`、`kgsl_ringbuffer.c`），因此开源驱动也能跑在只提供 `/dev/kgsl-3d0` 的 Android 设备上；但上游方向始终以 MSM DRM 为主。
- 近年 Qualcomm 在 **Qualcomm Linux（Yocto/meta-qcom）** 上同时提供 KGSL 与上游 DRM 两条路径，并开源了 KGSL 源码（`qualcomm-linux/kgsl`，开发分支 `gfx-kernel.le.0.0`，GPL-2.0），以支持非 Android 的 Snapdragon 平台（如 Dragonwing、RB3 等）。

</details>

<details>
<summary><b>安全方面：为什么它出镜率很高</b></summary>

KGSL 是 Android 上最常被拿来做提权的攻击面之一：

- 它是**任何 App 都能打开**的字符设备（受 SELinux 策略限制，但历史上多次放宽），并且暴露了大量复杂 ioctl；这些 ioctl 需要处理用户态指针、尺寸和句柄，因此 UAF（use-after-free）、越界写和引用计数错误频繁出现。
- Qualcomm 的月度安全公告里长期有 “Use after free in KGSL”、“Integer overflow in KGSL” 之类的条目；不少在野 Android 0-click/提权链（包括 Google TAG、各家安全厂商披露的 Spyware 链）都用 KGSL 漏洞完成内核提权。
- 研究建议：打开 `/dev/kgsl-3d0` 时，重点审查 `GPU_COMMAND` 的 IB 校验、`gpuobj`/`memdesc` 的生命周期、`drawctxt` 与进程退出的竞态，以及 `snapshot` 路径。

</details>

---

## 怎么确认自己的设备是否使用 KGSL

```bash
adb shell ls -l /dev/kgsl-3d0                    # 存在即说明在用 KGSL
adb shell cat /sys/class/kgsl/kgsl-3d0/gpu_model # 例如 A690 / A730
adb shell cat /sys/class/kgsl/kgsl-3d0/devfreq/cur_freq
adb shell dmesg | grep -iE "kgsl|adreno"         # "kgsl kgsl-3d0: |adreno" 启动日志
adb shell ls /sys/kernel/debug/kgsl/proc/         # 各进程的 GPU 显存占用
```

如果只看到 `/dev/dri/card0`，且 `dmesg` 里是 `msm_dpu`、`msm_gem` 之类的日志，说明该设备走的是 **MSM DRM** 路径，而不是 KGSL。

---

**总结**：KGSL 就是“高通版的 Adreno 内核驱动”，是一个长期存在于 Android 内核树中、绕开 DRM 框架自行实现的 GPU 管理中间层；它理清了三大资源（内存、提交、电源），也是 Android 内核安全研究中最高频的目标之一，同时正在被上游 MSM DRM/freedreno 逐步替代（尤其在非 Android 的 Qualcomm Linux 场景）。
