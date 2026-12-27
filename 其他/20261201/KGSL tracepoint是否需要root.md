# KGSL tracepoint是否需要root

## 🧑‍💻 User

KGSL tracepoint必须root权限吗

---
## 😀 默认助手 (7)

## 结论

**严格来说，“tracepoint 本身”不需要 root；需要 root 的是从用户态“打开并读取”它的那个接口。** KGSL 的 tracepoint 是内核里用 `TRACE_EVENT()` 注册的静态事件（`kgsl_trace.h`，tracefs 里归在 `events/kgsl/` 组下），内核注册、记录时不会有任何权限检查。但从用户态启用它，必须写 `events/kgsl/*/enable` 文件，而这个文件默认是 `0644 root:root`，而且 Android 的 debugfs/tracefs 在 SELinux 里对 `untrusted_app` 和 `shell` 基本都是拒绝的。

**一句话：在量产（user）Android 上，抓 KGSL tracepoint 实际上必须 root。** 只有在 userdebug/eng 版本上，才能用 `adb root` 或系统自带的 `traced_probes` 避开手动提权，但本质仍是 root 权限。

## 权限模型拆解

| 动作 | 需要什么 | 说明 |
|---|---|---|
| 内核代码里 `TRACE_EVENT(kgsl_...)` 注册/触发 | 无 | 纯内核态，编译进去就有 |
| `echo 1 > /sys/kernel/tracing/events/kgsl/enable` | **root**（或对 tracefs 有写权限的域） | enable 是 root-owned 0644；tracefs 通常只有 root 挂载 |
| `cat trace` / `trace_pipe` | **root** | trace 文件同样 root 可读 |
| `perf record -e kgsl:*` | **root / CAP_PERFMON** | 还要 `perf_event_paranoid` 不拦 + 能读 tracefs 拿事件 ID |
| `atrace gfx`（含 kgsl 类事件） | 量产机**需 root**；userdebug 上 `adb root` 即可 | gfx 类别里确实包含 `kgsl`/`mdss`/`sde` 等 ftrace 事件 |
| Perfetto `linux.ftrace` 数据源抓 kgsl | **需 root**（user 版）；userdebug 上 `traced_probes` 已被 SELinux 授权 | App 侧无法直接抓 |
| 读 `/sys/class/kgsl/kgsl-3d0/gpuclk`、`gpu_busy_percentage`、`devfreq/cur_freq` | **可能免 root** | 这些是 0444 sysfs，若 SELinux 放行 shell 就能读；但这不是 tracepoint，采样率和上下文信息差很多 |

## root 之后的标准操作

```bash
adb shell su
# 确认 tracefs 挂着（没有就挂）
mount | grep -E 'tracefs|debugfs'
mount -t tracefs tracefs /sys/kernel/tracing 2>/dev/null

# 看这台机器到底编了哪些 kgsl 事件
ls /sys/kernel/tracing/events/kgsl/

# 开单个事件（例：功耗/频率档位）
cd /sys/kernel/tracing
echo 0 > tracing_on
echo 1 > events/kgsl/kgsl_pwrlevel/enable
echo 1 > tracing_on
cat trace_pipe
```

PC 侧更方便的做法是把 tracefs 内容拉下来用 `trace-cmd`/Perfetto UI 分析，但 `trace-cmd` 在 Android 上一般没有，需要自己交叉编译或用 Perfetto 的 `tracebox`。

## 常见的失败情况

- **`events/kgsl/` 目录不存在**：厂商内核裁剪掉了，或者走的是上游 `drm/msm` 路径（事件组叫 `msm`，见 `msm_trace.h`）。这种情况改权限没用，要换内核或自己编。
- **`su` 了还是 Permission denied**：SELinux。`dmesg | grep avc` 看拒绝记录；临时 `setenforce 0` 验证，长期要加 policy 规则（Magisk/KernelSU 的 su 域通常够用，普通 `adb shell` 不够）。
- **路径差异**：老内核是 `/sys/kernel/debug/tracing`，新 GKI 是 `/sys/kernel/tracing`。
- **开销**：`echo 1 > events/kgsl/enable` 全开会让 GPU 路径大量写 ring buffer，测帧率时自己把性能拖下去，尽量只开单个事件并限制 `buffer_size_kb`。

## 免 root 的替代路子

如果目标只是“看 GPU 忙不忙、跑什么频率、谁在占 GPU”：

- `adb shell dumpsys gfxinfo <pkg>` / `dumpsys SurfaceFlinger --latency`
- `adb shell cat /sys/class/kgsl/kgsl-3d0/gpu_busy_percentage`（能读就算赚到）
- Perfetto 里开 app 级 `ATRACE`（`TRACE_TAG_GRAPHICS`）+ `gfx` 类别里不需要 kernel 权限的部分，能拿到 RenderThread/GPU completion 的时间线，但拿不到 KGSL 内部的 pwrlevel/buslevel/irq 事件。

要 KGSL 内部事件（频率档位切换、buslevel、active_count、irq、mem 分配等），就得 root。

---
## 🧑‍💻 User

这种情况下到底怎么调试gpu timeout等驱动bug，否则光凭catalog无法分析到具体是那个dispatch出问题了

---
## 😀 默认助手 (7)

## 先纠正一个前提

这里有两个常见误解：

1. **tracepoint 并不是唯一手段，它提供的信息范围也比较窄。** KGSL 在 timeout 时自己会打印大量信息（`kgsl_check_timestamp` 路径、context/cmd batch 状态、完整 snapshot/devcoredump），这些是**自动生成**的，不需要你事先开任何开关。
2. **kernel 里根本没有“dispatch 语义”。** KGSL 只看到 `kgsl_cmdbatch`、IB 地址和 timestamp，它不知道 IB1 里的第 37 个 `CP_DRAW_INDX_OFFSET` 属于哪次 `glDrawElements`。所以“哪个 dispatch 出问题”这个问题**在 kernel 侧永远无解**，只能靠 UMD/App 侧把 IB 地址映射回 API 调用。tracepoint 帮不上这个忙，catalog 也帮不上。

字段能把“哪个 dispatch”对上的唯一办法，是**在提交侧留一条可对齐的日志**。下面讲怎么在没有 tracepoint（甚至没 root）的情况下做到。

## 第一步：先分清 timeout 是哪一类

这一步决定后面所有方向，而且**只靠 dmesg + snapshot 就能判**，不需要 root（`adb logcat -b kernel` 中，shell 用户可读；`adb bugreport` 里的 dmesg 更完整，因为 `dumpstate` 是 root 域的）：

| 现象 | 判据 | 性质 |
|---|---|---|
| GPU 真卡住 | snapshot 里 `CP_RB_RPTR == CP_RB_WPTR`（或 RPTR 停在你的 IB 上不动），`CP_IB1_BASE/IB2_BASE` 指向你的 buffer | 硬件执行出错：非法 PM4 packet、shader 死循环、OOB、纹理格式错、SMMU fault |
| retire/中断丢了 | `CP_RB_RPTR` 已越过你的 IB，但 timestamp 没 retired | 这是**驱动 bug**：IRQ 被吞、`kgsl_...` retire 路径、slumber/power-collapse 竞态、preemption 收尾丢失 |
| fence 泄漏 | 没有 fault，ring 在动，但某 context 的 `submitted` 一直在涨、`retired` 不动 | 同步原语 bug（dma-fence / kgsl_sync / `GL_EXTERNAL` fence） |

第二、三类才是“驱动 bug”，也最容易被误诊成 GPU hang。**RPTR vs WPTR 这一条就能先切掉一半的错误方向。**

## 第二步：定位到具体 dispatch 的办法

### (a) 从 snapshot 拿到卡住的 IB，再到 UMD 侧查这张 IB 是谁提交的

snapshot 里能拿到 `CP_IB1_BASE`/`CP_IB2_BASE`/`CP_RB_RPTR` 偏移，于是你知道“卡在 IB 基址 X 的偏移 Y”。然后：

- 在 UMD（`libgsl`/`libGLESv2_adreno`/`vulkan.adreno`）侧打开 IB 提交日志。不同版本环境变量名不一样，**直接查二进制**最可靠：

```bash
adb pull /vendor/lib64/libgsl.so .
strings libgsl.so | grep -iE 'GSL_LOG|ADRENO_LOG|KGSL_LOG|DEBUG_'
strings vulkan.adreno.so | grep -iE '_DEBUG|_LOG|DEBUG_'
```

Qualcomm UMD 常见的调试开关家族是 `ADRENO_LOGGING`/`GSL_LOG`/`RD_DEBUG` 之类，但具体名字随大版本变动，所以先用 `strings` 查。查出来后 `setprop`/`adb shell setenv` 打开，日志会带每次 submit 的 IB 地址。

- 没有 UMD 日志开关时，自己 hook：在 app/HAL 层包一层，每次 draw 后记录“IB 序号 + 时间戳”，或者干脆改 `libgsl` 的 submit 路径打 `__android_log_print`。**这不是 hack，这是唯一能做到逐 dispatch 的方法。**

### (b) 用同一时钟基准把 App 侧 marker 对齐 dmesg

关键点：Android 的 `atrace`/`trace_marker` 和 `printk` 都用 `CLOCK_MONOTONIC`，所以 **app 侧的时间戳可以直接和 kernel log 对齐**，不需要任何 kernel tracepoint。

具体做法：app 侧在内存里维护一个 draw 日志 ring（序号、drawcall 类型、pipeline、时间戳），检测到 `VK_ERROR_DEVICE_LOST` / `GL_CONTEXT_LOST` 后一次性打到 logcat。拿到 hang 的 kernel 时间戳 t0，取 ring 里 t0 之前最后 N 条——嫌疑 dispatch 就在里面。logcat 用 `-v monotonic` 拿 boot 时基：

```bash
adb logcat -v monotonic -b main -b kernel | ...
```

比逐 draw 打 logcat 轻得多，也不会自己被日志开销拖出假 hang。

### (c) 判定“是不是你的问题”：`GL_KHR_robustness` / `VK_EXT_device_fault`

Adreno UMD 支持 `glGetGraphicsResetStatusKHR()`，返回 `GL_GUILTY_CONTEXT_RESET_KHR` / `GL_INNOCENT_CONTEXT_RESET_KHR`。Vulkan 侧是 `VK_EXT_device_fault` + `VK_ERROR_DEVICE_LOST`。这能在**免 root** 的情况下直接告诉你“reset 是不是我这个 context 引起的”，先把多进程/多 context 场景排掉。

### (d) 二分重放

可复现场景下最朴素也最有效：

- 每次 draw 后 `glFinish()`/`vkQueueWaitIdle()`，粒度跑到单 draw；hang 之后最后一个完整 marker 就是嫌疑点（代价是性能变形，可能把竞态类 hang 吃掉，注意别用这招判“电源竞态”类问题）。
- 单 draw 重放 + 逐步缩小 state（去掉纹理、去掉某个 UBO、换成常量）。
- 上游 freedreno 路线：`FD_MESA_DEBUG=flush,sync,nobatch` + `cffdump --flush` 重放 han dump。

### (e) catalog 的正确用法

catalog 告诉你硬件执行了哪些 dispatch，但**没有提交上下文和时间**。它的定位价值只在于：和 snapshot 里的 IB 偏移交叉验证“卡住的 dispatch 在 catalog 里是第几个”，进而确认是 CP 前端问题还是某个引擎（HLSQ/SP/TP）卡住。要变成“哪个 API 调用”，必须走 (a)(b)。

## 第三步：驱动侧排查（自己有 root/自编 kernel 时）

调试驱动的人手上一定控制设备：`userdebug` + `adb root`，或 Magisk/KernelSU。**“没 root 调不了驱动 bug”是事实，但这不应该成为障碍**，因为现场（user 版）问题本来就是靠 `bugreport` 回收的，而 `dumpstate` 以 root 运行，dmesg + GPU coredump 都会进 bugreport。

自编内核时，我倾向用这些常驻手段代替 tracepoint：

- **`trace_printk` 常驻**：不需要 `enable`，永远写 ftrace ring，hang 后一次性读出来，比 tracepoint 省事（读仍需 root，但设备是你的）。
- **`devcoredump` 强制抓取**：不用等 hang，手动触发一份 snapshot 做基线对比。
- **电源/时钟侧排查**（很多 timeout 是 slumber 竞态）：`/sys/class/kgsl/kgsl-3d0/` 下的 `force_clk_on`、`force_bus_on`、`force_rail_on`、`force_no_nap`、`idle_timer`、`popp`、`bus_split`、`preempt_count`。全 force 上后 hang 消失 ⇒ 明确是 power-collapse / 时钟门控竞态，不是 dispatch 内容问题。这比读任何 tracepoint 都快。
- **debugfs 的 context 视图**：`/sys/kernel/debug/kgsl/proc/<pid>/ctx` 能看到每个 context 的 `queued/submitted/retired` timestamp，直接告诉你是哪个 context、差几个 batch。

```bash
adb root
mount -t debugfs none /sys/kernel/debug 2>/dev/null
cat /sys/kernel/debug/kgsl/proc/*/ctx
echo 1 > /sys/class/kgsl/kgsl-3d0/force_no_nap
echo 1 > /sys/class/kgsl/kgsl-3d0/force_clk_on
dmesg | grep -iE 'kgsl|adreno|smmu|fault|hang'
```

<details>
<summary>为什么 tracepoint 在 timeout 分析里其实排不到第一位（点开）</summary>

tracepoint（`kgsl_pwrlevel`、`kgsl_buslevel`、`kgsl_active_count`、`kgsl_irq` 等）主要价值是**时序与功耗/频率上下文**：hang 前是不是刚好降频、是不是刚 power collapse、IRQ 有没有在这个窗口空白。这些用 snapshot + `force_*` 开关 + 一轮排除法通常能更快得到答案。真正需要 tracepoint 的场景是：

- 竞态类问题（低概率、需要精确的 IIO 顺序）；
- 性能回归（帧率抖动的根因）；
- 证明“hang 前 X 毫秒没有 IRQ 进来”这类时序断言。

也就是说，tracepoint 是**验证假设**的工具，不是**定位 dispatch** 的工具。你的问题属于后者，方向从一开始就不该是 tracepoint。
</details>

## 结论

- **“哪个 dispatch”必须由提交侧回答**：UMD IB 日志 + 单一时钟基准的 per-draw marker + snapshot 里的 `CP_IB*_BASE`/`CP_RB_RPTR` 交叉对齐。这三样都不依赖 kernel tracepoint。
- **先分清 hang / retire 丢失 / fence 泄漏**，靠 `CP_RB_RPTR` vs `CP_RB_WPTR` 一条就能切，别一上来就找 dispatch。
- **免 root 能做的**：`bugreport`（含 dmesg + GPU coredump）、`logcat -b kernel`、KHR_robustness/device_fault 判 guilty、App 侧 draw ring 日志。
- **驱动侧 bug 就用 root 设备**，配合 `force_*`/`idle_timer`/`popp` 做排除法，`trace_printk` 常驻兜底。现场 user 版靠 bugreport 回收，别指望在 user 版上开 tracefs。
