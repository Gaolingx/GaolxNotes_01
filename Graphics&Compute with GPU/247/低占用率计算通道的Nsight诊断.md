# 低占用率计算通道的Nsight诊断

## 🧑‍💻 User

当一个computepass的整体sm warpoccupancy偏低的时候（无单元饱和），怎么判断到底是延迟受限（依赖链过长/barrier/mem limit导致的延迟/停顿没被隐藏），寄存器占用偏高导致无法隐藏latency，还是单纯的算法并行度不足，怎么用nsight shader profiler分析

---
## 😀 默认助手 (7)

# 结论先行：先分清“三类原因”，再用一个恒等式判定

在“无单元饱和”的前提下，即 SOL 的 Compute% 与 Memory% 都低、各个 pipe 的 `*_pct_of_peak` 都低，warp occupancy 低只有三种可能，而且它们会体现在同一个公式上：

$$\text{Issue Slots Busy} \approx \frac{W_{\text{per SMSP}}}{L_{\text{warp}}} = \frac{\text{Active Warps Per Scheduler}}{\text{Warp Cycles Per Issued Instruction}}$$

这三个量 Nsight Compute 在 `SchedulerStats` 里会直接给出，因此第一步不是看 occupancy 百分比，而是看这个比值：

| 现象 | 判定 |
|---|---|
| $W/L \approx 1$（Issue ≈ 100%） | 不是延迟受限，低 occupancy 无害，可以忽略这条线索 |
| $W/L \ll 1$，且 $W$ 已经到达寄存器或物理上限 | 延迟没有被隐藏，需要判断是“寄存器限制导致上限太低”还是“延迟本身太大” |
| $W/L \ll 1$，且 $W$ 远低于理论上限 | 网格、波次或负载均衡问题，属于并行度不足 |
| Eligible Warps ≈ 0 但 $W$ 很大 | 延迟极大，属于长依赖或访存，或者所有 warp 同时卡在 barrier |

核心判据是 **`smsp__warps_eligible.avg.per_cycle_active`**（Eligible Warps Per Scheduler）：

- **当 eligible ≈ 0**：所有 warp 都在 stall，说明确实处于延迟受限状态；接下来查看 stall 的构成。
- **当 eligible ≥ 1 但 issue < 1**：说明不是延迟问题，而是调度竞争，此时 `not_selected` 会很高，或者存在 `dispatch_stall`；在这种情况下，提高 occupancy 没有用。

---

# 一、诊断流程（按顺序做，不要跳步）

```
Step 0  确认基线：kernel 是否是热点？SOL 两个百分比是否都低？各 pipe 是否都低？
Step 1  LaunchStats + Occupancy：理论上限是多少？谁限制了它？achieved 与 theoretical 的差距？
Step 2  SchedulerStats：算 W/L，看 eligible。定量判定是否 latency-bound。
Step 3  WarpStateStats：stall 构成 → 对号入座（表 2）
Step 4  SourceCounters（PC sampling）：定位到具体源码行/SASS 指令
Step 5  改动用 A/B 实验验证假设（表 4）
```

<details>
<summary><b>Step 1 细节：把 occupancy 拆成“上限 + limiter + 差距”</b></summary>

需要看的四个数：

1. **Theoretical Occupancy**（`sm__maximum_warps_per_active_cycle_pct`）
2. **Achieved Occupancy**（`sm__warps_active.avg.pct_of_peak_sustained_active`）
3. **Limiter**：`launch__occupancy_limit_registers` / `_shared_mem` / `_warps` / `_blocks`（取最小值）
4. **Waves Per SM**（`launch__waves_per_multiprocessor`）

判定规则：

- **当 achieved ≈ theoretical，且 limiter = registers**：说明寄存器限制是真的，上限被压低了。
  估算：$\text{max warps}=\left\lfloor \frac{65536}{32\cdot \lceil r \rceil_{8}} \right\rfloor$，$r$ 为 `launch__registers_per_thread`（按 8 个寄存器粒度向上取整）。
  128 regs → 16 warps → 25%；192 → 10 warps；255 → 8 warps → 12.5%。
- **当 achieved < theoretical 且差距明显**：说明是尾效应、波次量化或负载不均，而不是资源限制。检查 `launch__grid_size` 与 SM 数量，以及 waves 是否为小数（tail）。
- **当 theoretical 本身就不高，但 limiter 是 blocks 或 shared_mem**：说明 block 太小或者 smem 用得太多；这与寄存器无关，但同样会限制延迟隐藏能力。
- **当 grid 本身太小**（total warps < SM 数 × 少数几个 warp）：这就是**结构性并行度不足**，怎么调 occupancy 都上不去。例如 1080p + 8×8 tile = 32 400 threads ≈ 1013 warps，在 132 SM 上就是 ~7.7 warps/SM ≈ 12%：
  $$\text{occ}_{\max}=\frac{\text{threads}}{32\times N_{\text{SM}}\times 64}$$
  这时正确的解法是让每个 thread 做更多独立工作（ILP），而不是增加线程。

</details>

<details>
<summary><b>Step 2 细节：$W/L$ 定量计算与"还差多少 warp"</b></summary>

- $W$ = `smsp__warps_active.avg.per_cycle_active`
- $L$ = `smsp__average_warp_latency_per_inst_issued.ratio`（Warp Cycles Per Issued Instruction）
- issue = `smsp__issue_active.avg.pct_of_peak_sustained_active`

如果要达到 100% issue，需要的 warp 数就是 $W_{\text{need}} = L$（每个 SMSP）。因此：

> **需要增加的 warp 数 = $L - W_{\text{current}}$**

这个数字直接告诉你：把 occupancy 翻倍够不够、寄存器要降到多少才够。如果 $L=20$、$W=4$，则需要 20 warps/SMSP = 80 warps/SM，这已经超过物理上限 64，说明**光靠提高 occupancy 无法补上，必须降低 $L$**，也就是减少依赖链长度、减少访存往返，或者使用 async/TMA 预取。这是一个非常实用的结论。

</details>

---

# 二、Stall 归因表（对应三个假设）

<details open>
<summary><b>表 2：Warp State Statistics 的 stall 原因 → 根因</b></summary>

指标名形如 `smsp__average_warps_issue_stalled_<reason>_per_issue_active.ratio`（旧版为 `smsp__warps_issue_stalled_<reason>_per_warp_active`）。这些值加起来约等于 $L$。

| Stall | 含义 | 指向 | 额外确认手段 | 有效修复 |
|---|---|---|---|---|
| `long_scoreboard` | 全局/常量内存返回依赖 | 访存延迟未隐藏 | `MemoryWorkloadAnalysis`：DRAM% 是否低（低=纯延迟）、L1 hit rate、sector 利用率 | 提高 occupancy、`cp.async`/TMA 预取、跨步访存合并、减少重算地址 |
| `short_scoreboard` | shared/local 访问依赖 | smem 延迟或 **寄存器 spill 到 local** | `sass_inst_executed_op_local_ld/st.sum` 是否非 0 → 有 spill | 降低寄存器压力消除 spill、smem 加 padding 避免 bank conflict、减少 smem 往返 |
| `wait` | **固定延迟依赖**（ALU/FMA/超越函数链） | **依赖链过长 / ILP 不足** | `inst_executed.avg.per_cycle_active` 低、`smsp__inst_executed_pipe_fma` 低但也没饱和 | 拆独立累加器、循环展开、用 `fmaf` 缩短链、重排数学、树形归约 |
| `barrier` | `__syncthreads()` / cluster barrier | 同步粒度或 block 数太少（1 block/SM 时 barrier 无法被隐藏） | `sm__ctas_active.avg` 是否为 1 | 增多 block/SM、双缓冲流水、warp specialization + `bar.sync`/`mbarrier`、cluster 内用 DSMEM 细化同步 |
| `membar` | `__threadfence` 等 | 内存序约束过强 | 检查 `memory` scope 是否用大了 | 缩小 scope（`.cta`/`.gpu`）、减少 fence 频次 |
| `mio_throttle` / `lg_throttle` / `tex_throttle` / `math_pipe_throttle` | 对应队列/pipe 满 | **本质是 backpressure，加 warp 无效** | 对应 `l1tex__throughput` / `smsp__inst_executed_pipe_*` 接近峰值 | 减少指令数、提高访存粒度、用更宽的 load（`float4`）、减少 smem 指令 |
| `dispatch_stall` | 调度单元/端口争用 | 特定指令组合或指令重放 | 看相邻 SASS | 换指令形式、缓解 register bank conflict |
| `no_instruction` | 取指等待 / i-cache miss | 代码过大、过度展开、冷启动 | 看 `smsp__inst_executed` 与代码尺寸 | 减少展开、缩小 kernel、把大循环拆开 |
| `drain` | kernel 退出前等内存写完 | 尾部写回 | 看 kernel 末尾 | 提前 store、减少尾部 write |
| `not_selected` | warp 已 ready 但没被选中 | **反证：occupancy 不缺** | 伴随 issue 高 | 无需处理；若 issue 不高要怀疑 warp 调度不均 |
| `imc_miss` | constant cache miss | 常量内存访问模式差 | — | 改 `__constant__` 布局或改 uniform 参数 |

</details>

**三个假设如何用表格判据区分：**

- **延迟受限（依赖链/barrier/mem 延迟没被隐藏）**
  特征：eligible ≈ 0、$W/L \ll 1$、主导 stall 是 `wait` / `long_scoreboard` / `barrier` 三者之一，且 **achieved ≠ 因寄存器而被压低**（theoretical 不低），或者即使 theoretical 低，$L - W > 0$ 也表示即使提高上限也补不满，需要缩短 $L$。
  细分：`wait` 表示算式依赖链；`short_scoreboard` 表示 smem 往返或 spill；`long_scoreboard` 表示访存往返；`barrier` 表示同步；`membar` 表示 fence。它们各自的修复方式完全不同，不要混为一谈。

- **寄存器占用偏高**
  特征：`launch__occupancy_limit_registers` 是唯一或主导 limiter、achieved ≈ theoretical、$r$ 大（≥ 128）、有时伴随 spill（`op_local_ld/st` 非 0）。此时即使把 stall 分析做对，你也拿不到更多 warp。
  关键判据：**“如果给更多 warp，$W/L$ 是否会提升？”** 在无的单元饱和前提下答案是会，所以寄存器就是真凶。可以直接验证：加 `__launch_bounds__(T, k)` 或 `-maxrregcount`，观察 occupancy 上升后 issue 是否上升。

- **算法并行度不足**
  两种层级，别混：
  1. **网格级**：总 warp 数不足以填满 SM（小 dispatch、`waves < 1`、尾波）→ achieved 远低于 theoretical，或理论最大值本身受 $N_{\text{SM}}$ 限制。
  2. **线程级 / ILP**：warp 够了但每个 warp 内没有独立指令可重叠 → `wait` 占主导，$L$ 大且 $W$ 已接近上限，$L - W > 64$ 时更是铁证。
  判据：**“即使 occupancy 到 100%（64 warps/SM），$W/L$ 能否 ≥ 1？”** 若 $L > 64$，答案是否 → 这是算法并行度（ILP）问题，不是 occupancy 问题。

---

# 三、Step 4：定位到具体代码行

```bash
# 全量（含 PC sampling 的 warp stall 归因）
ncu --set full -k regex:MyComputeKernel -c 1 -o my.ncu-rep ./app

# 只看关键 section，快得多
ncu --section LaunchStats --section Occupancy --section SchedulerStats \
    --section WarpStateStats --section SourceCounters \
    -k MyComputeKernel ./app

# GUI 里看 source 页（带 SASS 与 stall 采样）
ncu-ui my.ncu-rep
```

**SourceCounters 的用法要点：**

- 在 `ncu-ui` 的 **Source** 页选择 “Warp Stall Sampling”，可以直接在 SASS 行上看到 stall 分布，依赖链和 barrier 就会暴露在被标记的那几行。
- 结合 **“Memory Access” 视图**看该行访问的地址模式（是否 uncoalesced）。
- 用 `--print-source sass` 或 `--page source --print-source sass` 在 CLI 侧导出。
- **注意：** 部分环境（MIG、无采样权限、某些驱动）PC sampling 不可用；此时退化为“看 stall 总量 + 手读 SASS + A/B 实验”。

<details>
<summary><b>常用指标一条命令抓全</b></summary>

```bash
ncu --metrics \
 sm__warps_active.avg.pct_of_peak_sustained_active,\
 sm__maximum_warps_per_active_cycle_pct,\
 smsp__warps_active.avg.per_cycle_active,\
 smsp__warps_eligible.avg.per_cycle_active,\
 smsp__issue_active.avg.pct_of_peak_sustained_active,\
 smsp__average_warp_latency_per_inst_issued.ratio,\
 launch__registers_per_thread,\
 launch__occupancy_limit_registers,\
 launch__occupancy_limit_shared_mem,\
 launch__occupancy_limit_warps,\
 launch__occupancy_limit_blocks,\
 launch__waves_per_multiprocessor,\
 sm__ctas_active.avg.per_cycle_active,\
 gpu__time_duration.sum,\
 dram__throughput.avg.pct_of_peak_sustained_elapsed,\
 l1tex__throughput.avg.pct_of_peak_sustained_active \
 -k MyComputeKernel ./app
```

> 注：不同 ncu 版本、不同架构上个别指标名有差异，如果失败，用 `ncu --query-metrics | grep xxx` 查实际名字。

</details>

---

# 四、Step 5：A/B 实验（比读指标更能一锤定音）

<details open>
<summary><b>表 4：四个改动，四个结论</b></summary>

| 实验 | 做法 | 若变快 | 若没变 |
|---|---|---|---|
| **A. 压寄存器** | `__launch_bounds__(threads, blocksPerSM)` 或 `-maxrregcount=N`，让 occupancy 翻倍 | **寄存器受限确认**（前提：spill 没变严重） | 不是寄存器问题，回到延迟/并行度 |
| **B. 减依赖** | 拆独立累加器、手动展开 2/4、把 `a*b+c` 链改树形 | **依赖链/ILP 是瓶颈**（典型 `wait` 主导） | 看 C |
| **C. 加并行** | 把一趟循环拆成多个 block（split-K / 分 tile）、增大 grid | **网格级并行度不足** | 说明单 SM 内部已到顶，转去降 $L$ |
| **D. 去同步/去访存** | 编译期开关：去掉 `__syncthreads()`、把全局读换成常量 | 定位到 barrier 或内存子系统 | 说明 stall 出在别处（看 `dispatch_stall`/`no_instruction`） |

**顺序建议**：先做 A，因为如果 A 无效，就能迅速排除寄存器假设；再做 C，以排除网格并行度问题；最后 B 和 D 用来区分“链”和“访存”。

</details>

---

# 五、容易踩的坑

1. **低 occupancy 不等于有问题。** 如果 Issue Slots Busy 已经 > 80%，并且 `not_selected` 很高，说明 occupancy 偏低但完全健康，不要继续调整。
2. **`achieved < theoretical` 大多是尾效应。** 小 kernel、`waves = 3.4` 这种小数波次会让 achieved 掉下来，此时提高 occupancy 没有意义；应该改 dispatch 尺寸或做 wave 对齐。
3. **`mio_throttle`/`lg_throttle` 属于 backpressure，不属于延迟。** 增加 warp 只会更糟，要减少指令数或访存事务数。
4. **spill 是寄存器压力和访存延迟的交汇点。** 看到 `long_scoreboard` + `short_scoreboard` 同时高、`op_local_ld` 非 0，说明并不是“内存慢”，而是 ptxas 把变量扔到了 local；必须先压寄存器。用 `-Xptxas -v` 看 spill 字数。
5. **kernel replay 会扭曲时间类指标。** 用 `--replay-mode kernel`（默认）时，只看比例类指标；`gpu__time_duration` 用它自带的统计。
6. **Compute Pass 常有 cluster / 小 dispatch 的额外约束。** Hopper/Blackwell 的 thread block cluster 会限制可调度性，`sm__maximum_warps_per_active_cycle_pct` 会受 cluster 尺寸影响；如果用了 cluster，先确认 limiter 里是否出现了 cluster 相关的限制。
7. **Blackwell/Hopper 上“压寄存器”有新工具。** `setmaxnreg` + warp specialization 可以让不同 warpgroup 用不同寄存器预算；load 侧用 TMA（`cp.async.bulk`）能大幅减少地址计算寄存器与 in-flight 数据寄存器，常常比单纯降 regs 更划算。

---

# 六、一句话总结

> 先计算 $W/L$。如果 $W/L \approx 1$，就结束分析，这不是问题。如果不是，就看 `Eligible Warps`：它为 0 说明确实是延迟受限，再用 stall 分解判断是 `wait`（链）/ `long_scoreboard`（访存）/ `barrier`（同步）；它不为 0 说明是调度竞争，与 occupancy 无关。
> 然后看 limiter 和 $L - W$：如果 limiter 是寄存器，而且 $L - W \le 64$，那么压寄存器就有用；如果 $L - W > 64$，或者总 warp 数本身就填不满 SM，那么这就是算法并行度/ILP 问题，提高 occupancy 无法解决。


---
## 🧑‍💻 User

这个问题的关键是：**低 Warp Occupancy 是一个现象，不是瓶颈分类。** 你真正想判断的是，SM 上可供调度的 warps 不够，究竟是因为：

1. **Resource-limited occupancy**：寄存器、Shared Memory、线程块数量等资源限制了驻留 Warp 数量。
2. **Latency-limited execution**：虽然有一定数量的 Warp，但它们频繁因为依赖链、Memory、Barrier 等原因进入 Stall，调度器找不到 Ready Warp。
3. **Parallelism-limited execution**：整个 Dispatch 能提供的 CTA/Warp 总数就不够，SM 根本没有足够的工作可调度。
4. **Algorithmic underutilization**：有足够的 Warp，但指令分布、分支分歧、访问模式或任务粒度导致实际执行单元利用率很低。

这四种情况在 Nsight Shader Profiler 里可能表现出相似的低 Occupancy，但优化方向完全不同。
我建议不要直接从 Occupancy 开始诊断，而是建立一条：
**Dispatch Parallelism → CTA Residency → Warp Readiness → Scheduler Issue → Execution Unit Utilization**的分析链路。

从以下几点分析：
1. 先区分三个完全不同的 Occupancy（Theoretical Occupancy/Achieved / Active Occupancy/Eligible Warps）
2. Nsight Shader Profiler：我会重点看这几个地方
  A. Shaders / Pipelines：先确定资源上限（Warp/Reg/Smem/CTA Dim）
  B. Sample Summary：判断 Warp 为什么无法发射
重点关注下面这些 Stall Reason：

| Stall Reason       | 典型含义                              | 优先排查方向                   |
| ------------------ | --------------------------------- | ------------------------ |
| Long Scoreboard    | Global/Local/Texture Load 数据依赖未满足 | Memory Latency、访存局部性、依赖链 |
| Short Scoreboard   | Shared Memory、MIO、SFU 等依赖         | Shared Memory、MIO 指令     |
| Wait               | ALU/FMA 等固定延迟依赖                   | 指令级并行度 ILP、依赖链           |
| Barrier            | 等待同 CTA 的其他 Warp                  | GroupSync 前的工作量、负载不均     |
| Membar             | 等待 Memory Barrier                 | Barrier Scope、内存同步       |
| LG Throttle        | LSU 输入队列满                         | Local/Global Memory 指令压力 |
| MIO Throttle       | MIO 输入队列满                         | Shared/Local 等 MIO 操作    |
| TEX Throttle       | Texture 输入队列满                     | Texture Pipeline 压力      |
| Math Pipe Throttle | 数学执行管线输入队列满                       | ALU/FMA 等管线压力            |
| Not Selected       | Warp 已经 Eligible，但没有被调度           | 通常说明有足够的可调度 Warp         |
  C. Hot Spots / Source：找到真正的依赖源头（不要只看 Stall Reason 的总百分比，一定要下钻到 PC / Source。）
3. 如何区分你提到的三种主要原因
  - 情况 A：寄存器限制导致 Latency Hiding 不足
  - 情况 B：依赖链过长 / Memory / Barrier 延迟未隐藏
  - 情况 C：算法并行度不足（算法并行度不足不一定意味着 CTA 数量少。）
4. 一个很实用的方法：做 Occupancy × Throughput 四象限（定性诊断矩阵。这里的高低需要结合 GPU 型号、工作负载和执行单元指标判断，不是固定阈值。）
  - 高 Occupancy + 高 Throughput——健康 / 饱和：SM 有足够 Warp，且执行管线得到充分利用。继续提高 Occupancy 未必有价值。
  - 高 Occupancy + 低 Throughput——Latency-bound：Warp 虽然驻留，但大量不可发射。重点检查 Scoreboard、Barrier、Memory。
  - 低 Occupancy + 高 Throughput——少量 Warp 已够用：现有 Warp 已经能够充分利用执行管线，不应该为了 Occupancy 而增加资源竞争。
  - 低 Occupancy + 低 Throughput——需要进一步分类：可能是资源限制、算法并行度不足、Latency Hiding 不足，也可能是多个问题叠加。
5. 我会做的几个对照实验
单看 Profiler 很容易陷入相关性判断。我更推荐通过控制变量验证根因。

| 实验                 | 改动                         | 如果性能提升，说明什么                       |
| ------------------ | -------------------------- | --------------------------------- |
| 降低寄存器压力            | 减少临时变量、缩短 Live Range       | 原本可能是 Residency 限制                |
| 限制寄存器数量            | 编译时调整 register cap         | 可以验证更多 Residency 是否有收益，但要监测 Spill |
| 增加 CTA 数量          | 减小 Tile，增加 Grid            | 原本可能是并行度不足                        |
| 增加 ILP             | 多组独立 Load / Compute 交错     | 原本可能是依赖链暴露延迟                      |
| 减少 Barrier         | 减少同步或缩小同步范围                | 原本可能是同步延迟                         |
| 增加 Pipeline Stages | Double Buffer / Async Copy | 原本可能是访存与计算没有充分重叠                  |

其中我特别推荐两个实验。
  - 实验一：降低寄存器压力，观察 Occupancy 和 Throughput 是否同时改善。
  - 实验二：保持 Occupancy 不变，增加 ILP。
6. 一个容易漏掉的细节：区分 Memory Latency 和 Memory Throughput
7. 我建议你实际使用的 Nsight 分析流程
  - Compute Pass 诊断流程
    - 1. GPU Trace：检查 Dispatch 级别
    - 2. Shader Profiler：检查理论资源上限
    - 3. Sample Summary：检查动态执行状态
    - 4. Hot Spots：追踪具体指令
    - 5. 对照实验：验证根因

另外有一个工具分工建议：

- **Nsight Graphics Shader Profiler**：适合你现在这种 DX12 / Vulkan Compute Pass 的逐 Shader、逐 PC Stall 分析。
- **Nsight Compute**：适合进一步研究 CUDA Kernel 的硬件计数器、Memory Workload、Scheduler Statistics、Occupancy 和 SASS 指令级行为。

两者的 Stall 名称和统计口径有相似之处，但不要直接把所有指标当作完全等价。

官方资料：

- [Nsight Graphics — Shader Profiler](https://docs.nvidia.com/nsight-graphics/UserGuide/shader-profiler.html?utm_source=chatgpt.com)
- [Nsight Graphics — GPU Trace System Architecture](https://docs.nvidia.com/nsight-graphics/UserGuide/gpu-trace-system-architecture.html?utm_source=chatgpt.com)
- [Nsight Compute — Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/?utm_source=chatgpt.com)
- [Nsight Compute — Compute Triage Guide](https://docs.nvidia.com/nsight-compute/ComputeTriage/?utm_source=chatgpt.com)

**最后强调一个我认为特别重要的判断原则：**
你最终优化的目标不是 Maximize Occupancy，而是 Maximize Useful Issue Rate。

可以把一个 SM 的执行状态抽象为：
\\[ \text{Useful Issue Rate} = \frac{\text{实际发射的有效指令}} {\text{理论可发射指令槽位}} \\]

当然实际硬件有多个 Scheduler 和不同执行管线，这只是概念上的抽象。

对于低 Occupancy 的 Compute Pass，我会优先问三个问题：
1. **Why can't more warps reside?** —— 资源和 Residency 问题。
2. **Why aren't resident warps eligible?** —— 延迟、依赖和同步问题。
3. **Why isn't there more work to schedule?** —— Grid Parallelism 问题。

这三个问题分别对应完全不同的优化空间。

尤其是我们在分析 Deferred Lighting、SSGI 或其他复杂 Compute Shader 时，第三种情况很容易被误判成寄存器压力：实际上可能是 Tile 粒度过大、有效任务数不足，或者工作负载分布不均，而不是 Shader 本身需要更多 Occupancy。

---
## 😀 默认助手 (7)

你这套框架的方向是对的，而且比“先看 occupancy 百分比”高一个层次。但有一个结构性问题值得指出：**你的四分类并不是对同一根轴（occupancy）做的切分**——1 是 residency 供给、3 是 dispatch 供给、2 是 readiness、4 是指令转化效率。因此，如果只在 occupancy 数值上把它们并列比较，就永远分不开，因为它们描述的是漏斗上四个不同的环节。

而你自己提出的那条链（Dispatch Parallelism → CTA Residency → Warp Readiness → Scheduler Issue → Execution Unit Utilization）**恰好就是正确的切分**。但它目前还是定性的。真正的下一步是把它**量化成每一级的 yield，并找出第一处明显下降的环节**——这一条我认为是你框架里最有价值、也最缺的一环。

---

# 一、把链变成漏斗：每一级一个比值，找“第一处塌陷”

$$\text{Utilization}=\prod_{i=1}^{5} Y_i$$

| 级 | 问题 | Yield 定义 | 分子指标（NC / NG） | 分母 / 上限 | 塌陷时的含义 |
|---|---|---|---|---|---|
| $Y_1$ Dispatch | 有足够工作吗 | $\min(1,\ \text{waves})$ | total CTAs, `launch__waves_per_multiprocessor` | SM 数 × 驻留 CTA/SM | **并行度不足（网格级）** |
| $Y_2$ Residency | 能驻留更多 warp 吗 | achieved / theoretical | `sm__warps_active...pct` | `sm__maximum_warps_per_active_cycle_pct` + limiter | **Residency 受限** 或尾效应 |
| $Y_3$ Readiness | 驻留的 warp 可发射吗 | eligible / active | `smsp__warps_eligible.avg.per_cycle_active` | `smsp__warps_active.avg.per_cycle_active` | **延迟未隐藏** 或结构性同步 |
| $Y_4$ Issue | 可发射就真的发射了吗 | issue / min(1, eligible) | `smsp__issue_active.avg.pct` | $\min(1,\text{eligible})$ | 通常 ≈1；$<1$ 说明 `dispatch_stall` / 仲裁 |
| $Y_5$ Utilization | 发射的是有用功吗 | see §3 | pipe 分布、threads/inst | 峰值 | **指令开销 / 分歧 / 任务粒度** |

**“第一处塌陷”原则**：只在第一个 $Y_i \ll 1$ 的级上做优化，后面各级的分析在当前条件下没有意义。这是你框架缺的那条纪律：

> 如果 $Y_1=0.3$（grid 太小），那么 `Sample Summary` 里 `Long Scoreboard` 占 40% 就**不构成证据**——你看到的只是“一个本来该由 3 个 CTA 填满的 SM 里那 1 个 CTA 的行为”。这一条正是你说的“Deferred/SSGI 把第三种情况误判成寄存器压力”的根本原因。

补充一个实用的 $Y_2$ 分解，绕过“achieved < theoretical 到底怪谁”的模糊：

$$Y_2 = \underbrace{\frac{\text{achieved}}{\text{theoretical}}}_{\text{尾效应/量化}} \times \underbrace{\frac{\text{theoretical}}{\text{peak}}}_{\text{资源上限}}$$

左边那一项小，说明该查 waves 小数、CTA 负载不均、dispatch 尾部；右边那一项小，说明该查 limiter。

---

# 二、三个必须纠正的指标口径问题

<details open>
<summary><b>1. Stall 百分比是 per-issue-active 归一化的——它不能直接回答“是否可隐藏”</b></summary>

`smsp__average_warps_issue_stalled_<x>_per_issue_active` 的分母是“已发射的指令”，所以它的单位是 **每发射一条指令平均停滞多少周期**，全部加起来正好等于 $L$（Warp Cycles Per Issued Instruction）。

这意味着：

- 一个**发射很少**的 kernel，所有 stall 百分比都会看起来很高——因为分母小。40% 的 Long Scoreboard 在 $L=4$ 时是微不足道的，在 $L=60$ 时才是灾难。
- **必须把 stall 构成还原成绝对量**：$L = \sum \text{stalls}$，然后执行你框架里没写的那一步判断：

$$W_{\text{per SMSP}} \ge L \quad ?$$

只有这一条才是“延迟是否被隐藏”的判据。$L=20$、$W=4$ 时：即使 occupancy 翻倍到 8 也不够，**需要 20 个 warp/SMSP = 80/SM > 物理上限 64**，结论直接跳到“必须缩短依赖链”，而不是“压寄存器”。

- 反过来，`Long Scoreboard` 占比高 ≠ 访存是瓶颈。它只说明“这条指令等得久”，可能是 MLP 太低（每次只发一个 load），也可能只是这条指令本身在关键路径上。要看**绝对停滞周期 × 该行 PC 的采样数**。
</details>

<details>
<summary><b>2. 你的 stall 表漏了三项，而且有两项是“伪 stall”</b></summary>

**漏掉的：**

| Stall | 含义 | 为什么重要 |
|---|---|---|
| `No Instruction` | 取指等待 / i-cache miss | 复杂 compute shader 过度展开、大循环体、多 pass 导致 i-cache 抖动。表现为“低 occupancy + 低吞吐 + 却没明显依赖”，极易误判。修法是把循环收窄、减少 unroll、合并相似分支。 |
| `Dispatch Stall` | 指令派发端口/寄存器 bank 争用 | SASS 层面的 register bank conflict，编译器可修（重排操作数、改用 `IADD3`/LOP3 合并）。这是唯一能靠“改编译选项”直接吃到的收益。 |
| `Drain` | kernel 结束前等 store 写完 | 尾部。大量写回 + 短 kernel 时占比会误导性地高。 |

**“伪 stall”：**

- `MIO Throttle` / `LG Throttle` / `TEX Throttle` / `Math Pipe Throttle` —— 这些是**队列满的 backpressure**，不是延迟。加 warp 只会更糟。它们出现时说明存在一个局部吞吐瓶颈，和你“无单元饱和”的前提看似矛盾，实际上是因为这些队列的饱和点**远早于** pipe 峰值利用率（典型：shared memory 指令数过多、load 粒度太细）。修法是减指令、加宽访问（`float4`/`uint4`/`ldmatrix`），而不是提高 occupancy。
- `Not Selected` —— 这是**健康信号**：有 eligible warp 存在。但它有个陷阱：`Not Selected` 高 + `issue` 也高 = 健康；`Not Selected` 高 + `issue` 低 = 说明仲裁有问题或者你读错了级（多半是采样稀疏导致的统计噪声）。

**注意 `Wait` 的覆盖面比你写的更宽**：它不只表示 FMA/ALU 依赖链，还包括**立即数/常量、reuse cache miss、以及被 predicated-off 但仍占位的指令**。所以 `Wait` 高时，先看 `Threads Per Instruction` 和 predicated 指令比例，再去看依赖链。
</details>

<details>
<summary><b>3. “低 Occupancy + 高 Throughput”这个象限需要限定词</b></summary>

“高 Throughput”必须指明**是哪条 pipe 的 throughput**。这个象限真正成立的条件是：

$$\text{瓶颈 pipe 的利用率} \approx \text{峰值} \quad \text{且} \quad \text{该 pipe 是设计意图上的瓶颈}$$

否则会出现一种极具欺骗性的情况：一个 deferred lighting pass，DRAM 利用率 85%、FMA 利用率 15%、occupancy 20% —— 看起来是“少量 warp 已够用”，但如果这个 pass 的设计意图是 L2 命中率高的 tile 内光照，那 85% DRAM 说明你把 tile 数据反复从显存拉了，occupancy 低只是结果之一。**必须把“高吞吐”绑定到“预期的瓶颈”上判断。**
</details>

---

# 三、Your “Useful Issue Rate” 需要做三元分解

你写的

$$\text{Useful Issue Rate}=\frac{\text{实际发射的有效指令}}{\text{理论可发射槽位}}$$

把“有效”藏在分子里了，导致它无法定位问题。拆开之后，它同时覆盖了你的第 4 类（algorithmic underutilization）：

$$\text{Useful}=\underbrace{\frac{\text{issued}}{\text{slots}}}_{Y_3\cdot Y_4\ \text{：延迟/驻留}}\times\underbrace{\frac{\text{useful inst}}{\text{issued}}}_{\text{指令开销}}\times\underbrace{\frac{\text{active threads}}{32}}_{\text{分歧}}$$

- **中间项**：这是 compute shader 最常见也最被忽视的一项。复杂 pass（tile 光照、SSGI、后处理）里地址计算、循环控制、边界判断、冗余重算可以占到 30–50% 的指令。此时 `issue` 可能高达 90%、occupancy 也不错、所有单元也没“饱和”，但有效算力只有一半。**判据：看 `smsp__inst_executed_pipe_*` 的分布比例 + SASS 里 `IMAD/IADD/LOP3/SHF` 与 `FFMA/FADD` 的比例。** 优化手段是把地址计算提到循环外、用 `ldg` 的 base+offset、把常量折叠、避免 per-sample 重算 tile 索引。
- **右边项**：`smsp__thread_inst_executed_per_inst_executed.ratio`（平均每指令活跃线程数）< 32 即存在分歧。Nsight Graphics 里对应 `Threads Per Instruction` / `Warp Execution Efficiency`。**SSGI 的变长 ray march、deferred 的变长 light loop 是重灾区**，而且它会让 `Wait` 和 `Barrier` 看起来很高（因为分歧分支里少数线程在跑，其他在等），从而被误判成“依赖链”或“同步开销”。

---

# 四、你的第 3 类（并行度不足）缺一个直接测量：并行度扫描

Profiler 只能告诉你“当前 occupancy 低”，无法证明“更多并行能否被消费”。这个只能靠**缩放实验**测出来，也正好是你“对照实验”里最该加的一个：

**固定总工作量，只改并行度**（grid/CTA 数，每线程工作量按比例反向调整），画 $\text{time}(N)$：

- 时间随 $N$ 下降直到平台期 → **平台的 $N$ 就是有效并行度**。若平台远低于 $N_{\text{SM}}\times$ 64，就是算法并行度不足，且你能直接读出“离理想还差多少倍”。
- 时间不降反升 → 你已经在 $Y_1$ 之外，增益被别的东西吃掉了（cache 复用变差、atomic 争用）。
- 折线出现阶梯 → waves 量化，问题在 dispatch 粒度而非算法。

再配一个“单 CTA 基准”：grid = 1 CTA 时的耗时 ≈ **单条关键路径延迟**；乘以 CTA 数除以总时间的比值就是并行加速比。“关键路径时间 / 实际时间”这个数比任何 stall 百分比都更能说明“延迟暴露了多少”。

对 SSGI/Deferred 这类 pass，这个实验还顺便回答了“Tile 粒度是否合理”：如果 1080p 用 64×64 tile 是 510 CTAs（≈4 waves on 132 SM），改 32×32 → 2040 CTAs（≈15 waves），吞吐若升 30%，那就不是寄存器问题，而是你怀疑的 tile 粒度问题。

---

# 五、Nsight Graphics 的面板映射与两个采样陷阱

<details open>
<summary><b>面板 → 漏斗级的对应</b></summary>

| 漏斗级 | Nsight Graphics 位置 | 关键项 |
|---|---|---|
| $Y_1$ | GPU Trace → Dispatch/Draw 行、SM 时间轴 | 每个 dispatch 的 CTA 数、时长、**dispatch 之间的间隙**、SM 空闲 |
| $Y_2$ | Shader Profiler → Shaders / Pipelines | Registers/Thread、Static+Dynamic SMEM、CTA dims、Theoretical vs Achieved Warp Occupancy、Block Limit |
| $Y_3$ | Shader Profiler → Sample Summary | Stall Reason 饼图 + **Warp Cycles Per Issued Instruction** + Eligible/Active warps |
| $Y_4$ | Sample Summary / GPU Trace | `Not Selected`、`Dispatch Stall`；GPU Trace 的 SM Issue Active |
| $Y_5$ | Hot Spots / Source；GPU Trace 的 pipe 利用率 | 逐 PC 采样、`Threads Per Instruction`、FMA/ALU/LSU/XU/TEX 分布 |

</details>

**陷阱 1：采样稀疏。** Shader Profiler 的 stall 分布来自 SASS PC 采样。一个 40 µs 的 compute pass 在 132 SM × 64 warp 里采到的样本量有限，`Hot Spots` 里某些行的“50% stall”可能只有个位数样本。**判定前先看每行的 sample count**；样本不足时拉长 pass（临时放大分辨率/循环次数）或增加 repetitions 再采，否则你分析的只是噪声。

**陷阱 2：平均 occupancy 掩盖时间结构。** 一个 pass 的真实行为常常是“爬坡 → 稳态 → 尾部排空”。**平均值低，可能是尾部占比大**（典型：变长任务、work-stealing 不均、最后几个 CTA 拖尾）。这种情况改寄存器毫无意义，要改的是任务划分/持久化线程/Work Graph。**必须看 GPU Trace 里 SM Warp Occupancy 的时间序列，而不是 Sample Summary 的单一数字。**

---

# 六、一个你框架里没覆盖、但现场最常见的干扰源：这不是 Shader 的问题

“compute pass 的 occupancy 偏低”有相当比例根本不是 shader 本身的问题，而是**上下文**问题。这四种在 GPU Trace 里一眼可见，在 Shader Profiler 里完全不可见：

1. **Async compute 并发**：pass 与 graphics 同时跑，SM 被两边分走。occupancy 天然打折。**先看时间轴上有没有重叠**，再谈优化。
2. **Dispatch 间 UAV barrier / 资源状态转换**：一连串小 dispatch 被 barrier 串行化，每个 dispatch 都填不满 SM，且两两之间有空隙。合并 dispatch 或改用 indirect/多 pass 融合的收益远大于调 occupancy。
3. **Pass 间 cache 失效**：上一个 pass 写的 RT/UAV 在下一个 pass 里被逐出 L2，表现为 `Long Scoreboard` 高——但你无法通过 occupancy 解决，要靠 pass 重排、压缩中间格式、tile 级局部化。
4. **过小的 dispatch**：低分辨率、小区域更新（比如只更新脏 tile 的 SSGI）。此时**并行度不足是设计使然**，正确解法是“少而大的 CTA + 每线程多任务”或直接 GPU Work Graph，而不是降寄存器。

---

# 七、对你两个推荐实验的补强（避免混淆变量）

| 实验 | 你的设计 | 需要加的约束 |
|---|---|---|
| 实验一：降寄存器压力 | 减少临时变量、缩短 live range | 必须**同时报告 spill**（`op_local_ld/st`、`-Xptxas -v`）。压到 spill 出现，occupancy 升了但吞吐降，会让你得出反转的错误结论。另外必须确认 **achieved occupancy 真的上升了**——若被 CTA 数或 SMEM 卡住，你只是验证了“limiter 不是寄存器”。 |
| 实验二：保持 occupancy 增 ILP | 多组独立 load/compute 交错 | 这条最难做干净：**ILP 天然吃寄存器**，加展开会掉 occupancy，两个变量同时动。做法：用 `__launch_bounds__` / `setmaxnreg`（Hopper+）或手动 `-maxrregcount` 把 occupancy **锁死**，再看吞吐。若锁不住，就退一步只考察“$L$ 是否下降”（`Warp Cycles Per Issued Instruction`），$L$ 降而 issue 不升，说明瓶颈已经从延迟转到别的级——这本身就是有效结论。 |

再加两个你表里没有、性价比很高的：

- **指令瘦身实验**：把 per-thread 的地址/循环/边界计算提到循环外或改用 uniform/`__shfl` 广播，指令数降 20–30% 而算法不变。若吞吐随之升 → 你的问题是 $Y_5$ 的指令开销，不是 occupancy。
- **分歧消解实验**：把变长循环改成“按 warp 内最大值迭代 + predication”或反之，观察 `Threads Per Instruction` 与吞吐。这一对实验能干净地区分“依赖链导致的 Wait”和“分歧导致的 Wait”。

---

# 八、一页诊断卡

```text
[0] GPU Trace 时间轴：有无 async 并发 / dispatch 间隙 / 尾部排空？→ 先修上下文
[1] Y1：CTA 数 ≥ 4~8 × SM 数？waves 是整数吗？          → 否 = 并行度不足（网格级）
[2] Y2：achieved/theoretical 差距大？                        → 尾效应/量化/不均
        theoretical/peak 小？ limiter 是谁？                  → Residency 受限（寄存器/SMEM/CTA）
[3] Y3：eligible ≈ 0？                                       → 是延迟受限
        L = Warp Cycles/Issued Inst = ?  W = Active Warps/SMSP = ?
        L > W ? 且 L > 64 ?                                  → 靠 occupancy 补不上，必须缩短依赖
        stall 主导项：Wait / Long SB / Short SB / Barrier ?    → 分别对应 ILP / 访存 / SMEM或Spill / 同步
[4] Y4：Not Selected 高但 issue 低？                         → 仲裁/统计噪声，回到 [3]
[5] Y5：FFMA 占指令比？Threads/Instruction < 32？             → 指令开销 / 分歧
[6] 缩放实验（固定工作量改并行度）→ 读出有效并行度，验证 [1] 的结论
```

**最后回应你的判断原则**：优化目标确实不是 Maximize Occupancy，而是 Maximize Useful Issue Rate。但这句话要真能用，必须把它拆成上面三项的乘积——否则“低 occupancy 但健康”和“低 occupancy 且病态”在你手里仍然是同一个数字。而你三个问题的顺序也建议调整：**先问 “is there enough work”（$Y_1$），再问 “can more warps reside”（$Y_2$），最后才问 “why aren't they eligible”（$Y_3$）**——因为后两者在任何非满波次的 dispatch 上都会被第一个问题污染，而这恰好是 Deferred/SSGI 这类 pass 的常态。
