# 低VGPR下warp specialization负收益

## 🧑‍💻 User

我们compute的做法是，直接开4个wave写inline asm，力争写出nv warp specialization的结果
vgpr如果很小 会不会有负收益
因为 warp specialization应该很占vgpr啊
比如nanite的persistent culling，就是一种multi producer-multi consumer的warp specialization（你就说是不是compute shader的warp specialization）

主要AI比较规则
不用编译器的，直接手搓asm 搓出warp specialization 的效果，不是说有一套框架，没有框架，手搓
图形太发散了，所以很占vgpr
ai只有加载和计算两种情况

---
## 😀 默认助手 (7)

## 先说结论

**会负收益，而且低 VGPR 恰好就是最容易亏的区间。**

一句话判据：

$$ 净收益 \approx \underbrace{(\text{被 stall 吃掉的周期} \times \text{可回收比例})}_{\text{收益项}} - \underbrace{(\text{割让的 issue slot} + \text{同步/队列开销} + \text{丢失的 ILP})}_{\text{成本项}} $$

低 VGPR ⇒ 高 occupancy ⇒ TLP 已经把你的 memory stall 填得差不多了 ⇒ **收益项趋近 0**，而成本项恒为正。这时候做 warp specialization 就是在稳定地亏。

---

## 1. 你的直觉需要修正：WS 并不“很占 VGPR”

这点很关键，因为它直接决定你在低 VGPR 场景的判断。

- **WS 占的是 warp 槽位、issue slot、同步结构和 SMEM 队列，不是 VGPR。**
- 典型 WS 的寄存器画像是**高度不对称**的：producer 只发 descriptor / 地址 / 索引，consumer 才是寄存器消耗方。x86 世界里没有哪个 AI kernel 是“producer 也吃 100 个寄存器”的。
- 所以 WS 的寄存器收益是**把 producer 的额度抢过来给 consumer**——nv 在 sm_90 上给了 `setmaxnreg.dec/inc`（producer 压到 24，consumer 拉到 232/240），整张卡 64K regs/SM 的预算重新切蛋糕。这才是 WS 在寄存器维度的真实语义：**它是省寄存器的，不是费寄存器的**，前提是你在切蛋糕。

于是有两种情况必须分开：

| 情况 | 寄存器维度 | 净效果 |
|---|---|---|
| 有动态重分配（NV `setmaxnreg`） | 红利存在，producer 让出的额度给 consumer，occupancy 可能**上升** | WS 有正收益空间 |
| 无动态重分配（AMD 全系；NV 上不用 `setmaxnreg`） | 每 warp 分配额取两条 path 的 **max**，且 warp 数变多 ⇒ **总 VGPR 需求上升、occupancy 下降** | WS 大概率**净亏 occupancy** |

注意 VGPR 是 GCN/RDNA 术语（nv 文档只说 register）。如果你们真在 AMD 上“手搓出 nv 那套结果”，那第二条就是硬墙：**RDNA/CDNA 没有 `setmaxnreg`，分配在 dispatch 时按 wave 固定**，你只能拿到流水线收益，拿不到寄存器红利，还要额外付 wave 槽位。低 VGPR 时本来就在 max waves，多开 producer wave 就是直接从 compute 的 wave 数里扣。

不过在 AMD 上有个反向利好：**地址、descriptor、循环变量都在 SGPR/标量单元**，一个纯 load 的 wave 几乎不碰 VGPR。所以“producer 很贵”这个担心在两种架构上都不成立——贵的是**wave 槽位**，不是 VGPR。

---

## 2. 什么时候才该做 WS

| 信号 | 该做 | 不该做 |
|---|---|---|
| Nsight stall reason | Long Scoreboard / Barrier 为主，且 occupancy 已被寄存器卡死（$R \ge 96$，warps/SM $\le 21$） | Not Selected / MIO Throttle / 已在 max warps（$R \le 40$） |
| 瓶颈性质 | latency-bound，且 compiler 因寄存器压力**不敢**深 prefetch | issue/ALU throughput-bound，或 register 富裕到 compiler 已自动 software pipeline |
| 两阶段资源需求 | 不对称（producer 少寄存器少 ALU，consumer 多吃） | 对称（AI 两个阶段都吃 issue slot） |
| 单次 handoff 工作量 | 足够大，能摊掉 mbarrier/bar.sync 的固定开销 | 每个 tile 只有几十 cycle，同步开销吃掉全部收益 |
| 你的 4 waves | 4 wave 深度意味着不是 persistent 1-CTA/SM 场景，producer 必须按 **subpartition 均分**（每 4 warp 里 1 个），否则某条 scheduler 直接少 25% 算力 | 只留一个 producer warp，那条 subpartition 长期空转 |

最后一行是你们这套方案最现实的坑：warp $\to$ subpartition 基本是 $w \bmod 4$ 的 round-robin，硬映射。要么每 4 个 warp 里刚好 1 个 producer，要么让角色**按 k 迭代轮转**（每个 warp 轮流当 producer），把长期不均衡摊平。

---

## 3. “AI 只有 load 和 compute 两种状态”—— 这个映射是陷阱

这个二分看起来很自然地对应 producer/consumer，但它是**老 GPU 的世界观**。

现在的“load”已经不是 warp 干的活了：nv 的 TMA / `cp.async.bulk` 是独立 DMA 引擎，WGMMA 可以直接从 SMEM 取操作数，AMD 有 `global_load_lds`。**你用一个 warp 去搬数据，等于用最贵的资源（issue slot + wave 槽位 + VGPR）去替代一个本来近乎免费的专用通路。** 一个 4-dword descriptor 下去，几百 cycle 的搬运全在后台跑。

真正值得 WS 的“两个状态”不是 load vs compute，而是**两个都吃 issue slot 的计算阶段**。这才是 FA3 为什么要 ping-pong：softmax 的 `exp2` 走 SFU，MMA 走 Tensor Core，两者抢同一套 issue 带宽，用 WS 把它们放进不同 warp 才能真重叠。纯 GEMM 的 WS 收益几乎全部来自 pipeline depth，而 pipeline depth 你用**手搓 prefetch + 双缓冲**就能拿到，不需要分裂 warp。

对你们的场景：

> 如果某个 AI kernel 的低 VGPR 是因为它本质上是“LT/FFMA 交替的小循环”，那它缺的是 prefetch 距离和 unroll，不是 warp specialization。手搓 asm 在这方面反而比 WS 更强——你可以精确控制 `LDGSTS` 的 in-flight 数量和 `DEPBAR`/scoreboard，而不用付同步和 wave 槽位的代价。**手搓软件流水 ≠ warp specialization，低 VGPR 时前者严格优于后者。**

---

<details>
<summary><b>4. Nanite persistent culling 到底算不算 compute shader 的 warp specialization</b></summary>

直答：**按经典定义不算；按宽松定义算。** 它拿到的是 WS 的**大部分好处**，但机制不同。

- 它实际是：persistent thread（CTA 自循环，global counter 上 `InterlockedAdd` 抢活）+ **MPMC 软件工作队列** + **wave 内 lane 特化**（lane0 做 atomic 再 broadcast，`WaveActiveBallot` + `WavePrefixSum` 做 multi_compact 压紧任务）。
- 这里 specialization 发生在**lane 维度**和**时间维度**，不是**warp 维度的静态空间分工**。每个 warp 在任一时刻都在做同一件事：拉活、算、出结果。
- 经典 WS（Hopper 那套）的定义是：**不同 warp 在同一时刻处于流水线的不同阶段，角色长期固定，通过 mbarrier + SMEM 环形缓冲通信**。Nanite 没有这个静态角色划分。

所以你的表述“multi-producer-multi-consumer 的 warp specialization”如果指的是**MPMC 队列 + 生产者消费者解耦**，没错，那确实是它的结构；但如果指的是**静态 warp 角色划分**，那它是**用 persistent + work-stealing 达到 WS 等效效果**的另一种解法，而且对图形这种发散负载更合适——因为它天然做负载均衡，静态 WS 在发散负载上必然出现 producer/consumer 速率失配，而 Nanite 那套靠 work-stealing 自动吸收。

顺带一句：图形“太发散所以很占 VGPR”这个因果要小心。发散占的**主要是 SGPR/掩码/predicate 和路径复制**，VGPR 高是因为 per-thread 状态多（BVH node、transform、attribute）。这两件事在 WS 设计上是分开算的。

</details>

<details>
<summary><b>5. 手搓 asm 做 WS 的实操坑（不带框架的代价清单）</b></summary>

没有编译器帮你兜底，这些都得自己写对：

1. **warp $\to$ subpartition 映射**：$w \bmod 4$ 硬映射，角色分配必须按这个来，否则算力天生不均衡。
2. **barrier 选择**：`bar.sync` 带 barrier id（16 个）和精确 thread count，一个数错就是死锁或静默错同步。要异步就用 `mbarrier` + `arrive` + `try_wait` 轮询，或 `elect.sync` 挑 leader。
3. **`setmaxnreg` 的三个约束**：CTA 级 aggregate budget、必须 warp-uniform 执行、`__launch_bounds__`/`.maxnreg` 要留出空间，否则直接 launch fail 或 ptxas 拒编。
4. **memory ordering**：`membar.cta` / `.gpu` 的范围和位置；SMEM 队列的读写要配 `bar.sync` 或 `fence.proxy.async`（TMA 写 SMEM 后读，这条最容易漏）。
5. **scoreboard / DEPBAR 自己管**：没有 compiler 帮你排 `LDGSTS` 的 in-flight 窗口，prefetch 深度和 wait 点全靠手工，一个 wait 放早了就等于没流水。
6. **可移植性归零**：这套东西换一代架构、换一个 ptxas 版本都可能退化。

</details>

---

## 6. 我建议你们怎么定

1. **先量 stall**。低 VGPR + 高 occupancy 的 kernel，如果 stall 已经在 Not Selected / MIO Throttle 上，WS 直接放弃，省下时间。
2. **先做无 WS 的手工流水**：asm 里把 `LDGSTS`/`LDG` 的 in-flight 数量拉到 3~4 层，配 `DEPBAR`，量一次。很多“需要 WS”的 kernel 到这一步收益就吃完了。
3. **只有在“寄存器卡死 occupancy + 两个阶段都吃 issue slot”时才上 WS**，且必须是 NV + `setmaxnreg`，否则红利为 0、成本照付。
4. **WS 的粒度**：每轮 handoff 的 consumer 工作 $\ge$ 数百 cycle 才值得上 mbarrier；4 wave 的规模下按 subpartition 均分 producer，或按迭代轮转角色。
5. **别指望 WS 提升 occupancy**——它的作用是**在同一 occupancy 下把 stall 换成有效算力**。低 VGPR 时你的 stall 已经被 TLP 换掉了，这条路就已经走完了。

---
## 🧑‍💻 User

btw，warp specialization在图形里用的还挺多的，光追全是这种的
但是不叫这个名
喜欢叫persistent thread scheduling
写进memory叫wavefront 写进smem中转分类，叫persistent thread scheduling（这类负载里面 smem和vgpr的都快占满了）
不分类叫mega kernel，这名字还是费米架构做光追时候来的

---
## 😀 默认助手 (7)

## 命名这件事你是对的，但这是三档“协调税”，不是一件事的三个名字

图形界不叫 warp specialization，不是因为换了个说法，而是因为**特化的单位根本不是 warp**——是**work item（ray/hit/instance）**，或者说是**阶段**。warp 只是碰巧在跑当下队头的那批活。这个区别决定了成本结构，也决定了为什么这套东西在图形里能活、在 AI 里往往不划算。

| 形态 | 特化单位 | 中转介质 | 主要代价 | 主要收益 | 什么时候赢 |
|---|---|---|---|---|---|
| **Mega kernel**（不分类） | 无——靠 SIMT 发散硬吃 | 无 | 发散 / 指令 fetch 抖动 / **寄存器取所有阶段的 max** → occupancy 塌 | handoff 税 = 0，无 buffer、无 barrier | 场景简单、阶段少、path 短 |
| **Write to SMEM + 分类**（PTS） | work item，队列路由 | SMEM 环形队列 | **SMEM 容量**（你说的“快占满了”），队列满即 head-of-line blocking / 环形死锁风险 | 无 DRAM 往返、handoff 几十 cycle、可在 SM 内重排序提相干性 | SMEM 还有余量、阶段数中等、需要粗排序 |
| **Write to memory**（wavefront） | stage | 全局/VRAM buffer | **带宽**，几百 cycle 延迟，且必须把整波 ray 物化下来 | 可任意深排队、完美重排、队列不占稀缺片上资源 | 阶段多、发散极强、pattern 需要全局排序 |

而 **warp specialization** 在这张表里是第四行，和上面三行的正交维度是：

- 上面三档：**谁来调度 / 阶段怎么切**——切的是**时间**和**数据流**，同一个 warp 在不同时刻跑不同阶段（时间复用），角色靠队列动态分配。
- WS：**角色在空间上静态绑死在 warp 上**，靠专用通道（mbarrier + SMEM 环）通信。同一时刻不同 warp 处于不同阶段。

所以严格说，图形界的 persistent thread scheduling 是**“用队列把阶段解耦”**，WS 是**“用 warp 身份把阶段解耦”**。前者不需要知道 SM 里有几条 subpartition，后者必须知道（$w\bmod 4$）。这就是为什么前者能横跨厂商、后者是 nv 特调。

---

## 更本质的差别：图形要的是相干性，WS 要的是延迟解耦

这点很重要，因为它解释了“为什么光追全是这种”。

光追的核心矛盾是**发散是负载自带的**（ray 一弹就散），而 AI 是规则的（你也说了）。所以：

- **Wavefront 的首要目的不是隐藏延迟，是重排序恢复相干性**——把散开的 ray 按 material / 方向 / BVH node 排回去，让下一阶段的 warp 重新变整齐。队列在这里**兼着排序网络**用，这是它值得占 SMEM 的唯一理由。这也解释了为什么 SMEM 一挤就崩：队列同时是排序缓冲区。
- **Warp specialization 完全不做重排序**，它只干一件事：让 A 阶段的延迟不挡住 B 阶段的 issue。发散它一点不治。

所以“光追里的 persistent thread scheduling ≈ 图形界的 warp specialization”这个类比，**在 Nanite persistent culling 上成立**（那个的第一目的是摊平巨大且极不均匀的工作量，本质是 load balancing + 解耦，和 WS 目的重合），**在 BVH wavefront 上不成立**（那个的第一目的是相干性，WS 给不了）。

<details>
<summary><b>名字的历史，两个小修正</b></summary>

- **megakernel** 这个名字大致是在 2009 年前后那批 GPU ray traversal 工作里定型的，硬件上是 GT200 / Fermi 交替那一代——“费米时代”这个记忆方向对，但最早那批是在 Fermi 之前。真正把 “megakernel vs wavefront” 当成一对正式术语对打的是 2013 年那篇 HSR（就是标题里直接写 “Megakernels Considered Harmful” 的）。所以更准确的说法是：**概念在 Fermi 前后成型，术语对立在 Kepler 时代被钉死**。
- **wavefront** 这个词在 AMD 那边是 warp 本身（wavefront = 64 lane）。所以你们团队内部说“写进 memory 叫 wavefront”，和 GCN 的 wavefront 是**同名不同物**，跨团队/跨文档时容易出事——尤其你们前面还在讨论 VGPR。

</details>

---

## 回到上一轮的结论：这是同一条定律

你说的“这类负载里 SMEM 和 VGPR 都快占满了”——这句话就是整件事的枢纽。

**协调税必须用片上稀缺资源支付**，而图形 RT 恰好把 SMEM 和 VGPR 两个池子都榨干了。于是图形界演化出的所有技巧，本质都是在**把协调税压到近乎为零**：

- handoff 只走 SMEM，绝不下 DRAM（除非阶段真的太多）
- 队列粒度粗、深度小
- 分类只做粗分类，宁可留发散也不肯多花 buffer
- 工作量足够大才切阶段，否则直接退回 megakernel

我上一轮对你们 AI kernel 说的“低 VGPR 不要做 WS”，是同一条定律的另一面：

> **VGPR 低 ⇒ 你其实有预算做协调，但你也恰好不需要协调**（TLP 已经把 stall 填了，收益项为 0）。
> **VGPR 高 + SMEM 高 ⇒ 你极度需要协调，但你刚好付不起**（这就是 RT 的处境，所以它才把机制做到那么抠）。

中间那个窄带才是 WS 的存活区间：**寄存器卡死 occupancy（$R\ge96$）、但 SMEM 还有富余、且两个阶段都吃 issue slot**。nv 的 `setmaxnreg` 之所以关键，就是它让你在这种窄带里**不花 SMEM 就把协调税付了**——把 producer 的 VGPR 额度挪给 consumer。图形那套没有这个杠杆，只能烧 SMEM。

---

## 对你们的直接含义

你们的 AI 负载是 **2 个阶段（load / compute）、极规则**，按上面这张表：

1. **阶段数 = 2 且规则 ⇒ megakernel 那一档通常直接赢**。手搓 asm 做深 prefetch + 多层 in-flight，收益大概率吃完，且寄存器不用取“所有阶段的 max”以外的额外开销。
2. **只有当你想把 load 也从 issue slot 里拿掉**（比如它已经变成 MIO throttle），才值得进 SMEM 队列那一档——而且要接受 SMEM 被占。
3. **静态 warp 角色（真 WS）只在一种情况下有戏**：两个阶段都是又长又吃 issue slot，且长到能摊掉 mbarrier 的固定成本。纯 load 阶段不满足——它太短、太便宜，正是 TMA/DMA 引擎该接的活。

换句话说：**光追那套在图形里活得好，是因为图形付不起 DRAM 带宽、只能拿 SMEM 换相干性；你们在 AI 上没这个约束，别去抄它的税制。**
