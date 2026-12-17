# GPU算子优化整体规划方法论

## 🧑‍💻 User

我感觉现在我开发能力在算子上的本质困难和其他部分是一样的
就是规划不好寄存器/共享内存/L2/全局内存/整体流水等等各个地方的取舍
也是个整体规划上的问题
怎么解决

---
## 😀 默认助手 (7)

## 先纠正一个框架上的错误

你把问题定位成“我规划能力不够，需要更整体地思考”。但这个定位本身可能就是瓶颈。

寄存器、SMEM、L2、HBM 的取舍，是一个**带强耦合约束的组合优化问题**。人脑不擅长同时权衡 5 个以上互相牵制的约束。因此你越“整体地想”，得到的越是一个模糊的直觉，最后只能靠试错和运气来验证。这不是你个人能力的问题，而是方法用错了。

高手的区别不在于脑子转得更快，而在于三件事：

1. 把硬件约束**外化成方程和常数表**，不需要每次重新想
2. 用**下界**把搜索空间砍掉 90%
3. 剩下 2~3 个候选交给**测量**，而不是交给直觉

因此解法应该是**把“规划问题”降维成“算术问题 + 实验问题”**，继续“提升规划能力”并不够。

---

## 一、先定义目标函数（90% 的人跳过这步）

“规划不好”经常源于**目标本身没有定清楚**。同一个算子，四种目标的最优结构完全不同：

| 目标 | 决定性资源 | 典型做法 |
|---|---|---|
| 打满算力 (compute-bound) | 寄存器 + SMEM tile | 大 tile、深流水、warp specialization |
| 打满带宽 (memory-bound) | 并发度、合并访存 | 小 tile、极高 occupancy、几乎不用 SMEM |
| 最低延迟 (latency-bound) | 单 CTA 关键路径 | 牺牲 occupancy 换 ILP，减少同步 |
| 与别的 kernel 共存 | 资源占用 | 主动降低 occupancy，留出 SM 给邻居 |

**先确定目标函数，再开始规划**。否则你会在四个目标之间反复权衡，永远得不到满意解：它们的最优解互相矛盾。

---

## 二、建立“机器常数表”：把感觉变成数字

这是最重要的一步，也是绝大多数人从来没做过的一步。

不要凭印象说“SMEM 比 global 快很多”。你要有一张表：

| 层级 | 容量 | 带宽（相对 HBM） | 延迟（cycle） | 占用它的代价 |
|---|---|---|---|---|
| Register | 256 KB/SM | ~20× | ~0 | 挤占 occupancy，超限就 spill |
| SMEM / L1 | 228 KB/SM | ~9× | ~30 | 挤掉 double buffer、挤掉 CTA 数 |
| L2 | 50 MB（全局） | ~1.8× | ~200 | 靠 tile 顺序、CTA swizzle 换命中率 |
| HBM | 80 GB | 1× | ~600 | **唯一的硬下界，无法绕过** |

**取舍的本质是“复用距离”**：一份数据在被消费 N 次之前，要跨越多少时间与空间？如果它的复用距离小于某一级存储的容量，它就应该待在那级；否则就要往下掉一级，付一次搬运成本。

这件事是**可以算的**，并不只是感觉。一旦你会算复用距离，“该放寄存器还是 SMEM”就不再是选择题，而是算术结果。

> 建议花一天写 microbenchmark，实测你手上这台机器（或 CUDA / 昇腾）各级存储的带宽和延迟，做成你自己的表。这张表的价值远超再读十篇优化博客。

---

## 三、用 roofline 和容量方程把空间从 $10^6$ 砍到 $10$

### 3.1 算力与带宽平衡点，直接否决一半方案

以 H100 的 fp16 GEMM 为例。单个 CTA 的 tile 为 $M \times N$，算术强度为：

$$
\text{AI}_{CTA} = \frac{2MNK}{2K(M+N)} = \frac{MN}{M+N}
\quad\xrightarrow{M=N}\quad \frac{M}{2}
$$

H100 的机器平衡点是：

$$
\frac{989\ \text{TFLOPS}}{3.35\ \text{TB/s}} \approx 295\ \text{FLOP/Byte}
$$

所以要单 CTA 就打满算力，需要 $M/2 \ge 295$，即 $M \ge 590$。

但 $256\times256$ 的 fp32 累加器要 $256\text{KB}$ 寄存器，**超过整个 SM 的寄存器文件**。因此结论自动出来了：

> 单个 CTA 在 H100 上**不可能**靠自身 tile 达到 compute-bound。你必须依靠 **L2 复用**（多个 CTA 共享 A/B 分块），或者用 **CTA cluster 的分布式共享内存**。

**注意这里发生了什么**：你没有“想”，你是**算出了**“必须依赖 L2”。这就是把规划变成算术。$128\times128$ 的朴素方案连讨论资格都没有。

<details>
<summary>展开：A100 的同一套算法（验证方法可迁移）</summary>

A100：312 TFLOPS fp16 / 1.55 TB/s = **201 FLOP/Byte**，需 $M \ge 402$。同样远超单 CTA 能力。所以 Ampere 上 128×128 tile + L2 友好的 CTA rasterization 是必须的，不是“优化项”。

换到纯 bandwidth-bound 的 elementwise：AI ≈ 1~2 FLOP/Byte，机器平衡点却是 295。**立刻知道 tile 和 SMEM 完全没用**，全部预算应该投给 occupancy 和访存合并。你不会浪费时间在 SMEM tiling 上。
</details>

### 3.2 容量方程：让“binding constraint”自己跳出来

每个 SM 能放多少 CTA：

$$
\text{CTAs}_{SM} = \min\left(
\left\lfloor \frac{65536}{R \cdot T} \right\rfloor,\ 
\left\lfloor \frac{S_{SM}}{S_{CTA}} \right\rfloor,\ 
\left\lfloor \frac{2048}{T} \right\rfloor,\ 
32 \right)
$$

其中 $R$ 是每线程寄存器数，$T$ 是每 CTA 线程数，$S_{CTA} = D \cdot S_{stage}$（$D$ 为流水深度）。

这个式子立刻告诉你一个反直觉但极其重要的事实：

**你必须先定 tile，再定 occupancy，不能反过来。** 因为 $S_{CTA}$ 由 tile 决定。很多人反过来做——“我想要 50% occupancy，所以限制寄存器到 64”——结果 tile 太小，复用不够，带宽打满算力打不满。

---

## 四、分层顺序求解，不要联立

这是你感觉“整体规划难”的**真正来源**：你试图一次性联立求解所有变量。正确做法是**分成有严格依赖顺序的五层，逐层求解**：

```
Layer 0  数据流 / 切分策略      → 决定总搬运量下界
   ↓
Layer 1  per-CTA tile 尺寸      → 由容量方程 + 3.1 的平衡点决定（只剩 2~3 个候选）
   ↓
Layer 2  occupancy 目标         → 由 Layer 1 的 smem/reg 反推，不是先定
   ↓
Layer 3  流水深度 D             → 由 smem 剩余预算 + 延迟隐藏方程决定
   ↓
Layer 4  epilogue / 融合 / 写回 → 独立的局部决策
   ↓
Layer 5  grid swizzle / L2 分区  → 只为把 hit rate 从 X 提到 Y
```

关键性质：**每层的输出是下一层的输入，且每层只有 2~3 个可行解**。$2^5 = 32$ 种组合，而不是 $10^6$。

### Layer 3 的流水方程（可直接用）

$$
D \ge \left\lceil \frac{L_{mem}}{T_{stage}} \right\rceil
$$

$L_{mem}$ 是 global→SMEM 延迟（约 600~1000 cycle），$T_{stage}$ 是一个 stage 的计算时间。算出来 $D=2$ 就双缓冲，$D=3\sim4$ 就三/四缓冲或上 TMA。**这个数字也是算出来的，不是猜的。**

---

## 五、把“规划”换成“受控实验”

规划解决不了的，交给实验；但实验必须是**可归因**的。

### 5.1 只盯一个指标：binding constraint

`ncu` 里看一眼就够，能省掉几小时的猜测：

```
launch__occupancy_limit_registers      ← 寄存器在限制你
launch__occupancy_limit_shared_mem     ← SMEM 在限制你
launch__occupancy_limit_blocks          ← CTA 数上限在限制你
```

**哪个非零，就说明你的取舍重心放错了地方。** 这是把“整体取舍”降维成“查一个数”的最暴力手段。

再配三个吞吐指标定性：
- `sm__throughput.avg.pct_of_peak_sustained_elapsed` → 算力利用率
- `dram__throughput.avg.pct_of_peak_sustained_elapsed` → 带宽利用率
- `lts__throughput` / `l1tex__throughput` → 中间层是否成为新瓶颈

两个都 < 60%？问题在流水线或 occupancy，不在 tile。
一个 ~90% 另一个 ~40%？已经到 roofline，别优化了，换算法。

### 5.2 一次只动一个变量 + Design Log

每次改 kernel，写一行：

```
[tile 128x128, D=2, occ=25%, 780 TFLOPS, binding=smem]
→ 改 D=3 → smem 超限，occ 掉到 12%, 690 TFLOPS  ✗
→ 改 tile 128x256, regs 168/thread → spill, 540 TFLOPS ✗
→ 保留原方案，换 CTA swizzle → 860 TFLOPS  ✓ (L2 hit 62%→81%)
```

三个月后你就是有“机器常数 + pattern 库”的人，而不是有“感觉”的人。

### 5.3 降低单次试错成本（这是隐藏的胜负手）

搜索空间 $10^6$，每次实验 5 分钟 → 一天 100 次 → 你必然只能靠直觉。**所以真正的破局点是：先用 cost model（一个 Excel 或 100 行 Python）在纸上算，成本 5 秒/次。** 筛到 10 个候选，再去 profile 3 个。

等效于你的搜索能力提升 60 倍。**这比“更努力地思考”有效得多。**

---

## 六、沉淀成 pattern 库：让规划退化成查表

算子看起来无穷多，骨架只有六七种。每种的资源分配结构是**固定的**：

| Pattern | 重心 | 寄存器 | SMEM | 关键点 |
|---|---|---|---|---|
| Elementwise / fused | 带宽 | 中 | **几乎不用** | 向量化、合并访存、occupancy 拉满 |
| Reduction (softmax/LN/sum) | 带宽 + 一次归约 | 中 | 少 | warp shuffle > SMEM |
| GEMM / implicit GEMM | 算力 | **极高** | 高 | 三层 tiling + L2 复用 |
| Attention / Flash | 算力 + 寄存器 | **极限** | 高 | online softmax，最难的寄存器压力 |
| Scan / Sort / Histogram | 不规则 | 中 | 中 | bank conflict、原子、重排 |
| Stencil / 卷积类 | 带宽 + halo | 低 | 中 | halo 交换，复用距离计算 |

**识别 pattern → 套模板 → 只调 3~5 个参数**。这就是为什么资深工程师看起来“规划得又快又准”：他们是在查表，不是在想。

> 无论 CUDA 还是昇腾（UB/L1/L2，Cube/Vector 双流水），层次结构是同构的，上面所有方程原样可用，只是常数不同。**先建立你那台机器的常数表**，剩下的方法论完全通用。

---

## 七、回到你说的“和其他部分的本质困难一样”

这个判断是对的，而且值得认真对待。它们的共同结构是：

> **资源受限的组合优化 + 信息不完全（你不知道真实瓶颈）+ 反馈昂贵**

通用解法也就固定成五步：

1. **代价模型**：把直觉换成可计算的量
2. **下界剪枝**：roofline / 通信下界 / Amdahl，先砍 90%
3. **分层顺序求解**：按依赖顺序，不联立
4. **受控实验**：单变量、可归因、留记录
5. **模板固化**：把解过的结构压缩成 pattern + 常数

这套东西可以原样迁移到编译器优化、分布式系统、调度器设计。**你现在缺的是这个“中间表示”，并非“规划能力”**：你脑子里没有那张表、那组方程、那个 cost model，所以每次都得从零开始想，当然会觉得难。

---

## 最后两条反直觉建议

**1. 别追求全局最优。** 算子性能 80% 集中在 20% 的决策上：tile size、流水深度、访存合并。epilogue 融合、指令调度这些是递减收益。**知道什么时候停，本身就是规划能力的一部分。**

**2. 先做 3 个回溯分析。** 拿你写过的 3 个算子，用 `ncu` 看 `launch__occupancy_limit_*`，问自己：当时我以为是 SMEM 限制，实际是寄存器吗？达到 roofline 的百分之几？差的那部分在哪一层？

**这三个数字，比你再读十篇优化指南有用。**

---

如果你告诉我具体是哪类算子（GEMM / attention / reduce / elementwise）和哪个平台（NVIDIA 哪代 / 昇腾哪代 / Triton），我可以直接帮你把那张 cost model 和容量方程写出来，你把参数填进去就能跑。
