# tcgen05测B300峰值

## 🧑‍💻 User

我怀疑sm100/103的卡你得用tcgen05的ptx测 昨天查了下说mma.sync低于理论值是正常的（mmapeak测b300的fp8只有1745tflops，理论9t

---
## 😀 默认助手 (7)

## 先给结论

你的判断基本正确：**在 `sm_100`、`sm_103` 上，理论上限只能通过 tcgen05 路径达到**。`mma.sync` 是保留的兼容路径，作用域只是 warp 范围，频率不可能和 tcgen05 一样高。而且 `wgmma` 在 `sm_100` 上已经不存在，兼容链中已经不能再靠它作为中间层借助。

但 **1745 TF 这个数字先不要急着归因到“指令选错了”**，因为这里还涉及一个对比范围是否一致的问题。往下看第二张表。

---

## 为什么 `mma.sync` 在 Blackwell datacenter 上不可能达到峰值

| 维度 | `mma.sync` (m16n8k32 f8) | `tcgen05.mma` |
|---|---|---|
| 作用域 | warp（32 线程） | CTA 或 CTA-pair（整块 SM 的 MMA 单元） |
| 操作数 | 寄存器（RF 带宽是瓶颈） | SMEM 描述符（SS）或 TMEM（TS） |
| 累加器 | 寄存器，f32 累加占用大量 RF | TMEM（512×128 列独立阵列），不占用 RF |
| 发射 | 每 warp 每条指令都得自己发 | **单线程发射一次**，一次覆盖 M=128、N≤256、K=32 |
| 完成语义 | 同步 | 异步，`tcgen05.commit` 与 mbarrier |
| 每指令 MAC | 4096 | 128×256×32 ≈ 1M，**约 256 倍** |

也就是说，旧路径的瓶颈是“用 warp 发射率和寄存器带宽去支撑 Tensor Core”，而 tcgen05 让 MMA 单元自己以数据流方式运行。Blackwell 的 Tensor Core 吞吐相比 Hopper 又翻了一倍（FP8 从 4 kMAC/SM/clk 到 8 kMAC/SM/clk），但这一倍**只有 tcgen05 能使用**，旧路径仍停留在 Hopper 级速率。这就是约 1/3 到 1/4 差距的来源。

---

## 关键一步：先把“理论值”统一计算标准

先把所有数都折算成 **每 SM 每 clock 的 MAC 数**：

$$\text{MAC/clk/SM} = \frac{\text{TFLOPS}\times 10^{12}}{N_{\text{SM}} \times f_{\text{GHz}}\times 10^{9}\times 2}$$

| 参照 | 归一化结果 |
|---|---|
| H100 FP8 dense（1979 TF，132 SM，1.98 GHz） | ≈ **4096** |
| B200 FP8 dense（~4.5 PF，148 SM，1.96 GHz） | ≈ **8192**（tcgen05） |
| 你的 mmapeak 结果 1745 TF | ≈ **3100**，约为旧路径上限的 76% |
| 你提到的“理论 9 PF”（FP8 dense 口径） | ≈ **15.5~16 k**，即 B200 的 2 倍、H100 的 4 倍 |

第三行说明：**你的 mma.sync 已经接近这条旧路径的上限了**，继续增加 K/N、调整展开，最多只能再提高 20%~30%，实现不了数量级提升，更换指令路径才是正确的做法。

第四行则值得注意：9 PF 如果按 dense FP8 计算，等于 B300 把 FP8 也翻倍了；如果这个数来自 **2:4 稀疏** 或 **FP4 换算**，那么 `mma.sync` 根本不支持稀疏，核销路径也不支持，1745 TF 里就有一部分差距与 tcgen05 无关。这一点必须在写代码前确认。

> **成本最低的验证（先做这一步，半小时）**：在你的卡上跑一个 cuBLAS FP8 GEMM（`torch._scaled_mm`，或 `cutlass_profiler --kernels=...sm100...`）。如果它也停在 1.7 PF 附近，说明理论值口径不对；如果能跑到 3.5–4.5 PF 或更高，说明我的 `mmapeak` 只是旧路径的上限，那就需要认真写 tcgen05。

---

## 编写 tcgen05 微基准的要点

<details>
<summary><b>指令序列以及一个可以直接测量的循环结构（点击展开）</b></summary>

```ptx
// 0) 需要 -arch=sm_103a（或 sm_100f 家族通用）
// 1) 一次性分配 TMEM，句柄写回 shared
tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [tmem_slot], 512;  // nCols: 32..512
tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;

// 2) 把 A/B 用 st.async / cp.async.bulk 放进 SMEM，然后
fence.proxy.async.shared::cta;              // 关键：generic 写完 SMEM 要给 async proxy 可见

// 3) 单线程发射（elect.sync 选一个 lane，其它线程走 mbarrier 等）
elect.sync _|p, 0xffffffff;
@p tcgen05.mma.cta_group::1.kind::f8f6f4 [d_tmem], a_desc, b_desc, idesc, {scale_c};

// 4) 完成通知：直接挂到 mbarrier 上，别用 bar.sync 轮询
tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [mbar];

// 5) 循环结束后才读回（测速率时循环内一次都不读）
tcgen05.ld.sync.aligned.32x32b.x64.b32 {...}, [d_tmem];
tcgen05.wait::ld.sync.aligned;

tcgen05.dealloc.cta_group::1.sync.aligned.b32 d_tmem, 512;
```

- `kind::f8f6f4` 的 **K 固定为 32**（`kind::f16`/`tf32` 是 16），M ∈ {64,128}，N 是 8 的倍数，最大 256。
- `a_desc`、`b_desc` 是 64 位 SMEM 矩阵描述符（和 wgmma 那套同构：起始地址 + LBO/SBO + swizzle），`idesc` 是 32 位指令描述符（含 dtype、转置位、M/N）。**不要手动拼接位域**，用 `cute::SM100_MMA_F8F6F4_SS` / `..._2x1SM_SS` 原子和 `cute::TMEM::Allocator1Sm` 生成，成功率比手写高一个量级。
- **测峰值时有一个技巧**：循环里反复对**同一块 SMEM 数据和同一个 TMEM 累加器**发送 MMA，既不更新操作数也不读回，只用 `scale_c` 一直累加。MMA 单元不会察觉你是否换数据，这样就能把“纯 MMA 吞吐”和“数据搬运能力”分开测量。剩下的就只剩 SMEM 带宽不构成瓶颈（tcgen05 读 SMEM 走专用通路，不经过 RF）。
- 计时使用 `%clock64` 并配合 `-lgc` 固定时钟后换算：$\text{TFLOPS} = \frac{2M N K \cdot \text{count}}{t \times 10^{12}}$。

</details>

<details>
<summary><b>容易出错的地方列表（比写对 MMA 更容易导致测不出来）</b></summary>

1. **编译目标**：B300 是 `sm_103a`。`sm_100a` 的 cubin 不保证能在 `sm_103` 上运行，CUDA 12.9 起可以用家族级 `sm_100f` 同时覆盖 100、103。没有 `a` 或 `f` 后缀则用了 `tcgen05` 会编译失败。
2. **`tcgen05.alloc` 是 warp 级同步指令**，并且 `relinquish_alloc_permit` 之后不能再分配；忘记调用会使后续 CTA 申请的 TMEM 返回错误句柄（而且不报错，只返回错误的性能）。
3. `cta_group::2` 需要**用 cluster launch**（`cudaLaunchKernelEx` + `clusterDim`），单独调用必然出错；如果你只想测单 SM 峰值，用 `cta_group::1` 就足够。
4. **功耗**：B300 SXM 是 1400 W 级别，FP8 满速率持续运行时很可能降频。先运行 `nvidia-smi -lgc` 固定时钟并记录实际 MHz 再计算 TFLOPS，否则你测的是“降频后的峰值”。
5. `scale_c` 置 0 且每次循环都清零累加器会引入额外依赖；测速率时让累加器一直累加即可。
6. **不要拿 `sm_120`（消费级 Blackwell）做对照**：那一代根本没有 tcgen05，`mma.sync` 就是满速路径。所以 `mmapeak` 这类工具应**按 `sm` 分派实现**，否则在 `sm_120` 和 `sm_100` 上测的是两套东西，横向比较的意义会完全消失。

</details>

---

## 建议的执行顺序

1. **cuBLAS 或 cutlass_profiler 交叉验证**：先确认 9 PF 这个参考值是否适用于这张卡（步骤如步骤 0）。
2. 把 mmapeak 现有实现的 `K` 扫描一遍，看曲线是否在某个 K 值后变平；如果变平，说明已经触到旧路径上限，可以停止继续优化。
3. 新增 tcgen05 后端（结构就能用 CUTLASS CuTe 的 SM100 原子快速搭建），优先做 `cta_group::1` + M128/N256/K32 + 单个 SMEM stage，得到数字后再加入多 stage 和 CTA-pair。
4. 在 mmapeak 中把“理论值”改成按 `SM × clock × MACs/clk/SM` 现场计算得出的**本卡推算值**，同时把 dense、sparse 和精度标注清楚，这样以后再遇到 B300 这类卡时，基准测试结果本身就能说明问题。

需要的话，我可以把微基准的骨架（kernel 主机端 + 设备端，含 TMEM 分配、mbarrier 流水和 `clock64` 计时）写成一份能直接编译运行的文件给你。

---
## 🧑‍💻 User

确实，主要是寄存器资源是有限的 这就导致传统的warplevel mma存在这个硬限制 增加寄存器数量晶体管得炸开 除非开新的path

---
## 😀 默认助手 (7)

## 精炼一下：「寄存器不够」是表象，真正的瓶颈是 RF 带宽和发射率

两个瓶颈相互独立，且都会限制峰值性能：

| 瓶颈 | 量级 | 结果 |
|---|---|---|
| **RF 带宽**（累加器需要读写） | 一次 `M128N256K32` 的 D 是 $128\times256\times4\text{B}=128\text{ KB}$，读写一遍就是 $256\text{ KB}$；按 FP8 峰值 $8192\text{ MAC/clk}$ 算，这条指令只花 $1048576/8192\approx128$ 个 clock，于是累加器单项就要 $2\text{ KB/clk}$ | SIMT RF 的实际可用带宽是几百 B/clk 级别（4 个 scheduler 各读一个 warp 操作数 ≈ 128 B/clk，乐观估计也就 1~1.5 KB/clk）。仅这一项就占满 RF，A/B 和地址计算完全没有带宽可用 |
| **发射率** | `m16n8k32 f8` = 4096 MAC/指令，`m16n8k16 f16` = 2048 | 要跑满 8192 MAC/clk，需要**每 clock 发射 2~4 条 MMA**，即占满整个 SM 的发射口，load/FMA 全都没法发。这就是旧路径实际上限的来源 |

这里顺带解释了一个你可能注意到的现象：**同一份 mma.sync 代码，在 Blackwell 上相对峰值的比例比在 Hopper 上更低**。因为 Tensor Core 的 MAC/clk 翻倍了，但发射口和 RF 带宽一个都没翻；H100 上 1 条 MMA/clk 就够，Blackwell 要 2 条，如果 B300 真是 16 kMAC/clk，那就要 4 条，这已经不是“调优”能补上的差距。

所以你说的“增加寄存器数量晶体管会超出预算”是对的，但更准确的说法是：**多端口宽度和容量是平方级代价，堆容量解决不了带宽**。这就是为什么第四次演化不是“换个更大 RF”，而是换了存放位置。

---

## 这条演化线其实一直在做同一件事：把驻留操作数从 RF 移走

<details>
<summary><b>四代 tensor core 的“搬迁史”（点击展开）</b></summary>

| 代 | 指令 | A / B | 累加器 D | 被移出 RF 的对象 |
|---|---|---|---|---|
| Volta | `mma.sync.m8n8k4` | RF | RF | — |
| Ampere | `mma.sync.m16n8k16` | RF | RF | — |
| Hopper | `wgmma.mma_async` | **SMEM（描述符）** | RF | A/B 的操作数带宽 |
| Blackwell | `tcgen05.mma` | SMEM 或 **TMEM** | **TMEM** | 累加器的读写带宽 |

每一步都移走一个“必须每个 clock 都经过 RF 端口”的对象。等 A/B 和 D 全都不在 RF 里，RF 就只剩下做地址计算和杂项，MMA 单元则可以独占专用通路以数据流方式运行——**这正是你说的“开新路”**。

有意思的细节：TMEM 容量是 $128\times512\times4\text{B}=256\text{ KB}$，和 RF 的 256 KB **一模一样**。这不是巧合——它们提供同等容量，但 TMEM 是 MMA 单元私有的、按 128 lane 整行访问，**不跟 SIMT 抢端口**。同样容量，代价换来了独占带宽。

</details>

---

## 新 path 的代价转移到了软件，这也是它难测的原因

- **占用率被关键资源限制**：TMEM 是 CTA 独占，一套 $128\times256$ 的 f32 累加器就吃掉 256 列，一个 SM 上基本只跑 1~2 个 CTA，因此必须做 warp specialization（一个 warpgroup 供数、一个 issue MMA、一个做 epilogue）。
- **描述符、swizzle 和 mbarrier** 取代了“写几行 C++ 就能跑”，所以手写 PTX 微基准要按周计算，CUTLASS、CuTe 那套 `SM100_MMA_*` 原子其实就是把硬件复杂度接住了。
- **正确性不再是障碍，性能数据流才是**：`fence.proxy.async`、TMEM alloc 生命周期、2-CTA cluster 这些细节，只要漏掉一项，就会“能跑但只有一半速率”。

---

## 对 `mmapeak` 的两点建议

1. **别在 `sm_100/103` 上继续优化 `mma.sync` 后端**，把它当作“旧路径上限”保留，并明确标注上限（MAC/clk/SM ≈ 4096 量级），峰值声明交给 tcgen05 后端。
2. 报告里最好把“限制在哪一条上限”标出来：每个平台给出三个数——RF 带宽决定的、发射率决定的、MMA 单元决定的。否则看完只知道“低于理论值”，不知道是该换指令还是该改数据布局；你昨天查到的那个 1745 TF 之所以让人困惑，就是因为缺了这条分层信息。

顺带一句预测：在“减操作数字节”比“加 RF 带宽”更经济的大方向下，MXFP4、MXFP6 这种块缩放格式（以及随之而来的 `mxf8f6f4` 类 MMA）会越来越重要——它把 A/B 的流量再减半，比扩 RF 便宜得多。你把 tcgen05 后端搭起来后，顺手把 MXFP4 也测一下，那张表会比单纯峰值更有参考价值。
