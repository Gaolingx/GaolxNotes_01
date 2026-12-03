# Blackhole屏空间光追可行性分析

## 🧑‍💻 User

话说靠low spp(<1spp) raytracing+ss tracing+HZB+light denoiser在tt Blackhole卡上跑hybrid实时光追（ssr+ssgi）可行吗
目标原生1080p 60fps+，sst跑half resolution
想着能不能靠ss省部分raygen的预算 但是不知道会不会占太多vec性能，而且随机访存+无专用tmu/rtcore会不会出问题（

---
## 😀 默认助手 (7)

## 一句话结论

**理论算力上，这个方案勉强够用（大约 2-4× 的延迟预算余量）；但架构上它几乎没有余量；到工程上，它是“要不要自己写一个 GPU 驱动”的问题。** 真正拖住你的瓶颈是 **NoC 的单播随机访存加上没有 L2**，raygen 预算和 vec 算力反而相对次要。1080p60 是有希望做出来的目标，但必须把 HZB *复制进 SRAM* 并把射线 *先分箱（bin）再 march*，否则它会卡在 15-30 fps。

---

## 先把硬件规格确认清楚

我查了 Tenstorrent 官网的现行规格（p100a/p150a）：

| | Blackhole p150a | 对比 RTX 3070（同级别带宽） |
|---|---|---|
| Tensix core | 120 @ 1.35 GHz | SM ×46 |
| 大 RISC-V | 16 | — |
| **片上 SRAM** | **180 MB**（1.5 MB/core） | L2 仅 4 MB |
| GDDR6 | 32 GB @ **512 GB/s** | 448 GB/s |
| 矩阵算力 | 664 TFLOPS (BLOCKFP8) | — |
| 向量/标量 FP32 | $\approx 120 \times 32 \times 1.35\text{G} \approx 5.2$ Top/s | **20 TFLOPS** |
| ROP / TMU / RT core | **0 / 0 / 0** | 96 / 184 / 46 |
| 显示输出 / 图形 API | **无 / 无** | HDMI / Vulkan |
| 主机链路 | PCIe 5.0 x16 | — |

一句话概括这张卡：**带宽相当于 3070，标量/向量算力大约只有 3070 的 1/4（因此不能把它当成 GPU 使用），矩阵算力则接近 H100 的数十倍，并且带有 180 MB 手工管理的 scratchpad。** 最后一项是它唯一具备“反杀”能力的资源，而它刚好可以用来弥补“没有 L2”这一短板。

---

## 逐项拆解你的方案

| 环节 | 可行性 | 说明 |
|---|---|---|
| HZB 构建 | ✅ 几乎零成本 | 纯 max/min 金字塔 reduce，32×32 tile 原生友好。960×540 全链 $\approx 2.76$ MB，120 核跑，估计 $<0.1$ ms |
| **HZB 遍历（march）** | ⚠️ **瓶颈所在** | 每一个 tap 都是一次**依赖链上的单播 NoC 事务**，GPU 上这个操作是免费的（在 L2 里命中），这里不是 |
| 1 spp / <1 spp | ✅ 完全合理 | Lumen 就是这么干的（ss trace 半分辨率 1spp + 时空降噪）。spp 根本不是问题 |
| 光追 denoiser（à-trous + 时域重投影） | ✅ 最喜欢的一块 | 15 GFLOP/frame 量级，60fps 下 $\sim 0.9$ TFLOPS，对 664 TFLOPS 的矩阵引擎是零头 |
| 上采样 540p→1080p | ✅ 舒服 | 用矩阵引擎跑小型 CNN，可参考 DLSS 路径，成本极低 |
| **SSGI 额外光线** | ⚠️ 成本翻倍 | 把上面的 NoC 事务量乘以 2，会直接吃掉余量 |
| **G-buffer / 光栅化** | ❌ **真正的问题** | 没有 ROP、没有图形 API，你要自己写软件光栅化器 |

---

<details>
<summary><b>数量级估算（展开查看 —— 这是判断“够不够”的核心）</b></summary>

**预算**：1080p60 $=16.67$ ms/frame，半个分辨率 SST $=960\times540=0.518$ Mpx。

**假设**：1 spp、固定 20 步（无 early-out）、HZB 用 point sample（点采样，不乱用双线性）。

| 项 | 每帧量 | 落在哪个单元 | 成本 |
|---|---|---|---|
| HZB 构建 | 写 2.76 MB | mover + SFPU | $\sim 0.05$ ms |
| 从 G-buffer 生成射线 | 0.518 M 条 | 标量 RISC-V | $\sim 0.05$ ms |
| **HZB march** | $0.518\text{M} \times 20 = 10.4$ M 次**相关**读 | **NoC 单播** | 见下 |
| hit fetch + off-screen fallback | $\sim 1$ M 次 | NoC | 见下 |
| 时域重投影 + à-trous ×5 | $\sim 2$ G tap（**局部**访存） | SFPU/FPU | $\sim 0.2$–$0.5$ ms |
| 上采样到 1080p | 2.07 Mpx | 矩阵引擎 | $\sim 0.1$–$0.3$ ms |
| 10~12 个 pass 的全芯片 barrier | 10~12 次 | — | $\sim 0.3$–$0.6$ ms |

**关键的那一行**：每帧 $\sim 11.4$ M 次 NoC 事务，折算到 60fps 是 $684$ M/s。平摊到 120 个核是每核 $5.7$ M/s，即**每 236 cycle 一次事务**。这本身不吓人，说明纯吞吐不是硬性上限。真正限制在于延迟：

单条 ray 是 **20 步串行依赖链**，每步远程 SRAM 约 150–250 cycle、DRAM 约 400–700 cycle。取中间值 250：

$$
20 \times 250 = 5000\text{ cycle/ray}
$$

每个核要处理 $0.518\text{M}/120 = 4320$ 条 ray：

$$
4320 \times 5000 = 21.6\text{ M cycle} = 16.0\text{ ms} \;(@1.35\text{ GHz})
$$

**也就是说：如果每个核只有 1 条 ray 在飞，刚好把 16.67 ms 全部吃掉。** 这个数字很有代表性：NoC 延迟预算只比 60fps 目标宽 $\approx 1.0\times$，只有做到每核 2–4 条 chain 在飞才有 $2\times$–$4\times$ 余量（每核 2–4 条 chain 很容易，所以延迟可以隐藏）。

然后要乘上这些折扣：

- **无 early-out 的发散损失**：Tensix 是 32 宽 SIMD tile 机，不能逐 lane 提前退出，只能跑固定步数并用 mask 收敛 → 平均 8–12 步变成恒定 20 步，$\times 1.7$–$2.5$
- **pack/unpack + mover**：不规则 kernel 里 data movement 常是算术开销的 2–3 倍（tile layout 转换无法被摊销）
- **地址计算**：没有硬件地址发生器、没有 tag 查表，每 tap 要 UV→mip→tile→NoC(x,y)→L1 offset + 边界检查，约 20–40 条标量指令
- **双 die**：p150 是两颗 die 拼的，跨 die 走 D2D，HZB 和 worker 不在同一 die 就额外 $+100$ cycle

$$
\text{实际上限} \approx 60\text{ fps} \times \frac{2\text{–}4}{1.7\text{–}2.5 \times 2\text{–}3} \approx \mathbf{30\text{–}45\ \text{fps}}
$$

结论：**1080p60 不是“不可能”，是“刚好卡在线上，任何环节写歪就掉到 30”。** 而且这是在 1 spp、0.5 分辨率、HZB 已经完美缓存的前提下的上限。SSGI 再加 1 倍光线，就会直接掉出 60。
</details>

---

## 直接回答你的三个疑问

### 1. 随机访存加上没有 TMU / RT core：**会出事，而且是首要问题**

三个具体后果，麻烦程度递增：

1. **双线性 = 4 次 gather。** 没有硬件纹理过滤。HZB 遍历若用双线性，事务量直接乘以 4。**对策：HZB 用 point sample**。基于 min/max 的 HZB 本来就保守，点采样只会多走几步，不会漏。这是一个几乎免费的关键优化。
2. **没有 texture cache，每次 tap 都是 noC 单播事务。** GPU 上 2.76 MB 的 HZB 100% 命中 L2，一个周期能服务上百个请求；这里一个远端核的 L1 大约每 4–8 cycle 才能服务一次事务，单核上限约 $170$–$340$ M 事务/s。$684$ M/s 的需求量 → **需要 2–3 个专职“HZB server”核**，而且会在 NoC 上制造一个热点。
3. **没有 RT core，意味着 BVH 遍历彻底出局。** 所以你的 “hybrid” 只能是 **100% 屏幕空间（或 SDF/voxel）**。任何出屏的 ray 只能回落到 probe / cubemap / SDF，否则画面会出现明显缺陷。这一点会直接影响画质，不是性能问题。

**但这里正好是 180 MB SRAM 能发挥作用的地方**：2.76 MB 一份 HZB，复制 16 份才 44 MB（占 SRAM 25%）。每 7–8 个 worker 核配一份，则单个 server 的事务压力从 684 M/s 降到 $43$ M/s（每核每 31 cycle 一次），热点消失。
**GPU 需要用 L2 免费得到的东西，你用 SRAM 复制就能做到，而且做得起。** 这是整个方案能不能成立的支点。

### 2. 会不会占太多 vec 性能：**不会占用，而是会绕过 vec 路径**

这是最容易被误解的一点。scattered gather 的地址是逐 lane 不同的，**根本无法喂进 32×32 tile 的 FPU/矩阵数据通路**。数据必须先在 L1 里是规整 tile layout，矩阵引擎才能用。所以 traversal 天然被赶回标量 RISC-V + mover 路径上，也就是：

- 矩阵路径：$664$ TFLOPS
- 向量路径：$\sim 5.2$ Top/s（这是你担心的“vec”，约 1/4 张 3070）
- 实际走的路：$120 \times 5 \times 1.35\text{G} \approx 810$ G inst/s 的标量机

也就是说，**你付的是接近 0 的 FP 效率**：用一台 800 G inst/s 的标量机去干本该走纹理单元的活。好消息是 684 M 事务 × 约 30 条指令 $= 20$ G inst/s，只占 810 G 的 2.5%，标量指令不是硬性上限。真正占用的 vec 是 denoiser 那一块（$0.9$ TFLOPS / $5.2$ Top/s，$\sim 20\%$），而那部分本来该用矩阵引擎，所以实际占用更低。

**所以结论是：vec 不是问题，NoC 才是问题。** 你真正被消耗的是**事务率**和 **mover/pack 带宽**，不是 ALU。

### 3. 靠 ss 省 raygen 预算：**这个动机是错的（但对了一半）**

真正的光追帧里 raygen 的浮点开销很小，SSR 省掉的从来不是“raygen 的算力”，而是 **BVH 遍历**。而 BVH 遍历恰好是这块卡唯一完全做不了的事（没 RT core、大量随机访存、依赖链）。所以：

> “用 SSR 省 raygen 预算” → 实际意思是“用 SSR 换掉一个我本来就做不了的 BVH 遍历”。

这个动机**成立**，但请不要再把它当作性能优化，它应当是**唯一可行的路线**，而不是可选项。

---

## 如果一定要做，四个必须的改造

<details>
<summary><b>1. bin-then-march：自己造纹理 cache（最关键）</b></summary>

不要把 ray 当像素流式处理。改成三段式：

1. **ray gen pass**：从 G-buffer 生成 ray descriptor（origin/dir/tmin/tmax），写入 tile 化的队列
2. **bin pass**：按 `(目标 mip level, 屏幕象限)` 对 ray 做 radix sort。518k 元素 × 4 pass 在 120 核上是微不足道的开销，相比 684 M 次 gather 可以忽略
3. **march pass**：按 bin 顺序处理，**先把该 bin 需要的 HZB 子块 DMA 进本地 L1，再本地 march**

这一步把“延迟受限的随机远程访问”转换成“吞吐受限的流式本地访问”。不做这个，前面算出来的 30-45 fps 还要再除以 2-3。
</details>

<details>
<summary><b>2. 固定步数、零 early-out（SIMD 契约）</b></summary>

Tensix 上**不存在** per-lane 提前退出。整个 32 宽 tile 走同一控制流。所以：

- march 循环写成**恒定 20 步**，不 break，末步用 mask 选择结果
- mip 选择用查表或位运算，不要用分支链
- 每个 ray 的 `t`、命中位置用 select 累积，不要中间 return

代价是 $1.7\times$–$2.5\times$ 的无效计算，但这**本来就是 GPU 上避免 warp divergence 的标准做法**，不算额外损失，只是被迫接受。
</details>

<details>
<summary><b>3. HZB 分区复制 + 双 die 亲和</b></summary>

- HZB 金字塔全链 2.76 MB（fp32）/ 1.38 MB（bf16，min/max 只是排序，bf16 截断对**最大值**是精确的，放心用）
- 复制 8–16 份，每份服务 7–15 个 worker 核
- **critical**：一组的 server 和 worker 必须落在同一颗 die 上，否则跨 D2D 的延迟会把你前面所有的延迟预算吃回去。屏幕按上下/左右切成两半分给两颗 die，G-buffer 和 HZB 各自本 die 自足
</details>

<details>
<summary><b>4. 抱住时域累积，别真的追求 1 spp</b></summary>

1 spp 的 SSR/SSGI 靠 TAA 式累积到等效 8–16 spp 是行业标准做法，而且**代价极低**（重投影 + 邻域 clamp，纯局部访存，tile 友好）。这条能把你的 spp 压力降到 0.5 甚至 0.25，直接换回 2–4× 的性能余量。

代价：重投影需要 motion vector，而你连光栅化都要自己写，motion vector 得自己算。
</details>

---

## 但**真正**拦路的不是性能，是这三件事

1. **没有图形 API、没有显示输出。** 你没法把 Blackhole 接进任何引擎。所有东西都得在 TT-Metalium 里手写：buffer 分配、NoC 地址、semaphore、kernel 手动映射到 120 核。帧必须通过 PCIe 5.0（约 64 GB/s）往返。
2. **“hybrid” 要求你自己写软件光栅化器。** 没有 ROP、没有 tile binner。1080p 60fps 的百万三角形级场景，在标量 RISC-V 上做 triangle setup + coverage 是另一个独立的大工程。好消息是 tile-based 的思路在这里天然契合（像移动端 TBR），坏消息是你要写。
3. **pass 间的全芯片同步。** 10–12 个 pass，每个都是全芯片 barrier，会打断数据流，而且整个 pipeline 的调度要你自己在 16 个大 RISC-V 上编排。

**性能是一个可以用工程手段逼近的量；上面三条属于“产品形态”的问题。** 这块卡是推理卡，不是 GPU。

---

## 更现实的“hybrid”：让 GPU 走 traversal，让 Blackhole 做 denoise

如果你只是想要一个**真能跑起来、并且能讲出故事**的 hybrid demo，我建议按分工反着来：

| 阶段 | 谁做 | 理由 |
|---|---|---|
| 光栅化 / G-buffer / HZB / SSR+SSGI 遍历 | **GPU 或 CPU** | 这是有 TMU/L2/RT core 的机器的主场 |
| 时空降噪（à-trous / UNet）+ 时域累积 + 上采样 | **Blackhole** | 0.9–2 TFLOPS 的卷积 + 小 MLP，占用矩阵引擎不足 1% |

工程预算：

$$
\text{PCIe 往返} = \frac{2 \times \sim 20\text{ MB}}{64\text{ GB/s}} \approx 0.6\text{ ms}
$$

只传 noisy color 加降噪需要的少量 G-buffer 通道，而不是全 G-buffer。16.67 ms 预算里花 0.6 ms（3.6%）换一个 664 TFLOPS 的降噪器，而且降噪器的算力几乎可以无限堆叠；这才**真正利用了这张卡的架构优势**，同时完全绕开了它唯一不会做的事——随机访存。这也是目前唯一有商业意义的 Blackhole 图形路径。

---

## 给个明确建议

- **把 “1080p60 原生 + 半分辨率 SST + 1spp + 轻量 denoiser” 当作 pitch 去立项**：数学上站得住，但要预期最后交付的是 **30-45 fps 的手调 demo**，而不是稳定的 60。
- **要冲 60，砍这三样**：SST 降到 $720\times405$（1/3 像素）、SSGI 只跑 0.25 spp、HZB 只到 mip3（放弃大步长跳级）。这样余量立刻回到 $3\times$。
- **不要试图做 BVH。** 一次都不要。这块卡上 BVH 遍历是纯粹的亏损，而 SDF/voxel 的 GI（180 MB SRAM 可以塞下 $256^3$ 的 fp16 SDF，或 $128^3\times8$ch 的辐照度体）才是这张卡的“正确解法”：固定长度、全相干、SRAM 本地、零 NoC。用 SDF 做 diffuse GI，用 SSR 做 specular，这个分工比纯 SSR 更适合 Blackhole。
- **先做个最小验证**：只做“HZB 构建 + 单 tap 随机读压力测试”，量出**你实际能拿到多少个相关 NoC 事务/s**。这一个数字就能决定整个项目是可以继续做下去，还是整个 idea 不可行，比任何估算都准。
