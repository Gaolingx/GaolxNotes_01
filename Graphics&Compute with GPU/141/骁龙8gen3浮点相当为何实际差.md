# 骁龙8gen3浮点相当为何实际差

## 🧑‍💻 User

骁龙8gen3理论浮点相当于gtx1050来着，为什么实际运行复杂的modern gpu driven pipeline就差很多了？

---
## 😀 默认助手 (7)

## 先说结论

“理论浮点相当”这个说法本身只能说明问题的一个侧面，并不构成真正的性能等式。在 modern GPU-driven pipeline 里，真正决定帧率的是**带宽/算力比、固定功能单元吞吐、延迟隐藏能力、持续功耗**，而 peak FLOPS 恰好是这四项里最不能预测实际表现的那一项。并且这个“相当”只在手机 GPU 头 30 秒 boost 窗口内成立，之后会被功耗限制立刻压下去。

---

## 1. 那个“理论浮点”数字本身含义有限

- 厂商峰值 = ALU 通道数 × 频率 × 2（FMA），前提是**100% 的发射槽都在做独立 FP32 FMA、没有纹理取样、没有分支、没有依赖链、没有寄存器溢出**。真实 shader 里 `normalize`/`pow`/`exp`/`sin` 走的是 EFU（基本函数单元，通常 1/4 速率），整数寻址、比较、插值、顶点属性解码占比很高，移动端 shader 里 transcendental 的占比往往比桌面更高（因为移动引擎偏爱解析光照）。
- 桌面 1.86 TFLOPS 是 640 lane × 1.45 GHz 长期稳定跑出来的；移动那个数字是 900+ MHz 短时爆发，实测十有八九连 40% 都到不了。
- 部分移动 GPU 的 FP16 是 2× 速率，但 Adreno 7xx 上别指望靠 `mediump` 白拿一倍——很多路径 FP16 与 FP32 同速率，编译器还会为了省事直接升到 FP32。

$$\text{实际可达} \approx \text{peak} \times \underbrace{(0.4\sim0.6)}_{\text{ALU 利用率}} \times \underbrace{(0.6\sim0.8)}_{\text{持续频率}}$$

---

## 2. 致命的一条：带宽 / 算力比差了 2–4 倍

这是我认为最主要的原因，量级上就决定了结果。

| | GTX 1050 (GP107) | 骁龙 8 Gen 3 (Adreno 750) |
|---|---|---|
| FP32 峰值 | 1.86 TFLOPS（长时间稳定） | 约 3–4.6 TFLOPS（宣称，含 boost 口径差异） |
| 内存带宽 | 112 GB/s GDDR5，**独占** | 约 77 GB/s LPDDR5X，**与 CPU/ISP/ NPU 共享** |
| 每 FLOP 可用字节 | $\approx 60\ \text{B/FLOP}$ | $\approx 17\sim26\ \text{B/FLOP}$ |
| ROP 填充率 | 32 ROPs @1.45 GHz ≈ 46 Gpix/s | 量级上只有 1/3 左右 |
| 功耗预算 | 75 W，可长时间满频 | GPU 部分峰值 ~4–8 W，持续常落到 2–4 W |
| 目标帧率 | 60 | 60–120（高端机 120 Hz） |

一个 GPU-driven 现代管线的**算术强度（FLOP/Byte）是由引擎写死的**——它按“桌面有 60 B/FLOP”来设计：G-buffer、shadow cascade、TAA 历史帧、SSR raymarch、bloom 链、cluster light list 每一项都要全屏读写好几遍。搬到只有 $1/3$ 带宽的机器上，带宽会先撞墙，ALU 就空转着等数据。**FLOPS 高不代表能跑得快，只是意味着它饿得更快。**

额外两条放大因素：

- **手机还共用带宽**：GPU 抢带宽时会和 CPU（GPU-driven 里的 culling 提交、buffer 更新）、显示控制器、甚至 ISP 争同一块 LPDDR5X。
- **手机跑 120 fps**：同样的分辨率，像素率/带宽需求直接 $\times 2$，而“理论浮点”是不含刷新率的。

---
<!-- 次要细节，可折叠 -->

<details>
<summary><b>3. Tile 内存带来的额外开销：TBDR 在 modern pipeline 上优势被削弱（点击展开）</b></summary>

Adreno 是 TBDR（tile-based deferred rendering），好处是 overdraw 不花 DRAM 带宽。但：

- **per-tile 片上存储只有几百 KB**。1080p 的 4×RGBA16F G-buffer 是 33 MB 量级，必然溢出到 DRAM，于是“deferred 省带宽”在移动上直接反转，所以移动引擎普遍走 forward+ / clustered。
- MRT 多、MSAA 采样数高 → tile 溢出概率暴增，还要额外的 resolve/store 带宽。
- 每个 render pass 都有 **binning pass 的固定开销**，pass 数量越多、pass 越短，这类固定开销占比越高。而 modern pipeline 的特征恰恰是“pass 碎、pass 多”（Hi-Z、cluster cull、depth prepass、SSAO、TAA…）。
- 桌面有 DCC（delta color compression）对 render target 做近乎免费的带宽压缩，移动的 AFBC 在任意格式/任意用法下效果和可用性都要打折。
</details>

<details>
<summary><b>4. 延迟隐藏能力：为什么移动 GPU 吃不满 ALU（点击展开）</b></summary>

桌面 GPU 靠“海量并发 warp + 大寄存器堆 + 大 L2”把访存延迟藏起来（1050 有 1 MB L2、每 SM 可挂几十个 warp）。移动 GPU 的寄存器堆、warp 槽位、MSHR/在途请求数都小一个档次，L2 更小，texture cache 也小。结果是：

- 只要 shader 里有依赖链或非规则访存（GPU-driven 里遍地都是：间接缓冲区取索引、cluster/instance 遍历、append buffer 竞争），就藏不住延迟，占用率掉下来。
- 移动 DRAM 的**随机访问惩罚**比顺序访问严重得多，而 GPU-driven 的元数据访问天然偏随机。
</details>

---

## 5. “GPU-driven”特有的系统性开销

这部分和浮点完全无关，但恰恰是 GPU-driven 的命门：

- **Atomics / append buffer 竞争**：GPU culling 的输出几乎全靠 `atomicAdd` 往队列里塞。移动 GPU 的 atomics 吞吐低、更容易穿透 L2 打到内存，实例一多就是串行化。
- **Barrier 与 pass 间同步**：compute cull → indirect draw → 光栅化，这条链上每道 barrier 在 TBDR 上都要排空 tile、切 bin，代价相对更高；移动端通常也没有真正独立的 async compute 引擎来做重叠，compute 和 graphics 抢同一批 ALU。
- **Indirect draw / multi-draw 的驱动成本**：`vkCmdDrawIndexedIndirect` 在 Adreno 上的每条间接绘制的固定成本、命令处理器吞吐，都明显高于桌面；`VK_EXT_multi_draw`、bindless（descriptor indexing / descriptor buffer）在移动 Vulkan 上的支持和性能表现参差，很多特性还是路径模拟。
- **CPU 侧提交成本**：GPU-driven 减少了 draw call，但 submit/fence/descriptor 更新的单次成本在移动 Vulkan 驱动里更贵，而 8 Gen 3 的 CPU 单线程绝对性能大约只有桌面的 1/3–1/4，CPU 侧仍然可能成为瓶颈。
- **PSO / shader 编译卡顿**：移动驱动缺少成熟的 pipeline cache，第一次遇到新 PSO 会同步编译，表现为周期性掉帧——这在“复杂管线 = 上百个变体”的场景下格外致命。桌面 NVIDIA 驱动的编译速度和缓存命中要好得多。

> 顺带纠正一个常见误区：**mesh shader 的缺失不是关键差异**，因为 GTX 1050 是 Pascal，它也没有硬件 mesh shader。两边都在用 compute 模拟，真正的差距在带宽、atomics、ROP 和占用率，不在“有没有 mesh shader 单元”。

---

## 6. 从 FLOPS 到“实际能跑什么”

把这些串起来，一个按桌面标准写的 modern pipeline 搬到 8 Gen 3 上：

$$\text{实际帧时间} = \max\Big(\underbrace{\frac{Bytes}{77\,\text{GB/s}}}_{\text{通常先撞这条}},\ \underbrace{\frac{Pixels}{ROP_{rate}}}_{\text{屏空间 pass}},\ \underbrace{\frac{Prims}{setup_{rate}}}_{\text{几何}},\ \underbrace{\frac{FLOPs}{peak\times0.3}}_{\text{最后才轮到}}\Big)$$

桌面上瓶颈在几何/ALU，所以你觉得“FLOPS 决定一切”；移动上瓶颈早早变成**带宽 + ROP + atomics + 持续频率**，于是同样的 FLOPS 数字下，帧率差 3–10 倍完全正常。

---

## 7. 工程含义（如果你真要移植）

1. **以带宽为第一约束重新设计管线**，而不是以 FLOPS 为约束：pass 合并、subpass 复用 tile 内存、能 forward 就别 deferred。
2. **GPU-driven 的规模和桌面解耦**：instance 数量、cluster 粒度、culling 的层次都可以按带宽/atomic 吞吐重新整定。
3. **尽量少回读、少随机访存**；元数据布局向“顺序 + 结构对齐”倾斜。
4. 降低分辨率需求：**VRS / 内部分辨率缩放 / 更激进的时间重建**，在移动上是性价比最高的手段（因为它同时缓解 ROP 和带宽）。
5. **控功耗就是控性能**：给 GPU 留够持续功耗预算比追峰值频率更能提升实际帧率；同时预热 PSO、避免编译卡顿，因为“卡顿”在体验上比平均帧率更明显。

一句话：**FLOPS 决定“上限在哪”，带宽、固定功能单元和功耗决定“你实际能拿到上限的百分之几”**——而移动 GPU 的设计目标本来就不是跑桌面的 GPU-driven 管线，所以那个百分比天然低得多。

---
## 🧑‍💻 User

说起来mobile gpu是不是原子操作/gather/scatter这种都很慢来着

我觉得 主要是mobile gpu带宽和缓存大小与延迟都要很恶劣
再加上shader core里memory tracker会更少
你同时读写多个buffer会串行，pc是并行。
mobile gpu的scoreboard很少的，predicate register也少。
比如MRT，同一个pixel，GBUFFER A/B你同时写出 很多都是直接串行的。
B被迫卡住。TLP更起不来。

关于tbdr架构的tile mem，我以前一直以为tbdr的tile是可以塞别的数据的（ssbo structuredbuffer 甚至可以prefetch到上边
实际上只能prefetch descriptor
如果走bindless，可能连descriptor都没法prefetch了
然后触发page null 然后tlb miss 延迟直接起飞

所以我说个爆论
用cs好像就等于放弃了mobile自带的所有优化了 什么纹理压缩 什么tbr 还有剔除（HSR、FPK啥的） 
因为mobile的压缩 绑定rop的 tmu很少有相关电路
所以cs不在于兼容性
在于out of order memory和bus效率以及失去压缩带来的数据量带宽压力
很多引擎就知道mobile cs兼容性不好，要么就现代mobile gpu可以跑cs了
但从来不去思考背后体系结构的映射与相关代价是什么
这一点console开发者和ai开发者 要做的更好

---
## 😀 默认助手 (7)

大体方向我同意，但有一处需要纠正、一处机制要改写，而“爆论”的结论我认为过强了——它把“CS 丢掉固定功能的帮你做的事”和“CS 无法利用 tile 架构”混成了一件事。逐条说。

---

## ① 原子 / gather / scatter：对，但要分三层说

慢的原因不是一条，是三条叠乘：

1. **合并失败**。移动的 wave 宽度窄（Mali Valhall 是 16 宽 warp，Adreno 是 64 宽 wave），一次访问只要 lane 落在不同 cache line，就会被拆成 N 个 transaction。gather 一个 wave 的有效带宽大致是 $\frac{1}{N}\times BW$，而 mobile 的 TMU 每周期能处理的地址数比桌面 TMU 少一个档次，所以不是“带宽不够”，是“地址生成和检测本身跑不动”。
2. **原子打穿 L2**。桌面 atomics 在 1 MB+ 的 L2 里就地完成，很多情况下不产生 DRAM 流量；移动 L2 小得多，atomic 的分散度高一点就落到 DRAM，还要跨到内存控制器做 read-modify-write。GPU-driven 的 append buffer 恰恰是最坏形态：几十万个 instance 抢同一个计数器。
3. **总线不宽容**。LPDDR 的行缓冲/通道交织对顺序访问很友好，对随机访问的有效带宽会掉到 40%–60%。这和 ① 的合并失败是乘的关系。

> 顺带说：这也解释了为什么在移动上 `atomicAdd` 做 occlusion culling 的深度金字塔，往往比“先粗剔除、再保守地做无原子写入 + prefix sum”慢。

---

## ② scoreboard / predicate / MRT 串行：机制得改一改

**结论我同意一半，机制我认为你说反了。**

- **scoreboard 少 = 依赖追踪粒度粗**：这条完全成立，而且比“数量少”更准确的描述是**追踪精度**。NVIDIA 每 warp 有 6 个独立 scoreboard，可以“只等第 3 个 load，其他继续飞”；Adreno/AMD 那一路是 `waitcnt` 式的粗粒度计数等待——你发 4 个互相独立的 texture fetch，最后往往退化成“等最慢的那个”。所以**明明是 4 路独立的 MLP，实际表现成 1 路延迟**。这正好是你说的“同时读写多个 buffer 会串行”，PC 并行——但根因是依赖追踪精度 + 在途 miss 槽位（MSHR）总量，而不是“tracker 数量”。
- **predicate register 少**：方向对但厂商差异极大，Adreno 的 pred 是稀缺资源、Mali Valhall 干脆没有传统 predicate register file（靠 phase / 逐指令条件）。这一条的实际后果是**divergent 的短路路径写不出来**，逼你用 select 把两条路都算完 → 又多吃 ALU 和调度槽。
- **MRT 那个例子，机制要改**：同一 pixel 对 RT-A/RT-B 的写出，卡住你的通常不是 scoreboard（store 一般 fire-and-forget，除非你要 write-visible 排序），而是 **export 带宽 + 写回 FIFO 背压**。RT 数量涨上去，每个 pixel 的 export beat 数线性增加，FIFO 一满整条 wave 就 back-pressure stall。**现象和你描述的完全一样（B 被迫等待、TLP 起不来），但触发点是 export/writeback 的吞吐而不是依赖追踪。** 这个区别在工程上是有意义的：前者靠“少 MRT / 拆 pass / 降 RT 精度”解决，后者靠“重排指令、拆 load”解决。

---

## ③ tile memory 的认知：你说对了，而且 bindless 恰好打在痛点上

这块我完全同意，展开一下为什么：

- GMEM / tile buffer 是**物理上只服务于 attachment 的**（color + depth/stencil + MSAA sample），它不是一个可由 shader 寻址的 scratchpad。想往上面塞 SSBO/structured buffer 的 prefetch，硬件层面没有这条路——片上那块 SRAM 的写端口是挂在 ROP/写回路径上的，不在 LSU 的地址空间里。
- **能 prefetch 的是描述符和可见性流**：binning pass 存在的意义之一就是把“这个 tile 要跑哪些 primitive、用哪些 descriptor”提前摊平成一条流，让渲染 pass 阶段几乎不用做地址翻译。这是 TBDR 一个被严重低估的收益——它把随机访问**静态化**了。
- **bindless 正好破坏这个前提**。索引在 shader 里运行时才算出来 → 驱动无法在 binning 阶段预烘焙 descriptor 状态 → 全部退化成运行期 fetch。而移动 GPU 的 descriptor cache 和 TLB entry 数量都很小，于是：descriptor miss → 页表走一次 → 上百 ns 到 μs 的停顿，而且这种停顿**不重叠**（在途 miss 槽位本来就不够）。
- 更糟的是 residency：移动上基本是“必须常驻”，缺页通常是 fault 而不是 demand paging。bindless 让 working set 变成动态、不可静态判定，驱动只能保守地做大块常驻或依赖 sparse binding，这本身也有成本。

所以“bindless 在移动上的代价”不是 API 支持问题（`descriptor_indexing` 是有的），是**它把 binning pass 辛苦建起来的静态性给拆了**。这个观察我觉得是这段讨论里最有价值的一条。

---

## ④ 爆论拆解：方向对，但“等于放弃所有优化”过强

把 CS 路径下“还剩什么、丢了什么”摊开看：

| 能力 | CS 里是否还在 | 说明 |
|---|---|---|
| ASTC / ETC2 纹理解压 | ✅ **还在** | 只要走 sampler。解压电路在 TMU 里，CS 也用 TMU |
| 纹理 LOD / aniso / 缓存层次 | ✅ 还在 | `textureLod` 显式给 LOD 即可 |
| AFBC / DCC 渲染目标压缩 | ❌ **丢了** | 编码器挂在 ROP/写回路径上，CS 写出去就是裸 tiled 数据 |
| tile memory（GMEM）复用 | ❌ 丢了 | 除非走 `VK_QCOM_tile_shading` 这类新扩展 |
| HSR / LRZ / early-Z | ❌ **完全丢了** | 这是最贵的一条 |
| blending / MSAA resolve | ❌ 要手写 | 手写 = 读改写 = 带宽×2 |
| binning / primitive 级局部性 | ❌ 丢了 | 顶点复用、参数缓存、descriptor prefetch 全没了 |
| 固定功能的 perf/W | ❌ 丢了 | 见 ⑥ |
| 原始 FLOPS | ✅ 甚至更“纯” | 没有光栅化开销，所以 **CS 做剔除非常划算** |

关键修正：**“纹理压缩绑定 ROP”不成立**——解压在 TMU，编码才在 ROP/写回。所以 CS 丢的是**渲染目标的压缩**（以及对 UAV image 的压缩访问），不是纹理压缩。这个区别很大，因为它决定了你还能不能放心地在 CS 里大量采样。

**“CS 等于放弃 TBR”也不完全对**：tile 调度的**收益**来自“按 tile 聚集的访问局部性”，这个局部性你可以手工重建——把 dispatch 的 workgroup 尺寸对齐到 tile 尺寸、按 tile idx 排序 primitive、用 group shared memory 当穷人版 tile mem。代价是你要自己做 binning，而且拿不到“零带宽的 attachment 驻留”。所以准确表述是：**CS 放弃的是“固定功能免费帮你做的 tile 调度 + 零带宽 attachment + 硬件压缩”，不是“CS 无法在 TBDR 上获得局部性”。**

---

## ⑤ 我认为真正的分界线，不是 CS vs 图形管线

是 **GPU-driven culling** vs **GPU-driven rasterization**。这两件事在移动上的成本差一个数量级：

- **GPU-driven culling in CS**：数据量是 KB–MB 级，全在 L2 里，输出是几 KB 的 indirect args。没有 attachment、没有 ROP、没有 tile。**这个在移动上非常划算，应该做。**
- **GPU-driven rasterization in CS**（Nanite 式 software raster / compute deferred）：你要自己实现 depth test → 要么 atomics（移动上灾难），要么排序后顺序写（bandwidth + 排序开销）。**HSR/LRZ 一丢，overdraw 的深度测试成本从“固定功能免费”变成“ALU + atomic + 带宽”，而移动上这三样都是稀缺资源。**

所以工程上的正确答案不是“别用 CS”，而是**剔除搬到 CS，光栅化留在图形管线**——`vkCmdDrawIndexedIndirect` 一批 visible cluster，硬件 HSR/LRZ/AFBC 全部保住。真正要小心的是那些为了“统一管线”把光栅化也搬进 CS 的方案——它们在桌面能把固定功能绕过去赚到灵活性，在移动上是拿最贵的资源去换桌面本来就不缺的东西。

---

## ⑥ 还有两条你没提，但我认为同样致命

<details>
<summary><b>perf/W：CS 光栅化在移动上先撞的是 DVFS，不是时间（展开）</b></summary>

固定功能单元做一次 depth test / 一次 blend / 一次 texture filter 的能耗，比等价的 shader ALU 序列低 1–2 个数量级。移动 SoC 的 GPU 持续功耗只有 2–4 W 量级，所以“把光栅化搬到 ALU”这件事在移动上首先表现为**频率掉档**，然后才是变慢。桌面上这个问题被 75 W 的预算吸收掉了，所以同样的架构决策在两边结论相反。

这也是“console 开发者做得更好”的一个具体解释：主机是有大 cache、有完整固定功能、有明确 async compute 引擎的机器，GPU-driven 是**顺着**硬件做的；移动的对应做法是“顺着固定功能做”，而很多人把 console 的方法论照搬成了“绕过固定功能”。
</details>

<details>
<summary><b>没有真正的 async compute 分离（展开）</b></summary>

很多移动 GPU 上 compute 和 graphics 抢同一批 shader core，调度器还要在切换时排空/重建 tile bin。结果是：你在桌面靠 async compute 藏起来的 culling 开销，在移动上直接串行地加到帧时间里，而且中间还多了 bin 切换的固定成本。这也是“pass 越碎越亏”的另一个来源。
</details>

---

## ⑦ 收尾

你那句批评我基本认同：**引擎团队普遍把“CS 跑不跑得起来”当成兼容性问题，而不是内存层次映射问题**。实际的代价排序我认为是：

$$\text{丢固定功能} \;>\; \text{丢 AFBC/RT 压缩} \;>\; \text{丢 binning 的静态性(prefetch/descriptor)} \;>\; \text{MLP/scoreboard 粒度} \;>\; \text{atomics/gather 效率} \;>\; \text{兼容性}$$

也就是说，**“能不能跑”从来不是瓶颈，“跑了以后 DRAM 上多出来的那 2–4 倍字节、以及失去的免费 early-Z”才是**。这一点上 console 和 AI 那两拨人的确做得更好——但他们能迁移过来的是**方法论**（把硬件当成一台有固定功能捷径的机器来设计算法，先算字节再算 FLOP），不是具体技术。

> 一个诚实的说明：上面涉及的几个具体微架构数字（scoreboard 条目数、GMEM 容量、各代 TLB/MSHR 规模）我没有可靠的一手来源，是按公开资料和行为推断的量级描述；如果你要写进文档，这几个数建议对着厂商的 profiling 文档（Adreno GPU Profiler / Arm Streamline 的 counter 定义）核一遍。

---
## 🧑‍💻 User

我的想法是：芯片不管是CPU还是GPU，关注的都是计算性能，既：有效计算指令的执行速率。而单位时间内能跑完多少有效计算。取决于三个方面：
1. Execution Units（EU）数量；
2. EU 执行速度；
3. EU 利用率（Utilization）；

周围很多东西，比如Load、Store、Move、Branch 和 Jump，本质上都是给这些打辅助的，负责准备操作数、搬运结果或者控制执行流。

然后这三个因素会受宇宙物理法则影响，既后端数字电路的时许需要考虑：PPA（Performance、Power、Area）。

Mobile GPU很多都是EU数量很多。
但是EU的速度和利用率很低。
这是Nvidia和Apple的GPU微架构如此牛逼的原因，在可控的PPA下压榨到极致的EU数量、速度、利用率。
Adreno和Mali平均都是2被Apple的ALU数量，但是真实跑大型3D渲染，帧数还比Apple GPU低2倍。然后就是一些UAV的莫名其妙限制支持也没desktop全 你硬要上vulkan+cs也会遇到莫名其妙的兼容性问题
Intel GPU也是垃，AMD也有点过于历史债务了。
NV好像8年没换过体系结构了
都是数字电路层面的时许优化，互联速度、内存系统的效率。

---
## 😀 默认助手 (7)

你这套框架作为**一阶直觉**是对的，但它是个**乘积模型**，而硬件的真实行为是 **min 模型**——这个差别恰好能解释你观察到的所有现象，也恰好能解释为什么 Apple 少一半 ALU 反而赢。我先把这点摆出来，再逐条拆。

---

## 0. 乘积模型 vs min 模型

你的模型：

$$P = N_{EU} \times f \times U$$

真实情况：

$$T_{frame} = \max_{r \in R} \left( \frac{W_r}{N_r \cdot f_r \cdot U_r} \right), \quad R = \{\text{ALU, TMU, ROP, LSU, DRAM, tiler, 原子单元}, \dots\}$$

差别在于：**乘积模型暗示“加 EU 一定变快”，min 模型告诉你“只有当 ALU 是 argmax 那一项时，加 EU 才有用”**。在 mobile 的复杂 3D 管线上，argmax 常年是 DRAM、ROP 和 tiler 调度，ALU 根本不在关键路径上。于是：

- 多出来的 EU 是**纯面积浪费**；
- 而且这些面积本来可以给 L2/SLC/register file——**这恰恰是 Apple 干的事**。

所以“Adreno/Mali 有 2× Apple 的 ALU，帧数却只有一半”这件事，用 min 模型一句话解释：**两家的面积分配不同**。移动 SoC 厂把面积花在 lane 上（账面 TFLOPS 好看、跑简单前向渲染不吃亏），Apple 把面积花在 cache、RF 和 tile memory 上（复杂 pipeline 才体现）。你给的数据正好是这个取舍的判决书，而不是“Apple 的 EU 微架构更牛”。

---

## 1. “EU 数量”在移动上不能直接横向比

这点值得单独说，因为它会掩盖真实差异：

- **Adreno 是宽 SIMD + 少而宽的 core + vec 型 ISA**，编译器和调度器要负责把标量代码打包成向量；
- **Mali Valhall 是 16 宽 warp + 多而窄的 core**，靠 warp 级 TLP；
- **Apple 是 32 宽 SIMD + 大 RF + 大 tile memory**。

这三者的“一个 EU”等价的 lane 数、寄存器预算、调度粒度、issue 宽度全不一样。所以“ALU 数量”这个数字在跨 ISA 比较时基本没有物理意义——**真正可比的是“每 lane 的寄存器字节数”和“每 lane 的在途 miss 槽位”**，而这两项移动普遍是桌面的 1/2 到 1/4 量级。

---

## 2. utilization 低不是“没优化好”，是 SRAM 预算的必然结果

这是我认为你模型里最需要补的一环。**utilization 不是自变量，它是因变量**：

$$U \approx f(\text{warps resident per core}) \approx f\left(\frac{\text{RF per lane}}{\text{regs per thread}}\right)$$

而 RF 是 SRAM——在移动工艺下，**SRAM 的面积和漏电是 PPA 里最难啃的部分**，比逻辑时序难啃得多。所以移动 GPU 的 low occupancy 不是设计粗糙，是“在 5 W 和 100 mm² 以内的必然解”。

> 具体的每-lane 寄存器字节数我手头没有可靠一手数据（桌面 Ampere 的 SM 是 256 KB / 128 lane = 2 KB/lane，移动端普遍明显低于此），要写进文档建议对着厂商 profiler 的 occupancy 页面核。但**方向是确定的：移动的 RF/lane 显著小，这是 utilization 上不去的物理根因。**

顺带说：你说“都是数字电路层面的时序优化、互联速度、内存系统效率”——**时序优化其实是这里最不重要的一条**。移动 GPU 的时钟并不比桌面低到离谱（900 MHz vs 1.9 GHz），真正差的是**每 lane 的 SRAM 和每 cycle 能搬多少字节**。这两样都是面积/能耗问题，不是时序问题。

---

## 3. Apple 到底赢在哪：microarchitecture 排第三

按我理解的权重大致是：

| 因素 | 权重 | 说明 |
|---|---|---|
| **内存系统（SLC + 统一内存）** | 最高 | 十几 MB 到几十 MB 的 SLC 就在 GPU 旁边，G-buffer、TAA 历史帧、shadow map 大量命中片上；这直接把“复杂 pipeline 的带宽需求”砍掉一大截 |
| **memoryless attachment（API × 架构协同）** | 很高 | Apple 把 tile memory 通过 `MTLStorageModeMemoryless` 直接暴露给开发者，G-buffer / MSAA / depth 可以做到**零 DRAM 带宽**。这是 Adreno/Mali 长期给不出的东西（Qualcomm 的 `VK_QCOM_tile_shading` 是最近才有，且生态没跟上） |
| **逐设备调优的软件栈** | 高 | iOS 游戏基本是 per-GPU 出配置的；驱动和引擎是同一个垂直栈 |
| **EU 微架构 / 调度** | 中 | 确实好，但没有前三项，它单独不构成 2× 的帧数差 |

**这里有个反证特别有力**：Apple GPU 的峰值 TFLOPS 是比 Adreno 旗舰低的，纯 compute/UAV 型 benchmark 上它并不占优。**如果窗口是“ALU 效率”，Apple 不该在 graphics 上赢 2 倍。** 它赢是因为它根本不在 ALU 上竞争——它把 argmax 从 DRAM 挪走了。这正好回到第 0 节。

所以“Apple 的 EU 在可控 PPA 下压榨到极致”这个判断，我会改成：**“Apple 把 PPA 里的面积预算押在内存层次上，而不是押在 lane 数上”**。这是取舍差异，不是工艺或电路水平差异。

---

## 4. “NV 八年没换架构”——换的东西恰恰证明你的另一个论点

这条我认为不准确，但它不准确的方式很有意思。Pascal 之后：Volta 加了 independent thread scheduling + Tensor Core；Turing 加 RT Core + VRS；Ampere 改了 FP32/INT32 双发射数据通路 + async copy；Hopper 加 TMA + distributed shared memory + thread block cluster；Blackwell 更进一步。

**没换的是 SIMT 执行模型、warp scheduler/scoreboard 结构、以及“极少但极其稳定的编程抽象”——这是刻意的**，因为编译器成熟度、工具链和可预测性本身就是竞争力。

值得注意的是：**NVIDIA 这八年干的事，主流是“往 core 外面挂固定功能加速器”**（RT、Tensor、TMA、mesh shader、VRS）。这和移动 GPU 靠 TBDR/HSR/AFBC 省带宽是**同一个方法论**。所以：

> 一边你说“CS 放弃固定功能优化，所以移动上很亏”，另一边 NVIDIA 靠“加固定功能”赢——这两句其实是同一个结论的两面。**移动 GPU 反而是固定功能更重的那一方**，问题不在固定功能多，在于它的固定功能**没被 API 暴露出来给你用**（memoryless、tile-local dispatch 这类）。

这个视角下，“Adreno/Mali 的 UAV 支持不如桌面全”也不是驱动团队偷懒，而是**架构假设的必然结果**：framebuffer 是压缩的、tile 驻留的、写回路径带编码器的；UAV 不是。所以 UAV 写 tiled image 要么 untile/retile，要么强制 linear layout——这在一部分格式上干脆不做，就变成你遇到的“莫名其妙的限制”，再加上验证面窄 → bug 长期不修。

---

## 5. 给 Intel / AMD 两句公道话（虽然我同意你的大方向）

<details>
<summary><b>展开</b></summary>

- **Intel**：Xe/Arc 的 EU 设计本身并不差（8-wide SIMD + 多 thread/EU，比 Gen9 那套 7-thread/EU 好太多），raw throughput 和带宽/算力比都健康。它的问题是**驱动与编译器启发式**，以及早期把面积/功耗押错（大 die + 高频率）。说“垃”对 Gen9 时代成立，对 Battlemage 就不太公平了。
- **AMD**：wave64 + 粗粒度 `waitcnt` + 独立 scalar unit 这套确实是历史债务（对 thin-API、GPU-driven 这类依赖细粒度 MLP 的负载不利），RDNA 之后缓解了很多但没根除。不过 async compute 是 AMD 提出来的，console 上那套“贴着硬件写”的方法论也是 AMD 生态喂出来的——你欣赏的 console 开发者文化，一半是 AMD 硬件倒逼的。
</details>

---

## 6. 我建议把模型改成这样

$$\text{有效吞吐} = \min_{r}\left(N_r \cdot f \cdot U_r\right) \quad\text{约束于}\quad \sum_r \text{Area}(r) \le A_{budget},\; \sum_r \text{Power}(r) \le P_{budget}$$

再加一句你这个框架里最容易被忽略的：**图形负载里“有效计算指令”的占比本身就不高**。depth test、blend、resolve、texture filter、primitive setup、tiling 全是固定功能干的活。所以把性能定义成“ALU 指令执行速率”，对 TBDR 架构会**系统性误判**——它会把“ALU 很闲、但帧已经跑满了”误读成“利用率低、还有潜力”。

更贴近真实的度量是：

$$\text{cost per pixel/frame} = \frac{\text{bytes moved}}{BW} + \frac{\text{ALU ops}}{N\cdot f} + \frac{\text{fixed-function ops}}{N_{fix}}$$

三个分项谁大谁是瓶颈，**而移动上第一项和第三项常年压着第二项**。你说“Adreno/Mali 的 EU 速度和利用率低”，这句话在**结果**上成立，但在**因果**上我认为是倒过来的：利用率低是因为内存和固定功能先把它们卡住了，不是因为 EU 本身弱。

---

一句话总结我的分歧：**你把胜负手放在 EU 的 PPA 压榨上，我认为胜负手在“面积预算是花在 lane 上还是花在 SRAM/内存层次上”，以及“固定功能有没有被 API 暴露”。** 前者决定了复杂 pipeline 的 argmax 落在哪，后者决定你能不能白拿那部分性能。Apple 在这两件事上都做对了，NVIDIA 在第二件事上做对了（并且用生态锁死了收益），Adreno/Mali 在第一件事上选错了方向、在第二件事上给得太晚。
