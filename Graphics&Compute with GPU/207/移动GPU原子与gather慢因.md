# 移动GPU原子与gather慢因

## 🧑‍💻 User

说起来mobile gpu是不是原子操作/gather/scatter这种都很慢来着

---
## 😀 默认助手 (7)

## 短答

是，但要分清“慢”的两层原因：

1. **原子操作本身**：移动 GPU 的原子单元吞吐低，而且对**同一地址的冲突**极其敏感；另外 fp16/fp32/64 位原子支持普遍不完整。
2. **gather/scatter 本身**：真正的问题是**局部性差导致缓存全部失效、直接落到 LPDDR**。移动 GPU 的 L2 只有几 MB 甚至 1MB 量级，桌面那边几十 MB 的 L2 把这类问题基本挡住了；gather/scatter 在移动端就直接表现为访问 DRAM。

所以结论：**它是真的慢，但主要原因是“并发度不足 + 带宽和缓存太小”，而不只是“原子指令贵”这一条**；这意味着对策也主要是“减少访存并发度”——用 subgroup 归约、threadgroup 私有化、分块分箱，而不是只想着“少用 atomic”。

---

## 一、原子操作：慢在哪

**冲突串行化。** 所有全局原子都在 L2 完成 read-modify-write。地址不冲突时可以流水化，吞吐基本取决于 L2 的原子单元；但只要一堆线程敲同一个计数器（比如 `atomicAdd(counter, 1)` 做 append），就直接退化成串行。移动 SoC 的这块单元规模本来就小，绝对延迟又高（600MHz~1GHz 的核心对上 LPDDR 的几百 cycle），所以同等冲突度下比桌面惨得多。

**延迟隐藏能力不足。** 移动 GPU 每个 SIMD 的寄存器堆和在飞 wave 数都紧，线程/波前数少，一旦原子 stall 就没别的东西填。桌面可以靠 60+ warp 把延迟掩盖掉，移动端填不满。

**格式支持是常被忽略的问题：**
- `atomicAdd` 基本只有整型好用，`float` 需要 `VK_EXT_shader_atomic_float`，移动端支持很零散；
- `half` 原子基本没有，被提升成 fp32 或走 CAS；
- 64 位原子在移动上基本别想。

**“上次用原子做 decoupled look-back 那套”？在移动端通常要换成分块的多 pass 方案。**

---
## 二、gather / scatter：本质是访存局部性

- **小 L2 + 高延迟 DRAM**：桌面 40–96MB 的 L2 能把“半随机”访问吃掉一大半，移动端 0.5–4MB 直接失效。这是两者体感差距的最大来源。
- **图像压缩会被打断**：Arm 的 AFBC、高通的 GMEM 相关压缩，遇到无规律的写会失去压缩收益，带宽瞬间翻倍——移动端带宽是最贵的资源。
- **TBDR 的代价**：往任意 image 里 scatter，会触发 tile resolve / mid-render flush；而 TBDR 里“正常渲染”的读写几乎是免费的（tile memory、framebuffer fetch、subpass、`pixel_local_storage`）。**scatter 打破了 TBDR 最大的优势。**
- **小 warp 的合并效率**：Mali Valhall 是 16 宽 warp，Adreno 是 wave64。16 条 lane 各摸一条 cache line 就是 16 次 transaction，跟桌面一样是 16 次，但每 SIMD 能挂的 in-flight 请求更少，抗不住。
- **非一致描述符索引（bindless）**：Mali 上非 uniform 的 sampler/texture 索引历史上是模拟实现（switch over descriptor table），代价很高；Adreno 好一些。这块的“gather 慢”跟缓存无关，纯粹是硬件不支持。所以跨平台别默认 bindless 免费。

<details>
<summary><b>厂商横向差异（点开）</b></summary>

| | 原子 | gather/scatter | 备注 |
|---|---|---|---|
| **Mali (Arm)** | 中等，冲突敏感 | 偏弱 | Valhall 16 宽 warp；非 uniform 描述符索引代价高；shuffle 效率好，适合 subgroup 归约 |
| **Adreno (高通)** | 较好 | 较宽容 | wave64；bindless/非一致索引支持较好；FlexRender / GMEM 让片上工作很划算 |
| **Apple GPU** | 相对最好 | 中等 | TBDR + imageblock，片上工作极划算；有较大的 system level cache，CPU-GPU 共享；但 A 系列仍是 LPDDR 带宽受限 |
| **PowerVR** | 偏弱 | 偏弱 | 纯 TBDR，通用 compute 的 scatter 最不友好 |

Apple M 系列能跑一些桌面式的原子算法，A 系列 / Mali 中低端就别照搬。

</details>

---

## 三、实际怎么写（按收益排序）

**1. subgroup 归约代替 atomic。** 这是最大的一笔：`subgroupAdd` 是硬件 shuffle，几乎免费；跨 subgroup 才付一次原子。别写“每个线程都 atomicAdd 到全局”。

```glsl
// 反例：warp 内 32 个线程敲同一个地址
atomicAdd(globalSum, v);

// 正例：两级归约
float s = subgroupAdd(v);
if (subgroupElect()) atomicAdd(globalSum, s);
```

**2. threadgroup 私有化 + 每组一次全局原子。** shared memory 在 shader core 里，是 SRAM，原子便宜到可以忽略。

**3. 直方图 / append 用“分块私有化再合并”。** 每个 workgroup 或每个 tile 一份私有计数，最后 merge。append buffer 不要抢一个 counter；可以用 prefix sum 先分配 slot，或者按 tile 分桶。

**4. 让 scatter 变成 coalesced：tile binning。** 先按屏幕 tile / 空间块分箱，再按箱处理，把随机写变成顺序写。移动端的 deferred/forward+ 光照 culling 基本都这么做——这是移动图形里最经典的一招。

**5. 尽量待在片上。** subpass + `GL_EXT_shader_pixel_local_storage`、framebuffer fetch、`VK_QCOM_tile_memory_heap`；能当 tile memory 用的数据别绕到 global 再原子累加。

**6. 宁可算，不要读。** 移动 GPU 的 ALU 相对富余、带宽极紧张，所以“重算出坐标 / 重算矩阵”经常比“gather 一张查表”快。这是跟桌面相反的直觉。

**7. 数据布局。** SoA 而非 AoS，128-bit 对齐，用向量化 load 少发 transaction；gather 的索引列表预先按 locality 排序。

---

## 四、什么时候其实不用怕

- 原子**地址不冲突**（比如每个像素/每个线程独占一个槽位）时，现代旗舰（Adreno 7xx、Mali-G715、A17/M 系）的原子吞吐已经够用了，别为它改架构。
- 数据量小、能留在 L2 的工作集（比如几百 KB 的 work buffer）——尤其是所有 pass 连续处理同一块 buffer 时，原子其实很划算。
- 真正需要警惕的是：**同一地址的高冲突原子**、**跨 tile 的随机写**、**大工作集的随机 gather**。先 profile 再优化，别一看到 atomic 就条件反射。

一句话：**移动端的性能瓶颈主要取决于“随机访问”带来的成本，而不在于“原子操作”本身；原子之所以显得慢，很多时候也是因为它制造了随机访问。**

---
## 🧑‍💻 User

还有 apple/高通/arm/powervr编程指南里面是怎么优化这套东西的

---
## 😀 默认助手 (7)

## 前提

以下是我对四家官方最佳实践文档的归纳（Arm *GPU Best Practices Developer Guide*、高通 *Adreno GPU Developer Guide*、Apple *Metal Best Practices Guide* + WWDC 相应 session、Imagination *PowerVR Performance Recommendations*）。名字和 API 都是真的，具体条目以最新版本为准 —— 这些文档更新节奏不一。

四家的**总原则惊人地一致**，一句话版本：

> **能把数据留在片上就别出去；要出去就别随机。**

---

## Arm (Mali) —— 最强调"uniform 性"

Arm 的指导在这四家里最"抠指令级"，因为 Valhall 有独立于向量单元的**标量单元**（uniform datapath）。

对原子/归约：
- 明确写**全局原子昂贵，用 workgroup 内 local memory 归约，每个 workgroup 只做一次全局原子**。这是 Arm 文档里反复出现的标准句式。
- 明确写**避免高竞争地址**；直方图这类必须用 per-workgroup 私有缓冲 + 第二遍合并。
- Valhall 上有硬件 warp shuffle，**推荐 `subgroupAdd` / `subgroupBallot` 等子组操作替代 shared memory 归约**（Bifrost 上 shuffle 弱一些，所以老代码常见 shared 版）。

对 gather/scatter，Arm 的关注点跟别家不同，是**控制流和索引的一致性**：
- **非 uniform 的 texture/sampler 索引（bindless）在 Mali 上代价很高**，Arm 有专门文章讲这个。官方建议：**优先用 texture array（索引是 uniform 的）而不是 bindless**；必须非一致索引时按 descriptor 排序/批处理，或小规模 switch。
- **保持控制流 uniform**，让标量单元承担地址计算；分支导致的非一致索引会同时损失标量单元和合并效率。
- 16 宽 warp（Valhall），所以**手动向量化到 `vec4`/128-bit 非常值钱** —— 16 lane 各发一个 32-bit load 是 16 次 transaction，4 个 lane 发 vec4 就够填满。
- **SoA + 对齐**，减少 transaction 数。

对 TBDR 副作用：
- 别让随机写打掉 **AFBC**（Arm Frame Buffer Compression）和 **Transaction Elimination**；这俩是 Arm 靠压缩省带宽的核心手段，非单调写会让压缩收益归零。
- 别引发 **mid-render flush**（中途绑定/读取 render target）；用 subpass、`GL_ARM_shader_framebuffer_fetch`、`GL_EXT_shader_pixel_local_storage`、`VK_ARM_rasterization_order_attachment_access` 把累积留在 tile 里。

工具：Arm Performance Studio / Streamline + Mali Offline Compiler（后者会直接告诉你 register/cycle 成本，是查"这条 gather 有多贵"最直接的工具）。

---

## Qualcomm (Adreno) —— 最强调 GMEM 的边界

高通的指导风格是"系统级流水线优先"，对原子/随机访存的建议相对简短，但缓存模型是四家里最宽容的：Adreno 的 **uche**（统一 L1/L2）比较大，半随机访问的惩罚比 Mali 小，而且 **bindless / 非一致描述符索引支持好**，所以高通文档里反而有"用 bindless 减 draw call"的建议 —— 这在 Mali 上是反向建议。

对原子：
- 同样说"避免同地址竞争，优先 local memory 归约"；
- Adreno 有较完整的 atomic 支持（含 shader 内 atomic 到 buffer/image），实际可用度高于同代 Mali，但**别指望 float atomic 跨平台**。

对 TBDR 副作用（这块高通写得最细）：
- **GMEM 的 load/store op 是一等公民**：`VK_ATTACHMENT_LOAD_OP_DONT_CARE`、`vkCmdDiscardFramebuffer`/`GL_EXT_discard_framebuffer`、`VK_QCOM_render_pass_load/store`。默认 load 会白白把整张 RT 从 DRAM 搬进来 —— 这是移动端最常见的带宽浪费。
- **FlexRender** 取舍：Adreno 可以在 binning（走 GMEM）和 direct（直接渲到系统内存）之间选。**算力受限走 binning，带宽受限走 direct**；随机 scatter 到 RT 的场景有时 direct 更快，因为它绕开了 resolve。这条是四家里唯一把"scatter 到 RT 该怎么选模式"明说的。
- `GL_QCOM_shader_framebuffer_fetch_noncoherent`（省一次 RT 读）、新版 `VK_QCOM_tile_memory_heap` / `VK_QCOM_tile_shading` 让 compute 也能碰片上 tile memory —— 这是高通对"gather/scatter 想留片上"问题的直接回答。
- 通用项：避免 `glReadPixels`（同步 stall）、`glMapBufferRange` 带 `GL_MAP_UNSYNCHRONIZED_BIT`、UBO 优于散装 uniform、避免冗余状态切换。

工具：Snapdragon Profiler（能直接看到 GMEM 流量、atomic stall、L2 miss）。

---

## Apple —— 最激进地把片上内存做成通用能力

Apple 的文档（*Metal Best Practices Guide* + WWDC "Modern Rendering with Metal"、"Discover Metal enhancements" 等）在这件事上答案最"现代"，因为 A11 之后它把 TBDR 的片上内存开放成了**通用可编程资源**。

对归约/原子：
- **明确推荐 SIMD-group 函数替代原子**：`simd_sum`、`simd_prefix_exclusive_sum`、`simd_ballot`、`simd_shuffle_*`。
- **`simd_prefix_exclusive_sum` + `simd_ballot` 是 Apple 文档里的 stream compaction 标准写法** —— 正好是替代"`atomicAdd` 抢一个 append 计数器"的那个模式。这是四家里唯一把这条明确写成推荐路径的。
- 原子优先打在 `threadgroup` 地址空间；device 内存原子的建议是"SIMD 内先降，每组一次"。

对 gather/scatter：
- **`MTLStorageMode.memoryless`**：attachment 全程留在 tile memory，DRAM 流量为零。G-buffer 全 memoryless 是 Apple 上很常见的做法。
- **Imageblocks（A11+）**：让 fragment shader 在 tile 内拥有任意布局的临时存储 —— 这就是"把 scatter 限制在片上"的官方答案。
- **Raster order groups（A11+）**：给"顺序相关的累积"提供确定性顺序，**让原本必须用原子或 interlock 的可编程混合变回普通读写**。这条对"alpha 累积、多层累积"类算法几乎是专门设计的。
- Load/store action 默认 `dontCare`（别 load 你不用的东西）。
- 大 **system level cache** + CPU/GPU 统一内存，工作集能塞进缓存时半随机访问惩罚明显小 —— 这也是为什么 Apple 上"桌面式"算法移植成功率最高。

工具：Xcode Metal Debugger + GPU counters（有专门的 tile memory / bandwidth 计数器）。

---

## Imagination (PowerVR) —— 最强调"别叫醒被遮挡的像素"

PowerVR 是纯 TBDR 的祖师爷，文档里对原子/归约的论述最少（通用 compute 场景本来就不是它的主场），但对**破坏 TBDR 假设的惩罚**讲得最狠：

- **HSR（Hidden Surface Removal）是核心资产**。任何让 HSR 失效的操作都会让被遮挡的像素照样着色：**`discard`、alpha test、片元着色器里写 depth、alpha-to-coverage**。文档用大量篇幅讲这些"看起来免费其实炸带宽"的操作。随机 scatter 到 RT 同理 —— 它破坏了"先深度后着色"的整条前提。
- **Parameter Buffer 让 RT 读取免费**，`PVR_shader_framebuffer_fetch` 是这个思路的暴露；`EXT_shader_pixel_local_storage` 在 PowerVR 上也有实现。
- **USC 是 16 宽 SIMD**，建议保持高占用率、避免 divergence；mediump 是必须的。
- 三角形尽量**前到后排序**（喂给 HSR），避免过度绘制。
- 对 compute 的随机访存基本是"不建议"，文档倾向让你改用 vertex/texture fetch 路径。

工具：PVRTune（HSR 效率、overdraw、tile 相关计数器）。

---

## 横向对照

| | 归约的首选 | 片上存储的形态 | "random" 的官方态度 |
|---|---|---|---|
| **Arm** | shared → subgroup（Valhall） | tile memory + pixel local storage | 最悲观：非一致描述符索引单独写文章劝退 |
| **Qualcomm** | local memory + 少量原子 | GMEM（含 compute 的 tile heap） | 相对宽容，bindless 是推荐项 |
| **Apple** | `simd_*` 前缀和/归约 | memoryless + imageblock + ROG | 最乐观：给了通用片上工具，可以移植桌面算法 |
| **PowerVR** | （通用 compute 非重点） | Parameter Buffer + PLS | 最反对：破坏 HSR |

**四家完全一致的四条**（记住这四条就够用）：
1. 全局归约 = warp 内建 + 每组一次原子，别让每个线程都原子。
2. 工作集要能留在片上；transfer 能省则省（load/store op）。
3. 别打断 TBDR 的假设（中途 flush、discard、随机写 RT）。
4. 减少 transaction 数：向量化、SoA、对齐、让相邻 lane 摸相邻字节。

---

<details>
<summary><b>四家指南里基本没写、但实际会坑到你的（点开）</b></summary>

- **float/fp16 原子的可移植性**：`VK_EXT_shader_atomic_float` 在移动端支持极零散，`half` 原子基本不存在。所有指南都假设你只在整型上做原子，但实际工程里第一反应就是 `atomicAdd(float*)`。**跨平台的安全做法是定点/整型累加或 bitcast + CAS**，这条得自己踩。
- **原子/散乱的性能模型不能只看指令数**：四家文档都偏"静态规则"，但真正的 cliff 来自**工作集 vs L2 容量**。同样一段 gather，工作集 300KB 和 30MB 是两个世界。所以**先测工作集，再看代码**。
- **指南的老化**：Arm 的很多"原子很贵"的结论来自 Midgard/Bifrost 时代，Valhall / 5th Gen 已明显改善；PowerVR 的建议对它的通用 compute 产品线（如果有）参考价值有限。**看到"避免原子"这类绝对化建议时，先确认是哪代架构**。
- **subgroup 的语义差异**：`subgroupAdd` 的 subgroup 大小在 Mali 是 16、Adreno 是 64、Apple 是 32（simdgroup）、桌面 NVIDIA 32 / AMD 64。**依赖固定大小的算法跨平台会静默变慢或出错**，要用 `subgroupSize` 运行时判断。

</details>

---

**一句话总结四家的共识分歧线**：Arm 和 PowerVR 让你**绕开**随机访问（因为硬件不擅长，且会破坏压缩/HSR），Apple 和 Qualcomm 给了你**在片上做随机访问**的工具（imageblock / tile heap），所以前者倾向"改算法结构"，后者倾向"改数据落点"。
