# bindless性能陷阱解析

## 🧑‍💻 User

说起来，bindless性能太差，别说mobile，在pc上也一样，你知道是为什么吗

---
## 😀 默认助手 (7)

你的观察方向是对的，但结论要修正一下：**bindless 本身并不慢，它是一笔“用 GPU 换 CPU”的交易；一旦进入 GPU-bound（PC 4K、移动端几乎永远），这笔交易就纯亏。** 你说的“PC 上也一样”，根源是 PC 上这一帧本来就 GPU-bound，因此你只付 GPU 侧的代价，收不到 CPU 侧的收益。

下面是结构性原因。

## 核心：把“绑定期已知的常量”换成了“运行期的内存依赖加载”

GPU 上所有纹理和采样器的快路径，都建立在一个前提上：**描述符在 shader 跑起来之前就已经躺在小 cache 或固定功能寄存器里**。draw 建立时驱动和硬件一次性预取，shader 里一条 `TEX` 直接发出去。

bindless 把这个前提拆了。每次访问变成一条串行依赖链：

$$T_{access} = T_{desc\_load} + T_{translate} + T_{data}$$

从 index 算起，先到 descriptor heap 取描述符（一次 VRAM/L2 访问），拿到 64-bit GPU VA，再做地址翻译（TLB/页表），最后才发真正的采样。**问题不在带宽，在于延迟乘以非一致访问次数**：每个 lane 各追一次，就在 wave 里叠加。

```hlsl
// 静态：描述符是常量，编译器全程可见
Texture2D t : register(t0);
float4 c = t.Sample(s, uv);          // 一条 TEX

// bindless：每次访问自带一段变长延迟
Texture2D heap[] : register(t0, space0);
uint idx = mat.texIndex;             // 依赖
Texture2D t = heap[idx];             // 描述符加载
float4 c = t.Sample(sampHeap[mat.sampIdx], uv);  // 采样器状态还要运行时 setup
```

## 更糟的是，材质系统天然变成多级指针追逐

静态绑定时代，一个像素拿一个 texel 的链条长度是 0～1 次内存访问。bindless 材质系统通常是：

```text
pixel → materialID → material CB 读 texIdx → descriptor heap 读描述符
      → VA 翻译 → texel
```

**四次依赖的内存访问，才换一个 texel。** 这是实测里最常被低估的一块，因为你没法靠 cache 掩盖：这是 pointer chasing，不是 streaming。

## 绑定期的特化全部作废

- **格式/类型**：静态绑定时编译器知道是 `UNORM8` 还是 `FLOAT32`、sRGB 与否，能选固定功能转换路径；bindless 下 format 在描述符里，只能生成通用 typed load，甚至退化成手工解包。
- **尺寸/维度**：静态绑定可以把 texture size 当常量做循环上界、边界钳制；现在只能运行时读。
- **采样器**：滤波模式、寻址、LOD bias 全在描述符里。动态采样器索引意味着 texture unit 每次都要重新配置采样状态，aniso 尤其贵。
- **别名**：编译器无法证明两个描述符不 alias，于是不能 hoist、不能合并 load。
- **驻留**：静态绑定下驱动可以保证“这几个资源一定驻留”；一张几千项的大表里大量是空描述符、未驻留资源，硬件没有“整表驻留”的保证，OOB 和空描述符只能走 fallback。

## 非一致索引 = 发散，这是实测最大的一块

per-pixel 或 per-lane 不同 index 的时候：

- wave 内 N 个不同描述符，纹理流水线通常只能按“同一描述符的 lane 合并”处理，描述符不同就拆成多次 issue；**采样器状态不同更糟**。
- `NonUniformResourceIndex` 等于告诉编译器“这是发散的”，向量化、标量化循环、uniform 分析全部作废。
- 结果：4 个材质混在一个 wave 里，纹理流水线占用 4 倍。

注意，即使 index 是 uniform（整个 draw 一个），也只省掉了发散，上面那些延迟和特化损失一分不少。

## 局部性崩塌

- **Descriptor cache 很小**（量级上是几十个 entry）。静态绑定天然把工作集约束在“这个 draw 用的那几张”；bindless 鼓励“一张表塞几千张”，descriptor cache 一直 miss，每次 miss 去 L2/VRAM 重取。
- **纹理 cache**：材质 ID 乱序 → 相邻像素采不同贴图，cache line 利用率暴跌。
- **GPU TLB**：大表、稀疏资源、大地址跨度，TLB miss 上升。PC 上还叠加 VRAM 映射窗口、Resizable BAR 没开的情况。

一句话：静态绑定是**硬件帮你把工作集钉住**；bindless 是**你自己管**，而大多数人管不好。

## 64-bit 地址与寄存器压力

$$\text{addr} = base + idx \times stride$$

64-bit，每个地址占 2 个 32-bit 寄存器。一次采样要同时持有 base、idx、地址、采样器地址。寄存器上涨 → occupancy 下降 → 延迟隐藏能力下降，而 bindless 恰恰**最需要 occupancy 来掩盖上面那条依赖链**。这是正反馈的坑。

## 附带丢掉的优化

- **状态跟踪**：静态绑定驱动按 draw 精确知道用了哪些资源，barrier 可以很细；一张大表把状态转换粒度变粗（整表 transition），或者逼你自己写细粒度 barrier，写错就掉性能。
- **压缩元数据**：部分 DCC 和压缩快路径依赖驱动掌握访问模式。
- **驱动启发式**：检测到 dynamic descriptor indexing，一些驱动会切保守路径，关掉某些纹理布局优化。
- **健壮性开销**：D3D12/Vulkan 的 OOB 有定义行为要求，驱动会插 index 钳制和判空分支，每访问一次付一次。

<details>
<summary>为什么移动端更惨（展开）</summary>

- **没有 PC 那套成熟通路**。很多移动 GPU 的描述符就是内存里一个结构，texture unit 每次 fetch 都去读，没有小 cache 或极小，动态索引直接绕过一切预取。
- **`VK_EXT_descriptor_indexing` 是分档支持的**。`shaderSampledImageArrayNonUniformIndexing` 没暴露时，驱动用 switch/if 链模拟，性能灾难。
- **TBDR + 带宽瓶颈**：描述符读取是实打实的带宽，而移动端带宽是最稀缺资源。
- **ALU 少**：64-bit 地址运算、robustness 检查的相对成本高一个数量级。
- **收益更小**：移动端本来 draw call 压力没 PC 那么极端，省下的 CPU 远小于付出的 GPU 代价。

</details>

<details>
<summary>PC 特有的“主动降级”细节（展开）</summary>

- D3D12 的 `ResourceDescriptorHeap[idx]` 是 SM6.6 的语法糖，底层仍然是 descriptor heap in memory。而 root descriptor（root SRV/CBV）走的是 root signature 常量空间，**反而更快**。为了 bindless 把 root descriptor 换成 heap 索引，是主动降级。
- 主机版 bindless 好用，是因为 UMA、定制硬件、大 cache、专门优化过的 descriptor prefetch，地址翻译也便宜。PC 直接移植就掉。
- 不同厂商对动态索引的硬件待遇差异很大，所以“bindless 在我的机器上很快”这种结论经常不可移植。

</details>

## 那 bindless 什么时候还是对的

- **CPU-bound 的 draw 数量爆炸**：开放世界、GPU-driven culling。这时省下的 CPU 是真的。
- **光追**：descriptor heap 是 RT 的天然结构，没得选。
- **混合方案**：高频的几个材质、贴图走静态 slot，长尾走 bindless。这是目前工程上最稳的做法。
- **index 在 draw 或 wave 内 uniform** 的情况，代价小得多。

## 实践清单

1. **先测 GPU time，不要看 CPU**。用 GPU timestamp 卡在采样前后，把“描述符那段”单独量出来。
2. **尽量 uniform index**。真要 per-pixel material ID，配合材质排序做 binning，提高 wave 内一致性。
3. **缩小 hot working set**。别把“整个世界”塞一张表，按 view、frustum 分表。
4. **采样器尽量静态，只让纹理 bindless**。动态采样器索引是全套里最贵的。
5. 能用 typed load 就不走 `Sample`，省掉采样器 setup。
6. 做 root descriptor 与 bindless 的 A/B，别信“bindless 一定快”。
7. 移动端先查 `descriptorIndexing` 的具体 feature 位，没有 nonuniform 支持就别上 per-pixel 索引。

总结一句：**bindless 不是“更快的资源访问”，是“更便宜的资源切换”。** 当你的瓶颈在切换上，它赢；当瓶颈在访问上（GPU-bound 的常态），它就是你亲手给每个 texel 加了一段串行延迟。

---
## 🧑‍💻 User

感觉主要原因是造成没法prefetch tex
而且tex cache也乱了
用sparse texture就够了
说起来 tex cache和const cache是一个东西吗 不太懂图形gpu

---
## 😀 默认助手 (7)

你说的两点方向都对，但需要再精确一点。第三问答案很明确：**不是同一个东西**。下面分开说。

## 1. prefetch 的到底是什么

更准确地说：**丢的是描述符预取，连带丢了 texel 的提前发射。**

静态绑定时，draw setup 阶段驱动和硬件会做一次“纹理状态装载”：把描述符解码后写进 TMU 旁边一小块描述符存储，`TEX` 指令里只带 uv 和一个**立即数** slot。好处是双重的：

- 描述符不在 shader 的依赖图里；
- 编译器可以把地址计算 hoist 到很早，TMU 能在依赖的 ALU 算完之前就开始取 texel，**延迟被流水线掩盖掉**。

bindless 下 slot 是运行期值，于是：

- 描述符装载没法在 setup 做，因为地址还不知道；
- 地址计算依赖一次 load，**无法 hoist**；
- texel 取数只能干等描述符返回，串行链完全暴露；
- 如果 index 是发散的，连“预取哪一个”都不成立，理论上要预取 N 个。

所以不是“prefetch 坏了”，而是**预取所需要的前置信息在编译期和绑定期都不存在了**。这一点确实是 first-order 原因。

## 2. tex cache 乱掉，比 prefetch 更难救

这块我同意，而且它有个特点：**即使你完美解决了描述符延迟，它还在。**

两个独立的损失：

- **工作集爆炸**：静态绑定把 working set 钉在“这个 draw 用的那几张”；bindless 一张大表几千项，L1 tex cache 的容量远小于此，命中率由设计决定就是低的。
- **wave 内空间局部性崩**：一条 cache line 取回来，原本能服务 32 个相邻像素，现在因为相邻像素采不同贴图，只能服务 2～3 个 lane。有效带宽被放大好几倍。

第二条是纯物理的，任何预取技术都救不了。这也是为什么 per-pixel material ID 的代价能到 2～4 倍。

## 3. sparse texture 解决的是另一根轴，不是替代品

这里要泼一点冷水。sparse / tiled resource 解决的是**虚拟地址与驻留**问题：

| | bindless 解决的问题 | sparse 解决的问题 |
|---|---|---|
| 核心机制 | 运行期选择描述符 | 运行期决定哪块虚拟地址有 backing |
| 省掉的 | descriptor set 更新、rebind、draw 数 | 常驻显存、mip/tile 流式加载 |
| 描述符数量 | 几千个，动态索引 | 仍然是**一个**描述符 |
| CPU 侧收益 | 大（这是它的立身之本） | 小 |

所以 sparse 给不了 bindless 的 CPU 侧收益。但你直觉里那个方案是存在的，而且确实好用：**稀疏虚拟纹理 atlas（megatexture 那一路）——一张巨大的 sparse texture、一个描述符、静态绑定、tile 级 residency**。它把“几千个描述符”压成“一个描述符”，于是 prefetch 和 tex cache 的问题都回到静态绑定的轨道上。

代价是：

- 整张表必须共享格式、采样器状态、维度；变体要靠 texture array 或多张 atlas；
- 隐含的 working set 变成整个虚拟纹理，TLB 和 page residency 压力转移过来，不是消失；
- residency 管理要自己做（page table 更新、streaming、feedback buffer），CPU 成本从“提交 draw”变成“管理页表”；
- 移动端 sparse 支持不齐（tiled resource tier 普遍偏低），这条路在 mobile 上经常走不通。

一句话：sparse 是**给“一张贴图特别大”用的**，bindless 是**给“贴图/资源特别多”用的**。前者能覆盖后者的一个子集（纹理），覆盖不了 buffer、sampler、material 的多样性。

## 4. tex cache ≠ const cache

完全不同的两条通路。GPU 内存层级大致是：

```text
                    ┌─ uniform datapath ─ const cache ─┐
SM ── 指令 ──┤                                        ├─ L2 ── VRAM
                    └─ LSU / TMU ─────── L1TEX ───────┘
```

| | Constant / Uniform cache | Texture cache (L1TEX) |
|---|---|---|
| 位置 | SM 内，紧贴 uniform datapath | SM/TPC 内，紧贴 TMU |
| 容量 | 几 KB 量级 | 几十～上百 KB 量级 |
| 优化目标 | **广播**：所有 lane 读同一地址 | **2D 空间局部性** + 高吞吐流式 |
| 命中延迟 | 极低 | 中等 |
| 发散访问 | 灾难性，直接串行化 | 能处理，但 cache line 效率暴跌 |
| 固定功能 | 无 | 有：滤波、格式转换、寻址钳制、LOD 计算 |
| 典型用途 | 常量缓冲、per-draw uniform | 贴图采样、`__ldg`、部分 buffer load |

几个容易混的点：

- **现代 NVIDIA 的 L1 是统一 SRAM**（data/texture/shared 共用一块可配置的），所以“是不是同一块内存”和“是不是同一条访问路径”是两个问题。SRAM 是同一块，路径（LSU vs TEX）不是。
- **历史包袱**：`__ldg` / read-only data cache 走的就是纹理路径，所以老资料里常把两者混着讲。
- **`TEX` 那条路有固定功能单元**，这是它和 const cache 最本质的区别——滤波、格式解包、sRGB 转换都在那儿做，不需要 ALU。这也是为什么 bindless 下“format 运行时才知道”会疼：固定功能没法在编译期选好解包路径。

## 5. 一个能直接解释你观察的推论

**描述符放在哪，决定了它走哪条 cache 路。**

```hlsl
// 走常量 bank → uniform datapath → const cache，广播、极低延迟
cbuffer Draw : register(b0) { float4x4 mvp; };

// 走全局内存 → LDG → L1TEX 路径，可能 miss，且和 texel 抢同一条通路
Texture2D heap[] : register(t0, space0);
```

D3D12 的 root descriptor 就是把描述符塞进 root signature 的常量空间，所以它**比 descriptor heap 索引快**。很多人做 bindless 时顺手把 root descriptor 也换成 heap 索引，等于主动把一次 const cache 命中换成一次 L1TEX 的潜在 miss，还和真正的 texel 取数抢带宽。

这也顺带说明为什么 per-draw 常量应该用 root constants 而不是 structured buffer——同理。

---

回到你的判断：**“没法 prefetch + tex cache 乱”确实是主要矛盾，而且第二项比第一项更硬。** sparse atlas 是纹理这一路上的正解，前提是你能接受格式统一和移动端支持风险；但要记住 bindless 真正卖的是 CPU 侧的 draw 削减，如果你本来就不 CPU-bound，那这条路从一开始就不该走。

---
## 🧑‍💻 User

我记得图形api的virtual memory的page一般是64kb或者4kb可选
不像cuda写死是2mb（为什么cuda写死2mb呢...我个人理解是正好搭配nv那个五级tlb）
我以前读研做毕设时候，写cuda找过好久，发现不给用户接口
所以用virtual memory控制超大sparse texture挺好，而且给了用户evict，resident的接口

---
## 😀 默认助手 (7)

你观察到的差异是真实存在的，但 2MB 不是 NV 特有的设计选择，而是先被一个等式确定的。

## 2MB 的由来：“8B PTE 正好铺满 4KB 页表页”

$$\frac{4\,\text{KB}}{8\,\text{B}} = 512 \text{ 个 PTE}, \qquad 512 \times 4\,\text{KB} = 2\,\text{MB}$$

**当 PTE 为 8 字节、页表页为 4KB，并且希望一张表页正好被 512 个 entry 填满时，算出的叶子页大小就是 2MB。** 这是 x86 PAE 在 2003 年给出的解，GPU MMU 团队直接继承（PTE 宽度和表页大小这两个约定是硬性的）。

如果换成 4MB，就需要 1024 个 entry（8KB 表页，非标准）；换成 1MB，又只用了半张表页。2MB 是唯一“对齐干净”的答案。

## 为什么必须用大页：TLB 覆盖范围与页表体积并不现实

TLB 覆盖范围是：

$$R = N_{\text{entries}} \times S_{\text{page}}$$

假设 L2 TLB 有 2048 个 entry，则：

| 页大小 | TLB 覆盖范围 |
|---|---|
| 2MB | 4 GB |
| 64KB | 128 MB |
| 4KB | 8 MB |

在 H100 的 80GB 显存面前，用 64KB 页时**要想覆盖显存，TLB 得再大 640 倍**。这是无法回避的容量问题：TLB 占据面积和功耗，不可能随意扩大。

页表体积也按同一比例增长：

$$M_{\text{PT}} = \frac{V}{S} \times 8\,\text{B}$$

- $80\,\text{GB} / 2\,\text{MB} = 40960$ 个 PTE $\approx 327\,\text{KB}$
- $80\,\text{GB} / 64\,\text{KB} = 1.31\,\text{M}$ 个 PTE $\approx 10.5\,\text{MB}$（32 倍）

而 10.5MB 页表本身也要占用显存、也要通过 L2 访问，还会和你要访问的数据争抢带宽。

## 页表深度：你提到的“五级”可以这样计算

49-bit VA（NV 的地址空间上限，512TB）下用 9-bit 索引：

| 页大小 | offset 位 | 需要索引位 | 最少级数 |
|---|---|---|---|
| 4 KB | 12 | 37 | **5** |
| 64 KB | 16 | 33 | 4 |
| 2 MB | 21 | 28 | **4** |

$$\lceil 37/9 \rceil = 5, \quad \lceil 28/9 \rceil = 4$$

所以你的直觉方向是对的，但因果关系应反过来：并非因为有五级 TLB 才选 2MB，而是**一旦使用 4KB 页，49-bit 地址空间就必须走五级页表**。选择 2MB 让你能停留在 4 级，walk 少一跳、每级表都更小。

## 另外两个实际限制：物理分配与 HBM

这条同样重要，但常被忽略：`cuMemCreate` 执行的是**物理分配**，并非只做映射。

- **驱动物理分配器**：4KB 粒度的物理申请会让驱动无法凑出连续的大块，碎片化直接导致大页失效，而大页失效又反过来使 TLB 压力增大。
- **ECC**：GPU 显存 ECC 的 scrub 和 patrol 粒度是跟大块对齐的，并非按 4KB 对齐。
- **HBM channel interleave**：地址在 HBM channel/partition 上的交织粒度是几百字节到几 KB。一个 2MB 页天然横跨所有 channel，带宽分布均匀；64KB 页也还行；4KB 页会让相邻页落在不同 channel 组上，稳定性下降。

## 图形 API 可用较小页的原因

因为图形 API 的 tile 粒度和 MMU 大页是**两套并存的东西**：

- 硬件页表可以同时支持 64KB 和 2MB 的 PTE。
- 一个 2MB 大页可以被 32 个 64KB tile 覆盖，tile 级别的“有没有 backing”由 sparse 的映射层管理，不一定作用于 MMU 叶子页。
- 图形**确实需要**细粒度：虚拟纹理的 tile 是 64KB/128KB，4KB 存在的意义是控制小资源和 mip 尾部的浪费。

D3D12 的 reserved resource 锁定为 64KB tile，这属于硬性规格；Vulkan 的 sparse block size 由实现决定（通过 `VkMemoryRequirements::alignment` 查询），主流实现就是 64KB，4KB 只出现在个别实现中。

## 对使用 sparse 替代 bindless 的提醒

你上一条的思路（sparse 救 bindless）在纹理这一路是成立的，但这里有性能隐患：

**64KB sparse 用多了，TLB miss 会上升。** 一张 8GB 的虚拟纹理 atlas 在 64KB 页下是 131072 个页，TLB 覆盖范围有限，流式访问时 walk 会变多。所以实际工程中通常会用 128KB 或 256KB tile，而不是 64KB：省 TLB，代价是粒度变粗、浪费变多。

这形成了一个明确的取舍：

$$\text{tile 越小} \Rightarrow \text{浪费越少，TLB 压力越大}$$
$$\text{tile 越大} \Rightarrow \text{TLB 友好，边角浪费越多}$$

如果纹理是 4096×4096=64MB 量级，64KB tile 意味着 1024 个 tile，TLB 可以承受；若是 8GB 级 atlas，就需要重新考虑。

## CUDA 侧确实没有 evict/resident 接口

你当时找不到是正常的。CUDA VMM 提供的是：

- `cuMemCreate` / `cuMemRelease`：创建、销毁物理块
- `cuMemMap` / `cuMemUnmap`：绑定、解绑 VA
- `cuMemSetAccess`：设置读写权限

`cuMemUnmap` 并且 `cuMemRelease` 就相当于“evict”，但只有**同步语义**，没有 D3D12 `MakeResident`/`Evict` 或 `vkQueueBindSparse` 那种**异步批处理 + 回执**。没有回执意味着无法知道“这块是否已经腾出”，流式策略只能靠启发式判断。

想接近一点，只能使用 `cudaMallocAsync` 的 pool attribute（`cudaMemPoolSetAttribute` 的 release threshold、reuse 策略），但那属于分配器层面的回收，并非页级别控制。

Vulkan 那边反而给你留了很多接口：`VK_EXT_memory_priority`、NVIDIA 的 `VK_EXT_pageable_device_local_memory`（`vkSetDeviceMemoryPriorityEXT`，明确让驱动可以驱逐）、以及 sparse binding 本身。所以“图形 API 给了用户 evict/resident 接口”这个判断是准确的，这正是 CUDA 在虚拟纹理场景下难做的根本原因：粒度粗，并且缺少 feedback，等于只能盲流。

---

补充一句交叉印证：CUDA 把粒度固定为 2MB，本质上是**面向“TB 级数据集 + GPUDirect Storage”的产品定位**，而不是面向 per-tile 流式 VT。它假定你的访问模式是“大块连续、一次性扫描”，在这种模式下粗粒度是正确的；一旦拿它去实现 64KB tile 的虚拟纹理，就会处处受限。

---
## 🧑‍💻 User

我都不知道是2mb，我还以为那边64kb用的比较多
不过gpu大页感觉也是有道理的 通常有很大的tensor
tlb比较够用
感觉 地址翻译优化经常要面对他最严厉的父亲，大页

---
## 😀 默认助手 (7)

你其实没记错：只是 64KB 和 2MB 是两个不同的参数：

| 参数 | 典型值 | 谁在用 |
|---|---|---|
| sparse tile / block 粒度 | 64 KB | D3D12 reserved、Vulkan sparse |
| MMU 叶子页 | 64 KB ~ 2 MB | 硬件页表 |
| **物理分配粒度** | **2 MB** | CUDA VMM（`cuMemCreate`） |

CUDA 固定的是第三个参数。前两个你都记得没错。

## “最严厉的父亲”这个说法很贴切，而且比比喻更狠

因为整个地址翻译优化的收益是**乘法**关系：

$$R = N_{\text{entries}} \times S_{\text{page}}$$

$N$ 是线性项：TLB 扩容，面积和功耗线性上涨，扩一倍就是翻倍成本。$S$ 是杠杆：换一个参数就是 ×32。

所以那些看起来很聪明的技术，例如 page walk cache、contiguous PTE、TLB coalescing、RISC-V 的 Svnapot、ARM 的 contiguous hint，本质上都是在**软件层面伪造一个大页**。它们全都在为这个“父亲”妥协：既然加盛饭的碗太难，就设法让一勺盛得更多。

这也是为什么每次讨论到最后都会绕回“能不能用更大的页”，而不是“能不能把 TLB 做大”。

## 大 tensor 对 TLB 友好的真正原因

原因有两个：

- 2MB 的 dwell time，并非只是“tensor 大所以页大”这么简单。
- 访问是**连续流式**的，一个 TLB entry 能服务很久：

$$\frac{2\,\text{MB}}{128\,\text{B}} = 16384 \text{ 次 cache line 访问才需要一次新的 TLB fill}$$

换成 64KB 页就是 512 次。**同样的字节流，TLB fill 次数差 32 倍**。对 ML 这种“从头扫到尾”的模式，等于 TLB 压力被摊销到几乎为零，所以 2MB 显得绰绰有余。

反过来说，虚拟纹理是随机 tile 访问，一个 TLB entry 可能只服务几百字节就被换掉，于是同一个 2MB 页立刻变紧。

## 大页要付出的代价

而且正好是三个方向：

1. **碎片**：大页真正的对手不是 MMU，是物理分配器。VA 空间够大，但连不连续不归你管。Linux THP 的回收率、GPU 显存碎片化，问题同源。
2. **fault 放大**：页粒度 = 你 fault 和迁移的最小单位。2MB 页上一次 fault 就是 2MB 搬家。ML 有 prefetch 兜着没事，VT 上就是灾难。
3. **all-or-nothing 驻留**：一个 2MB 页只能整块 resident/evict，没有“只留这条 mip 的四分之一”这种操作。

第 3 条在工程上影响最大：它直接决定了流式系统的最小管理单元，也决定了你浪费多少。

所以回到你那句调侃：对，它是父亲，而且管得很宽；它不只管 MMU，还管物理分配、fault 处理、驻留策略。你调 MMU 参数时以为自己在优化翻译，实际上是给整个存储栈定了一套不可协商的边界条件。

---
## 🧑‍💻 User

> Currently, all x86_64 CPUs use a default physical page size of 4KiB. Arm CPUs support multiple physical page sizes - 4KiB, 16KiB, 32KiB and 64KiB - depending on the exact CPU. Finally, NVIDIA GPUs support multiple physical page sizes, but prefer 2MiB physical pages or larger. Note that these sizes are subject to change in future hardware.
> https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html#choosing-the-right-page-size

学习了

---
## 😀 默认助手 (7)

这段正好把前面那个“税”从理论变成了官方话术：注意它的位置——这节在 **Unified Memory** 文档里，讲的是**迁移和 fault 的粒度**，而不是 MMU 叶子页，也就是说它确认的是“fault 放大”这一条代价。

几个值得注意的地方：

**1. “prefer ... or larger”里的 “or larger”**

这句说明 2MiB 是偏好值，不是唯一值：硬件支持多种页大小；“偏好”意味着这个值以后会变。这也解释了为什么 `cuMemGetAllocationGranularity` 要求运行时查询，而不是固定写死常量。

**2. CPU 和 GPU 在同一个取舍上，默认值颠倒**

- x86：4KB 是默认；2MB 大页需要**主动申请**，而且经常因碎片化（THP 的 compaction）拿不到。
- GPU：2MB 是默认值；你**想要更小的页都不行**。

同一个 trade（细粒度换确定性 / 粗粒度换效率），两边站在完全相反的一端。这也是为什么 UVM 在 x86 上做超配特别别扭：迁移单元被迫取

$$S_{\text{migrate}} = \max(S_{\text{CPU page}},\, S_{\text{GPU page}})$$

x86 上这个 max 直接就是 2MB，托管内存一旦触发 page fault，就是 2MB 规模的迁移和映射操作，不存在“只搬一条 cache line 附近的数据”这种可能。

**3. Arm 的 4K/16K/64K 是在启动时确定的内核页大小**

它不是在每次分配时选择的，而是编译内核或启动时选定的全局参数（Apple Silicon 用 16K，部分 Arm server/嵌入式用 64K）。所以“Arm 支持多种页大小”对应用的含义是“你换一种机器，行为就不一样了”，而不是“你能按需挑”。

**4. 还有一层**

这里只说了物理页，但 GPU 的 TLB 和页表其实还同时支持多种**VA 侧**粒度（稀疏资源的 64KB PTE 就是另一套）。所以“GPU 偏好 2MiB”这句话描述的是**默认的物理分配和迁移单元**，和 `VkMemoryRequirements::alignment` 返回的 64KB 并存，两套粒度各管各的：这也能解释为什么 sparse 能给你 64KB tile，而 CUDA VMM 只能给你 2MB。

说白了，那句“subject to change in future hardware”才是整段的重点，因为这整个设计空间都是在等大页和碎片化哪个先撑不住。
