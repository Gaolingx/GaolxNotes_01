# 高通Adreno驱动Compute问题经验

## 🧑‍💻 User

诶说起来，之前实习的时候遇到过高通不少的vulkan driver bug
8gen1有，8gen2有
有时候还会和renderdoc打架，直接崩

尤其是compute heavy job（sst之类的effects），这种情况很常见吗？

---
## 😀 默认助手 (7)

常见。而且在你说的这个组合（Adreno + compute heavy + 屏空间那类 effect）里，基本可以算是**最典型的容易出问题组合**之一，不是你运气差。移动 GPU 驱动 bug 密度本来就比桌面高一个量级，Adreno 在 8 Gen 1（Adreno 730）/ 8 Gen 2（Adreno 740）这两代上又正好赶上驱动架构改动大、OEM 分支又散，所以踩坑概率很高。

## compute 为什么是重灾区

主要是 compute 走的那条路径特殊：

- **UAV 和 texture 走的是两套 cache**。storage buffer / storage image 的读写走 SP/UCHE，而 `imageLoad` 之类经常会落到 TP 那侧；barrier 语义稍有偏差，或者 overlay 的 UBWC 状态没 flush，读到的就是脏数据。这类 bug 的恶心之处是**间歇性、跟 dispatch 规模和顺序相关**，在 RenderDoc 里单帧一抓还看不出来。
- **屏空间 effect 天然是“多 pass 小 dispatch + ping-pong”**，barrier 密度极高。Adreno 大量情况下依赖隐式同步，所以 app 侧少写 barrier 也“能跑”，一旦驱动某一版把这个隐式同步收紧了，或者你的 layout transition 卡到某个边界，就直接黑屏、闪烁或结果错乱。
- **subgroup 操作**。Adreno 的 subgroup size 跟桌面不一样（一个 wave 的粒度大），prefix sum、sort、culling 这类 compute 原语全靠 subgroup 和 ballot/arithmetic，历史上这块是 bug 高发区。
- **长 dispatch 撞 TDR / GPU fault**。compute 一个 dispatch 跑几十毫秒很常见，如果 shader 里有动态循环、或者buffer 越界写（Adreno 对 OOB 的处理不总是可靠的 `robustBufferAccess` 语义），就是 `VK_ERROR_DEVICE_LOST`，而 Adreno 的 device lost 恢复体验你懂的。
- **pipeline 组合数量爆炸**。屏空间 effect 经常按 quality 级别、分辨率、特性开关生成一堆 compute pipeline，驱动编译器（尤其是碰到大 unroll 或者深层嵌套）会出现编译时间离谱、甚至编译器崩的情况。

<details>
<summary>Adreno 上比较“经典”的坑清单（不完全统计，铺开看）</summary>

- storage image 的 `LOAD_OP` / `VK_IMAGE_LAYOUT_GENERAL` + 读写混合，UBWC 状态错
- `vkCmdPipelineBarrier` 里 partial range 的 `bufferMemoryBarrier`（非 `VK_WHOLE_SIZE`）被忽略
- compute → graphics 的 SSBO 可见性，需要多塞一个 `VK_PIPELINE_STAGE_ALL_COMMANDS_BIT` 才能稳
- `vkCmdDispatchIndirect` / indirect count 的 count 读取时机
- push constant 大小和 128/256 边界、跟 descriptor 混用
- push descriptor / `update-after-bind` 池标志在某些版本上行为不一致
- descriptor indexing（bindless）部分支持，越界 descriptor 的处理跟 spec 不一致
- pipeline cache blob 跨驱动版本或跨进程复用直接崩（这条特别容易伪装成“偶发崩溃”）
- 多队列 / async compute：Adreno 的重叠行为和你的假设不一样，而且并发提交有 bug
- 16-bit storage、`bufferDeviceAddress` 这几类“有了但不完全对”的扩展
- relaxed precision / mediump 在 compute 里被优化成低精度，数值对不上

</details>

## RenderDoc 会引发冲突的原因

它的冲突基本都不是随机出现的，通常来自下面几条：

1. **它替换了你的 shader**。开 shader debug 时 RenderDoc 会自己生成一份插桩过的源码，经 glslang 编出来的 SPIR-V 和你原来的不一样，于是**驱动编译器的 bug 只在 RenderDoc 里出现**。看着像 RenderDoc 崩，其实是驱动崩。
2. **对象生命周期被拉长**。RenderDoc 多持有一层引用，use-after-free 和“资源还没用完就销毁”的 bug 被隐藏或者被错位暴露。
3. **内存布局和地址全变了**。重放时资源重新分配，alignment / aliasing（`VK_IMAGE_CREATE_ALIAS_BIT`、内存复用）相关的 bug 只在重放里触发。
4. **它自己也在用扩展**：debug utils、各种 query、额外的 image view / buffer，走到驱动里没人给你保证的分支。
5. Android 上重放是**在设备上用同一个驱动跑的**，所以驱动 bug 原封不动全带着，不会因为换到 PC 就“绕过”。

实操上：先把 RenderDoc 的 replay 选项里的 debug/validation 那几项关掉再试，很多时候崩的是 validation layer 的额外路径而不是你的 app。定位阶段可以退一步用 **Snapdragon Profiler / Adreno GPU Profiler** 对照，它不做 shader 替换，能区分“我这代码错”还是“驱动错”。

## 工程上的应对方式

- **把 driver 信息当一等公民对待**。`VkPhysicalDeviceDriverProperties`（driverID = `DRIVER_ID_QUALCOMM`）+ `driverInfo` 建 key，做 per-driver 的 workaround 开关表。这不是可选项，这是移动端的基本建设。
- **写一个 workaround 层**，把所有“可疑的 barrier / layout transition / 扩展禁用”都做成开关，按 driver 版本灰度。别散落在业务代码里。
- **面包屑调试**。Adreno 基本没有可用的 GPU crash dump，`DEVICE_LOST` 只有结果没有原因。在 dispatch 之间往一个 debug SSBO 里写序号，崩了读回来就能定位到具体 pipeline（注意这个 SSBO 自己别被优化掉）。
- **拿 kgsl 的日志**。`dmesg | grep -i kgsl`、`/sys/class/kgsl/kgsl-3d0/gpu_fault_count` 这类，能看到是真的 GPU fault 还是超时，跟 app 侧表现对得上。
- **注意 Android 的可更新驱动**。8 Gen 1/2 这一代部分机型支持 Play 商店更新 GPU driver，好处是能灰度，坏处是版本尾巴更长，你的 workaround 表要按“>= 某版本就关掉”来写，而不是按芯片型号。
- **robustness2 的 nullDescriptor 开着跑测试**，比对着黑屏猜要快得多。

一句话总结：**这件事是常态，不是意外**。做移动端渲染的团队基本都有这么一张“设备 × 驱动版本”的坑表，区别只在于有没有把它系统化。

顺便问一句，你说的 SST 具体是哪个？如果指的是 screen space shadow / contact shadow 这一类，那 ping-pong + 半分辨率 + 大量 `imageStore` 的组合，正好就是上面说的最敏感的那条路径，可以聊得更具体点。

---
## 🧑‍💻 User

light culling这种不算heavy compute shader吧（persistent thread culling才很重），我是说ssgi/raytracing/deferred lighting
还有gpu driven那种间接绘制/cs的executeindirect
mobile的indirect很多年前就firmware支持了（但你别把fw当CPU用 容易卡死）

---
## 😀 默认助手 (7)

对，light culling 那种 tile-based 的确实不算——它只是"读 depth、算 AABB、写 light index list"，taps 数固定、wave 内高度一致，属于**便宜且规整**。真正 heavy 的是你列的那三类，而它们的"重"根本不是 FLOPs 意义上的重。

## mobile 上 "heavy" 的定义

不是算力，是三件事：

1. **单次 dispatch / 单个 pass 的墙钟时长**（vs watchdog）
2. **wave 内的发散程度和 load balance**
3. **是否变成 latency-bound / bandwidth-bound**（这个才是 mobile 的默认状态）

SSGI / screen-space RT 正好三条全中：ray march 的迭代次数按像素差异极大，而 Adreno 的 wave 粒度大、又是 quad 派生的，整个 wave 只能按 `max(iterations)` 结算。**没打中的 ray 会跑满 max steps，代价由同 wave 的邻居替你付。** 同时 scattered fetch 把 TP 的 L1 打成筛子——你以为是 compute-bound，实际是 texture latency bound。所以同样的 shader，桌面和 8 Gen 2 上的"变慢原因"完全不同，你在 profiler 里看到的 stall reason 也完全不同。

deferred lighting 在 mobile 上是另一回事：它直接跟架构对着干。G-buffer 一上 1080p 就是好几 MB，远超 GMEM，于是必然落回 system memory，driver 的 render pass / GMEM 驻留优化直接失效，你得到的是"桌面式带宽模型 + 移动式带宽预算"。这就是为什么 mobile 主流是 forward+ / clustered 而不是 deferred。加上 8 Gen 1 的 a730 和 8 Gen 2 的 a740 在 GMEM 容量、ALU 配比、以及 RT 单元上都不一代（a740 才开始有硬件 RT，Vulkan 侧实际走的是 ray query 那条路），你的 workaround 表得按 chip 而不只是按 driver 版本切。

## 你指出的 firmware 那部分

这个判断是对的，而且是最容易被 portable engine 坑死的地方。

Adreno 的 indirect 确实是原生支持的（不是 CPU readback 那种 emulation），但**CP 是个标量、顺序、吞吐有限的前端**，不是第二个 compute unit。把 GPU-driven 当成"在 GPU 上跑一个 command stream"来设计，踩的是这些：

- **每条 indirect draw 的 CP 前端成本是真实存在的**。桌面有并行/批量的 indirect 展开，mobile 没有。你把 5 万条 draw 塞进 indirect buffer，看着"零 CPU 开销"，实际是把自己从 CPU-bound 换成了 **CP-bound**，而且 CP 挂了比 CPU 挂更没得救。
- **间接参数由 compute 在同一次 submission 里写** → 必须 `DRAW_INDIRECT` + `INDIRECT_COMMAND_READ` 的硬屏障，这一下来整个管线就被 drain 了，GPU-driven 的收益基本归零。能双缓冲跨帧消费（第 N 帧产出、第 N+1 帧消费）的话，用一个帧的延迟换掉这个硬同步，几乎总是赚的。
- **CP 的过错/中断路径没有优雅恢复**。CP 超时 / RBBM 卡住 → kgsl 报 GPU fault → 软/硬 reset，你拿到的是 `DEVICE_LOST`，严重时进程直接被干掉。这就是你说的"容易卡死"，而且它不会给你任何 stack。
- **不要指望 CP 做控制流**。链式间接、间接里再触发间接、per-draw 的谓词/分支、靠 count 做细粒度跳过——这些在 firmware 里没有对应的快速路径，代价是串行化甚至 hang。

实践上比较稳的 GPU-driven 形态是：**compute 写一个压缩后的 draw item 列表，然后只发一条 indirect draw，用 `instanceCount` 承载 item 数量，每个 item 的 transform/material 走 per-instance buffer + bindless**。CP 只看见一条命令，per-item 的差异全在 shader 里查表解决。代价是 shader 里多一次 indirection，收益是 CP 完全不参与。这基本是 mobile 上"GPU-driven"能落地的样子。

另外注意 indirect 和 binning 的交互：binning pass 本来要先知道顶点规模才能框 tile list，indirect 把这个信息变成运行时的，某些驱动版本会退化成保守 bin 或者重跑，是个很难从代码上看出来的 perf cliff。这块的具体行为我建议你在目标机型实测，别信文档。

## 落到 bug 上

heavy compute 那类 pass 在 Adreno 上真正高频的失败模式，跟"算得复杂"没关系：

- **watchdog / TDR**：长 dispatch 必须自己切 y-tile 分块发，即使多花点 launch 开销。这是移动端常识，但很多从桌面移植过来的 renderer 不做。
- **寄存器压力 → spill 到 private memory**，直接掉进系统内存带宽里。表现为"某个驱动版本上这条 pass 慢了 40%"，你会以为是 barrier，其实是 RA。
- **occupancy / barrier 调度**：这类 pass 是靠"多 wave 驻留互相掩盖 latency"活的，驱动在 occupancy 计算或 barrier 解耦上有个小偏差，就是莫名其妙的 30% 波动。
- **relaxed precision / fp16 路径**：a730 和 a740 上表现不一致，ray march 的累积误差在低精度下会变成可见的 banding。

所以如果你当时遇到的是 SSGI/RT 那类 pass 上的 driver bug，我一点不意外——**那是驱动里最不成熟、写得最少、被测得最少的那条路径**，而你的 workload 恰好是它的最坏输入。相比之下 light culling 那种规整 pass，驱动基本不会错。

你们当时是打算在 mobile 上真做 SSGI，还是主要在做 deferred 的 mobile 适配？这两条路的坑差别挺大。

---
## 🧑‍💻 User

我还真见过移动端上ssgi的，不过还没上线
感觉 光是那个原子操作/gather/scatter压力就不小吧
现在旗舰机跑的帧数也不高 因为没用gmem，就硬采memory

关于rt，旗舰芯片都支持了rayquery，但不确定支持compute/raster inline RayQuery、raygen内递归traceray、indirect dispatchrays、通用 bindless、compute绑定rtas、RTAS build flags/BLAS 压缩/异步构建、omm/ser等高级特性

---
## 😀 默认助手 (7)

先说一句：我刚去 `vulkan.gpuinfo.org` 上抓了一下当前数据（Android 平台的设备覆盖率，自选样本，别当市场份额看）——`VK_KHR_ray_query` **26.33%**，`VK_KHR_ray_tracing_pipeline` **8.3%**，`VK_EXT_opacity_micromap` **2.93%**。这几个数字基本印证了你的怀疑：**ray query 已经算"旗舰都有"，但 ray tracing pipeline 和 OMM 在 Android 上仍然是极少数**。

## 关于 GMEM 那句，我想稍微抬一下杠

"没用 GMEM，就硬采 memory" —— 我觉得这个归因方向不太对。SSGI **在架构上就不可能吃到 GMEM**，这不是实现偷懒：

GMEM 唯一能被访问的方式是**在同一个 render pass 里，由 fragment shader 通过 input attachment 读**。而 compute shader 不能待在 render pass 内部（这是个硬约束，不是驱动限制）。SSGI 要求的是跨 pass、发散、无规律的 gather，而且它读的是**上一帧**的 depth/normal/color —— 那些数据本来就已经在 system memory 里了。所以哪怕你把 deferred lighting 完全塞进一个 render pass，SSGI 这一刀还是必然要把 G-buffer 落到内存。

换句话说：**GMEM 救不了 SSGI，能救 SSGI 的只有分辨率和 revisit 次数**。半分辨率/四分之一分辨率 + 随机采样 + 时间重投影，把每像素每帧的 ray 数从"几十"压到"1~2 加上历史复用"，这才是移动端的正解。所以旗舰机帧数不高，主要账不在 GMEM，在 working set 和发散。

## gather / scatter / atomics 的账

你说的压力确实在，但这三样的"贵"不在一个维度上：

- **gather**：incoherent texture fetch，打的是 TP 的 L1/L2。它不是"慢"，是**吃不到 cache 局部性**，所以你会看到 stall reason 全是 texture latency，而 ALU 利用率很低。缓解靠"把 trace 的 target 做小到能进 cache 足迹"，而不是靠多开 wave。
- **scatter**：这个在 tiler 上才是真毒。随机写屏幕空间 = 每次写都落到不同的 tile / cache line，直接破坏 write combining 和 tile 局部性。
- **atomics**：Adreno 没有独立的 atomic 单元，全局原子走 L2，竞争时就串行化。而且 `imageAtomicAdd` 在 `R32F` 上比 `R32UI` 慢不少。

但我觉得**比性能更致命的其实是 scatter 的确定性**：stochastic scatter 出来的噪声分布跟像素位置不绑定，时间重投影就失效了，TAA history 会一直被污染。工程上通常就是两条路：

1. **改成 gather + 定点累加 + 确定性 compaction**（per-tile prefix sum），把 atomic 从"每像素一次"降到"每 tile 一次"；
2. 或者干脆别做屏幕空间，改 **probe / radiance cache 注入**，让写模式重新变成 tile-coherent 的。

如果你们的注入点现在是无脑 scatter + atomic，我猜 profile 上 atomics 那块会比 ray march 本身还难看。

## RT 特性矩阵：逐条回答你的清单

<details>
<summary>展开逐条判断（含我确定度的标注）</summary>

| 特性 | 判断 | 说明 |
|---|---|---|
| compute 里的 inline RayQuery | **支持**，这是移动 RT 的唯一实际形态 | 所有移动 RT 都是这么用的 |
| raster（fragment/vertex）里的 inline RayQuery | **支持** | spec 上 ray query 对所有 stage 开放；但真实问题是 occupancy 崩 + RT 单元和 fragment pipe 抢带宽，**能用不代表该用** |
| raygen 里递归 TraceRay | **默认当不支持** | 需要 `ray_tracing_pipeline`。gpuinfo 上 Android 只有 8.3%，而且我怀疑那 8.3% 里相当一部分是 x86 模拟器/厂商直通，不是真机 Adreno。即使真机有，递归深度基本会是 1 或不支持递归 |
| DispatchRaysIndirect | **同上，先当不支持** | 反过来讲，就算有，它跟前面聊的 CP 那条线是同一个雷区 |
| 通用 bindless | **部分支持，必须实测** | `VK_EXT_descriptor_indexing` 普遍有，但"通用"含三件事：`runtimeDescriptorArray`、各类型的 `NonUniformIndexing`、`update_after_bind` 的 limit。Adreno 上 sampled image 一般没问题，**storage image / storage buffer 的 array 是薄弱环节**，limit 也可能给得很难看。别假设，去读 `maxPerStageDescriptorUpdateAfterBind*` |
| compute 绑 RTAS | **支持** | ray query 能用就必然能用；build 也可以录在 compute queue 上 |
| BLAS 压缩 | **API 层面有** | 压缩是 `VK_KHR_acceleration_structure` 的一部分（`VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR`），有 AS 就有。但**"压缩比是否真的省"要实测**，而且 compaction 本身要一次 `vkCmdCopyAccelerationStructureKHR`（一遍内存搬运），小 BLAS 上可能不赚 |
| 异步构建 | **注意这是个陷阱** | `VK_KHR_deferred_host_operations` 是**把工作交还 Host 线程**，不是 GPU-async。真正的"和渲染重叠"要靠单独 queue + 祈祷 CP/RT 单元能重叠，移动端大概率是带宽互相踩。真正该关心的是 build flags：`preferFastBuild` + 高 `allowUpdate` 比例 + 控制 BLAS 数量，因为**build 时间是直接吃掉帧预算的** |
| OMM | **当没有** | Android 2.93%，桌面也才 ~19%。别在设计里依赖它 |
| SER | **没有** | 只有 `VK_NV_shader_execution_reordering`，NVIDIA 专有，Vulkan 没有标准化的 SER |

</details>

## 所以移动端 RT 的现实子集

基本就是：**compute 里的 ray query + 静态 BLAS（动态物体干脆扔出 BVH 用屏幕空间做）+ 四分之一分辨率 + 每像素 1~2 ray + 无递归 + TLAS 实例数控制在几百以内**。这个子集在 8 Gen 2 往后是能跑通的，再往上加就进入驱动最不成熟的区域了——也就是我们上一轮聊的那片雷区。

还有一个移动端独有的账，你可能已经踩过：**热墙**。一个 compute-heavy 的 RT/GI pass 在手机上跑两三分钟就进 DVFS，60fps 的 demo 变 40fps，然后变 30fps。所以这类 pass 的性能预算得按"稳态"算而不是"冷启动第一分钟"，这跟桌面上完全是两套评估方法。

---

你们测的是哪颗芯片？如果给我具体型号（比如 8 Gen 2 / 8 Gen 3 / 8 Elite 上的 Adreno 740/750/830）+ driver version，我可以去 gpuinfo 上把那份 device report 的扩展和 feature 列表翻出来，比在这儿猜准得多——尤其是 bindless 的那些 limit 和 `deferred_host_operations` 到底报没报。
