# CUDA持久化线程调度概念解析

## 🧑‍💻 User

cuda编程中的persistent thread scheduling概念是什么

---
## 😀 默认助手 (7)

# Persistent Thread Scheduling（持久化线程调度）

## 一句话定义

**持久化线程调度**是一种把“任务分配”从**硬件**移到**软件**的 CUDA 编程模式：核函数启动的线程块（CTA）总数**恰好等于（或略多于）GPU 一次能同时驻留的数量**，每个线程块在核函数内部用循环（grid-stride loop 或原子变量队列）**反复领取新任务**，直到所有任务处理完毕才退出。

与之相对的是**默认模型**：为每个工作项各启动一个线程，启动的网格远大于硬件容量，然后交给 GPU 的 **work distributor**（硬件块调度器）在 SM 腾出空位时不断补充新的 CTA。

---

## 两种调度方式的对比

| 维度 | 默认（硬件调度） | 持久化线程（软件调度） |
|---|---|---|
| 谁决定哪个 CTA 在哪个 SM 上运行 | 硬件块调度器 | 依然是硬件，但你**控制了 CTA 总数**，因此“谁下一步干什么”由软件（原子计数器）决定 |
| 任务分配粒度 | 静态：CTA ↔ 工作项一一对应 | 动态：CTA 在运行时领取任务，天然支持负载均衡 |
| CTA 启动与在波次之间切换的开销 | 很便宜，但存在“波次量化”（wave quantization）/ 尾部效应 | 无波次切换，但仍需原子操作与同步开销 |
| 跨任务复用寄存器/共享内存状态 | 不行（新 CTA 从零开始） | 可以（状态一直驻留，避免反复初始化） |
| 跨工作项的软件流水（预取下一块数据同时计算当前块） | 难做，因为 CTA 不知道自己何时被调度 | 容易做（双缓冲 + `cp.async` / TMA） |
| 网格级同步（grid sync） | 不可行 | 可行，但**必须**用 cooperative launch |
| 多个 stream 与多个 kernel 并发 | 支持 | 若占满所有 SM，则会挤掉其他 kernel |

---

## 动机：到底为什么这么做

1. **软件流水与延迟隐藏。** 在默认模式下，一个新 CTA 启动后必须先发起内存请求、再阻塞等待，这段时间 SM 只能靠同一个 SM 上的其他 CTA 来掩盖延迟。持久化 CTA 可以自己实现“加载第 $i{+}1$ 块、计算第 $i$ 块”的流水，还可以配合 `cp.async` / `mbarrier` / TMA 把访存与计算重叠起来。
2. **解决不规则负载的不均衡。** 图遍历、稀疏矩阵、光线追踪、数据库查询这类任务的工作量差异极大。如果静态地为每个工作项分配一个 CTA，就会出现“有些 SM 早已空闲、另一些 SM 还在慢慢跑”的尾部效应；可以用 `atomicAdd` 实现工作窃取（work stealing），动态地把任务分发出去。
3. **跨工作项复用状态。** 把只初始化一次的查找表、权重、trie、哈希表放进 shared memory 或寄存器，使它们在成千上万个工作项之间连续保留。
4. **网格级同步与生产者/消费者模型。** `cooperative_groups::this_grid().sync()` 要求所有 CTA 同时驻留 —— 这正是持久化线程的前提条件。
5. **常驻服务式 kernel（常驻 kernel / megakernel）。** 让 kernel 长时间运行，从设备端队列不断取出输入（host 写队列、设备端轮询）。这在低延迟推理、实时信号处理里出现过；历史上 Tzeng 等人在 2010 年提出的 *megakernel* 就基于这个思路。

> 术语辨析：**persistent threads** 强调“线程数量固定，循环处理任务”（Aila & Laine 在 2009 年用它做光线追踪遍历）；**persistent kernel** 更强调“kernel 长时间不退出，从队列取活”。二者常常指同一套机制。

---

## 实现骨架

**第一步：算出真正能驻留的 CTA 数量。**

```cpp
int blocksPerSM = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &blocksPerSM, persistent_kernel, blockSize, dynamicShmemBytes);

int smCount = 0;
cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, 0);

int gridSize = blocksPerSM * smCount;   // 恰好一波，不多不少
```

**第二步：在核函数内部用原子计数器领取任务（动态负载均衡）。**

```cpp
__global__ void persistent_kernel(const Task* tasks, int nTasks,
                                  int* __restrict__ counter) {
    __shared__ int s_idx;

    while (true) {
        if (threadIdx.x == 0) s_idx = atomicAdd(counter, 1);   // 每 CTA 领一个
        __syncthreads();                                        // 广播给整个 CTA
        int idx = s_idx;
        if (idx >= nTasks) break;                               // 活干完了
        process(tasks[idx]);                                    // 真正的计算
        __syncthreads();                                        // 复用 shared mem 前必须同步
    }
}
```

**优化要点**

- **分块领取（chunking）**：每次 `atomicAdd(counter, CHUNK)` 领一段连续任务，以显著降低原子操作争用；CHUNK 太小，原子开销会明显增加，太大则失去负载均衡。
- **自旋等待（用于生产者/消费者模型）**：加 `__nanosleep(100)`（sm_70+）来退避，用 `volatile` 或 `__threadfence()` 保证可见性，不要空转（busy loop）。
- **需要网格级同步**：用 `cooperative_groups::this_grid().sync()`，并通过 `cudaLaunchCooperativeKernel` 启动 —— 只有它会**校验**网格确实能同时驻留。
- **计数器复位**：动态领取计数器必须在每次启动前清零（`cudaMemsetAsync`），或者让最后一个退出任务的 CTA 负责复位，否则下一轮运行的计数会从错误状态开始。

---

## 关键风险

1. **没有抢占保证，自旋可能死锁。** 普通 `<<<>>>` 启动**不保证**你的 CTA 全部同时驻留；如果 CTA A 自旋等待 CTA B 的数据，而 B 还没被调度，就会永久死锁。跨 CTA 同步务必用 cooperative launch（或在 Hopper/Blackwell 上使用 thread block cluster，它保证 cluster 内的 CTA 同时驻留）。
2. **占满 GPU 会影响并发。** 一个吃满所有 SM 的持久化 kernel 会阻塞同一设备上其他 stream 和进程的 kernel（虽然 Volta+ 的指令级抢占可以缓解这一点，但**不能依赖**它）。
3. **寄存器压力。** 想达到最大驻留率，就必须把寄存器用量压到低占用档位；占用率一旦下跌，“一波”公式失效，程序仍能跑，但已经失去意义。
4. **一旦发生 bug 就更难调试、更难移植**：没有自动的尾部处理、边界处理，任务的种族问题全部由你负责。
5. **常常没有收益。** 硬件 work distributor 本身非常高效；如果 kernel 是“规则、计算密集、无需跨任务状态”的，直接使用大网格 + grid-stride loop 通常一样快，甚至更快。

---

## 什么时候该用、什么时候别用

✅ 适合：不规则的负载需要动态均衡、需要网格级同步、需要跨任务保留状态、需要手工软件流水、常驻服务式 kernel。

❌ 不适合：规则密集计算（GEMM 类，CUTLASS 的高性能 kernel 通常仍是普通网格）；多 stream 并发是核心需求的场景；启动开销是唯一动机的场景 —— 这种情况应该改用 **CUDA Graphs**（把启动开销压到接近零）或 **Programmatic Dependent Launch**（`cudaGridDependencySynchronize` / `cudaTriggerProgrammaticLaunchCompletion`，让相邻 kernel 重叠启动），而不是用持久化线程硬抗。

---

## 与几项现代特性的关系

- **Thread Block Clusters**（sm_90+）：cluster 内的 CTA 保证同时驻留，可用 `cluster.sync()`，这就部分替代了“用 cooperative launch 来获得驻留性保证”这一需求。
- **`cp.async` / TMA + mbarrier**：让流水线可以写得很简洁，弱化了“必须持久化才能做预取”这一论点。
- **CUDA Graphs**：把多次小 kernel 的启动开销问题从根上解决。
- **Hopper/Blackwell 的高性能库**（cuDNN、FlashAttention 等）里仍有“persistent kernel”版本，但动机已经变成“整块权重或 KV cache 常驻 + 跨分块保持状态”，而不只是“减少调度开销”。

**一句话总结**：持久化线程调度本质上是把 CTA 当作**工作线程池**来用（不随任务数量伸缩），用软件队列取代硬件的“每任务一个 CTA”分配，换来动态负载均衡、跨任务状态复用、软件流水和网格同步的能力；代价是必须自己承担驻留性保证（cooperative launch / cluster）、死锁风险和并发损失。
