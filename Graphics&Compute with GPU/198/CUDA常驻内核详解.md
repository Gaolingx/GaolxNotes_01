# CUDA常驻内核详解

## 🧑‍💻 User

什么是cuda Persistent kernel

---
## 😀 默认助手 (7)

# CUDA Persistent Kernel（常驻内核）

## 一句话定义

**Persistent kernel 是指启动一次、长时间驻留在 GPU 上不退出，由内部循环持续“领取并处理任务”的 kernel。** 它把 GPU 的传统模型——每处理一批任务就启动一次 kernel——改成**只启动一次、反复取任务**：由 kernel 内部的软件循环反复领取并处理任务，任务来源可以是全局内存任务队列、其他 kernel、网络数据或 device 端 flag。

关键点：它的本质是**用软件调度取代硬件块调度**。硬件 block scheduler 在 kernel 启动时一次性分发完所有 block，而 persistent kernel 的 block 数量固定且有限，它们靠循环反复工作。

---

## 为什么需要它

传统 kernel 模型有三个硬性限制：

| 问题 | 说明 |
|---|---|
| **Launch 开销** | 每次 kernel launch 有 $2\sim10\,\mu s$ 的 CPU/驱动侧开销，如果 kernel 只有几微秒，那么开销几乎占主要部分 |
| **Tail effect** | wave 不整除时最后一波 block 只占部分 SM，尾部利用率骤降 |
| **跨 block 无法同步** | 普通 kernel 内 block 之间不能安全同步（`__syncthreads()` 只管一个 block） |

Persistent kernel 用“**少量 block + 内部取任务循环**”一次性解决这些问题：
- 整个任务批次只付一次 launch 开销；
- 任务粒度可以细到一条 warp 的 work，队列空了就自适应，没有 wave 尾部；
- 配合 Grid 级同步，可以在**一个 kernel 内**执行任意多个 phase。

---

## 三种典型形态

### 形态 1：工作队列式（最常见的持久化取任务模型）

grid 大小 = SM 数 × 每 SM 可驻留 block 数，每个 block 用 `atomicAdd` 从全局计数器取任务号，取到超出范围就退出。

```cuda
__global__ void persistent_worker(const int* tasks, int n_tasks,
                                  int* counter, float* out) {
    __shared__ int s_task;
    while (true) {
        if (threadIdx.x == 0) s_task = atomicAdd(counter, 1);  // 领任务
        __syncthreads();
        int t = s_task;
        if (t >= n_tasks) break;          // 取空 → 全体退出（block 内一致）

        // ---- 处理一条任务 ----
        int i = t * blockDim.x + threadIdx.x;
        out[i] = process(tasks[i]);

        __syncthreads();                  // 防止下一轮覆盖 s_task
    }
}
```

Host 侧：`counter` 必须先 `cudaMemsetAsync` 归零。这种模式适合任务量巨大、粒度不均匀、需要动态负载均衡的场景（图算法、粒子遍历、稀疏计算）。

### 形态 2：多 phase + Grid 同步（cooperative kernel）

用 `cooperative_groups::grid_group::sync()` 做全 grid 屏障，把原来的 N 次 kernel launch 合并成 1 次。

```cuda
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void iterative_solver(float* a, int n, int iters) {
    cg::grid_group grid = cg::this_grid();
    for (int it = 0; it < iters; ++it) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x;
             i < n; i += gridDim.x * blockDim.x)
            a[i] = 0.25f * (a[i-1] + a[i+1] + a[i-n] + a[i+n]);
        grid.sync();                      // 全 grid 屏障，等价一次 launch 的边界
    }
}
```

**必须用协作启动**，并且 grid 尺寸必须能**全部驻留**，否则 `grid.sync()` 会直接死锁：

```cuda
int numSMs;
cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, 0);

int blocksPerSM;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &blocksPerSM, iterative_solver, BLOCK, 0);   // 实测 occupancy 上限

dim3 grid(numSMs * blocksPerSM);                 // 刚好填满，一个不多
dim3 block(BLOCK);

void* args[] = {&a, &n, &iters};
cudaLaunchCooperativeKernel((void*)iterative_solver,
                            grid, block, args, 0, 0);
```

> 多卡也可用 `cudaLaunchCooperativeKernelMultiDevice` 做跨 GPU 的 `grid.sync()`（依赖 NVLink/P2P），常用于多卡流水线的相位对齐。

### 形态 3：设备端常驻服务（GPU-initiated）

kernel 自己成为“服务器”：轮询一个 device 端 flag 或队列，主机或其他 GPU 或网卡往队列里投递请求。这是 **GPU-initiated communication** 的核心，也是低延迟推理框架（DeepEP / NVSHMEM / FlashMLA 类实现）为什么能省掉 launch 往返的原因：通信与计算在同一个常驻 kernel 里流水重叠，延迟不再是 $\text{launch overhead} \times \text{rounds}$。

```cuda
// 简化：常驻 kernel 内 producer-consumer + warp specialization
__global__ void comm_compute_service(volatile int* flag, int* buf, int n) {
    while (true) {
        while (atomicAdd((int*)flag, 0) == 0) __nanosleep(50);  // 忙等请求
        __threadfence();                                  // 保证看到写入数据
        // 处理 buf 中的数据（可拆给不同 warp 做通信/计算）
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            buf[i] = buf[i] * 2;
        __threadfence();
        if (threadIdx.x == 0) atomicExch((int*)flag, 0);  // 应答
        __syncthreads();
        if (/* 收到终止信号 */ false) break;
    }
}
```

---

## 关键约束与坑（这部分最容易出问题）

<details>
<summary><b>点击展开：7 个必须注意的问题</b></summary>

1. **驻留性（residency）是硬性要求**。`grid.sync()` 依赖所有 block 同时活着。用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 计算，并用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 的返回值，**不要手写 `numSMs * 32`** 这种猜测。寄存器用量、shared memory、甚至驱动预留都会让实际驻留数低于预期。

2. **内核独占性**：persistent kernel 占满 SM 后，同 GPU 上其他 stream 的 kernel 拿不到资源，会被完全阻塞。**不要让常驻 kernel 和别的计算流并发**，否则就是排队等它结束。

3. **可见性靠手动保证**：跨 block 通信必须用 `volatile`、`__threadfence()`、`atomic` 三件套之一，编译器不能自动帮你 memory-ordering。忙等 flag 必须配 `__threadfence()` 或 acquire/release 语义，否则会读到旧值或死循环。

4. **退出条件必须 block 内一致**。`break` 若由 `threadIdx.x == 0` 决定，其他线程不知道，`__syncthreads()` 会挂死。用 shared memory 广播 + 一致判断。

5. **无法抢占**：长跑 kernel 会拖慢调试、CUDA 事件计时、以及依赖 watchdog 的图形/显示环境（TDR）。生产上必须设计**退出信号**（命令队列里的 shutdown 请求），不能靠“反正最后会跑完”。

6. **不一定是性能胜利**。常驻意味着空闲时也占着 SM、占着功耗和 L2 配额。如果任务是“一次性大块”的，普通 kernel 或 CUDA Graph 更优。

7. **调试/工具受限**：`cuda-gdb`、`compute-sanitizer` 对无限循环 kernel 体验很差；建议加编译期或运行时开关，把“常驻”降级成“单趟执行”用于验证算法。

</details>

---

## 何时该用 / 何时别用

**该用：**
- 任务批次很多、单个 kernel 极短（$<10\,\mu s$），launch 开销占比高；
- 需要 kernel 内多次全局同步的迭代算法（多重网格、图 BFS 层次推进、迭代求解器）；
- 低延迟通信 / GPU-initiated I/O（DeepEP、NVSHMEM、自定义 all-to-all）；
- 服务化推理中“请求到达即处理”的常驻调度器；
- 任务粒度极不均匀、需要动态负载均衡。

**别用：**
- 一次性、粗粒度、SM 能跑满的普通算子——收益为负；
- 需要多个 kernel 并发抢占 SM 的场景；
- 只是想要“减少 launch 开销”：先用 **CUDA Graph**（把 N 次 launch 变成一次提交，粒度仍是 kernel），它更简单、无驻留约束，通常先试它；
- 对可调试性、可移植性要求高的库代码。

---

## 一句话对照表

| 方式 | 减少 launch 开销 | 支持全局同步 | 需要驻留约束 |
|---|---|---|---|
| 普通 kernel 序列 | ✗ | ✗ | ✗ |
| CUDA Graph | ✓（提交侧） | ✗ | ✗ |
| Persistent + 工作队列 | ✓✓ | ✗ | 建议但不强制 |
| Persistent + `grid.sync()` | ✓✓ | ✓ | **强制** |
| 设备端常驻服务 | ✓✓✓ | 可选 | **强制** |

> 补充区分：早期文献里的 **persistent threads** 特指“线程数固定、每个线程循环处理多个数据的编程模型”（即今天的 grid-stride loop），而 **persistent kernel** 强调的是“kernel 不退出、持续服务”。两者相关但不是同一概念——前者是并行模式，后者是调度模式。
