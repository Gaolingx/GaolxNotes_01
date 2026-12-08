# GPU直方图原子竞争

## 🧑‍💻 User

为什么在gpu上执行类似"直方图"类的操作必须注意原子操作高竞争地址问题？

---
## 😀 默认助手 (7)

## 一句话结论

直方图是**写地址由数据决定**的规约：$N$ 个线程（百万级）只写 $B$ 个地址（几十到几千）。只要数据分布出现偏斜，硬件就必须把这些“同一地址的读-改-写”**串行化**，于是核函数会从“受带宽限制”变成“受单个地址的串行吞吐限制”，而且**增加线程、提高占用率都无法改善**。这就是必须专门处理高竞争地址的原因。

---

## 一、硬件为什么必须串行化

### 1. 同一地址的原子操作在硬件上是排队执行的

原子加法是读-改-写（RMW），无法用简单的写合并实现。对同一地址的并发原子请求，硬件只能一个一个处理：

| 层级 | 串行粒度 | 后果 |
|---|---|---|
| Warp 内 | 同一 warp 中命中同一 bin 的 lane 会被拆成多次 replay | 一条指令会展开成 $m$ 次发射（$m$ = 该 warp 内该 bin 的最大重复次数）|
| Shared memory | 同一个 bank 上的原子操作会串行执行 | 热 bin 会占用整个 bank，并连带阻塞落到同一 bank 的其他 bin |
| Global/L2 | 该 L2 slice 上同一地址每周期只能完成约 1 次 | 全 GPU 的原子吞吐只使用到一个 slice |

### 2. 热点地址只会使用 L2 的一个 slice

全局原子操作在 L2 完成。L2 按地址哈希切成几十个 slice，每个 slice 每周期大致能处理 1 个原子操作。**一个热点 bin 只会由对应一个 slice 服务**，于是：

$$
\text{有效原子吞吐} \approx \frac{1}{S}\ \text{峰值},\qquad S \approx \text{几十}
$$

即使偏斜不严重，这一点也会表现为“平均只用到 1/30 ~ 1/100 的原子单元”。

### 3. 地址不合并，sector 被打散

普通写会按 32 字节 sector 合并；而直方图的写地址是随机的，一个 warp 的 32 个原子操作常常落在 32 个不同 sector 上，导致请求数变成 32 倍。再加上 bin 密集时**相邻 bin 落在同一 sector/L2 line**，不同 bin 也会因为共用同一个 slice 而互相排队（即“伪竞争”）。

---

## 二、代价模型：竞争会以“超线性”方式拖慢性能

对单个 warp：

$$
T_{\text{warp}} \;\approx\; \Big(\max_{a} m_a\Big)\cdot t_{\text{atomic}},
\qquad m_a = \#\{\text{该 warp 中写地址 } a \text{ 的 lane}\}
$$

对整体核函数，如果最热的 bin 占比为 $p$（例如背景色占画面 50%）：

$$
T \;\gtrsim\; pN \cdot t_{\text{atomic}},
\qquad t_{\text{atomic}} \sim \text{数百周期（延迟）或 }1\text{ op/clk（吞吐）}
$$

代入数量级：$N=10^9$、$p=0.5$、原子吞吐 1 op/clk @ 1.5 GHz

$$
T \gtrsim 5\times10^{8}\ \text{clk} \approx 0.33\ \text{s}
$$

而同一个核函数如果只受带宽限制，本应约为 $10^9\,\text{B} / 2\,\text{TB/s} \approx 0.5\ \text{ms}$，**相差三个数量级**。这就是典型的“多一个 hot bin 把整个 kernel 拖崩”。

**关键**：这是**吞吐上限**，不是延迟问题。增加 warp 只会让更多请求进入同一队列，也就是说，扩展性曲线会出现完全平台期。

---

## 三、连锁反应（不只是变慢）

- **阻塞整个内存流水线**：replay 消耗 LSU/MIO 发射槽，warp 会卡在 `mio_throttle` / `long_scoreboard`，连同kernel 里其他正常的 load/store 一起被拖累。
- **测量结果误导调优方向**：用简单的 `atomicAdd` 写法的 kernel 看起来“occupancy 已满、带宽却只有 3%”，很容易被误判成“数据太小”。
- **正确性/可复现性**：同地址原子操作的顺序不确定。整数计数没有影响，但 float 直方图/加权直方图的求和结果**每次运行都不同**，会破坏 bitwise 可复现性；需要确定性时得改用排序或固定顺序归约。
- **多卡/分区场景更糟**：热点 bin 可能跨 NVLink/PCIe 落下，导致延迟再放大一个量级。

---

<details>
<summary><b>四、什么时候其实没问题（避免过度工程）</b></summary>

- 分布近似均匀、且 $B \gg 32$（如 65536 bin 的哈希直方图）：warp 内冲突极少，平均 replay $\approx 1\sim 2$，朴素原子操作就够快。
- $B \ge$ 并发线程数，且数据随机：冲突概率 $\sim 1/B$。
- 判断标准：**看“最大 bin 占比 $p$”而不是“bin 数量”**。真实数据（图像背景、文本字符分布、power-law 图度分布）几乎总是偏斜的，所以才默认要警惕。
</details>

---

<details>
<summary><b>五、标准解法（按性价比排序）</b></summary>

### 1. Shared memory 私有化（最常用，先做这一步）
把直方图放进 shared memory，块内原子操作比 global 快一个数量级；每块最后只做 $B$ 次 global 原子。

```cuda
__global__ void hist_smem(const uint8_t* data, size_t n, unsigned* out, int B) {
    extern __shared__ unsigned s[];              // B 个计数
    for (int b = threadIdx.x; b < B; b += blockDim.x) s[b] = 0;
    __syncthreads();
    for (size_t i = blockIdx.x*blockDim.x + threadIdx.x; i < n;
         i += gridDim.x*blockDim.x)
        atomicAdd(&s[data[i]], 1u);              // 共享内存原子
    __syncthreads();
    for (int b = threadIdx.x; b < B; b += blockDim.x)
        if (s[b]) atomicAdd(&out[b], s[b]);      // global 只 B 次
}
```

### 2. 每 warp 一份子直方图（消除 warp 间竞争）
```cuda
__shared__ unsigned s[NWARPS][B + PAD];          // PAD 打破 bank 对齐
```
- 消除 warp 之间的串行化，只剩 warp 内冲突。
- 代价：`NWARPS × B × 4B` 的 shared memory，会压低 occupancy；$B$ 较大时要权衡，或按 warp 组（如 4 warps 一份）分组私有化。
- `PAD = 1` 常常能把热 bin 的 bank 冲突打散。

### 3. Warp 聚合原子（Volta+ 推荐，几乎纯赚）
先算出 warp 内每个不同 bin 的票数，每个 bin 只派 1 个代表做 1 次原子：

```cuda
unsigned mask   = __match_any_sync(0xffffffffu, bin);
int      leader = __ffs(mask) - 1;
if ((threadIdx.x & 31) == leader)
    atomicAdd(&hist[bin], __popc(mask));         // 32 次 → k 次
```
最坏情况（32 lane 同 bin）把 32 次原子压成 1 次，直接消灭最恶性的竞争。

### 4. 少 bin 时用 ballot/popc，零原子
$B \le 32$（或分几段 32）时，用 `__ballot_sync` + `__popc` 直接在寄存器里数票：

```cuda
for (int b = 0; b < 32; ++b) {
    unsigned cnt = __popc(__ballot_sync(0xffffffffu, bin == b));
    if (lane == 0) acc[b] += cnt;   // acc 常驻寄存器
}
```
$B$ 很小（如 2~16 bin）时这是最快的，但复杂度 $O(B)$/元素，$B$ 大就别用。

### 5. 区分 ATOM 和 RED
不改用返回值时，编译器会发射 `red.global.add`（无回程、不等待），比 `atom` 便宜很多：

```cuda
atomicAdd(&out[b], s[b]);          // ✅ 不使用返回值 → RED
unsigned old = atomicAdd(&x, 1u);  // ❌ 用了返回值 → ATOM，必须等 round-trip
```
**不要把 `atomicAdd` 的返回值拿来“顺便”判断**，那会把 RED 退化成 ATOM。

### 6. 两阶段/分层归约
先写“每块一份”的 global 偏直方图（`out[block][bin]`），再用第二个 kernel 做归约。用带宽换掉竞争，bin 数大且块数多时很有效。

### 7. 排序法
`cub::DeviceRadixSort` 后做 run-length 计数：完全无原子、结果确定、对极端偏斜免疫。代价是排序的 $O(N\log)$ 与带宽；$B$ 极大或需要确定性时选它。

### 8. 稀疏/哈希直方图
$B$ 巨大（如 32 位哈希）时，用块内共享内存哈希表 + 溢出合并，避免为几百万 bin 分配/清零全量内存（清零本身就可能是瓶颈）。
</details>

---

<details>
<summary><b>六、怎么诊断（Nsight Compute 关键指标）</b></summary>

| 指标 | 看什么 |
|---|---|
| `lts__t_sectors_op_atom` / `l1tex__t_requests_pipe_lsu_mem_global_op_atom` | 比值 = **平均每请求的 replay 数**，>2 就说明有显著竞争 |
| `smsp__inst_executed_op_shared_atom` | shared 侧原子量与 bank 冲突（配 `l1tex__data_bank_conflicts_pipe_lsu_mem_shared`）|
| L2 slice 利用率分布 | 是否有个别 slice 被打满（热点地址的直接证据）|
| `WarpStateStats` | `mio_throttle`、`long_scoreboard` 占比高 → 原子队列堵塞 |
| 标定实验 | 同一 kernel 跑“打乱 bin 映射”版本（如 `bin = hash(bin)`）作对照，速度暴涨即确认竞争 |

实践做法：**先用 `hash(bin)` 假映射做一次 A/B 测试**，如果速度天差地别，说明你正被热点地址锁死。
</details>

---

<details>
<summary><b>七、其他后端（AMD / SYCL）的差异</b></summary>

- **AMD（ROCm/HIP）**：`atomicAdd` 走 L2 原子单元，同地址同样串行；wavefront 内同地址原子也会拆分。shared 侧用 `__builtin_amdgcn_ds_add`（LDS 原子），bank 冲突模型与 NVIDIA 不同（32 bank，需注意 64-bit 模式）。
- **SYCL/oneAPI**：`atomic_ref` 的 `fetch_add` 是 ATOM 语义；只需累加时用 `atomic_ref::fetch_add` 的返回值忽略，或视后端是否降级为 RED。
- 三者共同的结论一致：**先私有化，再聚合，最后才考虑直方图规模与排序**。
</details>

---

<details>
<summary><b>八、常见问题清单</b></summary>

1. 只用朴素 `atomicAdd` 到 global：偏斜数据下必然异常缓慢。
2. 有 shared memory 私有化，但**忘了 `__syncthreads()`** 就合并 → 结果错。
3. 合并阶段用 `if (s[b])` 过滤，却仍对 0 计数做原子操作（无害但浪费）。
4. 用了 `atomicAdd` 的返回值 → RED 退化成 ATOM。
5. 每 warp 一份子直方图时**没加 PAD**，热 bin 全落同一 bank。
6. shared memory 开太大，occupancy 掉到 1~2 个 block/SM，反而更慢。
7. 忘了清零 / 复用 buffer 时残留上次计数。
8. 需要 bitwise 可复现时仍用 float 原子累加。
9. 块数过多导致第二阶段 global 原子仍有竞争 → 用两阶段归约。
10. bin 数极大时先 `cudaMemset` 整个数组再统计，清零本身成为瓶颈。
</details>

---

**核心记忆点**：直方图的成本不是 $O(N)$，而是 $O\big(\max_a(\text{访问 } a \text{ 的线程数})\big)$ 决定的下界；竞争地址是**吞吐瓶颈而非延迟瓶颈**，所以正确答案永远是**减少落到同一地址的请求数**（私有化 + 聚合），而不是加线程或调 occupancy。
