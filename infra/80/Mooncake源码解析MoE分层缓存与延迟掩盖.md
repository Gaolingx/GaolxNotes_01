# Mooncake源码解析MoE分层缓存与延迟掩盖

## 🧑‍💻 User

阅读mooncake源码，讲解这玩意处理现在的moe模型时，怎么看待vram/系统ram/ssd的层级，以及权重缓存和调度策略，来缓解vram普遍不足但是尽可能掩盖延迟

---
## 😀 默认助手 (7)

我先确认仓库和整体结构，然后逐层读源码。

我把 `kvcache-ai/Mooncake` 的 `main` 分支源码和设计文档都过了一遍。先说结论，再往下钻到源码级。

> **覆盖说明**：GitHub API 的 tree 接口被限流（403），所以文件清单取自 `mooncake-store/src/CMakeLists.txt`（这份是权威的）。我逐字读了 `allocation_strategy.cpp`、`local_ssd/manager.h`、`weight_management.h`、`weight_store_manager.h`、`weight_residency_planner.{h,cpp}`、`local_hot_cache.h`、`eviction/offloading_reclaimer.cpp`；文档读了 Store 设计（1–850/943 行，尾部 segment registration 一小段没读）、SSD Offload、SSD Prefetch、Conductor、Mooncake EP。**没有**读 `master_service.cpp` 主体（太大），相关结论来自文档 + 周边源码交叉印证。

---

## 一句话结论

Mooncake 对"VRAM 不够"的答案不是**"把 MoE 专家权重按 token 从 SSD 流式分页进 VRAM"**（那是 KTransformers / llama.cpp 那条路线，Mooncake 没做），而是：

1. **把 VRAM 从"存东西的地方"改造成"只做计算的地方"** —— KV cache / prefix / (在大规模 rollout 场景下) 权重全部外置到 DRAM/SSD 池，VRAM 只留热工作集；
2. **用"多副本 + 分层谓词 + 缓存感知路由"把延迟藏起来** —— 请求不发给最快的机器，而发给**已经有这段 prefix 的最高层级**的机器；
3. **权重的分层是"粗粒度、亲和单元级、人工/pin 驱动"的容量规划**，不是细粒度 pager。

---

<details>
<summary><b>一、先纠正一个容易误解的点：VRAM 在 Mooncake 里到底算不算"一层"</b></summary>

这是理解全篇的关键。Mooncake Store 的对象空间里，**默认最低层是 DRAM，不是 VRAM**。

`Client` 类的双重身份决定了这件事（见 Store 设计文档）：
- 设 `global_segment_size > 0` → 它贡献一块**连续 DRAM** 作为分布式 KV 池的一个 `segment`；
- 设 `local_buffer_size > 0` → 它有一块常驻的 **staging buffer**（`ClientBufferAllocator`，注册给 Transfer Engine 一次，之后复用）。

所以 VRAM 不是 Store 的一层，**VRAM 是引擎的私有领地，Mooncake 只通过三条缝渗进去**：

| 缝隙 | 源码位置 | 干什么 |
|---|---|---|
| 加速器设备抽象 | `device/accelerator_device.cpp`、`cuda_ipc_buffer.cpp`、`hip/ascend/sunrise/xpu_accelerator_device.cpp` | 让 TE 能直接以 device pointer 为源/目的做 D2D/H2D/D2H |
| CUDA IPC 直读 | `batch_get_into_cuda_ipc` | 跨进程直接写进别人的 VRAM，绕过 host |
| 同进程 pinned restore arena | `FileStorage` SSD→GPU 路径 | SSD 读进 quota 受限的 pinned arena，再 H2D 到调用方 GPU slice，tensor 用 source offset 避免二次 staging |

真正的五层（按 `ReplicaType` + 选路顺序）：

| 层 | 载体 | 谁拥有 | 选路优先级 |
|---|---|---|---|
| VRAM | 引擎 / EP buffer | 引擎（Mooncake 不管理） | — |
| `MEMORY` | DRAM segment | Store real client | 本地 `MEMORY` 最高 |
| `NOF_SSD` | NVMe-oF 目标 | 存储节点 | 本地 > 远端 |
| `SHARED_NVME_KV` | NVMe KV namespace（`nvme_kv/`，io_uring + `NVME_URING_CMD`） | 共享块设备 | 中 |
| `LOCAL_DISK` | 本机 SSD（`FileStorage` + `BucketStorageBackend`） | real client 自己 | 低 |
| `DFS` / `DISK` | 分布式 FS（3FS/posix/kvcs）/ 遗留共享 FS | 共享 | 最低 |

文档里那条精确的选路顺序值得记住：

$$\text{local MEMORY} > \text{local NOF\_SSD} > \text{remote MEMORY} > \text{remote NOF\_SSD} > \text{SHARED\_NVME\_KV} > \text{LOCAL\_DISK} > \text{DFS} > \text{DISK}$$

**这就是它的"层级观"：层级不是按介质排的，是按"访问代价 + 拓扑距离"联合排的。** 一块远端 DRAM 排在本地 SSD 前面 —— 因为在 8×400Gbps RoCE 上（TE 实测 190 GB/s）远端 DRAM 比本地 NVMe 顺序读更快。

</details>

---

<details>
<summary><b>二、权重子系统：这是最贴近你问题的部分，但也是限制最多的部分</b></summary>

`src/CMakeLists.txt` 里有四个文件，构成一套完整的"权重驻留"子系统：

```
weight_store_manager.cpp      # 生命周期/租约/导入/迁移编排
weight_metadata_store.cpp     # 元数据 + 持久化 + OpLog 快照
weight_residency_planner.cpp  # ★ 热冷切分的实际算法
weight_metadata_store.h       # 状态机定义
```

### 2.1 状态机：驻留状态和可用性状态是**正交**的

```cpp
enum class WeightAvailabilityState { IMPORTING, READY, DEGRADED, DELETING, DELETED };
enum class WeightResidencyState    { UNKNOWN, HOT, COLD, MIXED, ABSENT };
enum class WeightMigrationMode     { PINNED, MANUAL, AUTO };
```

可用性管"能不能用"，驻留管"热的那部分占多少"。校验函数强制两者自洽（`ValidateWeightRevisionMetadata`）：

$$
\text{residency}=\text{HOT} \Rightarrow \rho_{\text{obs}} = 1.0,\quad
\text{COLD/ABSENT/UNKNOWN} \Rightarrow \rho_{\text{obs}} = 0.0,\quad
\text{MIXED} \Rightarrow 0 < \rho_{\text{obs}} < 1
$$

其中 $\rho_{\text{obs}}$ = `observed_hot_ratio`，是**实测**热区占比，不是配置值。这意味着 master 会用真实驻留量去反查策略是否被执行了 —— 是审计而不是信任。

⚠️ **重要限制**：`ValidateWeightStoragePolicy` 里写着

```cpp
if (policy.migration_mode == WeightMigrationMode::AUTO) {
    return WeightValidationResult::Failure("AUTO migration is not supported yet");
}
```

**自动迁移没实现**。只有 `PINNED`（钉死不迁）和 `MANUAL`（人下指令才迁）。所以它不是自适应 pager。

### 2.2 计划单位：`affinity_id` —— 这是 MoE 场景的真正抓手

```cpp
struct WeightAffinityUnit {
    std::string affinity_id;
    uint64_t logical_bytes{0};
};
```

`affinity_id` 是**亲和单元**：一个不可再分的驻留单位（导权重时通过 `WeightAffinityMappingEntry{key, size, affinity_id}` 声明，再算 `affinity_digest` 做完整性校验）。

对 MoE 来说，最自然的切法就是 **"一个专家在某个 rank 上的全部张量"作为一个 unit**。这样"热/冷"的边界天然对齐到专家粒度，而不会把一个专家的 gate_proj 留在 DRAM、up_proj 掉到 SSD —— 那种切法会让每次 dispatch 都变成随机 IO。

### 2.3 热冷切分算法（`weight_residency_planner.cpp`）—— 这是全篇最精巧的一段

问题形式化：给定单元集合 $U$、各单元字节 $b_u$、目标热占比 $\rho \in (0,1)$：

$$\min_{S \subseteq U}\ \Big| \sum_{u\in S} b_u - \rho \sum_{u\in U} b_u \Big| \quad \text{s.t. } S \neq \varnothing,\ S \neq U$$

这是**子集和 / 弱 NP-hard**。它用了两条分支：

**分支 A：单元数 ≤ 32（`kExactAffinityLimit`）→ 折半枚举精确解**

把 $U$ 对半切，各生成 $2^{16} = 65536$ 个子集和，右半排序去重（同和保留字典序最优的 mask），左半每个元素二分找最接近的 $target - lhs$，再看邻近 $\pm 2$ 个候选：

```cpp
constexpr size_t kExactAffinityLimit = 32;
const size_t middle = ordered.size() / 2;
const auto left  = Enumerate(ordered, 0, middle);          // 2^16
auto right = Enumerate(ordered, middle, ordered.size()-middle);
std::sort(right.begin(), right.end(), ...);
right.erase(std::unique(right.begin(), right.end(),
             [](auto& a, auto& b){ return a.bytes == b.bytes; }), right.end());
```

复杂度 $O(2^{n/2}\log 2^{n/2})$，**与字节量级无关** —— 这是关键，因为权重是 TB 级，任何按字节 DP 的做法都会炸。

注意 `LexicographicallyLess` 那个 tie-break：距离相同时取"低位 ID 优先"的 mask。这是为了**结果确定性** —— 同样的输入永远产出同样的切分，否则每次 reconcile 都会抖动，引发无意义的迁移。

**分支 B：单元数 > 32 → 前缀和 + 全集补最小元**

先按 `(logical_bytes, affinity_id)` 排序，然后只考虑两类解：

- 有序前缀 $P_i = \sum_{j\le i} b_j$，$i < n-1$；
- 补集 $U \setminus \{b_{\min}\}$（即去掉最小元）。

```cpp
for (size_t i = 0; i + 1 < ordered.size(); ++i) {
    prefix += ordered[i].logical_bytes;
    if (consider(prefix)) end = i + 1;
}
if (consider(total_bytes - ordered.front().logical_bytes)) { begin = 1; end = ordered.size(); }
```

代码注释给出了正确性论证，值得抄下来：

> Proper prefixes plus complement(min) span $[\min,\ \text{total}-\min]$, with gaps $\le \max$. Nearest distance is $\le \max/2$ inside that interval; outside it, the closest feasible endpoint is selected exactly.

翻成人话：**这套离散点覆盖了 $[\min,\ \text{total}-\min]$ 区间，相邻间隔不超过 $\max b_u$，所以区间内的近似误差 $\le \max b_u / 2$；而区间外（即 $\rho$ 极端小或极端大）就精确取端点。** 也就是说，误差上界由**最大的那个亲和单元**决定 —— 反过来说，只要你的专家大小均匀（MoE 天然如此），哪怕 256 个专家也能拿到非常好的近似。

这个设计选择很聪明：MoE 的专家尺寸基本一致，所以 $O(n\log n)$ 的贪心近似实际上就是最优附近。

</details>

---

<details>
<summary><b>三、KV 侧的缓存：分配、淘汰、租约、pin —— 四层保护伞</b></summary>

MoE 模型虽然权重吃 VRAM，但 **KV 的绝对量依然可观，而且直接决定 batch size**。Mooncake 在这块的策略更成熟。

### 3.1 分配：`random` / `free_ratio_first` / `ssd_free_ratio_first` / `cxl` / `local_first`

默认 `random`，追求吞吐；`free_ratio_first` 是 Best-of-N：

$$K = \min(6R,\ N_{\text{seg}}),\qquad \text{score}(s) = \frac{\text{free\_bytes}_s}{\text{total\_capacity}_s}$$

采样 $K$ 个、按 score 降序排、从高到低分配，不够再回退 random。开销 $O(K) + O(K\log K)$，而 $R$ 通常 1–3，所以 $K \le 18$。

设计动机写在文档里：**新加入的空 segment 被采样到时 score 必然第 1，所以扩容能立刻被填满**。这是 `random` 在大集群上"收敛慢"的补丁。

`ssd_free_ratio_first` 把 score 换成 SSD 剩余比例（`local_ssd_.GetUsage(client_id)`），`local_first` 走 host 亲和（`MOONCAKE_HOST_ID`），`cxl` 强制单副本打 CXL segment。

还有一层更细的：`allocation_strategy.cpp` 里的 `ResolvePlacement` + `PhysicalPlacement{rack, tray, physical_gpu, fabric_domain}`，做**四级拓扑降级**：

```
tier 0: same_rack && same_gpu && same_tray
tier 1: same_rack && same_gpu && !same_tray
tier 2: !same_rack && same_gpu      （跨 rack 同 GPU）
tier 3: !same_rack                  （任意，每个 rack 最多一个）
```

注释明确写着 **"Never leave the fabric"** —— 副本永远不出 fabric domain，跨 rack 时按 rack 去重（`dedup_rack`）。对 MoE 的 all-to-all dispatch 来说，这条约束直接决定了通信代价。

### 3.2 淘汰：不是 LRU 扫描，是"按租约到期时间分桶"

这是我觉得最值得抄的工程细节。`LeaseEvictionIndex`：

- 用 cacheline 对齐的 intrusive list hook 挂载在 route slot 上，**把 key 按 lease deadline 分到 100ms 的桶里**；
- 淘汰从最老的过期桶开始visit，**不扫全 keyspace**；
- 读操作延长租约时**不用立即搬家**（因为读远多于写）；
- worker 各自认领互不重叠的 shard-bucket 区间，按 deadline 升序，**自己回收自己的候选，而不是从中央 producer 领任务**。

触发条件（默认）：

$$\text{usage} > 90\%\ (\texttt{eviction\_high\_watermark\_ratio}) \Rightarrow \text{淘汰 } 5\%\ (\texttt{eviction\_ratio})$$

worker 线程数自动定标：

$$n_{\text{workers}} = \mathrm{clamp}\!\left(\left\lceil \frac{K_{\text{filed}}}{16{,}000{,}000} \right\rceil,\ 1,\ 64\right),\ \text{每次扫描前重算}$$

淘汰时"什么不能杀"，优先级非常清楚：

1. **活跃租约**（`default_kv_lease_ttl` 默认 10s）—— 保护正在被读的；
2. **hard pin**（无过期，`ReplicateConfig::with_hard_pin`）；
3. **有 in-flight task 钉住的副本**（offload / replication / move 正在拷贝的）；
4. **soft pin**（默认 30min，`max_kv_soft_pin_ttl` 上限 7 天，`allow_evict_soft_pinned_objects=true`）—— 只在没有别的可淘汰时才动。原始设计意图就是**系统 prompt / few-shot 模板**这类"每次请求都要，但重算一次 prefill 极贵"的对象。

soft pin 有一个深刻的细节：**它是 runtime-only 的，不进快照也不进 OpLog**。HA 切主后所有对象降级成普通 cache。理由是 —— 缓存优先级不该被持久化，否则一次主从切换就会把错误的流行度判断冻结下来。

### 3.3 客户端热门层：带**二次准入**的 LRU

`local_hot_cache.h` 是一个比 Store 更贴近引擎的小 cache：

```cpp
struct LocalHotCacheConfig {
    size_t total_size_bytes = 0;
    size_t block_size_bytes = 16 * 1024 * 1024;   // 16MB 块
    bool   use_shm = false;                        // memfd 跨进程共享
    uint8_t admission_threshold = 2;               // ← 准入阈值
};
```

几个细节：
- **deferred LRU touch**：`HotMemBlock::accessed` 是个 flag，命中只置位，真正的 LRU splice 攒批在 `drainDeferredTouches()` 里做 —— 避免每次命中都抢锁；
- **异步填充 + generation fence**：`HotCachePutToken{cache_epoch, key_generation}`，异步 memcpy 完成回来时校验 token 是否还有效，失效就直接还给 free pool，防止"旧数据覆盖新数据"；
- `admission_threshold = 2`（我推断是"命中两次才准入"的二次准入思路，字段本身没写注释，这点我标注为推断）—— 对大对象 cache 是对的，一次扫描式访问不该污染缓存。

</details>

---

<details>
<summary><b>四、SSD 层与延迟掩盖：这是 Mooncake 真正的"藏延迟"机制</b></summary>

### 4.1 Offload 是**完全异步**的，写路径上不碰磁盘

关键设计：**offload 不发生在 put 的时候**。`PutEnd` 只把 task 塞进 master 的 `PushOffloadingQueue`，然后：

```
Heartbeat Thread                                    Master
   │─ OffloadObjectHB(enable_offloading_) ──────────▶│
   │◀─ [OffloadTaskItem{tenant,key,size}] ───────────│
   │─ BatchQueryReadOnly(keys)（不带 lease）─────────▶│
   │◀─ {key→Slice} ──────────────────────────────────│
   │  BatchOffload(slices) → StorageBackend → SSD    │
   │─ NotifyOffloadSuccess(keys, meta) ─────────────▶│  加 LOCAL_DISK replica
```

所以 **application 的 write 路径上没有任何同步磁盘 IO**。两个开关：
- `--enable_offload=true`：`PutEnd` 时就 eager 入队；
- `--offload_on_evict=true`：等内存淘汰时才入队（但**不能**和 `--enable_oplog=true` 一起用 —— 因为淘汰时 `OpLogReclaimer` 优先级高于 `OffloadingReclaimer`，两条入队路径都会静默失效。这是个真实的坑）。

`eviction/offloading_reclaimer.cpp` 的实现很值得看：只有当对象**确实有已完成的 local disk 副本**、或**有 offload 在飞（`offloading_task` 钉住了 replica）**时，才允许跳过 offload；否则就 `queue_.Push(...)` 并把 source replica **Pin 住**，防止数据在 offload 落地前被释放。这就是"不能既删了 DRAM 又没写到 SSD"的原子性保证。

### 4.2 SSD 后端：为吞吐而不是为随机读优化

`BucketStorageBackend`（默认）把对象攒成 **bucket** 再写：`bucket_size_limit = 256MB` 或 `bucket_keys_limit = 500`，先到先触发。每个 bucket 产两个文件 `<id>.bucket` / `<id>.meta`。这是典型的 **LSM/log-structured 思路** —— 把随机小写合并成大顺序写。

I/O 层：
- `MOONCAKE_OFFLOAD_USE_URING=true` 时用 `UringFile`，**thread-local io_uring ring**（`SharedUringRing`），彻底消除全局 ring 的锁竞争 —— 文档明说这是"previous global-ring approach 的主要延迟来源"；
- 桶内 `batch_read` 一次提交最多 `QUEUE_DEPTH = 32` 个独立读，把 NVMe 队列深度用起来；
- `ClientBuffer` 通过 `io_uring_register_buffers` 注册成 **fixed buffer**（按 ≤1GiB 切片、`MADV_NOHUGEPAGE` 避免 THP 下 `FOLL_LONGTERM` pin 失败），各线程用 `io_uring_clone_buffers` 惰性克隆（需 liburing 2.9+ / Linux 6.13+）；
- `O_DIRECT` 走 4KiB 对齐，`aligned` 模式下对象按整块写、零填充，`pwritev` 一次 ≤ `IOV_MAX`。

淘汰是**两阶段**的，顺序刻意设计过：

```
Phase 1  PrepareEviction: 选桶、从 buckets_/lru_index_/object_bucket_map_ 摘除、记账，收集 keys  →  不碰文件
   ↓  eviction_handler → 一次批量 BatchEvictDiskReplica RPC 告知 master
Phase 2  FinalizeEviction: 先删 .meta、自旋等 inflight_reads_==0（10s 超时）、清 file_cache_、再删 .bucket
```

**先通知 master 再删文件** —— 这样任何时刻都不会出现"master 说文件在，文件没了"的悬空读。策略默认 `lru`（可选 `fifo` / `none`），配额默认**磁盘容量的 90%**（policy 为 lru/fifo 且 quota ≤ 0 时自动设定）。另有 `MOONCAKE_OFFLOAD_BUCKET_MAX_PHYSICAL_BYTES` 做真实占用硬上限（用 `st_blocks * 512` 求和，对上 `du` 和 k8s `emptyDir` 的 `sizeLimit`）。

还有一个我觉得很稳的机制：**Failed-Disk Tier Fencing**。`ClassifyDiskErrno` 把 errno 分三档 —— `kFence`（`ENODEV/EROFS/ESHUTDOWN` 立即围栏）、`kCheckFilesystem`（`EIO/EUCLEAN/...` 先 syncfs+fstat 探测所有 root 再决定）、`kIgnore`（含 `ENOSPC`）。围栏后 `disable_offloading_`、`draining_=true`、**把 deferred offload task NACK 回去**（否则 source DRAM replica 会被 pin 到 TTL 过期，等于把内存泄漏掉），然后持续在 heartbeat 里重试 `UnmountLocalDiskSegment`。

### 4.3 Prefetch-on-Exist：主动把 SSD→DRAM 的延迟藏到"用户还没要"的时候

这是延迟掩盖的核心，文档 `ssd-prefetch.html` 说得很透。触发路径有三条：

1. **`is_exist(keys, prefetch_to_memory=true)`** —— 应用侧预判；
2. **`get` 的 demand-side kick** —— 读之前发现最佳副本是 `LOCAL_DISK`，先 `TriggerPrefetch(disk_keys, ignore_cooldown=true)`，**绝不阻塞当前读**；
3. **master 的 `promotion-on-hit`** —— 基于访问频率 sketch + DRAM 水位门控。

调用方线程上**零同步 RPC**：

```cpp
void RealClient::TriggerPrefetch(keys) {
    // PrefetchThrottle::reserve(keys) 去重（16 shard，TTL 30s）
    // 然后 enqueue 到 4-worker pool 就返回
}
```

`PrefetchThrottle` 是个 16-shard 的 per-key 状态机：

```
kTriggered → kInFlight → kCompleted
           → kAlreadyResident
           → kDelegated（远端 holder 负责）
           → kFailed → cooldown 后重试
```

两个参数定义了"多久才允许再骚扰一次"：
- `ssd_prefetch_dedup_ttl_sec = 30`：非失败态统一压制 30s，**防止对 DRAM 已驻留的 key 造成元数据查询风暴**；
- `ssd_prefetch_cooldown_sec = 5`：失败态的短重试窗口，**并且当 `PromotionAllocStart` 返回 `NO_AVAILABLE_HANDLE`（DRAM 压力大）时进全局冷却** —— 让 prefetch 主动给淘汰/offload 让路。这个反向让路逻辑很讲究。

省 RPC 的细节：元数据分类走 `GetReplicaListForAdmin` / `BatchGetReplicaListForAdmin`（read-only），**不授租约、不触发 promotion-on-hit、不计入 `valid_get` 指标**，按 128 key 分块。这是"探针不该有副作用"的正确做法。

执行侧 `PromoteOneKeyFromLocalDisk` 被 prefetch 和 promotion-on-hit **完全共用**，只有 `PromotionTask::from_prefetch` 一个 bool 区分，两者共享 `promotion_in_flight_` / `promotion_queue_limit_` / `ObjectState::promotion_task` —— **保证同一个 key 不会被两条路径重复 promotion**。成功时 `NotifyPromotionSuccess` 会给一个标准读租约，让刚 promote 上来的副本活到后续 `get` 到达。

失败处理用 RAII：`PromotionStateGuard`，任何一步失败都自动 `NotifyPromotionFailure` 释放 master 里 staged 的状态，per-key 错误不回传。

</details>

---

<details>
<summary><b>五、调度：Conductor —— "把请求发给已经有这段 prefix 的那台机器"</b></summary>

这是"藏延迟"在**集群层面**的对应物。Conductor 不搬数据，它只回答一个问题：

> 这个请求的 prefix，哪个已注册实例的复用局部性最好，且落在哪几层上？

### 5.1 数据模型

按 context key `(tenant_id, model_name, lora_name, block_size)` 分表，每个 context 绑定**唯一**一个 hash profile，每个 prefix entry 记录**各层的 owner**：

| tier | owner | 由谁喂 |
|---|---|---|
| `device` | engine `(source, instance_id, dp_rank)` | vLLM/SGLang `gpu` medium |
| `cpu_local` | engine | SGLang `cpu` / `cpu_pinned` |
| `cpu_share` | 共享 store object | Mooncake `cpu` / `cpu_pinned` |
| `disk` | engine 或共享 store object | Mooncake `disk` |

注意 `cpu_share` 和 `cpu_local` 是两个不同的 tier —— 一个是**共享池**（跨实例可复用），一个是**引擎私有的 host cache**。这个区分让路由能判断"命中要不要跨节点拉"。

### 5.2 Query：单调阶梯谓词

```cpp
for each instance, dp_rank:
    cursor = token chain
    for tier in [device, cpu_local, cpu_share, disk]:
        while token in tier_owner: cursor++, count++
        // first miss ends this predicate
```

关键是**第一条 miss 就截断**（`The first miss ends each predicate`），chain 因此天然满足单调性：

$$\text{device} \preceq \text{cpu\_local} \preceq \text{cpu\_share} \preceq \text{disk}$$

$longest\_matched = count_{disk}$，实例级取所有 rank 的 max。单位是 **token 数**，并 clamp 到 queried tokens（`sglang_bigram` 下是 $n-1$）。

### 5.3 一个"不信任发布者"的设计

Conductor 的 hash 是**自己重算**的，不是收发布者的 hash：

| strategy | algorithm | projection | block 覆盖 |
|---|---|---|---|
| `vllm_v1` | `sha256`(pickle) / `sha256_cbor` | `low64_be` | 只完整块 |
| `sglang` | `sha256_raw` | `first64_be` | 含最后不完整块 |
| `sglang_bigram` | `sha256_raw` | `first64_be` | 含不完整块，相邻 token 对哈希 |

`vllm_v1` 还需要 `python_hash_seed` 来复原 chain root。文档原话：**"Conductor never trusts a block hash it cannot reproduce."** 理由很实际 —— 路由如果基于一个错的 hash，就会把请求发到没有缓存的机器，比不发更糟。

序列号 gap 的处理也很硬：
- 有 `replay_endpoint`（vLLM/SGLang）→ 缓冲 live 消息、`DEALER` 发 `["", from_seq]` 重放，上限 30s / 10000 条 / 64MiB；
- 没有（Mooncake master 无 replay）→ **`mark stale`：把该 source 的 entry 全删，后续事件全丢，直到重新注册**。宁可退回无缓存状态，也不用可能错的索引。

</details>

---

<details>
<summary><b>六、MoE 视角：Mooncake 到底缓解了什么，没缓解什么</b></summary>

现在正面回答你的问题。

### 6.1 MoE 的 VRAM 账本

以 Kimi K2 那种 1T 总参 / 几十 B 激活的模型为例，VRAM 被三样东西吃掉：

$$M_{\text{vram}} = \underbrace{M_{\text{weights}}}_{\text{全部专家必须常驻，除非做 expert offload}} + \underbrace{M_{\text{KV}}}_{\text{随 batch×seq 线性涨}} + \underbrace{M_{\text{EP buffer}}}_{\text{dispatch/combine 双缓冲}}$$

**Mooncake 主要动的是第二项和第三项，对第一项只有粗粒度手段。**

### 6.2 它确实解决的问题

<details>
<summary><b>① 把 KV 从 VRAM 里赶出去 → batch size 变大</b></summary>

这正是 MoE 最需要的。MoE 单 token 计算量小、算术强度低，**decode 阶段极度依赖 batch 来喂满 GPU**。把 KV 挪到 DRAM/SSD 层，等于把 VRAM 全部让给专家权重 + 更大的 KV block 池。

SGLang HiCache + Mooncake Store 的四层（device / host / remote / disk）就是这个思路的落地：`device` 层淘汰的对象下沉到 Store，`device` 层命中率掉到某个点就从 Store 拉回来。
</details>

<details>
<summary><b>② PD 分离 → decode 的 TPOT 不被 prefill 抖动</b></summary>

MoE 场景下 prefill 是**计算密集 + 大 all-to-all**，decode 是**显存带宽密集 + 小 all-to-all**。混跑会让 decode 的 TPOT 被 prefill 的长 kernel 拖出毛刺。

Mooncake 把 prefill 和 decode 拆到不同集群，中间用 TE 搬 KV。Kimi K2 那次的数字：**128 张 H200，PD 分离 + 大规模 EP，prefill 224k tok/s、decode 288k tok/s**。这个数字的意义是：MoE 的吞吐上限很大程度取决于你能不能把 PD 解耦。
</details>

<details>
<summary><b>③ 跨实例 prefix 复用 → 直接砍掉 prefill</b></summary>

Agent / 多轮对话场景里，prefix 复用率能到 90%+（ATOM 那次集成报的是 **>95% prefix 复用、2× 吞吐**）。

对 MoE 尤其有价值：prefill 一个长 prefix 在 MoE 上要跑全部的 expert all-to-all，代价远高于 dense 模型同规模。**省一次 prefill 的收益比 dense 更大**。
</details>

<details>
<summary><b>④ 权重的"粗粒度分层 + 快速分发"</b></summary>

这是 weight 子系统的真正用途，而且**不是在线推理的 expert pager**，而是：

- **RL rollout 场景**：训练完的权重（1T 参数）要快速铺到上千张 GPU 的推理集群。SGLang 用 TE 做 P2P 权重同步，Kimi-K2 从 **53s → 7.2s（7×）**；checkpoint-engine 把 1T 参数在数千 GPU 上更新做到 **~20s**。
- **在线服务的版本管理**：`WeightRevisionIdentity{tenant, name_space, resource_id, revision, weight_generation}` + `WeightRevisionLease` + `metadata_generation` fencing，支持一个 revision 被多个推理实例共享、原子切换、失败回滚。
- **MIXED 驻留规划**：`PlanMixedWeightResidency` 决定"哪些亲和单元留 HOT"。

`weight_store_manager.h` 里那两个默认值透露了设计意图：

```cpp
WeightStoreManager(WeightStoreBackend& backend,
                   uint64_t migration_max_members_per_round = 64,
                   uint64_t migration_max_bytes_per_round = 1ULL << 30);  // 1GiB
```

迁移是**分批、可中断、有游标**的（`WeightResidencyOperation` 有 `cursor` / `processed_units` / `processed_bytes`），每轮 64 个成员、最多 1GiB —— 这是"后台慢慢搬，不阻塞在线"的典型形态。
</details>

### 6.3 它**没有**解决的问题（这点必须说清楚，否则容易误判）

| 你可能期望的 | Mooncake 的实际情况 |
|---|---|
| 按 token 的 expert 选择性加载（KTransformers 式） | ❌ 完全没有。Store 是 object-level KV，没有"forward pass 内按需拉专家"的语义 |
| 自适应权重迁移（热专家自动上浮） | ❌ `WeightMigrationMode::AUTO` 直接返回 `"not supported yet"` |
| VRAM 作为可管理的 Store 一层 | ❌ VRAM 是引擎的（`global_segment_size` 贡献的是 DRAM）；VRAM 只能作为 TE 的传输端点 |
| 降低 1T MoE 的权重 VRAM 占用 | ❌ 全部专家常驻 VRAM 这件事靠 **EP 切分**（专家分到不同 rank）解决，Mooncake 提供的是 EP 通信运行时（Mooncake EP），不是显存压缩 |
| 零成本 | ❌ `Mooncake EP` 本身**要占 VRAM**：`get_ep_buffer_size_hint()` 由 `num_max_dispatch_tokens_per_rank × hidden × num_ranks` 决定，且文档明确说要**按峰值 dispatch 需求而非平均来分配** |

**所以准确的表述是**：Mooncake 处理 MoE 的方式，是**接受"权重放不进单卡 VRAM"这个前提**，然后（a）用 EP 把专家摊到多卡，（b）用分层 KV 把 VRAM 剩下的空间尽量留给权重和 batch，（c）用 PD 分离 + 缓存感知路由把"数据不在本地"的代价藏到用户感知不到的地方。

> 如果你要的是"单机 1 张 4090 跑 1T MoE"，那是 KTransformers / llama.cpp 的 expert offloading 路线，Mooncake 帮不上。两者的共同点只是"都用了 DRAM + SSD 分层"，但一个是**权重 pager**，一个是**KV/对象池**。

</details>

---

<details>
<summary><b>七、延迟掩盖的完整链条（把上面串起来）</b></summary>

一次请求从到达到返回，Mooncake 在五个时间点尝试藏延迟：

| 时刻 | 手段 | 藏掉的是什么 |
|---|---|---|
| **请求进来之前** | `prefetch-on-exist`、`promotion-on-hit`、`get` 前 demand kick | SSD→DRAM 的 100μs~ms 级读 |
| **路由决策时** | Conductor 的 4 层 tier 谓词 → 发给**已经有这段 prefix** 的实例 | 整段 prefill（秒级，MoE 上更贵） |
| **prefill 阶段** | PD 分离，prefill 集群独立扩容 | decode 的 TPOT 抖动 |
| **decode 阶段** | KV 在 DRAM/SSD 池，VRAM 全给权重 + 大 batch | VRAM 不足导致的 batch 缩水 |
| **写回阶段** | offload 完全异步（heartbeat 拉取，写路径零磁盘 IO） | 持久化的同步开销 |
| **故障时** | Failed-disk fencing、EP `active_ranks`、rank 恢复 | 部分失败导致的整服务不可用 |

而"藏不住"的边界也很清楚 —— **冷启动的第一读**。`LOCAL_DISK` 命中且没被 prefetch 覆盖时，客户端要走 `batch_get_offload_object` → 远端 holder 从 SSD 读进 `ClientBuffer` → TE 拉回来 → `release_offload_buffer`，这一整条链路的延迟是实打实的。所以文档反复强调 `enable_ssd_prefetch` 该开、`dedup_ttl` / `cooldown` 该怎么调 —— 因为**唯一有效的优化就是提前开始**。

</details>

---

<details>
<summary><b>八、关键参数速查表</b></summary>

**分配与淘汰（master）**

| 参数 | 默认 | 说明 |
|---|---|---|
| `--allocation_strategy` | `random` | `free_ratio_first` / `ssd_free_ratio_first` / `cxl` / `local_first` |
| `--memory_allocator` | `offset` | OffsetAllocator，O(1) 硬实时分配 |
| `-eviction_high_watermark_ratio` | `0.90` | 触发淘汰水位 |
| `-eviction_ratio` | `0.05` | 每次淘汰比例 |
| `--eviction_worker_threads` | `0`（auto） | $\mathrm{clamp}(\lceil K/16M \rceil,1,64)$ |
| `--default_kv_lease_ttl` | `10` s | 读租约 |
| `default_kv_soft_pin_ttl` | `30` min | soft pin 时长 |
| `max_kv_soft_pin_ttl` | `7` d | soft pin 上限 |
| `allow_evict_soft_pinned_objects` | `true` | 是否允许淘汰 soft pin |
| `put_start_discard_timeout` | `30` s | zombie object 抢占 |
| `put_start_release_timeout` | `10` min | 回收未完成写入的空间 |

**SSD 层**

| 参数 | 默认 | 说明 |
|---|---|---|
| `--enable_offload` | `false` | 总开关 |
| `--offload_on_evict` | `false` | 淘汰时才 offload（⚠️ 冲突 `enable_oplog`） |
| `MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY` | `lru` | `fifo` / `none` |
| `MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE` | 0 → 90% FS | 逻辑配额 |
| `MOONCAKE_OFFLOAD_BUCKET_MAX_PHYSICAL_BYTES` | `0`（关） | 物理硬上限 |
| `MOONCAKE_OFFLOAD_USE_URING` | – | thread-local ring，消灭锁竞争 |
| `MOONCAKE_OFFLOAD_BUCKET_DIRECT_WRITE` | – | `aligned` / `packed` |
| `MOONCAKE_OFFLOAD_FLUSH_PARTIAL_BUCKETS` | `0` | 是否同周期刷尾桶 |

**Prefetch / 热点**

| 参数 | 默认 | 说明 |
|---|---|---|
| `enable_ssd_prefetch` | `false` | 需 requester + holder 双开 |
| `ssd_prefetch_dedup_ttl_sec` | `30` | 去重 TTL |
| `ssd_prefetch_cooldown_sec` | `5` | 失败/DRAM 压力退避 |
| `LocalHotCacheConfig::block_size_bytes` | `16` MiB | 块大小 |
| `LocalHotCacheConfig::admission_threshold` | `2` | 准入阈值（推断为二次命中准入） |
| `MC_STORE_USE_HUGEPAGE` | `false` | 大页 |

**Conductor**

| 参数 | 默认 | 说明 |
|---|---|---|
| `http_server_port` / `rpc_server_port` | 13333 / 13334 | 0 = 关 RPC |
| `max_blocks_per_context` | `200000` | 超限后批删到 90% |

</details>

---

## 最后一点个人判断

读下来，我认为 Mooncake 最值得学的是**三个"反直觉但正确"的决策**：

1. **淘汰不按 LRU 扫描，按租约到期时间分桶**。因为 LLM 的 KV 生命周期是**租约驱动**的（一次请求的生命周期），不是访问频率驱动的。LRU 是为"访问间隔稳定"的工作负载设计的，对长尾对话完全不适用。用 100ms deadline bucket + intrusive list + 无锁读扩展，把淘汰从 $O(\text{keyspace})$ 降到 $O(\text{淘汰量})$。

2. **Prefetch 在 DRAM 压力下主动让路**。`PromotionAllocStart` 返回 `NO_AVAILABLE_HANDLE` 时进全局 cooldown —— 大多数缓存系统会在这里选择"更努力地 promote"，结果是 promote 和 eviction 互相打架，cache 进入 thrashing。这里选择退让，是对的。

3. **权重热冷切分用折半枚举 + 前缀近似，而不是 ILP / 贪心**。因为**误差上界由最大亲和单元决定**这个性质，恰好和 MoE 专家尺寸均匀的特性对齐。这是"算法复杂度匹配问题结构"的漂亮例子 —— 如果是个稠密模型（层大小差异巨大），这个近似就不成立了。

而最大的遗憾是 `AUTO migration not supported yet` —— 整套 `WeightResidencyOperation` 的脚手架（cursor、fencing、分批、租约、`observed_hot_ratio` 审计）都搭好了，**唯独缺一个真正的自适应触发器**。补上这一块（比如用 Conductor 的事件流做专家访问频率估计，喂给 `PlanMixedWeightResidency`），这套东西就真的能在线自适应了。

---
## 🧑‍💻 User

貌似本来moe的训练就希望所有专家学到均衡的内容吧，指望一条prompt带动的专家能恰好装进显存似乎是不现实的。如果我希望纯gpu方案推理，那就面临pcie通信瓶颈了。怎么办呢？我听说basalt加入了预测专家的功能，这是怎么实现的？

---
## 😀 默认助手 (7)

你这个反驳是对的，而且比大多数人意识到的更致命。我先把数学摆出来，然后回答"纯 GPU 怎么办"。至于 Basalt —— 我先去查，查不到我会明确说查不到，不编。

找到了 —— `jesdga95/basalt`，一个面向 Blackwell 的单机推理引擎。让我去读它的实现，而不是二手帖子。

好，先说结论：**你的直觉是对的，而且比"不现实"更糟 —— 大约 32 个 token 之后就基本全覆盖了。** 而 Basalt 那个"预测"，我去读了文档，**它其实不是预测**，是"衰减计数的自适应换入 + 旁路流重叠拷贝"。这两件事都需要掰开讲。

---

## 一、先把你的直觉算成数字

设某层 $N$ 个专家、top-$k$、一段 $T$ 个 token 的序列。iid 近似下，被触达的**不同**专家数：

$$\mathbb{E}[\text{distinct}] = N\left(1 - \left(1-\frac{k}{N}\right)^{T}\right) \approx N\left(1 - e^{-kT/N}\right)$$

取 DeepSeek-V3 量级（$N=256,\ k=8$）：

| $T$（token） | $kT/N$ | 触达专家数 | 占该层 |
|---|---|---|---|
| 8 | 0.25 | 57 | 22% |
| 32 | 1.0 | 163 | **64%** |
| 100 | 3.1 | 245 | **96%** |
| 1000 | 31.2 | 256 | **~100%** |

**32 个 token 就 64%，100 个 token 就 96%。** 而且 decode 是持续往里加 token 的 —— 一轮 2000 token 的对话结束，你这一层 256 个专家全都摸过了。跨 61 层乘起来，"这条 prompt 的热专家集"就是**整个模型**。

所以你说的对：**在 prompt 粒度上做专家缓存，数学上就是"把整个模型当热集"**。任何号称"按 prompt 预取专家"的方案，只要它是 prompt 级的，就退化成 no-op。

> ⚠️ 一个诚实的修正：上面假设 token 间独立。实际同一 prompt 内 token 高度相关，真实 distinct 数会比这个估计低一些。但量级不变 —— 经验上几百 token 就接近全覆盖。

**这就是 Basalt / KTransformers 那类方案必须先承认的前提**：它们能工作的唯一原因，是把粒度从"prompt"降到"**token × layer**"，然后接受"每个 token 都要赌一次命中"。

---

## 二、为什么 PCIe 是结构性的，不是"没优化好"

这一步是关键。**预取只能藏延迟，不能造带宽。** 形式化地，一个计算/搬运重叠的流水线能跑满，当且仅当：

$$\underbrace{\frac{\text{bytes}}{\text{BW}_{\text{link}}}}_{\text{搬运时间}} \le \underbrace{\frac{\text{FLOPs}}{\text{TFLOPS}}}_{\text{计算时间}} \iff \text{算术强度 } I \ \ge\ \frac{\text{TFLOPS}}{\text{BW}} \triangleq \text{ridge point}$$

而 MoE 专家层的算术强度低得可怕。一个 SwiGLU 专家（hidden $d$、中间维 $d_{ff}$，3 个矩阵）被 $m$ 个 token 命中时：

$$I = \frac{m \cdot 2 \cdot 3 d d_{ff}}{3 d d_{ff} \cdot b} = \frac{2m}{b}\ \ \text{FLOP/byte}$$

其中 $m = Bk/N$。取 $B=128,\ k=8,\ N=256,\ b=1$（fp8）：

$$I = \frac{2 \times 128 \times 8}{256 \times 1} = 8\ \text{FLOP/byte}$$

对照 H100 的 ridge point：

| 链路 | 带宽 | ridge point | $I=8$ 差多少倍 |
|---|---|---|---|
| HBM3e | 3.35 TB/s | 295 | 37× |
| NVLink 4（单卡） | 0.9 TB/s | 1099 | 137× |
| **PCIe Gen5 ×16** | **~64 GB/s** | **15 450** | **~1900×** |

**差 1900 倍。** 这不是"预取做得不够好"，这是你把 $I=8$ 的负载放在为 $I=15000$ 设计的链路上。任何 lookahead 都救不了 —— 因为 lookahead 只能让你**更早开始搬**，但一层的搬运时间本身就比计算时间大 1900 倍，你把提前量加大到无穷，瓶颈也不会动。

**更致命的一点**：一旦 $B \ge N/k = 32$，$m \ge 1$，每层**所有**专家都被命中。此时"按需搬专家"搬的字节数 = 整个模型的字节数。也就是说：

$$\text{offload 的代价} \approx \frac{BW_{\text{HBM}}}{BW_{\text{PCIe}}} \approx 50\times$$

**batch 救不了你。** batch 只是让你"用 50 倍慢的链路把整个模型每步重读一遍"，换个说法叫"吞吐还凑合、TPOT 完蛋、而且你买的那 3TB/s HBM 全闲着"。

---

## 三、所以"纯 GPU"的唯一正解：搬激活，不搬权重

### 3.1 修正一个概念混淆

你说"纯 GPU 就面临 PCIe 瓶颈"—— 要分两种情况：

| 场景 | GPU 间通路 | 有 PCIe 问题吗 |
|---|---|---|
| RTX 5090 ×2（**消费卡，无 NVLink**） | PCIe P2P，很多平台连 P2P 都不支持，退化成过 host RAM | ✅ 有，硬伤，无解 |
| H100/H200 单机 8 卡 | NVLink + NVSwitch，900 GB/s/卡 | ❌ 没有，这是 EP 的主战场 |
| GB200 NVL72 | NVLink 5，1.8 TB/s/卡，域内全互联 | ❌ 完全没有 |

所以 **"纯 GPU 高吞吐 MoE" 在工程上等价于 "买一个够大的 NVLink domain"**。你在消费级 PCIe 卡上做不成这件事，这是**硬件约束**，不是软件没写好 —— Basalt 的 `gpu-mode: peer` 就是承认这一点后做的妥协（它明说适用条件是"扣掉 peer 那份之后能装下"）。

### 3.2 EP 为什么能把通信量砍掉 40 倍

这是整个问题的核心等式。**MoE 的正确并行方式是 EP 而不是 TP，因为 EP 搬的是激活，TP 搬的是权重和全套激活。**

每 forward step 的互联流量对比：

**方案 A：专家外置（PCIe/主机）**
$$\text{bytes} \approx \underbrace{P_{\text{active}} \cdot b}_{\text{每步要读的专家权重}}$$

**方案 B：EP 全驻留（NVLink/RDMA）**
$$\text{bytes} \approx \underbrace{2 \cdot B \cdot k \cdot d \cdot L \cdot b}_{\text{dispatch + combine}}$$

代入一组 DSv3 量级参数（$B=128,\ k=8,\ d=7168,\ L=61,\ P_{\text{active}}=37\text{B},\ b=1$）：

| | 每步流量 | 说明 |
|---|---|---|
| A：外置专家 | $37\text{ GB}$ | 全是权重 |
| B：EP 搬激活 | $2 \times 128 \times 8 \times 7168 \times 61 \approx 896\text{ MB}$ | 全是激活 |

$$\frac{37\text{ GB}}{896\text{ MB}} \approx 41\times$$

**41 倍。** 这就是全部答案：**把 fabric 的预算按 1 GB/step 设计，而不是按 37 GB/step 设计。** 而 EP 之所以能做到，是因为权重**根本不动** —— 每个 rank 只持有 $N/R$ 个专家，路由到别的 rank 的专家就只把那一小撮 token 的 hidden state 发过去。

$$\text{EP 的互联需求} \propto BkdL \quad\text{vs}\quad \text{offload 的互联需求} \propto P \cdot b$$

### 3.3 域要多大才够

$$M_{\text{HBM,total}} \ \ge\ \underbrace{P \cdot b}_{\text{权重}} + \underbrace{\text{KV}(B, L_{\text{ctx}})}_{\text{随 batch×ctx 涨}} + \underbrace{M_{\text{EP buffer}}}_{\text{dispatch/combine 双缓冲}}$$

| 模型规模 | fp8 权重 | 最小可行域 |
|---|---|---|
| 100B | 100 GB | 1× H200(141G)，紧 |
| 400B | 400 GB | 4× H200 = 564 GB |
| 1T (Kimi K2 级) | 1 TB | 8× H200 = 1.13 TB，**没余量** → 实际 16 卡或 GB200 NVL72 |

注意第一项之后的两项：**Mooncake EP 的 buffer 是要吃 VRAM 的**，`get_ep_buffer_size_hint()` 由 `num_max_dispatch_tokens_per_rank × hidden × num_ranks` 决定，且文档明确要求**按峰值 dispatch 而非平均值分配**。所以 1T 模型的真实账本比 1TB 更紧。

---

<details>
<summary><b>四、Basalt 那个"预测"到底是什么 —— 逐条对文档</b></summary>

我读了 `jesdga95/basalt` 的 README、`docs/configuration/index.md`、`docs/configuration/adaptive.md`、`docs/running.md`。**结论：它没有做 lookahead 预测（没有下一层 gate predictor）。** 它做的是三件别的、更朴素但工程上更靠谱的事。

先看它的层次（`/metrics` 的 `experts_map.tier` 字段直接给出了定义）：

$$\text{tier } 0 = \text{VRAM} \quad 1 = \text{peer 卡} \quad 2 = \text{RAM(page-locked)} \quad 3 = \text{file/SSD}$$

它甚至把"走 PCIe 的专家占比"做成了第一类公民指标 —— 每条请求的 `done` 行里：

```
[server] s1 done pp=96/89c 0.1s tg=1720 119.6t/s acc=65% dl=2.9 ttft=0.1s end=stop hit=89.7% pcie=39.3%
```

`hit` = 专家缓存命中率，`pcie` = **被路由到的专家里有多大比例是从 PCIe 上读的**。这个仪表本身就说明作者非常清楚瓶颈在哪。

### 4.1 机制一：EMA 频率计数 + 有界换入（这就是被叫做"预测"的东西）

`adaptive.md` 原文逐步拆开：

1. **计数**：只统计**不在 VRAM 里**的专家的路由次数。
2. **排序 + 交换**：每轮按计数排序，把最高分的换进来，最低分的驻留者换出去。
3. **衰减**：每轮之后 `counts *= adapt-decay`，默认 **0.85**。这是 EMA —— 暴露在 `/metrics experts_map.recent` 里，字段说明是 *"its lookups, fading by 0.85 a second"*。
4. **节律**：`adapt-every` 个 **window**（不是时间！是 speculation verify window，默认 `spec=8`），server 上默认 `adapt-every=1`。
5. **预算**：`adapt-swaps=96`，即每轮最多换 96 个专家。文档给了单专家成本：**~2.6 MiB（NVFP4）每向**。

所以每轮搬运量：

$$2 \times \underbrace{96}_{\text{adapt-swaps}} \times 2.6\text{ MiB} \approx 500\text{ MiB}$$

而这一轮必须摊在 `adapt-every` 个 window 的时间窗里。也就是说 **`adapt-swaps` 是"链路占用率 vs 自适应速度"的唯一旋钮**，而且它的上界由自身带宽决定：

$$S_{\max} \approx \frac{\text{BW}_{\text{link}} \cdot t_{\text{window}} \cdot \texttt{adapt{\text{-}}every}}{2 \times 2.6\text{ MiB}}$$

**这就是为什么它叫"自适应"而不是"预测"：它是反应式的（reactive），不是前瞻式的（anticipatory）。** 先看到真实路由，再搬。代价就是"第一次遇到某个专家必 miss"。

### 4.2 机制二：三段式流水，真正在藏延迟

这是我认为最值得学的一句（`adaptive.md`）：

> A server round takes three windows: **copy out, copy in on a side stream, then use.**

也就是：

```
window k    : 用旧的地址空间继续 decode（正常出 token）
window k+1  : 在 side stream 上 async copy out（淘汰者）  ← 与 decode 重叠
window k+2  : 在 side stream 上 async copy in（新宠）    ← 与 decode 重叠
window k+3  : 新布局生效
```

**拷贝被摊到 3 个 decode window 上，用独立 CUDA stream 与计算重叠。** 代价是布局切换有 3 个 window 的滞后 —— 这正是 `adapt-every` 不能太大也不能太小的原因（文档："a topic change or a fresh engine waits N windows"）。

对比一下 Mooncake 的 `prefetch-to-memory`：思路完全一样（提前发起、不阻塞调用方）、粒度完全不同（Mooncake 是 object 级、ms 级；Basalt 是 expert 级、window 级）。

### 4.3 机制三：把"学到的东西"持久化

`expert-profile` / `expert-profile-save`：把学到的放置存到 `data/profiles/<model>-x.prof`，下次启动直接 warm start。

> a continuing workload starts on it, **a different one starts wrong**.

文档自己就把这个方案的 fail mode 写出来了。跨会话的流行度是**不平稳**的，所以持久化 profile 只在"同一个重复负载"下有效。

### 4.4 三件最诚实的披露（别人通常不说）

**(a) 放置改变数值结果：**

> Moving experts changes rounding, so a token's output depends on where the experts were when it ran.

专家在 VRAM 还是 RAM，走的 kernel 路径/累加顺序不同 → **同一个 greedy 输出会因为 cache 状态而分叉**。这是 expert offloading 的隐形税，也是为什么它的可复现性要专门用"window 计数而非时钟"来保证。

**(b) 有损的路由 steering（这才是"预测"以外的真招）：**

| 参数 | 作用 | 是否改输出 |
|---|---|---|
| `route-prior λ` | **给"驻留中的专家"的 router logits 加 λ** | ✅ 改 |
| `route-tail-skip R` | 某个 window entry 里排名 ≤ R 且不在 GPU 上的专家**直接跳过不算** | ✅ 改 |

这两条比"预测"激进得多：**不是去满足需求，而是去改造需求。** 承认"我永远猜不准下一层要谁"，于是让 router 倾向于选我已经有的。本质上是用一点点质量换 50 倍的带宽差。

**(c) prefill 是 CPU+GPU 混合的：**

`prefill-cpu-share` 默认 **0.6** —— 流式专家里 60% 的前向**放在 CPU 上算**。文档还提到 `stall-seconds` 要在"prompt layers read experts from the SSD"时调大，因为"such a layer can take longer than a decode step"。翻过来就是：**prefill 阶段的专家读取延迟可以超过一个 decode step** —— 也就是说这条链路根本没被藏住。

### 4.5 一个必须说清的规模限定

它的默认 `max-running = 1`（vLLM 的 `max_num_seqs`）。**Basalt 的整个设计是 B=1 的。** 这决定了它的成本结构和我上面算的完全不同：

Miss 字节/step $= P_{\text{miss}} \cdot k \cdot L \cdot s$。取 $k=8, L=61, s=2.6$ MiB, $P_{\text{miss}}=0.1$（对应 `pcie=10%`）：

$$0.1 \times 8 \times 61 \times 2.6\text{ MiB} \approx 127\text{ MB} \ \Rightarrow\ \frac{127\text{ MB}}{55\text{ GB/s}} \approx 2.3\text{ ms/step}$$

→ 天花板约 430 tok/s。和它公开的 `tg=1720` / `1090 tok/s` 是同一个数量级（后者还是在 96 GB 卡上近乎全驻留）。**所以 Basalt 的数字成立的前提是"卡片足够大 + B=1 + 高 hit"。**

**这也解释了为什么是它这么做而不是 vLLM**：B=1 时链路有大片空闲可以塞 prefetch；B=128 时链路本来就是饱和瓶颈，预测毫无意义。

</details>

---

<details>
<summary><b>五、"预测专家"这个方向到底能用到什么程度（含 Pre-gated MoE 的正确定位）</b></summary>

既然你问到了，把学术侧的边界也说清楚。

### 5.1 可缓存的对象不是"prompt 的专家集"，是**转移分布**

关键洞察：虽然**边际分布**（整个语料上每个专家的使用率）被 aux loss / aux-loss-free bias 强行均衡了，但**条件分布** $P(e_{l+1} \mid h_l)$ 依然极度低熵 —— 这才是 MoE 有意义的原因。

所以正确的建模对象是**层间的专家转移**，而不是 prompt 的热集。

### 5.2 Pre-gated MoE（Kim et al., ISCA'24）的做法

- 在 layer $l$ 的 hidden state 上挂一个**极小的 gate predictor MLP**，预测 layer $l+1$ 的 top-$k$ 专家。
- 用 $h_l$ 算完、在 layer $l$ 的专家计算进行的同时，异步预取 layer $l+1$ 的预测专家。
- 论文报告相对 naive offload 有约 1.4–2.5× 提升，但**仍然远低于全驻留**。

它的结构性局限（也就是为什么它救不了你）：

**一层 lookahead 只能重叠一层的搬运量。** 而搬运时间/计算时间之比是 1900（PCIe）或 137（NVLink）。你需要 $L$ 层那么深的 lookahead 才可能填平 —— 而层间转移预测的准确率会随 lookahead 深度指数衰减。这是个死结。

$$\text{需要重叠的层数} \approx \frac{I_{\text{ridge}}}{I_{\text{actual}}} = \frac{15000}{8} \approx 1900\ \text{层}\quad\text{（而模型只有 61 层）}$$

### 5.3 其他人的位置

| 工作 | 机制 | 适用 regime |
|---|---|---|
| MoE-Infinity | request-level expert cache + 激活迹预测 + LRU | B 小、多轮对话 |
| Pre-gated MoE | 下一层 gate predictor | B 小、延迟敏感 |
| Fiddler / SiDA-MoE | GPU-CPU 专家放置优化 | 单机两卡 |
| Klotski | 离线专家流行度 | 负载平稳 |
| Basalt | EMA 计数 + 旁路流重叠 + profile 持久化 | **B=1 消费卡** |
| **Mooncake / DeepEP** | **不搬权重，EP 搬激活** | **B 大、吞吐优先** |

**分界线就是：预测类方案全部服务于"低 batch、延迟敏感、链路有空闲"的场景；一旦要吞吐，唯一的答案是"让权重别动"。**

你提的场景（纯 GPU、要高吞吐）落在右列。所以对你的问题，"预测专家"这个技术方向本身就不是答案 —— 它是给你**笔记本上跑 100B 模型**用的，不是给你**8 卡跑 1T 模型**用的。

</details>

---

<details>
<summary><b>六、如果 domain 就是不够大，杠杆排序</b></summary>

按"每字节质量损失"从优到劣：

**1. 降精度（先做，收益最大）**
fp8 已经是标配。**NVFP4**（E2M1 + 每 16 个值一个 E4M3 scale）再砍一半 —— Basalt 的 35B 包就做到 34.4 GB，还能保持可用质量。$1\text{T}\to 500\text{GB}$，8×H200 立刻从"没余量"变成"有余量"。这是唯一一个"免费"的因子。

**2. 减少每 token 专家数 $k$**
$k$ 同时线性降低**激活量**和**互联流量** $BkdL$，是性价比最高的杠杆之一。但模型是对特定 $k$ 训出来的，降 $k$ 需要 distill 或至少校准。

**3. 专家剪枝 / 合并**
MoE 普遍 over-provisioned。但注意：**aux-loss 均衡让这件事比看起来难** —— 均衡恰恰意味着"没有明显没用的专家"。实测通常只能掉百分几不伤质量。

**4. 加宽 EP 度（把专家切细）**
每个专家的 $d_{ff}$ 也切到 2 个 rank 上（EP + 专家的 intra-expert TP）。用两倍 all-to-all 换一半 per-rank 显存。

**5. 如果一定要 offload：走 NVMe，别走 host RAM**
- **GPUDirect Storage / cuFile** 直读 SSD → VRAM，跳过 bounce buffer。（Mooncake 的 `OffsetAllocatorStorageBackend` 之所以把 value 区强制 4 KiB 对齐，注释里就写了"so that DMA writers (e.g. GDS/cuFile) can use aligned file offsets" —— 就是为这个。）
- SSD 随机读 ~几十 μs，host RAM ~100 ns。**但 SSD 有 50 TB 级的容量**，而 PCIe 带宽是一样的。所以在"必须 spill"的场景下，SSD 只比 RAM 多付一次延迟，不多付带宽 —— 这是它唯一相对划算的地方。
- Basalt 的做法是先退到 page-locked RAM（tier 2），RAM 也不够了才退到 file（tier 3）。这个顺序是对的。

**6. 最后才是"steering"**
像 `route-prior` 那样给驻留专家加 logit 偏置。这是**在训练/后训练阶段就该介入**的事：如果你愿意 fine-tune，"让 router 学会只选可预测的专家子集"比"运行时猜"高一个数量级。这也是我认为最有价值的开放方向 —— capacity-aware routing。

**7. 善用 PD 分离把压力错峰**
prefill 和 decode 的瓶颈完全不同（前者算力/带宽都吃、后者纯带宽 + KV 容量）。物理上分开，各自用最合适的大域，比在一个域里硬挤更划算。这也是 Mooncake 的原始设计动机。

</details>

---

## 最后：一句话总结

你说的两件事其实指向同一个结论：

> **MoE 的"均衡"杀死了 prompt 级缓存，MoE 的"低算术强度"杀死了 PCIe 级 offload。**

所以"纯 GPU 高吞吐 MoE"没有软件捷径 —— 它是一个**容量问题**，唯一解是 **"让所有专家常驻 HBM，用 EP 把激活而不是权重送上 fabric"**。算力上你买 NVLink 域，通信上把预算按 41 倍缩减规划。

而 Basalt 那类"专家预测/自适应"，准确的定位是：**在 B=1、链路有大片空闲、显存装不下的消费级场景里，用一点质量和确定性换"能跑"**。它值得学的是那三个工程细节（EMA 衰减 + 三 window 旁路流流水 + 把 `pcie%` 做成指标），而不是"预测"这个词 —— 因为正如你敏锐指出的，**预测的前提是分布可预测，而 MoE 的训练目标恰恰不给你这个前提**。
