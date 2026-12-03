# Mooncake内存offload用法

## 🧑‍💻 User

mooncake kv cache怎么使用内存offload

---
## 🧑‍💻 User

mooncake kv cache怎么使用内存offload

---
## 😀 默认助手 (7)

下面按“**你要在哪一层做 offload**”来回答。Mooncake 本身不是一个开关，而是一套「Transfer Engine + 分布式 Store」；KV cache 的“内存 offload”在实践中有三条主要路径。

---

## 一、先理解层级：offload 到哪一层？

Mooncake 把 KV 缓存看成 HBM → DRAM → SSD/NVMe → 远端对象存储 的分层池，每个节点都可以把自己的 DRAM（可选 VRAM / SSD）**贡献**进一个全局 segment 池：

```text
L1  GPU HBM        (vLLM / SGLang 的 KV block)
L2  本机 host DRAM (pinned / hugepage / mmap arena)   ← 单机 offload
L3  Mooncake Store (跨节点 DRAM segment 池, RDMA)      ← 分布式共享
L4  SSD / NVMe-oF / DFS / CXL                          ← 容量层
```

关键点：**L3 的“内存”不是 Mooncake 自己 new 出来的**，而是由每个 `store client` 通过 `global_segment_size` 声明“我贡献多少 DRAM”，master 把这些 segment 拼成一个分布式池。所以“用内存做 offload”= 配置 `global_segment_size` + 决定谁是 store 节点。

| 场景 | 推荐做法 | 复杂度 |
|---|---|---|
| 只有单机、只想把 KV 从显存挪到内存 | vLLM 自带 CPU offloading / LMCache；或本文路径 A | 低 |
| 多实例**共享**前缀缓存、扩容量 | `MooncakeStoreConnector`（vLLM） | 低 |
| SGLang 三级缓存 | HiCache + Mooncake backend | 中 |
| 自己写引擎 / 训练侧 | Mooncake Store Python API 直接 put/get | 中高 |

---

## 二、路径 A：直接用 Store Python API 把 KV 写进 host DRAM

这是最“原生”的用法，适合自研 serving 或离线 dump/回放。

### 1. 起 master

```bash
pip install mooncake-transfer-engine      # CUDA>=13 用 mooncake-transfer-engine-cuda13

mooncake_master \
  --port 50051 \
  --eviction_high_watermark_ratio=0.95 \
  --enable_http_metadata_server=true --http_metadata_server_port=8080
```

> `--eviction_high_watermark_ratio` 是 DRAM 池的**淘汰水位**：用量超过它就开始淘汰对象。内存有碎片时，实际可用率到不了 100%，所以别设成 1.0。

### 2. client 声明自己的 DRAM segment

```python
from mooncake.store import MooncakeDistributedStore

store = MooncakeDistributedStore()
store.setup(
    "10.0.0.2",                    # 本机可达 IP
    "P2PHANDSHAKE",                # 或 "http://10.0.0.1:8080/metadata"
    64 * 1024**3,                  # global_segment_size：贡献给池子的 DRAM
    4  * 1024**3,                  # local_buffer_size：本进程 put/get 用的中转 buffer
    "rdma",                        # 无 RDMA 就 "tcp"
    "",                            # RDMA 设备，"": 自动发现；或 "mlx5_0,mlx5_1"
    "10.0.0.1:50051",              # master_server_addr（注意不是 master_server_address）
)
```

这一步之后，这台机器的 64 GB DRAM 已经进入集群池，其它节点也能读写。

### 3. 零拷贝写入 / 读回（GPU ↔ host 池）

```python
import torch

key = "kimi/v1/prefix-8f3a9c/layer00"

kv = torch.randn(2, 32, 1024, 128, dtype=torch.bfloat16, device="cuda")
ptr, nbytes = kv.data_ptr(), kv.numel() * kv.element_size()

# 注册一次，复用多次
assert store.register_buffer(ptr, nbytes) == 0

assert store.put_from(key, ptr, nbytes) == 0        # 直接 RDMA 写到池中 host DRAM
print(store.is_exist(key))                           # 前缀命中查询

n = store.get_into(key, ptr, nbytes)                 # 直接读回同一块显存
assert n == nbytes

store.unregister_buffer(ptr)
```

几个实践要点：

- **不要用 `put()`/`get()` 传大 tensor**。它们会走 `bytes` 序列化，多一次拷贝；大块一律用 `put_from` / `get_into` / `batch_put_from` / `batch_get_into`。
- 多个 layer 的 KV 用 **session API**（`batch_put_session_start` → `batch_put_from_multi_buffer_ranges` → `batch_put_session_end`）一次提交，避免按 layer 往返。
- 宿主侧内存可以用 `MooncakeHostMemAllocator().alloc(size)` 申请、`free(ptr)` 释放；也可以 `store.alloc_from_mem_pool()` 直接用池内内存，省一次注册。
- 重要对象（比如权重、热点 system prompt）用 `ReplicateConfig(with_hard_pin=True)` 防淘汰；普通 KV 用 soft pin。
- GPU 显存指针一般可直接注册（Transfer Engine 支持 CUDA/HIP 设备内存，走 GDR）。如果你的 NIC/驱动不支持，退化成：先 `kv.to("cpu", non_blocking=True)` 到 pinned buffer，再 `put_from`。
- 同机访问时把 `MC_STORE_MEMCPY` 打开可跳过 RDMA loopback，直接 memcpy。

---

## 三、路径 B：vLLM —— 一行配置获得“显存外部”KV 池

vLLM V1 里 Mooncake 作为 **KV Connector**，把 `kv_both` 变成“单机 KV cache 扩容”，`kv_producer/kv_consumer` 变成 XpYd 分离部署。

`mooncake_config.json`：

```json
{
  "metadata_server": "http://127.0.0.1:8080/metadata",
  "master_server_address": "127.0.0.1:50063",
  "global_segment_size": "0",
  "local_buffer_size": "2147483648",
  "protocol": "rdma",
  "device_name": ""
}
```

> 注意 `global_segment_size: "0"` 的含义：**本进程不贡献存储**，只当客户端使用；容量由独立的 `store service` / `mooncake_client` 节点提供。

```bash
export MOONCAKE_CONFIG_PATH=/path/to/mooncake_config.json

# 单机 KV cache offload（GPU 显存放不下时最省事）
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}'
```

如果要多机共享：

```bash
# 存储节点（纯贡献 DRAM，local_buffer_size=0）
MOONCAKE_GLOBAL_SEGMENT_SIZE="256gb" MOONCAKE_LOCAL_BUFFER_SIZE=0 \
MOONCAKE_MASTER=10.0.0.1:50063 MOONCAKE_PROTOCOL=rdma \
python -m mooncake.mooncake_store_service --port 8081
```

如果你开了 DP，**必须** `PYTHONHASHSEED=0`，否则各 rank 的 block hash 不一致，跨实例前缀命中率会掉到 0。

---

## 四、路径 C：SGLang HiCache（L1 GPU / L2 host / L3 Mooncake）

SGLang 的三级缓存里，Mooncake Store 是 L3：

```bash
mooncake_master --eviction_high_watermark_ratio=0.95 \
  --enable_http_metadata_server=true --http_metadata_server_port=8080

python -m sglang.launch_server \
  --model-path <model> \
  --enable-hierarchical-cache \
  --hicache-storage-backend mooncake \
  --hicache-ratio 2 \
  --hicache-mem-layout page_first \
  --hicache-storage-backend-extra-config '{
      "master_server_address":"10.0.0.1:50051",
      "local_hostname":"10.0.0.2",
      "metadata_server":"http://10.0.0.1:8080/metadata",
      "global_segment_size":"4gb",
      "protocol":"rdma",
      "device_name":""
  }'
```

必须注意的三点：

1. **`--hicache-mem-layout` 必须是 `page_first` 或 `page_first_direct`**，否则 Mooncake backend 不能零拷贝。
2. **L2 host DRAM 默认 = 2× L1 显存 KV 大小**。小模型 + 大卡 + 多 TP 时会把 CPU 内存吃爆，用 `--hicache-ratio` / `--hicache-size` 手动压。
3. **`tp > 1` 时每个 TP rank 各自起一个 Mooncake 实例，共享 `global_segment_size`**，也就是总占用 = `global_segment_size`（不是 ×tp）。已有 store service 时设 `"global_segment_size":"0"`。

---

## 五、容量与性能调优（关键，容易踩）

<details>
<summary><b>内存/参数清单（点开）</b></summary>

| 参数 | 位置 | 含义 / 建议 |
|---|---|---|
| `global_segment_size` | client | 贡献给池的 DRAM。总容量 = 所有 client 之和。纯客户端填 `"0"` |
| `local_buffer_size` | client | 本进程 put/get 中转 buffer，**不参与池容量**。纯存储节点填 `0` |
| `MOONCAKE_GLOBAL_SEGMENT_SIZE` | env | 支持 `"256gb"` 人类可读；但 `MC_STORE_LOCAL_HOT_CACHE_SIZE` 只认纯字节 |
| `eviction_high_watermark_ratio` | master | 0.9~0.95。碎片多时下调 |
| `MC_STORE_MEMCPY` | env | 同机 src/dst 时走 memcpy 而非 RDMA loopback；TCP 环境默认开 |
| `MC_STORE_USE_HUGEPAGE=1` + `MC_STORE_HUGEPAGE_SIZE=2MB/1GB` | env | 大页后端，NIC 注册 footprint 小 512×，小页 NIC 注册不了几 GB |
| `MC_MMAP_ARENA_POOL_SIZE` | env | 预分配 arena，分配延迟 ~1000ns → ~50ns |
| `MC_MS_AUTO_DISC=0` + `MC_MS_FILTERS="mlx5_0,mlx5_1"` | env | 手动指定 RDMA 网卡 |
| `enable_ssd_offload` / `--enable_offload=true` | setup / master | 再加 SSD 层；此时**不要**设 `--root_fs_dir`，改用 `MOONCAKE_OFFLOAD_FILE_STORAGE_PATH` |
| `--allocation_strategy=cxl` + `--enable_cxl` | master | 有 CXL 内存时优先分配在 CXL 层 |

容量估算：`每 token KV 字节 = 2 × n_layers × n_kv_heads × head_dim × dtype_size`（MHA 无 GQA 时 `n_kv_heads = n_heads`）。先算这个数，再决定 segment 总量 —— 池子不够大时 offload 只会变成抖动淘汰，反而不如不开。

</details>

---

## 六、验证与排错

```bash
# master 是否真的在服务（不是只有 HTTP 活着）
curl -fsS http://<master>:9003/health | jq -e '.service_ready == true'
curl -s http://<master>:9003/metrics/summary
```

常见问题：

| 现象 | 原因 |
|---|---|
| `register_buffer` 失败 / 传输后数据错乱 | 没注册缓冲区，或注册后 tensor 被释放/存储被 resize |
| RDMA 注册失败 | 需要 root；或 eRDMA 有注册总量上限 → 降 `global_segment_size` 或降 HiCache host 内存 |
| 分配失败但内存没满 | DRAM 碎片 → 降 `eviction_high_watermark_ratio` |
| 跨实例前缀不命中 | DP 下没设 `PYTHONHASHSEED=0` |
| `setup()` 报 TypeError | 前 7 个参数没默认值，必须全给（`local_hostname/metadata_server/global_segment_size/local_buffer_size/protocol/rdma_devices/master_server_addr`） |
| 参数名对不上 | Python `setup()` 用 `master_server_addr`、`rdma_devices`；JSON 配置用 `master_server_address`、`device_name` |

---

## 七、什么情况下别用 Mooncake

- **只是单机、显存不够、没有跨实例复用需求**：vLLM 自带的 CPU offloading 或 LMCache 更轻，不需要 master + segment 管理。
- **workload 前缀命中率极低**（每次都是全新长 prompt）：offload 只是把 GPU 压力换成网络压力，收益接近 0。先用 Mooncake 官方的 [KV Cache Hit Rate Simulator](https://kvcache.ai/tools/kv-cache-hit-rate-simulator/) 估一下再决定。
- **没有 RDMA 且跨机**：TCP 下 40 GB KV 传输会非常痛；跨机共享建议至少有 RoCE/IB。

---

需要我把其中某一条路径展开成可跑的完整 demo 吗（比如“单机 8 卡 + 256 GB DRAM 池 + vLLM `kv_both`”的端到端脚本）？
