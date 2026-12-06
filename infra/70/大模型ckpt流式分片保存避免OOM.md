# 大模型ckpt流式分片保存避免OOM

## 🧑‍💻 User

模型太大保存ckpt很容易oom，不走torch原生的save（不需要dcp），看看能不能搞mmap那种，不实例化完整权重数据到内存，或者分片存

---
## 😀 默认助手 (7)

## 先定位真凶：OOM 往往发生在 `torch.save` 之前

`state_dict` 本身只是**引用集合**，不占内存；`torch.save` 的 zip 写入也是流式的。真正让内存用量翻倍甚至达到多倍的是这两步：

1. `{k: v.cpu() for k, v in sd.items()}`，这种情况下全量 CPU 副本必然会占用与模型同级的匿名内存；
2. FSDP/ZeRO-3/TP 下调用 `full_state_dict` / `_zero3_consolidated_*`，会触发**全量 all-gather**，此时 GPU 和 CPU 都放不下。

因此，“不用 `torch.save`”并不是关键；关键是要做到**逐 tensor 流式处理**：任何时刻的峰值内存 ≈ 1 个 tensor $(O(\max_i n_i))$，而不是 $O(\sum_i n_i)$。只要做到这一点，`seek+write` 和 `mmap` 都符合要求（其实 `seek+write` 更简单，见下方细节）。磁盘容器建议使用 **safetensors**，因为它的 mmap 语义天然对应“加载时也不实例化”，而且 HF 兼容。

---

## 方案 A：流式写 safetensors 分片（直接可用）

思路：**两遍扫描**。第一遍只读取 `dtype/shape/numel` 做分片和 offset 规划（不触碰数据），第二遍预分配文件后把每个 tensor 直接写入目标位置，写完立即释放。

```python
# stream_ckpt.py
import json, os, mmap, struct
import torch

_T2S = {
    torch.float64: "F64", torch.float32: "F32", torch.float16: "F16",
    torch.bfloat16: "BF16", torch.int64: "I64", torch.int32: "I32",
    torch.int16: "I16", torch.int8: "I8", torch.uint8: "U8", torch.bool: "BOOL",
}
for _n, _s in (("float8_e4m3fn", "F8_E4M3"), ("float8_e5m2", "F8_E5M2")):
    if hasattr(torch, _n):
        _T2S[getattr(torch, _n)] = _s


def _raw(t: torch.Tensor) -> memoryview:
    """CPU 连续 tensor -> 零拷贝字节视图（不额外申请内存）"""
    t = t.contiguous().reshape(-1)      # reshape 兼容 0-dim
    return memoryview(t.view(torch.uint8).numpy())


def save_sharded_safetensors(state: dict, out_dir: str,
                             max_shard_bytes: int = 2 << 30,   # 2 GiB
                             flush_bytes: int = 256 << 20,     # 256 MiB
                             drop_cache: bool = True, verbose: bool = True):
    os.makedirs(out_dir, exist_ok=True)

    # ---------- pass 1: 仅规划 ----------
    entries, alias, seen, total = [], {}, {}, 0
    for name, t in state.items():
        if not isinstance(t, torch.Tensor):
            continue
        key = (t.untyped_storage().data_ptr(), t.storage_offset(),
               t.numel(), str(t.dtype))
        if key in seen:                       # tied weights 去重
            alias[name] = seen[key]
            continue
        seen[key] = name
        n = t.numel() * t.element_size()
        entries.append((name, t, n)); total += n

    shards, cur, cb = [], [], 0
    for e in entries:
        if cur and cb + e[2] > max_shard_bytes:
            shards.append(cur); cur, cb = [], 0
        cur.append(e); cb += e[2]
    if cur:
        shards.append(cur)
    if verbose:
        print(f"[ckpt] {len(entries)} tensors / {total/2**30:.2f} GiB "
              f"-> {len(shards)} shards")

    # ---------- pass 2: 逐 shard 流式落盘 ----------
    weight_map = {}
    for si, shard in enumerate(shards, 1):
        fname = (f"model-{si:05d}-of-{len(shards):05d}.safetensors"
                 if len(shards) > 1 else "model.safetensors")
        fpath = os.path.join(out_dir, fname)

        header, off = {}, 0
        for name, t, n in shard:
            header[name] = {"dtype": _T2S[t.dtype], "shape": list(t.shape),
                            "data_offsets": [off, off + n]}
            weight_map[name] = fname
            off += n

        hj = json.dumps(header, separators=(",", ":")).encode()
        hj += b" " * ((-len(hj)) % 8)         # safetensors 要求 8 字节对齐
        start = 8 + len(hj)

        with open(fpath, "wb") as f:          # 预分配，不占内存
            f.write(struct.pack("<Q", len(hj)))
            f.write(hj)
            f.truncate(start + off)

        if off:
            with open(fpath, "r+b") as f:
                mm = mmap.mmap(f.fileno(), start + off, access=mmap.ACCESS_WRITE)
                dirty = 0
                for name, t, n in shard:
                    b, e = header[name]["data_offsets"]
                    src = t.detach()
                    if src.device.type != "cpu":
                        src = src.to("cpu")   # 峰值 = 1 个 tensor
                    mm[start + b: start + e] = _raw(src)
                    dirty += n
                    del src                   # 立刻释放
                    if dirty >= flush_bytes:
                        mm.flush(); dirty = 0 # 压回磁盘，别攒脏页
                mm.flush(); mm.close()

        if drop_cache and hasattr(os, "posix_fadvise"):
            fd = os.open(fpath, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)

        if verbose:
            print(f"[ckpt] {fname}  {off/2**30:.2f} GiB")

    # ---------- 索引 / 非 tensor 元数据 / 别名 ----------
    extra = {k: v for k, v in state.items() if not isinstance(v, torch.Tensor)}
    with open(os.path.join(out_dir, "ckpt_meta.json"), "w") as f:
        json.dump({"aliases": alias, "extra": extra}, f, indent=2, default=str)
    if len(shards) > 1:
        with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"total_size": total},
                       "weight_map": weight_map}, f, indent=2)
```

用法：

```python
sd = {k: v for k, v in model.named_parameters()}   # 只拿引用，零成本
sd.update({k: v for k, v in model.named_buffers()})
save_sharded_safetensors(sd, "/mnt/ckpt/step_1000", max_shard_bytes=4 << 30)
```

这样做算是“新增”内存的地方只有 `.to("cpu")` 那一份。如果连“单 tensor 的 CPU 副本”都放不下（例如 2B 的 embedding），就把这个 tensor 也切块处理：

```python
CH = 64 << 20
tmp = torch.empty(CH, dtype=src.dtype)
for o in range(0, src.numel(), CH):
    k = min(CH, src.numel() - o)
    tmp[:k].copy_(src.flatten()[o:o+k])
    mm[start + b + o*es: start + b + (o+k)*es] = _raw(tmp[:k])
```

---

## 加载侧同样零实例化

safetensors 文件本质上是“header + 裸数据”，可以完全绕开 safetensors 库，直接自己创建 `torch.frombuffer` 视图，真正做到零拷贝：

```python
import mmap, json, struct, torch

class MmapCkpt:
    """整个 ckpt 一条 mmap，取哪个 tensor 才碰哪段页"""
    def __init__(self, path):
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        hl = struct.unpack("<Q", self.mm[:8])[0]
        self.hdr = json.loads(self.mm[8:8+hl])
        self.base = 8 + hl

    def get(self, name):
        d = self.hdr[name]; b, e = d["data_offsets"]
        dt = _S2T[d["dtype"]]
        count = (e - b) // torch.tensor([], dtype=dt).element_size()
        return torch.frombuffer(self.mm, dtype=dt, count=count,
                                offset=self.base + b).reshape(d["shape"])
```

`_S2T` 就是 `_T2S` 的反向映射。注意 mmap 对象必须一直存活，且 `frombuffer` 出来的是只读 tensor，不能原地修改。

---

## 分布式 / TP / FSDP：不要做合并

这是比 mmap 更重要的一点：**训练进程只写 rank-local 碎片，合并在离线 CPU 上做**。这样保存时的峰值就是本 rank 那份，天然不 OOM。

| 场景 | 存法 | 注意 |
|---|---|---|
| FSDP | `StateDictType.SHARDED_STATE_DICT`，每 rank 一个 `.safetensors` | 不做 all-gather；仅靠 DCP 做加载时需要 `planner`，你说不用 DCP，那就自己维护 `rank -> name -> shard` 映射 |
| TP / Megatron | 每 rank 独立落盘（`legacy` 格式即为此） | 千万不要走 `torch_dist` 的 consolidated 路径 |
| DTensor | `p.to_local()` 后按上面方案写 | 记录 `device_mesh` 元信息到 sidecar |
| ZeRO-3 | **别调** `_zero3_consolidated_16bit_state_dict()`，逐 `ds_status` 分片写 | 这函数就是 OOM 源头 |

归一化放在**另一个进程**里跑（甚至另一台机器），拿 mmap 逐 tensor 读、逐 tensor 写到目标格式，全程峰值 = 1 个 tensor。训练任务完全不受影响。

<details>
<summary>如果不想引 safetensors，只用 torch：分片 + <code>torch.save</code>（展开）</summary>

最小改动版，靠“每片足够小”解决 OOM。代价是没有 mmap 加载语义，且每片仍需一次完整 CPU 副本 —— 所以必须先把 GPU tensor 换出：

```python
def save_sharded_torch(state, out_dir, max_shard_bytes=2 << 30):
    os.makedirs(out_dir, exist_ok=True)
    names = [k for k, v in state.items() if isinstance(v, torch.Tensor)]
    # 按 size 切组
    groups, cur, cb = [], [], 0
    for k in names:
        n = state[k].numel() * state[k].element_size()
        if cur and cb + n > max_shard_bytes:
            groups.append(cur); cur, cb = [], 0
        cur.append(k); cb += n
    if cur: groups.append(cur)
    for i, g in enumerate(groups, 1):
        buf = {}
        for k in g:
            t = state[k]
            buf[k] = t.detach().to("cpu").clone() if t.device.type != "cpu" else t
        torch.save(buf, f"{out_dir}/shard-{i:05d}.pt")
        del buf
print("done")
```

关键点：`buf` 用完即 `del`，且不要在循环外持有。这版峰值 ≈ 1 个 shard。
</details>

---

## 几个容易出问题的地方

<details>
<summary>① mmap 的 RSS 仍会增长，但不算“真 OOM”</summary>

写入 mmap 的页会变脏，**并计入 `VmRSS`/`VmHWM`**。它们属于 page cache，是可回收的（`echo 3 > /proc/sys/vm/drop_caches` 能减），内核在压力下会自己回收；但它会被算进 cgroup 的 `memory.current`，如果你的 pod 有硬限制，**照样会被 OOM killer 干掉**。

因此必须：

- 每 `flush_bytes`（建议 128–512 MiB）调用一次 `mm.flush()`，让脏页变成可回收的 clean page；
- 写完一个 shard 后调用 `posix_fadvise(DONTNEED)`，主动把这些页踢出 RSS；
- 调小对应 cgroup 的脏页上限：`sysctl vm.dirty_background_ratio=1`、`vm.dirty_ratio=5`，否则 writeback 速度跟不上你的写入速度，脏页仍会积压。

这套做下来，峰值 RSS 稳定在 `flush_bytes + 最大 tensor` 量级。
</details>

<details>
<summary>② 其实 <code>mmap</code> 不是必需的，<code>seek + write</code> 等价</summary>

因为你要的是“不构造全量 buffer”而不是“随机访问”，所以下面这段和作用一样，还少一层地址空间映射：

```python
with open(fpath, "r+b") as f:
    for name, t, n in shard:
        b, e = header[name]["data_offsets"]
        src = t.detach()
        if src.device.type != "cpu":
            src = src.to("cpu")
        f.seek(start + b)
        f.write(_raw(src))
        del src
```

`BufferedWriter` 遇到大块 `memoryview` 会直接透传给 `raw.write`，一次 syscall 进 page cache，峰值同样是 1 个 tensor。mmap 的真正优势只剩两个：**断点续写**（已写过的段做个 `.done` 标记，重启后 `seek` 跳过不用重算）和**原地 patch 单个 tensor**。没有这两个需求的话，`seek+write` 更稳。
</details>

<details>
<summary>③ tied weights / 共享 storage</summary>

safetensors 官方 `save_file` 遇到共享 storage 会直接抛错（`Some tensors share memory`）。上面代码用 `(data_ptr, storage_offset, numel, dtype)` 做 key 去重，并把别名记进 `ckpt_meta.json`。如果你的模型有 tied embedding（embedding 与 lm_head 指向同一块），这一步能省掉一整个 vocab 的磁盘和 IO。

代价是**加载时必须按别名映射回去**，否则 `load_state_dict(strict=True)` 会报 missing key。
</details>

<details>
<summary>④ dtype / 形态坑</summary>

- `t.view(torch.uint8)` 是 safetensors 自己的做法，bfloat16/float8 都支持；极老版本 PyTorch 上 bf16 可能报错，退化成 `t.reshape(-1).view(torch.int16)` 再手工膨胀；
- 0-dim 标量必须先 `reshape(-1)`，否则 `view(dtype)` 报 `self.dim() cannot be 0`；
- 非连续 tensor（如转置后的 weight）先 `contiguous()`；
- meta device 上的参数（`device='meta'`）没有数据，必须先 materialize 或从别处取，否则 `_raw` 拿到的是野指针长度。
</details>

---

## 验收：如何确认真的没有 OOM

```python
import resource
def peak_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20

print("peak RSS:", peak_gib())          # 应 ≈ flush_bytes + max_tensor
print("peak GPU:", torch.cuda.max_memory_allocated() / 2**30)
```

先拿一个“理论最小峰值”做对照：`flush_bytes + max(tensor_bytes)`。如果实测远高于这个值，基本可以确定有人偷偷做了全量 `.cpu()` 或 all-gather —— 此时可以用 `torch.cuda.memory._record_memory_history()` 或者直接 inspect `state_dict` 里 tensor 的 `device`，看哪个 key 是 `meta`/DTensor。

一句话总结：**别构造全量 buffer，逐 tensor `seek+write` 进预分配文件（想要 mmap 语义就选 safetensors 容器），分布式下只写 rank-local 碎片、合并离线做**；再加上定期 `flush` + `fadvise(DONTNEED)` 控制脏页，峰值内存就压到常数级了。
