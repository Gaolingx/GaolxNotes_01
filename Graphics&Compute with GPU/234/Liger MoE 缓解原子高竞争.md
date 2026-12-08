# Liger MoE 缓解原子高竞争

## 🧑‍💻 User

https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/fused_moe_kernels.py
看看这个是怎么缓解"直方图"类的原子操作高竞争地址问题的

---
## 😀 默认助手 (7)

我已经拿到完整源码（raw 全文，含 K1/K2/K3 三个 routing kernel 与前后向 GEMM），下面按“它到底改了什么”来讲。

# 一句话结论

它**没有优化那个高竞争 atomic 本身，而是把竞争“从根上挪走”**：用两层手段——

1. **地址私有化（privatization）**：把全局 `count[E]` 拆成 `partial_sum[E, n_tiles]`，每个 CTA 只写自己那一列，**跨 CTA 的地址集合完全不相交**，竞争被压缩到 CTA 内部；
2. **用排序+分段扫描替代“带返回值的原子游标”**：真正致命的原子模式（`pos = atomic_add(cursor[expert], 1)`，每 token 打一个地址、还要拿回旧值、还不可复现）被 `tl.sort` + `tl.associative_scan` 彻底替换，写回全是 `tl.store`。

---

# 1. 先看它面对的两个“直方图式”竞争

| 朴素实现 | 地址数 | 每地址平均命中 | 是否需要返回值 | 确定性 |
|---|---|---|---|---|
| `atomic_add(count[e], 1)` 统计频次 | $E$ | $TK/E$ | 否 | 计数和确定 |
| `pos = atomic_add(cursor[e], 1)` 分配位置 | $E$ | $TK/E$ | **是**（`atom` 而非 `red`，必须等回程） | **不确定** |

以 $T=32768,K=8,E=128$ 为例，$TK=262144$，朴素方案 **一个地址被砸两千多次**；如果路由倾斜（某个 hot expert 吃 30% token），单地址会被砸 7~8 万次，这是典型的“高竞争地址”。

<details>
<summary><b>2. 手段一：K1 的 tiled private histogram（地址私有化）</b></summary>

```python
tile_id = tl.program_id(0)                     # grid = (n_tiles,)
# ① 先把"自己这一列"清零 —— 不依赖全局 memset kernel
tl.store(partial_sum_ptr + e_offs * n_tiles + tile_id,
         tl.zeros([E_POW2], tl.int32), mask=e_offs < E)
...
# ② 计数：地址 = expert * n_tiles + tile_id
tl.atomic_add(partial_sum_ptr + safe_experts * n_tiles + tile_id,
              tl.full([TOKENS_PER_TILE * K_POW2], 1, dtype=tl.int32),
              mask=flat_mask)
```

关键点拆开看：

**(a) 每个 CTA 独占一列 → 跨 CTA 零竞争**
地址全部满足 $\text{addr} \bmod n_tiles = tile\_id$。不同 CTA 的 `tile_id` 不同，所以**它们写的地址集合是互不相交的**。换句话说：竞争不再是“全网格砸 $E$ 个计数器”，而是“每个 CTA 内部砸自己的 $E$ 个计数器”。per-address 压力下降正好 **$n_tiles$ 倍**（上例 $256\times$：2048 次 → 8 次）。

**(b) 行主序 `(E, n_tiles)` 是刻意的双向布局**
- 对 K1：不同 expert 之间地址相差 `n_tiles`，天然把热 expert 和冷 expert 分到不同 cache line 区段；
- 对 K2：`partial_sum[e, :]` 是 **stride-1 连续读**，前缀扫描是合并访问的。

**(c) zero-then-count，无需全局清零 pass**
`partial_sum` 不做预清零，每个 CTA 自己清自己那列。省一次全量 memset，也省掉“清零完成”的跨 CTA 同步——因为 kernel 边界本身就是 barrier。

**(d) 返回值被丢弃**
`tl.atomic_add(...)` 的返回值没被用，编译到 `red.global.add` 语义（单向、不阻塞等回程），而不是 `atom`。**注意**：Triton 目前**不会**自动做 warp 内同地址聚合，所以这里省下的纯是“跨 CTA 序列化 + 回程等待”，不是把同地址 lane 合并了。

**(e) 掩码 lane 重定向到 expert 0**
```python
safe_experts = tl.where(flat_mask, flat_experts, 0)   # 越界/无效 lane 指向合法地址
```
配合 `mask=flat_mask` 真正屏蔽，只为保证向量里的指针本身合法（避免 UB），不会产生虚假计数。

**代价对比：** 总 atomic 次数不变（仍是 $TK$ 次），但**分布**从 $E$ 个地址变成 $E \cdot n_tiles$ 个地址（上例 32768 个计数器，int32 共 128 KB，可以忽略）。这是“用内存换竞争”的经典 replica-then-reduce 结构。
</details>

<details>
<summary><b>3. 手段二：K2 前缀和 —— 把“竞争”变成“确定性的 scan”</b></summary>

```python
if pid < E:                      # PID 0..E-1 并发，每个专家一个 CTA
    tile_counts = tl.load(expert_partial_sum_ptr + offs, ...)
    excl_cumsum = tl.cumsum(tile_counts, 0) - tile_counts + curr_sum
    tl.store(expert_partial_sum_ptr + offs, excl_cumsum, ...)   # 原地：counts → prefix sums
elif pid == E:                   # 单 CTA 串行扫 E，同时算两个 cumsum
    expert_start_idx[e]      = Σ freq[0..e-1]
    expert_tile_offset[e]    = Σ ceil(freq[0..e-1]/BLOCK_M_TOKEN)
```

这一步是全套设计的关键枢纽：

- **原地把 raw counts 变成 exclusive prefix sums**。这样 K3 里一行代码就拿到“本 tile 之前该专家已有多少 token”：
  ```python
  within_expert = tl.load(partial_sum_ptr + pid_m + expert * n_tiles, ...) + within_expert_rank
  ```
  **中间不需要任何 atomic**——因为每个 tile 的 base 是别人算好、只读的。
- **grid-wide 串行被收敛到一个点**：全局 prefix 本质串行，它没用 atomic 抢，而是让 PID $E$ 一个 CTA 顺序扫 $E$（$E$ 小），同时 PID $0..E-1$ 的 per-expert scan **完全并行**、互不等待。这是“把不可避免的串行集中到一处，其余全部并行”。
- 顺带把 `expert_start_idx` 和 `expert_tile_offset` 一趟算完，省一个 pass。
</details>

<details>
<summary><b>4. 手段三：K3 用 sort + 分段扫描彻底消灭“原子游标”</b></summary>

这是替代 `pos = atomic_add(cursor[expert], 1)` 的那一段：

```python
# 打包：高16位 = expert_id，低16位 = tile 内原始偏移
kv_pairs = tl.sort(((expert << 16) | offs_local).to(tl.uint32), 0)
expert   = kv_pairs >> 16

# 同 expert 成段 → 段内可结合加法（_keyed_add）得到 run-length
scan_input = (kv_pairs & 0xFFFF0000) | 0x00000001
inclusive_run_lengths = tl.associative_scan(scan_input, 0, _keyed_add)
within_expert_rank = (inclusive_run_lengths - 1) & 0xFFFF

# 全局位置 = 前缀和给的 base + 本地 rank —— 纯算术，无原子
s_reverse = expert_start + within_expert
```

`_keyed_add` 的巧妙处：`key << 16 | count` 打包成单个 uint32，`where(kx == ky, x + y - kx, y)` 就是**以 expert 为段键的资产式分段求和**，一次 `associative_scan`（log 步）同时得到所有段内秩。

然后写回：

```python
tl.store(s_scatter_idx_ptr + s_reverse, entry_idx, mask=mask)     # 逆映射
tl.store(x_gather_idx_ptr + s_reverse, entry_idx // K_POW2, ...)  # 收集索引
tl.store(tile_row_start_ptr + flat_tile_idx, ...)                 # tile 元数据
```

**因为 `s_reverse` 是一个排列（双射），所有目标地址互不相同，所以全部是 `store`，一个 atomic 都不需要。** 整个 MoE 里最热的“给每个 token 找个位置”的操作，被换成了“排序 + 前缀和 + 唯一地址写入”。

配套的反向前向 GEMM 也是同一哲学，代码里直接写明了：
> `No atomics — rows are unique per CTA in sorted space.`
</details>

---

# 5. 唯一保留 atomic 的地方，以及为什么它是安全的

`_moe_bwd_down_proj_kernel` 里算 `∂L/∂s_k` 时仍然用 atomic：

```python
# 网格有 ceil(I/BLOCK_N) 个 N-tile，每个贡献一段 I 的部分和 → 必须累加
dS_partial = tl.sum(acc * y1, axis=1)
tl.atomic_add(dS_ptr + flat_tk_idx, dS_partial, mask=row_mask)
```

对照一下碰撞度：

| | 地址（索引） | 竞争者数量 |
|---|---|---|
| 朴素 MoE 直方图 | `cursor[expert]` | **所有 token**（$TK$） |
| 这里 dS | `dS[flat_tk_idx]`，每行唯一 | **只有该 M-tile 的 $N_{tiles}=\lceil I/BLOCK\_N\rceil$ 个 CTA** |

即：**碰撞度从“token 数量级”降到“N-tile 数量级”（几十）**，且每个地址只被固定的一小组 CTA 碰，不是随机扇入。附带 `reset_to_zero=["dS_ptr"]` 处理 autotune 多次重放累加的问题——说明作者清楚 atomic 累加器在 autotune 下的语义陷阱。

---

# 6. 为什么这套组合能成立（以及它买来的额外好处）

<details>
<summary><b>为什么不直接在 K1 里用 sort 顺便算完计数？</b></summary>

因为 **K3 需要 `partial_sum` 的跨 tile 前缀和**，而 prefix 需要全局屏障。所以必须拆成三阶段，靠 **kernel launch 边界当 grid-wide barrier**：

```
K1: 私有直方图 (atomic, 但地址私有)
      ↓ kernel 边界 = 全局屏障
K2: tile counts → prefix sums，并算 expert 偏移
      ↓ kernel 边界 = 全局屏障
K3: sort + 分段 scan → 唯一地址 store
```

这是“分阶段 + kernel 边界同步”换掉“device-wide 原子同步”的标准手法。
</details>

<details>
<summary><b>额外白送的两个好处</b></summary>

1. **确定性 / 可复现**：位置来自整数排序 + 扫描，不依赖 atomic 完成顺序。同样输入永远得到同一个 permutation——对调试、对齐参考实现、RL 训练复现都重要。朴素 atomic 游标是 run-to-run 不同的。
2. **下游 GEMM 变成规整的 grouped GEMM**：`tile_row_start` / `tile_expert` 让每个 CTA 只需一次 `tl.load` 就知道自己该读哪个专家的哪些行，反查 `expert_end` 做行掩码，不需要在 GEMM 里再做任何 atomic 或搜索。
</details>

<details>
<summary><b>残余问题与取舍（别忽略）</b></summary>

1. **CTA 内竞争仍在**。同一个 tile 内打到同一个 `(expert, tile_id)` 的 lane 依旧在 L2 上串行。上例平均 8 次/地址，可以接受；但如果路由极度倾斜 + tile 很大，这里会重新变成瓶颈。真正想再压一层，需要 **warp 内同地址聚合（match/ballot + 单 lane 一次 atomic）** 或 block 级直方图（如 `tl.histogram`），这份代码没做。
2. **排序不是免费的**。`tl.sort` 是 O$(n\log^2 n)$ 比较，所以有硬约束：
   ```python
   tl.static_assert(BLOCK_SIZE <= 32768)
   ```
   并且 16 位打包要求 `offs_local < 65536`、段内 run-length 也不溢出 16 位——`BLOCK_SIZE ≤ 32768` 正好把这两条都兜住。
3. **两阶段 tile 粒度强耦合**：K1 的 `TOKENS_PER_TILE` 和 K3 的 `TOKENS_PER_BLOCK` 必须一致（都通过 `pid_m` 索引同一套 tile），`partial_sum[pid_m]` 的偏移才能直接当 base 用。这是个隐式契约，改一个必须改另一个。
4. **单 CTA 串行扫 $E$** 在超大 $E$（几千个专家）时会变成尾巴延迟，不过相对 $TK$ 规模仍可忽略。
</details>

---

# 7. 如果你要复刻这套思路，检查清单

- [ ] **先数地址**：你的热点是“$N_{writer}$ 个写者 → $N_{counter}$ 个地址”。只要 $N_{counter} \ll N_{writer}$，就用 **privatization**（按 tile/block/SM 复制一份，最后 reduce），收益 $\propto$ 副本数。
- [ ] **让每个副本的地址集合可静态切分**（这里靠 `addr = expert * n_tiles + tile_id` 的模运算实现），避免 padding / 边界把不同写者的地址叠在一起。
- [ ] **拒绝带返回值的原子**。只要你不是真需要旧值，就别用 `atom`；需要旧值 = 你在用原子做“序号分配”，那就应该改成 **sort + 分段前缀和**。
- [ ] **用 kernel 边界当全局屏障**，而不是 device 级原子同步；把不可避免的串行（全局 prefix）收敛到一个 CTA 或一层 scan。
- [ ] **输出阶段做到双射**：只要最终写地址是排列（唯一），就全用 `store`，零 atomic。
- [ ] **量化验证**：改完前后对比 per-address 平均命中次数、atomic 指令数、以及倾斜路由（hot expert）下的最坏值——只看平均值会被路由倾斜骗过去。

<br>

**相关位置速查**（file: `src/liger_kernel/ops/fused_moe_kernels.py`）

| 机制 | 位置 |
|---|---|
| 私有化直方图 | `_moe_router_histogram_kernel` |
| counts → prefix sums + 串行收敛 | `_moe_router_prefix_sum_kernel` |
| sort + `_keyed_add` 分段扫描 | `_moe_router_scatter_kernel` / `_keyed_add` |
| 唯一地址 → `store`（无原子） | `_moe_bwd_dX_expanded_kernel` |
| 唯一保留 atomic 的地方（碰撞度受控） | `_moe_bwd_down_proj_kernel` 中的 `dS` |
