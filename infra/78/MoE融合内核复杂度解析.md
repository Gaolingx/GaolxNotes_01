# MoE融合内核复杂度解析

## 🧑‍💻 User

image 其实一个moe层的expert也就这几行 但是写成高性能的fused moe kernel为什么很复杂（包括triton/tilelang 

![image](assets/img-b1cde66b-325e-4bdc-a97c-c1155e3837ba.png)

---
## 😀 默认助手 (7)

## 一句话结论

那几行 PyTorch 代码描述的是**数学语义**（“这个东西算出来是什么”），而 fused MoE kernel 要写的是**执行计划**（“在 132 个 SM、228KB SMEM、TB/s 级带宽上，用哪条指令流把它算出来”）。这两者之间的差距，几乎全部来自**动态形状、ragged 数据、两次 GEMM 的依赖、量化，以及 Hopper/Blackwell 的微架构约束**。

离散度的确很小，但离散度小不等于好写。下面把 naive 版本逐行“翻译成执行计划”，你就能看到复杂度是从哪里渗出来的。

---

## 一、先把 naive 代码的隐含代价摊开

| naive 写法 | 摊到 kernel 里的真实代价 |
|---|---|
| `expert_hit = nonzero()` | **全设备 → 主机同步**，每层一次。破坏 CUDA Graph，流水线直接断裂 |
| `for expert_idx in expert_hit` | $2E$ 次 kernel launch（V3 的 $E=256$ → 每层 512+ 次）。每次 ~5µs，61 层 ≈ 200ms/token 的纯 CPU 开销 |
| `hidden_states[token_idx]` | 隐式 gather，物化一份 $[M_e, H]$ 拷贝，额外一趟 HBM 读写 |
| `chunk(2, dim=-1)` | **布局陷阱**：`w13` 是 $[2I, H]$，gate 和 up 在 N 维上相距 $I$，不一定和 `BLOCK_N` 对齐 |
| `act(gate) * up` | epilogue 融合，需要同一 tile 里同时持有两个 B 切片 → 双累加器 |
| `* top_k_weights` | 可以数学上**上移到 A 的 gather**（整条专家路径对 A 线性），从而省掉一次乘法和一次 pass |
| `index_add_` | 浮点原子加 → **非确定性**。要么接受不可复现，要么换成确定性 reduce pass |
| `torch.zeros_like` | 一次全量 memset，纯浪费带宽 |

这张表本身就是答案的一半：**naive 版本好看，是因为它把 5 个独立 kernel、大量 launch、两次 host 同步和 3 趟额外 HBM 流量全藏在了 Python 的语法糖后面。**

---

## 二、真正难的地方

### 1. 动态 shape 和“静态 grid”的硬约束（最核心）

$M_e$（每个专家收到的 token 数）只有运行时才知道。你不能在 host 上读它——一读就同步，一同步 CUDA Graph 就废了。所以一个高性能实现必须是：

- **device 端算 exclusive prefix sum**：$\text{em}[e] = \sum_{e'<e} \lceil M_{e'} / \text{BLOCK\_M} \rceil$，把 `blockIdx` 映射到 `expert_id`；
- **grid 用上界 + persistent loop**，真实工作量由 device 端的计数器决定（work stealing）;
- 或者一次 kernel 只处理“调度”，把实际 GEMM 留给后续。

这就是为什么 Triton 里写 grouped GEMM 一定要那个 **sentinel row** 技巧——越界的 `offs_m` 必须 clamp 到一行全零的哨兵行，否则 gather 会踩到别的 expert 的数据：

```python
offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
mask_m = offs_m < num_tokens_post_padded
row = tl.load(sorted_ids_ptr + offs_m, mask=mask_m, other=num_tokens)  # 哨兵行
a = tl.load(a_ptr + row[:, None] * H + offs_k[None, :],
            mask=mask_m[:, None], other=0.0)
```

你这个截图里 `if expert_idx == self.num_experts: continue` 其实已经暗示了这套 padded/sentinel 约定——参考实现里一行 `continue`，kernel 里就是一堆 mask 和边界算术。

### 2. Ragged + 负载不均

- 每个专家的行数要 pad 到 `BLOCK_M` 的整数倍 → 输出 buffer 里有“空行”，你却得为它们付出带宽和掩码；
- 路由是**倾斜**的：少数热专家拿到绝大部分 token。如果按朴素方式“一专家一 grid”，尾效应会把 GPU 拖到 20% 利用率。要么 stream-K，要么 persistent + 原子工作队列，要么**按 N/K 而不是按 M 切**（见第 5 点）。

### 3. gather/scatter 与 TMA 天然对立

这是最容易被低估的一条：

- **预排列（pre-permute）**：先把 token 按专家排序拷贝成连续矩阵 → A 可以直接用 TMA，但多一趟 HBM 带宽（decode 阶段这趟很贵）；
- **间接寻址**：GEMM 里直接 `A[sorted_ids[offs_m]]` → 省一趟拷贝，但 **TMA 描述符没法用**（TMA 要连续张量），退化成一堆 per-row `cp.async`，流水线深度和带宽效率都掉。

DeepGEMM 干脆提供了两种 layout（`contiguous` / `masked`）让你按场景选——**这说明连 DeepSeek 自己都没找到“一种写法两头都赢”的方案**。这就是复杂度的证据。

### 4. 两级 GEMM 基本不可能真融合

很自然的想法是“把 w13 和 w2 融进一个 kernel，中间结果留在 SMEM”。算一下预算：

$$\underbrace{\text{BLOCK\_M}}_{64} \times \underbrace{I}_{2048} \times 4\text{B (fp32)} = 512\text{KB} > 228\text{KB (H100 SMEM)}$$

即使降到 bf16 也要 256KB，加上双缓冲和 A/B tile 完全放不下。所以工程上的“fused MoE”实际是：

$$\text{kernel}_1: \text{gather} + w_{13} + \text{swiGLU} + w_{\text{route}} \;\longrightarrow\; \text{workspace}$$
$$\text{kernel}_2: \text{workspace} + w_2 \;\longrightarrow\; \text{scatter-add}$$

**所谓“融合”是把 512 次 launch 压到 2 次、把 gather/activation/weight 塞进 epilogue，而不是把两个 GEMM 合成一个。** 中间那趟 workspace 往返（$M \times I$ 大小）是省不掉的，只能优化。

（只有 $I$ 很小时才能做单 kernel 全融合，所以你在论文/小模型里偶尔能看到，V3 这个尺寸下不行。）

### 5. Decode 和 Prefill 是两种完全不同的 kernel

这一点对 MoE 尤其致命。算一下 V3 在 decode 时的真实情况：batch=128、$top_k=8$、$E=256$ → 平均每个专家只有 $M_e \approx 4$ 个 token，但几乎**所有 256 个专家都会被命中**。

于是每层要读的权重是：

$$256 \times 3 \times 2048 \times 7168 \approx 11.3\text{B params} \approx 11\text{GB (fp8)}$$

61 层 ≈ 671GB/次前向。在 8×H800（聚合 26.8TB/s）上理论下限 ≈ 25ms → 约 40 tok/s，这正好对上公开数字。

**所以 decode 阶段的 MoE 根本不是 GEMM 问题，是“把 11GB 权重以峰值带宽扫一遍”的问题**：tensor core 全程空转，$M=4$ 时算术强度趋近于 0。你需要的是

- 沿 **N 或 K 切**而不是沿 M 切（$N=4096$ 切 32 份就有 8192 个 CTA，填满机器）；
- 足够的预取深度（`num_stages` 拉满）、`cp.async` bulk / TMA；
- CTA 排布让相邻 CTA 命中同一专家、共享 A，吃 L2。

而 prefill 时 $M_e$ 很大，是正常 TC-bound GEMM。**同一个算子，两端的最优 kernel 结构完全相反**，所以工业实现里基本都有多条 dispatch 路径（decode kernel / prefill kernel / 不同 config 表）。这是“几行代码”完全体现不出来的东西。

### 6. SwiGLU 的布局陷阱

`chunk(2)` 在 PyTorch 里是一行，在 kernel 里意味着：你要在同一个 tile 里拿到 `w13` 的第 $n$ 行和第 $n+I$ 行。做法是**双 B tile + 双累加器**，A 只加载一次：

```python
acc_g = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
acc_u = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
for k in range(0, K, BLOCK_K):
    a = load_a(k)
    acc_g += tl.dot(a, load_b(w13, off_n,     k))   # gate: 行 [0, I)
    acc_u += tl.dot(a, load_b(w13, off_n + I, k))   # up:   行 [I, 2I)
out = acc_g * tl.sigmoid(acc_g) * acc_u             # 中间结果永不落盘
```

代价是 B 的 SMEM 占用翻倍、流水线寄存器压力翻倍。另一条路是把权重**预先重排成 interleaved 布局**（让 gate/up 在 N 维上相邻），这样单 tile 就能取到两者——但这要求你在权重加载阶段多做一个 permute，且要保证和推理引擎的权重格式一致。**每个选择都要牵连上下游。**

### 7. 量化的复杂度可能是整件事的一半

真实部署是 FP8/INT4 blockwise 量化。以 DeepGEMM 的 FP8 为例：scale 是 $128\times128$ 块粒度，也就是 **K 维每 128 个元素就换一个 scale**。这意味着：

- 内层循环里不能简单累加，每跨过一个 K-block 就要做一次 **promotion**（把 FP32 累加器按 scale 缩放后累到更高精度的二级累加器里），否则精度崩；
- 为了省掉乘法，常用 **pow2 scale**（scale 强制为 2 的幂），把 dequant 变成指数位操作；
- per-token 动态量化、per-group 激活量化、scatter-add 时的 mixed dtype 位运算……

DeepGEMM 之所以存在，很大一部分原因就是 cuBLAS 的 FP8 GEMM 不支持这种 blockwise scale 的融合。你在 naive 代码里看到的 `torch.nn.functional.linear` 是“干净”的 bf16，现实是它下面有 3 层量化逻辑。

---

## 三、为什么 Triton 特别吃力，TileLang 也不轻松

| 能力 | Triton | TileLang | CUTLASS / DeepGEMM |
|---|---|---|---|
| 表达 tile 级 GEMM | 极其简洁 | 简洁 | 啰嗦 |
| 手动控制 SMEM 布局/swizzle | ❌ 基本靠猜 | ✅ `T.annotate_layout` | ✅ |
| 软件流水线 | `num_stages` 黑盒 | ✅ 显式 pipeline | ✅ 完全手控 |
| TMA / multicast | 部分支持，grouped 场景常退化 | ✅ | ✅ |
| Warp specialization | 新版本才有实验性支持 | ✅ | ✅ |
| Cluster / DSMEM | ❌ | 部分 | ✅ |
| 动态 grid / work stealing | 要靠 while + atomic 硬凑 | 可以但别扭 | ✅ |

Triton 的问题不是“表达不了”，而是**表达不了“为什么慢”**：你写出来的 grouped GEMM 语法上对，但实际会掉到没有 TMA、没有 warp specialization、layout conversion 走 SMEM 往返的路径上，在 Hopper 上比 CUTLASS 慢 20%~2x。你没法直接控制，只能靠试 config 去撞。

TileLang 给了控制力，代价是**你得自己负责正确性**：SMEM 的 swizzle 要和 `T.gemm` 期望的 layout 匹配、pipeline stage 之间不能写冲突、边界要自己 mask。它把“几行 Python”变成了“几百行接近 CUDA 的 DSL”——这恰恰是回答你问题的：**复杂度不是消失了，是被显式化了。**

---

## 四、复杂度到底分布在哪（我的主观配比）

```text
动态形状 / 调度 (prefix sum, persistent, 无 host sync)   ~25%
decode 带宽路径 (split-N/K, 预取, L2, CTA 排布)          ~20%
量化 (blockwise fp8, promotion, pow2)                    ~20%
gather/scatter 与 TMA 的取舍、layout 选择                 ~15%
epilogue 融合 (swiGLU 双 tile, routing weight 上移)       ~10%
Hopper/Blackwell 特性 (TMA multicast, WS, TMEM)          ~10%
```

对比一下 naive 版本：它把这 100% 全部外包给了 cuBLAS + 解释器 + 512 次 launch。

---

## 五、如果你要动手，务实的路线

1. **先写“正确但慢”的 grouped GEMM**：device 端 prefix sum + sentinel row + 2 个 Triton kernel（w13+swiglu / w2+scatter）。先不管性能。
2. **把它当 oracle 的镜像来测**：空专家、所有 token 挤一个专家、$top_k$ 有重复、$M_e$ 不是 `BLOCK_M` 整数倍、$E$ 不被 grid 整除——这些边界才是 bug 的主要来源，不是你担心的矩阵乘本身。
3. **单独 profile decode 场景**：如果 $M_e \approx 4$，你会发现时间全在 B 的加载上，此时 `BLOCK_M=16/32`、`BLOCK_N` 调大、`num_stages` 拉满是第一优先级，而不是调 `BLOCK_K`。
4. **再考虑 TileLang/DeepGEMM 抄结构**：一旦你确认瓶颈是 TMA 和 warp specialization，Triton 就到顶了。

**一句话收尾**：那几行代码的价值在于它精确定义了“正确答案”。而高性能 kernel 的复杂度，全部来自“在保持这个正确答案的前提下，把执行方式重写一遍”——而执行方式里每一个自由度（who 排布、who 搬运、who 累加、who 同步）在 MoE 里都被动态形状和两级 GEMM 的依赖同时约束着，这才是它比普通 GEMM 难的地方。

<details>
<summary>补充：为什么不能就用 <code>torch._grouped_mm</code> / cublasLt grouped GEMM？</summary>

可以，而且这是最省事的 baseline（PyTorch 2.6+ 的 `torch._grouped_mm` 已经比较可用）。但它只解决“两个 GEMM”，不解决：

- gather/scatter 的融合（你还得自己物化 permuted buffer）；
- swiGLU 的 epilogue 融合（要单独一趟）；
- routing weight 的乘法；
- blockwise FP8 的 scale 处理；
- 动态 grid 与 CUDA Graph 的兼容。

所以它通常能拿到 fused kernel 的 60%~80%，剩下那 20% 才是各家 kernel 团队在卷的东西。

</details>
