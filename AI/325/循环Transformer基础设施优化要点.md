# 循环Transformer基础设施优化要点

## 🧑‍💻 User

loop transformer的infra有哪些需要特别处理的地方，比如kvcache manage、mtp、flashattn、kernel fusion、tp/dp parallel处理等等

---
## 😀 默认助手 (7)

下面这些思考面向 **recurrent-depth / looped transformer**（Universal Transformer、Huginn 式 recurrent depth、Ouro / LoopLM 式 looped LM、weight-tied layers 的变体）。核心思路是：**先弄清 loop 到底改变了哪些资源账本，再逐项讨论基础设施**。因为很多“坑”都来自一个误解——以为 loop 能省掉 KV cache 或 attention。

---

## 0. 先分清：loop 变了什么、没变什么

| 资源 | 与同等虚拟深度 $N_{\text{virt}}=L_{\text{block}}\times N_{\text{loop}}$ 的 dense 模型相比 | 含义 |
|---|---|---|
| 参数量 / 优化器状态 | **$\div N_{\text{loop}}$** | 权重只有一份，可极快地广播到所有 DP 副本，冷启动快，单卡可容纳更大 block |
| 前向 FLOPs | **基本不变** | 每个 loop 都要算一遍 attention，并没有节省计算 |
| KV cache | **基本不变**（甚至可能更糟） | 关键点，见 §2 |
| Activation | **基本不变** | 但每卡可用于 activation 的预算变大（参数省了 $N$ 倍） |
| All-Reduce / All-Gather 次数 | 与 dense 相同，但**难以互相掩盖** | 所有通信都聚集在循环尾部，见 §7 |
| 调度自由度 | **质变** | loop 数是可运行时设置的算力旋钮，loop 边界是天然状态检查点 |

一句话：**loop 省的是“权重驻留”,不是“激活/KV”**。所有 infra 结论都是从这句话推出来的。

---

## 1. 计算图与显存：真实账本

设 block $= L_b$ 层、隐层 $d$、序列长 $S$、batch $B$、loop 数 $N$。

$$
\text{activation} \sim N \cdot L_b \cdot S \cdot B \cdot d \quad\text{(与 dense 同深度的 } L_b N \text{ 层完全相同)}
$$

但有三处需要特别处理：

1. **checkpoint 粒度天然对齐 loop body**。你可以只在 loop 边界存 $H^{(i)}$，block 内部全量重算；也可以“从 $H^{(0)}$ 整段重算”。代价曲线和 dense 的 $\sqrt{L}$ 策略同构，**但 loop 版本更简单**：丢掉整段循环只需 1 个 scalar 决策，不需要 schedule 搜索。
2. **truncated BPTT**。很多 looped LM 只反传到最近 $k$ 个 loop → 前 $N-k$ 个 loop 可以 `no_grad`，显存直接减半、microbatch 可放大。这就成了 infra 必须提供的能力：**`detach_at_loop_boundary` 开关 + 每个 loop 的 loss 权重**，不能只当成模型代码里的一行 `if`。
3. **logits 是新的显存瓶颈**。如果每个 loop 都接一个 exit head / MTP head，就是 $N\times M$ 份 $S\times V$ logits → 必须先上 **chunked / fused cross-entropy**（把 vocab 维度切块，边算边累加），否则显存被 logits 吃穿。

---

## 2. KV cache / 状态缓存：最容易被误判的地方

这是 loop transformer 与 dense 差别最大的地方，也是最容易做错的地方。

### 2.1 为什么 attention KV 不能跨 loop 复用

标准 recurrent-depth 形式：

$$
H^{(0)}=\text{Embed}(x),\qquad H^{(i+1)}=B\!\left(H^{(i)}\right)+\text{Inject}(x)
$$

第 $i$ 个 loop 的 $K^{(i)}=H^{(i)}W_K$、$V^{(i)}=H^{(i)}W_V$。$W_K,W_V$ 权重虽然是共享的，但**输入 $H^{(i)}$ 每个 loop 都在变**，所以 $K,V$ 每个 loop 都要重算。

推论（重要）：

- **KV cache 规模 = $N\times L_b\times S\times d_{kv}$，和 dense 同深度模型一模一样。loop 在这里没有任何节省**。
- 而且你没法像 dense 那样“layer 算完就扔”——loop 结构下你要么缓存 $N$ 层虚拟深度的 KV，要么只缓存 $H^{(i)}$ 序列再每 loop 现算 KV。

### 2.2 两种缓存策略，选一个

| 策略 | 存什么 | 显存 | 额外算力 |
|---|---|---|---|
| **Depth-paged KV**（推荐默认） | 每个虚拟层 $(i\cdot L_b + l)$ 一份 KV | $N\!\cdot\!L_b\!\cdot\!S\!\cdot\!2d_{kv}$ | 0 |
| **Recurrent-state cache** | 只存 $H^{(i)}$ for $i=1..N$ | $N\!\cdot\!S\!\cdot\!d$ | 每 loop 重算一次 $K,V$ projection |

注意：$d$ 与 $2d_{kv}$ 在 GQA 下同量级（$8$ kv heads $\times 128$ vs $4096$：$2048$ vs $4096$），**所以第二种并不省内存**，只是把 cache 变成了“状态”。它的真正价值在别处：

> **状态是可检查点、可迁移、可暂停的**。$H$ 是一个形状规整的 tensor，天然适合 preemption / swap / 跨实例迁移；而 paged KV 需要 block table 序列化。

### 2.3 需要修改 serving 框架的地方

1. **PagedAttention 增加“虚拟深度”维**。`kv_cache[physical_layer, block, offset, ...]` 里的 `physical_layer` 从 $L$ 变成 $N\cdot L_b$。block table 不用改，但 cache 容量估算、watermark、prefix cache 命中判断全都要改。
2. **Prefix caching 收益被严重压缩**。共享前缀要复用，必须存“前缀在每个 loop 深度上的 $H^{(i)}$ 或者 KV”——也就是 $N\times$ 的 prefix cache。$N=32,S=4096,d=4096$、bf16 是 **约 1 TB 单序列**，不可行。所以 looped model 的 **prefill 无法蹭 prefix cache，长 system prompt 的摊销优势基本消失**。这一点在选型时要提前算清楚，否则上线才发现 cache 命中率归零。
3. **Loop 边界 = 天然抢占点**。请求跑到第 $i$ 个 loop 被抢占，状态就是一份 $H$（或该深度的 KV），下次直接从 loop $i$ 续跑，不需要重算 prefill。这是 looped model 相对 dense 的**真实 serving 优势**，值得专门实现“loop-level preemption / migration”。
4. **降低 KV 的架构侧杠杆**：如果 recurrence 发生在**小 scratchpad**上、对真实序列用 **cross-attention**（KV 只算一次、跨 loop 完全复用），KV cache 立刻从 $N\times$ 降到 $1\times$。这是 infra 团队应该主动向 modeling 团队提的设计要求——**“loop 内只有 scratchpad 自注意力，长序列走 frozen cross-attention”**，能省掉上面全部麻烦。

---

## 3. 自适应深度 / exit gate：从“模型特性”变成“调度问题”

有 exit gate（ACT / Ouro 式 entropy-regularized halting）时，每个请求的 loop 数不同，静态 batch 直接失效。三个必须做的东西：

**(a) Iteration-stepped continuous batching。**
关键观察：**Linear 层完全不关心你处在第几个 loop**——它只是 $W\cdot H$，token 从哪个 loop 来都一样。所以每个“逻辑 step”把所有活跃 token 沿 token 维拼成一个大 GEMM 就行，**ragged loop 数不影响 GEMM 效率**。只有 attention 需要按 sample 的当前深度去索引自己的 KV。这等价于把 loop 当成“可变层数”做 continuous batching，和 early-exit serving 是同一类问题。

```python
# 伪代码：iteration-level scheduler
for step in range(max_loops):
    active = [r for r in running if r.loops_done < r.max_loops and not r.halted]
    tokens = pack(active)             # (ΣS_i, d) 一个大 tensor
    h = block_forward(tokens, kv=per_req_kv(active), depth=per_req_depth(active))
    for r in active:
        r.halting_prob = exit_gate(h_r)
        if cumhalt(r) > 1 - eps: r.finish()
    admit_new_requests()              # 新请求从 loop 0 进入，填补尾部空洞
```

**(b) 尾部空洞**。后面的 loop 里活跃请求变少，GEMM 缩小 → 利用率掉。缓解：按“预测 loop 数”分桶 / 用便宜 draft 预估 loop 数 / 允许新请求在任意 step 入队（上面伪代码最后一行）。

**(c) CUDA graph 与动态控制流**。exit gate 是数据相关的，图捕获会碎。三种工程解法：
- 捕获到**固定 max_loops，用 mask 屏蔽已 halt 的样本**（最常用，浪费算力但稳）；
- 捕获**按 loop 数分桶的多套 graph**（`N ∈ {4, 8, 16, 32}`）；
- CUDA 12.3+ 的 **conditional graph nodes**，真的做数据相关跳转。

---

## 4. MTP：两种含义，两种 infra 代价

### 4.1 Loop-wise MTP（每个 loop 都预测未来 token / deep supervision）

- **显存**：$N$ 份 logits，配合 fused CE 才能扛住（见 §1.3）。
- **TP 下的 vocab-parallel head**：每份 logits 都要一次 hidden 的 all-gather / all-to-all → 通信量 $\times N$。要么把 MTP head 放在 TP 外（DP 域算 loss），要么做“只 all-gather 到需要的 rank”。
- **loss 归一化**：不同 loop 的 loss 量级不同（浅 loop 梯度大、深 loop 梯度小），不能简单平均；否则有效学习率随 $N$ 漂移。需要 per-loop loss weight + per-loop grad-norm 监控。
- **反传**：$N$ 个 head 的 backward 天然会聚到同一份权重上，梯度是 $\sum_i g_i$，通信上反而是好事（DP 端只同步一次）。但 **grad clip 必须按累积后的范数算**，且 clip 阈值应该随 $N$ 调整。

### 4.2 MTP 作为 speculative decoding（这是 looped model 的“独占优势”）

looped model 天生自带一个**零成本 draft model**：

> **用 1~2 个 loop 出 draft，用完整 $N$ 个 loop 做 verify。**

draft 和 verify **共享同一份权重**（占显存 0 额外成本），甚至共享 KV 前缀。这是 looped 架构相对 dense 的杀手级特性，比 Medusa/EAGLE 更干净：不需要额外训练 draft head，只需在浅 loop 处加一个 head 或者直接用 logit lens。

Infra 侧需要：**“loop 数”成为 verification budget 的一部分**，spec decode 的 tree verification 要能接受“logits 来自不同深度”的混合分布——注意这里**draft 分布和 target 分布不是同一个模型**，接受率修正（$p/q$ ratio）要用**同一次 verify 的浅 loop logits** 作为 $q$，别直接拿 dense spec decode 的代码套。

---

## 5. FlashAttention：kernel 不用改，周边全要改

FA 本身是 drop-in 的，问题都出在“被调用 $N$ 次”和“循环数可变”上：

1. **Backward 的 activation 是 $N\times$**。FA 反传要重算 $S,P$，$N$ 个 loop 就有 $N$ 组 $Q,K,V$ 需要保留或重算。显存账和 dense 同深度一致，但**重算的时序必须从 loop $N$ 倒着来**，并且 loop $i$ 的重算依赖 $H^{(i-1)}$——所以 $H^{(i)}$ 的存储/重算 schedule 必须和 FA 的 recompute 对齐，不能让框架各自为政。
2. **变长循环数 = 变 batch**。一个 batch 里请求 A 在第 3 个 loop、B 在第 7 个 loop：linears 可以打包（§3a），但 **attention 的 `cu_seqlens` 每个 step 都变**，必须每 step 重建 varlen 元信息。别把它写成“每 layer 建一次”。
3. **数值累积**。同一个 $W$ 被反复施加 $N$ 次，bf16 误差在 loop 维上**复利累积**，比 dense 深网络更敏感（dense 每层权重不同，误差不会同向累积）。工程措施：
   - residual stream / 关键 norm 用 fp32 累加（或每 loop 做 residual rescale）；
   - **量化校准必须用“最终 loop”的激活分布**，用第 1 个 loop 校准会在深层崩掉；
   - 训练时打开 `torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False` 之类的保守开关做 A/B，确认不是 numerics 而不是模型问题。
4. **训练时的 stochastic loop count**（Huginn 式：每个样本每个 step 随机 $N\in[1,N_{\max}]$）会彻底打碎静态 shape → 必须走 dynamic shape 或分桶图，且 **varlen FA 的 backward 对 shape 抖动非常敏感**，注意 recompile 爆炸。

---

## 6. Kernel fusion：loop 给了两个别的架构没有的机会

### 6.1 把 loop 维折进 GEMM 的 $M$ 维（收益确定、实现简单）

同一个 $W$ 作用在 $N$ 个不同的 $H^{(i)}$ 上。在 **ragged / 多请求**场景下，把所有“当前 step 的活跃 token”拼成 $(M,d)$ 做一次 GEMM，已经把这一点吃到了。训练侧同理：如果做 truncated BPTT 且前半段 `no_grad`，可以把 $k$ 个 loop 的 token 一起打包。

### 6.2 Weight-stationary / “while-loop 内核”（真正的大机会）

$$
\text{算力强度} \propto N\times \frac{\text{FLOPs}}{\text{权重字节}}
$$

loop 把算术强度**乘了 $N$**。所以模型从 memory-bound 被推向 compute-bound，而权重 HBM 流量可以摊薄 $N$ 倍。落地形态有三种，按激进程度排序：

| 方案 | 做法 | 可行性 |
|---|---|---|
| L2 pinning | `cudaAccessPolicyWindow` 把 block 权重钉在 L2，$N$ 次复用 | 立刻可做，几行代码 |
| Persistent kernel | 一层一个 kernel，权重留在 SMEM，内部跑完 $N$ 个 loop 的一段 | 需要手写 Triton/CUDA，收益大 |
| 整块驻留 | block 权重全塞 SMEM/DSMEM（只对很小 block + TP 可行） | 研究性质 |

同时必须融进 loop body 的零碎 op（否则 $N$ 次 launch 开销会吃掉收益）：**`Inject(x)` 残差相加、per-loop RMSNorm、exit gate 的 sigmoid+比较、iteration embedding 查表**。这些东西每个 loop 都要做一次，$N=32$ 就是 32 次小 kernel launch。

### 6.3 两个反面

- **不要盲目 unroll**。`torch.compile` 看到 `for i in range(N)` 会真的展开成 $N\cdot L_b$ 层的巨图：编译时间、寄存器压力、codegen 质量全崩。用真循环 + 分桶 CUDA graph。
- **不要把 attention 和 MLP 跨 loop 融合**。loop 之间有非线性 + 全序列 attention，没有融合空间；能融的只有“同一 loop 内”和“残差/归一化/注入”这些点。

---

## 7. 并行：结论和 dense 直觉几乎相反

### 7.1 TP：应该**减小**，而不是增大

参数只有 1 份，TP 的目的是切参数，现在没参数可切。反而：

- 每 layer 的 GEMM 变小 → all-reduce 延迟（>10μs）相对于计算占比**变差**，
- 每卡 activation 预算变大 → 更需要显存而不是切片，
- 合理的配置是 **TP↓ / DP↑ / CP↑**。TP 只需开到“单卡放得下 block + 一个 microbatch 的激活”就够。

### 7.2 ZeRO-3 / FSDP 有陷阱（必须显式改）

权重共享意味着 block 会被**访问 $N$ 次**。默认 FSDP 行为是每次 `forward` 都 all-gather：

$$
\text{通信量} \propto N \times \text{block size}
$$

正确做法：**在 loop 外 unshard 一次，循环结束后再 reshard**，即 `reshard_after_forward=False` + 手动控制，让整份 block 在 $N$ 个 loop 期间常驻。因为 block 很小，这个常驻成本可以忽略，但通信省了 $N$ 倍。这是 looped model 上最容易漏掉的一个 $\times N$ 的坑。

### 7.3 DP：梯度同步无法与反传重叠（但可以拆开）

dense 模型里 DDP 的 bucket all-reduce 能和 backward 重叠。loop 模型里，某个权重的梯度要等**最后一个 loop 反传完**才完整 → 所有 DP 通信**聚在尾部**。

解法：把每个权重的梯度按 loop 拆成**部分和**，第 $i$ 个 loop 反传完就发起该部分和的 reduce，与第 $i-1$ 个 loop 的反传重叠。

```python
# 分 loop 的流水线式梯度归约
for i in reversed(range(N)):
    loss_i.backward(retain_graph=(i>0))
    for p in block.parameters():
        p.grad_partial = p.grad - p.grad_prev   # 本 loop 的贡献
    reduce_async(p.grad_partial)                # 与下一个 loop 反传重叠
```

另外 **DP 负载不均**：不同 rank 的样本 loop 数不同 → straggler。要么按预测 loop 数排序分桶，要么在 loop 粒度做 work-stealing（把“样本 $\times$ loop 段”当工作单元）。

### 7.4 PP：把 loop 当“虚拟层”用

两种方案：

- **复制 block 到各 stage，loop 迭代 = 虚拟 pipeline stage**：rank $r$ 永远处理第 $r$ 个 loop，$H$ 像 systolic ring 一样传下去。优点是 bubble 不恶化（链更长、stage 更多，1F1B 下 bubble 比例反而降低）；缺点是 $N$ 份权重副本（但这仍然只是 dense 的 $1/L_b$），以及 $N$ 跳的延迟。
- **只做 block 内切分**：把 $L_b$ 层切到各 stage。此时每 stage 每 loop 都要等上游，**PP 完全无法掩盖 TP 通信**，性能最差。

结论：**looped model 的 PP 应该沿 loop 维切，而不是沿 block 内层维切**。这也是为什么 looped model 适合“大量小 GPU”而不是“少量大 GPU”。

### 7.5 EP（block 是 MoE 时）

- routing 每 loop 重算，all-to-all 次数 $\times N$ → EP 通信变成绝对瓶颈；
- 需要 per-loop 的 load-balance aux loss（$N$ 个）；
- 强烈建议 block 用 **shared expert + 少量 routed expert**，且 shared expert 的权重能常驻。

---

<details>
<summary><b>8. 数值、优化器与其他训练侧细节（点开）</b></summary>

- **LR / clip 与 $N$ 耦合**：有效深度是 $L_b N$，梯度范数 $\sim \sqrt{N}$ 增长，LR 和 clip 阈值应该做 $N$ 的显式缩放，并且**分 loop 记 grad-norm**，否则调参完全是在猜。
- **loss 归一化**：deep supervision / exit gate 下，loss 必须按 exit depth 重加权（Ouro 用 entropy regularization，Universal Transformer 用 ponder cost + ACT remainder trick）。这些都要进 infra，不能散在模型代码里。
- **optimizer state 极小**：可以无脑全 fp32 master weight、甚至可以上更高精度/二阶信息，成本可忽略。这是 loop 的隐藏福利。
- **冷启动 / 弹性**：checkpoint 是 dense 的 $1/N$，DP 副本秒级广播，故障恢复极快。
- **确定性**：$N$ 次 atomics 放大非确定性；配合 loop 粒度的 recompute，要求重算 bitwise 一致才能复现，注意 FA backward 的 deterministic 开关。
- **iteration embedding / per-loop LoRA**：如果给每个 loop 加一个小 adapter 破坏权重共享，注意 checkpoint 形状变成块对角线，加载逻辑要改。
- **curriculum**：训练时逐步加大 $N$，会让 shape 每 step 变 → 分桶 + 预编译，别指望 live recompile 能跟上。
</details>

<details>
<summary><b>9. 量化在 loop 模型上的特殊性（点开）</b></summary>

- 权重只加载一次、用 $N$ 次 → **weight-only 量化（AWQ/GPTQ 类）的收益被 $N$ 倍放大**（HBM 流量是瓶颈时），值得优先做。
- 但**误差在 loop 维累积**，且是同一组权重反复放大的同向误差 → 比 dense 敏感得多。必须做 **loop-aware 校准**：用第 $N$ 个 loop 的激活统计量校准，而不是第 1 个。
- 建议 block 内关键路径（residual、norm、attention 的 $V$）保留高精度，MLP 权重激进量化。
</details>

---

## 10. 优先级：如果只做三件事

1. **重写 KV/cache 层**——把 `physical_layer` 扩成 $N\cdot L_b$ 的虚拟深度，并实现 **loop 边界的抢占/续跑**。这两件事决定了 looped model 在 serving 里到底能不能用。
2. **FSDP/ZeRO-3 的 “unshard 一次、循环内常驻”**，以及 **PP 沿 loop 维切**。这是最容易漏掉的 $\times N$ 性能坑，改起来却很小。
3. **iteration-stepped continuous batching + 分桶 CUDA graph**（处理 exit gate 的变长循环）。没有这个，自适应深度的理论收益在吞吐上会全部还回去。

> 最后一句提醒：**很多 loop transformer 的 infra 复杂度，本质是在给“loop 内 attention 到全序列”这个设计选择擦屁股**。如果能在架构阶段就把它改成“loop 内只对 scratchpad 自注意力、长序列走 frozen cross-attention”，上面 §2 和 §3 的一大半问题会直接消失——这是 infra 团队最值得早期介入的一次 trade-off 讨论。

需要的话我可以就其中某一条（比如 vLLM/SGLang 里改造 cache manager 的具体接口，或者 FSDP 那段的 hook 写法）展开给具体代码。
