# kvmem与Strata的关系解析

## 🧑‍💻 User

github 上有个叫 kvmem 的推理框架跟 strata 什么关系？

---
## 😀 默认助手 (7)

## 结论：它们是**三层下游关系**，并非同一个项目，也不是彼此竞争的关系

我查了 GitHub API 和各仓库 README（当前数据：2026-12-06 前后），实际结构如下：

```
Niko1221/Strata        ← 原始推理引擎（MIT，~53k ★，C++）
      └── simplexai-labs/PolyStrata   ← Strata 的分支 + 自研第二引擎（MIT，~2.1k ★）
                └── kvmem/kvmem     ← KV 内存虚拟化外壳，打补丁接入（Apache-2.0，~1.5k ★）
```

kvmem 的 README 原文明确写道：它把 **PolyStrata、NInfer、Radiance、llama.cpp** 四个后端统一到“一个控制台 + 一个 OpenAI 兼容 API”上。也就是说，kvmem 自身不是新的推理引擎。

<details>
<summary><b>各层到底负责什么（点开看细节）</b></summary>

**1. `Niko1221/Strata`：真正的推理引擎**
- 定位：在消费级硬件（Intel/NVIDIA/AMD/Apple）上运行大型模型，一键安装。
- 由个人开发者 Niko1221 维护，MIT 许可。
- 仓库在 issue #310 中明确拒绝了 DeepSeek/GLM 这类其他 MoE 架构（`"kernels 和 pack 格式是围绕这个模型构建的"`），这直接导致了下一层仓库的出现。

**2. `simplexai-labs/PolyStrata`：VecSzn 做的分支**
- 保留了 Strata 的 git 历史，并持续合并 Strata 的 release；**Strata 原引擎原样包含在内**（运行 Qwen3.8-Flash-Next、Hy4-Flash）。
- 另写了第二个引擎 `strata-poly`，为十三个其他架构（Qwen3.6/Qwen4、Gemma 4、GLM 5.3、DeepSeek V4、Inkling 2 Mini……）提供支持，复用了 Strata 的量化 matvec kernel、GGUF reader、draft policy 以及 llama.cpp MMQ kernel。
- 社区 FAQ 里专门回答了“为什么不贡献回 Strata”。

**3. `kvmem/kvmem`：KV 缓存层面的“操作系统”**
- 做的事是把**完整的 KV 历史留在系统 RAM / SSD**，GPU 只持有有界工作集，按块（block/page）召回，从而能在 6–16 GB 显卡上跑 256K～百万 token 上下文。
- 因为要改动引擎内部的 KV 分配、attention 采样和 checkpoint 边界，所以它**不是插件**，而是：固定 `PolyStrata v0.2.20-poly.10`（commit `df2c3ff3…`），再在 `backends/versions.json` 里按顺序打 7 个补丁（`block-tokens`、`elastic-mtp`、`gemma4-kvmem`……），加入原生 KVMem adapter。

</details>

### “strata”这个名字反复出现的原因

kvmem 的产物和环境变量还全部沿用 Strata 的血统命名，这就是容易看混的原因：

| 在 kvmem 里看到的 | 实际是什么 |
|---|---|
| `strata-poly.exe` | PolyStrata 的 worker 二进制 |
| `strata-vision.exe` / `strata-vision-hip.exe` | 视觉编码器 |
| `strata-device --list-devices` | 设备枚举工具 |
| `STRATA_FATTN=1` / `STRATA_FDEC=1` | 从上游继承的 flash-attention / tensor-core decode 开关 |
| `STRATA_GDN_MMA` | 上游可选的 CUDA GDN prefill 路径 |

### 一句话总结

> **kvmem 没有直接 fork Strata**。它固定并修补 PolyStrata，而 PolyStrata 才是 Strata 的分支，也是 Strata 引擎的打包者。三者的技术关注点相互独立却强耦合：Strata/PolyStrata 负责“模型怎么算”以及由显存、CPU、SSD 共同承载 expert，kvmem 负责“KV 缓存怎么存和召回”。所以 kvmem 必须通过 patch 修改引擎，而不能通过 hook 接入。

<details>
<summary><b>两个需要提醒的点</b></summary>

1. **组织上没有关系**：`kvmem` 是独立 org，PolyStrata 属 `simplexai-labs`，Strata 是个人账号 `Niko1221`。只有代码谱系和 fork/补丁关系，没有联合发布或公司关系。
2. **“Strata”是重名高发词**：GitHub 上还有 `RustingStudio/RustingStrata`、`johnsonhk88/strata-llm-inference-engine` 等无关仓库。如果你记忆中的 “strata” 是别的项目（比如某个 KV-cache 论文代码或公司内部框架），告诉我全名或链接，我再对一次。

</details>

---
## 🧑‍💻 User

那么 kvmem 有哪些独有特色，在原版后端上实现不了的

---
## 😀 默认助手 (7)

## 判据一句话

> **凡是“让模型能跑起来”的能力，都是上游的；凡是“把模型想不起来的 KV 按语义重新捞回来”的能力，都是 kvmem 的。**
> 上游只能做**连续性**复用（前缀 LCP、sink+window、全量驻留），kvmem 做的是**非连续性、条件化**的块级召回。

---

## 一、上游架构上就缺的四件事

这四项并非靠增加一个 flag 就能实现；它们都要求改写引擎内部状态机。

### 1. Query 条件化块召回（核心）

对当前用户 query 的每个 token、每个 full-attention 层的每个 head，与历史块的 **Mean-K 页** 做缩放点积，再在可选页域上做 page-softmax；平均 layer/head 后得到每个块的分数，取 top-B 换入显存。

关键实现细节，也是上游做不到的原因：

- Mean-K 在**第一次写入时以 pre-RoPE、F32 捕获**。因为分数与位置解耦，块才能被搬到任意紧凑物理槽位、而 K 仍保留原始逻辑 RoPE 位置。上游把 KV 当作要整块连续重算的数据，没有安装这个位置无关的统计面。
- 分母掩码和图的传输掩码分为**两套独立掩码**；强制块（媒体组）不因被选中而改变 softmax 分母。
- query span 默认只取最后 512 token（`--kvmem-query-max-tokens`），因为再长也无法带来收益，只会带来计算成本。

> 上游对应物只有 recency（谁新留谁）、`--basinkv`（开头 sink + 最近 window，拓扑写死）或全量驻留。**这些都无法做到“跳到文档第 3 页、中间 200 页不要”。**

### 2. 注意力图召回（Graph recall）

记录“历史块 A 的采样 query token 曾 attend 到块 B 的 K”这条 **有向边**；检索时在初步得分上做**一跳传播**：

- 默认 `alpha = 0.2`，单边最多 0.05 传给相邻块、0.1 传给该源最强的 4 个历史去向；
- 跨消息的局部边系数 0.25，消息边界来自结构化 request/template 元数据（**用户消息里的文字不能伪造可信边界**）；
- 只传播一跳，不做二跳，不替换已过滤的 top-4 去向；
- 负分先截断再传播：$p = \max(s,0)$，$r = \min(s,0) + G_\alpha(p)$，因此负证据不会作为负质量扩散，但排序不被全局钳位抹平。

这要求引擎**在原生 attention 里采样并持久化 page mass**。上游不记录历史 attention 反馈，这部分数据也不存在。

### 3. LRFU 跨查询相关性记忆

块的分数不只取决于当前 query，还会跨轮累积并衰减：

$$
H_t(b) = \lambda H_{t-1}(b) + \min(r,0) + \mathrm{hit}(r)\cdot\max(r,0)
$$

$\lambda$ 默认 0.5，`hit` 阈值取升序分数的 $1-\text{top\_frac}$ 分位（默认 0.9）。因此，上一轮查过、这一轮没查的块不会被立刻丢掉。

上游 eviction 只有**时间维度**（LRU/recency）；kvmem 增加的是**相关性维度**，并且负证据在每个页上都会被保留，不受 hit 门控限制。

### 4. 有界重放（bounded replay）

召回冷块后不能直接继续 decode，因为 attention 的因果状态是断的。kvmem 的做法是：

- 先恢复到该 query **紧前面**的精确 checkpoint（含 Mean-K 精确边界、图、可恢复历史域）；
- 再从真实恢复点起重放整个因果后缀，默认上限 `--kvmem-query-replay-max-tokens 2048`；
- 重放期间**禁止 Pressure**（不允许淘汰），且“输出长度不算重放预算”。

上游 API 中不存在“部分历史重放”这个概念；它要么全 prefill，要么整前缀复用。

<details>
<summary><b>为什么这四件必须改引擎，而不能做成插件</b></summary>

三个硬前提都在引擎内部：

1. **块边界 checkpoint**：不止 K/V，还要 GDN/PLE 递归状态、QSA 稀疏索引池、MTP draft cache、滑动窗口环和卷积状态一起快照。poly 集成里 `qwen4-gdn-ple-f32-v1`、`idx_raw_ring` 逐 checkpoint 存取就是干这个。
2. **pre-RoPE Mean-K 统计**：必须在第一次写入时从引擎内部抓，事后再算要先反量化、反 RoPE，成本不可接受。
3. **按原始位置做物理 memcpy 恢复**：`write_block_to_gpu` 把 packed K/V 直接放回原 `pos`，**不反量化、不重新 RoPE**。这要求引擎暴露“原始位置 ↔ 紧凑地址 ↔ 物理槽”三套坐标。

所以 kvmem 只能 pin 上游 commit、打有序补丁（当前 `backends/versions.json` 里 7 层），并且每接入一个新后端都要走六步适配：描述原生 KV 布局 → 建 `HostKvStorage` → 租约/封存 → 在引擎安全边界插 prepare/wait/publish → 移动历史所有权 → 先 RAM 对照再测强制 SSD。

</details>

---

## 二、上游有“近亲”，但不是同一件事

这点最容易误解，必须分清：

| 需求 | 上游原生 | 本质差别 |
|---|---|---|
| 复用历史 KV | llama.cpp prompt cache、`--cache-reuse`、PolyStrata prefix anchor | 只能复用**连续前缀**（token LCP）。中间缺一页就全废 |
| 长历史不占显存 | PolyStrata `--kv-resident` | 整段历史放在 host 中，**纯按需或 recency 换入**，没有相关性打分 |
| 省显存的稀疏 attention | `--basinkv`（sink + window） | 拓扑固定为“开头 + 最近”，不能根据 query 内容变化 |
| 省 prefill 时间 | 各家的 checkpoint 或 anchor | 前提是历史连续；kvmem 允许**重新拼接** |

而且 kvmem 的 `--kvmem-budget` 会在启动时**直接拒绝** `--basinkv` / `--kv-resident` / `--kv q4_0` 这类组合，这本身就说明：kvmem 和它们是同一个位置上的**互斥替代方案**，不是叠加关系。

---

## 三、“不算算法创新、但上游拿不到”的工程能力

<details>
<summary><b>展开：这些能力在上游没有对应实现</b></summary>

- **跨引擎统一账户**：`H`（RAM 配额）、`D`（SSD 配额）、`B`（工作集）、`R`（追加预留）在 llama.cpp / NInfer / PolyStrata / Radiance 上语义一致。原生 K/V、量化 scale、MTP KV 全都能落到 SSD，**only Mean-K 必须留在 RAM**。上游各有各的 host cache，格式和配额互不通。
- **单卡上的多会话 / 多 lane 时间复用**：`--kvmem-conversations N` 保有多份 host store，`--parallel P` 开 P 条独立 target context 共享不可变权重；切换时把旧 lane 的 bundle 整体 drain 到 host 再 restage 新的。上游没有“对话级复用”这个概念，只有请求级串行。
- **Gen Reserve 环形回收**：`gen_reserve` 从“输出硬上限”变成“本轮输出还能被看见多少”。满了就**只淘汰一个完整的历史生成块**（`orig_pos_start ≥ gen_start_pos`），永不淘汰 in-progress 块和 pinned 的召回块。这两点共同消除了 v1 的 `no free GPU slot` 崩溃。
- **WDDM 专属保护机制**：避免 Windows 上慢速 RAM spill、ADLX/CUDA 遥测、prefill ETA、recall 命中率实时监控。
- **`truncate_middle` 强制拒绝**：因为中间截断会破坏历史与 query 边界；这一点上游是可选项，kvmem 直接将其错误化。

</details>

---

## 四、需要讲清的边界（避免被宣传误导）

- **它不是第二个引擎**：跑不了上游没实现的架构；模型支持面 = 上游支持面的交集。
- **SSD 层不是持久化**：文件是 process-local，最后一个 owner 释放就删，**不支持重启恢复、不支持跨进程共享**。
- **没有多卡**：PolyStrata 集成里 multi-GPU 明确不支持，Radiance/NInfer 的多卡是各自原生能力。
- **不动 Flash Attention、不重新量化、不做跨后端 KV 格式转换**。
- **不是无损**：文档自留有失败案例——22K token 检索在 512-token resident budget 下漏掉冷记录；B=1024 时第二次提问答错。这是小预算的真实质量下限。
- **本轮自己的输出可能看不见**：即使有环形回收，32K thinking 也只 attend 到自己最后 12K/16K。

---

## 五、一句话收束

**上游解决“模型放得下吗”，kvmem 解决“模型还记得吗”。**
前者是 kernel + expert 调度问题，后者是**带 checkpoint 和位置无关统计面的 KV 分页系统**问题；后者必须在引擎里长出来，所以 kvmem 只能是补丁层的 `kvmem/` 核心 + 每后端一个 adapter，而**那些算法本身来自作者另一条 vLLM 实现**（`docs/graph-recall.md` 明确指向 `kvmem-vllm@8560331` 的 C 配置）。
