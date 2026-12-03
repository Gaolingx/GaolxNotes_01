# llama.cpp多卡切分正则详解

## 🧑‍💻 User

llama.cpp的多卡切分自定义怎么做，正则表达式怎么写
比如0-15层的ffn up/gate/down在cuda0这种表达

---
## 😀 默认助手 (7)

## 结论先说

llama.cpp 的多卡自定义切分，靠的是 `-ot` / `--override-tensor` 这个参数：**`<tensor 名 正则>=<buffer 类型>`，逗号分隔多条规则**。

实现层的关键事实可以直接从源码确认：

| 事实 | 依据 |
|---|---|
| 匹配用 `std::regex_search`（子串搜索，**不是**全串匹配） | `src/llama-model-loader.cpp` |
| 正则是 `std::regex` 的 ECMAScript 语法（无 `(?<=)` 后行断言） | 同上 |
| **顺序敏感：第一条命中的规则生效**（匹配后 `break`） | 同上 |
| 整个值按 `,` 切分 → **正则里不能有逗号** | `common/arg.cpp: parse_tensor_buffer_overrides()` |
| buffer 名必须是 ggml 设备 buffer 名（`CUDA0`/`CUDA1`/`CPU`…），写错会打印全部可用值 | 同上 |
| 只改变**权重**落在哪块内存，KV cache / 计算图仍由 `-ts`、`-sm`、`-ngl` 决定 | 同上 |

所以你举的例子，正确写法是：

```bash
llama-cli -m model.gguf -ngl 99 \
  -ot 'blk\.([0-9]|1[0-5])\.ffn_(up|gate|down)\.weight=CUDA0'
```

- `([0-9]|1[0-5])` = 0~15 层
- `ffn_(up|gate|down)` 覆盖三个 dense FFN 权重
- 因为是 `regex_search`，**前后不需要 `.*`**（老文档里 `blk\.(3|4)\.ffn_up.*` 的写法也能用，只是多此一举）

---

## 正则怎么写

### 1. 层号范围（关键：不能用 `{m,n}`）

`-ot` 的值按逗号切分，所以 `{0,15}` 这种带逗号的数量词会被截断报 `invalid value`。用**字符类+分支**表达范围：

| 范围 | 正则 |
|---|---|
| 0–15 | `([0-9]\|1[0-5])` |
| 16–31 | `(1[6-9]\|2[0-9]\|3[01])` |
| 0–31 | `([0-9]\|[12][0-9]\|3[01])` |
| 单层 | `7` |
| 不连续 | `(3\|7\|11\|15)` |
| 32 层以后全部 | `(3[2-9]\|[4-9][0-9])` |

`{n}`（无逗号）是合法的，但意义不大。

### 2. tensor 名字表（`blk.%d.` 前缀是固定的）

| 名字 | 说明 |
|---|---|
| `blk.N.attn_q / attn_k / attn_v / attn_output` | attention 投影 |
| `blk.N.attn_qkv` | QKV 合并版（部分模型） |
| `blk.N.attn_norm / ffn_norm` | RMSNorm |
| `blk.N.ffn_gate / ffn_up / ffn_down` | **dense FFN（你问的这三个）** |
| `blk.N.ffn_gate_inp` | MoE 路由（dense 小矩阵，建议留 GPU） |
| `blk.N.ffn_gate_exps / ffn_up_exps / ffn_down_exps` | MoE 专家权重 |
| `blk.N.ffn_gate_up_exps` | gate/up 合并的 MoE 版 |
| `blk.N.ffn_*_chexps` | 部分模型的 channel-wise 专家权重 |
| `blk.N.ffn_*_shexp` | 共享专家 |
| `token_embd.weight` / `output.weight` / `output_norm.weight` | 无 `blk.` 前缀 |

真实名字用下面任一方式看：`python gguf-py/gguf/scripts/gguf_dump.py model.gguf`，或启动时加 `-v` 看 `tensor xxx buffer type overridden to ...`。

### 3. buffer 类型名从哪来

```bash
./build/bin/llama-cli --list-devices
# Device 0: CUDA0 (NVIDIA GeForce RTX 4090, 24000 MiB)
# Device 1: CUDA1 (...)
```

注意 CUDA 的编号顺序**未必等于 `nvidia-smi` 的顺序**（ggml 会自己排序），所以务必以 `--list-devices` 为准。写错名字时程序会直接把可用列表打印出来。

---

## 常见坑（踩过的人最多）

<details>
<summary><b>展开：6 个高频翻车点</b></summary>

1. **正则里的 `.` 必须转义** → `blk\.0\.ffn_up\.weight`。不转义的话 `blk.0` 也能"意外"匹配，但 `blkX0` 之类也会中招。
2. **不能有逗号**（`{0,15}`、`[,]`、`a{1,3}` 全废）。
3. **不能有 `=`**：解析时取第一个 `=` 作为分隔符。
4. **`-ot` 只搬权重**。第 N 层 KV cache 和这个层的计算图位置仍按 `-ts`/`-sm layer` 的层区间走；如果 `-ot` 把 0–15 的 FFN 全塞进 CUDA0，而 `-ts` 让 0–15 层"属于"CUDA1，那每 token 都会跨卡拷贝，反而更慢。**`-ot` 的分组要跟 `-ts` 一致**。
5. **`-ngl` 别忘**：新版里 override 在 `ngl` 判定之前生效（能被 override 到 GPU 的 tensor 即使层没被 `-ngl` 覆盖也可能上 GPU），但为了行为可预期，建议统一 `-ngl all`（或 `99`），只靠 `-ot` 往下调。
6. **override 到 `CPU` 时的 mmap 警告**：日志会提示 `tensor overrides to CPU are used with mmap enabled`，想快就加 `--load-mode none`（老版本叫 `--no-mmap`）。另外 `-ot` 最多 4096 条（`llama_max_tensor_buft_overrides()`）。

</details>

---

## 实用模板

### A. 你要的：0–15 层 FFN → CUDA0，16–31 层 FFN → CUDA1

```bash
llama-cli -m model.gguf -ngl all -ts 1,1 -sm layer \
  -ot 'blk\.([0-9]|1[0-5])\.ffn_(up|gate|down)\.weight=CUDA0' \
  -ot 'blk\.(1[6-9]|2[0-9]|3[01])\.ffn_(up|gate|down)\.weight=CUDA1'
```

（超过 32 层时把第二条改成 `blk\.(1[6-9]|[2-9][0-9])\.`，或者干脆只写一条 CUDA1 的兜底规则。）

### B. 0–15 层**整层**（attn+norm+ffn）都放 CUDA0

```bash
-ot 'blk\.([0-9]|1[0-5])\.=CUDA0'
```
`blk.N.` 是名字前缀，`regex_search` 下这一条就能覆盖该层所有 tensor。但注意 embedding/output 层不在其中，需要单独写。

### C. 用循环生成规则（彻底绕开正则范围问题，最不容易出错）

```bash
OT=""
for i in $(seq 0 15); do
  OT="$OT,blk\\.$i\\.ffn_(up|gate|down)\\.weight=CUDA0"
done
llama-cli -m model.gguf -ngl all -ot "${OT#,}"
```

### D. 大 MoE 模型：注意力在 GPU、专家在 CPU（等价于 `-cmoe`）

```bash
# 全部专家下 CPU
-ot '\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU'      # 等价 -cmoe
# 或前 20 层的专家下 CPU
-ncmoe 20
# 补充：把 dense 的 ffn 也拆出去就再加一条 -ot '\.ffn_(up|down|gate)\.=CUDA0'
```

### E. 小卡+大卡非对称：把 FFN 全扔大卡，attention 留小卡

```bash
-ts 1,3 -sm layer \
-ot '\.ffn_(up|gate|down)\.weight=CUDA1'
```

### F. 首尾层固定（避免 embedding/output 抢显存）

```bash
-ot 'token_embd\.weight=CUDA0' \
-ot 'output\.weight=CUDA0' \
-ot 'output_norm\.weight=CUDA0'
```

---

## 怎么验证生效了

```bash
# 1. 看 override 命中详情（DEBUG 级日志）
./build/bin/llama-cli -m model.gguf -ngl all -ot '...' -v 2>&1 | grep -i overrid

# 2. 看每块设备的 buffer 占用
#    正常情况下会打印类似：
#    load_tensors:      CUDA0 model buffer size =  8123.45 MiB
#    load_tensors:      CUDA1 model buffer size = 15320.11 MiB
```

---

## 版本差异提醒

- `-ot` / `--override-tensor` 从 2024 年的 PR #6035 起提供；如果你用的是很老的构建，参数名可能只有 `--override-tensor`，且 buffer 名写法不同。
- `-cmoe` / `-ncmoe` / `--override-tensor-draft`（`-otd`）是较新版本才有的（`-otd` 用于投机解码的 draft 模型）。
- 新版默认 `-ngl auto` + `--fit on` 会自动调整；用 `-ot` 做精细布局时建议显式给 `-ngl`、`-ts`，把自动决策关掉，行为才可复现。
- 多卡 tensor 并行模式（`-sm tensor`）是另一套实验特性，`-ot` 与它叠加时的表现不保证，目前推荐 `-sm layer` + `-ot`。

参考文件：`docs/multi-gpu.md`、`common/arg.cpp`（`parse_tensor_buffer_overrides`）、`common/common.h`（`LLM_FFN_EXPS_REGEX`）、`src/llama-model-loader.cpp`（`buft_for_tensor`）

---
## 🧑‍💻 User

针对nvidia h200*8这种pod为什么需要手动指定-ot、-ngl、-ts？

---
## 😀 默认助手 (7)

## TL;DR

**在干净、独占、版本够新的 8×H200 pod 上，这三个参数你通常一个都不用写。** 新版 llama.cpp 的默认链路是：

```
-ngl auto  →  -ts 省略时按各卡 free VRAM 比例自动分  →  --fit on 按剩余显存自动定 ctx/batch
```

你之所以"必须手写"，不是因为 H200×8 特殊，而是因为**这套自动化的三个前提在 pod 里经常被破坏**：

| 自动化依赖的前提 | pod 里常见的破坏方式 |
|---|---|
| ① 每块卡的 free VRAM 大致相等且稳定 | 同节点其他容器残留占用、time-slicing/MPS、ECC 差异、`--fit` 启动瞬间的波动 |
| ② 所有 GPU 在同一条对称高速互连上 | 8 卡跨 NUMA / 跨 PCIe switch（非 NVSwitch 机型）、PXB/PIX/NODE 混合拓扑 |
| ③ 模型一次就能全部装下，不需要"部分卸载" | 671B BF16、1M 上下文、多并发 slot（`-np`）把 KV 撑爆 |

---

## 逐个说：什么时候才真的必须手动

### `-ngl`：主要是"版本/幂等"问题，不是显存问题

<details>
<summary><b>展开：为什么大显存也要写 -ngl</b></summary>

1. **默认值随版本变化**。新版 `-ngl` 默认 `auto`；老镜像/老 tag 默认是 `0`（纯 CPU）或者需要显式写。容器里换了镜像行为就变了，生产上不能赌。
2. **`--fit` 和 `-sm tensor` 互斥**。文档明确写 *"`--fit` … Not supported with `tensor`"*。一旦你为了发挥 NVSwitch 而开 `-sm tensor`，自动适配就下线了，`-ngl`、`-c`、`-ts` 全部变成"你自己负责"。这是 8×H200 上**最真实**的手写理由。
3. **`auto` 会为了塞下超大 ctx 而主动少放层**。你给 `-c 262144`，auto 可能悄悄留几层在 CPU，速度掉一档还不明显。写死 `-ngl all` + 显式 `-c` 才可复现。
4. `-ot` 把权重 override 到 GPU **不等于**给这块卡预留了 compute buffer；两者是分开分配的。

</details>

### `-ts`：因为"最后一卡"和"free memory 比例"都不是你以为的那样

<details>
<summary><b>展开：8 张一模一样的卡为什么还会分不匀</b></summary>

- **默认是按 free VRAM 比例**，不是按卡数平均。pod 里 free 值受其它进程影响 → 每次重启 `-ts` 效果都不一样 → 漂移、偶发 OOM。
- **层粒度是 1 层，不能更细**。80 层 / 8 卡 = 10 层/卡看着很整齐，但首尾层带 `token_embd` / `output`(vocab 投影，动辄 1–2 GB)，MoE 层和 dense 层大小也不同 → 按层均分照样能出现"某卡 OOM、其余卡剩 30 GB"。这时要么用 `-ts` 重排比例，要么用 `-ot` 做亚层微调。
- **`layer` 模式下 KV cache 跟着层走**：第 l 层的 KV 落在持有第 l 层的卡上。你把 `-np 8` 并发、`-c 64k`，KV 会集中压在某几张卡上，`-ts` 是唯一能平移它的手段。
- `-ts` 的顺序**跟着 `--device` 的顺序**，而 `--device` 顺序在 K8s 里由 NVIDIA device plugin 分配决定，和你 `nvidia-smi` 看到的序号经常不一致。

</details>

### `-ot`：唯一能做到"亚层粒度"和"混合同构"的工具

<details>
<summary><b>展开：什么情况下非 -ot 不可</b></summary>

1. **模型真的装不下**。8×H200 = 1128 GB，DeepSeek-R1 671B 的 Q8_0 ≈ 700 GB 能装；BF16 ≈ 1.3 TB 装不下 → 只能把专家权重下 CPU：
   ```bash
   -ot '\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU'   # 等价 -cmoe
   -ncmoe 24                                          # 或只下前 24 层专家
   ```
2. **KV/并发把显存吃满，但你还想保住 attention 的速度**。`-ts` 只能整层搬，`-ot` 可以只搬 `ffn_down` 之类的"重矩阵"。
3. **精确钉住 `token_embd` / `output`**：这两个不在 `blk.N.` 命名空间里，`-ts` 完全管不到，只能用 `-ot`。
4. **pod 里 `CUDA0` 未必是你以为的那张卡**。想做"某张卡只放专家/只放某几层"，必须先用 `--list-devices` 确认映射，再写 `-ot`。

</details>

---

## H200×8 这个配置本身带来的两个额外变量

**① 互连决定了你该用哪种并行，而 `-ot` 不能替代并行**

- `-sm layer`（默认）= 流水线并行：**batch=1 时几乎不加速**，8 卡只买到"装得下"，买不到"更快"。
- 想真正吃到 8 卡算力：`-sm tensor`（+ `-fa on`、`-ctk/-ctv f16|bf16`、NCCL、可选 `GGML_CUDA_P2P=1`）。
- `-sm tensor` 会**关掉 `--fit`**，于是 `-ngl` / `-ts` / `-c` 全要手写 —— 这就是"H200×8 pod 为什么要手动指定"最直接的答案。
- `-sm tensor` 对很多 MoE 架构尚未实现，会直接报 *"LLAMA_SPLIT_MODE_TENSOR not implemented for architecture"*，那就只能回 `layer` + `-ot` 混部。

**② pod 的内存上限会让"下 CPU"变成 OOMKill**

`-ot ...=CPU` 要求宿主内存装得下这部分权重：

- 用 mmap 时靠 page cache，cgroup 里是可回收的，相对安全；
- 加 `--load-mode none`（老版 `--no-mmap`，CPU override 时官方就建议开）后变成匿名内存，**直接撞 K8s `resources.limits.memory` → OOMKilled**。
- 所以 pod 里下 CPU 之前先算：`专家字节数 + KV(若也在 CPU) < limit - 余量`，必要时调 `--mlock` 关闭。

---

## 实操：先默认，再按症状加参数

```bash
# 第 0 步：确认三件事（pod 里必做）
nvidia-smi topo -m                      # 有没有 NVSwitch / 是否跨 NUMA
./build/bin/llama-cli --list-devices    # CUDA0..7 到底对应哪张物理卡
echo $CUDA_VISIBLE_DEVICES              # 是 UUID 还是序号？顺序可信吗

# 第 1 步：什么都不写（新版本够新的话往往就是最优解）
llama-server -m model.gguf -c 32768 -fa on

# 第 2 步：要确定性 → 显式化
llama-server -m model.gguf -ngl all -ts 1,1,1,1,1,1,1,1 -c 32768 -fa on

# 第 3 步：某卡 OOM / 想真正并行 / 模型装不下 → 才上 -ot、-sm tensor
```

排查顺序也有讲究：

| 症状 | 先调什么 |
|---|---|
| 启动 OOM，但各卡看起来还有余量 | `-ts`（按层重排比例），再看 `-c` / `-np` |
| 单卡 OOM 且差值很小（<5 GB） | `-ot` 把该卡上 1–2 个 `ffn_down` 挪走（亚层微调） |
| 生成速度只有单卡水平 | 这不是 `-ot` 能解决的 → `-sm tensor` 或换架构 |
| 想要可复现的显存占用 | `-ngl all` + 显式 `-ts` + 显式 `-c`，关掉 auto/fit |

---

## 三个反模式（从别处抄命令最容易中的）

1. **抄 `-ts 3,1`**：那是给"24 GB + 8 GB"这种非对称卡的。8 张 H200 用它会白白浪费三张卡。
2. **盲目 `-ot '.*=CUDA0'`**：等于把所有卡都关掉变单卡，还不会被警告。
3. **在 `-sm tensor` 下继续依赖 `--fit`**：它压根不生效，然后你会以为是 `-ot` 写错了。

---

**一句话总结**：8×H200 上这三者不是"性能调优旋钮"，而是**在自动化前提被破坏时的兜底开关**——pod 环境破坏了显存对称性（`-ts`）、版本/并行模式破坏了默认行为（`-ngl`）、模型规模破坏了"一次装下"（`-ot`）。干净的独占 pod + 新版本 llama.cpp，最正确的第一版命令就是**什么都不加**，跑完看日志再动。
