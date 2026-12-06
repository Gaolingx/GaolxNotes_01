# FlashAttention4在HF Transformers编译安装

## 🧑‍💻 User

flashattention4 on hf transformers编译安装怎么做

---
## 😀 默认助手 (7)

在开始之前，我会先查清 FlashAttention 4 当前的发布状态和安装方式，以免给你过期的步骤。

已经把 FlashAttention 4（FA4）目前的发布形态、打包方式和 transformers 侧的接入代码都查了一遍。先给结论：**FA4 是 CuTeDSL 实现，`pip install` 时不做本地 CUDA 编译；"编译"发生在首次运行时（JIT）。真正需要 `nvcc` 编译的是 FA2。**

---

## 0. 先搞清楚你要装的是哪一个

| | 包名 | import 路径 | 安装时是否编译 |
|---|---|---|---|
| FA2 | `flash-attn` | `from flash_attn import flash_attn_func` | **是**，`nvcc` 编译 CUDA 扩展（3–5 分钟起） |
| FA3 | `flash-attn-3`（`hopper/` 源码装） | `from flash_attn_interface import ...` | 是 |
| **FA4** | **`flash-attn-4`** | **`from flash_attn.cute import flash_attn_func`** | **否**，纯 Python + 运行时 JIT |

FA4 的 wheel 是 `py3-none-any`（跟我看到的 `4.0.0b41` 一致），依赖里写着 `nvidia-cutlass-dsl>=4.6.2`。所以网上那些 `pip install flash-attn --no-build-isolation`、`MAX_JOBS=4`、`ninja` 的教程**对 FA4 都不适用**。

## 1. 硬性前提（不满足会直接报错，先自查）

```bash
python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability())"
```

- **GPU：sm90+（H100/H200/H800、B200/B300/GB200）**。transformers 的兼容矩阵里 FA4 是 `cuda_min_major_version: 9`，A100/A800/4090（sm80/86）**会被拒绝**。
- **CUDA 12.8+**；Blackwell 建议 CUDA 13（驱动 R580 系列）。
- **Python 3.10 ~ 3.12**（`requires-python >=3.10`，classifier 只到 3.12）。
- **transformers 5.x**（4.x 时代只有 FA2/FA3，没有 `flash_attention_4` 这个后端）。用前先验证一下：
  ```python
  from transformers.utils import is_flash_attn_4_available
  print(is_flash_attn_4_available())
  ```
- 建议直接用 NGC PyTorch 容器（自带完整 CUDA Toolkit），CuTeDSL 需要 `nvcc/ptxas` 把 kernel 编成 cubin。

## 2. 安装（三种方式，按需选）

**A. 最省事：pip 二进制**

```bash
pip install -U flash-attn-4

# CUDA 13 / Blackwell（强烈建议，性能更好）
pip install -U "flash-attn-4[cu13]"
```

**B. 从源码/开发模式（要改 kernel 或跟 main 分支）**

```bash
git clone https://github.com/Dao-AILab/flash-attention.git
cd flash-attention
pip install -e "flash_attn/cute[dev]"       # CUDA 12.x
pip install -e "flash_attn/cute[dev,cu13]"  # CUDA 13.x（如 B200）
pytest tests/cute/
```

注意是 `flash_attn/cute` 这个子目录，**不是仓库根目录的 `setup.py`**（那是 FA2 的）。

**C. 内网/离线**：wheel 是 `py3-none-any`，`pip download flash-attn-4` 后拷过去 `pip install *.whl` 即可；别忘了 `nvidia-cutlass-dsl` 及 `[cu13]` extra 的依赖也要一起下。

<details>
<summary>顺带一提：不装包也能用（kernels hub 兜底）</summary>

transformers 里 FA4 有 hub kernel 兜底：`kernels-community/flash-attn4`。装了 `kernels` 包且主包缺失时，会去 Hub 拉预编译 kernel。适合不想动环境的场景，但版本/可控性不如直接 `pip install`。

</details>

## 3. 在 transformers 里启用

```python
import torch
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-8B",
    dtype=torch.bfloat16,                      # 必须 fp16/bf16，fp32 会被拒绝或强转
    attn_implementation="flash_attention_4",   # ← 关键
    device_map="cuda",
)
print(model.config._attn_implementation)       # 应打印 flash_attention_4
```

也可以用 config 方式，或先 `AutoConfig.from_pretrained(..., attn_implementation="flash_attention_4")`。不显式指定时，部分版本会按 **FA4 > FA3 > FA2** 优先级自动选（`fa_fallback_version = max(2·is_fa2, 3·is_fa3, 4·is_fa4)`），但**显式传参最稳**。

## 4. 装完怎么确认真的在跑 FA4

```python
import torch, torch.nn.functional as F
from flash_attn.cute import flash_attn_func   # 能 import 就说明是 FA4

q, k, v = [torch.randn(2, 8, 2048, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
out = flash_attn_func(q, k, v, causal=True)
ref = F.scaled_dot_product_attention(
    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
).transpose(1, 2)
print("max err:", (out - ref).abs().max().item())   # bf16 下 ~1e-2 量级正常
```

再跑一次前向+反向（FA4 现在有 `flash_bwd.py`，训练可用），确认 `out.backward()` 不报错。

## 5. 常见坑

| 现象 | 原因 / 处理 |
|---|---|
| `Could not find the currently requested flash attention implementation` | 装的是 `flash-attn`（FA2）而不是 `flash-attn-4`；或 transformers 太老不认 `flash_attention_4` |
| 提示需要 Hopper / sm90 | 你在 A100/4090 上，FA4 不支持，退回 `flash_attention_2` |
| `DSLRuntimeError: expects argument #26 (max_seqlen_q) ... got torch.Tensor` | transformers 已知 bug（packed/varlen 路径，PR #48353），升级 transformers 或手动把 `max_length_q/k` 转 `int` |
| 第一次调用卡几十秒~几分钟 | CuTeDSL 首次 JIT 编译并写磁盘缓存；多卡训练时每个 rank 各编一次，**务必先 warmup** 再开始计时/checkpoint |
| dropout / alibi 静默失效 | FA4 没有 `dropout_p`、`alibi_slopes`；transformers 按签名过滤 kwargs 后**不会报错**。BLOOM(alibi) 之类模型别指望 FA4 |
| softcap（gemma2）报错 | `softcap` 在 FA4 支持不全，会 raise，回退 `eager`/`flex_attention` |
| 推理 decode 变慢 | transformers 侧 FA4 **没有 `flash_attn_with_kvcache`**（代码里显式置 `None`），生成走 varlen 路径，无 paged KV。长上下文 decode 用 vLLM 的 FA4 后端 |
| 和 `flash-attn` 冲突 | 两者共用 `flash_attn` 顶层命名空间，建议**分开 venv** |

<details>
<summary>什么时候别用 FA4（选型参考）</summary>

- 只在 Hopper/Blackwell 有效；sm80 上乖乖用 FA2（或 SDPA）。
- 训练时要复现性/确定性：FA4 对 `deterministic` 支持有限。
- 需要 sliding window / softcap / alibi / dropout 的模型：走 FA2 或 `flex_attention`。
- 大规模 serving：vLLM / SGLang 里用 FA4 backend，而不是 HF `generate`。
- 需要 `pack_gqa`、`learnable_sink`（gpt-oss attention sink）等新参数时 FA4 有优势（transformers 会把 `s_aux` 映射到 `learnable_sink`）。

</details>

**一句话流程**：确认 sm90+ → `pip install -U "flash-attn-4[cu13]"` → `is_flash_attn_4_available()` 为 True → `from_pretrained(..., attn_implementation="flash_attention_4", dtype=torch.bfloat16)` → 跑一次 warmup。全程不需要 `nvcc` 手动编译。

如果你告诉我具体卡型（H100 / B200 / A100）和 CUDA、torch、transformers 版本，我可以给你一份能直接粘贴执行的精确命令，包括该 pin 哪个 `flash-attn-4` 版本。
