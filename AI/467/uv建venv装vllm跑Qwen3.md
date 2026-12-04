# uv建venv装vllm跑Qwen3

## 🧑‍💻 User

如何用uv在linux用户根目录新建venv4，安装主线分支的vllm cuda版
并运行qwen3 8b？

---
## 😀 默认助手 (7)

# 用 uv 建 `~/venv4` + 主线 vLLM (CUDA) + 跑 Qwen3-8B

下面假定你在 **Linux x86_64 + NVIDIA GPU**，用户根目录 `~`（普通用户 `/home/xxx` 或 root `/root` 都适用）。

---

## 0. 先做三项检查（很关键，直接决定能不能装主线版）

```bash
nvidia-smi                      # 看 Driver Version 和右上角 "CUDA Version"
python3 --version; ldd --version | head -1
free -g && df -h ~              # 磁盘：vLLM+torch 约 15~20 GB，Qwen3-8B 权重约 16 GB
```

对应关系（主线 nightly 的默认 CUDA 变体目前是 **cu132 / CUDA 13.2**）：

| 检查项 | 要求 | 不满足怎么办 |
|---|---|---|
| 驱动 | **R580 或更新**（`nvidia-smi` 里 CUDA Version ≥ 13.0） | 见文末「驱动不够新」 |
| 计算能力 | ≥ 7.5（T4/RTX20xx 以上） | — |
| glibc | ≥ 2.28（Ubuntu 20.04+） | 用 Docker 镜像 |
| 显存 | BF16 ≈ $8.2\text{B}\times 2\text{B}\approx 16.4\ \text{GB}$ → 建议 24 GB | 用 FP8 / AWQ 量化版 |

---

## 1. 安装 uv 并建 `~/venv4`

```bash
# 安装 uv
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env        # 或重开终端
uv --version && uv self update   # nightly 安装需要较新的 uv

# 在用户根目录创建 venv4（--seed 顺带装 pip/setuptools，--managed-python 用 uv 自带的 Python）
uv venv ~/venv4 --python 3.12 --seed --managed-python

# 激活
source ~/venv4/bin/activate
```

> 注意：`uv venv` 默认不装 `pip`。后面的安装**一律用 `uv pip install`**，不要用 `pip install`。
> 不想激活也行：`uv pip install --python ~/venv4/bin/python ...` 或 `VIRTUAL_ENV=~/venv4 uv pip install ...`。

---

## 2. 安装「主线分支」的 vLLM（CUDA）

### 方案 A（推荐）：装官方从 `main` 每次提交编译的 nightly wheel

```bash
uv pip install -U vllm \
  --torch-backend=auto \
  --extra-index-url https://wheels.vllm.ai/nightly

# 必做：预下载 FlashInfer kernel，避免每次启动现场编译（Hopper/Blackwell 尤其明显）
vllm download-kernels
```

要**显式指定 CUDA 变体**（例如 CUDA 13.0 机器用 `cu130`）：

```bash
uv pip install -U vllm --torch-backend=cu132 \
  --extra-index-url https://wheels.vllm.ai/nightly/cu132
```

要**锁定到 main 上某个具体提交**（复现问题/回滚时用；wheel 在提交后 1~2 小时才发布）：

```bash
export VLLM_COMMIT=$(git ls-remote https://github.com/vllm-project/vllm.git refs/heads/main | cut -f1)
uv pip install -U vllm --torch-backend=auto \
  --extra-index-url https://wheels.vllm.ai/${VLLM_COMMIT}
```

验证：

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
vllm --version          # 形如 0.23.1rc1.dev901+g2f3f441f8（带 dev/rc 即为主线版）
```

<details>
<summary><b>方案 B：从源码编译 main（需要改 C++/kernel，或驱动/CUDA 与 wheel 不匹配）</b></summary>

```bash
sudo apt update && sudo apt install -y build-essential cmake ninja-build git  # gcc/g++ ≥ 13
git clone https://github.com/vllm-project/vllm.git ~/vllm-src
cd ~/vllm-src && git checkout main && git pull

export MAX_JOBS=$(nproc)          # 内存小时调小，如 6
uv pip install -e . --torch-backend=auto    # 全量编译，几十分钟
vllm download-kernels
```

**只改 Python 代码 → 免编译安装**（复用同一 commit 的预编译库，秒级）：

```bash
VLLM_USE_PRECOMPILED=1 uv pip install --editable . --torch-backend=auto
vllm download-kernels
```

想用**自己的 PyTorch**（自定义/nightly torch）：

```bash
python tools/use_existing_torch.py
uv pip install -r requirements/build/cuda.txt
uv pip install --no-build-isolation -e .
```
</details>

---

## 3. 下载 Qwen3-8B

```bash
uv pip install -U "huggingface_hub[cli]"
export HF_ENDPOINT=https://hf-mirror.com        # 国内加速，可选
export HF_HOME=~/.cache/huggingface

hf download Qwen/Qwen3-8B --local-dir ~/models/Qwen3-8B
```

也可不预下载，`vllm serve` 会自动拉取。

---

## 4. 启动 OpenAI 兼容服务

```bash
vllm serve ~/models/Qwen3-8B \
  --served-model-name qwen3-8b \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --host 0.0.0.0 --port 8000
```

关键参数说明：

- `--reasoning-parser qwen3`：解析 `…` 思考内容，返回独立的 `reasoning` 字段（Qwen3 默认开启思考）。
- `--max-model-len 32768`：Qwen3-8B 原生 32K；显存紧张就降到 8192/16384。
- `--gpu-memory-utilization`：显存吃紧时降到 0.85。
- 多卡：加 `--tensor-parallel-size 2`。
- 端口被墙/要外网：确认 `--host 0.0.0.0` + 防火墙放行。

看到 `INFO: Application startup complete.` 即成功。

### 按显存选权重（同一套命令，只换模型）

| 显存 | 推荐模型 | 备注 |
|---|---|---|
| 24 GB（4090/3090/A5000） | `Qwen/Qwen3-8B`（BF16） | 32K 上下文可开 |
| 24 GB 想跑更大 batch / 更长上下文 | `Qwen/Qwen3-8B-FP8` | 需 Ada/Hopper/Blackwell(sm89+) |
| 16 GB（4080/A4000/4060Ti-16G） | `Qwen/Qwen3-8B-AWQ`（4bit，约 5.5 GB） | `--max-model-len 16384` |
| 12 GB 及以下 | `Qwen/Qwen3-8B-AWQ` | `--max-model-len 8192 --gpu-memory-utilization 0.95` |

---

## 5. 调用测试

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-8b",
    "messages": [{"role": "user", "content": "9.11 和 9.8 哪个大？"}],
    "max_tokens": 1024,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

- 想去掉思考：请求里传 `chat_template_kwargs.enable_thinking=false`；想**全局默认关掉**，服务端加 `--default-chat-template-kwargs '{"enable_thinking": false}'`。
- 想限制思考长度：请求里加 `thinking_token_budget`（如 `512`）。

Python 客户端：

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
r = client.chat.completions.create(
    model="qwen3-8b",
    messages=[{"role": "user", "content": "用一句话解释 FlashAttention"}],
)
print(getattr(r.choices[0].message, "reasoning", None))  # 思考内容
print(r.choices[0].message.content)
```

离线批量（不启服务）：

```python
from vllm import LLM, SamplingParams
llm = LLM(model="~/models/Qwen3-8B", max_model_len=32768)
outs = llm.generate(["你好，介绍一下你自己"], SamplingParams(max_tokens=256))
print(outs[0].outputs[0].text)
```

---

## 6. 常见坑

<details>
<summary><b>驱动不够新（最常见）</b></summary>

主线 nightly 默认按 CUDA 13.2 编译，要求 **R580+** 驱动。`nvidia-smi` 显示 CUDA 12.x 的话有三种选择：

1. 升级驱动（最省事）；
2. 用 nightly 的历史变体：`--extra-index-url https://wheels.vllm.ai/nightly/cu129`（注意 cu129/cu130 子目录**已停止新构建**，只有老提交的 wheel）；
3. 源码编译（方案 B），`--torch-backend=auto` 会按你的驱动自动选 torch。
</details>

<details>
<summary><b>其他高频问题</b></summary>

- **必须用全新环境**：不要复用已有 torch/conda 环境的 torch，vLLM 的 CUDA kernel 与 torch/CUDA 版本强绑定。
- **不要用 `pip` 装 nightly**：pip 会在 extra-index 和默认源里挑“最新正式版”，装不上 dev wheel；`uv` 才给 extra index 更高优先级。
- **`uv pip install` 报 “No solution found”**：多为 uv 太旧，`uv self update` 后重试。
- **启动时卡在编译 FlashInfer kernel**：装完就执行 `vllm download-kernels`（每次升级 vLLM 后都要重跑）。
- **OOM**：依次降 `--gpu-memory-utilization`、`--max-model-len`、`--max-num-seqs`。
- **下载模型极慢**：`export HF_ENDPOINT=https://hf-mirror.com`，模型放在 `~/models` 下用本地路径 serve。
- **源码编译失败**：`export MAX_JOBS=6` 降并发；确认 `nvcc --version` 与 `CUDA_HOME` 正常（gcc ≥ 13）。
</details>

---

需要的话告诉我你的**显卡型号 + 驱动版本 + 显存**，我可以把上面命令缩成一条可直接粘贴的版本（含量化权重选择和合适的 `--max-model-len`）。

---
## 🧑‍💻 User

```
(venv4) dev@gpu-node-01:~$ python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
vllm --version          # 形如 0.23.1rc1.dev901+g2f3f441f8（带 dev/rc 即为主线版）
2.14.0+cu132 13.2 True
0.34.1rc1.dev132+g46042d710
(venv4) dev@gpu-node-01:~$ 
```
装好了吗？
如果是hf自定义modeling类的怎么开兼容模式？

---
## 😀 默认助手 (7)

# 一、装好了 ✅

```
torch 2.14.0+cu132    CUDA 13.2    cuda.is_available() = True
vllm  0.34.1rc1.dev132+g46042d710
```

三点都对：

| 检查点 | 结果 | 说明 |
|---|---|---|
| CUDA 运行时 | `+cu132` / `13.2` | 和主线 nightly 的默认变体 `cu132` 一致，说明驱动 ≥ R580、`--torch-backend=auto` 选对了 |
| GPU 可见 | `True` | 驱动/WSL/容器直通没问题 |
| vLLM 版本 | `0.34.1rc1.dev132+g46042d710` | 带 `rc1.dev132+g<sha>` = **main 分支第 132 个提交之后的 dev 构建**，不是 PyPI 正式版 ✅ |

补两个收尾动作（如果还没做）：

```bash
vllm download-kernels        # FlashInfer 预编译 kernel，不做的话首次启动会现场编译几分钟
uv pip list | grep -Ei "vllm|torch|flashinfer|transformers|triton"   # 顺手留个依赖快照

# 想确认是否是最新 main（wheel 比 commit 滞后 1~2 小时）
git ls-remote https://github.com/vllm-project/vllm.git refs/heads/main | cut -c1-9
# 若和 46042d710 不同，重跑一次：
# uv pip install -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
```

冒烟测试（最省事的端到端验证，几百 MB 的小模型几秒就起来）：

```bash
vllm serve Qwen/Qwen3-0.6B --max-model-len 4096 --port 8000
# 看到 "Application startup complete." 就彻底确认了
```

---

# 二、HF 自定义 `modeling_*.py` 怎么开「兼容模式」

先分清两种情况，**别一上来就加 `--model-impl`**：

```
config.json 的 architectures 里那个类，vLLM 有没有原生实现？
├─ 有（Qwen3 / Llama / DeepSeek… 或只是带 auto_map 的魔改权重）
│    → 只加 --trust-remote-code，vLLM 仍走自己的高性能实现（PagedAttention/CUDA Graph 全开）
└─ 没有（新架构、公司内部模型、纯 HF 自定义 modeling 类）
     → 开「Transformers modeling backend」（就是你说的兼容模式）：
         --model-impl transformers --trust-remote-code
```

## 2.1 兼容模式的标准命令

**在线服务：**

```bash
vllm serve /data/models/my-custom-model \
  --model-impl transformers \
  --trust-remote-code \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --enforce-eager \
  --port 8001
```

**离线推理：**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="/data/models/my-custom-model",
    model_impl="transformers",     # ← 兼容模式
    trust_remote_code=True,
    dtype="bfloat16",
    max_model_len=8192,
)
print(llm.generate("你好", SamplingParams(max_tokens=128))[0].outputs[0].text)
```

**确认到底走了哪套实现**（很实用，一句话验证）：

```python
from vllm import LLM
llm = LLM(model="/data/models/my-custom-model", model_impl="transformers", trust_remote_code=True)
llm.apply_model(lambda m: print(type(m)))
# 打印以 Transformers... 开头 → 走 HF modeling 类（兼容模式生效）
# 打印 vllm.model_executor.models.xxx → 走 vLLM 原生实现
```

## 2.2 开关清单（按症状选）

| 症状 | 参数 |
|---|---|
| 仓库里有 `auto_map` / `modeling_xxx.py` / 自定义 tokenizer | `--trust-remote-code` |
| `architectures` 里的类 vLLM 不认识 / 报 `Model architectures [...] are not supported` | `--model-impl transformers` |
| 架构名写错、同架构多模型歧义、`architectures` 缺失 | `--hf-overrides '{"architectures":["XxxForCausalLM"]}'`（映射到已有实现，性能最好，优先尝试） |
| CUDA Graph 捕获时炸（自定义 attention 有动态 shape） | `--enforce-eager` |
| 权重格式特殊 | `--load-format pt` / `safetensors`；tokenizer 单独指定用 `--tokenizer` |
| 自定义 MoE 层 TP 后显存爆 | 在 config 类里补 `base_model_tp_plan`（否则看下文的“会被复制”） |

> 注意：V0 引擎已移除，别再试 `VLLM_USE_V1=0` 之类的老办法；现在只有 V1。

<details>
<summary><b>自定义 modeling 类要真正跑进兼容模式，需要满足的硬性条件（官方要求，踩坑最多的地方）</b></summary>

**（1）先得是 Transformers 兼容的自定义模型**
- 目录结构正确（`config.json` 必须在）；
- `config.json` 的 `auto_map` 里要有 **`AutoModel`**（指向基类 `MyModel`，**不是** `MyModelForCausalLM`）。

**（2）让 vLLM 能接管 attention / KV cache**
- `MyAttention` 必须**且只能有一次**调用 `ALL_ATTENTION_FUNCTIONS.get_interface(...)` —— vLLM 靠这个挂自己的 Attention 层；
- `MyAttention` 必须有唯一的 `layer_idx`（vLLM 用它作 KV cache 的 key）；
- 缩放不是 `head_size**-0.5` 时必须显式传 `scaling=`。

**（3）分类型附加要求**
- encoder-only：`is_causal = False`；
- MoE：稀疏块要有属性 `experts`，其类要么继承 `nn.ModuleList`（naive），要么全用 3D `nn.Parameter`（packed），且 `forward(hidden_states, top_k_index, top_k_weights)`；
- 多模态：config 里嵌套 `text_config`；基类实现 `get_<modality>_features`（`return_dict=True`，结果放 `pooler_output`）；processor 定义 `<modality>_token` 并走 `get_text_with_replacements`。

**（4）要 TP/PP**
- config 类里加 `base_model_tp_plan`（`"colwise"` / `"rowwise"`，只有非标准命名的线性层才必须列，标准 `q/k/v/o + gate/up/down` 会被自动推断）；
- 加 `base_model_pp_plan`（只有不是每层都在所有 stage 上的层才需要）。
- **没写 tp_plan 的层会被复制（replicated）到每张卡**，8B 模型 TP=2 也可能 OOM，这是最常见的“兼容模式下多卡爆显存”原因。

内部加载流程（便于排错看日志）：读 config → 从 `auto_map` 载入 `MyModel` Python 类 → 套进 `vllm/model_executor/models/transformers` 的包装类，并把 `self.config._attn_implementation = "vllm"`，于是 K/V 走 vLLM 的 PagedAttention。
</details>

<details>
<summary><b>兼容模式的性能与功能边界（官方说法 + 实测注意）</b></summary>

- 官方原话：满足上面那些写法要求时，**Transformers backend 的性能应与专门实现的 vLLM 实现相当**，并且兼容特性矩阵里的全部特性、以及 DP/TP/EP/PP 任意组合。
- 支持的模态/结构：embedding、语言模型、VLM、audio-LM、omni；encoder-only / decoder-only / MoE；full attention 或 sliding attention。
- 推测解码：兼容 EAGLE-3、DFlash、DFlash2、DSpark、XPress、MTP（符合 Transformers MTP 标准的模型）。
- **量化支持面窄**：AWQ/GPTQ/FP8/GGUF 这些基本都是针对 vLLM 原生实现的，兼容模式下大概率不可用（`bitsandbytes` 类可试），需要量化就优先想办法让模型走原生实现（`--hf-overrides` 映射架构）。
- VLM 注意：`dtype="auto"` 时 vLLM 用 config 的全局 dtype，原生 Transformers 尊重每个 backbone 自己的 dtype，性能会有细微差异。
- 排错顺序建议：`--hf-overrides` 映射到原生架构 → 不行再 `--model-impl transformers` → 再不行 `--enforce-eager`；仍失败就把 `config.json` 和完整报错发出来。
</details>

---

## 三、给你的下一步建议（Qwen3-8B 主线版）

你现在这套环境是可以直接跑 Qwen3-8B 的：

```bash
vllm serve Qwen/Qwen3-8B \
  --served-model-name qwen3-8b \
  --reasoning-parser qwen3 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --host 0.0.0.0 --port 8000
```

如果是**你自己的自定义 modeling 类模型**，先用上面 `llm.apply_model(lambda m: print(type(m)))` 那句确认实现类型——先试原生（最省显存最快），确认不支持再开 `--model-impl transformers`。把你模型的 `config.json` 里 `architectures` 和 `auto_map` 两段贴给我，我可以直接告诉你该走哪条路、要不要补 `tp_plan`。
