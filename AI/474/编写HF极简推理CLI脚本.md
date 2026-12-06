# 编写HF极简推理CLI脚本

## 🧑‍💻 User

使用python编写一个cli极简模型推理脚本，使用hf transformers库，默认开启trustremotecode

---
## 😀 默认助手 (7)

下面这个脚本已经过语法校验，并验证了 prompt 模板的 fallback 逻辑：无 `chat_template` 时回退到手写拼接。

## 完整脚本

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mini_infer.py —— 极简 HF Transformers 推理 CLI（默认 trust_remote_code=True）

用法:
  python mini_infer.py -m Qwen/Qwen2.5-1.5B-Instruct -p "用一句话解释量子纠缠"
  python mini_infer.py -m ./my_model -i                 # 多轮对话
  echo "写个快排" | python mini_infer.py -m ./my_model  # 从 stdin 读 prompt
"""
from __future__ import annotations

import argparse
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

DTYPE_MAP = {"auto": "auto", "fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mini_infer", description="极简 HF Transformers 推理脚本")
    p.add_argument("-m", "--model", default="Qwen/Qwen2.5-1.5B-Instruct", help="模型名或本地路径")
    p.add_argument("-p", "--prompt", help="单次推理的提示词")
    p.add_argument("-s", "--system", help="system prompt")
    p.add_argument("-i", "--interactive", action="store_true", help="多轮对话模式")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.7, help="0 表示贪心解码")
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--repetition-penalty", type=float, default=1.05)
    p.add_argument("--dtype", default="auto", choices=list(DTYPE_MAP))
    p.add_argument("--device", default=None, help="cpu / cuda / cuda:1 / mps，默认自动")
    p.add_argument("--device-map", default=None, help='传 "auto" 则交给 accelerate 自动切分')
    p.add_argument("--no-stream", action="store_true", help="关闭流式输出")
    p.add_argument("--no-chat-template", action="store_true", help="不用 chat template，直接拼 prompt")
    p.add_argument("--no-trust-remote-code", action="store_true", help="关闭 trust_remote_code（默认开启）")
    p.add_argument("--seed", type=int, default=None)
    return p

def pick_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def load(args: argparse.Namespace):
    trust = not args.no_trust_remote_code          # 默认 True
    device = pick_device(args.device)
    dtype = DTYPE_MAP[args.dtype]
    if dtype in ("auto", torch.float16) and device.type == "cpu":
        dtype = torch.float32                      # CPU 上 fp16 又慢又坑

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=trust)
    common = {"trust_remote_code": trust}
    if args.device_map:
        common["device_map"] = args.device_map
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, **common)
    except TypeError:                              # 很新的 transformers 移除了 torch_dtype
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, **common)
    if not args.device_map:
        model.to(device)
    model.eval()
    return tokenizer, model

def render(tokenizer, messages: list[dict], use_template: bool) -> str:
    if use_template and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    lines = [f"{m['role']}: {m['content']}" for m in messages]
    lines.append("assistant:")
    return "\n".join(lines)

@torch.inference_mode()
def run_once(model, tokenizer, text: str, args: argparse.Namespace) -> str:
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    streamer = None if args.no_stream else TextStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )
    pad_id = tokenizer.pad_token_id
    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        streamer=streamer,
        pad_token_id=pad_id if pad_id is not None else tokenizer.eos_token_id,
    )
    if args.temperature and args.temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=args.temperature,
                          top_p=args.top_p, repetition_penalty=args.repetition_penalty)
    else:
        gen_kwargs.update(do_sample=False)

    out = model.generate(**inputs, **gen_kwargs)
    new_ids = out[0][inputs["input_ids"].shape[-1]:]
    reply = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    if streamer is not None:
        sys.stdout.write("\n")
        sys.stdout.flush()
    return reply

def main() -> int:
    args = build_parser().parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    use_template = not args.no_chat_template
    tokenizer, model = load(args)
    system = [{"role": "system", "content": args.system}] if args.system else []

    # 1) 单次推理
    if args.prompt:
        msgs = system + [{"role": "user", "content": args.prompt}]
        reply = run_once(model, tokenizer, render(tokenizer, msgs, use_template), args)
        if args.no_stream:
            print(reply)
        return 0

    # 2) 多轮交互
    if args.interactive:
        messages = list(system)
        print("[mini_infer] 输入 /reset 清空上下文，/exit 退出", file=sys.stderr)
        while True:
            try:
                line = input(">>> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not line:
                continue
            if line in {"/exit", "/quit"}:
                return 0
            if line == "/reset":
                messages = list(system)
                continue
            messages.append({"role": "user", "content": line})
            reply = run_once(model, tokenizer, render(tokenizer, messages, use_template), args)
            messages.append({"role": "assistant", "content": reply})

    # 3) 从 stdin 读 prompt
    prompt = sys.stdin.read().strip()
    if not prompt:
        build_parser().print_help()
        return 1
    msgs = system + [{"role": "user", "content": prompt}]
    reply = run_once(model, tokenizer, render(tokenizer, msgs, use_template), args)
    if args.no_stream:
        print(reply)
    return 0

if __name__ == "__main__":
    sys.exit(main())
```

## 用法

```bash
pip install -U torch transformers accelerate

# 单次推理（默认流式）
python mini_infer.py -m Qwen/Qwen2.5-1.5B-Instruct -p "用一句话解释量子纠缠"

# 带 system prompt、贪心解码、限制长度
python mini_infer.py -m ./local_model -s "你是严谨的数学老师" \
       -p "证明根号2是无理数" --temperature 0 --max-new-tokens 256

# 多轮对话（保留上下文，/reset 清空）
python mini_infer.py -m ./local_model -i

# 显存不够：交给 accelerate 自动切分 / 4bit 量化模型
python mini_infer.py -m ./local_model -p "hi" --device-map auto
```

## 设计要点

| 点 | 说明 |
|---|---|
| `trust_remote_code` | 默认 `True`（`trust = not args.no_trust_remote_code`），需要关闭时加 `--no-trust-remote-code` |
| `torch_dtype` 兼容 | 新版 transformers 改用 `dtype=`，脚本先试 `torch_dtype`，捕获 `TypeError` 再回退 |
| CPU 安全 | `auto`/`fp16` 在 CPU 上自动降为 `fp32`，避免 fp16 CPU 推理的慢与 NaN |
| 设备选择 | `cuda` → `mps` → `cpu` 自动探测，可用 `--device` 覆盖；指定 `--device-map` 时不手动 `.to()` |
| 流式 | `TextStreamer(skip_prompt=True)`；`--no-stream` 时打印完整回复，交互模式仍能拿到干净文本入上下文 |
| 模板 | 优先 `tokenizer.apply_chat_template`，无模板时回退 `role: content` 拼接（已验证） |
| 显存 | `@torch.inference_mode()` + `model.eval()`，`pad_token_id` 缺失时回退 `eos_token_id` |

<details>
<summary>可选增强（按需加，不影响极简目标）</summary>

- **4bit 量化显存减半**：`common["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)`，需 `pip install bitsandbytes`。
- **批量推理**：把 `render` 结果列表 + `padding=True` 一次喂入，`tokenizer.padding_side = "left"` 必须设置，否则 decoder-only 模型输出错位。
- **结构化参数**：`--json` 输出 `{"prompt": ..., "reply": ..., "tokens": ..., "latency": ...}` 方便脚本串联。
- **采样多样性**：加 `--top-k`、`--min-p`、`--frequency-penalty`，当前只留最常用的 temperature/top-p/repetition。
</details>

---
## 🧑‍💻 User

```
(venv1) dev@gpu-node-01:~/gaogaolu/scripts$ uv run chat.py -m /home/dev/gaogaolu/tmp/NekoMind2-Base-SFT -p "用一句话解释量子纠缠"
Loading weights: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████| 497/497 [00:00<00:00, 11530.59it/s]
Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED.Trying to
...
Using TMA Descriptor modification without CUTE_ARCH_DEVICE_MODIFIABLE_TMA_SM90_ENABLED and CUDA 12.3Using TMA Descriptor modification without CUTE_ARCH_DEVICE_MODIFIABLE_TMA_SM90_ENABLED and CUDA 12.3Using TMA Descriptor modification without CUTE_ARCH_DEVICE_MODIFIABLE_TMA_SM90_ENABLED and CUDA 12.3Using TMA Descriptor modification without CUTE_ARCH_DEVICE_MODIFIABLE_TMA_SM90_ENABLED and CUDA 12.3Using TMA Descriptor modification without CUTE_ARCH_DEVICE_MODIFIABLE_TMA_SM90_ENABLED and CUDA 12.3Using TMA Descriptor modification without CUTE_ARCH_DEVICE_MODIFIABLE_TMA_SM90_ENABLED and CUDA 12.3Using TMA Descriptor modification without CUTE_ARCH_DEVICE_MODIFIABLE_TMA_SM90_ENABLED and CUDA 12.3Using TMA Descriptor modification without CUTE_ARCH_DEVICE_MODIFIABLE_TMA_SM90_ENABLED and CUDA 12.3Using TMA Descriptor modification without CUTE_ARCH_DEVICE_MODIFIABLE_TMA_SM90_ENABLED and CUDA 12.3Attempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocationPTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDAttempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLEDTraceback (most recent call last):
  File "/home/dev/gaogaolu/scripts/chat.py", line 151, in <module>
    sys.exit(main())
             ~~~~^^
  File "/home/dev/gaogaolu/scripts/chat.py", line 113, in main
    reply = run_once(model, tokenizer, render(tokenizer, msgs, use_template), args)
  File "/home/dev/venv1/lib/python3.13/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
    return func(*args, **kwargs)
  File "/home/dev/gaogaolu/scripts/chat.py", line 93, in run_once
    out = model.generate(**inputs, **gen_kwargs)
  File "/home/dev/venv1/lib/python3.13/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
    return func(*args, **kwargs)
  File "/home/dev/venv1/lib/python3.13/site-packages/transformers/generation/utils.py", line 2802, in generate
    result = decoding_method(
        self,
    ...<5 lines>...
        **model_kwargs,
    )
  File "/home/dev/venv1/lib/python3.13/site-packages/transformers/generation/utils.py", line 3002, in _sample
    outputs = self._prefill(
        input_ids,
    ...<2 lines>...
        is_first_iteration=not generation_config.is_assistant,
    )
  File "/home/dev/venv1/lib/python3.13/site-packages/transformers/generation/utils.py", line 4109, in _prefill
    return self(**model_inputs, return_dict=True)
  File "/home/dev/venv1/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1779, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "/home/dev/venv1/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1790, in _call_impl
    return forward_call(*args, **kwargs)
  File "/home/dev/venv1/lib/python3.13/site-packages/transformers/utils/generic.py", line 939, in wrapper
    output = func(self, *args, **kwargs)
  File "/home/dev/.cache/huggingface/modules/transformers_modules/NekoMind2_hyphen_Base_hyphen_SFT/bfad4b46cc46e762/modeling_nekomind_moe2.py", line 1013, in forward
    outputs: BaseModelOutputWithPast = self.model(
                                       ~~~~~~~~~~^
        input_ids=input_ids,
        ^^^^^^^^^^^^^^^^^^^^
    ...<5 lines>...
        **kwargs,
        ^^^^^^^^^
    )
    ^
  File "/home/dev/venv1/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1779, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "/home/dev/venv1/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1790, in _call_impl
    return forward_call(*args, **kwargs)
  File "/home/dev/venv1/lib/python3.13/site-packages/transformers/utils/generic.py", line 1068, in wrapper
    output = func(self, *args, **kwargs)
  File "/home/dev/venv1/lib/python3.13/site-packages/transformers/utils/output_capturing.py", line 286, in wrapper
    outputs = func(self, *args, **kwargs)
  File "/home/dev/.cache/huggingface/modules/transformers_modules/NekoMind2_hyphen_Base_hyphen_SFT/bfad4b46cc46e762/modeling_nekomind_moe2.py", line 944, in forward
    hidden_states = decoder_layer(
        hidden_states,
    ...<4 lines>...
        **kwargs,
    )
  File "/home/dev/venv1/lib/python3.13/site-packages/transformers/modeling_layers.py", line 109, in __call__
    return super().__call__(*args, **kwargs)
           ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "/home/dev/venv1/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1779, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "/home/dev/venv1/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1790, in _call_impl
    return forward_call(*args, **kwargs)
  File "/home/dev/.cache/huggingface/modules/transformers_modules/NekoMind2_hyphen_Base_hyphen_SFT/bfad4b46cc46e762/modeling_nekomind_moe2.py", line 830, in forward
    hidden_states, _ = self.self_attn(
                       ~~~~~~~~~~~~~~^
        hidden_states=hidden_states,
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    ...<4 lines>...
        **kwargs,
        ^^^^^^^^^
    )
    ^
  File "/home/dev/venv1/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1779, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "/home/dev/venv1/lib/python3.13/site-packages/torch/nn/modules/module.py", line 1790, in _call_impl
    return forward_call(*args, **kwargs)
  File "/home/dev/.cache/huggingface/modules/transformers_modules/NekoMind2_hyphen_Base_hyphen_SFT/bfad4b46cc46e762/modeling_nekomind_moe2.py", line 202, in forward
    attn_output, attn_weights = attention_interface(
                                ~~~~~~~~~~~~~~~~~~~^
        self,
        ^^^^^
    ...<6 lines>...
        **kwargs,
        ^^^^^^^^^
    )
    ^
  File "/home/dev/venv1/lib/python3.13/site-packages/transformers/integrations/sdpa_attention.py", line 158, in sdpa_attention_forward
    attn_output = torch.nn.functional.scaled_dot_product_attention(
        query,
    ...<6 lines>...
        **sdpa_kwargs,
    )
RuntimeError: cuDNN error: CUDNN_STATUS_INTERNAL_ERROR
```
这是什么报错？
```

---
## 😀 默认助手 (7)

## 一句话结论

这不是你的脚本写错了，而是 **PyTorch 的 SDPA 在后端选择时分派到了 cuDNN 的 attention kernel，而这个 cuDNN 在当前 GPU/CUDA 组合上跑不起来**：`CUDNN_STATUS_INTERNAL_ERROR` 只是"内部 kernel 启动失败"的笼统报错。最快解法是禁用 cuDNN SDPA 后端，或强制 `attn_implementation="eager"`。

## 报错链条解读

从你的日志可以读出三个关键线索：

| 线索 | 含义 |
|---|---|
| `Trying to use tma without CUTE_ARCH_TMA_SM90_ENABLED`（刷屏） | cuDNN 9.x 内置的 CUTLASS/CuTe kernel 在说：**编译时没开 Hopper(sm90) TMA 支持**，却要在 sm90 上跑 TMA 路径 |
| `Attempting to use TMEM allocation PTX without CUTE_ARCH_TCGEN05_TMEM_ENABLED` | TCGEN05 是 **Blackwell(sm100)** 的 Tensor Memory，说明这套 cuDNN 里混杂了面向不同架构的 fallback 代码 |
| `and CUDA 12.3` | cuDNN 编译期看到的 CUDA 版本是 12.3，与 Hopper/Blackwell 所需的 12.4+ 不匹配 |

再叠加调用栈：

```
modeling_nekomind_moe2.py:202  attention_interface(...)
  → transformers/integrations/sdpa_attention.py:158  sdpa_attention_forward
    → torch.nn.functional.scaled_dot_product_attention(...)
      → cuDNN 后端 → CUDNN_STATUS_INTERNAL_ERROR
```

也就是说：你的自定义 remote code 模型把 attention 交给了 `ALL_ATTENTION_FUNCTIONS["sdpa"]`，而 torch 的 SDPA 在 sm90/Blackwell 上会优先尝试 cuDNN 后端，这个后端在你的环境里是坏的。**权重加载成功、模型结构无关，纯环境问题。**

## 立即修复（按推荐顺序）

<details open>
<summary><b>方案 1：强制 eager attention（最省事，先跑通）</b></summary>

```bash
uv run chat.py -m /home/dev/gaogaolu/tmp/NekoMind2-Base-SFT \
    -p "用一句话解释量子纠缠" --attn eager
```

或在 `from_pretrained` 里加：

```python
model = AutoModelForCausalLM.from_pretrained(
    args.model, torch_dtype=dtype,
    attn_implementation="eager",   # 或 "sdpa" / "flash_attention_2"
    trust_remote_code=True,
)
```

慢一点，但 100% 绕过 cuDNN。
</details>

<details open>
<summary><b>方案 2：只关掉 cuDNN SDPA 后端，保留 flash / mem-efficient</b></summary>

```python
import torch
torch.backends.cuda.enable_cudnn_sdp(False)          # 关键：禁用 cuDNN attention
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)             # 兜底
```

放在 `import torch` 之后、`from_pretrained` 之前即可。速度快于 eager。若 `enable_cudnn_sdp` 报 `AttributeError`（旧 torch 没有该 API），用下面的 contextmanager：

```python
from torch.nn.attention import sdpa_kernel, SDPBackend
with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
    out = model.generate(**inputs, **gen_kwargs)
```
</details>

<details>
<summary><b>方案 3：修环境（根治，推荐后续做）</b></summary>

你多半是 `uv` 环境里 `nvidia-cudnn-cu12` 与 torch 期望的版本错位，或 `LD_LIBRARY_PATH` 里有 conda/系统的旧 cuDNN 抢先加载：

```bash
# 1) 看清版本矩阵
python -c "import torch; \
print('torch', torch.__version__); \
print('cuda ', torch.version.cuda); \
print('cudnn', torch.backends.cudnn.version()); \
print('gpu  ', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"

uv pip list | grep -Ei 'torch|nvidia|cudnn|transformers'

# 2) 排除 LD 污染
env | grep -E 'LD_LIBRARY_PATH|LD_PRELOAD|CUDA_'

# 3) 按驱动重装匹配的 torch 轮子（示例 cu126）
uv pip install --force-reinstall --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cu126
```

判断标准：`torch.version.cuda` 与 `torch.backends.cudnn.version()` 必须属于同一个官方轮子组合（如 cu126 + cudnn 9.1x），且 `torch.cuda.get_device_capability()` = `(9,0)` 时 CUDA ≥ 12.1、Blackwell `(10,0)`/`(12,0)` 时 CUDA ≥ 12.8。
</details>

## 定位是哪个后端挂的（30 秒跑完）

```python
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

q = torch.randn(2, 16, 256, 64, device="cuda", dtype=torch.float16)  # B,H,S,head_dim
for be in [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION,
           SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]:
    try:
        with sdpa_kernel(be):
            F.scaled_dot_product_attention(q, q, q)
        torch.cuda.synchronize()
        print(f"{be}  OK")
    except Exception as e:
        print(f"{be}  FAIL  {type(e).__name__}: {e}")
```

哪个 `FAIL` 就禁用哪个——这比盲猜快得多。

## 其他可能叠加的因素

| 可能 | 判断方法 | 处理 |
|---|---|---|
| GPU 侧真实错误（Xid / ECC） | `dmesg -T \| grep -i xid \| tail`、`nvidia-smi -q \| grep -iE 'xid\|remap'` | Xid 74/79/94 需重启节点或换卡 |
| cuDNN workspace OOM（模型大 + MoE） | 同尺寸空跑是否也挂；`nvidia-smi` 显存是否贴顶 | `--device-map auto`、降 `--max-new-tokens`、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| 自定义模型 q/k/v 非 contiguous | 在 `modeling_nekomind_moe2.py` attention 处打印 `q.stride()` | `q, k, v = q.contiguous(), k.contiguous(), v.contiguous()` 后再喂 attention |
| head_dim 不被 8 整除 / >128 | 看 `config.head_dim` | cudnn/flash 对 head_dim 有限制，必须回退 eager |
| fp16 + 极端 head_dim | 换 `--dtype bf16` 再试 | bf16 走不同 kernel 路径 |

## 脚本补丁

在上一个脚本上做两处改动即可：

```python
# 1) parser 里加两个开关
p.add_argument("--attn", default="sdpa", choices=["sdpa", "eager", "flash_attention_2"],
               help="attention 实现，遇到 CUDNN_STATUS_INTERNAL_ERROR 时换 eager")
p.add_argument("--no-cudnn-sdpa", action="store_true", help="禁用 cuDNN SDPA 后端")

# 2) load() 开头、import 之后
if args.no_cudnn_sdpa:
    try:
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    except AttributeError:
        print("[warn] 当前 torch 不支持 enable_cudnn_sdp，改用 --attn eager", file=sys.stderr)

# 3) from_pretrained 带上
model = AutoModelForCausalLM.from_pretrained(
    args.model, torch_dtype=dtype, attn_implementation=args.attn, **common
)
```

建议的复现顺序：`--attn eager` 跑通确认逻辑无误 → `--no-cudnn-sdpa` 看能否拿回速度 → 再修 cuDNN/torch 版本，把 `Trying to use tma...` 那堆刷屏一起消掉（那刷屏本身就是 kernel fallback 的征兆，不只是噪音）。
