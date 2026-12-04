# hf download多include参数

## 🧑‍💻 User

hf download 如何 --include指定多个参数？

---
## 😀 默认助手 (7)

## 结论：重复写 `--include` 即可

`--include` 是 **可多次追加** 的选项（Click 的 `multiple=True`），**不支持**用逗号或空格把多个模式塞进一个参数。

```bash
# ✅ 正确：重复传参
hf download Qwen/Qwen3-8B \
  --include "*.safetensors" \
  --include "*.json" \
  --include "tokenizer*"

# ❌ 错误：不会被拆成两个模式，会被当成一个整体字符串
hf download Qwen/Qwen3-8B --include "*.safetensors,*.json"
```

`--exclude` 同理，也是重复写：

```bash
hf download meta-llama/Llama-3.2-1B-Instruct \
  --include "*.safetensors" --include "*.json" \
  --exclude "*.bin" --exclude "optimizer*"
```

## 三个必须注意的坑

| 坑 | 说明 |
|---|---|
| **一定要加引号** | `--include *.safetensors` 会被 shell 先展开成当前目录里的文件名；zsh 下还会直接报 `no matches found`。永远写 `--include "*.safetensors"` |
| **位置参数会覆盖 `--include`** | 一旦你在 repo id 后面列了具体文件名（`hf download repo config.json`），`--include/--exclude` 会被**静默忽略**（只给一条 warning）。两种用法别混用 |
| **`*` 会跨越目录层级** | 底层是 `fnmatch.fnmatchcase`，`*` 能匹配 `/`，所以 `"*.safetensors"` 也会命中 `subdir/model.safetensors`；`"data/*.json"` 会同时匹配 `data/a.json` 和 `data/x/y.json` |

> 另外：`--include` 和 `--exclude` 同时命中时，**`exclude` 优先**；模式以 `/` 结尾（如 `"onnx/"`）会被自动补成 `"onnx/*"`，等价于整目录。

<details>
<summary>想先验证模式匹配对不对？（强烈推荐）</summary>

用 `--dry-run` 空跑，只列出**将会下载**的文件和总大小，不落盘：

```bash
hf download Qwen/Qwen3-8B --include "*.safetensors" --include "*.json" --dry-run
```

输出形如：

```
[dry-run] Will download 12 files (out of 47) totalling 16.1G.
┌──────────────────────────────┬────────┐
│ file                         │ size   │
│ config.json                  │ 1.2kB  │
│ model-00001-of-00004.safetensors │ 4.0G │
...
```

</details>

<details>
<summary>模式很多时怎么写更清爽</summary>

**Bash 数组 + 循环**（避免一长串重复 flag）：

```bash
pats=("*.safetensors" "*.json" "tokenizer*" "*.model")
args=()
for p in "${pats[@]}"; do args+=(--include "$p"); done

hf download Qwen/Qwen3-8B "${args[@]}"
```

**命令行生成**（注意把输出里的引号去掉或改用数组）：

```bash
hf download Qwen/Qwen3-8B $(printf -- '--include %s ' "*.json" "*.txt")
```

**Python 侧等价写法**（`allow_patterns` 是真正的 list，这里逗号无效的坑不存在）：

```python
from huggingface_hub import snapshot_download

snapshot_download(
    "Qwen/Qwen3-8B",
    allow_patterns=["*.safetensors", "*.json"],   # list，天然多模式
    ignore_patterns=["*.bin"],
    local_dir="./Qwen3-8B",
)
```

</details>

<details>
<summary>老版本 / 等价命令</summary>

`hf download` 是新版 CLI 的子命令，旧版对应 `huggingface-cli download`，两者的 `--include` 实现一致，**同样是重复传参**：

```bash
huggingface-cli download Qwen/Qwen3-8B --include "*.json" --include "*.safetensors"
```

如果你的版本连 `hf` 都没有，先升级：

```bash
pip install -U "huggingface_hub[cli]"
```

</details>
