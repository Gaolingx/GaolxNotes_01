# Dolma3 zst文件解压与流式读取方法

## 🧑‍💻 User

https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-10B-1025
这个zst文件怎么解压使用？

---
## 😀 默认助手 (7)

## 先确认这是什么

我拆开其中一个分片看一下：里面是**标准 zstd 压缩的 JSONL**——每行一个 JSON 文档。

| 项目 | 实际情况 |
|---|---|
| 文件 | `data/<子集名>/shard_00000xxx.jsonl.zst`，共上千个分片，每个几 MB 到 30 MB |
| 压缩 | 标准 zstd 帧（`zstd -l` 可读），**不是 tar/zip**，没有目录结构 |
| 内容 | UTF-8 JSONL，一行一篇文档 |
| 总量 | 全库压缩后约 27.4 GB，解压后估计 70–100 GB 级别 |
| 许可 | ODC-By 1.0 |

字段有两种（我实际解压验证过）：

```json
// A. 合成数据/SFT 类（tulu-3-sft、reddit_to_flashcards、megamatt…）
{"id":"...","text":"...","metadata":{"dataset":"ai2-adapt-dev/tulu_v3.9_aya_unused"}}

// B. Dolma 原始格式（common_crawl、stem-heavy-crawl、olmocr…）
{"id":"...","text":"...","source":"...","added":"...","created":"...",
 "version":"...","metadata":{"content_type":"text/html","lang":{"__label__en":0.967}, ...}}
```

**你几乎只需要 `text` 字段**——这些分片已经把 SFT/对话数据渲染成纯文本，直接拼接即可用于 mid-training。

---

<details>
<summary><b>⚠️ 三个先知道的坑（省你几小时）</b></summary>

1. **别用默认 config 加载**。README 里 `configs.default` 是 `data/**/*`，会把上千个文件全拉下来。而 config 名和真实目录名还对不上，例如：
   - config `tinyMATH_mind` → 实际目录是 `data/tinymath-mind`
   - config `reddit_to_flashcards-high_relevance` → 实际是 `data/reddit_to_flashcards/lowthresh-*`
   - `r1_reasoning_traces` 目录并不存在
   
   所以**永远显式指定 `data_files`**，别依赖 `name=`。

2. **`zstd -d` 默认会删掉源文件**（同 gzip 行为），要加 `-k`。

3. **大帧解压报错** `Frame requires too much memory` / `Window size too large`：加 `--long=31`（超过 27 的窗口都这样）。Python 端对应 `ZstdDecompressor(max_window_size=2**31)`。

</details>

---

## 方案 A（推荐）：根本不解压，直接流式读

最省事，不占磁盘：

```python
# pip install datasets zstandard
from datasets import load_dataset

ds = load_dataset(
    "allenai/dolma3_dolmino_mix-10B-1025",
    data_files="data/tulu-3-sft/*.jsonl.zst",   # 精确到子集，别用 data/**/*
    split="train",
    streaming=True,
)
for i, ex in enumerate(ds):
    print(ex["id"], ex["text"][:200])
    if i > 3: break
```

只想看几个子集时：

```python
from huggingface_hub import HfFileSystem

fs = HfFileSystem()
files = fs.glob("datasets/allenai/dolma3_dolmino_mix-10B-1025/data/cranemath/*.jsonl.zst")
print(len(files), files[:2])
```

> 旧版 `datasets` 可能不认识 `.jsonl.zst`，那就在 `load_dataset("json", data_files=... , streaming=True)` 前确保装了 `zstandard`，或直接走方案 B。

---

## 方案 B：下载 + 命令行解压（离线/批量处理）

### 1) 只下你要的子集

```bash
pip install -U huggingface_hub hf_xet

# 只下 tulu-3-sft 和 cranemath，其它不碰
hf download allenai/dolma3_dolmino_mix-10B-1025 \
  --repo-type dataset \
  --include "data/tulu-3-sft/*" "data/cranemath/*" \
  --local-dir ./dolmino
```

（旧版命令名是 `huggingface-cli download`，参数相同。想全下就 `--include "data/**/*"`，27.4 GB。）

### 2) 装 zstd 并解压

```bash
# Windows
winget install --id Facebook.Zstandard
# macOS
brew install zstd
# Ubuntu/Debian
sudo apt install zstd
```

```bash
# 单文件：保留源文件，多线程
zstd -dk -T0 --long=31 data/cranemath/shard_00001017.jsonl.zst
# 产出 data/cranemath/shard_00001017.jsonl

# 自检（不落盘）
zstd -t data/cranemath/shard_00001017.jsonl.zst
```

批量解压，保持目录结构：

```bash
# Linux / macOS
find dolmino/data -name '*.jsonl.zst' -print0 \
  | while IFS= read -r -d '' f; do
      zstd -dkf -T0 --long=31 "$f"      # 就地解压成同名 .jsonl
    done
```

```powershell
# Windows PowerShell（用 -o 避免 > 重定向的编码问题）
Get-ChildItem -Recurse -Filter *.jsonl.zst .\dolmino\data | ForEach-Object {
    $out = $_.FullName -replace '\.zst$', ''
    zstd -d -f -k -T0 --long=31 -o $out $_.FullName
}
```

不想装命令行工具也可以用 7-Zip：`7z x xxx.jsonl.zst`（7-Zip 21+ 支持 zstd）。

### 3) 用解压好的 JSONL

```bash
# 看一眼
head -n 2 data/cranemath/shard_00001017.jsonl | python -m json.tool
```

```python
import json, glob
for path in glob.glob("dolmino/data/cranemath/*.jsonl"):
    with open(path, encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            text = doc["text"]     # 训练就用这个
```

或者转成 parquet，之后加载快几十倍：

```python
import polars as pl, glob
pl.scan_ndjson(glob.glob("dolmino/data/**/*.jsonl", recursive=True)) \
  .select(["id", "text"]) \
  .sink_parquet("dolmino/train.parquet")
```

---

## 方案 C：Python 里边下边解边读（不落盘、不占空间）

```python
# pip install zstandard
import io, json, zstandard as zstd

dctx = zstd.ZstdDecompressor()          # 报窗口错误就改 max_window_size=2**31

def read_zst_jsonl(path):
    with open(path, "rb") as fh, dctx.stream_reader(fh) as reader:
        for line in io.TextIOWrapper(reader, encoding="utf-8"):
            if line.strip():
                yield json.loads(line)

for doc in read_zst_jsonl("data/tulu-3-sft/....jsonl.zst"):
    print(doc["id"], doc["text"][:80])
```

文件到文件的高效解压（等价于 CLI）：

```python
dctx = zstd.ZstdDecompressor()
with open(src, "rb") as fi, open(src[:-4], "wb") as fo:
    dctx.copy_stream(fi, fo, read_size=1 << 20, write_size=1 << 20)
```

更快的替代（C 扩展、支持多线程）：

```python
import pyzstd
with pyzstd.ZstdFile("shard.jsonl.zst", "rt", encoding="utf-8") as f:
    for line in f:
        ...
```

---

## 常见后续问题

<details>
<summary><b>要放进训练框架（tokenize 成 .npy / bin）怎么办</b></summary>

不用先落地 `.jsonl`，直接在解压流上处理即可：

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B")   # 按需替换

def tokenize_stream(zst_path, out_bin):
    with open(out_bin, "wb") as out, open(zst_path, "rb") as fh:
        with dctx.stream_reader(fh) as r:
            for line in io.TextIOWrapper(r, encoding="utf-8"):
                ids = tok(json.loads(line)["text"]).input_ids + [tok.eos_token_id]
                out.write(np.asarray(ids, dtype=np.uint32).tobytes())
```
注意分片数多，训练框架一般要求“所有分片统一处理顺序 + 可 resume”，建议先按子集转 parquet，再交给 `datasets`/`streaming` 迭代。
</details>

<details>
<summary><b>只想抽样看看数据长什么样</b></summary>

```bash
hf download allenai/dolma3_dolmino_mix-10B-1025 --repo-type dataset \
  --include "data/megamatt/CC-MAIN-2024-42_shard_00000681.jsonl.zst" --local-dir .
zstd -dc --long=31 CC-MAIN-2024-42_shard_00000681.jsonl.zst | head -n 3
```
`-c` 输出到 stdout 配合 `head`，最省事。
</details>

<details>
<summary><b>压缩比 / 磁盘预估</b></summary>

JSON 文本 zstd 通常 2.5–4× 压缩。全库 27.4 GB 压缩 → 解压后大概率落在 **70–100 GB**。只想跑实验的话，**强烈建议按子集下载 + 方案 C 流式读**，别整体解压——这个 mix 里 common_crawl / olmocr / stack_edu_fim 占了绝大部分体积，而 micro-anneal 实验往往只需要 `cranemath`、`cranecode`、reasoning traces 这几类合成数据（几 GB 量级）。
</details>

---

需要的话告诉我你打算用它干什么（比如微调 / 继续预训练 / 只取数学数据做 SFT），我可以给你一条具体的下载+转换命令链。
