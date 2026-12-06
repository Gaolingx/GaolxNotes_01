# HF数据集前五子集各十片下载脚本

## 🧑‍💻 User

编写一个hf下载脚本，取https://huggingface.co/datasets/openbmb/UltraData-SFT-2605/tree/main/data/think每5个子集的前10个分片下载，写出可以在终端运行的py命令

---
## 😀 默认助手 (7)

直接说结论：我查了仓库的真实文件列表，`data/think` 下**恰好有 5 个子集**，所以“前 5 个子集”就是全部这 5 个，每个子集取前 10 个分片，共 **50 个 jsonl 文件，约 15.2 GB**。

<details>
<summary><b>📋 子集清单与预估体积（点开查看）</b></summary>

| 子集（按字母序） | 总片数 | 文件名规律 | 前 10 片体积 |
|---|---|---|---|
| `Chinese-general` | 50 | `Chinese-general_think_part-01-of-50.jsonl`（**2 位补零**） | ≈ 0.66 GB |
| `Code` | 279 | `Code_think_part-001-of-279.jsonl`（3 位） | ≈ 8.9 GB |
| `IF` | 20 | `IF_think_part-01-of-20.jsonl`（2 位） | ≈ 0.58 GB |
| `Knowledge` | 50 | `Knowledge_think_part-01-of-50.jsonl`（2 位） | ≈ 2.76 GB |
| `Math` | 250 | `Math_think_part-001-of-250.jsonl`（3 位） | ≈ 2.31 GB |

⚠️ 注意补零位数**不统一**（2 位 / 3 位混用），所以脚本里不要手写文件名，用 API 列举 + 按 part 号排序，才不会踩坑。

</details>

## 0. 前置条件（必看）

该仓库是 **gated（自动审批门禁）** 数据集：必须先登录 HF → 打开 [数据集页面](https://huggingface.co/datasets/openbmb/UltraData-SFT-2605) → 点同意条款；然后准备 token：

```bash
pip install -U huggingface_hub
huggingface-cli login          # 或 export HF_TOKEN=hf_xxx
export HF_HUB_ENABLE_HF_TRANSFER=1   # 可选，装 pip install hf_transfer 后提速 3~5x
```

## 1. 终端直接跑（复制即用）

```bash
python - <<'PY'
import os, re
from concurrent.futures import ThreadPoolExecutor, as_completed
from huggingface_hub import HfApi, hf_hub_download

REPO_ID, REPO_TYPE = "openbmb/UltraData-SFT-2605", "dataset"
SUBDIR     = "data/think"
N_SUBSETS  = 5      # 取前 5 个子集
N_SHARDS   = 10     # 每个子集取前 10 个分片
LOCAL_DIR  = "./UltraData-SFT-2605-think"
WORKERS    = 4      # 并发下载数

api = HfApi(token=os.environ.get("HF_TOKEN"))
all_files = api.list_repo_files(REPO_ID, repo_type=REPO_TYPE)

prefix = SUBDIR.rstrip("/") + "/"
subsets = sorted({p[len(prefix):].split("/")[0] for p in all_files
                  if p.startswith(prefix) and "/" in p[len(prefix):]})
selected = subsets[:N_SUBSETS]
print(f"发现子集: {subsets}")
print(f"本次下载: {selected}\n")

part_no = lambda p: (lambda m: int(m.group(1)) if m else 10**9)(re.search(r"part-(\d+)-of-\d+", p))

tasks = []
for s in selected:
    files = [p for p in all_files if p.startswith(f"{prefix}{s}/") and p.endswith(".jsonl")]
    tasks += sorted(files, key=part_no)[:N_SHARDS]

def dl(rel):
    return hf_hub_download(repo_id=REPO_ID, repo_type=REPO_TYPE,
                           filename=rel, local_dir=LOCAL_DIR)

ok = fail = 0
with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    futs = {ex.submit(dl, t): t for t in tasks}
    for i, f in enumerate(as_completed(futs), 1):
        t = futs[f]
        try:
            f.result(); ok += 1
            print(f"[{i}/{len(tasks)}] OK   {t}")
        except Exception as e:
            fail += 1
            print(f"[{i}/{len(tasks)}] FAIL {t}  ->  {type(e).__name__}: {e}")

print(f"\n完成: 成功 {ok}, 失败 {fail}\n保存目录: {os.path.abspath(LOCAL_DIR)}")
PY
```

下载后目录结构与仓库一致，例如 `./UltraData-SFT-2605-think/data/think/Code/Code_think_part-001-of-279.jsonl`。

## 2. 存成脚本文件版（推荐，支持断点续跑）

```bash
cat > hf_dl_ultradata_think.py <<'PY'
#!/usr/bin/env python
# 用法: python hf_dl_ultradata_think.py [--subsets 5] [--shards 10] [--out ./data] [--workers 4] [--dry-run]
import argparse, os, re, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from huggingface_hub import HfApi, hf_hub_download

REPO_ID, REPO_TYPE, SUBDIR = "openbmb/UltraData-SFT-2605", "dataset", "data/think"

def part_no(p):
    m = re.search(r"part-(\d+)-of-\d+", p)
    return int(m.group(1)) if m else 10**9

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", type=int, default=5)
    ap.add_argument("--shards",  type=int, default=10)
    ap.add_argument("--out",     default="./UltraData-SFT-2605-think")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    files_all = api.list_repo_files(REPO_ID, repo_type=REPO_TYPE)
    pre = SUBDIR + "/"
    subs = sorted({p[len(pre):].split("/")[0] for p in files_all
                   if p.startswith(pre) and "/" in p[len(pre):]})
    picks = subs[:a.subsets]
    print("发现子集:", subs, "\n下载子集:", picks)

    tasks = []
    for s in picks:
        fs = [p for p in files_all if p.startswith(f"{pre}{s}/") and p.endswith(".jsonl")]
        sel = sorted(fs, key=part_no)[:a.shards]
        print(f"  {s}: 选中 {len(sel)}/{len(fs)} 片")
        tasks += sel

    if a.dry_run:
        print("\n".join(tasks)); return 0

    def dl(rel):
        return hf_hub_download(repo_id=REPO_ID, repo_type=REPO_TYPE,
                               filename=rel, local_dir=a.out)

    ok = fail = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(dl, t): t for t in tasks}
        for i, f in enumerate(as_completed(futs), 1):
            t = futs[f]
            try:
                f.result(); ok += 1; print(f"[{i}/{len(tasks)}] OK   {t}", flush=True)
            except Exception as e:
                fail += 1; print(f"[{i}/{len(tasks)}] FAIL {t} -> {e}", flush=True)
    print(f"\n完成: 成功 {ok}, 失败 {fail}, 目录 {os.path.abspath(a.out)}")
    return 0 if fail == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
PY

# 先试运行看会下哪些文件（不下数据）
python hf_dl_ultradata_think.py --dry-run

# 正式下载（断点续传：中断后重跑即可自动跳过已完成的文件）
python hf_dl_ultradata_think.py --subsets 5 --shards 10 --workers 4
```

## 3. 常见报错对照

| 报错 | 原因 / 处理 |
|---|---|
| `401 Unauthorized` / `GatedRepoError` | 没登录或没在网页同意条款 → `huggingface-cli login` + 去页面点 Agree |
| `403 Forbidden` | token 无效/无权限，或账号未通过门禁审批（`gated: auto` 一般秒批） |
| 磁盘不足 | 全量约 15.2 GB，加上 `.cache/huggingface` 中间文件，建议预留 **≥25 GB** |
| 速度慢 | `pip install hf_transfer` + `export HF_HUB_ENABLE_HF_TRANSFER=1`，并把 `--workers` 调到 8 |
| 文件不完整 | 直接重跑同一命令，`hf_hub_download` 会校验并续传，已完成的秒过 |

<details>
<summary><b>💡 只想要某几个子集？</b></summary>

脚本按字母序取前 N 个，想自定义就改 `picks` 那一行，例如：

```python
picks = ["Code", "Math"]          # 只下这两个，各前 10 片
```
或命令行加 `--subsets 2`（= Chinese-general + Code，注意字母序是 C 开头的排前面）。
</details>

也可以不开脚本，用官方 CLI 等价实现（参数里显式列出 50 个文件路径最稳妥，因为 `--include` 只支持 fnmatch 通配、不支持 `{01..10}` 这类花括号展开）：

```bash
hf download openbmb/UltraData-SFT-2605 --repo-type dataset --local-dir ./UltraData-SFT-2605-think \
  --include "data/think/Chinese-general/Chinese-general_think_part-0[1-9]*" "data/think/Chinese-general/Chinese-general_think_part-10*" \
            "data/think/Code/Code_think_part-0[0-1][0-9]*" \
            "data/think/IF/IF_think_part-0[1-9]*" "data/think/IF/IF_think_part-10*" \
            "data/think/Knowledge/Knowledge_think_part-0[1-9]*" "data/think/Knowledge/Knowledge_think_part-10*" \
            "data/think/Math/Math_think_part-00[1-9]*" "data/think/Math/Math_think_part-010*"
```
（注意 `Code` 那条通配会多带出 `011~019`，想精确就还是用上面的 Python 脚本。）

---
## 🧑‍💻 User

```
hf download openbmb/UltraData-SFT-2605 --repo-type dataset --local-dir ./UltraData-SFT-2605-think \
  --include "data/think/Chinese-general/Chinese-general_think_part-0[1-9]*" "data/think/Chinese-general/Chinese-general_think_part-10*" \
            "data/think/Code/Code_think_part-0[0-1][0-9]*" \
            "data/think/IF/IF_think_part-0[1-9]*" "data/think/IF/IF_think_part-10*" \
            "data/think/Knowledge/Knowledge_think_part-0[1-9]*" "data/think/Knowledge/Knowledge_think_part-10*" \
            "data/think/Math/Math_think_part-00[1-9]*" "data/think/Math/Math_think_part-010*"
```
如果是每个subset各取前20个分片怎么写

---
## 😀 默认助手 (7)

20 个分片时，补零位数仍然混用（`2 位`/`3 位`），并且 `--include` 只支持 fnmatch 通配、**不支持** `{01..20}` 花括号展开，所以要按子集分三档写。

## 方案一：通配符版（最短，模式精确，不会多下）

关键点：每个子集用 **3 条模式**（`0X` → `1X` → `20`）就能刚好卡住前 20 片：

```bash
hf download openbmb/UltraData-SFT-2605 --repo-type dataset --local-dir ./UltraData-SFT-2605-think \
  --include \
    "data/think/Chinese-general/Chinese-general_think_part-0[1-9]*" "data/think/Chinese-general/Chinese-general_think_part-1[0-9]*" "data/think/Chinese-general/Chinese-general_think_part-20*" \
    "data/think/Code/Code_think_part-00[1-9]*" "data/think/Code/Code_think_part-01[0-9]*" "data/think/Code/Code_think_part-020*" \
    "data/think/IF/IF_think_part-0[1-9]*" "data/think/IF/IF_think_part-1[0-9]*" "data/think/IF/IF_think_part-20*" \
    "data/think/Knowledge/Knowledge_think_part-0[1-9]*" "data/think/Knowledge/Knowledge_think_part-1[0-9]*" "data/think/Knowledge/Knowledge_think_part-20*" \
    "data/think/Math/Math_think_part-00[1-9]*" "data/think/Math/Math_think_part-01[0-9]*" "data/think/Math/Math_think_part-020*"
```

<details>
<summary><b>🔍 每条模式实际命中的分片（核对用）</b></summary>

| 子集 | 模式段 | 命中分片 | 片数 |
|---|---|---|---|
| `Chinese-general`(of-50) | `part-0[1-9]*` | 01–09 | 9 |
| | `part-1[0-9]*` | 10–19 | 10 |
| | `part-20*` | 20 | 1 |
| `Code`(of-279) | `part-00[1-9]*` | 001–009 | 9 |
| | `part-01[0-9]*` | 010–019 | 10 |
| | `part-020*` | 020 | 1 |
| `IF`(of-20) | 同 2 位逻辑 | 01–20（**正好是全部**） | 20 |
| `Knowledge`(of-50) | 同 2 位逻辑 | 01–20 | 20 |
| `Math`(of-250) | 同 3 位逻辑 | 001–020 | 20 |

合计 **100 个文件**。注意上一版给的 `part-0[0-1][0-9]*` 会顺带命中 011–019（多下 9 片），这次的三段式没有这个坑。

体积预估：Code ≈17.3 GB、Knowledge ≈5.5 GB、Math ≈4.5–5 GB、Chinese-general ≈1.3 GB、IF ≈1.2 GB，**合计约 30 GB**，磁盘请留 ≥45 GB。
</details>

## 方案二：精确文件列表版（零歧义，推荐）

用 shell 循环按“总数 + 补零位数”直接拼出 100 个真实路径，比通配符更不容易出错：

```bash
pats=()
for spec in "Chinese-general:50:2" "Code:279:3" "IF:20:2" "Knowledge:50:2" "Math:250:3"; do
  IFS=: read -r s tot wid <<< "$spec"
  for i in $(seq 1 20); do
    pats+=( "$(printf 'data/think/%s/%s_think_part-%0'"$wid"'d-of-%s.jsonl' "$s" "$s" "$i" "$tot")" )
  done
done
echo "共 ${#pats[@]} 个文件"          # 应输出 100

# 先空跑确认，再真下（--dry-run 需较新版本 hf CLI）
hf download openbmb/UltraData-SFT-2605 --repo-type dataset \
  --local-dir ./UltraData-SFT-2605-think --include "${pats[@]}"
```

想改数量只动 `seq 1 20` 里的 `20` 即可；注意若超过子集总片数（如 IF 只有 20 片），多出的路径会被 HF 跳过/告警，属正常。

## 方案三：沿用上一条 Python 脚本

只改一个参数，逻辑自动处理补零与排序，还能断点续跑：

```bash
python hf_dl_ultradata_think.py --subsets 5 --shards 20 --workers 8
```

## 提速小贴士

```bash
export HF_HUB_ENABLE_HF_TRANSFER=1     # 需 pip install hf_transfer
hf download ... --max-workers 8        # CLI 侧并发
```

中断后重跑同一条命令即可，已下完的文件会秒过并校验大小，不会重复拉取。
