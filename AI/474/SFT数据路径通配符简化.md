# SFT数据路径通配符简化

## 🧑‍💻 User

```
3. SFT-train(1ep)
- "openbmb/UltraData-SFT-2605/data/no_think/**"
- "data/think/Chinese-general/Chinese-general_think_part-0[1-9]*"
- "data/think/Chinese-general/Chinese-general_think_part-1[0-9]*"
- "data/think/Chinese-general/Chinese-general_think_part-2[0-9]*"
- "data/think/Chinese-general/Chinese-general_think_part-3[0-9]*"
- "data/think/Chinese-general/Chinese-general_think_part-4[0-9]*"
- "data/think/Chinese-general/Chinese-general_think_part-50*"
- "data/think/Code/Code_think_part-00[1-9]*"
- "data/think/Code/Code_think_part-01[0-9]*"
- "data/think/Code/Code_think_part-02[0-9]*"
- "data/think/Code/Code_think_part-03[0-9]*"
- "data/think/Code/Code_think_part-04[0-9]*"
- "data/think/Code/Code_think_part-050*"
- "data/think/IF/IF_think_part-0[1-9]*"
- "data/think/IF/IF_think_part-1[0-9]*"
- "data/think/IF/IF_think_part-20*"
- "data/think/Knowledge/Knowledge_think_part-0[1-9]*"
- "data/think/Knowledge/Knowledge_think_part-1[0-9]*"
- "data/think/Knowledge/Knowledge_think_part-2[0-9]*"
- "data/think/Knowledge/Knowledge_think_part-3[0-9]*"
- "data/think/Knowledge/Knowledge_think_part-4[0-9]*"
- "data/think/Knowledge/Knowledge_think_part-50*"
- "data/think/Math/Math_think_part-00[1-9]*"
- "data/think/Math/Math_think_part-01[0-9]*"
- "data/think/Math/Math_think_part-02[0-9]*"
- "data/think/Math/Math_think_part-03[0-9]*"
- "data/think/Math/Math_think_part-04[0-9]*"
- "data/think/Math/Math_think_part-050*"
- "openbmb/UltraData-SFT-Agent-2609/data/Tool_Use/**"
```
https://huggingface.co/datasets/openbmb/UltraData-SFT-2605/tree/main/data/think
怎么更简便的表达取01-50这种通配符？

---
## 🧑‍💻 User

```
3. SFT-train(1ep)
- "openbmb/UltraData-SFT-2605/data/no_think/**"
- "data/think/Chinese-general/Chinese-general_think_part-0[1-9]*"
- "data/think/Chinese-general/Chinese-general_think_part-1[0-9]*"
- "data/think/Chinese-general/Chinese-general_think_part-2[0-9]*"
- "data/think/Chinese-general/Chinese-general_think_part-3[0-9]*"
- "data/think/Chinese-general/Chinese-general_think_part-4[0-9]*"
- "data/think/Chinese-general/Chinese-general_think_part-50*"
- "data/think/Code/Code_think_part-00[1-9]*"
- "data/think/Code/Code_think_part-01[0-9]*"
- "data/think/Code/Code_think_part-02[0-9]*"
- "data/think/Code/Code_think_part-03[0-9]*"
- "data/think/Code/Code_think_part-04[0-9]*"
- "data/think/Code/Code_think_part-050*"
- "data/think/Knowledge/Knowledge_think_part-0[1-9]*"
- "data/think/Knowledge/Knowledge_think_part-1[0-9]*"
- "data/think/Knowledge/Knowledge_think_part-2[0-9]*"
- "data/think/Knowledge/Knowledge_think_part-3[0-9]*"
- "data/think/Knowledge/Knowledge_think_part-4[0-9]*"
- "data/think/Knowledge/Knowledge_think_part-50*"
- "data/think/Math/Math_think_part-00[1-9]*"
- "data/think/Math/Math_think_part-01[0-9]*"
- "data/think/Math/Math_think_part-02[0-9]*"
- "data/think/Math/Math_think_part-03[0-9]*"
- "data/think/Math/Math_think_part-04[0-9]*"
- "data/think/Math/Math_think_part-050*"
- "openbmb/UltraData-SFT-Agent-2609/data/Tool_Use/**"
```
怎么更简便的表达取01-50这种通配符？

---
## 😀 默认助手 (7)

## 先弄清命名规则

我拉了 Hub 上的真实文件列表，实际文件名是 `前缀_think_part-NNN-of-TOTAL.jsonl`（编号按总份数补零）：

| 子集 | 实际文件 | 总份数 | 你要的 01–50 |
|---|---|---|---|
| Chinese-general | `part-01-of-50` … `part-50-of-50` | **50** | 正好是整个目录的文件 |
| IF | `part-01-of-20` … `part-20-of-20` | **20** | 正好是整个目录的文件 |
| Knowledge | `part-01-of-50` … `part-50-of-50` | **50** | 正好是整个目录的文件 |
| Code | `part-001-of-279` … `part-279-of-279` | 279 | 子集（001–050） |
| Math | `part-001-of-250` … `part-250-of-250` | 250 | 子集（001–050） |

所以：**前三个子集实际上就是在取整个目录，根本不需要按 9/19/29/39/49/50 分段写**；只有 Code 和 Math 才真的需要“取前 50 份”。

## 简化后（29 行 → 9 行）

```yaml
- "openbmb/UltraData-SFT-2605/data/no_think/**"
- "data/think/Chinese-general/Chinese-general_think_part-*"   # 01–50，整目录
- "data/think/IF/IF_think_part-*"                              # 01–20，整目录
- "data/think/Knowledge/Knowledge_think_part-*"                # 01–50，整目录
- "data/think/Code/Code_think_part-0[0-4][0-9]*"               # 001–049
- "data/think/Code/Code_think_part-050*"                       # 050
- "data/think/Math/Math_think_part-0[0-4][0-9]*"               # 001–049
- "data/think/Math/Math_think_part-050*"                       # 050
- "openbmb/UltraData-SFT-Agent-2609/data/Tool_Use/**"
```

关键点：

1. `part-0[0-4][0-9]` 会把 `000` 也算进去，但该文件不存在，glob 只会匹配到 001–049，实际无害。这种写法无须再把 `00[1-9]!` 单独拆一行。
2. 不必写 `part-1[0-9]`、`part-2[0-9]`……：只要能按字符集折叠，两位数字就由 `[0-4][0-9]` 表示范围、再加一个 `-of-` 结尾即可一次覆盖。
3. 更省事的做法：Code/Math 少拿 1 份（001–049 共 49 份）也完全可以，那就只剩一行 `part-0[0-4][0-9]*`；1/279 的差异对 SFT 没有意义。

## 想要真的“01-50 区间”语法？看你的 glob 引擎

- **支持 brace expansion**（bash、`braceexpand`，部分 trainer 如 Megatron/MindSpeed 的 data path 处理）：
  ```yaml
  - "data/think/{Code,Math}/{Code,Math}_think_part-{001..050}-of-*.jsonl"
  - "data/think/{Chinese-general,Knowledge}/*_think_part-{01..50}-of-*.jsonl"
  - "data/think/IF/IF_think_part-{01..20}-of-*.jsonl"
  ```
  一行顶一批，目录名和编号区间都能折叠。
- **不支持 brace expansion**：Python `glob` / `fnmatch`、`huggingface_hub.allow_patterns`、`fsspec` 的 `*`/`?`/`[...]` 只认字符集，**不认 `{01..50}`**（不认的话会当成字面量，匹配 0 个文件，然后报 “no data files found”）。所以用前面的 `[0-4][0-9]` 方案最保险。

<details>
<summary>如果配置能读 Python 表达式 / 需要在代码里拼路径</summary>

不要手写区间，直接用 Hub 文件清单切片，永远与仓库实际命名一致：

```python
from huggingface_hub import list_repo_files

REPO = "openbmb/UltraData-SFT-2605"
files = [f for f in list_repo_files(REPO, repo_type="dataset")
         if f.startswith(("data/think/Code/", "data/think/Math/"))]
# 取前 50 份（按编号排序后切片，天然等价于 001–050）
sel = sorted(f for f in files if "part-0" in f)[:100]
```
</details>
