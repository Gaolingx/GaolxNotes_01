# 检查SFT训练数据通配符与分片数量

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
检查当前通配符编写是否正确，每个子集取top50个，共几个分片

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
检查当前通配符编写是否正确，共几个分片

---
## 😀 默认助手 (7)

## 核对结论（先给结论）

- **think 侧 26 条通配符全部正确**，每条都能精确命中对应分片，没有误匹配，每个子集合计 50 片（IF 只有 20 片）。
- **`data/no_think/**` 这一条不正确**：它会递归地匹配并包含全部 **855** 个分片，而不是“每个子集取 top 50”，并且额外包含 think 侧没有的 `Multi-lang-*` 两个子集。
- **Tool_Use 只有 9 片**，`**` 可以匹配，但“top50”无从谈起。
- 按当前写法实际加载 **1084 片**；若按“每个子集 top 50”修正，应为 **549 片**。

---

## 一、仓库实际结构（核对依据）

我逐目录拉取了 HF 文件列表，实际命名规则如下（`-of-N` 后缀是关键）：

| 类别 | 子集 | 文件总数 | 文件名模板 | 序号位数 |
|---|---|---|---|---|
| think | Chinese-general | 50 | `Chinese-general_think_part-NN-of-50.jsonl` | 2 位 |
| think | Code | **279** | `Code_think_part-NNN-of-279.jsonl` | 3 位 |
| think | IF | **20** | `IF_think_part-NN-of-20.jsonl` | 2 位 |
| think | Knowledge | 50 | `Knowledge_think_part-NN-of-50.jsonl` | 2 位 |
| think | Math | **250** | `Math_think_part-NNN-of-250.jsonl` | 3 位 |
| no_think | Chinese-general | 50 | `Chinese-general_no_think_part-NN-of-50.jsonl` | 2 位 |
| no_think | Code | **300** | `Code_no_think_part-NNN-of-300.jsonl` | 3 位 |
| no_think | IF | **20** | `IF_no_think_part-NN-of-20.jsonl` | 2 位 |
| no_think | Knowledge | **80** | `Knowledge_no_think_part-NN-of-80.jsonl` | 2 位 |
| no_think | Math | **300** | `Math_no_think_part-NNN-of-300.jsonl` | 3 位 |
| no_think | Multi-lang-Knowledge | 50 | `Multi-lang-Knowledge_no_think_part-NN-of-50.jsonl` | 2 位 |
| no_think | Multi-lang-Math | **55** | `Multi-lang-Math_no_think_part-NN-of-55.jsonl` | 2 位 |
| Agent | Tool_Use | **9** | `Tool_Use_part-N-of-9.jsonl` | **1 位** |

> 注意：同一个子集在 think 与 no_think 下的**总片数不同**（如 Code 是 279 对 300）。因为你所有 pattern 都以 `*` 结尾，`-of-N` 会被 `*` 吃掉，所以**不需要**改数字，这一点处理得没错。

---

## 二、think 侧逐条校验（全部正确）

| 子集 | 通配符 | 实际匹配分片 | 命中数 |
|---|---|---|---|
| Chinese-general | `part-0[1-9]*` → `part-50*`（6 条） | 01–50 | **50** ✅ |
| Code | `part-00[1-9]*` → `part-050*`（6 条） | 001–050 | **50** ✅ |
| IF | `part-0[1-9]*`、`part-1[0-9]*`、`part-20*`（3 条） | 01–20 | **20** ⚠️（只有 20 片） |
| Knowledge | `part-0[1-9]*` → `part-50*`（6 条） | 01–50 | **50** ✅ |
| Math | `part-00[1-9]*` → `part-050*`（6 条） | 001–050 | **50** ✅ |

**校验要点（均通过）：**

- `part-0[1-9]` 与 `part-1[0-9]` 不会互相遮蔽（`part-01` 与 `part-1x` 首字符不同）。
- 3 位序号的 Code / Math 使用了 `0[1-9]` 与 `1[0-9]` 的三位写法，**没有**误用 2 位模板，正确。
- `part-50*` / `part-050*` 只命中最后一片，没有越界到 279、250 之外。

<details>
<summary>⚠️ IF 的“50 片”目标本身达不到（点开看说明）</summary>

IF 全库只有 20 个分片，你的 3 条 pattern 已经把所有 20 片包含进来了，属于“取满”。所以每个子集 top50 的假设在这里不成立：**IF 贡献 20 片，不是 50 片**。如果希望 IF 与其他子集等量（按 token 而非片数），需要改为重复采样或加权，单靠 glob 无法解决。

</details>

---

## 三、问题所在：`"openbmb/UltraData-SFT-2605/data/no_think/**"`

这一个通配符替换掉了本该有的 7 组子集 pattern，后果：

| 后果 | 说明 |
|---|---|
| **不是 top50** | 递归匹配全部 $50+300+20+80+300+50+55=855$ 片 |
| **多出两个子集** | 包含 `Multi-lang-Knowledge`(50) 和 `Multi-lang-Math`(55)，think 侧完全没有对应项，数据配比失衡 |
| **Code/Math 从 50 片暴涨到 300 片** | no_think 相对 think 的占比从 1:1 变成 6:1 |
| **`**` 语义依赖实现** | 部分 loader（bash glob 未开 `globstar`、简单 `pathlib.glob` 单层）下 `**` 只匹配一层子目录，会匹配到 **0 个文件**而不是 855 个，这是最危险的隐性故障 |

<details>
<summary>✅ 修正后的 no_think 写法（每子集 top50）</summary>

```yaml
# ---- no_think：Chinese-general (50/50) ----
- "data/no_think/Chinese-general/Chinese-general_no_think_part-0[1-9]*"
- "data/no_think/Chinese-general/Chinese-general_no_think_part-1[0-9]*"
- "data/no_think/Chinese-general/Chinese-general_no_think_part-2[0-9]*"
- "data/no_think/Chinese-general/Chinese-general_no_think_part-3[0-9]*"
- "data/no_think/Chinese-general/Chinese-general_no_think_part-4[0-9]*"
- "data/no_think/Chinese-general/Chinese-general_no_think_part-50*"
# ---- no_think：Code (300，取前 50，3 位序号) ----
- "data/no_think/Code/Code_no_think_part-00[1-9]*"
- "data/no_think/Code/Code_no_think_part-01[0-9]*"
- "data/no_think/Code/Code_no_think_part-02[0-9]*"
- "data/no_think/Code/Code_no_think_part-03[0-9]*"
- "data/no_think/Code/Code_no_think_part-04[0-9]*"
- "data/no_think/Code/Code_no_think_part-050*"
# ---- no_think：IF (20，全取) ----
- "data/no_think/IF/IF_no_think_part-0[1-9]*"
- "data/no_think/IF/IF_no_think_part-1[0-9]*"
- "data/no_think/IF/IF_no_think_part-20*"
# ---- no_think：Knowledge (80，取前 50) ----
- "data/no_think/Knowledge/Knowledge_no_think_part-0[1-9]*"
- "data/no_think/Knowledge/Knowledge_no_think_part-1[0-9]*"
- "data/no_think/Knowledge/Knowledge_no_think_part-2[0-9]*"
- "data/no_think/Knowledge/Knowledge_no_think_part-3[0-9]*"
- "data/no_think/Knowledge/Knowledge_no_think_part-4[0-9]*"
- "data/no_think/Knowledge/Knowledge_no_think_part-50*"
# ---- no_think：Math (300，取前 50，3 位序号) ----
- "data/no_think/Math/Math_no_think_part-00[1-9]*"
- "data/no_think/Math/Math_no_think_part-01[0-9]*"
- "data/no_think/Math/Math_no_think_part-02[0-9]*"
- "data/no_think/Math/Math_no_think_part-03[0-9]*"
- "data/no_think/Math/Math_no_think_part-04[0-9]*"
- "data/no_think/Math/Math_no_think_part-050*"
# ---- no_think：Multi-lang-Knowledge (50/50) ----
- "data/no_think/Multi-lang-Knowledge/Multi-lang-Knowledge_no_think_part-0[1-9]*"
- "data/no_think/Multi-lang-Knowledge/Multi-lang-Knowledge_no_think_part-1[0-9]*"
- "data/no_think/Multi-lang-Knowledge/Multi-lang-Knowledge_no_think_part-2[0-9]*"
- "data/no_think/Multi-lang-Knowledge/Multi-lang-Knowledge_no_think_part-3[0-9]*"
- "data/no_think/Multi-lang-Knowledge/Multi-lang-Knowledge_no_think_part-4[0-9]*"
- "data/no_think/Multi-lang-Knowledge/Multi-lang-Knowledge_no_think_part-50*"
# ---- no_think：Multi-lang-Math (55，取前 50) ----
- "data/no_think/Multi-lang-Math/Multi-lang-Math_no_think_part-0[1-9]*"
- "data/no_think/Multi-lang-Math/Multi-lang-Math_no_think_part-1[0-9]*"
- "data/no_think/Multi-lang-Math/Multi-lang-Math_no_think_part-2[0-9]*"
- "data/no_think/Multi-lang-Math/Multi-lang-Math_no_think_part-3[0-9]*"
- "data/no_think/Multi-lang-Math/Multi-lang-Math_no_think_part-4[0-9]*"
- "data/no_think/Multi-lang-Math/Multi-lang-Math_no_think_part-50*"
```

如果**确实**想全量取 no_think，请把 `**` 写成更安全的显式形式：

```yaml
- "data/no_think/*/*.jsonl"
```

`*/*` 的语义在所有 glob 实现下都一致，不会出现“匹配到 0 个文件”的隐性故障。

</details>

---

## 四、Tool_Use

`openbmb/UltraData-SFT-Agent-2609/data/Tool_Use/**`

- 该目录共 **9 个分片**：`Tool_Use_part-1-of-9.jsonl` … `Tool_Use_part-9-of-9.jsonl`
- 序号是 **1 位**（不是你惯用的 2/3 位），所以 `part-0X` 系列模板**会全部匹配失败**——你用 `**` 绕开了这个隐患，结果正确。
- 单文件体积差异极大：最小 67 MB，最大 **1.01 GB**（`part-6`），9 片合计约 **3.7 GB**。
- ⚠️ 顺带确认：这是 **`UltraData-SFT-Agent-2609`**（2609），与主数据集 **2605** 是两个不同仓库，若非有意混用请复核。

---

## 五、分片总数

### A. 按你**当前写法**的实际加载量

| 部分 | 分片数 |
|---|---|
| think 侧 5 个子集 | $50+50+20+50+50 = 220$ |
| `no_think/**` 递归全量 | $50+300+20+80+300+50+55 = 855$ |
| `Tool_Use/**` | $9$ |
| **合计** | **$220+855+9 = 1084$ 片** |

### B. 按“**每个子集 top 50**”修正后

| 部分 | 分片数 | 明细 |
|---|---|---|
| think | $220$ | 50 / 50 / **20** / 50 / 50 |
| no_think | $320$ | 50 / 50 / **20** / 50 / 50 / 50 / 50 |
| Tool_Use | $9$ | 目录内只有 9 片 |
| **合计** | **$549$ 片** | — |

> 两个“卡在 50 以下”的子集：`think/IF` 和 `no_think/IF` 各只有 **20** 片。所以“每子集 50”的实际总量上限就是 $549$，除非对 IF 做重复采样。

<details>
<summary>⚠️ 另一个容易被忽略的点：50 片 ≠ 等量 token</summary>

各子集**单片体积差 4–8 倍**，按“同等片数”采样等于按体积隐式加权：

| 子集 | 单片典型体积 | 取 50 片约 |
|---|---|---|
| think/Chinese-general | ~66 MB | ~3.3 GB |
| think/Code | ~380–580 MB | ~20–25 GB |
| think/IF | ~65 MB（20 片） | ~1.3 GB |
| think/Knowledge | ~278 MB | ~13.9 GB |
| think/Math | ~340 MB | ~17 GB |
| no_think/Code | ~29 MB | ~1.5 GB |
| no_think/Math | ~68 MB | ~3.4 GB |
| no_think/Multi-lang-Knowledge | ~105 MB | ~5.3 GB |

也就是说 think 侧约 **55–60 GB**、no_think 全量约 **39 GB**，其中 `think/Code` 一家就占了 think 侧近一半。若目标是**配比均衡**，应按 token/样本数而非分片数配额；若目标是**总步数控制**，当前写法（1084 片）会让 no_think 语料量级压过 think，需确认这是否符合预期。

另外，“top 50”取的是**序号最小的 50 片**，只有在官方分片前已做全局 shuffle 的前提下才等价于随机采样，建议抽查 `part-001` 与 `part-279` 的样本分布确认。

</details>
