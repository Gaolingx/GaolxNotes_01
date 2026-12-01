# MixtureVitae预训练数据评测

## 🧑‍💻 User

https://huggingface.co/datasets/ontocord/MixtureVitae-v1
这个数据集拿来预训练怎么样

---
## 😀 默认助手 (7)

我先把这个数据集卡片的详细信息拉下来看看。

## 先说结论

**它是一个“数据配方思路”比“数据本身”更值钱的数据集。** 值得下载试用，但不建议无脑当作通用预训练语料直接使用。

它的定位非常明确：**以宽松许可数据为主，但在预训练阶段就混入大量合成指令与推理数据**（$178$B / $422$B ≈ $42\%$），因此数学、代码和 MMLU 上的表现明显强于同规模 web 语料，但**常识、世界知识、长文本叙事和多语言（尤其是中文）偏弱**。

一句话：**适合小模型（≤3B）作为单个数据集的预训练配方，也适合大模型作为 mid-training / annealing 阶段的高密度推理数据；不适合直接当作中文通用大模型的唯一预训练语料。**

---

## 它到底是什么

| 项目 | 数值 |
|---|---|
| 论文 | arXiv 2509.25531（Ontocord / LAION / Open-Sci） |
| 总量 | $422$B tokens，$59.9$M 行，$494$ GB（压缩后），原始文本约 $2$ TB |
| 许可 | 仓库 ODC-BY，但**分三个风险 tier** |
| 结构 | 每行 = 若干篇文档用 `<|endoftext|>` 拼接，两列：`text` + `metadata`（逐篇的 source/domain/lang 溯源） |
| 训练验证规模 | 130M / 400M / 1.3B / 1.7B，50B 与 300B token 预算 |

### 实际体积分布（我按仓库文件算出来的，和论文自报的 token 数能对上）

| 子集 | 压缩体积 | 大致 token |
|---|---|---|
| `synthetic_instruct` | 178.8 GB | ~180B |
| `science_tech`（arxiv/peS2o/pubmed/专利） | 73.1 GB | ~77B |
| `wiki`（含 multi-wiki） | 55.6 GB | ~59B |
| `nemo_maga`（Nemotron-CC + MagaCorpus 重写） | 37.8 GB | ~40B |
| `stackexchange` | 32.3 GB | ~34B |
| `fineweb` | 30.7 GB | ~32B |
| `software`（The Stack v1） | 29.5 GB | ~31B |
| `law` | 28.3 GB | ~30B |
| `formatted_text` | 15.0 GB | ~16B |
| `youtube` | 9.4 GB | ~10B |
| `math` / `news` / `business` | 3.7 GB | ~4B |

**注意：真正的“网页文本”只有约 $34$B tokens（8%）**，The Stack 代码约 $12.6\%$，SEC/arXiv/PubMed/专利等高质量长文档占大头。它的目标是做“合规性最强的 reasoning 语料”，而不是替代 FineWeb。

---

## 值得肯定的地方

1. **在同等预算下，它比其它宽松许可数据集好一个档次**，而且差距随模型变大而扩大；1.7B/300B 设置下平均分 $0.56$，追平 DCLM（$0.56$）、超过 FineWeb-Edu（$0.55$）。
2. **数学和代码相关表现很强**：GSM8K $0.53$、HumanEval $0.32$、MBPP $0.38$——同一架构下 DCLM/FineWeb/Nemotron 全部接近随机（$0.02$–$0.06$）。
3. **去污染做得比较扎实**：13-gram 全量扫描，在去污染测试集上 GSM8K $0.54$ vs 原始 $0.53$，并且把污染 shard 整个删掉重训，曲线几乎不变。这一点很多数据集都没做。
4. **消融证明“指令数据是主要贡献”**：去掉 Instructions 后 GSM8K 从 $0.47$ 掉到 $0.03$，这验证了在预训练阶段加入 reasoning 数据有真实收益，并非靠数据泄漏。
5. **`metadata` 逐文档记录来源**，能按 source / domain / lang 过滤，工程上比“一个巨大的混合文件”友好很多。

---

## 需要注意的坑（这部分更重要）

<details>
<summary><b>1. 它并非“完全合规”</b></summary>

- **The Stack v1 是 OpenRAIL-M**，带 downstream use restriction，严格来说**不是**宽松许可。占 $12.6\%$。
- **wiki / stackexchange 是 CC-BY-SA**，属于 copyleft（传染性），和“permissive-first”的说法有出入。
- **Tier 2(b) 约 $4\%$** 的合成数据的生成模型是 Llama 系 / OpenAI API，种子来源也不可完全审计。
- 论文自己也写了 “Not 100% free of legal risk”。

👉 如果你的目的就是**法律干净**，需要用 `metadata.source` 把 Stack、stackexchange、Tier2(b) 那批剔掉再训，别直接用整包。
</details>

<details>
<summary><b>2. 知识面和常识会被牺牲</b></summary>

论文明确说了：**英文维基的影视、体育赛事、在世人物传记（BLP）全部被删掉**，以降低记忆风险。加上网页数据只有 $34$B，后果是：

- LAMBADA $0.48$ vs DCLM $0.65$、HellaSwag $0.54$ vs $0.67$、PIQA $0.70$ vs $0.76$、OpenBookQA $0.35$ vs FineWeb $0.42$。
- 实体知识、时政、流行文化、长叙事能力都会弱。

**换句话说，它是“会做题但不太博学”的语料。**
</details>

<details>
<summary><b>3. 合成数据占比 42%，重复采样后收益会递减</b></summary>

178B 合成指令和推理数据在 1 epoch 是资产，训到 2T tokens 就要重复 5 遍，此时**推理和数学子集会严重重复**（尤其 `glaiveai-reasoning` 有 9 个 shard、`nemo_science_math` 单个文件 12GB）。合成数据重复训练的边际收益下降很快，甚至会出现模板化和风格坍缩。

**论文只在 ≤1.7B / ≤300B tokens 上验证过**，7B+ 与多 epoch 下的表现完全没有证据，请视为未验证区间。
</details>

<details>
<summary><b>4. 疑似存在跨目录重复</b></summary>

`data/nemo_maga/stackexchange_{0,1}.jsonl.gz`（9.97 + 5.17 GB）和 `data/stackexchange/stackexchange-{0,1,2,3}`（32.3 GB）很可能是同一批 StackExchange 的两种处理版本。论文也承认**只做 intra-dataset 精确去重，没有跨数据集 fuzzy 去重**。

👉 建议自己跑一遍 MinHash-LSH，尤其在 `wiki` / `stackexchange` / `nemo_maga` 之间。
</details>

<details>
<summary><b>5. 工程上的实际成本</b></summary>

- `.jsonl.gz` **不可随机 seek**，单个文件最大 12 GB。`datasets` 的 streaming 勉强能用，但正规做法是：全量下载 494 GB → 解压 ~2 TB → 按 `<|endoftext|>` 重新切分成文档 → 重新分片 → 用自己的 tokenizer 编码成 `.bin` / parquet。
- **必须自己切 `<|endoftext|>`**：一行里的多篇文档是被拼在一起的，如果你把整行当一个样本并只加一个 EOS，模型学不到文档边界 → 长文能力会被破坏。
- 单行平均 ~25 KB（10k–44k 字符），**行内长度方差很大**，直接按行做 batch 会很难看，必须先 pack 到定长。
- 部分数据用了 `<think>` / `</think>`，如果沿用会撞上你的 tokenizer，要提前决定加不加 special token。
- 论文用的是 GPT-NeoX-20B tokenizer（vocab 50k），这相当老。你换 tokenizer 没问题（纯文本），但**换 tokenizer 后论文里“422B tokens”这个数字就不能直接照搬**。
</details>

<details>
<summary><b>6. 生态验证偏薄</b></summary>

月下载约 1.3k，18 likes，3 条讨论（其中一条是 bot 的 parquet 转换）。论文说 checkpoint 和训练日志“后续发布”，也就是说**没有可复现的开源权重供对照**。这类新数据集最常见的坑是“论文数字来自精心调过的 recipe，你自己跑达不到”。
</details>

---

## 分场景建议

| 你的场景 | 建议 | 理由 |
|---|---|---|
| 从零训练 100M–3B 小模型，目标数学和代码 | ✅ **直接用**，甚至单独一个数据集够 | 这是论文唯一验证过的区间，收益最大 |
| 7B+ 通用模型的核心预训练语料 | ⚠️ **当配菜，占 20%–40%** | 缺世界知识和常识；42% 合成比例在大模型上容易过度拟合格式 |
| 7B+ 的 mid-training / annealing（最后 100–300B tokens） | ✅✅ **很适合** | 正是“预训练阶段加入推理数据”最成熟的用法，还能省下后期 SFT 部分工作量 |
| 中文 / 多语言模型 | ❌ 只能占 5%–10% | 英文主导，中文占比很低；multi-wiki / multi-youtube 那点量不够 |
| 只想要法律最干净的语料 | ⚠️ 需要过滤后使用 | 剔除 The Stack、stackexchange、Tier 2(b) 后大概剩 350B 左右 |
| 纯指令微调 SFT | ❌ 不要 | 已经 pack 成预训练样本，混了 `<\|endoftext\|>` 和 think 标签，直接拿来 SFT 会很糟 |

### 我的推荐组合

- **中文为主**：中文网页/书籍/百科（如 Chinese-FineWeb-Edu、SkyPile、WuDao、中文维基）+ 英文 FineWeb-Edu/DCLM 补世界知识 + **MixtureVitae 占 15%–25%** 专门补推理和代码密度。
- **纯英文小模型**：MixtureVitae 打底 + Nemotron-CC-HQ 或 DCLM 补 $20\%$–$30\%$ 的一般网页，补回 LAMBADA/HellaSwag 那部分短板。
- **如果你的目标是复现论文数字**：老老实实用 open-sci-ref 的架构和超参（130M–1.7B、50B/300B），否则对比没有意义。

---

## 如果决定使用，最小的接入流程

```python
# 1) 流式拉取 + 按 <|endoftext|> 重新切分成文档级样本
from datasets import load_dataset
import json

ds = load_dataset("ontocord/MixtureVitae-v1", split="train", streaming=True)
EOS = "<|endoftext|>"

for row in ds:
    # metadata 是逐文档的 list[str]（JSON 字符串），长度与切分后的 doc 数对应
    metas = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else row["metadata"]
    docs = row["text"].split(EOS)
    for d, m in zip(docs, metas):
        src = json.loads(m)["source"]
        if src.startswith("software") or "stackexchange" in src:  # 例如排除 OpenRAIL / copyleft
            continue
        yield {"text": d.strip(), **json.loads(m)}
```

关键三步：
1. **按 `<|endoftext|>` 切文档**，不要整行当样本。
2. **按 `metadata.source` 过滤**，把不想要的许可层级剔掉（这是它相对别的混合语料最大的优势）。
3. **自己重跑一遍 dedup**（MinHash-LSH 或按 URL + 前 N 字符哈希），尤其在 wiki、stackexchange、nemo_maga 之间。

---

**总评：8/10 的思路，7/10 的数据，6/10 的即用性。** 想省事照搬、中文项目直接上、或指望它替代 FineWeb/DCLM 做通用底座，都是会踩坑的用法；反过来，把它当“推理密度补充配方”或小模型专用配方，是同类开源数据集里目前性价比很高的选择。
