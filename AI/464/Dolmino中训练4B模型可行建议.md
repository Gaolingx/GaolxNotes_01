# Dolmino中训练4B模型可行建议

## 🧑‍💻 User

https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-10B-1025/tree/main
这个数据集给我们4b的llm预训练模型做中训练可以吗

---
## 😀 默认助手 (7)

## 结论（先给出答案）

**数据本身没问题，但按原样使用会限制你模型的潜力，相当于把最大优势用错了地方。** 这 10B 数据原本就是 **Olmo 3 第二阶段（mid-training、annealing）的中训练数据**，正好对应你要做的事：对 4B 模型而言，10B ≈ **2.5 tokens/param**，是一个合理但偏轻的中训练预算，适合作为**学习率衰减、高温精数据阶段**或**快速消融实验**，不适合当作“再来一轮大规模预训练”。

---

<details>
<summary><b>1. 这个数据集到底是什么（先说清事实）</b></summary>

来自官方 dataset card 和目录结构：

| 项目 | 内容 |
|---|---|
| 定位 | `Dolma 3` 的精数据混合集，**Olmo 3 stage-2 annealing 用**（官方原话："10B is the size at which we ran all micro anneals for Olmo 3 stage 2 training"） |
| 规模 | 约 **10B tokens**，磁盘文件 **18.4 GB**（zstd 压缩的 jsonl 分片，`*.jsonl.zst`，单片约 21MB） |
| 语言 | **仅英文**（language: en） |
| 格式 | `data/<source>/shard_XXXXXXXX.jsonl.zst`，每行是带 `text` 字段的 JSON |
| 许可 | **ODC-By**（需要署名），官方声明“面向研究与教育用途” |
| 完整版 | `allenai/dolma3_dolmino_mix-100B-1025`（Olmo 3 7B 实际 stage-2 用的 100B，≈14 tokens/param） |

**数据源配比（100B 版官方表，10B 版是它的等比缩小版）：**

| 类别 | 主要来源 | 占比 |
|---|---|---|
| 网页 | Common Crawl (High Q.) | 22.5% |
| 网页 | STEM-Heavy Crawl | 5.0% |
| 代码 | StackEdu (FIM) / CraneCode | 10% + 10% |
| 数学 | Dolmino Math / CraneMath / MegaMatt / TinyMATH | 10.7 / 5.63 / 1.73 / 1.14% |
| 合成 QA | Reddit-to-Flashcards / Wiki-to-RCQA / Nemotron QA | 5.9 / 3.0 / 5.0% |
| 指令 | Tulu 3 SFT / Dolmino 1 Flan | 1.1 / 5.0% |
| 思考链 | QwQ / Gemini / Nemotron / OpenThoughts2 / Meta-Reasoning / OMR 等 | 合计 ≈ 8% |
| PDF | OLMOCR Science PDFs | 5.0% |

→ **典型特征**：高比例合成数据（数学、代码、QA、思考链合计约 45%）、英文主导，非常适合提升 **math、code、reasoning 和指令跟随**，几乎没有中文和长尾知识。
</details>

---

## 2. 为什么“能”和“不能”用在同一份数据上

<details>
<summary><b>✅ 适合的地方</b></summary>

1. **它就是为这件事设计的数据**：AI2 用它做 λ 级 LR 衰减阶段的 annealing，你在 4B 上做 mid-training 是同一范式。
2. **规模合适**：$10\text{B} / 4\text{B} = 2.5$ tokens/param，正好是 anneal 阶段“1–10% 预训练量”的合理区间；也够便宜地做多次消融。
3. **数据准备成本极低**：已完成清洗、去重、质量分类（AICC 学科分层），比从 Common Crawl 自己筛省几个月。
4. **算力成本可控**：一轮完整前向加反向传播约
   $$C \approx 6ND = 6 \times 4\times10^{9} \times 10^{10} = 2.4\times10^{20}\ \text{FLOPs}$$
   8 张 H100 按有效 3 PFLOPS 计算约 **21 小时**；MFU 更低也就 2 天左右。**先做小规模试跑几乎不需要额外成本。**

</details>

<details>
<summary><b>⚠️ 不适合或需要改造的地方（重点）</b></summary>

| 风险 | 说明 | 处理 |
|---|---|---|
| **英文 only** | 这是最大的风险。纯 Dolmino anneal 会**系统性地拉低中文能力**（分布迁移 + LR 衰减期不可逆） | 如果你的底座要中文，**必须按 20–40% 回放你自己的通用或中文预训练数据**，Dolmino 只占 60–80% |
| **合成数据占比过高** | 4B 容量小，思考链和 SFT 模板类数据占比过高时，容易学到“模板味”而非能力 | 4B 建议把 thinking/instruction 类降到 5–8%，上调 CC-HQ、STEM crawl、code |
| **模板污染** | `tulu_3_sft`、各类 reasoning traces 在 `text` 里带有 **Olmo 3 的 chat template 标记**（`<|im_start|>` 之类） | 要么统一改成你自己的 template 再训，要么只对这些样本做“纯续写”训练并限制触发频率，否则会和你后续 SFT 的模板冲突 |
| **FIM 数据**（`stack_edu_fim-*`，占 10%） | 用的是 **Olmo tokenizer 的 FIM 特殊 token**，你的 tokenizer 不认，会被切碎成普通字符 | 若不做 FIM 训练：**直接剔除**这 10%；若做：用你自己的 FIM token 重新构造 |
| **10B 版没有分源权重表** | card 只给了 100B 的表格；10B 是按比例抽样 | 想精确控制配比，就用 100B 版的占比自己重采样，或按目录自行统计权重 |
| **许可证 / 合规** | ODC-By 需要署名；含 **adult_content、reddit 用户内容**；且 reasoning traces 源自 GPT-4.1 / o4-mini / Gemini / R1 / QwQ 的**蒸馏** | 商用前法务确认：① ODC-By 归因 ② 上游模型 ToS 是否允许蒸馏数据商用 ③ 过滤 `adult_content` |
| **不是“更多预训练”** | 这是 annealing 数据，**高 LR 训它会明显劣化** | 必须在 LR 从预训练峰值**衰减下来的那一段**用它 |

</details>

---

## 3. 给 4B 的推荐配方

<details>
<summary><b>超参数与数据配比（可直接照抄改）</b></summary>

**训练设置**

| 参数 | 建议 | 说明 |
|---|---|---|
| 起点 checkpoint | 预训练中后期、HR 仍较高的 checkpoint | 更佳做法：**把 Mid-training 直接作为预训练最后的 LR 衰减阶段**，而不是训完再重启 |
| Token 预算 | 10B（1 epoch） | 不要重复超过 2 个 epoch；想更大就去用 100B 版 |
| Peak LR | 预训练峰值的 **5–10%**（如预训练 3e-4 → 用 **1e-5 ~ 3e-5**） | 这是最关键的一点；若沿用 3e-4 会崩 |
| 调度 | warmup 100–500 step + cosine 衰减到 peak 的 0–10% | 衰减到接近 0 才有 anneal 收益 |
| 全局 batch | 1M–4M tokens | 与预训练保持一致最稳 |
| Seq len | 先与预训练一致（4K/8K）；如需 32K+，把这 10B 里的 **尾部 1–2B** 换成你自己的长文本数据 | Dolmino 本身不是长上下文数据，别指望它扩上下文 |
| 精度/并行 | bf16 + ZeRO-2/FSDP，8×H100 起 | — |

**数据配比（用于 4B + 可能的中文需求）**

```text
60–75%  dolmino 10B（剔除 stack_edu_fim、adult_content，thinking 类降权）
20–30%  你自己的预训练数据 / 中文通用语料（回放，防遗忘）
 0–10%  你的领域数据 / 长文本数据
```

**实践节奏建议**

1. **第 0 步（几乎免费）**：从 10B 里抽样 **1B** 做一次 4B 上的消融，对比“只做 LR 衰减（不加精数据）”的基线。趋势对了再上全量。
2. **第 1 步**：全量 10B anneal，LR 衰减到 0，同时逐 checkpoint 跑评测。
3. **第 2 步**：如果目标需要更强推理，再叠加 SFT/RL；不要期待 mid-training 直接带来对齐效果。

</details>

---

## 4. 怎么读这份数据（踩坑最少的方式）

```python
# 推荐：按 config 分开加载，方便自己控制配比
from datasets import load_dataset

ds = load_dataset(
    "allenai/dolma3_dolmino_mix-10B-1025",
    "cranemath",              # 见 dataset card 里的 configs 列表
    split="train",
    streaming=True,           # 18.4GB，本地不够就先 stream
)
for ex in ds:
    print(ex.keys())          # 通常是 {"text": ..., "id": ..., ...}
    print(ex["text"][:300])
    break
```

- 若 `datasets` 解不了 `.jsonl.zst`，用 `hf download allenai/dolma3_dolmino_mix-10B-1025 --repo-type dataset --local-dir ./dolmino`，然后 `zstandard` 流式解压 + 自己 tokenize（也更适合做打包）。
- **打包时在每个文档之间插入 EOS，不要跨文档 attention**；每源保留 `source` 标签，方便后面动态调权。
- 拿到手先做三件事：① 统计各源实际 token 数（确认权重是否符合预期）② 抽 200 条各类样本做人工检查 ③ 用你的评测集做 contamination 检查。

---

## 一句话回答你

**可以，而且它是目前公开数据里最适合做 mid-training 的精数据包之一；但请不要原样训：降低 LR 到预训练峰值的 5–10%，删掉 FIM 数据，回放 20–30% 你自己的数据（尤其要保留中文），把思考链类降权到 5–8%，然后把它当作预训练最后的学习率衰减段来用。** 如果你的底座是纯英文、且主要想要 math/code/推理，那这 10B 基本可以直接上；如果底座要中文，直接用会掉中文。
