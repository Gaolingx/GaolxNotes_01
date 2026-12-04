# 4B MoE 300B 预训练数据配比建议

## 🧑‍💻 User

我的300bt for 4bmoe模型预训练打算这么混数据集
1. ​https://huggingface.co/datasets/openbmb/Ultra-FineWeb-L3 取zh/en的multi style
2. ​https://huggingface.co/datasets/HuggingFaceFW/finepdfs_50BT-dclm_30BT-fineweb_edu_20BT 全集
均匀采样话，这样我们就有了164+82+100 bt数据，已经很多了
不知道要不要再补点代码和多语言的数据
我的观点就是就是数据不够可以稍微增加一点textbook数据的占比 但是不能直接把web语料干掉 不然泛化会崩
主要是我的base还是希望偏刷mmlu那种 stem靠后训练微调
因为moe的特点不就是知识密集型任务强吗
可以靠有限的compute flops换更大的容量来着
而且我本来已经1:3线性了 说实话我都没做过相比纯mla会掉点多少（这个消融我后面有空研究下
逻辑推理可能我的模型架构也不擅长

---
## 😀 默认助手 (7)

我先把这两个数据集的真实情况核实了一遍，发现有一个关键问题值得先说明，因为它会影响你对数据配比的整体判断。

## 先说结论

1. **在很长一段时间内，你的问题并不在于“数据不够”**。按 300B 预算计算，346B 语料基本是 $\approx 0.87$ epoch，没有重复问题。真正的问题在于**数据的 domain 维度过于单一，几乎只有“中英散文”这一类**：代码占比 0%、数学占比 0%、非中英多语言占比 0%、教材/百科独立源占比 0%。
2. **`Ultra-FineWeb-L3-Multi-Style` 是合成改写数据，官方定位是 decay phase 数据**（MiniCPM5-1B 就是拿它做退火）。拿 246B 直接当主干预训练的 82%，属于超出官方设计用途的使用，因此需要控制占比。
3. **你不需要通过压缩 web 来增加 textbook 占比**。`finepdfs` 那 50B 占用 29% 预算，这里才是最适合缩减的地方；再结合 46B 的剩余预算，就足以补上 code、math、textbook 和多语言数据，同时**完全不动 164+82**。
4. 你的判断“但不要把 web 数据全部去掉”是对的，而且对你这个 4B MoE 来说，这一点比你想的更重要，原因见第二节。

---

## 一、必须先确认的三件事

<details>
<summary><b>1. Multi-Style 的 164B 和 82B 是否已经把同一篇原文改写了 4 遍</b></summary>

官方表格（MiniCPM5 tokenizer）：

| 配置 | 文档数 | Tokens |
|---|---|---|
| en-QA | 320.1M | 245B |
| en-Multi-Style | 378.1M | 164B |
| zh-QA | 156.6M | 118B |
| zh-Multi-Style | 203.7M | 82B |

card 里写的是“把单一来源 web 内容改写为**多种**风格（encyclopedia / textbook / blog / abstract）”。如果原始做法是每篇文档展开成 4 条，那么 en-Multi-Style 实际只覆盖约 41B 唯一原文。你把它全部放进 300B 预算，意味着**同一批知识被以 4 种说法重复了约 7 遍**。由于这是语义级重复，它不像逐字重复那样可以被“4 epoch 内无害”的经验法则保护。

验证方法很简单：`uid` 是 uuid，无法按 doc id 聚合，改成用 content 的 simhash/MinHash 在 100 万条样本上统计一下“近重复率”，或者直接看 `style` 字段是否只有一个取值（我在 viewer 里看到只有 `multi_style` 一个 class，说明**行级并没有标注具体风格**）。花半天时间做这个统计，比后面 300B 训练跑了两个星期才发现效果不好划算得多。

</details>

<details>
<summary><b>2. 三个源全部派生自 Common Crawl，跨源重复无法靠“均匀采样”解决</b></summary>

- `DCLM-Baseline`、`FineWeb-Edu`、`Ultra-FineWeb` 全部来自 CC，来自同一批快照的同一批 URL 会有大量重叠；
- 更麻烦的是 **`Ultra-FineWeb-L3` 只暴露 `uid` 和 `content`，没有 `url` 字段**（我看过 schema：`uid` / `content` / `style`）。所以 dclm 和 fineweb_edu 之间可以按 `url` 低成本去重，可以正常做，但你**没法免费拿它和 L3 去重**，要在 246B token 上跑 MinHash-LSH 才做得到。

结论：实际“有效唯一覆盖”会明显小于 346B。这进一步说明，没必要高比例使用三份 CC 派生语料。

</details>

<details>
<summary><b>3. Tokenizer 换算</b></summary>

164B/82B 是 **MiniCPM5 tokenizer** 的计数。中文部分对 tokenizer 极度敏感，换你自己的 vocab 可能差 ±10~20%。配比表要按自己的 tokenizer 重算一遍。

</details>

---

## 二、关于“MoE 知识密集强、拿 flops 换容量”的直觉校准

这个直觉对**容量受限**的场景成立，但你不在那个 regime：

$$ \text{tokens/param} = \frac{300\text{B}}{4\text{B}} = 75 $$

如果 active ≈ 1B，那就是 $300$ tokens/active-param，处在 compute-optimal 附近偏下。也就是说：**你现在是 token-limited，不是 capacity-limited**。多出来的 expert 容量在 300B token 的喂养下根本“喂不饱”。

推论很直接——**在你这个预算下，加 expert 的收益远小于“把 token 喂到它没见过的 domain 上”的收益**。第 300B 个 token 放在你已经有 55% 的“改写散文”里的边际价值，远低于放在你占比 0% 的代码里的边际价值。

另外，对你的“1:3”消融焦虑说一句：等 active 参数相等时，MoE 在大规模上通常做到 loss 和知识类 benchmark 不比 dense 差，甚至更好，小规模时在 math/推理上略吃亏，差距随 token 数收敛。这个消融值得做，但**不建议把它当成数据配比的决策前提**；先按“数据多样性优先”配置，架构差异在 300B 尺度上是次要项。

还有一个 MoE 特有的风险：**路由容易被表面 style token 绑架**。如果语料里 80% 都是同一种改写腔调，expert 会按“写作风格”分化，而不是按“知识域”分化，等于浪费了 MoE 的容量。**domain 的宽度对 MoE 比对 dense 更值钱**，这也是补代码的一个隐藏理由。

---

## 三、推荐配比（300B）

主干预训练 270B：

| 类别 | 来源 | Tokens | 占比 |
|---|---|---:|---:|
| 通用 web（英，合成改写） | `Ultra-FineWeb-L3-en-Multi-Style` | 95B | 31.7% |
| 通用 web（中，合成改写） | `Ultra-FineWeb-L3-zh-Multi-Style` | 35B | 11.7% |
| 通用 web（英，原始 CC） | `dclm_30BT` | 30B | 10.0% |
| 通用 web（英，edu 原始） | `fineweb_edu_20BT` | 20B | 6.7% |
| PDF / 专业长文 | `finepdfs_50BT`（建议再过一遍 edu 分类器） | 30B | 10.0% |
| **代码** | stack-edu / Stack-v2 + 少量合成 | 28B | 9.3% |
| **数学/STEM** | finemath、MegaMath、OpenWebMath | 12B | 4.0% |
| **知识密集 curated** | wiki、arxiv、books、教材/百科、StackExchange | 15B | 5.0% |
| **非中英多语言**（可选） | 高质量小语种子集 | 5B | 1.7% |
| 合计 | | **270B** | |

退火尾段 30B（最后 ~10% token，LR 线性衰减到 0，这是你“提 MMLU 但不动 web”的正确发力点）：

- `L3-QA-en` 8B、`L3-QA-zh` 3B（**你手上 245B+118B 的 QA 子集目前完全闲置，这块对 base MMLU 的性价比最高**）
- L3-Multi-Style 回放 5B、代码 2B、数学 2B、curated 知识 3B
- **通用 web 回放 5B，关键是不要去掉这部分**，否则退火段会 overfit 到高密度分布，长尾能力和格式鲁棒性会一起下降
- 长文/表格/结构化的补充数据 2B

这样 L3 全家桶（含 QA）总量 = 146B ≈ 48.7%，仍是你语料的主导，但不是一个源占 82%；代码+数学 ≈ 13.3%；web（含改写）≈ 60%。

> 如果你坚持“164+82+100 一律用满”，那唯一必须砍的就是 pdf：把 100B 的 `finepdfs` 部分从 50B 砍到 ~20B，其余全上，再拿省出的 ~76B 补代码/数学/教材。**但我不建议这么干**：一个合成源占比超过一半，在 4B 模型上最容易看到的症状是“loss 曲线很漂亮、held-out 原始 CC 的 loss 和长尾实体 recall 却在退化”。

顺序上：原始 web、PDF、代码排在前面，L3、QA、教材、数学排在后面（前期要 entropy，后期要 density）。

---

## 四、直接回答你的三个疑问

**要不要补代码？要，10% 左右，这是我这版建议里最坚持的一项。**

理由不是“代码能提 MMLU”，因为不能，它的直接影响接近 0；理由有三个：

1. 你说了“STEM 靠后训练微调”。但 SFT 只能**调出**能力，不能**注入**能力。base 里没有代码分布，后面 SFT 到 STEM 会非常吃力，这是最贵的一种省。
2. 代码是**结构化、长程依赖、精确符号**分布的唯一来源，能显著抑制纯散文预训练常见的“复读、模糊化、不接受约束”退化。
3. 对 MoE：给 router 一个真正在语义上正交的 domain，避免按“改写腔调”分化。

**要不要补多语言？看你的评测面，而不是看数据集数量。**

如果你的目标是 MMLU（英文）和 CMMLU/C-Eval：中英就够了，非中英给 2~5% 当保险，或者干脆不补。**4B / ~1B active 的容量喂 10 个语种是负收益**，每个语种都在稀释共享容量。我在上面表里给了 5B（1.7%），你要保守可以直接归零，把钱挪给数学。

**textbook 占比要不要提？会提高，但你已经拿到了其中大部分收益。**

L3-Multi-Style 的四种风格里就包含 **textbook style**。所以“补 textbook”对你是**部分冗余**的。真正需要单独补的是 L3 改写过程里被压缩掉的东西：**多跳推理、公式推导、图表/表格、习题与解析的完整结构**，这才是 `finemath`、`MegaMath`、教材解析、arxiv 这类源的价值，不是“教科书语气”。

另外提醒 MMLU 的现实：base 的 MMLU 在 4B 量级上主要吃 **世界知识覆盖 + 英语阅读理解 + 选项格式先验**，不吃推理链。所以对 MMLU 边际收益最高的是**百科式参考文本**和**QA 形式数据**（`L3-QA`），不是 textbook 风格改写。别把力气花错方向。

---

## 五、上线前该做的验证（省不了）

<details>
<summary><b>Proxy 消融方案</b></summary>

1. 同架构缩到 ~0.5B 总参 / 同 MoE 结构，跑 **20~30B token**，2~3 个 seed。
2. 至少对比 4 组：(a) 你的原始均匀版；(b) 上表版；(c) 上表但代码归零；(d) 上表但 L3 占比拉到 70%。
3. 指标不要只看 loss。必看：held-out **原始 CC**（`Ultra-FineWeb-L1` 抽样）的 ppl、MMLU/MMLU-Pro、ARC、HellaSwag、GSM8K、CMMLU，外加一个你自己构造的**长尾实体填空探针**（从维基低频实体里挖）。第 (d) 组大概率 loss 最好、长尾探针最差，这就是你要的那条曲线的形状。
4. 做 contamination 检查：MMLU 是老 benchmark，CC 派生语料里镜像很多，用 13-gram 重叠过滤替代“凭感觉相信它干净”。

</details>

<details>
<summary><b>采样器怎么实现</b></summary>

不要用 uniform，用目标权重反推每个源的 epoch 数：

$$ e_i = \frac{w_i \cdot N}{n_i} $$

约束：CC 派生源 $e_i \lesssim 1$；curated 小集合 $e_i \le 3\sim4$。跨源去重后实际 $e_i$ 会高于名义值，算完记得留余量。

</details>

---

需要的话，我可以把上面这套配比写成一份可执行的 `datatrove` 混合脚本（含 per-source 权重、退火阶段的权重切换、以及基于 `url` 的 dclm/fineweb_edu 跨源去重），你只需要把 tokenizer 的 token 数填进去。
