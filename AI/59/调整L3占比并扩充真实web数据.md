# 调整L3占比并扩充真实web数据

## 🧑‍💻 User

我的400bt for 4bmoe模型预训练打算这么混数据集
1. https://huggingface.co/datasets/openbmb/Ultra-FineWeb-L3 取zh/en的multi style
2. https://huggingface.co/datasets/HuggingFaceFW/finepdfs_50BT-dclm_30BT-fineweb_edu_20BT 全集
3. https://huggingface.co/datasets/HuggingFaceTB/cosmopedia 全集
均匀采样话，这样我们就有了164+82+100+25 bt数据，已经很多了
不知道要不要再补点代码和多语言的数据
我的观点就是就是数据不够可以稍微增加一点textbook数据的占比 但是不能直接把web语料干掉 不然泛化会崩
主要是我的base还是希望偏刷mmlu那种 stem靠后训练微调
因为moe的特点不就是知识密集型任务强吗
可以靠有限的compute flops换更大的容量来着
而且我本来已经1:3线性了 说实话我都没做过相比纯mla会掉点多少（这个消融我后面有空研究下
逻辑推理可能我的模型架构也不擅长

---
## 😀 默认助手 (7)

我查阅了这两个数据集各自实际包含的内容，并据此得出一个结论：**你这个配比有一个方向性错误，而且出错的地方是 web 语料——在你的配比里，真实人类书写的 web 语料只剩 27%。**

---

## 一、先纠正事实：`Ultra-FineWeb-L3` 的内容不是 web 语料

这个数据集的名字虽然包含 "FineWeb"，但 L3 是 **全合成数据**：它以 Ultra-FineWeb（L2 精选的真实 web 语料）为种子，再用 MiniCPM4 和 Qwen3-30B-A3 做了两件事，即 **Q&A Pair Generation** 和 **Multi-style Rewriting**。

官方文档中列出的 token 数如下：

| 子集 | 文档数 | tokens |
|---|---|---|
| en-QA | 320.1M | 245B |
| **en-Multi-Style** | 378.1M | **164B** |
| zh-QA | 156.6M | 118B |
| **zh-Multi-Style** | 203.7M | **82B** |

164 和 82 这两个数字正好等于你计划中的用量，说明**你只取了 Multi-Style 子集，既没有取 QA，也没有取 L2 里的真实 web 语料**。

此外，官方文档的原话是：

> As **high-tier data designed for late-stage training efficiency**, it serves as key training data for the **decay phase** of MiniCPM5-1B.

这是面向 decay 阶段的高阶数据，并不是预训练的主体语料。同样的判断也适用于 `HuggingFaceTB/cosmopedia`：该数据集由 Mixtral-8x7B 基于 seed 内容生成，包含 25B tokens，其中 **约 75% 是 `web_samples_v1/v2`，也就是对内部 RefinedWeb 的改写**。

所以，把你的数据集清单逐项展开：

| 你列的数据 | 实际性质 | tokens |
|---|---|---|
| Ultra-FineWeb-L3 multi-style en/zh | 合成改写（Qwen3 / MiniCPM4） | 246B |
| Cosmopedia v0.1 | 合成改写（Mixtral-8x7B） | 25B |
| finepdfs 50B + dclm 30B + fineweb_edu 20B | **真实人类文本** | 100B |

**真实人类书写文本只占 100/371 ≈ 27%。**

你担心的"把 web 干掉导致泛化崩"已经发生了，只是 L3 的命名让它看起来像 web 语料。如果按这个配比跑 400B，你会发现它在 MMLU 上可能还有一点提升，但生成能力、长文连贯性、格式鲁棒性和 OOD 泛化会同时出问题，这是因为 73% 的合成改写数据会强行把模型谱系拉向 Qwen3/MiniCPM4 的改写腔调，也就是 style collapse。

还有一个更隐蔽的问题：378.1M 篇文档、164B tokens 意味着**平均每篇文档只有约 434 tokens**（QA 子集也才 765 tokens/篇）。这些文档是经过"摘要式改写"压缩出来的短片段，并不是什么长文档语料。这会同时带来两个后果：

- 你实际获得的独立信息量远低于 token 数，因为同一篇文档被改写成 encyclopedia、textbook、blog、abstract 四种风格，**语义上重复了 4 次，而 MinHash 无法检出这类问题**。
- 如果按文档打包，你的有效序列会被人为截得极短，长程建模信号很弱。

---

## 二、另外两个细节错误

**1. "均匀采样"会踩着两个坑**

- `finepdfs(50) + dclm(30) + fineweb_edu(20)` 是把三个数据源简单拼接成 `100BT` 的现成配比，如果把它们摊平后均匀采样，就等于给 finepdfs 一个和 dclm 相同的权重。但 finepdfs 带有 OCR 残留，表格和数学符号会大量出现，噪声分布也完全不同；而 fineweb_edu 高度同质、篇幅较短、世界知识覆盖窄（以教育内容为主）。需要**按质量重新加权**，不要按拼好的包直接采样。
- **跨集重叠极其严重**：dclm、fineweb_edu、finepdfs 都来自 CommonCrawl，Ultra-FineWeb 也来自 CommonCrawl（最新到 `CC-MAIN-2025-51`），而 L3 又是在 Ultra-FineWeb 之上生成的。所以"371B unique tokens"在文档级去重后很可能只剩 200B 出头；如果同时使用 L3 和 Ultra-FineWeb，那就是同一批 CC 文档被计算了两次。**必须做一次跨集 MinHash-LSH 去重**，否则你的 repetition 统计完全是假的。

**2. token 数量不能直接比较**

官方文档明确注明："Token counts are based on the **MiniCPM5 tokenizer**"。如果你用的是自己的 tokenizer，那么 164B 和 82B 这两个数会明显漂移，尤其是 multi-style 里字体混排和数字较多时，fertility 的差异会变得很大。**先用自己的 tokenizer 重算一遍**，再确定 400B 的分桶，不要拿 HuggingFace 的整数当预算。

---

## 三、关于你的几个判断，我大部分同意、两处要修正

> "MoE 的特点就是知识密集型任务强，靠有限 compute 换更大容量"

方向是对的，但**知识存储在 FFN 权重里**。4B 总参数的 MoE，如果 active 参数只有 0.8～1B，那么它的 FFN 有效容量大致相当于一个 1B 的 dense 模型摊薄到 4B 的专家上。要兑现这个容量，必须**向它喂入知识密度高的数据**；而多风格改写数据的知识密度是被摘要压缩过的。

而且这里有一个 **MoE 特有的风险**：fine-grained MoE 的专家分化依赖数据分布的多样性。如果你把 73% 换成同一批 seed 的四种风格改写加上 Mixtral 改写，熵会变得很低，路由会趋向塌缩，专家利用率会下降；你再怎么调 aux loss 也救不回来，因为这属于数据层面的问题。

> "STEM 靠后训练，base 偏刷 MMLU"

这里有个统计事实值得修正：MMLU 的 57 个科目里，**humanities 和 social sciences 各占约 25%，STEM 只占约 22%**。MMLU 本质上是**广覆盖的事实召回 + 四选一判别**，不是 STEM 推理。所以"base 只刷 MMLU、STEM 靠 SFT"成立，但你需要的是**横跨法学、医学、经济、历史、心理的宽覆盖事实文本**，以及判别力，而不是以数学推理为主。这恰恰说明删掉 web 是错的：真实 web 是消歧义、日常常识和跨域词汇多样性的主要来源。

> "我 1:3 linear:MLA 还没做过消融"

关于这一点我建议你不要跳过（见下方折叠区）。线性注意力最吃亏的是**精确召回和 in-context copying**，而这正是 MMLU 里"读到选项后比对事实"所依赖的能力。如果确实存在掉点，你可以在数据侧部分补偿：多放一些 **context→answer 形态的数据**（原文+QA、摘要任务、带 docstring 的代码），而不是只放纯文档。

---

## 四、我建议的分桶（400B，两阶段）

原则：**L3 全部搬到 decay 阶段，主体换成 Ultra-FineWeb L2 的真实 web**，同时补代码、数学、Wikipedia。

### 主阶段 360B

| 桶 | 内容 | 占比 | tokens |
|---|---|---|---|
| Web-EN | dclm + fineweb_edu + finepdfs（按质量加权，非 flat）+ Ultra-FineWeb-L2-en | 50% | 180B |
| Web-ZH | Ultra-FineWeb-L2-zh / L1-zh | 14% | 50B |
| Code | Stack-Edu v1 / StarCoderData / Nemotron-CC-Code | 10% | 36B |
| Math | FineMath-4+ / OpenWebMath / Nemotron-CC-Math | 4% | 14B |
| 知识密集参考 | **Wikipedia en+zh**、Wikibooks、arXiv、PubMed/PMC、StackExchange、专利、法律医学、考试题库 | 8% | 29B |
| 合成教科书 | Cosmopedia（上限） | 3% | 11B |
| 其他多语言 | FineWeb-2 / CulturaX 抽 3–5 语 | 2% | 7B |
| 长尾/结构化 | 新闻、论坛、说明书、表格、试卷 | 9% | 33B |

### Decay 阶段（最后 40B，约 10%）

| 内容 | 占比 | tokens |
|---|---|---|
| **Ultra-FineWeb-L3（QA + Multi-Style，en+zh）** | 50% | 20B |
| 高质量 code + math | 20% | 8B |
| Wikipedia + 参考 + 考试 | 15% | 6B |
| 高质量 web（fineweb_edu 头部档、dclm 头部） | 15% | 6B |

这样改之后：真实文本占 92%+，L3 回到它被设计的用途上，web 一分没少反而更多（你原来只有 100B 真实 web，现在是 230B+）。而且各池子都还不到 1 个 epoch，你甚至有富余把总 token 数推到 450–500B 而不必重复。

**具体怎么改**：把 `Ultra-FineWeb-L3` 换成或补上 `openbmb/Ultra-FineWeb`（L2，1T en + 120B zh 的真实过滤 web）和 `openbmb/Ultra-FineWeb-L1` 作为主体，L3 只留 20B 做退火。同时把 164/82 里的 QA 子集也拿一点进来（QA 子集是"原文 + 问答对"，对 MMLU 这种知识召回型任务比纯改写更对口）。

---

## 五、工程清单（这部分如果不做，前面的配比讨论都白搭）

<details>
<summary>点开：采样、去重、评估的具体做法</summary>

1. **采样器**：不要在拼接好的数据流上按顺序读完。要用「按权重有放回采样 + 全局 shuffle + 按目标 token 数结账」的方式，并**记录每个源实际消耗的 token**。顺序不得与来源相关（否则前 50B 全是 finepdfs，等于偷偷做了个课程）。
2. **跨集去重**：fineweb_edu / dclm / Ultra-FineWeb / finepdfs 都是 CC 血统。在 5-gram 或 MinHash-LSH 上做**文档级 + 段落级**去重，尤其 finepdfs（PDF 重排版会产生大量近似重复）。这一步能让你看清真实 unique token 数。
3. **合成数据内部去重**：L3 的 multi-style 是"一源多风格"，表面不同、语义相同，MinHash 抓不到。用 embedding 聚类 + 每个簇只保留 1–2 条，把 246B 压成真实信息量。
4. **每源留出验证集，看 per-source perplexity**。这是唯一能提前发现配比失衡的便宜信号：某源 ppl 长期异常高/低，说明权重错了或数据坏了，比每月跑一次 MMLU 灵敏得多。
5. **去污染**：对 MMLU / MMLU-Pro / GSM8K / HumanEval 做 n-gram 匹配去污染。但**只删逐题的问答对，不要删事实本身**：MMLU 考的知识本来就合法地存在于预训练语料里，删狠了分数会崩。
6. **tokenizer 先验检查**：拿 finepdfs 的数学/表格样本、代码样本测 fertility。如果你的 tokenizer 数字切分很差，那你 4% 的 math 和 10% 的 code 有相当比例是白烧的。
7. **batch 内保持来源异构**：fine-grained MoE 别用 domain-homogeneous 的大 batch，容易把路由器推歪。
8. **早停观测点**：在 5% / 10% / 25% / 50% checkpoint 上跑一套小 eval（MMLU 抽 4k、ARC、HellaSwag、PIQA + C-Eval/CMMLU）。400B 的跑，前 20B 就能看出配比有没有救。

</details>

<details>
<summary>点开：关于 1:3 linear:MLA 那个消融</summary>

你没有做这个消融就直接上 400B，风险是实打实的。但也不必因此停掉主线，可以并行开一个**小规模代理消融**：比如 1B dense（或同款 MoE 缩小版）、20–40B tokens、同一个配比、只换注意力结构。看四个指标：

- 长上下文召回（needle-in-haystack、multi-key retrieval）
- in-context copying / induction head 任务
- 训练 loss 曲线在前 10B 的收敛速度
- 领域 MMLU 子集

线性注意力通常不会在平均 loss 上明显掉，掉的是**精确检索**。如果代理消融显示掉点在 2 分以内，400B 这个规模大概率能接受；如果掉 5 分以上，你要么调比例（1:7），要么在数据侧补偿（多放 context→answer 形态数据）。

</details>

---

## 六、最后一句话的期望校准

400B tokens 对一个 4B MoE（active ~1B）来说，相对 active 参数是 400 tokens/param，属于**训练充分**；相对 total 参数是 100，也还行。所以不要指望"MoE 容量大所以 MMLU 高"——这个规模下，MMLU 的分数基本由**真实世界知识的覆盖广度 + 去重质量 + 最后 10% 的退火配比**决定，和专家数量关系不大。

你现在这套配比最需要修的就一件事：**把 L3 从 66% 挪到 10%，把省下来的位置还给真实 web、代码、数学和 Wikipedia。** 其余的（多语言要不要加、textbook 是 3% 还是 5%）都是 ±2 分的调参问题。
