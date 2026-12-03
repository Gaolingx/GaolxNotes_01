# mid训练大模型数据集推荐

## 🧑‍💻 User

mid train llm推荐数据集
最好是那种混合好比例的recipe

---
## 😀 默认助手 (7)

## TL;DR

如果要“现成、配好比、有官方 recipe 可抄”的 mid-training（annealing / decay 阶段）数据集，直接看这三个：

| 首选 | 数据集 | 规模 | 为什么推荐 |
|---|---|---|---|
| 🥇 | `allenai/dolma3_dolmino_mix-100B-1025`（**Olmo 3 7B stage-2 midtraining mix**） | 100B tokens，25 个源 | 唯一把**每个源的比例**公开到小数点后两位的官方 mid-training recipe，还额外给了 10B 版用来扫比例 |
| 🥈 | `HuggingFaceTB/smoltalk2`（`Mid` 子集） | ~35B reasoning + 100B long-ctx 配方 | SmolLM3 的 mid-training（长文扩展 + 通用推理）完整数据+配比，含 chat template |
| 🥉 | `allenai/dolma3_longmino_mix-50B-1025` | 50B | 专治**长上下文 mid-training**（32k–64k），配比同样公开 |

中文场景没有同等完整的“官方 mid-training mix”，我在第四节给了一个可以直接执行的拼装模板。

---

## 一、可直接使用的、已按官方配比混合好的数据集

<details>
<summary><b>展开：OLMo 3 全流水线（强烈建议按它的三段式来设计）</b></summary>

OLMo 3 的训练划分正好是 mid-training 的标准范式：

```
Stage 1  pretraining      dolma3_mix-6T           (6T)
Stage 2  midtraining       dolmino_mix-100B       (100B, LR decay to 0)   ← 你要的东西
Stage 3  long-context      longmino_mix-50B       (50B,  4k→64k)
Stage 4  SFT / DPO / RL
```

对应仓库：
- `allenai/dolma3_mix-6T`：主预训练配比（CommonCrawl 76.9% / olmOCR PDF 12.6% / StackEdu 7.06% / arXiv 0.82% / FineMath3+ 2.6% ...）
- `allenai/dolma3_dolmino_mix-10B-1025`：**10B 微退火版**，官方所有 mix 消融都在这个尺度跑，非常适合你调比例
- `allenai/dolma3_dolmino_mix-100B-1025`（7B）/ `-1125`（32B）
- `allenai/dolma3_longmino_mix-50B-1025` / `-100B-1125`：长文阶段
- `allenai/dolma3_dolmino_pool` / `longmino_pool`：未混合的原始池，自己配比时从这里取
- `allenai/dolma3.5_pool`：Dolma 3.5（近 10T），比 3 更新，质量过滤更多

许可：ODC-By，商用友好。注意 `dolma3_mix-6T-1025-7B` 里有 olmOCR 被 redacted 的部分（标了 `[REMOVED]`）。

</details>

---

## 二、OLMo 3 Dolmino 100B 的实际配比（可以直接当模板抄）

这是目前最值得抄的一张表：

| 类别 | 来源 | 占比 |
|---|---|---|
| **Web / PDF**（32.5%） | Common Crawl (HQ) | 22.5% |
| | STEM-heavy crawl | 5.0% |
| | olmOCR Science PDFs (HQ) | 5.0% |
| **Code**（20%） | StackEdu (FIM) | 10.0% |
| | CraneCode（Python 合成） | 10.0% |
| **Math**（19.2%） | Dolmino Math | 10.7% |
| | CraneMath | 5.63% |
| | MegaMath | 1.73% |
| | TinyMATH Mind / PoT | 0.9% / 0.24% |
| **合成 QA**（13.9%） | Reddit→Flashcards | 5.9% |
| | Nemotron Synth QA | 5.0% |
| | Wiki→RCQA | 3.0% |
| **Instruction**（6.1%） | Dolmino1 Flan | 5.0% |
| | Tulu 3 SFT | 1.1% |
| **Thinking / 推理轨迹**（~8.3%） | QwQ traces | 1.87% |
| | General Reasoning Mix | 1.87% |
| | Llama-Nemotron traces | 1.25% |
| | OpenThoughts2 traces | 1.25% |
| | OMR Rewrite FullThoughts | 0.85% |
| | Code / Math Meta-Reasoning | 0.46% / 0.38% |
| | Gemini traces / Program-verifiable | 0.25% / 0.16% |

**关键洞察（很多人抄错的地方）：**

1. **Web 仍然占 1/3 左右**，mid-training 不是“全换成高质量数据”，而是“把 web 换成 *高质量* web + 把 math/code/合成数据上采样到 20% 量级”。
2. **合成数据占一半以上**（math 合成 + QA 合成 + thinking traces + instruction ≈ 55%）。
3. **专门留了 ~8% 的 reasoning traces 段落**，这是 2025 之后 mid-training 和传统 annealing 最大的区别 —— 目的是让 base model 具备“thinking 的格式先验”，而不是学会 chat。代价是如果你只想要纯 base 模型，这段要砍到 2–3%。
4. **FIM 版 StackEdu**：code 用 fill-in-the-middle 格式，对下游补全/agent 有增益。

---

## 三、SmolLM3 的 mid-training recipe（长文 + 推理，两段式）

如果 mid-training 的主要目标是**长上下文 + 推理能力注入**，这个更对口：

| 阶段 | 数据 / 配比 | 细节 |
|---|---|---|
| Stage 1–3 预训练 | 11.2T：web/code/math = 85/12/3 → 75/15/10 → 63/24/13 | WSD scheduler，最后 10% 线性衰减到 0 |
| **Long-context mid-training** | +100B（2×50B） | 4k→32k（RoPE θ=1.5M）→64k（θ=5M）；**上采样 math/code/reasoning**，不额外加书籍/代码库，靠 NoPE + decay mix 就够 |
| **Reasoning mid-training** | 35B（跑 4 epoch ≈ 140B） | `open-thoughts/OpenThoughts3-1.2M` + `nvidia/Llama-Nemotron-Post-Training-Dataset-v1.1` 的 R1 轨迹；ChatML 模板、wrapped packing |

配套仓库：`HuggingFaceTB/smollm3-configs`（nanotron 精确权重）、`HuggingFaceTB/smoltalk2`（`Mid` / `SFT` / `Preference` 三个子集，`Mid` 就是 mid-training 数据）。

> 经验值：长文扩展 **不要** 单独去堆“长文档”，用 decay 阶段的高质量 mix、把序列拉长、抬高 RoPE θ 就够；额外上采样长文本在 RULER/HELMET 上并不涨点（SmolLM3 的消融结论）。

---

## 四、中文 / 自有数据：可直接执行的拼装模板

中文没有官方 mid-training mix，所以给你一张“按 OLMo 3 结构改写”的比例表（以 30–100B 预算为例）：

| 板块 | 建议占比 | 推荐组件 |
|---|---|---|
| 高质量中文 web | 25–30% | `opencsg/Fineweb-Edu-Chinese-V2.1`（10B–100B 级，score 2–3）、`BAAI/CCI4.0-M2-Base-v1`、`BAAI/CCI3-HQ` |
| 英文高质量 web（保持能力不退化） | 10–15% | `HuggingFaceFW/fineweb-edu`、`mlfoundations/dclm-baseline-1.0`、`HuggingFaceFW/fineweb-2` |
| Code | 15–20% | `HuggingFaceTB/stack-edu`（FIM 版）、`bigcode/the-stack-v2`、StarCoder2 PR / Jupyter / Kaggle notebook |
| Math | 15–20% | `HuggingFaceTB/finemath`(3+/4+)、`IFM/MegaMath`、`nvidia/Nemotron-CC-Math-v1`、`open-web-math/open-web-math` |
| 合成教材 / 重写 | 5–10% | `HuggingFaceTB/smollm-corpus`（Cosmopedia-v2）、mega math 的 Qwen-QA / 合成重写块 |
| 合成 QA / 知识回忆 | 5–10% | Reddit→Flashcards、Wiki→RCQA、`nvidia/Nemotron-Pretraining-Specialized-v1.x` |
| Instruction（轻度） | 3–5% | `nvidia/Nemotron-Pretraining-SFT-v1`、Tulu3 SFT 子集、`allenai/dolmino1-flan` 同类 |
| Reasoning traces | 3–8% | 英文：`open-thoughts/OpenThoughts3-1.2M`、`nvidia/Llama-Nemotron-Post-Training-Dataset-v1.1`；中文：`Congliu/Chinese-DeepSeek-R1-Distill-data-110k`、`BAAI/CCI4.0-M2-CoT-v1` |
| 长文 / PDF / 论文 | 5% | olmOCR 风格科学 PDF、`allenai/dolma3_longmino_pool` 里的 LC-s2pdf 系列 |

**中文特别提醒：**
- 中文 math/code 的高质量语料远少于英文，实务上常用“英文 math 语料 + 中文题目翻译/重写”或直接混 60% 英文数学，比纯中文数学涨点更快。
- `Fineweb-Edu-Chinese-V2.1` 里 score 4–5 的切片较少，mid-training 阶段建议只用 4–5（宁可少，不要脏）；社区有合并好的 `Mxode/Fineweb-Edu-Chinese-V2.1-merged-score4_5` 方便流式加载。
- 中英 token 比例建议 mid-training 阶段保持 中文:英文 ≈ 1:1 ~ 1.5:1，纯中文 mid-training 会让英文能力显著回退（而且不可逆）。

---

## 五、工程实操建议

<details>
<summary><b>展开：预算、学习率、比例调优、避坑</b></summary>

**1. Token 预算**
mid-training 一般占总预训练量的 **1%–5%**：

$$
T_{\text{mid}} \approx 0.01 \sim 0.05 \times T_{\text{pretrain}}
$$

7B 模型训了 6T → mid-training 60–300B 都合理；SmolLM3 是 11.2T 里拿出 135B（1.2%）。

**2. 一定要用 decay-to-zero**
mid-training 本质是 WSD 的 decay 段：学习率从稳定值线性/余弦**衰减到 0**，最后 5–10% 再插一段更陡的衰减。不要在固定 LR 下跑 mid-training，收益会掉一半。

**3. 先用 10B 微退火扫比例（micro-anneal）**
OLMo 3 的所有 mix 决策都是在 `dolma3_dolmino_mix-10B-1025` 这个尺度上做的。你的做法应该是：
- 从你的 base checkpoint（或更早的中间 checkpoint）出发，跑 10B token 的微退火；
- 每个候选 mix 跑 3–5 个，看你的**核心探针**（不是 MMLU，而是你的目标域 benchmark）；
- 定下来后再在 100B 尺度上复现一次确认排序。

**4. 模板/格式统一**
thinking 数据用统一 chat template（SmolLM3 用 ChatML、SFT 阶段才换最终模板），并且 mid-training 阶段**不加 system prompt**，避免模型过早学会“对话腔”。packing 用 wrapped（跨样本不互相 attention）。

**5. 去重与泄漏**
合成 QA（Reddit→Flashcards、Wiki→RCQA）和 instruction 数据一定要跟你的评测集做 n-gram 去重，否则 mid-training 会直接把 benchmark 分数“刷”上去，评估失效。

**6. 常见坑**
- ❌ 把 instruction/thinking 占比拉到 30%+ → base 能力（尤其是长文、原始续写）明显退化，且 SFT 阶段反而更难训。
- ❌ mid-training 全用合成数据 → reward hacking 式的“风格崩塌”（回答变得模板化、爱说 "Certainly!"）。
- ❌ 只上采样 math/code 不加 web → 通用知识遗忘，HellaSwag/ARC 类掉点。
- ❌ 长文阶段混入低质长文档 → RULER 涨、其他掉。

</details>

---

## 六、如果只能记三件事

1. **抄 `allenai/dolma3_dolmino_mix-100B-1025` 的结构**：web/PDF 32% + code 20% + math 19% + 合成 QA 14% + instruction 6% + thinking 8%。
2. **中文就把 web 板块换成 Fineweb-Edu-Chinese-V2.1 + CCI4.0，math 板块补 Nemotron-CC-Math/FineMath，推理板块补中文 R1 蒸馏数据**，其余按原比例。
3. **先花 10B token 在 `dolma3_dolmino_mix-10B-1025` 上做微退火扫比例**，定了再上 100B —— 这比拍脑袋定配比省一个数量级的算力。

需要的话，我可以帮你把上面第四节的中文配方写成一个 `datatrove` / `megatron` 可直接跑的 mixture yaml（含各源权重、去重、packing 配置）。

---
## 🧑‍💻 User

https://huggingface.co/datasets/openbmb/Ultra-FineWeb-L3
multistyle的我看了下质量还行 但是stem类的占比很低 确定直接训没问题吗

---
## 😀 默认助手 (7)

看了 L3 的卡和 MiniCPM5-1B 的 recipe，结论很明确：**不要直接单训。** 不是质量问题，是**定位问题**——L3 是 recipe 里的"web 板块"，不是 recipe 本身。

## 一、证据：官方自己就不是这么训的

MiniCPM5-1B 的模型卡写得很清楚，mid-training 阶段发布的语料是**三件套**：

| 组件 | 数据集 | 规模 | 角色 |
|---|---|---|---|
| Web/知识 | `openbmb/Ultra-FineWeb-L3` | 609B（en-QA 245B / en-MS 164B / zh-QA 118B / zh-MS 82B） | 通用知识 + 风格多样性 |
| **Math** | `openbmb/UltraData-Math` | 290B+（L1 170.5B / L2 33.7B / **L3 88B**） | STEM 主力 |
| **Code** | `openbmb/UltraData-Code` / `UltraData-Stack-v3-L2` | 240B（11 语言） | code 主力 |

所以"只训 L3"= 把官方 recipe 里的 math 和 code 两栏删掉，只留 web 栏。

## 二、STEM 占比低不是抽样偏差，是结构性稀释

这点比"占比低"更麻烦：

1. **种子是通用 web**：L3 的种子是 Ultra-FineWeb（L2 通用网页），STEM 本来就稀薄，L3 只是把它"重写"，不会凭空造出 STEM 密度。
2. **两种合成都在破坏 STEM**：
   - *Multi-Style Rewriting* 的 **abstract 风格**明确写着"提取核心论点、保留关键结论和数据、去除冗余"——而数学/代码的"冗余"（推导步骤、中间变量、注释）**恰恰是训练信号本身**。abstract 化的数学文本 = 只剩结论，学不到推理。
   - *Textbook 风格*（definition→theorem→proof→example）方向是对的，但重写模型（MiniCPM4 / Qwen3-30B-A3B）在改写公式密集文本时，LaTeX 结构、符号一致性、代码缩进损坏率高，你抽样看"质量还行"很可能看的是自然语言段落。
3. **结果是**：609B token 里有效 STEM 信号可能趋近于 0，甚至**低于**未改写的 L2 种子。

## 三、直接单训会发生什么

| 维度 | 预期 |
|---|---|
| 知识/百科/常识（MMLU、C-Eval、CMMLU、TriviaQA） | ✅ 明显涨（这是它的主场） |
| 中文表达流畅度、中文长文摘要 | ✅ 涨 |
| MATH / GSM8K / AIME / GPQA | ❌ 不涨，常见小幅**下降**（缺 STEM 上采样 + 推导被稀释） |
| HumanEval+ / MBPP+ / LiveCodeBench | ❌ 下降或持平 |
| base 模型纯续写、长尾/噪声鲁棒性 | ❌ 下降（全部是去噪后规整分布，丢了原始 web 分布） |
| 风格 | ⚠️ 出现"教科书腔/博客腔"：爱分点、爱总结、爱 "总而言之"。SFT 阶段要额外花数据纠正 |
| base eval 可信度 | ⚠️ en-QA/zh-QA 占 363B，"原文+QA" 结构会让 base 模型带 Q→A 先验，likelihood 类评测失真 |

一句话：**它会把你训练成一个"知识很多但不会算"的模型。**

## 四、正确用法：当 web 板块，配 STEM

给一个可以直接落地的 mid-training 配比（以 100B 为例，30B 预算按比例缩）：

| 板块 | 占比 | 具体来源 |
|---|---|---|
| **L3 Web（改写）** | **22%** | `Ultra-FineWeb-L3-en-Multi-Style` 9% + `zh-Multi-Style` 8% + `en-QA` 3% + `zh-QA` 2% |
| **原始 Web（分布锚，别省）** | **5%** | `openbmb/Ultra-FineWeb`（L2 未改写）+ `HuggingFaceFW/fineweb-edu` |
| **Math** | **20%** | `openbmb/UltraData-Math` 的 **L3（88B）** 12% + L2 8%；或 `FineMath4+` / `MegaMath` / `Nemotron-CC-Math-v1` |
| **Code** | **18%** | `openbmb/UltraData-Stack-v3-L2` 或 `UltraData-Code` 的 L3；`HuggingFaceTB/stack-edu`(FIM) |
| **STEM 长文/PDF** | **5%** | olmOCR 风格科学 PDF、arXiv、`allenai/dolma3_longmino_pool` 的 s2pdf 系列 |
| **合成 QA/知识** | **8%** | 上面 L3-QA 已算过，这里补 Wiki→RCQA / Nemotron synth QA |
| **Thinking traces** | **6%** | `OpenThoughts3-1.2M`、`nvidia/Llama-Nemotron-Post-Training-Dataset-v1.1`、中文 `Congliu/Chinese-DeepSeek-R1-Distill-data-110k` |
| **Instruction（轻）** | **3%** | `UltraData-SFT-2605` 的通用子集 / Tulu3 SFT |
| **中文专项** | 已内含 | 若中文权重高，把 zh 部分整体乘 1.3，从 en web 扣 |

几个取舍点：

- **Multi-Style 用大头、QA 用小头**（约 3:1）。Multi-Style 保持文本连续性，适合 base；QA 多了会让 base 提前变成问答机。
- **必须留 5% 未改写原始 web**。全合成分布训练是 L3 这类数据的最大风险，混入原始 Ultra-FineWeb 能显著缓解"风格坍塌"和长尾退化。
- **1 个 epoch 到此为止**。609B 合成 token，7B 模型一遍都用不完；>1.5 epoch 开始记 surface form，收益断崖。

## 五、低成本验证方案（强烈建议先做）

用 10B micro-anneal 从你的 base/中间 checkpoint 出发，跑三组，只看 STEM 探针：

| 组 | Mix | 看什么 |
|---|---|---|
| A | 100% L3（你现在想做的） | 对照组，预期 MATH/HumanEval 掉 |
| B | L3 70% + Math/Code 30% | 拐点通常在这里 |
| C | L3 50% + Math/Code/Thinking 50% | 上界参考 |

探针：GSM8K、MATH-500、HumanEval+、GPQA、C-Eval/CMMLU（防中文退化）、再加一个长文续写困惑度。**只跑一遍 A 组就上 100B 是最贵的错误。**

## 六、两个容易踩的细节

<details>
<summary><b>格式与 tokenizer</b></summary>

- L3 的样本是"**原文 + 多个 QA 对**"拼接。mid-training 阶段**不要套 chat template**，用纯文本 + `<|endoftext|>` 分隔，保证 base 分布不被对话格式污染；QA 部分的 loss 也**不要 mask**（要学）。
- README 的 token 数是按 **MiniCPM5 tokenizer** 算的。你用 Qwen/Llama tokenizer 重算会差 5–10%，做预算时按实际 tokenizer 统计，别照抄 609B。

</details>

<details>
<summary><b>License（容易被忽略）</b></summary>

标签写着 Apache-2.0，但 README 末尾有一段：

> **No unauthorized unchanged redistribution**: 未经原作者书面许可，禁止任何机构/第三方平台直接转存、镜像、重新托管，或商业重打包再发布本项目任何产物。

也就是说它**不是**标准的可自由再分发许可。公司内部训练着用通常没问题，但如果你要对外发布"含该数据训练的中间产物数据集"或做数据转售，需要法务确认。

</details>

---

**一句话总结**：L3 是很好的"高质量 web + 风格多样性"模块，但它是 mid-training 的**配菜不是主食**——按 20–25% 掺进去，剩下的位置用 `UltraData-Math`(L3) + `UltraData-Code` 填满，这才是 MiniCPM5 官方的打法。要的话我可以直接把这个配比写成 `datatrove` 的 mixture yaml 给你。
