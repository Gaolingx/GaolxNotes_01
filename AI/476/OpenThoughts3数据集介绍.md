# OpenThoughts3数据集介绍

## 🧑‍💻 User

OpenThoughts3是什么数据集

---
## 😀 默认助手 (7)

## OpenThoughts3 概览

**OpenThoughts3 是 Open Thoughts 项目发布的第三代开源「推理模型训练数据集」**，最常用的版本是 Hugging Face 上的 `open-thoughts/OpenThoughts3-1.2M`（120 万行，约 28 GB，Apache-2.0）。它的目标是用完全公开的数据和流程，复现 DeepSeek-R1 这类闭源/半闭源推理数据的效果。

一句话理解：**约 7.5 万个高质量问题 × 每个问题用 QwQ-32B 采样 16 条思维链 ≈ 120 万条带长链式推理的样本。**

<details>
<summary><b>关键规格（点击展开）</b></summary>

| 项目 | 内容 |
|---|---|
| 发布方 | Open Thoughts 团队（UT Austin、Stanford、AI2 等联合，50+ 作者） |
| 时间 | 2025 年 6 月 |
| 规模 | 1,200,000 行（1.2M），约 28.2 GB，parquet |
| 领域构成 | 数学约 85 万条，代码约 25 万条，科学约 10 万条（按行计） |
| 教师模型 | **QwQ-32B** 生成推理轨迹（每条问题采样 16 次） |
| 数据字段 | `conversations`（human/assistant 双轮）、`domain`（math/code/science）、`source`（来源子集，如 `nvidia/OpenCodeReasoning`、`stackexchange_codegolf`）、`difficulty`（1–10 整数难度分） |
| 许可证 | Apache-2.0 |
| 论文 | arXiv:2506.04178《OpenThoughts: Data Recipes for Reasoning Models》 |

</details>

### 数据是怎么造出来的

1. **1000+ 组消融实验**：系统性地对比不同的问题来源、过滤策略、去重方式和「答案生成」策略，找出最优配方（这是 OT3 相比前两代最大的方法论进步）。
2. **问题采集**：来源包括人类撰写的题库（如 StackExchange 各站点）和合成数据（如 `ai2-adapt-dev/openmath-2-math`、NVIDIA 的 OpenCodeReasoning）。
3. **过滤与清洗**：按领域筛选到数学 18 万、代码 6 万、科学 6 万量级；再做跨数据集去重、难度筛选。
4. **降采样**：最终保留约 **75k** 个问题，保证质量与多样性。
5. **标注**：每个问题用 QwQ-32B 采样 16 条回答（配合答案验证/筛选），得到 1.2M 条带推理链的样本。

> 注：数据集卡片中「85 万数学 / 25 万代码 / 10 万科学」是按行（含 16 倍采样）统计，与「75k 问题」是同一批数据的不同口径，不矛盾。

### 用它训出来的模型

`OpenThinker3-7B`（基于 Qwen2.5-7B-Instruct）：AIME25 53.3、AIME24 69.0、LiveCodeBench 51.7、GPQA-Diamond 53.7 —— 相比 DeepSeek-R1-Distill-Qwen-7B 分别提升约 **+15.3 / +17.2 / +20.5** 个百分点，是同等规模下纯开源数据的最强 7B 推理模型之一，性能接近/超过部分 32B 蒸馏模型。

### 相关链接

- 数据集：`https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M`
- 模型：`https://huggingface.co/open-thoughts/OpenThinker3-7B`
- 论文：`https://arxiv.org/abs/2506.04178`
- 项目主页/博客：`https://www.open-thoughts.ai/blog/ot3`
- 代码（含数据生成 pipeline，基于 Bespoke Curator）：`https://github.com/open-thoughts/open-thoughts`

<details>
<summary><b>使用注意 / 常见坑</b></summary>

- **格式**：`conversations` 是双轮列表（`from: human` / `from: assistant`），assistant 内容里通常是 `...` 包裹的推理 + 最终答案，做 SFT 前一般需要按你所用模板拆分思考段。
- **教师模型偏差**：所有轨迹都来自 QwQ-32B，学生模型会继承它的风格和错误（尤其代码题的错误推理链占比不低，卡片未给逐条正确性标签）。
- **变体区分**：`OpenThoughts-114k`（第一代）、`OpenThoughts2-1M`（第二代）、`OpenThoughts3-1.2M`（第三代）不要混用；论文里有时把模型称作「OpenThoughts3-7B」，实际发布名是 `OpenThinker3-7B`。
- **规模代价**：全量 SFT 成本较高，常见做法是按 `domain` / `difficulty` 采样，或每个问题只取 1–4 条轨迹。

</details>
