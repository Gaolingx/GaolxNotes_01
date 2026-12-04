# Inkling 2 Mini 参数与训练流程核查

## 🧑‍💻 User

Inkling 2 Mini 剪枝前的模型规模估计约为 75B 参数，剪枝后为 26.4B。
Thinking Machines Lab 在 2026 年 11 月 20 日发布的技术报告中明确披露：
初始训练时，每层 MoE 包含 384 个 Experts。
每个 Token 路由至 8 个 Experts。
在 Mid-training 阶段进行一次结构化剪枝，删除每层使用频率最低的 256 个 Experts，保留 128 个。
剪枝后使用来自更大规模内部 Inkling 模型的 1T Tokens 蒸馏数据进行恢复训练（Healing）。
随后进行 SFT、2.2T Tokens 的 RL，以及 On-policy Distillation

---
查证说法

---
## 😀 默认助手 (7)

## 结论

你引用的这段描述**基本准确**：核心数字逐条都能在 Thinking Machines Lab 的官方发布材料里得到印证，只有一处（剪枝前约 75B）是**官方未披露的推算值**；此外，“技术报告”这个说法与实际载体（发布公告 + 模型卡）略有出入。

---

## 逐条核对

| 你的说法 | 判定 | 官方原文/依据 |
|---|---|---|
| 2026 年 11 月 20 日发布 | ✅ | 博文标题日期为 Nov 20, 2026；模型卡写 *“Date of release: November 20, 2026”* |
| 剪枝后 26.4B 参数 | ✅ | *“a Mixture-of-Experts model with 26.4B total parameters, 3.4B active”* |
| 初始训练每层 384 个 Experts | ✅ | *“started training with a sparsity of 48, with 8 experts being chosen out of 384”* |
| 每个 Token 路由 8 个 Experts | ✅ | 同上（top-8 of 384） |
| Mid-training 一次结构化剪枝 | ✅ | *“At a single point during midtraining, we pruned two-thirds of the experts”* |
| 删掉使用频率最低的 256 个、保留 128 个 | ✅（表述等价） | 原文从“保留”的角度写：*“leaving the 128 experts that were most used in each layer”*；$384 \times \tfrac{2}{3} = 256$，$384-256=128$ |
| Healing：1T Tokens，蒸馏自更大内部 Inkling 模型 | ✅ | *“After pruning, the model trained on 1T tokens distilled from a larger internal Inkling model”* |
| 随后 SFT → 2.2T Tokens RL → On-policy Distillation | ✅ | *“underwent SFT with a similar data mix to Inkling 2 Small… followed by an RL that totaled 2.2T tokens over 2,000 steps… included on-policy distillation for training alignment”* |
| 剪枝前约 75B 参数 | ⚠️ **官方未公布；但推算合理** | 见下节 |

---

## 关于“约 75B”这一条

<details>
<summary>官方从未给出剪枝前的总参数量。但用已披露的数字反推，结果与 75B 高度吻合（点开看推导）</summary>

设非专家（稠密）参数为 $D$，每个 expert 索引跨全部层合计 $e$（B）。剪枝后为 128 个专家、8 个激活：

$$D + 128e = 26.4,\qquad D + 8e = 3.4$$

两式相减得 $120e = 23.0$，即 $e \approx 0.1917$B，$D \approx 1.87$B。
剪枝前 384 个专家（稠密部分不变）时：

$$D + 384e \approx 1.87 + 73.6 \approx 75.5\text{B}$$

这个结果也与架构细节自洽：24 层 × 每层每 expert 约 8.0M 参数（约 $3 \times 2048 \times 1300$），稠密部分约 1.9B（embedding + 混合局部/全局注意力 + 视觉编码器）。

因此“约 75B”作为**基于公开数字的估算**成立，但它不是 TML 的官方数字，引用时最好写成“按公开配置推算约 75B”，而不是“报告披露”。

</details>

---

## 两处建议微调措辞

1. **“技术报告”**：TML 这次没有单独的技术报告（PDF）。训练细节的披露来源是发布博文 *Introducing Inkling 2 Mini*（2026-11-20）+ Hugging Face 模型卡，引用时宜写成“发布公告/模型卡”。
2. **补一句剪枝后的路由稀疏度**：剪枝后仍是 top-8，但分母变成 128，稀疏度从 48 变成 16。你的描述只说“路由 8 个”，容易让人以为剪枝后也还是 8/384。
3. 另外这段描述漏掉了本次发布最核心的架构点：**它是 looped transformer**——24 层分 4 块，中间两块（12 层）跑 3 遍，共享权重，每 token 实际 48 次层应用；因此“每 token 有效激活参数”是 5.4B（3.4B + 每多一遍约 1.0B），显存约 20GB。

---

## 来源

- 官方发布页（含 Architecture and training / Pruning and healing 章节）：`https://thinkingmachines.ai/news/inkling-2-mini/`
- Hugging Face 模型卡（参数、专家数、发布日、on-policy distillation 安全对齐）：`https://huggingface.co/thinkingmachines/Inkling-2-Mini`
- 对照：`https://thinkingmachines.ai/news/inkling-2-small/`（2026-11-05，SFT 数据配比与 on-policy distillation 的参照模型）

核查范围说明：以上判定基于我对官方发布页全文（约 1.1 万字正文）、模型卡全文的阅读，以及对 TML 站点新闻/模型列表的确认；“75B”一项则来自我的计算，并未在官方文本中找到披露。
