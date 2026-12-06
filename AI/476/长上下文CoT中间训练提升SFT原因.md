# 长上下文CoT中间训练提升SFT原因

## 🧑‍💻 User

我发现预训练之后的base lm先做一个32k长上下文cot的midtrain（大概30bt form OpenThoughts3清洗）再sft似乎比直接从base上做sft效果更好（valloss会好一点），你知道具体原因吗

---
## 😀 默认助手 (7)

这是目前开源社区非常一致的一个经验现象，但背后其实是**好几个机制叠加**，而且“valloss 好一点”这个观测本身也有陷阱。我按“贡献大小”从大到小拆一下。

## 一句话版本

你实际上做了三件事：**① 用 30B token 做了一次推理域的 continued pretraining，本质上是低成本蒸馏；② 顺带做了一次很长的 LR annealing；③ 装上了长输出的“推理语法”和 32k 位置先验。** SFT 从 base 出发时，只有 $\sim10^8$ 级、且只在 response 上算 loss 的信号，无法在有限步数内完成①②③这三件事；所以它能起的只是“elicit/格式化”作用。

---

## 机制一（贡献最大）：信号量与“能力 vs 格式”的错配

- SFT 常规规模是 $10^8$–$10^9$ token，且通常 **prompt 被 mask 掉**，真正产生梯度的 token 比总 token 还少一个量级。
- midtrain 是 30B token **全 token 监督**，梯度信号量高 **2 个数量级**。
- 关键点：**SFT 主要学格式，pretraining/mid-training 才装能力**。长链推理里的“回溯、自检、换个思路重来、控制思考长度”属于能力，不是风格。base 里这些能力是潜在的/不完整的（teacher 模型才有），必须在足够多 token 上被“蒸馏”进来。
- OpenThoughts3 本身是强 teacher（QwQ-32B 一类）的轨迹，清洗后等于 **高质量 logit-free distillation 语料**。30B token 的干净 teacher 推理链是真的在加能力，不是单纯换格式。

## 机制二：前缀分布与 teacher-forcing 的 geometry

这点常被忽略，但直接解释了“valloss 变小”：

$$\mathcal{L}_{\text{SFT}} = -\sum_t \log p_\theta(y_t \mid y_{<t})$$

teacher-forced loss 强烈依赖 **prefix 的分布**。base 模型见到的 32k 长 reasoning prefix 极少，因此在序列中后段的 loss 会明显偏高（尤其 reasoning 文本的“中间段”）。midtrain 之后，模型对“推理文本作为上下文”这件事本身已经 in-distribution，SFT 阶段的 loss 是在它已经会处理的 regime 里评测的。

⚠️ 注意这条：**它让 loss 变好，但收益是“评估点更 in-distribution”，未必等价于生成质量同幅度提升。**

## 机制三：长输出维持能力（一个独立技能）

base LM 的 argmax 天然偏好**短、高概率、快速收敛**的续写，长链生成时容易退化、重复或提前收尾。32k 长序列训练让模型学会“连续几千 token 保持 coherent 且不塌”。这是一个和知识量正交的技能，SFT 数据（普遍很短）根本教不了。

## 机制四：LR annealing + 避免熵塌缩 / 灾难性遗忘

- 30B token 的**长 decay**（cosine 到很小的 LR，或 WSD 的 decay 段）本身就是被反复验证的强降 loss 手段。base→SFT 等于从高 loss 点直接跳到小数据上。
- 小 SFT 集多 epoch → 记忆表面形式、general 知识退化、输出熵急剧塌缩。midtrain 把模型留在更好的 basin 里，SFT 可以用更小 LR、更少 epoch，正则效果明显。

## 机制五：长上下文本体

- RoPE base / 注意力模式被重训过；长上下文训练对短上下文有**正迁移**（多篇工作报告过）。
- 每篇文档 token 更多 → 每步有效样本多样性更高。
- 最平凡的解释：如果 val set 里有长序列，SFT-only 在远距离 token 上 loss 会大幅升高，这部分收益和 CoT 内容无关。

---

## ⚠️ 但是：“valloss 好一点”必须先排除四个 confound

这是我最想强调的部分。你现在对比的是 `base → midtrain(30B) → SFT` vs `base → SFT`，**两组消耗的 token 数差 30B**，这不是公平比较。

<details>
<summary><b>必做的四个消融（点开）</b></summary>

| 对照 | 分离出什么 |
|---|---|
| base + 30B **通用/网页** continued pretrain → SFT | 是“多训了 30B”还是“CoT 内容” |
| base + 30B **同数据但 2k–4k 短上下文** | 是“长上下文”还是“推理内容” |
| base + 30B 同数据但**只留答案、删掉 reasoning** | reasoning 链本身的价值 |
| base + 30B **同分布 token 重复** + 同样 LR schedule | 纯 LR annealing 的贡献 |

</details>

另外请检查测量口径：

- **val set 构成**：如果 val 是 reasoning / 长文本分布，midtrain 赢几乎是必然的；在通用短问答 val 上是否还赢？
- **位置分桶 loss**：把 loss 按 token 位置（0–1k / 1k–8k / 8k–32k）切开看。如果改善全集中在长位置，那就是机制二/五；如果短位置也改善，才是机制一/四。
- **数据污染**：OpenThoughts3 清洗过，但请确认没混进你 val 对应的 benchmark（尤其 math/code）。
- **多 epoch 效应**：30B 是 OpenThoughts3 原始 token 数还是重复了多轮？重复多轮时，机制四的权重上升、机制一的“新能力”权重下降。

## 实践上的推论

1. **midtrain 的 LR 和 schedule 比数据配方更敏感**，用长 decay 到接近 SFT 起点，别用恒定 LR。
2. **不要只做 SFT 的“预热”**：midtrain 里要保留一定比例通用/长文数据，否则长上下文能力会以 general 能力为代价换来。
3. **SFT 阶段要降 LR、降 epoch**，否则 midtrain 带来的校准收益会被 SFT 的熵塌缩吃掉。
4. 评估别只看 valloss，至少补 pass@1 / maj@k 和**输出长度分布**——midtrain 后模型倾向更长输出，这本身会系统性影响这两类指标的读数。

如果你愿意把 val set 的来源和 midtrain 的 LR schedule 贴出来，我可以帮你判断你看到的收益主要落在机制一/四（真能力增益）还是机制二/五（分布匹配 + 长位置），这两者的工程含义完全不同：前者值得继续加 midtrain 数据，后者只要把 SFT 的 val 口径改一下收益可能就消失了。
