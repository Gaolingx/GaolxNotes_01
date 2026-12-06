# LLM的SFT通常跑几个epoch

## 🧑‍💻 User

llm的sft一般跑几个epoch

---
## 😀 默认助手 (7)

## 一句话结论

**大多数情况下是 1～3 个 epoch**，具体取决于数据量和微调方式：

| 场景 | 常见 epoch 范围 | 备注 |
|---|---|---|
| 数据量小（几千条）全参微调 SFT | 3～5 | 容易过拟合，必须留验证集 |
| 中等数据量（1w～10w 条） | 2～3 | 最主流的默认值 |
| 大数据量（几十万～百万级） | 1～2 | 一轮的 token 数已经足够 |
| LoRA / QLoRA | 3～5（甚至 5～10） | 可训练参数少，需要更多步数才能学会 |
| 高质量小样本对齐（LIMA 风格，1k 级） | 1～3 | 更看重数据质量而非重复次数 |

---

## 为什么是这个范围

<details>
<summary><b>核心逻辑：SFT 看的是“见过的 token 总量”，不是 epoch 数</b>（点击展开）</summary>

SFT 阶段的数据量比预训练小 3～5 个数量级，模型很快就能拟合。经验上：

- 一轮训练所覆盖的 token 数达到 $10^8$ 量级时通常已经够用；如果再重复同一批数据，边际收益会迅速衰减。
- 公开配方参考（大致数值，会随版本调整）：
  - Vicuna / Alpaca：3 epochs
  - Zephyr：1 epoch（UltraChat ~200k）
  - Llama 2 Chat / Llama 3 Instruct：约 2 epochs 量级
  - Tulu 3、OLMo 等开放配方：多为 1～2 epochs

所以判断标准更接近：**总 step/token 数 + 验证集曲线**，而不是“跑几个 epoch 好看”。

</details>

<details>
<summary><b>数据量越大，应减少 epoch 数；用 LoRA 则应增加 epoch 数</b>（点击展开）</summary>

- 数据少（$<$ 5k 条）时，1 epoch 的步数太少，学不动；通常需要 3～5 轮。但同时要更早停止。
- 数据多（$>$ 10w 条）时，1 轮就有几十万步，跑到 3 轮基本会开始记忆训练集，并损害通用能力。
- LoRA 只更新低秩增量，等效“学习容量”小，因此同样数据下往往需要更多 epoch 才能收敛；实践中 3～5 是很常见的起点。

</details>

---

## 怎么判断该停在第几个 epoch

<details>
<summary><b>过拟合/退化的信号清单</b>（点击展开）</summary>

1. **验证集 loss 反弹**：最直接的信号，训练 loss 还在降但 eval loss 抬头。
2. **通用能力下降**：MMLU / GSM8K / 代码题上明显掉分，说明发生灾难性遗忘。
3. **风格塌缩**：回答变短、变得模板化、开头永远是同一句、出现重复 token。
4. **指令泛化变差**：在没见过的指令格式上表现下降（SFT 数据风格过于单一时尤其明显）。
5. **输出变“啰嗦”**：模型学会了数据里的长度分布，而不是“正确性”。

</details>

<details>
<summary><b>实操建议</b>（点击展开）</summary>

- 默认从 **2 epochs** 起步，每半个 epoch 存一次 checkpoint，最后按验证集和下游 benchmark 挑，而不是按训练 loss 挑。
- 设 `save_steps` 密一点（每 200～500 step），SFT 的最优 checkpoint 经常在“看起来还没训完”的位置。
- 用 **early stopping**（patience 1～2 个 eval 周期）比手调 epoch 更省事。
- 训练时只对 assistant 部分算 loss（用 `-100` mask 掉 prompt），否则有效 token 数会被 system/user 部分稀释，epoch 数的直觉会失真。
- 如果你想省事：**数据质量 $>$ epoch 数**。把数据去重、清洗、去掉低质样本，收益通常大于多跑一轮。
- 小数据 + 全参微调时，可以调低 LR（如 $1\text{e-}5$）配合 3 epochs，比高 LR 跑 1 epoch 更稳。

</details>

---

**简版**：数据少就 3～5，数据中等就 2～3，数据大就 1～2；LoRA 往上加；最终以验证集和下游评测为准，不要凭感觉定 epoch。
