# RL与SFT的核心区别

## 🧑‍💻 User

感觉rl和sft最大的区别是，rl有负向样本，例如一道题答错了，sft只告诉你对的怎么答，rl则告诉你错的是怎样的，如何避开

---
## 😀 默认助手 (7)

## 结论先放前面

你的直觉方向是对的：RL 确实利用了「失败」这一侧的信息，而 SFT 只用「成功」这一侧。但如果把区别归结为「有没有负样本」，这个判断其实并不准确，因为**负样本不是 RL 独有的东西，而且 RL 的负向信号在「信息量」上常常比 SFT 的正向监督更弱、更模糊**。

更准确的切割是下面三个维度。

## 三个更本质的区别

| 维度 | SFT | RL |
|---|---|---|
| 监督形式 | 逐 token 的标签，dense | 轨迹级标量奖励，sparse |
| 采样分布 | 示教者分布（off-policy） | 模型自身分布（on-policy） |
| 优化目标 | 匹配示教分布 $p^*(y\mid x)$ | 最大化 $\mathbb{E}[r]$，可超越示教者 |
| 上限 | 受示教数据质量/覆盖限制 | 受奖励函数质量限制 |
| 典型失败 | 连示教里的错误一起模仿 | reward hacking、熵坍缩、credit assignment |

**最本质的一条我认为是第二条**：SFT 训练在「别人怎么答」的分布上，RL 训练在「自己怎么答错」的分布上。模型的错误状态，示教数据里根本不会出现，所以只有 on-policy 采样能遇到「我已经写错了三步，现在怎么救回来」这种状态，而 recovery 能力只能靠 RL 学到。你说的「负样本」之所以有价值，价值主要在这里，而不在「负」这个字。

## 「负样本」到底在做什么

关键的一点是：**RL 的负向梯度不告诉你「错在哪」，它只是把整条序列的概率压低**。策略梯度是

$$\nabla_\theta J = \mathbb{E}\big[\nabla_\theta \log \pi_\theta(y\mid x)\cdot A\big]$$

当 $A<0$ 时，被压低的是这条 2000 token 轨迹的**整体**似然，其中也包括那些本来写对的 token，格式对了、第一步推理也对，只有最后符号抄错。所以「如何避开」这件事其实没有被传达；模型学到的往往是「少说这类话」「缩短输出」「降低熵」，甚至只是学会了「这题别碰」。

这就引出 credit assignment 难题：outcome reward 是一条轨迹一个标量，而 SFT 的 teacher forcing 给每个 token 都打了标签。**按单位梯度算，SFT 的正向监督比 RL 的负向信号「更具体」。** 这也正是 PRM 和过程监督存在的理由。

还有一个更直接的论断：**单独的负样本起不到作用，必须有基线做对比**。GRPO 里

$$A_i = \frac{r_i - \mathrm{mean}(r)}{\mathrm{std}(r)}$$

如果一组 rollout 全错（$r_i$ 全为 0），那么 $A_i \equiv 0$，也就是**梯度为零，负样本没有任何作用**。所以 RL 真正传达的是「你这条路比你另一条路差多少」，而不是「错的是什么样的」。没有同组正样本陪跑，负样本不产生信号。

<details>
<summary>几个常见的反驳，顺便说清楚</summary>

**1. SFT 里其实也有负样本。** DPO 显式用 chosen/rejected 成对数据，损失就是同时对两边升权和降权；拒绝采样微调（RFT、STaR）会把失败样本丢掉；指令微调里「这是错误做法，正确做法是……」的数据更是标准操作。区别只在形式：RL 的负样本是 loss 里的负号，SFT 的负样本是数据里的文本内容。后者反而信息量更高，因为它明说了错在哪、该怎么改。

**2. 从目标函数看，SFT 是 RL 的特例。** 把 reward 设成示教分布（或者加 forward KL 正则），SFT 就是那个 RL 问题的最优解。所以两者不是「两类范式」，而是同一套框架里采样分布和目标函数不同的两个点。

**3. 为什么实践中总是 SFT 先、RL 后。** 因为 RL 需要模型已经有**非零成功率**才能继续学习：$\pi_\theta(y^*\mid x)\approx 0$ 时永远采不到正样本，advantage 恒为 0，梯度没有信息。而 SFT 在模型完全不会的时候也能一下子注入能力。所以分工是：SFT 负责从 0 到 1 注入，RL 负责从 1 到 N 提炼与超越。

**4. RL 有一类优势是 SFT 结构上做不到的**：目标可以用奖励表达但不能用示教表达，比如长度、语气、安全边界、多个合理答案之间的取舍。这类东西没有「标准答案」可抄，只能优化。

</details>

## 一句话版本

SFT 是「看别人怎么写」，RL 是「在自己写错的地方，用相对好坏把概率质量挪过去」。负样本是手段之一，不是分野所在；真正的分野在于**采样分布从示教者换成了自己**，以及**监督从逐 token 标签退化成了稀疏标量奖励**。

---
## 🧑‍💻 User

那rft属于哪一类

---
## 😀 默认助手 (7)

## 一句话定位

RFT 是**机制上的 SFT，采样上的 RL，信号上只保留正样本**。它恰恰是「RL 的本质是负样本」这个说法的一个反例：RFT 完全没有用到负样本，却能得到相当一部分 RL 的效果。

## 拆开看三个层面

| 层面 | RFT 的做法 | 像谁 |
|---|---|---|
| 采样 | 从当前模型采样 $N$ 条，用 verifier 或 reward 筛 | RL（on-policy、探索） |
| 筛选 | 只留正确的（或 top-k），失败样本**直接扔掉** | 比 SFT 更极端的「只要正样本」 |
| 损失 | 对留下的样本做极大似然 $\mathbb{E}_{p_{\text{filtered}}}[-\log\pi_\theta]$ | SFT（纯 cross-entropy）|
| 迭代 | 通常一次性生成、训多轮；也可以重复 → expert iteration | 朴素版 policy iteration |

所以准确的名字是 **filtered behavior cloning**、**best-of-N distillation**，它跟 STaR、RAFT、expert iteration 属于同一类方法。RFT 在损失函数层面与 SFT 完全一样，区别只在**训练数据的分布来自模型自己而不是人工**。

## 它正好印证了上一轮的论点

你的原命题是「RL 有负样本所以更强」。RFT 给出的是反例：用类 RL 的采样加纯 SFT 的损失，只要正样本，就能在数学推理这类任务上拿到大部分收益。这说明 RL 真正的增量不在于「看到错误」，而在于：

1. 采样分布换成了自己的（这点 RFT 也具备）；
2. 对**相对好坏**做加权（这点 RFT 没有，所以它比 RL 弱的地方在这里，而不在负样本）。

## 放到谱系里定位

把几类方法按「样本利用率」排开，是一条连续的谱：

$$\underbrace{\text{SFT}}_{\text{固定示教}} \longrightarrow \underbrace{\text{RFT / STaR}}_{\text{只留 } r=1} \longrightarrow \underbrace{\text{RWR / weighted RFT}}_{w=e^{r/\beta}} \longrightarrow \underbrace{\text{DPO}}_{\text{成对正负}} \longrightarrow \underbrace{\text{PPO / GRPO}}_{\text{on-policy 双符号}}$$

有意思的是，**RFT 是 RWR（reward-weighted regression）在 $\beta \to 0$ 时的极限**：权重 $e^{r/\beta}$ 退化成 $1[r=1]$ 的硬指示函数。也就是说，RFT 就是「用 0/1 优势做加权的策略梯度，但丢掉了 importance weight」。这就是它和真 RL 最技术性的差别：**没有重要性采样校正，也没有 baseline**。

从散度上看，SFT 或 RFT 最小化的是对筛选后分布的前向 KL：

$$\mathbb{E}_{p_{\text{filtered}}}[-\log \pi_\theta] = \mathrm{KL}(p_{\text{filtered}}\,\|\,\pi_\theta) + H(p_{\text{filtered}})$$

前向 KL 会倾向于覆盖所有模式，所以 RFT 会尽量把它们都拟合到；带熵正则的 on-policy RL 更接近反向 KL，向高奖励区域收缩。这个差异在实践中表现为：**RFT 倾向于锐化分布，pass@1 会涨，但 pass@k 和多样性容易下降；RL 有保持或扩大支撑集的能力**。

<details>
<summary>它算不算「offline RL」？</summary>

数据由模型自己生成、然后固定下来训多轮，这个意义上算 offline 的 policy improvement；但它没有 value function、没有 bootstrapping、也没有 pessimism（CQL/BEAR 那一套），所以不是教科书意义上的 offline RL，更像是**跳过了策略评估的近似策略迭代**。数据一旦陈旧，就是纯分布漂移问题，而不是 OOD 动作高估问题。

</details>

## RFT 的两个真实短板

1. **成功率门槛**：$p(\text{success})$ 太低时，筛完剩下几条甚至零条，直接退化成噪声。这就是为什么它前面还需要 SFT 冷启动。
2. **把失败轨迹里的正确 token 一起扔了**：一条 2000 token 的推理，前 1990 步都对，最后算错，整条丢弃。这恰恰是上一轮说的 credit assignment 浪费。要救回来，就得靠「错误示范加逐步纠正」的 SFT 数据或过程奖励，而那又是**把负样本塞回 SFT 数据里**的做法。

## 收束

RFT 处于 SFT 与 RL 之间：数据生成具有 RL 的特征，优化方式属于 SFT，样本利用则采取了「只要对的」的极端策略。所以它既说明「负样本不是 RL 的门票」，也说明「RL 比 RFT 多的东西是对相对好坏的加权，不是对错误的描述」。
