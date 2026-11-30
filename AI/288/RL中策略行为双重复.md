# RL中策略行为双重复

## 🧑‍💻 User

为什么说RL在Repeat Policy的同时也在Repeat  Behavior

---
## 😀 默认助手 (7)

## 先把两个词分开

这两句话之所以成立，前提是把 policy 和 behavior 当成**两个不同层级的东西**：

- **Policy（策略）** 是一个**分布或映射**：$\pi_\theta(a\mid s)$，即“在状态 $s$ 下动作的分布”。
- **Behavior（行为）** 是这个分布的**一次实现**：轨迹 $\tau=(s_0,a_0,s_1,a_1,\dots)$，服从 $\tau\sim\pi_\theta(\tau)$。

一个是“规格”（specification），一个是从规格里抽出来的一份具体结果（realization）。**behavior 是 policy 的采样产物，policy 是 behavior 的分布。**

## 为什么 on-policy RL 会在两个层面同时重复

关键机制在于：**训练数据只能来自策略自身**。

第 $k$ 轮的数据集是 $\mathcal{D}_k=\{\tau_i\sim\pi_{\theta_k}\}$。也就是说，每一轮所谓的“新一轮数据”，其实只是从同一个分布中重新抽取一次样本——这就是 **repeat policy**。而由于采样分布几乎没变（甚至被自己推得更集中），抽出来的轨迹与历史轨迹高度重合——这就使它同时变成了 **repeat behavior**。

从梯度形式看得很清楚：

$$
\nabla_\theta J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\big[R(\tau)\,\nabla_\theta\log\pi_\theta(\tau)\big]
$$

这个更新的本质是**在已有的样本支撑集内重新分配概率质量**：提高高回报轨迹的概率、压低低回报轨迹的概率。它**不扩张支撑集**（support），不生成 base policy 里根本不存在的模式。既然支撑集没变，那“新行为”在集合意义上就是旧行为的重排——**重复**。

再加上正反馈，重复会固化：

$$
\text{低熵}\rightarrow\text{采样更集中在少数模式}\rightarrow\text{梯度只作用在这几个模式上}\rightarrow\text{熵更低}
$$

$\pi$ 越锐利，behavior 就越像上一次的 behavior。这就是 entropy collapse、mode collapse、rollout 之间几乎逐字相同、`distinct-n` 下降，以及“pass@1 涨、pass@k 不涨”这类现象（Yue et al. 2025 一类工作的核心观察）。

## 对比：为什么 off-policy 不会必然同时重复

行为策略 $\mu$ 与目标策略 $\pi$ 可以被解耦：

| 设定 | 数据来源 | 重复 policy？ | 重复 behavior？ |
|---|---|---|---|
| SFT | 外部固定语料 | 否 | 否（数据不来自自己） |
| Off-policy、Offline RL | 别人的、过去的轨迹 | 否 | 否 |
| **On-policy RL** | **当前 $\pi_\theta$ 自己采样** | **是** | **是**（$\mu\equiv\pi$，两者同构） |

在 on-policy 里 $\mu=\pi$ 被强制绑定，于是“更新策略”和“重跑自己的行为”变成同一件事。这也正是“RL 学到了新能力”这种说法值得怀疑的地方：**变的是采样权重，不是能力边界**。

<details>
<summary><b>关键的反面情况：什么条件下“重复”会被打破</b></summary>

说“RL 只是 repeat”是一种近似描述，它成立与否取决于**新信息从哪里进来**：

1. **奖励来自环境或验证器**（单位测试、答案校验）：这是 policy 之外的信息。它能从长尾中“挑出”偶尔做对的路径——所以 RL 做的是**筛选**和**锐化**，前提是 base 模型已经能偶尔做对（支撑集里已有）。这也解释了为什么“base model 一次都做不对的题，RL 也训不出来”。
2. **外部数据注入**：拒绝采样 SFT、蒸馏、工具返回值、自博弈对手——直接打破闭环。
3. **显式探索**：温度、熵 bonus、多样性奖励、树搜索——主动扩张支撑集，区别在于“探索预算”是否足够。

所以更精确的表述是：on-policy RL 在**策略空间**上是重复的，在**概率质量分配**上是改变的；它主要是 sharpen 而非 discover。只有当奖励带来 base policy 中不存在的信息、且探索能触达新支撑集时，“repeat”才被真正打断。
</details>

<details>
<summary><b>如果你问的是另一种读法（Agent 场景的“策略重复” vs “行为重复”）</b></summary>

若这里的 Repeat Policy 指的是**流程或套路层面**的重复（总是先搜再算、总是走同一个工具调用顺序），Repeat Behavior 指**具体动作**层面的重复（同样的参数、同样的措辞、同样的循环），那结论同样是“被同时固化”，但机制不完全相同：

- 策略层的固化来自**回报归因**：某条成功轨迹里“顺序”和“内容”都被一起强化，credit assignment 分不清哪个贡献大，于是两层一起被复制。
- 行为层的固化来自**自回归的局部一致性**：一旦前缀高度相似，后续 token 的分布几乎确定，于是“同样的开头必然导致同样的结尾”。

这也是 agentic RL 里常见的“重复调用同一个工具、死循环重试”的直接来源。
</details>

**一句话总结**：on-policy RL 的训练数据分布就等于策略本身，所以“换一批数据”实质是“同一个分布再抽一次”（repeat policy）；而分布不变、支撑集不扩张、熵还在下降，抽出来的轨迹自然与历史轨迹重合（repeat behavior）。两者不是两件事，是同一件事在分布层和轨迹层的两种说法。
