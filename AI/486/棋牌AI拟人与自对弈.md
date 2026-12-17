# 棋牌AI拟人与自对弈

## 🧑‍💻 User

试着训练了一下某个棋牌类的ai，感觉试用bc+内置ai对抗训练出来的ai味很大  ，不知道怎么形容感觉训练完之后远不如我拉下来的人类数据. 最优解是不是直接和高分段人类对练？ 这又比较麻烦 做自博弈的话我接触的少需要了解一下怎么做比较好 

---
## 😀 默认助手 (7)

先给结论：**你遇到的问题大概率不是“训练不够”，而是把“像人”和“强”这两个目标混在一起优化了**。BC（行为克隆）在优化“像人”，自对弈在优化“赢”，而你的对手又是一个低多样性的内置 bot——两个目标一起作用，产出的就是“披着人类数据外衣、实际在欺负 bot”的策略。人类数据本身没问题，是你拿它当“初始化”之后被自对弈带偏了。

---

## 一、“AI味”到底是什么——把它拆成可测量的东西

你说的“AI味”其实可以分解成三个可度量的失效模式，这样才好对症下药：

| 现象 | 技术本质 | 指标 |
|---|---|---|
| 同一个局面永远走同一条线 | 策略坍缩成确定性（argmax） | 状态条件熵 $H(\pi(\cdot\mid s))$ 远低于人类 |
| 打法“不像人”但说不上哪不对 | 策略分布与人类分布可区分 | 判别器 AUC（bot vs 人类轨迹）偏高 |
| 打特定对手很猛，换人就崩 | 对内置 bot 过拟合 | 对人类的 exploitability 高 |

第三条最关键：**内置 AI 通常是一个固定的、弱且低多样性的策略**。你拿它当唯一对手做自对弈，模型学到的最优解是“怎么欺负这个 bot”，这套策略在人类分布上是一条极窄的剥削线。这就是“味儿”的主要来源。

补充两个不完全信息博弈特有、且极容易踩的坑：

1. **确定性策略在不完全信息博弈里天然可被剥削**。库恩扑克都能证明：纯策略必被反制。人类数据里隐含的混合策略（有时诈、有时不诈）在 CE 训练 + argmax 推理下会被压成众数，而“众数动作”往往是最平庸、最保守的那个 → 表现就是“该凶的时候怂，该怂的时候莫名其妙凶”。
2. **BC 的复合误差**：你只在人类访问过的状态上有标签。模型自己跑起来会漂到分布外状态，那些地方它从没见过标签，行为就随机化/退化。这不是数据量能解决的，是 DAgger 那篇论文的核心结论。

---

## 二、“直接和高分段人类对练”是最优解吗？

**不是最优，而且这个问法本身把两件事混了。**

- 如果你要的是**“像人的对手”**（PvE、反作弊对抗、需要不被识别为 bot）：那目标函数就该是“与人类轨迹不可区分”，高分段人类数据是**最值钱的资产**，但正确用法是当 **prior + 判别器目标 + 评估基准**，而不是“拉来对练”。
- 如果你要的是**“强 AI”**：那必须走向均衡（CFR 族）或高质量自对弈，人类数据只是 bootstrap 和正则项。

关于“在线找高分人类对练”：成本高、非平稳、拿不到梯度，本质上是 **population-based RL 且对手池固定**。它不优于“把高分段人类的完整对局日志做成离线数据集 + 高质量对手模型”。**你要的是数据，不是实时对练。**

真正的最优解按性价比排序是：

$$\text{过滤后的高质量人类日志}\ \gg\ \text{人类行为克隆先验}\ >\ \text{多样化对手池自对弈}\ \gg\ \text{在线找真人打}$$

---

## 三、自对弈怎么做才对（按你的棋牌类型分支）

这是你最该补的部分。**先确认你的游戏是完全信息还是不完全信息，两者算法完全不同，用错了必出 AI 味。**

### A. 完全信息类（象棋、围棋、五子棋）

用 AlphaZero / MuZero 套路，但**必须加人类先验正则**，否则自对弈会收敛到“超人类但风格外星”的策略——这正是 KataGo 早期的问题，它后来加人类棋谱辅助目标后，不仅更像人，棋力也提升了。你的情况和它一模一样。

关键点：
- MCTS + policy/value 双头，不要用纯 PPO。
- **League / PSRO**：维护历史 checkpoint 池 + 人类行为模型，按 PFSP（优先采样难打的对手）采样，别只打一个 bot。
- 加 **auxiliary head**：预测人类下一步动作、预测人类胜率，主 loss 加 $\lambda \cdot \text{CE}_{\text{human}}$。
- 定期训练 **exploiter**（专门打主 agent 的 agent），它的胜率就是你的“AI味”体检报告。

### B. 不完全信息类（斗地主、麻将、掼蛋、德州）

**别用 naive PPO 自对弈**，它收敛到的是可被剥削的纳什近似而不是均衡，而且行为会很怪。正确路线：

1. **CFR 族**：外部采样 MCCFR / DCFR / Linear CFR，小规模游戏能直接解到低 exploitability。
2. 大规模（斗地主/麻将）用 **Deep CFR / ReBeL / 近似均衡 + 深度网络**。参考 **DouZero**（斗地主，DMC 自对弈）、**Suphx**（麻将，oracle guiding + 全局奖励预测 + 运行时策略自适应）、**Pluribus / Libratus**（德州，CFR）。
3. **混合目标**：主 loss = RL 目标 + $\lambda \cdot \text{BC}_{\text{human}}$，把人类数据当正则而不是初始化。这一项直接决定“人味”。
4. **GAIL / AIRL**：如果你明确要“不被认出来是 bot”，这是最对口的框架——判别器直接优化“人类轨迹和 bot 轨迹不可区分”，不需要最优标签。比纯 BC 强，因为它优化的是轨迹分布而非单步动作。

---

## 四、给你一份可落地的优先级清单

```text
P0  修数据（最高回报，很多人跳过）
    - 按胜率/分段过滤，剔除挂机、送分、串通、tilt 局
    - 动作空间对齐人类感知粒度（粒度错 = 学噪声）
    - 保留整手/整局序列，别只存单步决策（手牌一致性靠这个）

P1  把内置 AI 从"唯一对手"降级为"对手池里的一个"
    - 历史 checkpoint + 人类模型 + 规则 bot 混合，PFSP 采样
    - 这一步大概率能消掉一半的"AI味"

P2  BC 改成 DAgger / 离线RL
    - 让模型自己跑，在它visited的状态上补标签（人类或强模型）
    - 或者直接上 CQL / IQL / Decision Transformer，容忍人类数据次优

P3  显式建模混合策略
    - 推理端采样而非 argmax，但按状态难度校准熵（人类不是均匀随机）
    - 加 personality / style latent，别让所有人格平均成一个四不像

P4  对抗式拟人（若目标是"不可识别"）
    - 训练判别器 bot vs 人类，用它的 AUC 当核心指标
    - GAIL/AIRL 微调
```

---

## 五、你“感觉不如人类数据”其实是个评估假象

你现在多半是在**拿模型和自己脑内的人类印象比**。建三个离线指标，它们会直接告诉你问题在哪：

1. **对人类的 exploitability**：$\epsilon(\sigma)=\tfrac12\big(\max_{\sigma_1'}u_1(\sigma_1',\sigma_2)+\max_{\sigma_2'}u_2(\sigma_1,\sigma_2')\big)$。如果对人类远高于对内置 bot，说明就是过拟合 bot。
2. **判别器 AUC**：bot 轨迹 vs 人类轨迹。这就是“AI味”的定量版。
3. **状态条件熵对比**：按局面难度分桶，比 $H(\pi_{\text{bot}})$ 和 $H(\pi_{\text{human}})$。低熵桶就是“机器人感”的来源。

---

<details>
<summary><b>论文/项目索引（点开）</b></summary>

- DAgger（Ross & Bagnell, 2011）— 复合误差的标准解法
- KataGo 人类风格模型 + 《Accelerating Self-Play Learning in Go》— 自对弈加人类先验的范本
- AlphaStar（Vinyals et al., 2019）— league + PFSP + main/league exploiter
- DouZero（ICML 2021）/ PerfectDou — 斗地主自对弈基线
- Suphx（arXiv 2003.13590）— 麻将，最贴近“棋牌+人类数据”的工程参考
- Deep CFR（Brown et al., 2019）/ ReBeL（2020）/ Pluribus（2019）
- GAIL（Ho & Ermon, 2016）/ AIRL（Fu et al., 2017）
- CQL（Kumar et al., 2020）/ IQL（Kostrikov et al., 2021）
- PSRO（Lanctot et al., 2017）

</details>

---

**一句话回答你的问题**：不是“去和高分段人类对练”，而是 **“高分段人类数据当先验和判别目标 + 对手池化自对弈（按博弈类型选 CFR 或 AlphaZero）+ DAgger 修分布漂移”**。你现在缺的主要是 P1（对手池）和 P3（混合策略），不是更多数据。

如果你告诉我具体是哪个游戏（斗地主/麻将/象棋/掼蛋？），我可以把上面的路线收敛成一套具体的网络结构和 loss 配方。

---
## 🧑‍💻 User

如何避免纯自博弈造成的ai龟缩 或是找到其他游戏漏洞。 

---
## 😀 默认助手 (7)

先给你一个判断标准，因为“龟缩”有两种，解法完全相反——**别一上来就强制它变凶**。

## 一、先分清：是“可被剥削的假龟缩”，还是“均衡性的真保守”

| 类型 | 表现 | 判定 | 该不该修 |
|---|---|---|---|
| **假龟缩**（病态） | 对同类弱，对激进型暴跌；人类一凶它就崩 | 训练一个 exploiter 打它，胜率 $>60\%$ | 必须修 |
| **真保守**（均衡） | 看起来一直弃牌或一直不进攻，但谁都剥削不动 | exploiter 胜率 $\approx 55\%$ 以内 | 别乱改 |

用 NashConv 量：

$$\text{NashConv}(\pi)=\sum_i\Big(\max_{\pi_i'} u_i(\pi_i',\pi_{-i})-u_i(\pi)\Big)$$

**关键认知：在不完全信息博弈里，人类的“凶”往往是过度诈唬，均衡本身就比人类保守。** 如果你的 exploiter 打不穿它，那它可能只是“不像人”，不是“弱”。你上一轮说的“AI味”，有一部分是风格问题，不是强度问题，这两件事要分开治。

---

## 二、纯自对弈为什么会龟缩——四个机制，缺一不可地对号入座

### 1. 共演化的“互相劝退”坍缩（最常见）
双方都发现“进攻会被反制”，于是同时退到低方差策略，然后**再没有梯度信号告诉它们“其实进攻能赢”**——因为对手也不进攻，进攻的收益为负。这是典型的**互惠性次优均衡**。CFR 不会掉进去（regret matching 天然覆盖所有动作），但 **PPO 或 DQN 自对弈极容易掉进去**。

### 2. 探索坍缩 + 稀有动作死循环 ⚠️（棋牌类重灾区）
某个进攻动作在早期采样率 <1%，它的 $Q$ 估计一直是噪声 → 策略避开它 → 采样更少 → $Q$ 永远不准。**自我强化的“动作饿死”**。斗地主里的特殊牌型、麻将里的冒险立直，全死在这。

### 3. 方差与信用分配
进攻的收益是高方差、延迟的（这手牌冲了，20 步后才知道对错）。TD bootstrapping 在长 horizon 下会系统性低估激进线。**如果你的 value 网络对激进状态的胜率预测系统性偏低，它就永远不会凶。** 这是个可以直接验证的 bug，不是玄学。

### 4. 单对手过拟合
只有一个 bot 当对手时，最优响应是“针对这个 bot 的窄策略”，而这个窄策略往往是极端的保守或极端的剥削，两者都不是均衡。

---

## 三、解法：四层，按性价比排序

### 第 1 层：对手池化（核心中的核心，能解决 60% 问题）

单对手自对弈是根因，别在 loss 上打补丁。

```text
对手池 = {
  历史 checkpoint（保留每 N 轮的，尤其早期的"野蛮"版本）,
  人类行为模型（BC 出来的，人类怎么打它就怎么打）,
  规则 bot 变体（激进型/保守型/随机型/作弊型各一个）,
  Exploiter（专打当前主 agent 的）,
}
采样策略：PFSP（优先打"当前胜率 30%~70%"的对手，太难太易都不学东西）
```

- **PSRO**：不要只做 best-response，用 meta-game + meta-strategy solver（Nash 或 rectified Nash）在池子上求混合，防止两个 agent 来回骑驴。
- **Exploiter 是必须的**，不是可选项。它唯一的工作就是证明主 agent 龟缩是错的——**没有 exploiter，你的 agent 永远不知道自己龟缩了**。AlphaStar 的 main exploiter 就是这个角色。
- **保留早期的野蛮 checkpoint**。这是最便宜的反龟缩手段：一个“什么都敢冲”的旧版本会把主 agent 打醒。很多人的池子只留最近 10 个 ckpt，全是收敛后的保守鬼，等于没池子。

### 第 2 层：显式多样性（防坍缩的保险）

- **Quality-Diversity / MAP-Elites**：按行为描述子（如“平均进攻频率”“平均弃牌率”）分箱，每箱留最优。强制覆盖行为空间。
- **DvD（Diversity via Determinants）** 或行为嵌入的 DPP 采样。
- **人格 latent**：训练时给 agent 输入一个风格向量，采样不同风格各训一个 policy head。好处是既能覆盖行为空间，又能在推理时按需选“凶”或“稳”。
- **行为熵正则**：对策略输出的熵加下界约束（不是均匀熵，是“别低于同局面人类熵的 X%”）。

### 第 3 层：修目标函数里那些悄悄制造保守的东西

逐项检查，这些都是“看起来无害、实际在奖励龟缩”的旋钮：

| 可疑项 | 为什么导致龟缩 | 怎么改 |
|---|---|---|
| **KL 正则指向参考策略** | 参考策略是保守的人类均值 → 被拉回保守 | 降系数，或参考策略换成“激进版人类” |
| **TD bootstrapping + 稀疏奖励** | 低估激进线 | 改 **Monte Carlo 回报**（DouZero 用 DMC 就是这原因）或加 $n$-step |
| **熵系数过高** | 变成均匀随机、乱来（另一种 AI 味） | 按状态难度调，别全局常数 |
| **价值损失权重过大** | policy 梯度被压制，只学保守 | 检查 policy loss 和 value loss 量级比 |
| **奖励只给终局 ±1** | 长 horizon 方差爆炸 | 用**势函数 shaping**（potential-based，不改变最优策略）或辅助 value head（手牌强度/场面优势） |
| **负奖励惩罚** | 有惩罚项就必然保守 | 零和博弈里别加无关惩罚 |

**必做的体检**：拿 value 网络预测的胜率 vs 实际胜率做校准曲线。如果激进状态上系统性低估 → 这就是龟缩的直接来源，改 value 而不改 policy。

### 第 4 层：探索必须在“策略层”，不能在“动作层”

这条最容易做错：

- **❌ 动作上加 ε-greedy 或高斯噪声**：在扑克里随机诈唬必被惩罚，学到的是“诈唬 = 亏”，反而更龟缩。
- **✅ 策略层探索**：CFR 的 regret matching（自然覆盖全动作）、AlphaZero 的 Dirichlet root noise + 温度采样、PSRO 的混合策略。
- **✅ 反事实强制探索**：周期性跑“强制进攻”rollout 收集反事实数据，专门喂给稀有动作的 $Q$ 估计。这才是打破“稀有动作饿死”的唯一有效办法。
- **✅ Opacity/Playout-cap**：AlphaZero 的 playout cap randomization，一部分对局用低成本快速下完，增加局面覆盖。

**乐观主义**也有效：对未见过的动作做乐观初始化（UCB 式加 bonus），或 OPPO 这类 optimistic policy optimization。悲观初始化 = 天生龟缩。

---

## 四、“找到其他游戏漏洞”——把 exploiter 变成漏洞探测器

你问的“找到其他游戏漏洞”其实就是 **specification gaming / reward hacking 的检测**。标准做法：

### A. 主动找：Exploiter 循环

```text
loop:
  冻结主 agent
  训练 exploiter 最大化 winrate（可以用任意手段，包括自对弈+搜索+
    畸形动作，甚至允许它查规则文档）
  若 exploiter winrate > 55%:
     冻结 exploiter → 加入主 agent 的对手池 → 主 agent 学反制
  同时人工审查 exploiter 的典型对局：
     如果它赢的方式"人类不可能做到" → 是游戏 bug，去修环境
     如果它赢的方式"人类只是没想到" → 是策略盲区，进池子
```

这个循环同时干了两件事：**发现漏洞** 和 **修补漏洞**。Pluribus/Libratus 人类对抗前的准备、AlphaStar 的 exploiter 阶段，都是这个东西。

### B. 被动查：信息泄漏与实现 bug 审计

棋牌类最致命的漏洞是 **observation 泄漏**——你的 agent 会 100% 找到它，而且你从胜率上看不出来。

```text
必查清单：
□ 探针攻击：冻结 agent，用一个小分类器从 observation 预测
   对手手牌/牌堆顺序/未来发牌
   → AUC 若显著高于随机基线，说明有泄漏（RNG 与状态相关、
     时间戳、动作延迟、内存复用、日志字段）
□ 动作时序：思考时间/动作间隔是否与牌力相关（人类会读，bot 也一定会读）
□ 动作空间越界：同时动作、撤销/取消、重复提交
□ 随机源：agent 能否通过某种动作影响 RNG 或 seed
□ 稀有分支：某些规则分支（流局、特殊牌型、倍率）实现是否正确
□ 不变式校验：每步跑一次规则引擎一致性检查，非法状态立刻报警
□ 对照 sanity bot：规则型 bot 打不过一个随机 bot → 环境有问题
```

### C. 退化行为的统计探测

```text
- 状态条件动作熵：找熵接近 0 的高频状态 → 死循环/确定性塌缩
- 状态访问分布：和人类分布做 KL，找 bot 独有状态 → 非自然策略
- 序列重复检测：同一手牌内出现完全相同的决策序列
- 判别器 AUC：bot 轨迹 vs 人类轨迹，这就是"AI味"的定量指标
- 对抗性状态挖掘：用梯度搜索找 agent 行为最怪的局面，人工看
```

---

## 五、一张决策表，按你的症状对号

| 症状 | 大概率原因 | 先动哪个 |
|---|---|---|
| 双方都保守，但换激进对手就崩 | 共演化坍缩 + 单对手过拟合 | 加对手池 + exploiter |
| 某个关键动作几乎不出现 | 稀有动作饿死 | 反事实强制探索 + MC 回报 |
| 进攻决策上价值预测偏低 | value 校准错误 | 修 value，别动 policy |
| 人类一凶就输，bot 之间打没事 | 池子太窄，缺激进型对手 | 加激进 bot + 人类模型进池 |
| 会走人类不可能的操作还赢 | **游戏 bug** | 停训练，先修环境 |
| exploiter 打不穿它，但你嫌它丑 | 风格问题，非强度问题 | 走 GAIL/拟人，不要改强度目标 |

---

<details>
<summary><b>几个具体的技术参考</b></summary>

- **AlphaStar (2019)** — league + main/league exploiter + PFSP，反龟缩与漏洞发现的工业级范本
- **PSRO / Rectified Nash (Lanctot 2017, Balduzzi 2019)** — 对手池的博弈论骨架
- **DvD (Parker-Holder et al. 2020)** — 多样性度量进奖励，防行为坍缩
- **MAP-Elites / Quality-Diversity** — 行为分箱保多样性
- **DouZero (2021)** — 用 DMC（MC 回报）绕开 TD 对激进线的低估
- **Suphx (2020)** — oracle guiding 解决长 horizon 信用分配，麻将场景直接可抄
- **OPPO (Cai et al. 2019)** — optimistic 优化，逃离保守均衡
- **Open-Ended Learning Leads to Generally Capable Agents (2021)** — 开放式课程与多样性

</details>

---

**一句话总结**：龟缩几乎从不是“策略网络学坏了”，而是 **①对手池太窄 ②稀有动作饿死 ③value 对激进线系统性低估** 这三件事之一。先用 exploiter 测出它是不是真的可被剥削——如果剥削不动，你遇到的是风格问题而不是强度问题，别用加强度的手段去治风格。

---
## 🧑‍💻 User

如何对自博弈的过程评估呢

---
## 😀 默认助手 (7)

先讲最容易犯的错误，因为它会让你上面所有指标都白算：

> **自对弈的 winrate 在对称设定下恒等于 50%，它不含任何信息。** 你每天看到“今天胜率 51%，好像进步了”，这是噪声。**过程评估的第一原则：所有强度指标必须锚定在冻结的外部参照物上，不能和当前自己比。**

---

## 一、过程评估盯三条曲线，不看一条

自对弈的健康度是**三维**的，只看强度会漏掉所有崩溃前兆：

| 强度（vs 锚点） | 可剥削性 | 多样性 | 诊断 |
|---|---|---|---|
| ↑ | ↓ | 稳定 | ✅ 健康 |
| ↑ | ↑ | ↓ | ⚠️ 过拟合池/假进步，2~5 万局后必崩 |
| ↑ | ↓ | ↓ | ⚠️ 收敛到窄均衡，进度会封顶 |
| → 平 | → 平 | ↓ | ❌ 探索死锁（稀有动作饿死） |
| 来回震荡 | 来回震荡 | 稳 | ❌ 策略循环/骑驴，meta-solver 坏了 |
| ↑ | ↑ | ↑ | ⚠️ 泛化变好但强度虚高，检查评估口径 |

**“强度涨、可剥削性也涨”是最危险的组合**——它意味着 agent 在欺负自己人，不是在变强。这条曲线组合是你上一轮“AI味 + 龟缩”问题的早期预警信号，比最终指标早出现几万局。

---

## 二、核心工件：交叉对战矩阵（Cross-Play Matrix）

这是自对弈过程监控中**信息密度最高的单一产物**，比任何单条曲线都重要。

每 $N$ 个迭代，把当前 checkpoint、历史 checkpoint、固定锚点 bot、人类行为模型、exploiter 全部两两对战，得到 $M \in \mathbb{R}^{n\times n}$，$M_{ij}$ = $i$ 对 $j$ 的期望收益。

有了这个矩阵，你可以一次算出六类指标：

### 1. 排名（但别用朴素 Elo）

Elo 的前提是**传递性**（$A>B, B>C \Rightarrow A>C$），而棋牌类三种族经常非传递——风格相克（快攻克制龟缩、龟缩克制乱打、乱打克制快攻）会直接造出循环。用朴素 Elo 排名会**系统性把循环中的某个 agent 排到第一**。

改用：

- **mElo**（Balduzzi et al. 2018）：把 Elo 推广到 N 人、非零和、非传递，直接在 $M$ 上做最小二乘拟合。
- **α-Rank**（Omidshafiei et al. 2019）：在策略组合上建马尔可夫链，转移概率
  $$\rho_{ij}\propto \frac{1}{1+\exp\!\big(-\alpha(M_{ij}-M_{ji})\big)}$$
  平稳分布 $\pi$ 就是排名，且能识别“Nash 支撑集”（哪些 agent 真正重要）。
- **Nash averaging**（Balduzzi 2018）：解 meta-game 的 Nash，用混合权重给 agent 打加权分。**强烈推荐**，因为它对“只会打某一种风格的专家”自动降权。

### 2. 有效秩 → 池子塌缩的早期警报

$$p_k=\frac{\sigma_k}{\sum_j \sigma_j},\quad \text{effRank}=e^{-\sum_k p_k\ln p_k}$$

$\sigma_k$ 是 $M$ 的奇异值。**有效秩掉到 3 以下 = 池子里只剩两三种风格在互相打**，多样性已经塌了，虽然强度可能还在涨。这是比“行为熵”更灵敏的池级指标。

### 3. 非传递性强度 → 循环检测

统计 $M$ 里三元素循环的占比（$i\to j\to k\to i$ 且反向不成立）：

$$\text{Intransitivity} = \frac{\#\{\text{3-cycles}\}}{\binom{n}{3}}$$

- 接近 0：池子已经同质化，风格趋同。
- **稳定在 0.1~0.3**：健康，说明存在风格互克，meta-game 是非平凡的。
- **持续上升 + 强度震荡**：进入骑驴循环，你的 meta-solver 或对手采样有问题。

### 4. 主对角线外最差表现（worst-case）

$$\text{WorstCase}_i = \min_{j\neq i} M_{ij}$$

强度指标看平均，**稳健性看最差**。龟缩型 agent 的典型特征是平均分还行、WorstCase 崩盘。这条曲线对“AI味”的敏感度远高于平均胜率。

### 5. 对抗固定锚点的绝对胜率（防 Elo 通胀）

矩阵里一定要有**永不更新的锚点**：规则 bot 若干、早期 checkpoint、人类行为模型。整个训练过程中锚点胜率曲线是唯一无漂移的强度刻度。

### 6. Meta-Nash 支撑集大小

解 meta-game Nash 后，权重非零的 agent 数量。支撑集从 20 缩到 3，说明池子在退化。

---

## 三、指标清单，按“便宜 → 昂贵”分档，按此节奏跑

### 档位 A：每次迭代都跑（秒级～分钟级）

```text
□ policy 熵 H(π(·|s)) 按局面难度分桶      → 坍缩警报
□ 相邻 checkpoint 的策略 KL                → 变化速率（太快=不稳，太慢=没在学）
□ value 校准：预测胜率 vs 实际胜率（ECE）  → 龟缩的直接来源
□ TD error 幅度 / explained variance       → 价值网络健康度
□ 稀有动作访问率（最冷门 10 个动作的采样占比）→ 动作饿死
□ 自对弈对局结局分布（是否一边倒/全和棋）  → 训练信号 SNR
□ 状态覆盖：新状态率、状态访问熵          → 探索是否还在推进
□ 规则引擎不变式违规次数                    → bug/漏洞即时报警
```

> **PPO/AlphaZero 额外**：clip fraction、importance weight ESS、MCTS 根策略与网络策略的 KL（搜索增量）、搜索 value 与网络 value 的差（bootstrapping 健康度）。
> **CFR 额外**：每 infoset 的 regret 分布（找 regret 巨大的 infoset = 没学会的局面）、regret matching 的动作覆盖。

### 档位 B：每 N 次迭代（千局级，分钟～小时级）

```text
□ 对 3~5 个固定锚点的胜率（Wilson 95% CI）→ 无漂移强度曲线
□ 一个预算固定的新鲜 exploiter 的胜率       → 可剥削性曲线
□ 行为嵌入 + 聚类数（UMAP+HDBSCAN）        → 风格数量
□ 与人类的判别器 AUC                       → "AI味"定量曲线
□ 人类数据上的 BC 准确率 / 动作分布 KL      → 拟人度是否在退化
□ 按 MMR 分桶的人类胜率                    → 唯一的真实产品指标
```

### 档位 C：每 M 次迭代（完整矩阵，小时级）

```text
□ 完整交叉对战矩阵 M
□ mElo / α-Rank / Nash averaging 排名
□ 有效秩、非传递性、WorstCase
□ Meta-Nash 支撑集与权重分布
□ 精确/近似 exploitable（小游戏）；LBR 下界（大游戏）
□ 探针攻击：从 observation 预测隐藏手牌，AUC 变化趋势
```

---

## 四、可剥削性怎么测才靠谱（这是个工程难点）

大游戏的精确 exploitability 算不出来。用三层近似，别只用一个：

1. **LBR（Local Best Response）**——便宜、确定、给出 exploitability 的**下界**。适合每轮都算。
2. **预算固定的 exploiter**——每次训练固定步数/局数，否则你无法区分“主 agent 变稳”和“exploiter 变强”。**必须冻结预算**，这是最常见的评估污染源。
3. **跨版本 exploiter 迁移**——上一轮的 exploiter 打这一轮的主 agent。如果胜率大幅下降，说明真的变稳了；如果没降，说明你在原地打转。

$$\text{Exploitability 下界} \approx \max_{\pi'\in\mathcal{E}} u(\pi',\pi) - u(\pi,\pi)$$

注意：**exploiter 胜率上升不一定是坏事**——可能是 exploiter 学得更好了。所以要么冻结预算，要么看“同一批 exploiter 的胜率是否下降”。

---

## 五、按算法族，曲线形状怎么读

### CFR 族（斗地主/麻将/德扑）

画 **exploitability vs 迭代次数的 log-log 图**：

$$\varepsilon_T = O\!\left(\frac{1}{\sqrt{T}}\right)\ \text{(vanilla MCCFR)},\quad \text{DCFR 更快}$$

判读：
- 斜率接近理论值 → 健康。
- **斜率变缓（曲线抬平）** → 没在收敛，检查采样覆盖或 infoset 抽象是否过粗。
- **曲线上翘** → 采样或实现有 bug，立刻停。

### AlphaZero / PPO 族（象棋/围棋）

判读组合：
- **对锚点 Elo 曲线**：应该单调上升，出现平台期超过 30% 训练时长 = 探索死锁。
- **搜索增量（MCTS 策略 vs 网络策略 KL）**：健康是稳态在一个非零值；掉到 0 说明搜索不再带来信息（网络已经追上搜索，或搜索坏了）。
- **策略熵**：应该缓慢下降后稳定，**突然跳水 = 坍缩**，**不降 = 没在学**。
- **自对弈胜率**：只能看它是不是明显偏离 50%（偏离说明不对称 bug 或先手优势未建模），别当进步指标。

---

## 六、病态信号 → 诊断表（贴在训练脚本旁边）

| 观察到的信号 | 大概率病因 | 立即动作 |
|---|---|---|
| 对锚点强度涨，但新鲜 exploiter 也涨 | 过拟合池 | 扩池 + 加激进 archetype |
| 有效秩持续下降 | 风格趋同 | 加多样性目标 / 保留早期野蛮 ckpt |
| 熵曲线跳水 | 探索坍缩 | 降 KL 系数 / 提采样温度 / 加熵下界 |
| 最冷门动作采样占比 → 0 | 动作饿死 | 反事实强制探索 + MC 回报 |
| 非传递性进 0，强度震荡 | 骑驴循环 | 换 Nash averaging / rectified Nash |
| value ECE 在某类局面特别高 | 价值失准 → 龟缩 | 修 value，别动 policy |
| 探针 AUC 上升 | **信息泄漏** | 停训练，审计 observation |
| 规则不变式违规 > 0 | **环境 bug** | 停训练，修模拟器 |
| 训练胜率与评估胜率 gap 拉大 | 评估污染 / 过拟合评估集 | 换评估种子，加锚点 |
| 荒庄/和棋率异常升高 | 奖励或规则实现错 | 查规则引擎 |

---

## 七、评估协议里最容易踩的五个工程坑

1. **样本量与置信区间**。要检测 5% 的胜率差（$\alpha=0.05$, power 0.8）每组大约需要
   $$n \approx \frac{2(z_{1-\alpha/2}+z_{1-\beta})^2 p(1-p)}{\delta^2} \approx 1570\ \text{局}$$
   报胜率时必须带 Wilson 区间。**几十局的“提升”全是噪声**，这是自对弈项目最常见的时间浪费。

2. **复用牌局/配对对局（duplicate deals）**。同一副牌让 A、B 各打一次，用配对差做统计，方差能降一个数量级。德扑/麻将评估的标准做法，斗地主同样适用。

3. **固定随机种子与固定评估集**。评估用的牌局种子一旦变化，跨轮不可比。评估集要**冻结**，并且和训练采样池隔离。

4. **冻结预算的 exploiter 与冻结的锚点**。任何“评估用的对手”都不能随训练更新，否则曲线没有意义。

5. **评估器本身要评估**。你的锚点集合如果全是同一个规则 bot 的不同参数，那这个评估集本身就没有多样性——它会告诉所有 agent “你很棒”。定期检查：**锚点集合上是否存在非传递性？** 如果没有，说明锚点太同质。

---

## 八、最小可用的实现骨架

```python
def evaluate_selfplay_process(step, agent, pool, anchors, human_model, eval_seeds):
    report = {}

    # --- 档位 A：每轮 ---
    report["entropy_by_bucket"] = state_cond_entropy(agent, eval_seeds)
    report["value_ece"] = calibration_error(agent, eval_seeds)
    report["rare_action_rate"] = rare_action_visitation(agent, eval_seeds)
    report["invariant_violations"] = rules_engine_check(agent, eval_seeds)
    report["selfplay_outcome_hist"] = outcome_distribution(agent, eval_seeds)  # 只看异常
    report["new_state_rate"] = novelty(agent, eval_seeds)

    if step % 10 == 0:
        # --- 档位 B ---
        # 注意：所有对手冻结、预算固定、种子固定
        report["winrate_vs_anchors"] = {
            a.name: paired_wilson(agent, a, eval_seeds) for a in anchors
        }
        report["fresh_exploiter_winrate"] = fixed_budget_exploiter(agent)
        report["human_discriminator_auc"] = discriminator_auc(agent, human_model)
        report["bc_acc_on_human_holdout"] = bc_accuracy(agent, human_model)
        report["behavior_clusters"] = hdbscan_cluster_count(pool)

    if step % 100 == 0:
        # --- 档位 C ---
        M = cross_play_matrix(pool + anchors + [agent], eval_seeds, paired=True)
        report["melO"]        = melo_ranking(M)
        report["alpha_rank"]  = alpha_rank(M)
        report["nash_avg"]    = nash_averaging(M)
        report["eff_rank"]    = effective_rank(M)
        report["intransitivity"] = three_cycle_ratio(M)
        report["worst_case"]  = worst_case_over_archetypes(M)
        report["nash_support"]= nash_support_size(M)
        report["probe_auc"]   = information_leak_probe(agent, eval_seeds)

    return report
```

训练主循环里加**回归门禁**：任何一项锚点胜率或 WorstCase 掉超阈值 → 自动回滚/告警。这比人肉看 loss 曲线可靠得多。

---

<details>
<summary><b>关键参考（点开）</b></summary>

- **Balduzzi et al. 2018, “Re-evaluating Evaluation”** — mElo / Nash averaging，非传递博弈评估的必读
- **Omidshafiei et al. 2019, “α-Rank”** — 马尔可夫链排名 + Nash 支撑集识别
- **Czarnecki et al. 2020, “Optimizing Agent Behavior over Long Time Scales” / Open-Ended Learning** — 过程多样性与课程
- **Lisý & Bowling 2017, LBR** — 便宜的 exploitability 下界
- **Heinrich & Silver 2016** — 大博弈可剥削性的近似方法（针对抽象）
- **KataGo 的训练日志与评估设计** — 工程实践上最完整的公开自对弈过程监控
- **Wilson score interval** — 小样本胜率置信区间，别用正态近似

</details>

---

**三句话总结**：

1. **别用自对弈 winrate 当进度条**，一切强度指标锚定冻结参照物。
2. **交叉对战矩阵是核心工件**，一次性产出排名（mElo/α-Rank/Nash averaging）、多样性（有效秩）、循环（非传递性）、稳健性（WorstCase）四类信号。
3. **健康判据是三条曲线同时看**：锚点强度↑、新鲜 exploiter 胜率↓、有效秩不降。任一背离就是病，按第六节表处理。
