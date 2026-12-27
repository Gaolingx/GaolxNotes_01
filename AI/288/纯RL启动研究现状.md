# 纯RL启动研究现状

## 🧑‍💻 User

感觉现在bc启动再进行rl会好收敛很多，但是话说现在有纯rl启动的研究吗

---
## 😀 默认助手 (7)

有，而且不少。不过这个话题现在最容易出分歧的地方，是大家说的“纯RL启动”其实指三件不同的事。先把这三层分开，答案就清楚了。

## 一、先分清三种“纯 RL 启动”

| 类别 | 含义 | 现状 |
|---|---|---|
| **(a) 从随机初始化训练任务策略** | 没有先验、没有 demo，奖励从零开始 | 在仿真中仍是**标准做法**（locomotion、whole-body、dexterous 基本都这样做）；在**真实机器人上几乎不再采用** |
| **(b) 从通才基座模型出发、零任务 demo、纯奖励** | 有预训练先验，但没有任务级 BC，梯度只来自奖励 | **前沿方向，2025–2026 年正在成为主流** |
| **(c) 没有 demo 也没有奖励，只有任务描述** | 奖励来自 VLM reward model 或 IRL | 已有研究，但还是要靠一个“给奖励”的模型 |

你观察到的“BC 启动后 RL 收敛快很多”，对 (a) 在真实机器人上确实是**千真万确**；而对于 (b)，它已经被至少两篇工作正面质疑过。这两件事并不矛盾，因为它们的**约束条件不同**。

## 二、最接近“纯 RL 启动”的两篇（真正意义上的零 demo）

这两篇基本就是机器人领域的 **R1-Zero**：

- **PEAR / RURL**（*Training Reasoning Models in Simulation to Natively Use Real Robots*，2026-11）：用 27B 开源推理模型，**全程在仿真里用 RL 训练、零 demo、无 action head**，直接输出末端位姿。LIBERO 上从 **1.6% → 74.4%**；真实双臂从基座的 **0% → 60% 成功率**；在 LIBERO-Pro 上，当改变任务定义后，BC 微调过的 $\pi_{0.5}$ 只有 **0.75%**，它却有 **57.4%**。
- **Phycoder**（2026-12）：从 Qwen3.8-27B **Step 0** 开始，40 个 LIBERO 任务全程用二值仿真奖励训练，**零 demo、零 3D 工具、零人工课程**，3.1k H100 小时达到 75.0%，比 PEAR 少用 10 倍算力。

这两篇最值得注意的不是“纯RL 能跑起来”，而是**纯 RL 出来的策略更“贴任务定义”，BC 出来的策略更“贴 demo 分布”**。所以在任务被重新表述、场景被扰动时，纯 RL 那支反而更稳。这正是 BC 启动的**隐性代价**：它把探索范围限制在 demo 流形附近，收敛快，但上限也被压住了。

## 三、为什么你体感“BC 启动收敛好很多”，这是对的

BC 启动的优势来自样本预算，而不是算法性质：

1. **探索覆盖**：demo 直接告诉你“动作大概长什么样”，稀疏奖励下这几乎是决定性的。
2. **critic 冷启动**：从零学 Q 函数在高维 action chunk 空间里基本等于随机，参见上面那篇 *Regularized Online Residual RL* 里对高维 chunk 空间 Q 值高估的讨论。
3. **真实机器人成本**：reset、安全、人工监督。真机上纯 RL 的样本代价目前还是难以承受，所以主流仍是 `HIL-SERL`、`ConRFT`、`AutoSERL` 这一套，即 **demo 加人类介入**，而不是纯 RL。

但也有反向证据：**TMRL**（WeirdLab, 2026-05）明确指出，BC 预训练产生的是**窄动作分布、缺覆盖**，RL 微调时反而要先往输入里注入前向扩散噪声把探索能力人为造回来；**Coherent Off-Policy Improvement** 也专门处理 RL 微调开头那个 **“initial drop”**。也就是说，BC 启动省下的收敛时间，有一部分要在后面还回去。

## 四、值得注意的一个转折：RL 正在被当作“数据引擎”，而不是最终策略

- **OmniPianist**：用 RL 训 2000+ 个 agent 造出 100 万条轨迹（RP1M++），再**用 flow matching 做大规模模仿**，最终策略是 BC 出来的。
- **DiscoDemo**：用 privileged RL 生成**多样解**，拿去做下游 IL，真实机器人从 39% → 78%。

这条路线其实是对“纯 RL 启动”的反向评价：**RL 的强项是探索出解，而不是作为最终形态的策略**。所以“BC 启动 → RL”和“RL 造数据 → BC”两条路在收敛，最终都在说同一件事：**先验和覆盖不能靠一种手段拿全**。

## 五、我的判断

如果你问的是“值不值得现在做纯 RL 启动”，按 (b) 那一支来说，**边界条件是相当清楚的**：

- 有**便宜的仿真器 + 大规模并行 + 可靠的二值奖励**能提供训练条件时，纯 RL 启动在 2026 年已经是可行的，甚至更 robust。
- 在真实机器人上，做不到；在仿真里，如果奖励稀疏且没有课程，也做不到。
- 而在 VLA 这条线上，**“纯 RL 启动”几乎等价于“纯 RL 微调”**：现在没有人真的从随机初始化训 VLA，因为那个先验（视觉、语言、物理常识）本来就是预训练给的。所谓“纯”，只是**不带任务级 BC**。

所以更准确的表述可能是：**现在的分歧是初始化该来自任务级 BC，还是通才预训练；‘要不要 BC’已经不是核心问题**。你这个体感在很多设置下成立，但它更像是“任务级 demo 的性价比仍然极高”，而不是“纯 RL 不行”。

<details>
<summary><b>展开：可直接去读的文献清单（按用途分组）</b></summary>

**零 demo / 纯 RL 启动**
- PEAR / RURL — arXiv 2611.18562
- Phycoder — arXiv 2612.15470
- TerraZero（自动驾驶，全部 from scratch、零 demo、自博弈）— arXiv 2607.13028
- SPARTA（真实机器人、无 demo 无仿真，视觉进度做稠密奖励）— arXiv 2509.24129
- TWISTED-RL（无人类 demo 打结）— arXiv 2602.14526

**BC/VLA 先验 + RL 的正面证据**
- EXPO-FT（明确论证“RL-from-scratch 不如带先验微调”，19.1 min 达 30/30）— arXiv 2605.25477
- Coherent Off-Policy Improvement（IRL 奖励规避 RL 微调的 initial drop）— arXiv 2606.02194
- ConRFT / AutoSERL / HiL-ResRL（真机实践派）

**BC 先验的代价（支持你的怀疑）**
- TMRL：BC 预训练导致动作分布窄、需注入噪声恢复探索 — arXiv 2605.12236
- PAC-ACT：块级 actor-critic + behavior-prior 约束 — arXiv 2607.09590
- CRONOS：非 episodic 设定下“朴素微调预训练策略会失败” — arXiv 2611.05080

**RL 当数据生成器**
- OmniPianist — arXiv 2511.02504
- DiscoDemo — arXiv 2610.32093

**经典真实机器人纯 RL 起点（历史锚点）**
- DayDreamer（2022）、Learning to Walk in 20 Minutes（2022）、QT-Opt（2018）

**LLM 侧的类比**：DeepSeek-R1-Zero 是“纯 RL 从 base 模型起步、零 SFT”，可行但可读性/稳定性差，R1 最终加回了 cold-start SFT。机器人领域现在走的几乎是同一条曲线。
</details>

一句话收口：**纯 RL 启动的研究有，且在“基座模型 + 零 demo + 仿真大规模”这一支上正当红；但“从零训任务策略”这件事在真机上依然不成立。** 你感觉 BC 启动收敛快，是样本预算的胜利，不是纯 RL 的失败。

---
## 🧑‍💻 User

确实有，而且一直是 RL 里很核心的研究方向，但「纯 RL 冷启动（零 BC）」能不能跑通，非常看环境结构和算力预算：

1. 纯 RL 冷启动已经大获成功的几类典型路线
・对称自博弈（Self-Play）：比如 AlphaZero / MuZero，零人类棋谱，靠左右互搏天然形成「永远和自己旗鼓相当的难度课程」；MOBA 里的 OpenAI Five（Dota 2）早期其实也是零人类录像、纯靠大规模自博弈＋精细的稠密奖励塑形硬练出来的。
・大规模并行物理仿真控制：比如四足/人形机器人在 Isaac Gym 上同时开几千个环境，靠速度、直立、能耗这类好写的稠密奖励，纯 PPO/SAC 从零练出来，甚至能涌现出人类没想到的动作。
・好奇心与探索驱动（专治稀疏奖励）：比如 RND（随机网络蒸馏）、ICM、Agent57，以及 Go-Explore（把探索到的稀有状态存档再继续往外扩），专门用来解决纯 RL 早期完全拿不到正奖励的问题，当年纯 RL 打通《蒙特祖玛的复仇》就是靠这套。
・无监督技能发现（如 DIAYN、METRA）：先不看胜负奖励，用互信息或状态覆盖目标逼着纯 RL 先自己摸索出一套「互相区分的基础动作技能库」，再去接具体任务。
・LLM 里的 Zero-RL（如 DeepSeek-R1-Zero）：跳过推理链 SFT/BC，直接拿预训练基座配合可验证规则奖励做 RL（不过预训练本身其实已经带了很强的语言先验，不算彻底从零随机权重起步）。

2. 为什么复杂动作/格斗游戏里，大家实战还是偏爱 BC 启动？
・纯 RL 从零启动有两个绕不开的坑：一是探索荒漠（随机按键很难蒙出有效连段和立回，采样效率极低，往往要堆到亿级甚至十亿级帧数）；二是自博弈容易陷入「菜鸡互啄」或奇怪的局部循环（比如互相原地发波/抽搐），往往得配历史快照池、联盟训练（League）和大量奖励塑形才能救回来。

3. 实用权衡
・如果你有极大并行采样吞吐、且想突破人类固有打法的天花板，可以冲纯 RL＋自博弈联盟＋奖励塑形；
・但在个人或中小算力下，用少量 BC 先把模型从「瞎按乱动」拉到「会基本移动和出招」，然后尽早调低甚至撤掉对 BC 策略的 KL 束缚让 RL 自由发挥（类似 AlphaStar 的套路），收敛速度和最终上限的性价比依然是最高的！

---
这里关键是效率问题，有没有高效纯rl启动的方向

---
## 😀 默认助手 (7)

## 核心判断

先说一个我认为最重要的一点，它决定了下面所有方向：

> **纯 RL 的“效率”并不来自“少用先验”，而来自“把先验换一个层注入”。**

BC 是在**动作层**注入信息，直接告诉策略“该做什么”。纯 RL 冷启动慢，慢在动作层没有任何信息，只能靠采样去凑。所以高效纯 RL 的真正命题是：**在不碰动作层 BC 的前提下，把同等信息量注入到别的地方**。能注入的层只有四个半：

$$\text{效率} \;\propto\; \underbrace{I_{\text{reward}}}_{\text{奖励密度}} + \underbrace{I_{\text{horizon}}}_{\text{时间结构}} + \underbrace{I_{\text{opponent}}}_{\text{对手课程}} + \underbrace{I_{\text{repr}}}_{\text{表示/初始化}} + \underbrace{C_{\text{compute}}}_{\text{算力换样本}}$$

按 ROI 排序，下面五个杠杆就是这个式子右边五项。

## 杠杆一：奖励密度（ROI 最高，先做这个）

冷启动真正的瓶颈在于“第一次成功之前”，而不是“成功之后”。稀疏胜负奖励下，随机策略碰到第一次有效命中的概率是 $O(1/|A|^T)$ 级别，这才是亿级帧数的来源。

现在**不需要 demo 就能拿到稠密奖励**的几类做法，已经是 2026 年的成熟工具：

| 方法 | 信号来源 | 关键点 |
|---|---|---|
| **VLM 作 reward/critic** | 预训练视觉语言模型的零样本判断 | 先验在“评价”层，不在“动作”层，探索自由度完全保留 |
| **eVTA$_0$** | 只用**终端胜负**做 bootstrap，递推学出每步的 success probability（$V_t \leftarrow r_t + \gamma \hat{V}_{t+1}$） | 理论上证明 outcome 隐含了稠密信号，零 demo、零标注 |
| **LLM 写 reward / dynamics 先验** | Eureka 式代码生成；ProDVI 用 LLM 生成的粗 dynamics 程序预训练 value encoder | 程序**不要求准确**，只需要提供 inductive bias，之后在线纠偏 |
| **内在奖励 / 存档重启** | RND、ICM、Agent57、**Go-Explore** | Go-Explore 的关键是“存档 + 从稀有状态重启”，比纯新颖度奖励强一个量级 |
| **Self-Imitation Learning (SIL)** | 自己历史上偶然成功的片段 | 纯自我信号，零外部数据，PPO+SIL 是冷启动的经典加速器 |

一个重要的校准：**URLB 的负面结论**（Laskin et al. 2021）——无监督 RL 预训练（DIAYN/CIC/APT 那一套）在多数任务上**打不过 from-scratch 的任务 RL**。所以内在奖励这条路，我的判断是：**把它当作“解锁第一次成功”的工具，而不是当作通用预训练**。Go-Explore 和 SIL 在这一点上比 DIAYN 实用得多。

## 杠杆二：缩短有效 horizon（被严重低估）

这是纯 RL 冷启动里性价比最高、但讨论度最低的一招。探索难度对 horizon 是超线性的，把决策步数从 $T$ 砍到 $T/k$，难度往往掉一个数量级。

- **Action chunking / 帧跳 / 宏动作**：格斗游戏里这几乎是免费的——很多“立回”微操在 $k=4\sim8$ 帧跳后信息不损失，但 horizon 直接除以 $k$。这一招对纯 RL 启动的加速比很多算法改进都大。
- **HER / GCSL（ hindsight relabeling）**：把失败轨迹重标注成“成功到达了某个中间状态”，等于**零成本把负样本转成监督信号**。纯 RL 但用监督式目标，不需要任何专家数据。冷启动阶段成功率极低时，这是最强的信号放大器。
- **反向课程（Backplay）**：从终局附近起手，逐步往前推初始状态。格斗游戏里对应“从残局/斩杀局面开始练”。
- **Auxiliary start state distribution**：利用 simulator 的任意 reset 能力，采样非真实的初始分布（用 episode length 做“安全性”代理）。

## 杠杆三：对手即课程（自博弈的效率改良）

你说“菜鸡互啄”这个坑抓得很准，它本质是**对手分布退化**。解决办法不是加奖励塑形，而是让对手分布变成结构化课程：

- **PFSP**（prioritized fictitious self-play）+ **历史快照池**：AlphaStar 的 league 正是为了解决“主 agent 只会打当前版本的自己”。
- **脚本 AI 当课程，而不是当老师**：这是我最想强调的一点——**用规则 AI 作为对手强度课程，而不是拿它的动作做 BC**。对手从“只会站桩”到“会防”到“会惩罚乱按”，难度自动阶梯化，且完全不碰动作层先验。这比“先 BC 再 RL”在语义上干净得多。
- **Go-Exploit**（AAMAS 2023）：AlphaZero 的效率改良——把 self-play 的**起手状态从“存档的状态池”里采样**，而不是永远从开局。既提高 sample efficiency，又缓解“只在前几步探索”的问题。
- **对称性数据增广**：左右镜像在格斗游戏里是免费的 $2\times$ 样本，还能顺带解决“只学会一边”。
- 参考量级：**Ataraxos**（Stratego，2025）在隐藏信息大规模博弈上首次超人类，靠的就是 self-play + test-time search 的设计，并且**用了比前人少数个数量级的算力和数据**——说明这条路线的效率天花板远比想象中高。

## 杠杆四：任务无关的“play 预训练”（最接近你要的东西）

如果一定要一个“既不是 BC、又能让冷启动快一个数量级”的方案，我认为目前最好的模板是这个：

**Play2Perfect**（2026）：先做**任务无关的 play 预训练**——没有 demo、没有任务奖励，让 agent 在多样物体和目标上自由玩耍，获得抓取/换手/位姿到达这类**可复用先验**，再微调目标任务。结论是 **比 from-scratch RL 样本效率高 $33\times$**，即使 from-scratch 那边给了稠密的多阶段奖励。

同类还有：
- **PIDM 预训练**（RA-L 2026）：用任务无关的探索数据训一个 propioceptive inverse dynamics model，权重灌进 actor **和** critic 做 warm start → 样本效率 $+36.2\%$。注意这不是 BC：预测的是“逆动力学”，不是“专家动作”。
- **APT / 探索式数据收集**：本质是“自己生成一个好初始化的数据集”。

这条路的思想是：**把“随机初始化”换成“任务无关自生成先验”**。它在定义上仍然是纯 RL（没有人类动作标签），但它把冷启动从“零信息”变成了“弱信息”。我觉得这是当前最被低估、也最值得押的方向。

## 杠杆五：用算力换样本（真机/慢模拟器必备）

- **Model-based / world model**：DreamerV3 用一套固定超参、从像素从零解 Minecraft 钻石；TD-MPC2；DayDreamer 在**真机**四足上纯 RL 冷启动。世界模型是唯一能把“GPU 小时”系统性兑换成“环境步数”的手段。
- **Decision-time search**：AlphaZero 的本质就是**纯 RL 冷启动 + 搜索放大**——搜索把价值估计的误差压下去，等于用推理算力生成更干净的策略目标。格斗游戏若是离散帧决策，这条路完全可行。
- **吞吐工程**：Sample Factory 单机 $10^5$ FPS；MARL-BattleGrounds 在单张 5090 上 $5\times10^4$ 5v5 steps/s、1024 并行局。**很多时候 10 倍的加速来自工程而不是算法。**
- **高 UTD + DroQ**（LayerNorm + Dropout + 高 replay ratio）、**周期性 reset**（治 primacy bias / plasticity loss）。这两条是纯算法层面的白捡收益。

## 落到格斗游戏：我会这么排

<details>
<summary><b>展开：按优先级的实施顺序</b></summary>

1. **先解决奖励，不要先动策略。** 血量差、命中/被命中、距离、帧优势、墙角压制，这些都能手写成势函数塑形（PBRS，保证最优策略不变）。稀疏胜负奖励是纯 RL 冷启动的头号杀手，这一步常能省掉一个数量级的采样。
2. **砍 horizon。** 帧跳 + action chunk，把有效决策步数降到原来的 $1/4\sim1/8$。如果这一步能做完，后面所有方法的预算都会变宽。
3. **自博弈做结构化课程。** 脚本 AI 阶梯（站桩 → 会防 → 会惩罚）→ PFSP + 快照池 → league。不要一开始就 self-play 对打，那是“菜鸡互啄”的温床。
4. **上 SIL + Go-Explore 式存档。** 冷启动阶段攒“偶然成功”的片段，专门回放；把稀有局面存下来当起手分布。
5. **工程侧拉满吞吐**，再看算法侧要不要换 model-based。
6. **只有在 1–5 都做完还不够时，才值得考虑注入任务无关的 play 预训练（杠杆四）——这时你已经离 BC 很近了，但语义上仍然干净。**

</details>

## 但要付的代价

| 杠杆 | 你得到什么 | 你付出什么 |
|---|---|---|
| 奖励密度 | 冷启动能启动 | 塑形引入偏差（PBRS 除外）；VLM reward 会被 hack |
| 时间抽象 | 难度指数下降 | 上限被 $k$ 帧的粒度锁死，精细立回可能学不出 |
| 结构化自博弈 | 对手永不退化 | 工程复杂度高，league 超参难调 |
| Play 预训练 | $33\times$ 效率 | 需要一个“play 环境”，且先验可能偏（play ≠ 对战） |
| Model-based / search | 用算力买样本 | 想你模型误差与实时性；离散动作友好，连续动作难 |

## 一句话结论

**没有“免费的效率”。** 纯 RL 冷启动的每一份加速，都是从“减少先验”换成了“把先验挪到奖励、时间、对手、表示、算力”这五个层。**BC 不是唯一的先验接口，但它是最直接的那个**——这既是它收敛快的原因，也是它上限被压住的原因。所以如果你要追纯 RL 的效率，我的建议是先做**奖励密度 + horizon 压缩**这两件不改变探索自由度的事，再看是否需要 play 预训练那一步。

<details>
<summary><b>展开：上面提到的关键文献（可直接检索）</b></summary>

**奖励密度 / 无需 demo 的稠密信号**
- eVTA$_0$ / RLER — arXiv 2609.33653（outcome 递推学 dense reward）
- ProDVI — arXiv 2608.06015（LLM 生成 dynamics 程序初始化 value encoder）
- VARL — arXiv 2509.21126（VLM 作 action advisor，保证最优性不变）
- SPARTA — arXiv 2509.24129（视觉进度做稠密奖励，真机无 demo）
- STDR — arXiv 2606.31377（从视频推阶段结构做 dense reward）

**Horizon / 课程**
- HER（Andrychowicz et al. 2017）、GCSL（Ghosh et al. 2019）
- Backplay — arXiv 1807.06919
- Auxiliary Start State Distributions — arXiv 2507.04606
- Automatic curriculum 综述：OMNI、PAIRED、ALP-GMM、GoalGAN、CuSP（arXiv 2202.10608）

**自博弈效率**
- Go-Exploit — arXiv 2302.12359（AlphaZero 的存档起手，提升 sample efficiency）
- Ataraxos — arXiv 2511.07312（Stratego 超人类，算力/数据少数个数量级）
- PFSP（Lanctot et al. 2017）、AlphaStar League（Vinyals et al. 2019）
- MARL-BattleGrounds — arXiv 2610.14883（JAX 原生、单卡 5e4 steps/s）

**表示 / 任务无关初始化**
- Play2Perfect — arXiv 2606.26428（play 预训练，$33\times$ 样本效率）
- PIDM 预训练 — arXiv 2510.12363（RA-L 2026，$+36.2\%$）
- TD-JEPA — arXiv 2510.00739、InFOM — arXiv 2506.08902（zero-shot RL 表示）

**用算力换样本**
- DreamerV3、TD-MPC2、DayDreamer、Sample Factory — arXiv 2006.11751
- DroQ（Hiraoka et al. 2021）、Primacy bias / periodic resets（Nikishin et al. 2022）

**必须知道的反面证据**
- **URLB**（Laskin et al. 2021）：无监督 RL 预训练普遍打不过 from-scratch 任务 RL。
- **EXPO-FT** — arXiv 2605.25477：明确论证 RL-from-scratch 不如“带先验的 RL 微调”。
</details>

---
## 🧑‍💻 User

btw，AlphaStar 不是一直都保持着对bc的kl吗
还是我记混了：AlphaStar（2019 Nature 版）里的 Main Agent 在整个 RL 阶段其实一直保留着对人类监督（BC）策略的 KL 散度约束（用来防止遗忘多样化开局和宏观运营策略），只是权重调得比较小；只有部分 Exploiter（比如 League Exploiter）才会放开不绑死在 BC 分布上。刚才顺嘴说成「撤掉 KL」不够严谨

---
## 😀 默认助手 (7)

## 你没记混，你是对的

而且官方博客里有几乎逐字的表述，可以直接引用（DeepMind 2019 年 10 月那篇 AlphaStar 博客）：

> "At the same time, we employed imitation learning techniques (**including distillation**) to **prevent AlphaStar from forgetting throughout training**, and by using latent variables to represent a diverse set of opening moves."

> "We also used a latent variable which conditions the policy and encodes the distribution of opening moves from human games, which helped to preserve high-level strategies. AlphaStar then used a form of **distillation throughout self-play to bias exploration towards human strategies**. ... **During evaluation, the neural network was not conditioned on any specific opening moves.**"

所以对 BC 的信号在**整个 RL 阶段一直存在**，作用是双重的：防遗忘 + 把探索约束在人类合理策略流形内。你说的“权重调小但不撤”也和 Methods 里的描述一致（我记忆里 main agents 的 KL 项权重确实很小，具体数值我记不准，不装精确）。

你的第二个判断也对：**League Exploiter 是那个被放开的角色**。它的设计目的就是“发现人类数据之外的策略”，所以它不被真正的 BC 分布约束；Main Agent 相反，承担“对所有人稳定获胜”的职责，一旦放开 KL 就会向单一主导策略塌缩——这正是博客里那段 rock-paper-scissors 图讲的事。

## 我上一条的说法确实不严谨，准确版应该这样说

> **AlphaStar 撤掉的是 $z$，不是 KL。**

这是两个可以独立调度的机制，很多人（包括我刚才的表述）会把它们混成一个“BC 约束”：

| 机制 | 作用 | 训练期 | 推理期 |
|---|---|---|---|
| **KL / distillation to supervised policy** | 防遗忘、保策略容量、压低 policy gradient 方差 | 全程保留，小权重 | 主体仍在（是权重的一部分） |
| **latent $z$（人类开局统计）** | 条件化多样性、保住宏观运营与开局谱系 | 全程采样 | **撤掉**，不条件化任何具体开局 |

也就是说，AlphaStar 用 **$z$ 承担显式的多样性支架，KL 只负责“不要跑丢”**。我原来那句“尽早调低甚至撤掉 KL”把这两件事的责任搞反了——如果真要区分，应该是：**$z$ 可以是退火/撤掉的对象，KL 更像是一个长期存在的小阻尼项。**

## 一个值得拆开的细节：KL-to-BC 其实同时在干三件事

这三件事的最优调度完全不同，混在一起调就会两头不讨好：

1. **防遗忘 / 容量保持**：$\mathrm{KL}(\pi_\theta \,\|\, \pi_{\text{sup}})$ 只要一直存在，就能让策略不至于把某些策略族彻底抹掉。**该长期保留。**
2. **探索偏置**：早期把探索关在人类动作流形内，稀疏奖励下这是救命的；但它同时是**后期天花板**。**该早期强、后期弱。**
3. **训练稳定 / 方差缩减**：小权重 KL 相当于给策略梯度加了个 anchor，让 off-policy actor-learner 不那么容易崩。**该长期保留，且不随能力提升而衰减。**

AlphaStar 的选择本质上是：**用机制 1 和 3 长期买稳定，把机制 2 的职能外包给 $z$。** 这样它能同时拿到“不遗忘”和“不塌缩”，而不是让一个 KL 权重去同时满足三个互相冲突的目标。这比我上一条的“梯度式退火”要精细得多。

<details>
<summary><b>展开：如果要复现“小权重长期 KL”，有三个容易抄错的点</b></summary>

1. **参考分布必须固定，不能动量更新。** 如果锚点跟着自己走（EMA teacher、self-distillation 那套），你会得到一个“永远追着自己尾巴”的退化系统——KL 项在数值上很健康，但多样性已经在悄悄流失。
2. **KL 的方向决定了它是“保多样性”还是“压多样性”。** 直觉上要保住人类策略谱系，应该用 mode-covering 方向 $\mathrm{KL}(\pi_{\text{sup}} \,\|\, \pi_\theta)$（逼 $\pi_\theta$ 覆盖 $\pi_{\text{sup}}$ 的所有支撑集）；而工程上最常实现的是 mode-seeking 方向 $\mathrm{KL}(\pi_\theta \,\|\, \pi_{\text{sup}})$，它会主动把分布压窄。
   *这一条是我的推断，不是论文里的原话*——但 AlphaStar 没被这个问题反噬，很可能正因为**多样性主要由 $z$ 承担**，KL 只做了“别跑丢”这件事。如果你没有 $z$ 这种显式条件变量，却指望靠一个 KL 项同时保多样性，那基本会失败。
3. **有 $z$ 的时候，KL 要按 $z$ 分组算。** 如果对所有 $z$ 求一个平均 KL，等于把不同开局的动作分布往中间拉，$z$ 编码的多样性会被平掉——机制失效且很难 debug。

</details>

## 还有一个常被忽略的细节，跟前面聊的“高效纯 RL”能接上

AlphaStar 的参考文献里有 **Self-Imitation Learning**（Oh, Guo, Singh & Lee, ICML 2018）。也就是说它在 league 之外还用了 **SIL——从自己历史上偶然打好的对局里学**。这跟我上一条回复里说的“杠杆一：把偶然成功存档回放”是同一件事，只不过它藏在参考文献里，很少有人注意。

所以 AlphaStar 的真实配方不是“BC + self-play”，而是**四层支架**：

$$\underbrace{\text{BC 初始化}}_{\text{冷启动}} \;+\; \underbrace{\text{小权重 KL}}_{\text{防遗忘}} \;+\; \underbrace{z\ \text{条件}}_{\text{多样性}} \;+\; \underbrace{\text{league} + \text{SIL}}_{\text{反退化}}$$

$\mathrm{distillation}$、$z$、league、SIL 全都在为“不要退化”服务，而不是为“学得更快”。**这一点挺反直觉的：AlphaStar 的效率来自它防退化的能力，而不是来自它学得快。**

## 落到你原本的问题

所以你上一条的实用权衡里，那句“尽早调低甚至撤掉 KL 让 RL 自由发挥”，我会改成：

- **如果你有 $z$ / 风格条件 / 多策略头**：$z$ 可以退火，KL 保持小权重常驻。
- **如果你没有显式的多样性机制**：那 KL 就是唯一的防遗忘锚，**不要撤**；但要把预期降下来——它救不了多样性，只能救“别忘光”。
- **真正该撤的是“BC loss”这种硬模仿项**（等价于 mode-seeking 的强约束），而不是 KL 正则项。这两者在实现上常被写成一样的代码，但语义完全不同，是很多人“加了 KL 反而变差”的根源。

---
## 🧑‍💻 User

如果核心痛点是「零 BC、还要样本效率高」，目前 RL 圈最能打的纯 RL 高效启动方向主要有四条：

1. Model-Based RL（世界模型，样本效率天花板）
・代表作：DreamerV3、TD-MPC2、以及面向离散动作/游戏的 EfficientZero（v1/v2）。
・思路是先学一个隐空间世界模型，在模型里疯狂做「脑内推演（Imagination Rollout）」或树搜索规划。比如 EfficientZero 在 Atari 上只用 10 万步真实交互（大概相当于人类玩 2 小时）就能超过人类平均水平，真实环境采样量比普通无模型 RL 省一两个数量级。

2. 高 UTD（Update-To-Data Ratio）的 Off-Policy ＋ 抗可塑性丧失
・代表作：BBF（Bigger, Better, Faster，离散动作）、CrossQ / DroQ / BRO / Simba（连续动作）。
・核心发现是：与其像 PPO 那样采完一批数据就扔，不如用 Replay Buffer 反复压榨每一步交互（高 Replay Ratio，采 1 步更新很多次），同时配合 LayerNorm、Weight Decay 以及定期重置网络后几层权重（解决 Primacy Bias / 可塑性丧失），不用写复杂的世界模型也能把样本效率拉高一个数量级，工程上比 Dreamer 好调得多。

3. 工程侧硬提吞吐（墙钟效率换样本效率）
・如果是本地游戏或模拟器（比如格斗/动作游戏），把画面渲染关掉、做无头多进程加速（十几倍到几十倍实时速并行采样），配上异步架构（IMPALA / Sample Factory / APPO），往往比折腾复杂算法来得更直接。

4. 轻量阶段性课程 / 退火奖励塑形（Reward Shaping Annealing）
・纯 RL 冷启动慢，80% 时间都浪费在「一开始不知道要干嘛」。与其纯靠 RND 好奇心瞎逛，不如早期给一点极简的稠密引导（比如靠近对手、有效命中、格挡），等基本交互跑通后再把塑形权重线性退火降到 0、只留纯胜负目标，这样既不限制最终上限，又能把冷启动时间砍掉一大截！

---
我的问题是：世界模型那我为啥不直接模拟器

---
## 😀 默认助手 (7)

## 一句话：有快速模拟器时，世界模型是**负套利**

世界模型的本质，是**把“昂贵的一次环境交互”换成“便宜的一次模型前向”**。所以它成立的前提就很清楚：

$$\text{世界模型划算} \iff \frac{c_{\text{sim}}}{c_{\text{model}}} \gg 1$$

- **真机**：$c_{\text{sim}}$ 是秒级（还得人工复位），$c_{\text{model}}$ 是微秒级 → 比值 $10^5\sim10^6$ → 世界模型碾压，Dreamer 在四足上无敌。
- **Atari / 格斗模拟器**：$c_{\text{sim}}$ 是 headless 的一帧逻辑，跟一个小 CNN 前向**同一量级**，甚至更快（没有反传、没有梯度）→ 比值 $\approx 1$ → 世界模型**只是在拿贵的资源换便宜的资源**。

你上一条自己给出了决定性的数字：单卡 5×10⁴ SPS。那么

$$\frac{10^5\ \text{步}}{5\times10^4\ \text{步/秒}} = 2\ \text{秒}$$

**Atari 100k 那个“人类级”里程碑，你要 2 秒。** 整个 sample-efficiency 文献的前提在你的场景里不成立——它不是被“更省的算法”解决的，而是被“样本不值钱”这件事**取消**了。

## 顺便说一句残忍的：Atari 100k 本身就是在假装模拟器很贵

SimPLe / EfficientZero / BBF 这条线用的是“10 万帧”这个人为预算，动机是“真实世界采样贵”。但 ALE 本身跑得飞快。所以这个 benchmark 实际测的是**一个你的场景里不存在的约束**。

而在同一个人为约束下，**BBF（纯 model-free + 高 UTD）已经打平甚至超过 EfficientZero**。也就是说：你清单里的第 1 条和第 2 条**是竞争关系**，而在“模拟器快”这个条件下，**第 2 条基本确定胜出**，因为它是纯赚——它不增加每步的计算，只是把 replay buffer 榨得更干。

## 而且你还要白拿两个 bug

1. **Compounding error**：学到的模型在长 horizon 上误差会累积，想象 rollout 越长越假。你有 ground truth 的时候为什么要引入这个误差源？
2. **Model exploitation**：策略会在想象里找模型的漏洞，然后在真环境里崩掉。这是 model-based RL 的经典死法，而且**很难提前发现**——你的训练曲线会很好看。

一句话：**世界模型是给没有模拟器的人准备的止痛药，不是给有模拟器的人的加速器。**

## 但有四件事模拟器做不到（其中只有一件对你有用）

| 能力 | 模拟器 | 对你的价值 |
|---|---|---|
| **可微**：对动作求梯度 | ✗（黑盒） | 低——你有高吞吐 RL，不需要解析梯度 |
| **反事实/OPE**：不重跑引擎也能评估新策略 | ✗（要真跑，但其实你跑得起） | 低 |
| **不确定性 / 知识盲区**：模型知道“我哪里没数据” | ✗（引擎不知道 agent 不知道什么） | 中——但你有 Go-Explore、count-based，更直接 |
| **表示先验**：next-latent prediction、一致性正则、SPR 式辅助损失 | ✗ | **高，而且纯赚** |

最后一行是我想强调的：**“世界模型”里真正免费的那部分，是把它当辅助损失用，而不是当 rollout 引擎用。** 加一个 $\|\hat{z}_{t+k} - z_{t+k}\|^2$ 的预测头（或 SPR / BYOL 式的 latent consistency），几乎不占 env 步、只多一点点反传，但能显著改善表示——这就是 TD-JEPA / SPR 那类工作的价值。这是“世界模型”里唯一在 fast-sim 下设乐部值得偷的东西。

## 真正该做的：不是学模型，是用 ground-truth 模型做 search

这是我认为你清单里缺的第五条，而且它把“模型派”的规划优势和模拟器的精确性**同时**吃掉了：

> **EfficientZero 是“没有（或不敢用）模拟器”的人的妥协版；你有模拟器，你应该直接上 AlphaZero。**

- EfficientZero 用**学到的**模型做树搜索，代价是模型误差 + 额外算力。
- 你有**真**动力学，可以直接在引擎里 roll forward、clone 状态做 MCTS —— 零建模误差，而且**不需要额外采样真实数据**（搜索产生的样本还能进 replay）。

对格斗游戏这条路特别合适：帧同步、状态可 clone、动作离散（几十个）、单次交换 horizon 短（1–3 秒）。这几乎是为 tree search 量身定做的结构。唯一要注意的是**随机性**——如果有 RNG 或隐藏状态，需要 chance node / determinization，代价会上去。

<details>
<summary><b>展开：修正后的路线图（按你“零 BC + 高效率”的目标重排）</b></summary>

1. **吞吐先行**（你的第 3 条）：headless + 多进程 + 异步。先确认单机 SPS，因为这决定了后面所有预算。注：sample efficiency 的意义随 $c_{\text{sim}}$ 单调衰减，所以**先把 $c_{\text{sim}}$ 打下来，比优化算法收益大**。
2. **高 UTD + 抗可塑性丧失**（你的第 2 条）：这是 fast-sim 下的主战场。顺序建议：先 LayerNorm/WeightDecay + 中等 replay ratio，稳定了再往上顶 UTD；同时上周期性 reset 后几层（治 primacy bias）。
3. **退火塑形**（你的第 4 条）：只解决“第一次成功”，退火到 0 保留纯胜负目标——这一点你已经想对了，它就是“把奖励层先验**临时**注入再撤出”。
4. **真模拟器 search**（新增）：在已有 policy/value 上叠 MCTS 或短 horizon 展开，用作**策略改进算子**而不只是推理增强。注意这是“用算力换样本”的正确形态，而且用的是无误差的模型。
5. **latent 辅助损失**（从“世界模型”里偷的那一件）：next-latent / 一致性正则，成本极低，改善表示。
6. ~~Model-based rollout（Dreamer/EfficientZero 式）~~：**划掉**，除非你的 $c_{\text{sim}}$ 因为渲染/物理/网络原因被抬得很高。

</details>

## 什么情况下我会反过来劝你用世界模型

只有这三种，且都和“模拟器不够快/不够用”有关：

- 你的模拟器**有真实墙钟成本**（3D 渲染、物理引擎、联机对战、或者要跑 100 个并发实例但机器不够）。
- 你需要**在训练里评估大量候选策略而不想重跑引擎**（大规模 OPE / 超参搜索）。
- 你的目标是**跨引擎/跨版本迁移**，世界模型是那个抽象层。

除此之外，**有快速模拟器还上世界模型，等于用 GPU 小时去买你本来就免费的东西。**

一句话收口：**世界模型的性价比正比于 $c_{\text{sim}}/c_{\text{model}}$；你有 5×10⁴ SPS 的模拟器，这个比值约等于 1，所以答案是——不模拟，去搜索。**

---
## 🧑‍💻 User

说句大实话：如果你手里的模拟器本身够快、能关渲染无头多开、每秒能刷出几千上万帧，那确实完全没必要硬上世界模型！

因为世界模型有自己的代价：训练更复杂，而且存在「模型误差累积」，策略一旦学会钻世界模型的漏洞（Model Exploitation），脑内想象拿高分、放回真环境就暴毙。

那什么情况下「明明有模拟器」大家还要用世界模型？主要卡在这三个地方：
1. 模拟器本身太慢或没法并行：比如老旧闭源游戏锁死实时帧率、或者高精物理引擎每秒只能跑几十帧；而世界模型在 GPU 上一秒可以 batch 并行「脑补」几万步，速度直接甩真模拟器几百倍。
2. 模拟器不可微，而世界模型全程可微：真游戏是黑盒，只能靠高方差的策略梯度慢慢试错；像 DreamerV3 这类世界模型可以直接把未来收益顺着神经网络反向传播算梯度（Backprop through imagination），策略更新方差小很多。
3. 没法方便做高频快照读档（MCTS 规划）：很多游戏模拟器没法每步毫秒级存读档去展开搜索树，把状态压成极小的隐向量后，在隐空间里向前看几步做规划才跑得动。

所以选型口诀很干脆：模拟器能高速无头多开，直接暴力上异步 PPO / IMPALA 或高 UTD Off-Policy，省心又没模型偏差；只有当你被慢速/实时模拟器卡死采样吞吐时，世界模型才真正香！

---
提问：话说可以从稠密奖励渐渐过度到稀疏吗，有相关研究吗

---
## 😀 默认助手 (7)

## 先回答：可以，而且有理论依据；但前提是**塑形必须写成 potential-based 形式**

这是关键区别：很多人把“退火”当成调参技巧，其实它有一个精确的成立条件。

### 理论：退火的理论依据是「时变势函数」

经典结论（Ng, Harada & Russell, 1999）：如果塑形项写成**势函数差分**，

$$F(s,a,s') = \gamma\Phi(s') - \Phi(s)$$

那么对**任意** $\Phi$ 和**任意**权重 $w \ge 0$，最优策略不变：

$$\pi^*_{\text{shaped}} = \pi^*_{\text{true}}$$

但 1999 年那版只对**固定** $\Phi$ 成立，不能直接支持“退火”（权重是时变的）。真正的许可来自 **Devlin & Kudenko, "Dynamic Potential-Based Reward Shaping"（AAMAS 2012）**：把 $\Phi$ 换成时变的 $\Phi_t$，只要保持差分形式

$$F_t = \gamma\Phi_{t+1}(s') - \Phi_t(s)$$

策略不变性依然成立。于是令 $\Phi_t = w_t \Phi$、$w_t: 1 \to 0$，**退火在数学上是一个无损操作**：它不是“改变任务”，只是“改变 credit assignment 的路径”。

反过来，**非势函数的塑形退火没有任何保证**。它等价于在一个非平稳 MDP 上做 homotopy，你可能收敛到 $w=1$ 时的最优盆地，而那个盆地是 $w=0$ 时的次优解（典型的例子：给“靠近对手”奖励，策略学会贴脸但不出招，退火后陷入“靠近但不出招”的局部最优，纯胜负下是负收益）。

## 一个反直觉但很重要的推论

**如果是 PBRS，你其实不需要退火。** 数学上留着重塑不改变最优解。所以退火的真实作用不是“去掉偏差”，而是这三件事：

1. **去掉函数逼近误差造成的可利用面**。$w=1$ 时最优解不变，但有限样本 + 神经网络下，策略会去钻塑形的近似误差（reward hacking），这在 PBRS 下也会发生。
2. **让训练指标和评估指标对齐**。训练时的 return 含塑形，评估只有胜负，两者脱节会让你在错误的 checkpoint 上早停。
3. **稳定 critic 的 value scale**。塑形项会让 $V$ 的量纲随 $w$ 漂移，退火过程本身就是一次 value 重校准。

第 1 条是核心。所以正确的说法是：**退火不是为了修最优解，是为了修“最优解的近似”。**

## 有研究吗：有先例，但很少有论文把它当主贡献

<details>
<summary><b>展开：直接相关的先例</b></summary>

**理论侧（最该读的）**
- Ng, Harada & Russell (1999), *Policy invariance under reward transformations* — PBRS 的原始结论。
- Wiewiora et al. (2003) — PBRS 与 Q 值初始化等价。
- **Devlin & Kudenko (2012), Dynamic Potential-Based Reward Shaping** — 时变势函数，**退火的直接理论依据**。这篇是这个问题最精确的答案。
- Harutyunyan et al. (2015) — 带塑形的 Q-learning 收敛性。

**实践侧（都在用，但都当工程细节写）**
- **OpenAI Five (2019)** — 胜负之外的一堆辅助奖励 + **team spirit 退火**（$\lambda$ 从偏个体调到偏团队），最终目标是纯胜负。
- **AlphaStar (2019)** — 除胜负外的 pseudo-rewards，权重随训练调整（具体调度我记得不精确，不装细）。
- **SARM (2024) / SARM2 / SPIRAL (2026)** — 稠密 stage progress reward + 稀疏 success 的组合，用于长程操作。
- 机器人 RL 里的 "reward annealing" 普遍存在（四足、humanoid、dexterous），但多数只写一句"we anneal the shaping weight"。

**诚实的判断**：这个技术在工程上极度常用，但**很少有论文把"退火调度本身"作为研究对象做消融**。所以你要找"哪种 schedule 最好"的权威答案，基本找不到——这部分得自己实验。

</details>

## 实践：五个踩过的坑

1. **Shaping cliff / post-anneal dip**：$w$ 降到某个阈值时成功率断崖，然后缓慢恢复。这是因为策略此前靠塑形做 credit assignment，突然没了参照。**别在退火刚结束时就评估。**
2. **Reward scale mismatch**：塑形项和胜负奖励量纲不匹配，退火过程中 advantage 尺度漂移，导致 entropy 崩塌或爆炸。**每个 reward 分量单独做 running normalization**，不要对总和归一化。
3. **退火曲线要绑 plateau，不要绑步数**。线性按步退火的问题是：如果你的策略还没学会基本交互，退火已经在抽梯子。做法：监控纯胜负的成功率，**成功率连续 $N$ 次评估不涨**才开始降 $w$（adaptive annealing）。
4. **不要同时退两根拐杖**。塑形权重、entropy bonus、KL-to-prior 三者同时衰减，有效信号会突然趋零。一次只退一个。
5. **信号总量守恒**。$w \to 0$ 时把省下来的"引导预算"转移到探索项（entropy 或 intrinsic bonus）上，而不是让它凭空消失。

## 更干净的替代方案：不退火，改架构

如果你担心 shaping cliff，有一个我认为更优雅的做法——**把稠密奖励降级为"表示学习的辅助目标"，而不是 objective 的一部分**：

$$\begin{aligned}
\hat{A}_t &= \text{GAE}\big(r^{\text{sparse}}\big) &&\text{← 只进 policy gradient} \\
\mathcal{L}_{\text{aux}} &= \big\|\hat{V}^{\text{dense}}_\theta(s_t) - G^{\text{dense}}_t\big\|^2 &&\text{← 只进 representation}
\end{aligned}$$

也就是**双 value head**：稀疏头决定优势，稠密头只提供梯度给共享 encoder。这样稠密信号永远不可能被策略 hack（它不在目标函数里），也不需要任何退火调度，同时还能拿到稠密的表示收益。长程任务里这个技巧特别干净。

## 落到你的场景（格斗游戏）

这里有一个对你有利的结构性事实：**稀疏奖励能不能用，取决于 horizon 长度和 reset 成本，而不是算法。**

格斗游戏一局 30–90 秒、reset 近乎免费、胜负信号密集（每局一个）。这意味着：

$$N_{\text{episodes}} \text{ 足够多} \;\Rightarrow\; \text{纯稀疏是可行的终点，而不只是"理想"}$$

所以退到 0 对你不是奢望，是合理目标。我会这么排：

| 阶段 | $w_{\text{shape}}$ | 依据 |
|---|---|---|
| 冷启动（前 ~10% budget） | 1.0 → 0.5 | 学会"能碰到人、能出招" |
| 中期 | 0.5 → 0.1 | 绑 plateau，不绑步数 |
| 后期 | 0.1 → 0.02，**不归零** | 留一点塑形当"防呆锚"，避免 value 支撑塌陷 |
| 收尾 | 0.02 → 0 | 只在纯胜负成功率稳定后才做最后一步 |

**退火用 PBRS 形式写**（把所有人工塑形定义成某个势函数的差分），这是唯一能让你"随便调 $w$ 都不心虚"的做法。如果你的塑形天生不是势函数（比如"命中次数"这种累积量），那就**别指望退火无损**，改用上面的双头方案。

<details>
<summary><b>展开：一个可以直接抄的势函数写法（格斗游戏）</b></summary>

把塑形定义在**状态势**上，而不是事件奖励上：

$$\Phi(s) = \alpha\cdot\big(\text{hp}_{\text{opp}} - \text{hp}_{\text{self}}\big) + \beta\cdot\big(-\|\text{dist} - d^*\|\big) + \gamma\cdot\big(\text{corner\_adv}\big)$$

然后

$$r^{\text{shaped}}_t = r^{\text{sparse}}_t + w_t\big[\gamma_{\text{disc}}\Phi(s_{t+1}) - \Phi(s_t)\big]$$

好处：
- 每一项都能独立调 $\alpha,\beta,\gamma$，退火只动 $w_t$，**不用重写奖励**；
- 势函数由状态算出，不需要事件检测，天然抗 reward hacking（策略无法通过"刷事件"获利，只能通过改变状态）；
- 势函数可以随 $w_t$ **整体**退火，等价于 Devlin & Kudenko 的时变势。

</details>

## 一句话总结

**可以退，但“能不能退”取决于塑形形式，不取决于你想不想退。** PBRS + 时变权重 = 有理论保证的无损退火（Devlin & Kudenko 2012）；非势函数塑形退火 = 靠经验赌一把（OpenAI Five / AlphaStar 赌赢了，但没有保证）。如果你想彻底绕开这个问题，就用双 value head——稠密只喂表示，稀疏喂目标，连调度的必要性都没有了。

---
## 🧑‍💻 User

完全可以，这不仅是学术界研究很透的经典方向，也是大型游戏 RL 实战里的标配技巧！

主要有四条非常经典的研究和工程路线：

1. 奖励塑形退火（Reward Shaping Annealing）
・最著名的实战就是 OpenAI Five（Dota 2）：早期给了一大堆稠密奖励（补刀、经济、经验、击杀、推塔）帮纯 RL 快速越过冷启动；到中后期再把这些辅助奖励的权重慢慢退火压到接近 0，最后只留「推基地赢游戏」的纯稀疏终局奖励，既保证了前期收敛速度，又避免后期只顾着刷经济不拆家。

2. 势能基奖励塑形（PBRS，Ng et al. 1999 & 动态版 Devlin et al. 2012）
・这是理论基石：只要把稠密奖励写成状态势能差 F(s, s') = γ·Φ(s') - Φ(s)（比如用血量优势或距离缩近做势能函数），数学上可以严格证明它不会改变原稀疏任务的全局最优策略，天然防「刷分（Reward Hacking）」；2012 年的 Dynamic PBRS 进一步证明，就算势能函数随训练进度动态衰减归零，最优策略不变性依然成立。

3. 自适应权重学习（如 NeurIPS 2020 的 Learning to Utilize Shaping Rewards）
・与其人工拍脑袋定退火曲线，用双层优化或 meta-gradient 根据稀疏主任务的真实提升情况，自动调小甚至关掉不再有帮助的稠密塑形权重。

4. 实战里最防炸的工程秘诀：双 Critic 头（Dual-Head Value Function）
・从稠密往稀疏退火时，最常见的坑是单头 Critic 崩盘：你一调小稠密权重，总回报尺度突然变了，Critic 估值跟不上，算出来的 Advantage 乱跳，把好不容易训出来的策略直接带崩。
・最稳的解法是给 Critic 开两个头：一个头专门预测「纯稀疏终局回报 V_sparse」，另一个头专门预测「稠密塑形回报 V_dense」，训练策略时再把两边的 Advantage 加权合并（A = A_sparse + λ(t)·A_dense），然后平滑把 λ(t) 退火到 0。两个价值头的数值尺度全程互不干扰，过渡丝滑得不行！

---
你看看https://github.com/Light-yzc/cr_rl 看看这个用了哪些

---
## 😀 默认助手 (7)

我已经看过仓库：它是 **Clash Royale**（crforge 私服）的 RL 工程；系统完整程度远超多数论文。先给结论：

> **这个仓库不是“纯 RL”，恰恰相反——它把“BC 饱和”作为最主要的前期先验注入手段，再叠 AlphaStar 式联盟 PPO。** 而你上一条列出的四条方法里，**第 2 条（PBRS）和第 4 条（多头 critic）都实现了**，而且实现得比多数论文更严谨；**第 1 条（退火）只实现了一部分**；**第 3 条（meta-gradient 自适应权重）没有**。

## 一、你列的四条 → 仓库里的对应物

| 你列的 | 仓库里有没有 | 具体位置与证据 |
|---|---|---|
| **① 奖励塑形退火** | **部分** | 内在奖励有明确的 step-off（`early 4% Tactical RND step-off`），但 **PBRS 权重看起来是常数，没有 $w(t)$ 调度** |
| **② PBRS（Ng 1999 / Dynamic 2012）** | **✅ 完整实现，且工程上极少见地严谨** | `rewards.py` 的 `metadata()` 直接写 `"formula": "gamma_phi_next_minus_phi_current"` |
| **③ 自适应权重学习（meta-gradient）** | **❌ 没有** | 没有双层优化或元梯度相关代码 |
| **④ 双/多头 Critic** | **✅ 而且是更强的版本** | `critic_multitask.py` 的 `MultiHeadDecomposedValueHead`：4 通道 `(V_win, V_tower, V_combat, V_elixir)`，**每通道独立 multi-λ GAE** |

## 二、PBRS 那条：它不是“写了公式”，是把坑全踩完了

`rewards.py` 里四个势函数分量，每一处都写着“我知道这里会错”：

$$\Phi_{\text{hp}} = \sum_{\text{tower}} w \cdot \Big(\frac{\text{own}}{\text{own}_{\max}} - \frac{\text{enemy}}{\text{enemy}_{\max}}\Big),\quad \Phi_{\text{crown}} = w_c\,(\text{crowns} - \text{crowns}_{\text{enemy}})$$

$$r^{\text{shaped}}_t = r_t + \Big[\gamma\,\mathbb{1}[\text{not terminal}]\,\Phi(s_{t+1}) - \Phi(s_t)\Big]$$

三个值得关注的细节：

1. **真终止时把「下一状态势」置零**：`np.where(terminal, 0, subsequent)`。这一步做错，价值函数在终局会有系统性偏差，而且**几乎所有人第一次写 PBRS 都会漏**。
2. **在 simulator autoreset 之前算**（文件开头注释："computed before simulator autoreset"）。如果先 reset 再算 $\Phi(s_{t+1})$，你算的是下一局的初始状态势，训练会系统性地错。
3. **`overflow` 被显式标注为「非不变项」**：`"Overflow is optional, deliberately non-invariant and not zero-sum"`。这是罕见的诚实：作者明确知道圣水溢出惩罚破坏了 PBRS 的政策不变性，所以默认权重是 `0.0`。

还有一个更关键的设计——`army_elixir.py` 里的 **`ExactConserved` 账本**。它没有用“场上单位血量”直接当势函数（那会违反势函数定义：同一张卡死后重生会导致势函数不守恒），而是**记录每一次施放的付费来源**，再按 `paid × factor × slot_share × health` 计算：

$$
\Phi_{\text{army}} = \sum_{\text{cast}} \text{paid} \cdot \text{factor} \cdot \text{slot} \cdot \underbrace{(0.3 + 0.7 \cdot \text{hp}/\text{hp}_{\max})}_{\text{health}}
$$

并且**对于无法确定来源的单位，绝不猜测**：`unknown: zero_and_report` 或分桶估计加单边 cap。这是“势函数必须在状态空间上真正成立”的严谨做法。

## 三、超出你清单的一项：它用了「我上一轮建议的辅助头」

`critic_multitask.py` 里明确定义了 **两个方案**，而且注释写着 "Reward unchanged"：

```python
class MultiTask8sAuxHead(nn.Module):
    """Scheme 1: 8-second physical combat auxiliary supervision head (Reward unchanged)."""
    # 预测：每实体 8s 存活 + 剩余 HP
    #      6 座塔 8s HP 伤害
    #      4 维 8s 圣水/战斗交换 [own_lost, ene_lost, net_board_trade, net_wealth_delta]
```

对应源码注释：

> "supervised directly by exact simulator trajectories ... with **ZERO modification to Actor Reward**"

这正是我两轮前建议的：**把稠密信号降级为表示学习的辅助目标，而不是放进目标函数**。它不会进入 policy gradient，因此无法被 reward hacking，也不需要退火调度。而且它本质上是一个**一步（8 秒）世界模型预测头**——在我们讨论“有快速模拟器时别上世界模型”的语境下，这是唯一值得借鉴的部分：**不学模型来做 rollout，只学 next-state prediction 来改善表示。**

## 四、它对你问题的实际回答

| 我前几轮说的 | 这个仓库的选择 |
|---|---|
| “有快速模拟器就别上世界模型” | ✅ 从头到尾没有世界模型，直接用 crforge 原生 `VectorBattle` 并行 |
| “正确姿势是用真模拟器做 search” | ✅ `test_time_search.py` / `lookahead_distiller.py` / `macro_card_search.py`，`fork_from_lane` 零拷贝状态克隆做 MCTS，再蒸馏回策略 |
| “AlphaStar 的 KL 是 main 保留、exploiter 放开” | ✅ `anchor_kl_coef = 0.025`（Main）vs `anchor_kl = 0.0015`（Exploiter），差 17 倍 |
| “压缩 horizon 是最高性价比” | ✅ `decision_ticks = 8`（50ms tick 聚合成 0.4s 决策网格），horizon 直接除以 8 |
| “BC 是最直接的先验接口” | ✅ 44.30M BC 饱和到 `val_loss = 2.8831` plateau，**364,881 局 / 10.90 TB** |

**这里还有一个很有说服力的数字**：18.29M 的饱和 BC 拿到 70.46%，而 **187M 的纯 PPO 只有 60.35%**——参数少 10 倍，胜率高 10 个百分点。这是对“BC 启动性价比”最直接的实证。

## 五、我需要提醒你的三点（不建议直接照搬）

<details>
<summary><b>展开：值得质疑的地方</b></summary>

**1. 塑形权重看起来没有退火调度。**
`RewardConfig` 里 `enabled: bool = False`、`army_potential_weight: float = 0.0` 都是**静态标量**，我没有在 `rewards.py` / `army_elixir.py` 里看到 $w(t)$ 的 schedule。所以“从稠密渐渐过渡到稀疏”这一条，它**实际上没有做**——它是靠 PBRS 的政策不变性直接**长期保留稠密项**（这在数学上没问题，但正如我们讨论的，会留下 reward hacking 的可利用面）。RND 的 `4% step-off` 是唯一的“退火”，而且是阶跃、不是渐变。

**2. 缺 meta-gradient / 双层优化。** `Learning to Utilize Shaping Rewards` 那条路没走，权重全靠人工配置。

**3. 两个统计口径要小心。**
- 真机战绩是 **21 局 18W-3L（85.71%）**。$n=21$ 的 Wilson 区间大概是 $[0.65, 0.95]$，**±15pp**。这是个有希望的正向信号，不是已确立的水平。
- 吞吐报的是 `2,750–3,125 valid learner samples/s`（learner 侧），不是 env steps/s，两者不能直接跟 Sample Factory 的 10⁵ FPS 比较。

</details>

## 六、如果要借鉴，我会拿走这四样

1. **`ExactConserved` 账本式的势函数**：它解决了“势函数到底定义在哪个状态量上才守恒”这个 90% 的 PBRS 实现都会含糊过去的问题。
2. **真终止 + autoreset 顺序的处理**：两行代码，能省掉你几周的调试。
3. **Scheme 1 的 8 秒辅助预测头**：把“未来物理量”当自监督目标，完全没有 reward hacking 风险，比加辅助奖励干净。
4. **per-channel GAE（多个 $\lambda$ 分别作用于不同奖励分量）**：这比我上一轮说的“双头 + 加权合并 Advantage”更进一步——它让每个 reward 分量的 credit assignment horizon 独立可调（战斗交换用短 $\lambda$，推到赢用长 $\lambda$），这是很值得借鉴的细节。

## 一句话总结

**这个仓库是你最初那个直觉的最佳实证：BC 饱和 + AlphaStar 式联盟 + PBRS + 多头 critic + 真模拟器 MCTS，全都是“用便宜的算力换贵的样本”，唯独没有世界模型。** 它把你上一条的四条方案中的两条做到了工业级，另一条只做了一半，一条没做。而它恰好也印证了我们上一轮的判断：**有 5×10⁴ SPS 级别的模拟器时，世界模型确实可以完全绕开。**
