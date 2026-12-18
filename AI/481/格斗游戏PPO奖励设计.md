# 格斗游戏PPO奖励设计

## 🧑‍💻 User

格斗游戏做ppo一般怎么设置奖励策略？ 有没有类似拳皇街霸得格斗组sota还有真人快打之类得样本参考 要不要细分奖励. 针对按键抖动.格挡 挂机之类得的细分项目？ 还是简单策略

---
## 😀 默认助手 (7)

# 格斗游戏 PPO 奖励设计：结论与 SOTA 参考

先给你结论，再给证据和代码。

> **一句话：主干用“HP 差分 + 终局权重”这种所谓“简单策略”，细分子项仅作为可插拔的风格化插件，绝不替代主干。**
> 你列的“按键抖动 / 格挡 / 挂机”三项里，**只有“挂机”值得做成显式奖励项**，另外两个应在动作空间和观测里解决。

---

## 一、先分清目标：竞技向 SOTA vs 产品化陪练

这两条路的奖励设计几乎是相反的：

| 目标 | 奖励 | 典型做法 |
|---|---|---|
| **变强（竞技）** | 极简，HP 差分 + 胜负 | $r_t = \Delta HP$ ，靠 self-play 逼出防守、确反、连招 |
| **像人 / 好玩（陪练）** | 细分、模块化、多风格 | 一套系数训 3~7 种风格 agent，按难度分档选择 |

单人零和博弈的胜负奖励是**完备**的：不防守就会输，所以 HP 差分 + 自对战不需要额外奖励教会防守。**这正是竞技向不细分奖励的原因。**

---

## 二、三层奖励结构（推荐直接照这个搭）

### Level 0：必须有的主奖励（不可省）

$$\begin{aligned}
r_t &= \left(HP^{self}_{t+1} - HP^{self}_{t}\right) + \left(HP^{oppo}_{t} - HP^{oppo}_{t+1}\right) \\
r_t &= 7 \cdot r^{HP}_t \quad \text{若 } t = T
\end{aligned}$$

- **用差分而非绝对值**：保证等级/血量上限无关的尺度不变性。
- **终局放大**（Shūkai 用 ×7）：把“赢”塞进同一条 reward stream，不用另开 terminal bonus，PPO 的 advantage 更平滑。
- **HP 必须归一化**：先除 max_hp 再乘系数；否则 value loss 会难以收敛。
- **超时平局必须定义清楚**：血多者胜（街霸/拳皇默认），否则 agent 会学会拖时间。

### Level 1：风格化 / 技巧塑形（可选，模块化，系数化）

翻成大白话就是：**“你想让它成为什么风格，就给什么项”**，而不是“所有项都打开”。

### Level 2：反退化正则（诊断驱动，出问题才加）

---

## 三、你要的样本参考（都是能落地的）

### 1. Tencent Shūkai — 火影忍者手游，ICML 2024（最值得抄）
`arXiv:2406.01103`｜已上线，5 亿+ 场人机对局，留存 +5%

- **奖励**：就是上面那条 HP 差分 + 终局 ×7。**没有别的项。**
- 三种风格 reward：`balanced`（对手血量/自己血量/资源权衡）、`cautious`（优先保资源保血，少挨打）、`aggressive`（只盯对手血量，尽快击杀）。
- **按键抖动的工业解法不是奖励，而是这四件事**：action mask 约束 → **降低决策频率**（让反应速度像人）→ **动作执行概率**（三档难度）→ 三个独立 action head（移动方向 / 技能 / 方向）。
- 训练：PPO + GAE + HELT 异构联赛 + PFSP。**状态量化(QS) 泛化更好但上限略低；用 character ID(FIS) 上限高但遇到新角色掉 36%**——你角色池大就选 QS。

### 2. NCSoft Blade & Soul — `arXiv:1904.03821`（打赢 5 位职业选手，62% 胜率）
三种 **reward shaping** 造三种风格 agent，再让它们互相自对战（self-play curriculum）+ data skipping 提数据效率。这是“细分奖励用于**风格**而非用于**变强**”的经典做法。

> 关键启发：他们细分奖励是为了**造出能互相陪练的对手池**，不是为了提升单个 agent 的上限。

### 3. 街霸 II 双层级系统 — `arXiv:2504.07425`（Togelius 组，**最接近你问的“要不要细分”**）
用 PPO + stable-baselines3 做的**模块化奖励函数（Modularized Reward Function）**，一套代码训 7 种 agent：

| 参数 | Default | Special Move | Defensive | Air | Newbie | Coward | Key-Spamming |
|---|---|---|---|---|---|---|---|
| Reward scale | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| Raw reward coef | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | **0.0** |
| Special move bonus | 1.0 | **3.0** | 1.0 | 0 | 0 | 0 | 0 |
| Projectile bonus | 1.0 | 1.0 | 1.0 | 0 | 0 | 0 | 0 |
| Distance bonus | 1.0 | 2.0 | 0 | 0 | 0 | 0 | 0 |
| Special move reward | 0 | **10.0** | 0 | 0 | 0 | 0 | 0 |
| Projectile reward | 0 | 0 | **10.0** | 0 | 0 | 0 | 0 |
| Distance reward | 0 | 0 | 0.02 | 0 | 0 | **0.2** | 0 |
| In-air reward | 0 | 0 | 0 | **0.05** | 0 | 0 | 0 |
| Time reward | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Cost coef | 0 | 1.0 | 0 | 0 | 1.0 | 3.0 | **−1.0** |
| Special move cost | 0 | 0 | 0 | 0 | **30.0** | 5.0 | −3.0 |
| Regular attack cost | 0 | 1.0 | 0 | 0 | 0 | 1.0 | 2.0 |
| Jump cost | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Vulnerable frame cost | 0 | 0.05 | 0 | 0 | 0 | 0 | 0 |

三个值得抄的点：

1. **`cost coefficient` 是可正可负的“动作速率项”**。`key_spamming` 那列取 **−1.0**，意思是“按键就给奖励”——他们**故意**训一个乱按的对手给新手打。**按键抖动在做陪练场景里是 feature 不是 bug。**
2. **`Vulnerable frame cost`**（处于不能操作的硬直帧就罚）——这是唯一一个我觉得值得抄进你项目的“操作质量”项。
3. **只加一个 special move reward，高级招式使用率就 +156%**；但**胜率提升来自网络结构，并不来自奖励**。

⚠️ 顺带提醒：这篇表里写 $\\gamma = 0.1$ 几乎肯定是排版错误（格斗回合那么长，$\gamma$ 应该是 0.99~0.995），别照抄。

### 4. 街霸 II 极简开源基线 — `linyiLYi/street-fighter-ai`（中文项目，最适合第一天跑通）
PPO + SB3 + self-play，输入纯 RGB 像素，**只读 `agent_hp` / `enemy_hp` 两个内存地址**。README 里明说：靠 **“Mitigating Cowardice for Reinforcement Learning”（IEEE CoG 2022）的 penalty decay 机制**解决了“怂到只后退不出招”的问题。这就是**挂机/消极**问题的标准答案。

### 5. FightingICE / DareFightingICE（CIG 官方竞赛平台，有历届冠军代码）
- `flyingmarkk/FightingICE` — CoG 2023 **第二名**，用的是 **offline RL（TD3+BC / CQL / BCQ / CRR）**，不是 PPO。如果你能离线采数据，这条路比 PPO 自对战便宜得多。
- `krlkud/DareFightingICE-7.0-_RL_Purdue`、`CookieBadger/DareFightingICE-ML` 等可当脚手架。

### <details><summary>关于真人快打 / 拳皇（点开看坏消息）</summary>

- **真人快打**：没有官方 API，gym-retro 支持也很差，公开的 **SOTA 基本不存在**。学术界 2D 格斗基准已被 **FightingICE（原创 Java 游戏）/ SF2（gym-retro）/ DIAMBRA Arena** 三家占满。
- **拳皇**：SNK 无公开接口，公开工作极少，社区基本靠 MAME + Lua 脚本 / 内存扫描自建环境。
- 结论：**环境自己搭，方法论抄上面 4 篇。** 你要读的内存变量就是：双方 HP、x/y、剩余时间、当前状态机 ID（硬直/受击/浮空）、hitstun、是否防御中、上一帧动作。这些够了。

</details>

---

## 四、直接回答你的三项

<details open>
<summary><b>按键抖动 → 不加奖励项</b></summary>

奖励里加“动作变化惩罚”**极其危险**：权重稍大就学成“僵住不动”（比抖动更糟），稍小又没用。按优先级做：

1. **frameskip / action repeat = 4~6**（PPO 每个决策覆盖多帧）——这一步能消掉 80% 的抖动。
2. **sticky action**，$p \approx 0.25$ 概率沿用上一帧动作。
3. **把上一帧动作 + 最近 N 帧动作 one-hot 塞进观测**（SF2 那篇用了 100 帧 + LSTM 来学波动指令）。
4. **降熵正则**：`ent_coef` 从 0.01 往下调。
5. 兜底才用 $\lambda \sum |a_t - a_{t-1}|$，$\lambda \sim 10^{-3}$，并且**只在训练后期开**。

工业界真正的解法是 Shūkai 的**降低预测频率 + 动作执行概率**，不是奖励。

</details>

<details open>
<summary><b>格挡 → 绝对不给正向奖励</b></summary>

**给“格挡/防御”正奖励 = 直接训出一个无脑蹲防挂机的 bot。** 因为“不掉血”已经在 HP 差分里被奖励了，再奖励一次是双重计分。

真正值得加 shaping 的是**格挡的“正确时机”**，而这用奖励很难表达。退而求其次的替代项：

- **Whiff punish bonus**：对手出招落空后 3~5 帧内你命中 → 额外奖励。这才是格斗的核心技术，比“格挡”值钱。
- **确反/连招**：可以做 combo reward，但**必须用 hitstun / damage scaling 判断**，否则会学成无限循环同一个 loop。

</details>

<details open>
<summary><b>挂机 / 消极 → 唯一值得显式加项的反退化</b></summary>

这叫 **cowardice**，是格斗 DRL 的经典病。三个手段，从轻到重：

1. **HP 领先时加时间惩罚**（拖时间不划算）。
2. **距离项**：`distance reward` 给“贴近”正奖励（Shūkai 的 aggressive 型：只盯对手血量，迫使自己尽快结束）。
3. **Penalty decay**（CoG 2022）：给消极行为一个**随时间衰减**的惩罚，早期压制、后期释放，避免长期污染策略。

另一个免费手段：**直接用 aggressive 型 reward 训出“敢打”的底座**，再用 balanced 型微调。

</details>

---

## 五、可落地的代码骨架

```python
from dataclasses import dataclass, field

@dataclass
class RewardConfig:
    # ---- Level 0: 主干（永远只有这一条是必需的） ----
    hp_diff_coef: float = 1.0        # 己方掉血 -1，对手掉血 +1
    terminal_mult: float = 7.0       # 终局那一帧放大（Shūkai=7）
    reward_scale: float = 1e-3       # 整体缩放，保证单步量级 ~1e-2
    # ---- Level 1: 风格化插件（默认全 0，按需开） ----
    special_move_bonus: float = 0.0  # 招式打出的伤害额外加权
    projectile_bonus: float = 0.0
    distance_bonus: float = 0.0      # 按距离给伤害加权
    special_move_reward: float = 0.0 # 出招就给（不吃伤害也给）
    distance_reward: float = 0.0     # 正值=保持距离，负值=贴身
    in_air_reward: float = 0.0
    time_reward: float = 0.0         # 正值=拖时间，负值=速攻
    # ---- Level 2: cost / 反退化 ----
    cost_coef: float = 0.0
    special_move_cost: float = 0.0
    regular_attack_cost: float = 0.0
    jump_cost: float = 0.0
    vulnerable_frame_cost: float = 0.0  # 硬直帧被罚（推荐的唯一操作质量项）
    idle_penalty: float = 0.0           # 挂机罚
    idle_penalty_decay: float = 1.0     # penalty decay，1.0=不衰减
    lead_time_penalty: float = 0.0      # HP 领先时的时间罚

def compute_reward(prev, cur, act, cfg: RewardConfig, t_frac: float):
    """t_frac: 当前回合进度 0->1，用于 decay"""
    maxhp = cur.max_hp
    # ---------- Level 0 ----------
    r = cfg.hp_diff_coef * (
        (prev.self_hp - cur.self_hp) + (cur.oppo_hp - prev.oppo_hp)
    ) / maxhp
    if cur.terminal:
        r *= cfg.terminal_mult          # 赢/输的强信号，别再另加 terminal bonus

    # ---------- Level 1 ----------
    dealt = (prev.oppo_hp - cur.oppo_hp) / maxhp
    if act.is_special:   r += cfg.special_move_bonus * dealt + cfg.special_move_reward
    if act.is_projectile:r += cfg.projectile_bonus   * dealt + cfg.special_move_reward * 0
    r += cfg.distance_bonus * dealt * cur.norm_dist      # 远/近加权
    r += cfg.distance_reward * (cur.norm_dist - prev.norm_dist)
    r += cfg.in_air_reward if cur.self_in_air else 0.0
    r += cfg.time_reward * (1.0 / max(cur.time_left, 1))

    # ---------- Level 2 ----------
    cost = 0.0
    if act.is_special:        cost += cfg.special_move_cost
    if act.is_regular_attack: cost += cfg.regular_attack_cost
    if act.is_jump:           cost += cfg.jump_cost
    if cur.in_vulnerable:     cost += cfg.vulnerable_frame_cost
    if cur.idle_frames > 30:  cost += cfg.idle_penalty * (cfg.idle_penalty_decay ** t_frac)
    if cur.self_hp > cur.oppo_hp: cost += cfg.lead_time_penalty
    r -= cfg.cost_coef * cost

    return r * cfg.reward_scale
```

配套的 PPO 侧要点：

```python
# 观测：结构化特征 + 最近 N 帧动作 one-hot（治抖动）
obs = dict(
    self_hp=..., oppo_hp=..., dist_x=..., time_left=.../99.0,
    self_state=..., oppo_state=...,          # 状态机 ID: idle/walk/attack/hitstun/block
    last_action_onehot=...,                  # 上一帧动作
    action_hist=...,                         # 最近 8~16 帧，喂给 LSTM
)
# 动作：multi-binary（每键一个 Bernoulli），别用 40 维 one-hot 大动作空间
# Algo：PPO, gamma=0.995, gae_lambda=0.95, ent_coef=0.01->0.001 线性衰减,
#       clip=0.2, n_steps=512, 12~32 并行 env, lr 2.5e-4 -> 2.5e-6
# 训练：30% 内置AI + 70% self-play，policy pool = all，50% 左右互换
```

---

## 六、最小可行路线（建议照这个顺序）

| 阶段 | 做什么 | 只看什么指标 |
|---|---|---|
| **P1** | 纯 HP 差分 + 终局 ×7，multi-binary 动作 + frameskip=4 + sticky，self-play 混合脚本 AI | winrate、**idle frame 占比**、按键熵 |
| **P2** | 若消极 → 加时间/距离项或 penalty decay；若只会一招 → 加 special move reward | 平均距离、special move/round、有效出招率 |
| **P3** | 若要产品化陪练 → 抄 SF2 那张系数表，训 3~7 个风格 agent + 难度分档 | behavior 分布 CDF vs 人类玩家 |

**注意 P3 的教训**：那套“细分奖励”的价值在于**造出多样化的对手池**，而非训练单个最强的 agent。如果你只是想要一个强 bot，P1 就够，P2 大部分都可跳过。

---

### <details><summary>参考清单（含可点击 ID）</summary>

- **Shūkai**（火影忍者手游 / 腾讯）— *Advancing DRL Agents in Commercial Fighting Games* — `arXiv:2406.01103`，ICML 2024
- **Blade & Soul**（NCSoft）— *Creating Pro-Level AI for a Real-Time Fighting Game Using DRL* — `arXiv:1904.03821`
- **街霸 II 模块化奖励 + 7 风格 agent** — *Enhancing Player Enjoyment with a Two-Tier DRL and LLM-Based Agent System for Fighting Games* — `arXiv:2504.07425`
- **多样性难度** — *Diversity-based DRL Towards Multidimensional Difficulty for Fighting Game AI* — `arXiv:2211.02759`
- **消极行为** — *Mitigating Cowardice for Reinforcement Learning* — IEEE CoG 2022, `ieee-cog.org/2022/assets/papers/paper_111.pdf`
- **DareFightingICE** 竞赛 / CIG：`github.com/TeamFightingICE`、`flyingmarkk/FightingICE`（CoG2023 第二，**offline RL**）
- **SF2 极简 PPO 基线**：`github.com/linyiLYi/street-fighter-ai`

</details>
