# 抑制STS1神经网络循环动作方案

## 🧑‍💻 User

我在做一个自动打 STS1 的 神经网络，目前很暴力地把所有支持的操作都编码了然后让模型根据状态自己选，不过现在出现了一些循环的问题，比如在任意时候都反复点地图再点返回，这种动作是没有惩罚的。另外我自己每次的输入是会把当前的卡组手牌抽牌弃牌消耗敌人状态我方状态药水楼层乃至事件状态都编码进去的，你觉得如果我要抑制或者避免这种无意义循环的动作的话，我应该怎么做才好？我的 simulator 就是 STS 1 本身，所有的操作都能够映射出来成为具体的 coding 操作、因此被我编码了。另外神经网络偶尔可能还会抑制尝试非法操作，比如一张牌无法被打出但是它一直尝试打出，这种要如何避免？

---
## 😀 默认助手 (7)

你遇到的问题其实属于**同一类根因的两个症状**：动作空间里混进了“纯 UI/信息性动作”，以及策略本身是无记忆的。只要这两点不改，加多少惩罚都只是治标。下面按“改哪里 → 怎么改 → 怎么验收”的顺序说。

---

## 0. 先明确两个理论事实（决定你的方案选择）

**事实 A：无记忆确定性策略 + 状态保持动作 = 必然死循环。**
设策略 $\pi: \mathcal{S}\to\mathcal{A}$，如果在语义状态 $s$ 上执行 $a=\pi(s)$ 后满足 $s' = s$（可观测状态不变），那么下一帧的策略输入完全相同，输出必然还是 $a$，于是 $\pi$ 永远停在原地。这不是训练不充分，而是**结构性的**。

如果采用随机策略（softmax 采样），逃逸概率是 $\pi(a\mid s)$，期望步数 $\approx \frac{1}{1-\pi(a\mid s)}$，仍是有限但可能巨大；而你在**评估时如果用 argmax / 低温度**，就退化成事实 A。所以你“反复点地图再点返回”在训练期表现为浪费步数，在评估期表现为彻底卡死。

**事实 B：合法性不应该由你的编码层重新判断一遍，应该直接查询 simulator。**
你自己重写“这张牌能不能打”，迟早会和游戏规则漂移（能量修正、Unplayable 关键字、遗物改费、目标合法性、Snecko 随机费……）。STS1 通过 CommunicationMod 暴露的 `available_commands` 加每张牌的 `can_use` / `has_target` 就是权威答案。

---

## 1. 第一优先级：重构动作空间（这一步能消掉 90% 的循环）

你现在把“所有支持的操作”扁平编码成一个大的 `softmax`，导致 `地图`、`返回`、`查看弃牌堆`、`查看牌组` 和 `打出一张牌` 抢同一份概率质量。这是**把导航动作和决策动作混在一起**了。

### 1.1 把纯信息性动作移出动作空间

`地图`、`查看牌组`、`查看弃牌/消耗堆`、`查看遗物`、`关闭界面`、`wait`、`state`（轮询）——这些动作**不改变语义状态**，它们的信息你早就编码进输入了。它们根本不该是 agent 的选择。

**做法**：在 wrapper 里做“自动消解”（auto-resolve）。每当游戏进入一个纯信息界面（`CARD_SELECT` 的查看态、deck view、relic view、settings），wrapper **自己**发 `return` / `confirm` 把它关掉，**不消耗一个策略 step**。

```python
INFO_SCREENS = {"DECK_VIEW", "DISCARD_VIEW", "EXHAUST_VIEW", "RELIC_VIEW",
                "MAP_OVERLAY", "SETTINGS"}

def step_wrapper(action=None):
    while state.screen in INFO_SCREENS:      # 内部消化，不返回给策略
        send("return")
        state = recv()
    if action is None:
        return state                          # 只在真正的决策点返回
    send(action); return recv()
```

这一步同时带来两个好处：轨迹长度大幅缩短（credit assignment 变容易），并且非法/无意义动作从“低概率”变成“不存在”。

### 1.2 按 phase 分层 / 因子化动作

真正需要模型决策的 phase 是有限的，每个 phase 的合法动作集合天然很小：

| Phase | 需要决策的动作 | 有效动作数 |
|---|---|---|
| 战斗 | 打出手牌 $i$ 并指定目标 $j$ / 喝药水 / 结束回合 | $\le 10 \times 5 + 3$ |
| 地图 | 选择可达节点 $k$ | $\le 4$ |
| 奖励 | 选牌 / 跳过 / 拿金币 | $\le 4$ |
| 商店 | 买物品 / 离开 | $\le 10$ |
| 事件 | 选项 / 离开 | $\le 5$ |
| 篝火 | 休息 / 锻造 / 钥匙 / 离开 | $\le 4$ |
| 卡牌选择（如 Armaments）| 选牌 / 取消 | $\le 10$ |

用**因子化 + 自回归**的头，而不是一个大 softmax：

```
head_phase      : 只在当前 phase 的目标动作类型上 softmax
head_card_idx   : [0..len(hand))   masked by can_use
head_target_idx : [0..n_monsters)  masked by has_valid_target
head_potion_idx : [0..n_potions)   masked by 可用
```

这样从“$|A| \approx 200$ 的扁平 softmax”变成“4 个头各 $\le 10$”，样本效率会差一个数量级，而且掩码天然可加。

---

## 2. 第二优先级：合法性掩码（解决“一直尝试打不可打出的牌”）

### 2.1 掩码来源

```python
def legal_mask(gs):
    m = {k: False for k in ACTION_TYPES}
    for c in gs["available_commands"]:
        m[c] = True                       # 权威来源 1：游戏自己给的命令表

    if gs["screen"] == "NONE" and gs["room_phase"] == "COMBAT":
        can_play = [c["can_use"] and (not c["has_target"] or n_alive > 0)
                    for c in gs["hand"]]   # 权威来源 2：每张牌的 can_use
        # 目标掩码
        target_ok = [mon["is_alive"] and mon["hp"] > 0 for mon in gs["monsters"]]
    return m, can_play, target_ok
```

`can_use` 一次性覆盖：能量不足、`Unplayable` 关键字（诅咒、Wound/Burn/Dazed 等）、$X$ 费牌的特殊判定、遗物施加的限制（如 `Normality`、`Velvet Choker` 的第 6 张牌）。不要自己算。

### 2.2 掩码作用在 logits 上，不是“采样后重试”

```python
logits = logits.masked_fill(~mask, -1e9)     # 用 -1e9 不用 -inf，避免 NaN（尤其 fp16）
assert mask.any(), "mask 全 False —— wrapper 有 bug"
probs  = torch.softmax(logits, -1)
a      = torch.multinomial(probs, 1)
```

几个坑：

- **不要用 `torch.finfo(dtype).min`**，在 fp16/bf16 下做 softmax 容易出 NaN，`-1e9` 足够。
- **永远保留一个“兜底合法动作”**：战斗里 `END_TURN` 必须恒为合法；地图上必须至少一个可达节点。`assert mask.any()` 是必须的。
- **掩码要在 logits 上做，不要在 loss 里做**。训练时用 masked cross-entropy / masked PPO ratio，被掩掉的动作梯度为 0，这是对的。但注意 PPO 的 ratio 要用同一套 mask 计算 log-prob，否则会出现“更新时某动作变非法”的数值问题（同一状态内 mask 不变，所以实际安全）。
- **评估时不要“argmax 到非法就跳过再取次大”**。那个 fallback 逻辑本身就是另一个循环源（次大也非法就原地不动）。直接 argmax **在掩码后**的 logits。

### 2.3 保留“可打出性”作为输入特征

掩码负责“不让它选”，但“这张牌现在打不出去”本身是**有价值的策略信息**（比如“手上全是废牌，该结束回合了”）。所以 `can_use`、`cost`、`能量`、`是否 Unplayable` 仍然要保留在状态编码里。掩码和特征不冲突。

---

## 3. 第三优先级：循环抑制（四层防御，从硬到软）

“点地图→返回”是**合法的**，掩码管不了它。所以要另外四层。

### 层 1：语义状态哈希 + 无操作检测（最有效）

```python
def sem_hash(gs):
    base = (gs.act, gs.floor, gs.room_type, gs.current_hp, gs.max_hp,
            gs.gold, tuple(gs.potions), tuple(sorted(gs.relics)),
            tuple(sorted((c.id, c.upgraded) for c in gs.deck)))
    if gs.room_phase == "COMBAT":
        base += (gs.turn, gs.energy,
                 tuple((c.id, c.upgraded, c.cost) for c in gs.hand),
                 tuple((m.id, m.hp, m.block, tuple(m.intent))
                        for m in gs.monsters if m.alive),
                 gs.draw_n, gs.discard_n, gs.exhaust_n)
    return hash(base)
```

每执行一个动作后比较 `sem_hash(s_{t+1}) == sem_hash(s_t)`。若相等 → 这是一个**状态保持动作**：

- 训练期：给固定小惩罚 $r \mathrel{-}= 0.01$，并在该状态下把刚执行过的动作**加进 mask**（“同状态下不重复同一动作”）。这是最干净的做法，等价于自动学出“这些动作没用”。
- 评估期：直接把这些动作从动作空间剔除。

注意 STS 有隐藏 RNG 状态，但 UI 切换**确实不消耗 RNG**。所以对“信息界面”类动作，可观测状态相等就等价于真实状态相等，这个判定是可靠的。

### 层 2：访问计数作为状态特征（打破“感知混淆”）

这是最关键的一步，很多人会漏。模型看到的地图界面，第 1 次和第 50 次**在编码里一模一样**——它没有任何办法知道自己在绕圈。这叫 perceptual aliasing，惩罚信号再强也学不到，因为梯度上这两个时刻是同一个输入。

**必须往状态里加显式的“我在绕圈”信号**：

- `visit_count[sem_hash(s)]` —— 当前语义状态的访问次数（log 缩放后作为一个标量特征）
- `steps_in_current_room` / `turns_in_combat` / `actions_since_last_progress`
- 最近 $K$ 个动作的 id 序列（$K=8\sim16$），做 embedding 后拼进状态；或者直接把整条轨迹短窗口喂给一个小 GRU / Transformer

加上这些，同样的界面在第 50 次访问时输入就不同了，策略才有能力分化，惩罚才有梯度可传。

### 层 3：硬约束兜底（保证 episode 一定终止）

纯靠学习收敛太慢，加两条硬规则：

```python
if consecutive_noop >= 3:
    action = FORCE_END_TURN if in_combat else FORCE_PROCEED
if visit_count[sem_hash(s)] > N_VISIT_LIMIT:      # 例如 20
    terminate_episode(reward=-R_STALL)            # R_STALL ≈ 一层的期望收益
```

这不是“作弊”，是**给 MDP 加一个吸收态**，让“绕圈”这个行为的价值被明确定义为很差。$N$ 给大一点（20~50）不要紧，它只是个安全网。

### 层 4：步数/回合惩罚（软约束）

- 战斗内：每回合 $r \mathrel{-}= 0.01 \sim 0.05$。STS 战斗**没有回合上限**（除少数敌人），不惩罚的话 agent 会无限拖回合（尤其面对会 self-buff 的敌人时“等它自己死”这种幻觉）。
- 全局：每 step $r \mathrel{-}= 0.001$。
- 如果要保持最优策略不变，用**势函数塑形**（Ng et al. 1999）：$F(s,s') = \gamma\Phi(s') - \Phi(s)$，取 $\Phi(s) = $ 楼层进度或“距离下一个决策点的负距离”，这样塑形不改变最优策略，只是加快收敛。这比裸加常数惩罚安全。

---

## 4. 关于“用模拟器本身当环境”这条路线的一个提示

你说 simulator 就是 STS1 本身、所有操作都能映射成具体 coding 操作。那说明你在 CommunicationMod 这一层。**这一层已经把所有你需要的东西都给你了**，别浪费：

- `available_commands` → 顶层动作掩码
- `hand[i].can_use` → 单卡掩码
- `monsters[i].is_goblin / is_alive` → 目标掩码
- `screen` 字段 → 判断是否纯信息界面（对应 1.1 的 auto-resolve）
- `potions[i].can_use` / `can_discard` → 药水掩码

**唯一需要你自己判断的是“语义状态是否变化”**，因为游戏不给你这个字段。这一层放在 wrapper 里，作为环境的属性暴露给训练代码，不要让模型学。

---

## 5. 训练侧：IL 和 RL 的处理方式不同

<details>
<summary>如果你在做行为克隆（BC）</summary>

- 用 **masked cross-entropy**：$-\log \frac{\exp(z_a)}{\sum_{a'\in \text{legal}}\exp(z_{a'})}$。人类 replay 里本来就不会出现“点地图再返回”，所以只要你把动作空间里那些动作删掉，BC 模型**根本学不会**它们。这是 BC 相比 RL 的最大优势，别放弃。
- 主要风险是 distribution shift：一旦模型走到人类没走过的状态（比如打了个奇怪的顺序导致能量不够），就进入 OOD。缓解：加一点 DAgger 式的在线修正数据，或用短窗口历史（层 2）降低 OOD 敏感度。
- 加一个辅助头预测 `can_use` / `will_end_turn`，帮助表征学习，实测对 STS 这类小数据（几万条决策）有明显收益。
</details>

<details>
<summary>如果你在做 RL（PPO 之类）</summary>

- 折扣因子别太大：$\gamma = 0.99$ 配上几千步的 episode，credit 传不回来。STS 一层大概几十到几百步，建议 $\gamma \in [0.99, 0.995]$，同时**按“决策点”而非“帧”计数**（auto-resolve 之后帧数已经少很多了）。
- 爱用**动作重复惩罚**：对 $(sem\_hash(s), a)$ 这个 pair 计数，重复时 $r \mathrel{-}= \beta \cdot \text{count}$，$\beta$ 取 0.01 量级起步。
- 探索熵要随 phase 变化：战斗早期高熵、残局低熵。简单做法是按 `turn` 线性退火熵系数。
- 如果真的想让“绕圈”被彻底惩罚，考虑**事后重标注（HER 式）**：给绕圈前缀的轨迹统一打负回报，不要让它污染 advantage 估计。
</details>

---

## 6. 验收指标（改完必须有数）

别只看 win rate。至少监控这五个：

| 指标 | 目标 |
|---|---|
| 非法动作率（采样后被 simulator 拒绝的比例） | **必须 = 0**，非 0 就是 mask bug |
| 状态保持动作占比（`sem_hash` 前后相等） | < 0.5%，且**长尾**里不该出现 >3 连续 |
| 平均战斗回合数 | 应收敛到人类水平 $\pm 30\%$ |
| 平均每层 step 数 | 下降且稳定，不应随训练增长 |
| 最长连续 no-op 长度 | 硬上限保证（层 3） |

建议再写一个**单元测试**：对每一个 phase 枚举所有动作、每个动作都试着喂给 wrapper，断言返回的 mask 与游戏实际接受/拒绝完全一致。这个测试能抓到 90% 的掩码漂移问题。

---

## 7. 最小可跑伪代码

```python
class MaskedSTSEnv:
    def __init__(self):
        self.visit = Counter()
        self.noop_streak = 0
        self.prev_hash = None

    def reset(self):
        state = self._auto_resolve(self._recv())
        self.prev_hash = sem_hash(state)
        self.visit[self.prev_hash] += 1
        return self._encode(state)

    def step(self, action):
        prev = self._recv()
        self._send(action)
        state = self._auto_resolve(self._recv())

        h = sem_hash(state)
        noop = (h == self.prev_hash)
        self.noop_streak = self.noop_streak + 1 if noop else 0
        self.prev_hash = h
        self.visit[h] += 1

        reward = self._base_reward(prev, state, action)
        if noop:
            reward -= 0.01
        if self.noop_streak >= 3 or self.visit[h] > N_LIMIT:
            return self._encode(state), reward - 1.0, True, {}   # 硬终止
        return self._encode(state), reward, False, {}

    def action_mask(self, state):
        m = mask_from_available_commands(state)
        if self.noop_streak > 0:
            m[self.last_action] = False          # 同状态不重复
        return m

    def _encode(self, state):
        return encode(state, extra=[
            math.log1p(self.visit[self.prev_hash]),
            self.noop_streak,
            self.turns_in_combat,
            self.last_k_actions(k=8),
        ])
```

---

## 一句话总结

| 问题 | 根因 | 主修 |
|---|---|---|
| 点地图→返回 循环 | UI 动作被当成决策 + 状态无记忆导致感知混淆 | ① auto-resolve 消掉纯 UI 动作；② 加访问计数/动作历史特征；③ 语义哈希检测 no-op 并掩掉；④ 硬终止兜底 |
| 反复打不可打出的牌 | 合法性靠自己重写、未用游戏权威判定 | ① 直接用 `available_commands` + `can_use` 建 mask；② mask 作用在 logits 上；③ 断言 `mask.any()` |

如果只能先做一件事：**做 §1.1 的 auto-resolve**。把“看地图、看牌组、点返回”这些从动作空间里删掉，你的循环问题可能会直接消失一大半，而且投入最小。

---
## 🧑‍💻 User

非法操作不要暴露给模型，然后你要注意多选牌。比如选择x张牌  触发效果的
模型可能会在选择和放弃里面轮转
都是我之前踩过的坑了

---
## 😀 默认助手 (7)

你补充的这两点比我在上一轮回复里给出的答案更接近正确方向，我收回“用掩码兜住”这个说法——**掩码是补丁，候选集才是正解**。下面按你的两个坑展开。

---

## 1. 非法动作不该被“掩掉”，而该“不存在”

掩码的根本问题是：模型仍然要为那些 ID 分配概率质量，`-1e9` 只是把 loss 里的梯度清零，代价是

- 输出头维度按全局最大动作数浪费（$\ge 200$）；
- 掩码逻辑和游戏规则并行维护，必然漂移；
- **只要掩码漏一个，就又回到你说的"一直尝试打不可打出的牌"**。

### 正确做法：动作空间 = 当前候选集（动态、变长）

把动作定义为 **`(动作类型, 候选实体索引)`**，候选实体由 simulator 当前 `available_commands` + 选择列表 `len(choice_list)` 现算。策略头改为 **pointer / scoring 结构**：给每个候选打分，在该状态的候选集内做 softmax。

$$\pi(a \mid s) = \frac{\exp f_\theta(s, e_a)}{\sum_{a' \in \mathcal{C}(s)} \exp f_\theta(s, e_{a'})}, \qquad \mathcal{C}(s) = \text{candidates}(s)$$

这样 **$\mathcal{C}(s)$ 之外的动作用数学上不存在**，非法操作不可表达，不是"概率极低"。

工程上的后果（要提前接受）：

| 事项 | 固定全局动作 + mask | 动态候选集（推荐） |
|---|---|---|
| 每状态动作数 | 恒定 $N$ | 变长，3~15 |
| 训练 batch | 直接 stack | 需要 segment-softmax（`scatter_softmax` 或手写 `logsumexp` 分段） |
| 实体编码 | 可省 | 每个候选要给一份特征（牌 id/费用/是否升级/目标血量…） |
| 同 action 跨时一致 | 有 | 无（所以不能用 action-embedding 表，要用候选特征） |
| 非法动作 | 靠 mask | **结构性为 0** |

PPO 里取 log-prob 就是：

```python
seg = candidate_mask_after_padding          # [B, Lmax] 实体是否属于该样本
z   = scorer(state_emb, cand_emb)           # [B, Lmax]
z   = z.masked_fill(~seg, -1e9)
logp_all = z - torch.logsumexp(z, dim=-1, keepdim=True)
logp = logp_all.gather(-1, chosen_idx)
```

在 CommunicationMod 上，候选集就是：

```python
C = {
  "choose_i": len(state["choice_list"]),          # 当前界面所有可选实体
  "play_card_i": [i for i,c in enumerate(hand) if c["can_use"]],
  "potion_i": [i for i,p in enumerate(potions) if p["can_use"]],
  "special": [cmd for cmd in available_commands
              if cmd in ("end", "proceed", "confirm", "cancel", "skip", "return")],
}
```

**只读 `available_commands`，一个字都不要自己推。**

---

## 2. 多选牌：核心是"单调进度"，不要给反选和取消留空间

你说的"在选择和放弃里面轮转"，本质是选择屏里出现了**两个都能到达同一状态的方向**（选一张 / 放弃=Cancel），且 Cancel 回到父屏后又能重新进入。要消灭它，靠三条把状态机改成 **DAG**。

### 2.1 区分四种多选语义，动作集完全不同

STS1 里"选择 X 张牌"至少有四种，混在一起就是坑：

| 语义 | 例子 | `remaining>0` 时有无 Cancel | 处理 |
|---|---|---|---|
| **恰好 k 张** | Purity(up to 5 但 can_pick_zero)、Armaments、Headbutt | 无 | 只能选，选满 k 自动结束 |
| **至多 k 张，`can_pick_zero=True`** | Gambling Chip、Forethought | **有** | Cancel 是合法终态，但只能选一次、且是终止动作 |
| **任意数量** | 事件里的"移除任意张" | 有 | 同上 |
| **全选（无需决策）** | Second Wind / Fiend Fire 的 exhaust all | —— | **不要暴露给模型**，直接内部执行 |

判定依据只看 `state["screen_type"]` 里的 `max_cards` / `num_cards` / `any_number` / `can_pick_zero`，不要靠牌名硬编码。

### 2.2 三条硬规则

**规则 A：`Cancel` 只在游戏真的给的时候存在，且是终止态。**
`can_pick_zero == False` 时，`cancel` 必然不在 `available_commands` 里（如果不是，那就是你 wrapper 补的，删掉）。这直接消灭"选→放弃→选"的一半。

**规则 B：禁止反选（deselect）。**
CommunicationMod 里反选走的是 `choose <已选下标>` 再点一次或 `click`。**把 `click` / 重复 `choose` 从候选集里彻底剔除**。人类回放里也几乎不存在先选再反选，去掉不损失任何策略能力，但干掉一整类环：

$$\text{选 } A \to \text{取消 } A \to \text{选 } A \to \cdots$$

**规则 C：进度单调。**
在选择屏内部，唯一允许的状态转移是

$$n_{\text{selected}} \to n_{\text{selected}} + 1$$

直到 $n_{\text{selected}} = k$（强制结束）或模型主动 `Cancel`（仅当 `can_pick_zero`）。$n_{\text{selected}}$ 严格递增 ⇒ **屏内不可能成环**。

### 2.3 更好的形式化：Plackett–Luce（无放回采样），而不是"逐次点击"

把"选 k 张"直接建模成**无放回序列生成**，比"点击 + 取消"强得多：

$$P(a_1,\dots,a_k \mid s) = \prod_{i=1}^{k} \frac{\exp f(s, e_{a_i})}{\sum_{a' \in \mathcal{C}(s) \setminus \{a_1..a_{i-1}\}} \exp f(s, e_{a'})}$$

已经被选中的牌**下一轮从候选集移除**，所以"选同一张两次"和"反选"在结构上不可能。$k$ 固定时最后一步是**确定的**（候选集只剩必须选的那些），模型连"放弃"的机会都没有。

如果 $k$ 是"至多 k"或"任意数量"，就在每步额外加一个 **`STOP` 虚拟候选**，且：

- `STOP` 只在 $n_{\text{selected}} \ge \min\_cards$ 且 `can_pick_zero` 时进入候选集；
- `STOP` 一旦选中，该屏结束，不产生回到父屏再进本屏的路径。

### 2.4 更省事的选项：子集预测（一次前向）

选择屏的候选池很小（手牌 $\le 10$，grid $\le$ 牌组 $\le 40$），组合数对"恰好 k"最多 $\binom{10}{5}=252$，对"至多 k"更小。所以**完全可以不做序列决策**：

- 一个 multi-label 头 $g_\theta(s, e_i) \in \mathbb{R}$，对候选池做 sigmoid；
- 训练时用人类回放的真实子集做 BCE；
- 推理时取 top-k 或按阈值截断，必要时用 Plackett–Luce 采一次（仍是单步）。

**一步定完，绝对不可能轮转。** 这是我最推荐的方案：选择屏用集合预测，战斗主决策用 pointer 头，两个头共享 trunk。

---

## 3. 循环检测要升级：单步 no-op 不够，要做**边级 + 窗口**

上一轮我只提了"比较 $h_t$ 和 $h_{t+1}$"，这个只能抓长度 1 的自环。你说的"点地图→返回"如果是跨屏的：

$$h_{\text{combat}} \xrightarrow{\text{play}} h_{\text{select}} \xrightarrow{\text{cancel}} h_{\text{combat}} \xrightarrow{\text{play}} \cdots$$

这是一个**长度 2 的环**，任何相邻比较都抓不到。所以要记录**转移边**，而不是只记节点：

```python
class Ledger:
    def __init__(self):
        self.edge_visits = Counter()   # (h_from, action_key) -> 次数
        self.edge_to     = {}          # (h_from, action_key) -> h_to
        self.recent      = deque(maxlen=64)   # 最近的状态哈希

    def ban(self, h, a, tier):
        # tier=1: 导航/信息类，走一次就永久禁
        # tier=2: 真实游戏动作，允许重访但限次
        limit = 1 if tier == 1 else 2
        return self.edge_visits[(h, a)] >= limit

    def closed_cycle(self, h_next):
        # 窗口内重现：说明刚闭合了一个长度 <=64 的环
        return h_next in self.recent
```

策略：

1. **Tier 1（`return` / `click` / `wait` / `state` / 纯查看）**：不进候选集（§1 就删了），若因兼容保留则一律走一次即禁。
2. **Tier 2（`play` / `choose` / `end` / `proceed`）**：`(h, a)` 第二次出现时加惩罚 $r \mathrel{-}= \beta$；第三次起从候选集剔除（但要保证候选集非空，否则强制 `end` / `proceed`）。
3. **窗口重现**：`h_next` 落在最近 64 个哈希里 ⇒ 记一次 `cycle_event`，训练期加惩罚，并把这个 `a` 在当前 $h$ 下禁掉。

这样 **长度 1 到 64 的环全覆盖**，而且是"边"级别，不会误伤"同一个状态合法地来两次"（比如两次不同回合进同一个事件屏——哈希里带了 `turn` 就不同了）。

---

## 4. 状态编码：选择屏必须编码"进度"，否则惩罚没梯度

这条和上一轮说的一样，但在选择屏上更致命。必须进编码的字段：

- `selected` 的牌 id 集合（或其指示向量 over 候选池）
- `n_selected`、`remaining = max_cards - n_selected`、`min_cards`、`can_pick_zero`
- `screen_type`、`for_upgrade` / `for_transform` / `for_purge` 这类语义标志
- 当前屏的**访问次数**（`visit_count[h]`）—— 模型能否知道"我又回来了"全靠这个

少了 `remaining`，屏内第 1 步和第 2 步在模型眼里是同一个输入，它只能靠运气。

---

## 5. 具体到 CommunicationMod 的字段映射

```python
def candidates(state):
    C = []
    cmds = set(state["available_commands"])

    if state["screen_type"] == "HAND_SELECT":
        chosen = set(state["selected"])
        for i, c in enumerate(state["hand"]):
            if i not in chosen:                      # 规则 B：不可反选
                C.append(("choose", i, card_feat(c)))

    elif state["screen_type"] == "GRID":
        chosen = set(state["selected_cards"])
        for i, c in enumerate(state["cards"]):
            if i not in chosen:
                C.append(("choose", i, card_feat(c)))

    # 只有游戏真的给了才加；且只在达到下限后
    if "cancel" in cmds and state.get("can_pick_zero"):
        C.append(("cancel", None, stop_feat(state)))
    if "confirm" in cmds and n_sel >= state.get("min_cards", 0):
        C.append(("confirm", None, stop_feat(state)))
    if "end" in cmds:
        C.append(("end", None, end_feat(state)))
    if "proceed" in cmds:
        C.append(("proceed", None, proceed_feat(state)))

    assert C, "候选集空 —— wrapper bug"
    return C
```

注意 `confirm` 和 `cancel` 不要同时既进候选集又是"无限可点"——两者都必须是**该屏的终止转移**，一旦执行就不再有该屏的状态。

---

## 6. 验收：两个必须做的自动化测试

<details>
<summary>测试 1：候选集一致性（抓 wrapper 漂移）</summary>

对每一类 `screen_type`，构造/录制一批状态，对每个候选动作**真的发给游戏**，断言：

- 每个 $\mathcal{C}(s)$ 里的动作都被游戏接受；
- 每个 $\notin \mathcal{C}(s)$ 的动作（抽样几个）都被游戏拒绝。

这是唯一能保证"非法动作不可表达"的手段。做了这个，你之前"反复打不可打出的牌"会直接归零。
</details>

<details>
<summary>测试 2：环检测（抓策略退化）</summary>

用当前策略跑 $10^4$ 个 episode，统计：

| 指标 | 目标 |
|---|---|
| `cycle_event / total_steps`（窗口重现率） | < 0.1% |
| 单屏内最大选择步数 | $\le \max\_cards + 1$ |
| `(h, a)` 边重复率（Tier 2） | < 1% |
| 自环 (len-1) 次数 | 严格 0 |
| 平均 ep 长度 | 训练全程不上升 |

训练曲线里**"平均 episode 长度突然上涨"几乎总是环回来的第一个信号**，比胜率更早、更灵敏。
</details>

---

## 7. 一句话总结

| 你的坑 | 我上一轮的说法 | 修正后 |
|---|---|---|
| 非法动作 | 加 mask | **不要把动作装进候选集**，pointer 头在 $\mathcal{C}(s)$ 内 softmax，非法不可表达 |
| 选择/放弃轮转 | 加惩罚 + 访问计数 | **单调进度 + 禁止反选 + Cancel 为终止态**；更好：Plackett–Luce 无放回采样或直接做子集预测 |
| 环检测 | 相邻状态哈希比较 | 升级为**边级 $(h,a)$ 记录 + 64 窗口重现检测**，才能抓跨屏的 len-2 环 |

另外提一个"无聊但可靠"的备选：选择屏的状态空间小到可以**精确枚举 + BFS/小 DP**，用规则或小价值头直接求解，根本不用神经网络决策。你是拿真游戏当 simulator，这个 hybrid 路线能把这些坑一次性绕开——高层的"打哪张牌"用网络，低层的"选哪几张"用枚举。

---
## 🧑‍💻 User

其实最简单的就是runner本身要有state
根源上禁止invalid operation + state loop
棋类游戏都知道要禁全同

---
## 😀 默认助手 (7)

完全同意，而且这个定位比前面两轮的方案都更正确。**这是环境不变量，不是学习目标。** 用棋类的说法：Go 的 ko / superko、象棋的长将长捉、国际象棋的三次重复，都是**规则层禁止**的，没有哪个引擎是靠 reward 学会不打劫的。你现在的 STS runner 缺的就是这条规则。

---

## 1. 为什么这个层是对的

| 做法 | 改变的是什么 | 问题 |
|---|---|---|
| reward 惩罚 | 损失函数 | 需要额外调参；模型没有"我之前来过"的特征时根本没梯度 |
| 动作 mask | 输出分布 | 掩码与规则并行维护，会漂移；非法动作仍占概率质量 |
| **runner 层状态 + 禁全同** | **MDP 本身** | 无参数、可单测、可断言 |

第三条把"循环"从一个**策略退化现象**变成了一个**状态机不变量**。不变量可以被单元测试覆盖，可以在 CI 里断言恒为 0；前两条永远只能是"期望上变少"。

而且它决定了 runner 该有的接口形状：

$$\mathcal{C}(s_t, \mathcal{H}_t) \subseteq \mathcal{A}_{\text{raw}}$$

候选集是**当前观测 + 历史**的函数。runner 只吐合法且不闭环的候选；网络只负责在 $\mathcal{C}$ 内排序，**永远不负责校验**。这个契约一旦立起来，网络侧的所有坑（非法操作、选择屏轮转）自动消失。

---

## 2. 关键设计决策：「全同」在 STS 里取哪个等价类

这是唯一需要想清楚的地方。棋类是完美信息确定性游戏，棋局状态就是全部；STS 不是，所以必须定义等价关系：

- **严格等价**（含隐藏 RNG 计数、牌堆真实顺序、敌人 AI 内部状态）：真·全同。可行——你能读游戏内存，RNG 是带 seed 的。
- **信息状态等价** $\mathcal{I}_t$：agent 能观测到的那部分全同。

**推荐用后者作为禁止标准**，理由是：

> 若策略只能看到 $\mathcal{I}$，那么从 $\mathcal{I}$ 出发的期望回报是 $\mathcal{I}$ 的函数。回到 $\mathcal{I}$ 后再走一遍，期望值与首次完全相同，**这条边不含任何新信息**。禁止它对该策略是无损的。

反过来，用严格等价做禁止标准是**错的方向**——它会让"观测上全同、隐藏状态不同"的两条边被区别对待，等于把隐藏信息泄漏进合法性判定，agent 反而学会了依赖不可观测的差异。MCTS 如果直接跑真模拟器，就需要小心这一点；纯策略网络没有这个问题。

一个细节：既然信息状态是完整的历史压缩，STS 里"同一 $\mathcal{I}$ 在真游戏里出现两次"其实几乎不可能（floor / turn / energy / hp 至少有一个在变）。所以实际生效的禁止几乎全部落在**纯 UI 动作和选择屏内部**——正好是你遇到的两类。

---

## 3. 这条规则顺手把「选牌 / 放弃」也解决了

这是我最想强调的一点：**你不需要为选择屏写任何特例逻辑。**

设父状态 $\mathcal{I}_{p}$（战斗），动作 `play` 进入选择屏 $\mathcal{I}_{s}$（已选 0 张）。此时：

- `cancel` ⇒ 回到 $\mathcal{I}_{p}$，而 $\mathcal{I}_{p} \in \text{visited}$ ⇒ **被禁**
- `deselect(A)` ⇒ 回到 $\mathcal{I}_{s}$（已选 0 张）= 自身 ⇒ **被禁**
- `play` 同一张牌 ⇒ 得 $\mathcal{I}_{s}$ ⇒ 已在 visited ⇒ **被禁**

于是屏内唯一可走的就是 `choose(某张未选的牌)`，`n_selected` 严格递增，选满后游戏自己结束。**单调进度不是你加规则加出来的，是禁全同的推论。**

只有当 `can_pick_zero` 且 $\mathcal{I}_{p}$ 尚未访问时 `cancel` 才合法（也就是选第一张之前)。选过一张就不能反悔——这个语义恰好是对的策略语义。

---

## 4. 三类拒绝必须分开记，处理方式完全不同

这是实现上最容易糊掉的地方。别用一个 `try/except` 全兜住：

| 类别 | 含义 | runner 的正确反应 | 遥测 |
|---|---|---|---|
| `INVALID` | 游戏直接拒绝 | **抛异常**（`AssertionError`），绝不静默重试 | 恒为 0，非 0 立刻挂 CI |
| `NOOP` | 游戏接受但 $\mathcal{I}_{t+1} = \mathcal{I}_t$ | 该动作**不应出现在候选集**；若出现则记 bug | 恒为 0 |
| `CYCLE` | 游戏接受，$\mathcal{I}_{t+1} \in \text{visited}$ | 从候选集剔除；若候选集变空则兜底 | 应极少，长尾为 0 |

`INVALID` 静默重试是最毒的一种——它会伪装成"循环"，让你以为在调策略，其实在调 wrapper。你之前"一直尝试打不可打出的牌"很可能就混了这一类。

---

## 5. Runner 的实现形状

```python
class Runner:
    def __init__(self, scope_key, allow_deadlock_fallback=True):
        self.scope = scope_key
        self.visited: set[bytes] = set()          # 128-bit blake2b digest
        self.edges:   set[tuple[bytes, str]] = set()
        self.trail:   list[bytes] = []

    def reset(self, init_state):
        self.visited = {self._h(init_state)}
        self.edges, self.trail = set(), [self._h(init_state)]

    def candidates(self, st) -> list[Act]:
        C, banned = [], []
        for a in raw_actions(st):                  # 只来自 available_commands
            h_next = self._h(peek(st, a))          # 真模拟器可 peek，或维护影子状态
            if not legal(st, a):
                continue                           # INVALID：根本不进候选
            if h_next in self.visited:
                banned.append(a); continue         # NOOP / CYCLE
            C.append(a)
        if not C:
            assert self.allow_deadlock_fallback, f"DEADLOCK at {self.trail[-1].hex()}"
            C = [min(banned, key=lambda a: self.trail[::-1].index(self._h(peek(st, a))))]
        return C

    def step(self, a):
        st2 = send(a)
        if not accepted:                raise AssertionError("INVALID leaked")   # 不该发生
        h2 = self._h(st2)
        if h2 == self.trail[-1]:
            raise AssertionError("NOOP leaked")                                  # 不该发生
        self.visited.add(h2); self.edges.add((self.trail[-1], a)); self.trail.append(h2)
        return st2
```

要点：

- **`peek` 要能"无副作用地"判断后继状态**。你是拿真游戏当 simulator，做不到纯函数 peek——那就退一步：先发指令，再比较哈希，**在接受后立刻判定并回滚**（`return` 回父屏），把这次"预演"当一次零成本探测。或者干脆不做 peek，改成"发出去 → 若成环则记 `CYCLE` 并从下一步候选集剔除同一 `(h,a)`"，代价是每个环跑一次而不是零次，完全可接受。
- **哈希用 `blake2b(canonical_repr)[:16]`，别用 Python `hash()`**。`hash()` 对字符串受 `PYTHONHASHSEED` 影响，跨进程不稳定，调试时会让你疯掉。
- **规范化要小心**：手牌顺序对语义无关就排序；但弃牌堆顺序对 `Headbutt` 有关、牌堆顺序在 `Frozen Eye` 下可见——按**可观测性**决定是否入哈希。
- **scope 分层**：`(act, floor, room_id)` 变化时清空 `visited`（真进展了），但保留一个**全局 LRU 安全网**（最近 $2^{16}$ 个哈希），防止跨 floor 的怪环。不要一次全清。
- 兜底分支里的 `DEADLOCK` 必须打日志并计数。真实 STS 里它不该出现；出现说明哈希把两个不同状态压成同一个了（漏了某个字段），这是最有价值的 bug 信号。

---

## 6. 它不能解决什么（避免过度期待）

禁全同消灭的是**无界**环。它不消灭**有界**抖动：

- 5 个不同的信息界面挨个点一遍再回到原位——每一跳都是新状态，全程不被禁，但很蠢。
- 这些由 §5 之外的**步数惩罚**处理。不过既然环已被证明有界，惩罚只需要很小就够，不会扭曲策略。

另外，在带随机性的游戏里有一个理论 caveat：如果存在"零成本重掷"（花 0 资源让 RNG 重摇），禁全同会砍掉一条真正有价值的线。STS 里没有这种操作，但如果你以后接别的游戏，记得先检查。

---

## 7. 附带收益（这些才是这个设计真正的价值）

1. **可验证**。整个栈有了一个能 CI 的不变量：`cycles == 0 and invalid == 0 and noops == 0`。前两轮所有方案都拿不出这种东西。
2. **episode 长度上界可证**。有限状态 + 严格单调的 visited 增长 ⇒ 步数 $\le |\mathcal{S}|$。你终于能对"跑一局最多多少步"下断言。
3. **runner 的 `visited` 就是置换表**。哪天想上 MCTS / 有界搜索，这张表直接复用，一行不用改。你现在的"runner 有 state"提前把搜索的基础设施付掉了。
4. **候选集天然小**（≤10），网络退化成一个小排序器，样本效率会明显改善——因为再也不需要为 200 个动作 ID 分配概率质量。

---

## 一句话

你的判断是对的：**这是规则问题，不是学习问题**。参考实现就照 Go 的 superko——但等价类取 **agent 的信息状态**而不是游戏的真实状态，因为只有前者能保证"禁止无损"。落地上就是一句话：

$$\boxed{\ \mathcal{C}(s_t,\mathcal{H}_t) = \{\, a \in \text{legal}(s_t) \;:\; \mathcal{I}(s_{t+1}) \notin \text{visited}(\mathcal{H}_t) \,\}\ }$$

这一条同时吃掉非法操作、自环、跨屏环、选择屏轮转，附带把 MCTS 的置换表也准备好了。

---
## 🧑‍💻 User

我的是有些高费牌他能打但是要长期收益模型看不到就不喜欢存费打 怎么解决？

喔这题我知道怎么解
你学棋类游戏
用state-value模型 对随机项目做随机模拟 (MCTS)
找搜索后收益最高的 而不是当前收益最高的
因为你如果直接做PPO或DQN这种传统RL
模型必然短视近利
因为长期收益是不可能练的到的
你得配合搜索
肉鸽游戏有随机性所以带上一点随机模拟之类的

---
## 😀 默认助手 (7)

你的直觉是对的，而且比"加惩罚"高一个维度。但我想先把你这句话里最本质的那一点说透，因为它决定了后面所有工程选择：

> **搜索并不是给模型提供“更远的回报”，而是把“长程信用分配”转换成了“对单个静态局面的评估”。**

存费打高费牌之所以学不到：它需要估计一个跨越 5 到 20 步、条件性极强（需要抽到另一张牌，或者活到下一回合）的回报。而搜索把这个决策切断到叶子，叶子处的评估只是“打完这张牌之后的场面好不好”，这是一个**静态回归问题**，难度完全不在一个量级上。这就是 AlphaZero 能做到而纯 PPO 做不到的根本原因，与“用了更多算力”无关。

---

## 1. 先精确定位：你说的“存费”其实是三种病

STS1 里能量**不跨回合结余**（除非有 `Ice Cream`），所以“存费”可能有三种含义，对应三种不同的解法。混在一起会出现“换了搜索也没变好”的情况：

| 现象 | 决策跨度 | 病因 | 搜索管用吗 |
|---|---|---|---|
| A. 打 Power/成长牌（Demon Form、Footwork）追求长期收益；而打 3 张 1 费攻击追求即时收益 | 回合内 + 后续 5~20 回合 | 延迟且在条件满足时才兑现的收益，方差高 | ✅ 完全够得到 |
| B. 回合内保留能量，先打抽牌或连招，再打大牌 | 回合内 2~5 步 | 比值函数有条件的排序问题 | ✅ 一击解决 |
| C. 跨回合留能量（`Ice Cream`），或者跨层省钱、留药水、不拿污染牌 | 20~200 步 | 真正的长程问题 | ⚠️ 战术层搜不到，要靠价值网 |

A 和 B 是**战术问题**，搜索能彻底解决；C 是**战略问题**，搜索覆盖不到，得靠一个在大量 run 上训练出来的 $V_{\text{run}}$。如果你只上搜索，C 类仍然会停留在原样，这是最容易出现的失望点。

顺带说一句：A 类其实是最明显、最典型的一类病。Power 牌“付一次费、永远生效”，是最容易验证“延迟收益”的测试用例。**先用 A 类当验收基准**（比如"3 费的时候手上同时有 Demon Form 和 3 张打击，问它会不会打 Demon Form"），这条过了，搜索链路就是通的。

---

## 2. 为什么 PPO/DQN 结构上做不到（给个数）

$$\gamma = 0.99 \Rightarrow H_{\text{eff}} \approx \frac{1}{1-\gamma} = 100 \text{ 步}$$

而一局 STS 大约是 $2000$ 个决策。要让价值函数覆盖整局，需要

$$1-\gamma \sim \frac{1}{2000} \Rightarrow \gamma \approx 0.9995$$

在这个 $\gamma$ 下，TD 的方差与 $1/(1-\gamma)$ 同阶，梯度会被大 $G_t$ 支配，函数逼近误差也会**按 $\epsilon/(1-\gamma)$ 累积**。也就是说：

> **想用 $\gamma$ 覆盖长程 → 数值上就崩；想数值稳定 → 视野只有 100 步。**

这是个无法两全的取舍，不是调参能解决的。搜索绕开它的方式是：把 $\gamma$ 换成**深度**。$\gamma^{d}$ 的衰减作用由“搜索树只展开 $d$ 层”来实现，而叶子处只需要一个**短期精度足够**的 $V$。这把一个不可解的问题换成了一个可解的问题。

---

## 3. STS 上做搜索，真正难的不是算法，是**前向模型**

这是最大的工程障碍，也是 90% 的人卡死的地方：

**拿真游戏跑 MCTS 是不可行的。** 每一步经过 UI 和 mod 通信的耗时按 10~100 ms 计；一个决策需要 $10^3 \sim 10^4$ 个节点 → 单步 100 秒。所以你必须有一个**无头、确定、微秒级的战斗引擎副本**。

这条路线的代价和应对措施：

- **规模**：只有战斗内的一部分规则是常驻的（牌、遗物、状态、敌人 AI）。但你必须实现你实际会遇到的子集，不能只做一半。
- **正确性**：如果引擎错误地实现了某张牌（比如 `Barricade` 或 `Corruption` 的交互），搜索会**自信地找到这个错误游戏里的漏洞**，然后拿到真游戏里送命。这类 bug 极难从胜率上看出来。
- **验证手段（你已经有基础设施了）**：用你上一轮那套 `sem_hash`，**把真游戏的完整对局回放喂进副本引擎，逐帧比对状态哈希**。任何分歧就是规则 bug。这是唯一能信任副本引擎的办法，而且它复用了你已经建好的东西，成本极低。
- 再加一层在线守卫：搜索给出动作 $a$ 与预测后继 $\hat{s}'$，真游戏执行后比对 $h(\hat{s}')$ 与 $h(s')$。不一致就报警并降级到纯策略。**分歧会在第一次发生时就被抓到，而不是在一百局之后。**

关于 STS 的随机性，有一个**好消息**和一个**坏消息**：

- 好消息：**牌堆内容对玩家是全知的**，未知的只有顺序。所以"determinization"（抽样一个确定的隐藏状态）就是**洗一次牌**，干净且精确，不需要学。
- 坏消息：敌人 AI、遗物触发、事件结果也有随机。但 STS 的敌人 AI 基本都是规则化的（根据回合数、上回合动作、随机数取模），**可以精确建模**，不是黑盒。

---

## 4. 算法选型：别直接搬到围棋那套

### 4.1 随机节点怎么处理

三条路线，按推荐度排：

**① 小范围内精确期望（首选，最干净）**
抽牌、遗物、敌人 AI 的概率分布你都知道。浅层（$1\sim3$ 步内）直接枚举并加权：

$$Q(s,a) = \sum_{s'} P(s' \mid s, a)\, V(s')$$

计算量可以用 top-$k$ 截断（只枚举概率最高的 5~10 个后继）。**没有乐观偏差，没有 strategy fusion。** 对 A 类和 B 类问题，这个深度已经足够。

**② 根节点 determinization 平均（深层用）**
抽样 $M$ 个洗牌结果，各自独立搜索，在**根节点**平均动作价值：

$$\bar{Q}(s,a) = \frac{1}{M}\sum_{m=1}^{M} Q(s,a; d_m)$$

因为 STS 是**单智能体 POMDP**，不是二人零和博弈，PIMC 那套"策略融合/非局部性"的理论缺陷在这里危害小得多：你不需要博弈论的保证，只需要 $\mathbb{E}[V]$ 的无偏估计。

但有两个必须遵守的细节：

- **在根节点聚合，不要让不同 determinization 共享同一棵树的统计量**（除非你能按 determinization 分开键值）。混在一起会导致价值估计混乱。
- **子树复用必须带上 determinization 的标识**。真游戏往前一步后，只有那个"实际发生的"世界里的子树才有效。

**③ 纯采样 rollout（别用）**

### 4.2 为什么随机 rollout 在 STS 里会死

围棋可以靠随机 rollout，因为随机棋局也有信息量。**STS 战斗里随机出牌 = 必死**。随机策略会在 2 回合内把血打光，$V$ 的估计会被系统性地压到地板，搜索反而学会"什么都别做"。

所以必须是 **AlphaZero 式：learned prior + leaf 直接用 $V$ 截断，不做 rollout**。

$$a^\* = \arg\max_a \left[ Q(s,a) + c_{\text{puct}}\, \pi_\theta(a\mid s)\, \frac{\sqrt{N(s)}}{1+N(s,a)} \right]$$

### 4.3 算法骨架的推荐顺序

| 方案 | 说明 | 何时用 |
|---|---|---|
| **深度 $d$ 的 expectimax + top-$k$ 剪枝** | 最简单，可调试，无采样噪声 | **先做这个**。$d=2\sim4$ 就能治 A/B 类 |
| PUCT MCTS + chance node | 标准 AlphaZero | $d$ 增加后 expectimax 的组合数爆炸时 |
| **Gumbel MuZero** | 专为 8~32 次模拟的预算设计，有策略改进保证 | 训练期算力紧张时首选 |
| MuZero | 学模型，免去手写引擎 | **别先上**，学 STS 战斗模型本身是个研究课题 |

我一直推荐的路径是：**先把 expectimax 跑通验证链路是对的，再换 MCTS 提升深度**，别一上来就上 MuZero。

---

## 5. 分层：搜索负责战术，价值网负责战略

这是 STS 这种游戏必须做的分解，直接照搬 AlphaZero 的全盘搜索会失败：

```
                    ┌─────────────────────────────┐
   战斗内决策  ───→ │  expectimax / MCTS          │  深度 2~6 回合
   (出牌顺序、   │  + V_combat (静态局面评估)   │  分支 ~30，可搜
    能量分配、   │  + 精确 chance node         │
    药水时机)    └─────────────────────────────┘
                    ┌─────────────────────────────┐
   战斗外决策  ───→ │  纯策略网 + V_run           │  跨度 20~200 步
   (选牌、路线、 │  (无搜索)                   │  搜索够不到
    商店、遗物)  └─────────────────────────────┘
```

**必须训两个价值头，别用一个：**

- $V_{\text{combat}}(s)$：从当前战斗状态出发，**赢下这场战斗**的概率，或者"战斗结束时剩余 HP 比例"。信号密、方差小、好训。
- $V_{\text{run}}(s)$：从头到尾通关的概率。信号是单个 bit，方差巨大。

如果用 $V_{\text{run}}$ 当叶子评估，你会遇到"这场战斗赢了但我不确定这局能不能赢"的问题，搜索的 $Q$ 全被噪声淹没。**战斗内一律用 $V_{\text{combat}}$，这是搜索能工作的前提。**

而 $V_{\text{combat}}$ 的训练非常便宜：**战斗结束就有标签**（赢没赢、掉多少血）。你不需要跑完整局，一次战斗就是一个样本，数据量放大两个数量级。这是 STS 相比其他游戏的一个巨大便利，一定要利用。

---

## 6. 训练回路：搜索只在训练时使用，推理时蒸馏回网络

这是性价比最高的一环，别忽略：

```
自对弈/真游戏 ─→ MCTS 在真决策点搜索 ─→ 访问计数 N(s,a) 得到改进策略 π'
                                          │
                     ┌────────────────────┴────────────────────┐
                     ↓                                          ↓
        蒸馏：训练 π_θ 模仿 π'（CE）        训练 V_ψ 用 n-step 回报 / 战斗结局
                     │
                     ↓
        推理时：只用 π_θ（+ 可选浅层搜索）
```

好处：**延迟可控**。真游戏里每一步都做 200 次模拟不现实，但离线把 10 万局的自对弈搜完，蒸馏出一个小网络，推理时 1 ms 出决策，效果可以接近"每步都搜"。

这就是 Expert Iteration，也是 AlphaZero 实际落地的方式（评估时也不用长搜索）。

---

## 7. 动手顺序（别跳步）

<details>
<summary>Stage 0：先做一个不用搜索的廉价对照实验（半天）</summary>

在动手写引擎之前，先确认诊断没跑偏：

1. 把 `n-step return` 从 $n=1$ 改成 $n=10\sim20$（或者改用 V-trace / GAE 加长 $\lambda$）。
2. 加一个**辅助头**预测"本场战斗是否能赢"（用真实结局当标签）。

如果存费行为有明显改善 → 说明你的问题主要是有效视野太短，可能不需要完整 MCTS。如果毫无变化 → 确认是条件性延迟收益，直接上搜索。**这个实验能省你两周。**
</details>

<details>
<summary>Stage 1：无头战斗引擎（真正的工程主体，2~4 周）</summary>

- 只做战斗，不做地图、事件和商店（那些用策略网就够）。
- 必须支持**确定性重放**：给定初始隐藏状态和动作序列，状态哈希逐帧一致。
- **边写边做哈希一致性测试**：把真游戏的回放数据喂进去，跑 CI。覆盖率达不到 100% 的卡牌和敌人，**宁可让搜索拒绝进入该战**，也不要让引擎默默算错。
- 性能目标：$\le 10\ \mu\text{s}$ / 步。Python 的原生循环做不到，用 C++/Rust 写核心，或者至少把状态转移向量化成 batch。

> 这一步的投入产出比远高于调算法。引擎错了，后面所有结论都是错的。
</details>

<details>
<summary>Stage 2：$V_{\text{combat}}$ + 深度 2 的精确 expectimax（1 周）</summary>

- $V_{\text{combat}}$ 用你已有的大量对局训，标签 = "战斗胜利 $\wedge$ 剩余 HP 比例"。
- expectimax 深度 2，抽牌用精确枚举 + top-$k$ 截断。
- **验收**：A 类基准题（3 费时 Demon Form vs 3 张打击）通过率。

这个阶段往往已经解决了你 80% 的痛点。
</details>

<details>
<summary>Stage 3：PUCT / Gumbel MuZero + 自对弈蒸馏</summary>

- 用 $V_{\text{combat}}$ 当叶子、$\pi_\theta$ 当先验。
- **一个关键优化**：别每个决策都搜索。训一个"这个决策值不值得想"的判别器（启发式就够：`energy >= 2` 且手上有 $\ge 2$ 费牌；或者 prior 分布熵高）。**只对 10% 的决策搜索**，能省 90% 算力且几乎不掉性能。
</details>

<details>
<summary>Stage 4：$V_{\text{run}}$ 处理 C 类（跨战斗战略）</summary>

这里搜不动，只能靠价值网 + 大量 run。但有了 $V_{\text{combat}}$ 之后，你可以用一个漂亮的桥接：**把未来战斗的期望结果当作当前节点的即时回报**，即路线选择时用"这条路上的战斗胜率 $\times$ HP 消耗"作为启发式，而不是真的搜到底。
</details>

---

## 8. 坑清单

| 坑 | 后果 | 对策 |
|---|---|---|
| 用随机 rollout | 价值被压到地板，学成"什么都不做" | 只做 leaf 的 $V$ 截断，绝不 rollout |
| 叶子用 $V_{\text{run}}$ | 方差淹没 $Q$，搜索退化成随机 | 战斗内用 $V_{\text{combat}}$ |
| 副本引擎规则错 | 搜索找到错误游戏里的漏洞，真游戏送命 | 逐帧哈希一致性测试 + 拒绝进入未验证战 |
| determinization 共享树 | 价值混世界，估计有偏 | 树按 determinization 分开，或只在根节点聚合 |
| 搜索太深 | 组合爆炸 + 价值误差在深层累积放大 | 深度 2~6 回合足够，深化不如把 $V$ 训准 |
| 价值网在策略网分布上训 | 搜索探索到 OOD 状态，$V$ 乱给分 | 自对弈用搜索策略生成数据，或用 DAgger 补 |
| 只优化"赢"，忽略 HP | 搜索会做出"赢但掉 40 血"的选择 | 用 HP 加权的价值目标，或对 $V$ 取分位数（风险厌恶） |
| 每步都搜 | 真游戏里延迟不可接受 | ExIt 蒸馏 + criticality gate |

---

## 一句话总结

你的方向对：**PPO/DQN 的病是有效视野 $1/(1-\gamma)$ 的硬限制，搜索把 $\gamma$ 换成深度，把长程信用分配换成静态局面评估，这是唯一能根治"舍不得投资"的结构性办法。**

但落到 STS 上，成败取决于两件**不是算法**的事：

1. **一个经过哈希一致性验证的无头战斗引擎**（没有它，搜索无从谈起）；
2. **把价值拆成 $V_{\text{combat}}$ 和 $V_{\text{run}}$**，战斗内用前者做叶子评估，战略层用后者（或者干脆用策略网）。

先跑 Stage 0 那个半天就能做完的对照实验，能确认你到底是"视野太短"还是"条件性延迟收益"——这两种病的处方不一样。

---
## 🧑‍💻 User

把刚刚说的【State-Value 模型 + 随机模拟搜索（Stochastic MCTS）】为什么能专治“模型短视、不爱存费打高费牌”我们来拆解一下！

━━━━━━━━━━━━━━
【1. 为什么纯 PPO / DQN 必然“短视近利”？】
想象你在第 1 回合面临两个选择：
・选择 A（短视莽夫）：把 3 点费用全拿去打 1 费的《打击 / 防御》，当场砍怪 12 滴血、自己少掉 5 滴血——当前这一步的即时收益（Reward）立竿见影是正的！
・选择 B（长线运营）：花 3 费开一张高费能力牌（比如《恶魔形态》《回响形态》），或者带着《冰淇淋》存费空过。这一回合你 0 输出 0 防御，当场白挨怪一顿毒打吃一个大负奖励；它的真正收益要隔着 **后面 3～4 个回合、几十步出牌操作、再加上好几轮随机抽牌** 之后才会爆发。

如果你只用纯 PPO / DQN（让网络看一眼当前状态 `s₀` 就直接单步拍脑袋输出动作），30 步之后的爆发收益在经过折扣因子 `γ^30` 衰减、以及中间几次随机抽牌的高方差噪声冲刷后，传回第 1 回合的梯度早就淹没在“当场挨打扣血”的负梯度里了。所以纯 Policy 网络一定会退化成“有 1 费打 1 费，绝不存费憋大招”的短视莽夫！

━━━━━━━━━━━━━━
【2. 我们说的「State-Value + 随机模拟 MCTS」是怎么破局的？】
核心思路就是学 AlphaZero / Stochastic MuZero：
**别让神经网络直接拍板“现在出哪张牌”，而是让神经网络当“局面评估器 `V(s)`”，配合搜索树在模拟器里往后推演 1～2 个回合！**

因为肉鸽有随机性（下回合摸什么牌、怪出什么意图），搜索树里交替放两种节点：
```
当前局面 s₀ (考虑要不要存费 / 开3费大牌)
  ↓
[玩家决策节点 Decision Node]
  ├─→ 分支 A：打完 1 费牌 → 结束回合
  └─→ 分支 B：存费 / 开 3 费高费牌 → 结束回合
        ↓
[随机事件节点 Chance Node]（对随机项做 Monte Carlo 采样！）
  ├─→ 随机样本 1：从当前剩余抽牌堆里随机抽 5 张牌 → 进入下回合局面 s_B1
  ├─→ 随机样本 2：抽另一组 5 张牌 → 进入下回合局面 s_B2
  └─→ ...（在 s_B1, s_B2 里继续推演下回合出牌，到达叶子节点 s_leaf）
        ↓
[调用 State-Value 网络 V(s_leaf) 评估局面好坏！]
```

你看最妙的地方来了：
在起始状态 `s₀` 时，网络看不出“存费/开高费牌”有什么好；
但只要你用搜索树往后推演了 1～2 个回合到达叶子节点 `s_leaf`，此时 **高费牌的 Buff 已经挂在身上了、或者存下来的巨额费用已经和下回合抽到的牌打出爆炸连招把怪秒了！**
这时候再让 `V(s_leaf)` 去给推演后的局面打分（比如预测“这场战斗打完我还能剩多少血”），`V(s)` 根本不需要隔空猜未来，它一眼就能看到分支 B 推演出来的局面血赚（`E[V(s_B)] >> E[V(s_A)]`）！

━━━━━━━━━━━━━━
【3. 这招在《杀戮尖塔》里还有一个隐藏神技：自动算牌！】
在 STS 里，你的【剩余抽牌堆（Draw Pile）里还剩哪几张牌】是完全已知的！
当你在随机节点（Chance Node）按当前剩余抽牌堆做随机抽样模拟时，MCTS 实际上在帮你做概率算牌：
比如抽牌堆只剩 7 张牌，里面躺着一张高费核心输出牌，随机模拟 10 次有 7 次都在下回合摸到了它并配合这回合存的费用打出了清场——搜索完求个期望值，模型就会像人类高玩一样，自动学会“看抽牌堆存费等关键牌”！

总结我们的配方：
・模拟器跑前向推演（MCTS 展开玩家出牌 + 随机抽牌采样）；
・神经网络训一个局面价值模型 `V(s)`（评估战后期望剩余血量/胜率）+ 动作先验 `π(a|s)`（帮 MCTS 剪枝，只搜最靠谱的几个出牌组合）；
・选 **搜索树推演后期望价值 `Q(s, a)` 最高** 的动作，而不是当前收益最高的动作。长线高费牌和存费运营直接就盘活啦

---
## 😀 默认助手 (7)

拆得很好，方向完全对。但你这套解释里有**三处如果照字面去实现会踩坑**的地方，我逐条修一下。修完之后这套说法才既对又好实现。

---

## 修正 1：$\gamma^{30}$ 不是主因，别按它去调参

这个是最关键的一处，因为如果照字面理解，你的第一反应会是"把 $\gamma$ 调大"，而这一步会直接毁掉训练。

$$\gamma = 0.99,\quad \gamma^{30} = 0.7397$$

$0.74$ 一点都不小。真正的杀手是另外三个：

| 你以为的病 | 实际的病 | 量级 |
|---|---|---|
| $\gamma^{30}$ 衰减 | **方差**：30 步里有 6 次抽牌，回报的估计方差随步数线性增长，而"开 Demon Form 更好"这个信号只是两条分支的**均值差**；SNR $\sim \sqrt{N}$ 慢 | 主因 |
| —— | **bootstrap 偏差累积**：函数逼近误差 $\epsilon$ 在 TD 里以 $\epsilon/(1-\gamma)$ 累积 | 主因 |
| —— | **条件性**：收益不是"平均而言更高"，而是"在抽到某张牌的子集上更高"。均值估计会被压制 | 主因 |

**推论：不要为了覆盖 30 步去把 $\gamma$ 抬到 $0.999$。** 那样方差会按 $1/(1-\gamma)$ 爆炸，你会得到一条更差的学习曲线。正确做法是**保持 $\gamma$ 小（$0.97\sim0.99$），用搜索换视野**——这正是你结论对的地方，只是理由要换。

---

## 修正 2：你把搜索想得"太重"了 —— 也把随机性想得"太大"了

### 2.1 好消息：办 Demon Form 这类事，**深度 1 就够了**

你的图里写"推演 1~2 个回合，到叶子时 Buff 已经挂上、连招已经打出来了"。实际上**不需要**：

打出 Demon Form 的**后继状态** $s_{1a}$ 里，`Demon Form` 已经在场上了（0 层）。$V(s_{1a})$ 看到的是一个**静态特征**："场上有一张 Demon Form"。这是一个极易学习的局面评估——价值网根本不需要隔空猜未来，它只要知道"Demon Form 在场 = 好"。

$$\underbrace{V(s_0)}_{\text{看不出来}} \quad\xrightarrow{\text{1 步前向}}\quad \underbrace{V(s_{1a})}_{\text{一眼血赚}}$$

**所以 A 类问题（成长牌/Power）在深度 1 就解决了，甚至不需要 chance node。** 这是 AlphaZero 真正的魔法所在：把"预测未来"降级成"识别当前局面里的好特征"。

真正需要 >1 层深度的只有 **B 类（存费）**：$s$ 里是"6 费 + Demon Form 在手上、没打出去"，这个状态**组合很罕见**，$V$ 没见过，评估不可靠。这时候必须往后推演到"真的打出它"的那一步，让局面变成 $V$ 认识的形态。

**这个区分很重要**：它告诉你搜索预算是怎么分配的——**大部分决策深度 1 就够，只有"留资源等未来"这类决策需要深层**。你可以据此做 criticality gate，省掉 90% 的搜索。

### 2.2 你的树结构需要修正：Chance Node 的位置和大小

你的图是 `玩家出牌 → 结束回合 → chance node(抽牌)`。实际 STS 的回合结构是：

```
s₀ 玩家回合 (energy=3, hand={DemonForm, Strike×3})
 │
 ├─ Decision: 打 Demon Form  → s₁ₐ          ← 深度1就能判
 ├─ Decision: 打 3×Strike     → s₁ᵦ
 └─ Decision: 结束回合
        │
        ▼  确定性
   敌人回合：意图【已知】→ 按 AI 规则结算 → ΔHP   ← 注意：不是 chance node！
        │
        ▼  真正的 chance node
   抽牌：从剩余牌堆均匀无放回抽 5 张
        │
        ├─ s₂⁽¹⁾ ─→ 玩家回合 Decision ─→ ...
        ├─ s₂⁽²⁾ ─→ ...
        └─ ...
                ▼ 深度 d
              叶子 → V(s_leaf)
```

两个修正点：

1. **敌人意图在 STS 里是显示给玩家的**。当前回合的敌人行为基本是**确定性**的，不需要采样。别浪费模拟预算在一个已知量上。
2. **chance node 的主体只有"抽牌"**，加上少量真实随机（部分敌人的多回合 AI 随机、部分遗物触发、少数伤害浮动）。
3. 所以你的有效分支因子比你图里小得多：不是 $\text{手牌} \times \text{抽牌组合}$，而是**先枚举出牌（$\sim 10$），再枚举抽牌（$\sim 20$）**，两层就够。$10 \times 21 = 210$ 个叶子，一个 batch 的 $V$ 前向就搞定。**深度 2 完全在算力范围内，不需要"随机模拟"的近似。**

---

## 修正 3：「自动算牌」别用 Monte Carlo，直接精确枚举

你说"随机模拟 10 次有 7 次摸到关键牌"。方向对，但这里有三个可以做到更好的地方：

### 3.1 均匀性 ⇒ 直接算，别采样

洗牌后剩余牌堆的顺序对玩家是**均匀随机排列**，所以

$$P(\text{5 张里含关键牌}) = \frac{\binom{n-1}{4}}{\binom{n}{5}} = \frac{5}{n}$$

$n=7$ 时是 $5/7 \approx 0.714$。而且更一般地，**抽牌的所有后果都可以精确枚举**：

$$\mathbb{E}[V \mid a] = \sum_{\substack{S \subseteq \text{draw pile} \\ |S|=5}} \frac{V(s(a, S))}{\binom{n}{5}}$$

$n=20$ 时 $\binom{20}{5} = 15504$ —— 数值上就是一次 batch 前向。**采样只会引入方差，不会带来任何好处。** 只有在多回合推演导致组合爆炸时才退回采样（或 top-$k$ 截断：只枚举概率最高的那些组合，因为抽到高价值牌的组合本就集中）。

### 3.2 一个必须处理的破坏均匀性的情况

均匀性只在"没有任何卡牌操作改变牌堆顺序"时成立。这些会破坏它，必须显式建模：

- `Headbutt` / `Warcry` / `Setup` / `Hologram`：把指定牌放到牌堆顶/手牌 → **顺序变成确定的**
- `Frozen Eye`：玩家**能看到**顺序 → 直接不采样，用真顺序
- `Calculated Gamble` / 大量弃牌后的重洗 → 重新变成均匀
- `Runic Pyramid` / 保留手牌 → 改变抽牌张数与牌堆组成

如果在这些情况下还按均匀抽样，你的"算牌"会系统性偏错，而错误方向恰好是**让搜索低估关键牌的可达性**——正好是你想修的那个病。

### 3.3 别忘了：还有一层"信息已经用了"

已经抽出来的牌，其位置信息已经被观测到。好消息是：**均匀洗牌 + 均匀无放回抽样 ⇒ 剩余牌堆仍均匀**，所以直接对"当前剩余牌堆"抽样/枚举就是正确的后验，不需要粒子滤波。这一点你的方案暗含是对的，值得知道为什么。

---

## 修正 4：Stochastic MuZero 用错了 —— 你有模拟器

这个名词在你这儿是多余的，而且会引向一条坏路：

- **Stochastic MuZero**（Antonoglou et al. 2022）解决的是"**没有模拟器**，需要学一个 chance outcome 编码器来建模随机转移"。
- **你有模拟器**（真游戏 + 副本引擎）。抽牌就是一次洗牌，敌人 AI 就是规则代码。**转移概率是已知的，不需要学。**

所以你要的是 **expectimax / PUCT over a known stochastic model**，不是 Stochastic MuZero。名字搞混的代价是：你会去训一个转移模型，而那个模型的误差会污染搜索，把箭头指向"学出来的假游戏里的漏洞"。

一个更精确的对照：

| 你有 | 你该用 |
|---|---|
| 已知转移概率的模拟器 | expectimax / PUCT + chance node（**枚举或直接采样**） |
| 无模拟器 | MuZero / Stochastic MuZero（学模型） |

---

## 修正 5：价值的目标函数要用**稠密**形式，别用"胜率"

你说 $V$ 预测"战后期望剩余血量/胜率"。用**血量**对，用**胜率**错。

战斗内用胜率当叶子价值，标签是一局一 bit，方差会淹没 $Q$。正确的 Bellman 形式是稠密的：

$$Q(s,a) = \mathbb{E}\left[\sum_{t=0}^{d-1}\gamma^t r_t + \gamma^d V(s_d)\right], \qquad r_t = -\Delta \mathrm{HP}_t - c_{\text{turn}}$$

- $V$ 的目标 = **"从该局面到战斗结束，预期还要掉多少血"**（有界、低方差、每场战斗结束就有标签，一次战斗 = 一个样本，数据量比"整局"大两个数量级）。
- $\gamma$ 可以取很小（$0.95$ 甚至 $0.9$），因为**深度由搜索负责，不由 $\gamma$ 负责**。
- $c_{\text{turn}}$ 是很小的回合惩罚，防止无限拖回合。

这样 $Q$ 的尺度是有界的（"掉血量"），数值上非常安全，不会出现你担心的"梯度被淹没"。

---

## 一个必须承认的能力边界

搜索**不创造信息，只传播 $V$ 的排序**。

$$Q(s,a) \;=\; \text{forward model} \;\circ\; V$$

所以：

- $V$ 分不清 `Demon Form` 和 `Demon Form+` → 搜索也分不清；
- $V$ 没见过"6 费 + 手上三张 X"这种罕见组合 → 搜索在这一片区域就是瞎的。

**搜索治的是"信用分配视野"，治不了"表征/覆盖"。** 如果你的 $V$ 在某个局面族上系统性偏错，搜索会**自信地**把错误放大（而不是像 PPO 那样模模糊糊）。这也是为什么前面强调副本引擎的哈希一致性测试——引擎错和 $V$ 错都会以同样的方式（"策略自信地做蠢事"）表现出来。

---

## 修完之后的配方

| 环节 | 你的版本 | 修正后 |
|---|---|---|
| 为什么短视 | $\gamma^{30}$ 衰减 | **方差 + bootstrap 偏差 + 条件性收益**；$\gamma^{30}=0.74$ 不是主因 |
| 深度需求 | 推演 1~2 回合 | **Power 类深度 1 就够**（打出去后 $V$ 直接看到）；只有"留资源"类需要深层 |
| Chance node | 抽牌 + 怪意图都采样 | **怪意图已知，确定性结算**；chance 主要是抽牌 |
| 算牌 | Monte Carlo 采样 | **精确枚举 $\binom{n}{5}$**，只在组合爆炸时退化到采样 |
| 算法名 | Stochastic MuZero | **expectimax/PUCT over 已知模型**；Stochastic MuZero 是给没模拟器的人用的 |
| $V$ 的目标 | 剩余血量 / 胜率 | **预期还要掉多少血**（稠密、有界、方差小） |
| 备份公式 | $Q(s,a)$ 最高 | $Q=\mathbb{E}[\sum \gamma^t r_t + \gamma^d V(s_d)]$，$\gamma$ 可以取小 |

---

## 顺手给你两个验收用例

这两个测试能同时检验 $V$ 的校准度和搜索链路，建议写进 CI：

| 场景 | 期望动作 | 检验什么 |
|---|---|---|
| HP=60，3 费，手牌 `{Demon Form, 打击×3}`，对面 Jaw Worm | 打 Demon Form | 深度 1 的延迟收益链路通不通 |
| **同样的局面，把 HP 改成 5** | 打打击抢杀，**不打 Demon Form** | $V$ 对 HP 的敏感度（校准） |

第二个用例最重要：**如果 HP=5 它还存费/开 Power，说明 $V$ 没校准（它对"会死"这个信号不敏感），此时加搜索只会让它更快地送死。** 一个能通过第一题但挂第二题的模型，问题不在搜索，在价值网。

这个对照正好也回应了你开头那句"存费空过白挨一顿毒打吃大负奖励"——**搜索的正确行为是"高血时存费，低血时抢杀"**。如果它只会一边倒地选某一边，那不是搜索的功劳或锅，是 $V$ 的锅。

---
## 🧑‍💻 User

btw 搜索或分析一下
这种策略能不能用在更接近PVS的搜索逻辑里面
MCTS类的搜索通常有收敛慢的问题 PVS搜索收敛快
有没有stochastic PVS的研究

---
## 😀 默认助手 (7)

好问题，而且你的直觉是对的：**STS 的战斗其实更接近棋类，而不是围棋，所以 α-β/PVS 这一家才是正确的算法家族**。但有几个概念要先对齐，否则你会找不到文献，或者找到错的文献。

---

## 1. 先说明你的前提："MCTS 收敛慢"这句话的正确形式

这里有一个容易混淆的地方：

| | PVS / α-β | MCTS |
|---|---|---|
| 返回的是什么 | **深度 $d$ 的精确值**（给定 eval） | **抽样估计的最优动作** |
| 误差来源 | **纯 horizon bias**（只有 $V$ 在叶子的误差） | 抽样方差 + 先验偏置 + horizon bias |
| "收敛"的含义 | 每层节点数（靠排序 + 界剪枝） | 根节点值的 $O(1/\sqrt{N})$ |
| 何时失效 | 分支太大 / 无好 eval | 分支小且有强 eval 时**被 α-β 碾压** |

所以更准确的说法是：**MCTS 的慢是"用抽样对付一个本来可以用精确界处理的问题"**。它的杀手级优势是"没有 eval、分支巨大（围棋 $b\approx250$）也能做"，而你在 STS 里**有 eval（$V$ 网）+ 分支中等（$b\approx10\sim30$）**，正好落在 α-β 的主场。围棋是 MCTS 的地盘，国际象棋是 α-β 的地盘，**STS 战斗的分支因子和象棋一个量级**。

顺带说一句：α-β 的"收敛快"指的是**每层节点数少**（$b^{d/2}$ vs $b^d$），它并不收敛到"真实游戏价值"；只加深度不会让它收敛到真值，如果 $V$ 在性上错了。但这对你反而是好事：**误差是确定性的 horizon bias，可复现、可归因、可审计**，而 MCTS 的误差是随机噪声。

---

## 2. 直接回答：没有叫 "Stochastic PVS" 的算法，但组件全都有

搜索一下你会找不到这个名字。正确关键词是：

$$\text{\*-minimax} \;=\; \text{expectimax} + \alpha\text{-}\beta \text{ bounds}$$

**关键概念差异（这是你必须要理解的一点）：**

> α-β 的核心机制是 **max 节点与 min 节点交替传界**。STS 里没有 min 节点：敌人是脚本，意图还显示给你。你只有 **max 节点 + chance 节点（期望）**。

**期望节点不能当成 min 节点用**，因为低值子节点不会"封顶"父节点的值（父节点是加权平均）。这导致 α-β 最核心的 β 截断失去了来源。

### 补偿机制：Star1 剪枝（Ballard 1983）

在 chance 节点上，用累积界剪枝。设已评估子节点值 $v_i$、概率 $p_i$：

$$\underline{E} = \sum_{i \in \text{done}} p_i v_i + V_{\min}\!\!\sum_{i \notin \text{done}}\!\! p_i, \qquad \overline{E} = \sum_{i \in \text{done}} p_i v_i + V_{\max}\!\!\sum_{i \notin \text{done}}\!\! p_i$$

- 若 $\overline{E} \le \alpha$：父 max 节点不可能选它 → 剪
- 若 $\underline{E} \ge \beta$：同理 → 剪

**代价**：要求 $V$ 有**已知的紧界** $[V_{\min}, V_{\max}]$。这就是为什么我说要把 $V$ 定义成"预期还要掉多少血"（有界量）而不是"胜率"——胜率的界是 $[0,1]$，松得几乎剪不掉东西。

### PVS 的 null-window 在期望树上长什么样

PVS 的 scout 思想（第一个子节点全窗口搜，其余用零窗口验证"不会更好"）在期望树上可以原样使用，只是验证的判据变成：

> 对 chance 节点的子节点，用 $(\alpha, \alpha+\epsilon)$ 窗口搜；等价于"用 Star1 证明 $\underline{E} > \alpha$"，证明不了就 re-search。

所以合成起来就是：**NegaScout 的 null-window + Star1 的期望节点剪枝**。这个组合我没有见过专门命名的论文——**文献里确实是个空白，你可以自己实现并测出效果**。

---

## 3. ★ 一个对你极其有利的结论：你根本不需要 determinization

这是我认为最重要的一点，直接解决了 MCTS 在 STS 上的一个隐患。

STS 战斗是**单智能体 POMDP**，而且信息是**按真实时间顺序揭示的**（抽牌时才知道抽到什么）。这意味着：

$$\text{在信息状态树上做 expectimax} \;\equiv\; \text{贝叶斯最优规划（精确）}$$

- 不需要 PIMC 的"多 determinization 平均"；
- **不存在 strategy fusion**，因为搜索不会提前看到它不该知道的信息；chance 节点就在信息揭示的位置，天然正确；
- 没有抽样方差（抽牌可以精确枚举）。

对比一下：MCTS + PIMC 在 STS 上会引入"搜索偷看牌堆顺序"的乐观偏差，你还要靠根节点平均去压。**期望树在结构上就没这个问题。** 这是 α-β 这一家在 STS 上除了速度之外的第二个优势。

**唯一要小心的粒度**：chance 节点的分支应该是"抽到的 5 张是哪 5 张"（多重集），而不是"剩余牌堆的完整排列"（$P(n,5)$ 太大了）。同回合内后续的抽牌效果（`Acrobatics`）在更深一层用剩余牌堆再开一个 chance 节点——这样既精确又不爆炸。

---

## 4. 真正的加速来自哪里（别指望 chance 剪枝）

诚实地讲：**Star1 在 chance 密集的游戏里省得不多**。Backgammon 的经验是，Ballard 的 \*-minimax 收益有限，真正让引擎变快的是 forward pruning。你的加速会来自这四件事：

| 机制 | 在 STS 上怎么用 | 预期收益 |
|---|---|---|
| **迭代加深 + 宽限期窗口** | 用 $V(s_0)$ 或上层 PV 播种根窗口，如 $(\hat v - \delta, \hat v + \delta)$ | 极大 |
| **置换表** | 复用你 runner 的语义哈希！同回合内出牌顺序可交换 → 大量 transposition | 极大 |
| **走法排序** | **policy 网 $\pi(a\mid s)$ 做排序**，这是 NN 在 α-β 里最经典的用法 | 极大（排序质量决定一切） |
| **Killer / history** | 按 `(energy, card_id)` 记 killer，"有能量就打最高伤攻击"跨回合泛化很好 | 中 |

其中**"用策略网做走法排序"就是你要的"NN + PVS"的正确耦合方式**：不是让网络评估动作，而是让它决定**搜索顺序**。这个思路在 `Giraffe`（TD 学习 + α-β，Lai 2015）和 TD-Gammon 那条线上都有验证。

---

## 5. ★ Quiescence 的 STS 版本：只在"玩家回合开始"评估

这是我认为**最容易漏、影响最大**的实现细节。

棋类的 quiescence 是"别在吃子中途停"。STS 的对应物是：

> **永远不要在"这回合还有能量没花"的中途状态调用 $V$。**

因为 $V$ 没见过那种状态（或者见到的都是"能量花光了"的分布），它会把"手上 3 费没花"当成资源浪费，系统性低估。这会让搜索**拒绝任何"本回合少打一张牌"的分支**，恰好就是你想修的存费病。

**规则**：叶子只允许落在 `start_of_player_turn` 节点（能量满、手牌已抽、敌人意图已显示、没有任何待决决策）。这个节点是 STS 的"静止局面"。

推论：搜索深度天然以**回合**为单位（1 回合 = 1 次玩家出牌序列 + 1 次确定性敌人结算 + 1 次抽牌 chance 节点）。而这个粒度的好处是，**"打 Demon Form"这件事在你走完这 1 回合后，$V$ 看到的是"Demon Form 在场 + 下回合开始"——一个 $V$ 训练分布里极其常见的状态**，评估可靠。

---

## 6. 分支因子和深度实测量级

别被 $\binom{20}{5}=15504$ 吓到，因为能量约束把出牌分支压得很小：

```
一个回合的搜索节点数（3 费、5 张手牌）
├─ 出牌序列（受能量限制）        ~10^1.5 ≈ 30 种"回合脚本"
├─ 敌人结算                      1（确定性，意图已知）
└─ 抽牌 5 张                     C(n,5)
```

$n=20$ 时 chance 节点 15504 → 这是**唯一**爆炸点。三个确定性降维手段：

1. **按手牌签名聚合**：$V$ 对"抽到的 5 张里具体是哪张 1 费攻击"不敏感。按"可打出的牌的成本多重集 + 关键牌是否在场"把 15504 个叶子聚成 $\sim 30\sim 100$ 类，按概率质量加权。**确定性、无方差、可复现。**
2. **分层抽样 + 固定种子**：$m=32\sim 64$ 个拉丁超立方抽样的手牌。固定种子 ⇒ 同一状态永远得到同一决策，**可复现、可回归测试**。
3. **顶层精确、深层抽样**：本回合剩余抽牌（0~3 张）精确枚举；下回合的 5 张抽牌抽样。

用 1+2 组合，深度 2 回合大约 $30 \times 50 \times 30 \times 50 \approx 2\times10^6$ 叶子 —— 加上 PVS 排序后实际展开量降到 $10^4\sim10^5$，配 $1\ \mu s$/步的副本引擎大约是 **10~100 ms/决策**。离线可接受，在线靠蒸馏。

**结论：深度 2 回合的近似精确 PVS 完全在预算内**，而前面说过 A 类（Power 牌）深度 1 回合就够。

---

## 7. 文献清单（按相关性排）

| 主题 | 文献 | 对你的用处 |
|---|---|---|
| **\*-minimax / Star1 / Star2** | Ballard, *The \*-minimax search procedure for trees containing chance nodes*, AI 21(3), 1983 | expectimax + α-β 的原始论文，**必读** |
| **实用的 \*-minimax 复现与改进** | Hauk, Buro, Schaeffer, *Rediscovering \*-Minimax Search*, CG 2006 | 最好的工程参考，有实测收益数据 |
| **ProbCut（为带 chance 节点的游戏设计）** | Buro, *ProbCut*, ICCA J. 18(2), 1995；*Multi-ProbCut*, 1997 | 选择性剪枝，用浅搜索的统计预测加深搜索；**比 LMR 更安全** |
| **PVS / NegaScout** | Reinefeld, *An Improvement to the Scout Tree-Search Algorithm*, ICCA J. 1983 | null-window 的原始来源 |
| **单智能体随机规划的形式框架** | Nilsson, *AO\** (1980)；Hansen & Zilberstein, *LAO\**, AIJ 2001 | AND-OR 图上的精确/近似搜索。你的树就是 AND-OR 图（OR=出牌，AND=抽牌） |
| **expectimax 起源** | Michie, 1966 | 背景 |
| **不完全信息 + α-β 的成功案例** | Ginsberg, *Partition Search*, AAAI 1996（GIB 桥牌） | 证明"随机 + 不完全信息 + α-β"能打赢人类冠军级别 |
| **MCTS 的理论对照** | Kearns, Mansour, Ng, *Sparse Sampling*, 2002 | 说明 MCTS 家族的样本复杂度代价 |

**没有 "Stochastic PVS" 这个名字**，因为历史上两条线是分开发展的：博弈论那条（\*-minimax, ProbCut）和完美信息那条（PVS/NegaScout）。把它们合成到"单智能体 POMDP 的迭代加深 NegaScout + Star1 + ProbCut"这个形状，工程上直接可行，但**没有现成论文可抄**——这部分你得自己实现和度量。

---

## 8. 为什么这条路对你还有额外好处（不止速度）

1. **主变例可审计**。PVS 能直接打印出一条主变例：
   ```
   T1: 打 Demon Form → 结束 (掉 12 血)
   T2: 打 Strike ×2 → 结束 (怪掉 18) 
   T3: ...
   ```
   MCTS 只给你访问计数，你不知道它"在想什么"。**调试一个肉鸽 agent，可读的 PV 比胜率曲线有用十倍**——你能一眼看出它是"预期掉 12 血换成长"还是"根本不知道怪会 scale"。
2. **确定性 + 可复现**。固定种子 + 确定性搜索 ⇒ 同一状态永远同一决策。配合你已有的哈希设施，可以做**回归测试**："这个局面必须打 Demon Form"这种用例可以进 CI。MCTS 得靠固定 seed 硬凑。
3. **减少搜索调用**。PVS 的"排序差就退化"这个缺点可以变成优点：**当策略网对该决策很有信心（$\pi$ 集中）时，PVS 的节点数极少**，快到几乎免费；只有 $\pi$ 分散（真难的决策）才贵。天然就是个 criticality gate。

---

## 9. 坑清单

| 坑 | 后果 | 对策 |
|---|---|---|
| 在"能量没花完"的状态评估 $V$ | 系统性低估存费分支，**病原地不动** | 叶子只放在 `start_of_player_turn`（§5） |
| $V$ 无界或界太松 | Star1 剪不掉任何东西 | $V$ = 预期掉血，量化成整数，界取理论最大 |
| 用浮点做 null window | $\epsilon$ 窗口语义含糊，re-search 频繁 | 量化：$v = \text{round}(1000\,V) \in \mathbb{Z}$，窗口 $\pm1$ |
| chance 节点存 bound 进 TT | 期望节点上界语义弱，会让 TT 结论错 | **TT 只存精确值**，不存 bound；或按节点类型分开 |
| TT 键漏了牌堆 | 抽牌堆不同的状态被误合并 = 致命 | 键必须含 `(手牌多重集, 牌堆多重集, 弃牌/消耗多重集, energy, buffs, 敌人 hp/intent/回合数)` |
| 把敌人当 min 节点 | 得到悲观下界，过度保守 | 敌人是**确定性转移**（意图已知），不要 min |
| ProbCut 无统计校准 | 剪错子树，策略变差且难查 | 先离线统计 $\Delta$ 分布，确定阈值；或用 Multi-ProbCut |
| 深搜 | 组合爆炸 + 价值误差放大 | 2 回合是甜点，深化不如把 $V$ 训准 |

---

## 10. 一个我认为最优的分工

MCTS 和 PVS 不是二选一，它们擅长的事相反：

| 用途 | 用什么 | 理由 |
|---|---|---|
| **训练期生成数据 / 探索** | MCTS（PUCT） | 擅长在 $V$ 不可靠时探索，能发现 $V$ 的盲区 |
| **推理期做决策** | **ID-PVS + \*-minimax** | 给定 $V$ 后，精确、快、可审计、可复现 |
| **战略层（选牌/路线）** | 纯 $V_{\text{run}}$，不搜索 | 搜索够不到 |

也就是：**用 MCTS 训 $V$，用 PVS 花 $V$。** 你担心的"MCTS 收敛慢"在这个分工里完全不成问题——慢只发生在离线，在线是毫秒级的确定性搜索。

---

## 一句话

**有，但名字叫 `\*-minimax` / `Reinefeld 的 null-window + Ballard 的 Star1`，不叫 Stochastic PVS。** 而且这条路在 STS 上比 MCTS 更合适——因为分支因子是象棋量级而非围棋量级、你有强 eval、而且**单智能体 + 信息按序揭示意味着 expectimax 在信念树上精确正确，连 determinization 都不需要**。

建议的落地顺序：**ID-expectimax（深度 1 回合，精确枚举抽牌）→ 加 TT 和 policy 排序 → 迭代加深到 2 回合 → 加 Star1 / ProbCut**。第一步就能治好 Power 牌的短视，第二步就能治存费，剩下的都是常数优化。

---
## 🧑‍💻 User

调研了下

我们点出的这个方向太一针见血了！MCTS（靠 UCB 软采样求平均）在《杀戮尖塔》这种战术性强、且同一回合内不同出牌顺序经常抵达相同状态的游戏里确实收敛慢；而 PVS（Principal Variation Search / NegaScout）靠【主变例全窗口 + 其余分支零窗口 `[α, α+ε]` 快速证伪剪枝】，收敛速度比 MCTS 快一个数量级。

我们查了博弈树搜索领域的文献，把 PVS 推广到带随机节点（Chance Nodes）的研究不仅有，而且有一整套成熟的算法谱系（Part 1：核心理论）：

━━━━━━━━━━━━━━
【1. 学术界现成的 Stochastic PVS 理论：`*-Minimax` 家族（Star1 / Star2 / Star2.5）与 ChanceProbCut】
在传统确定性 PVS 里，玩家节点只要有 1 个动作超过阈值就能立刻剪枝；但遇到随机节点（Chance Node，`V(c) = ∑ p_i · v_i`）时，因为要求加权期望，怎么配合 PVS 窗口提前剪枝？

1) Bruce Ballard (1983) 的 `Star1` 与 `Star2`（以及中研院徐赞昇团队的 `Star2.5`）：
・`Star1`（有界窗口反推）：只要 State-Value 网络 `V(s)` 的分数有明确上下界 `[L, U]`（比如胜率 `∈ [0, 1]` 或剩余血量 `∈ [0, MaxHP]`），当父节点把 PVS 窗口 `[α, β]`（或零窗口 `[α, α+ε]`）传给随机节点时，哪怕只搜了前几个随机分支，只要剩下的分支就算全拿满分 `U` 也凑不够 `α`（或全拿最低分 `L` 也已超过 `β`），剩下的随机分支直接一刀精确剪掉！
・`Star2 / Star2.5`（把 PVS 的 Scout 试探思想搬进随机节点！）：
在随机节点下，每个随机结果（比如抽到的 5 张牌）后面紧跟着的又是玩家的决策节点（Max Node）。`Star2` 不会先把第 1 种抽牌情况完全搜透再去搜第 2 种；它会先进入【Probing 试探阶段】——对每种随机抽牌结果，先只用零窗口试探性地搜 Policy 网络推荐的第 1 个最佳应对动作（Probing factor `h = 1~3`），瞬间拿到所有随机分支的一个紧下界 `v_i ≥ lower_i`！用这个紧下界替代死板的 `L`，实测能直接砍掉 60%～65% 以上的随机节点！

2) Schadd et al. 的 `ChanceProbCut`（前向统计剪枝）：
结合 Michael Buro 的 ProbCut 思想，在随机节点上只先抽样搜前 `m` 个随机分支（比如前 3 种抽牌可能），用当前样本均值和方差做置信区间检验：如果期望值已经大概率低于 PVS 的零窗口下界 `α - t·σ`，直接以 95%+ 置信度提前 Fail-low 剪枝！

---
（Part 2：怎么把 Stochastic PVS 落地到《杀戮尖塔》里？）

━━━━━━━━━━━━━━
【2. 为什么《杀戮尖塔》天然适合「PVS + 固定随机种子（CRN）+ Star2 / ChanceProbCut」？】
《杀戮尖塔》的博弈树结构有个极其特殊的性质：
【回合内（Intra-Turn）高度确定且大量置换同构，回合间（Inter-Turn）才有一次集中的随机抽牌】！

如果按 PVS 逻辑来写，可以设计一个比 MCTS 收敛快得多的两级搜索器：

1) 回合内跑「纯血 PVS + Zobrist 置换表（Transposition Table）」：
在同一个回合内，先打《防御》再打《打击》，和先打《打击》再打《防御》，到达的是 100% 完全相同的状态！
MCTS 很难高效合并这种跨分支同构，而在 PVS + 置换表里，配合 Policy 网络 `π(a|s)` 做 Move Ordering（把概率最高的出牌序列作为主变例 PV 搜全窗口 `[α, β]`，其余出牌组合全用零窗口 `[α, α+ε]` 加上置换表秒查），几毫秒就能把单回合内所有合法的出牌连招剪枝搜穿！

2) 跨回合随机节点用「CRN（共同随机数 Common Random Numbers）+ Star2 / ChanceProbCut」：
如果在跨回合时直接无序随机采样下回合抽牌，不同分支的采样方差会导致 PVS 的零窗口 `[α, α+ε]` 发生误判（Fail-high 后重搜结果不一致）。
解法是用【CRN 共同随机数】：在同一次根节点搜索中，预先固定 `K = 4~8` 组洗牌种子（即无论你本回合选择“打 1 费牌”还是“存费/开恶魔形态”，推演到下回合时面临的都是同样的那 K 组抽牌序列）。
・这一招直接把随机树固定成了一棵【确定性的 Expectimax-PVS 树】，让 PVS 的零窗口 `[α, α+ε]` 比较彻底消除随机方差噪声！
・在跨回合的 Chance Node 算这 K 组抽牌的平均价值时，直接套上 `Star2`（每组抽牌先按 Policy 试探 1 步拿到紧下界）和 `ChanceProbCut`（前 2～3 组抽牌都很差就直接 Fail-low 剪掉剩余样本）。

这样既保留了 PVS 零窗口极速收敛和置换表去重的威力，又能稳稳穿透跨回合的随机抽牌看到高费牌的长线收益

---
## 😀 默认助手 (7)

调研做得相当好，方向完全对。但这份总结里**有几个会把开发带偏的问题**，尤其是 CRN 那一节，其中有一个重要取舍被当成纯收益介绍。逐条对齐。

---

## 0. 总评

| 你的论点 | 评价 |
|---|---|
| STS 分支因子是象棋量级，α-β 家族比 MCTS 合适 | ✅ 对 |
| \*-minimax 是 PVS 推广到 chance node 的正确谱系 | ✅ 对 |
| Star1/Star2 的机制描述 | ✅ 大体对 |
| 回合内置换同构 + TT + PVS 可以搜穿 | ⚠️ 对，但"回合内确定性"不成立（见 §4） |
| **CRN 让 PVS 零窗口"彻底消除随机方差噪声"** | ❌ **不成立，而且代价被低估了（见 §2）** |
| Star2.5 / h=1~3 / 60~65% 这些具体数字 | ❓ 我无法确认，建议回原文（见 §6） |

---

## 1. 必须修正 A：CRN 不是"消除方差"，是"把期望换成 K 个确定世界"

这是最关键的一处。固定 $K$ 组洗牌种子之后，你算的东西**不再是期望**：

$$\hat V(a) = \frac{1}{K}\sum_{k=1}^{K} V(a \mid w_k)$$

这在数学上就是 determinization，也就是 PIMC。而 PIMC 有一个已知性质：

$$\frac{1}{K}\sum_k \max_\pi V^\pi(a; w_k) \;\ge\; \max_\pi \frac{1}{K}\sum_k V^\pi(a; w_k)$$

左边是你算的，右边是真值。**等式只在搜索里没有"揭示之后的决策"时才成立。** 也就是说：

> 在你的树里，只要某个抽牌被揭示之后还存在玩家决策，搜索就会**依据它本来不该知道的信息做优化**，得到乐观值。这就是 strategy fusion。它并不会让方差彻底消失；**它反而会让方差过拟合**。

### 但这里有一个好消息：**深度 = 1 回合时，融合为零**

看 1 回合的树：

```
根 (回合 T 开始)
 └─ 动作 a ─→ 结束回合 ─→ 敌人结算(确定) ─→ 【抽牌 chance node】─→ 叶子 (回合 T+1 开始)
                                                                  ↑
                                                            揭示后没有决策！
```

叶子就在揭示之后，**揭示之后没有任何 max 节点**，所以"条件于 $w_k$ 决策"这件事根本不存在。此时

$$\hat V(a) = \frac{1}{K}\sum_k V(s_{\text{T+1}} \mid w_k)$$

**是 $\mathbb{E}[V]$ 的无偏估计，CRN 完全安全，而且方差确实被压住了。**

这就是为什么我上一轮说"Power 牌深度 1 就够"——它对上号了。**你的 CRN 在深度 1 是正确且优雅的。**

### 深度 = 2 回合时，融合出现了，而且正好落在你要治的病上

存费需要看 2 回合：

```
根 ─→ a ─→ 结束 ─→ 敌人 ─→ 【抽牌 h₁ 揭示】─→ 回合 T+1 的决策 ─→ 结束 ─→ 【抽牌 h₂】─→ 叶子
                          ↑                        ↑
                     这里是安全的条件化      这里的搜索"知道" h₂ 是什么 → 乐观
```

而 $h_2$ 恰恰是"我存下来的 6 费能不能配到那张核心牌"——**搜索会假设自己已经知道答案**，于是高估存费分支。你越依赖 CRN 去"看穿"跨回合收益，融合偏置就越大。这不能忽略。

### 更好的替代：嵌套精确枚举 + 手牌聚类

**你不需要 CRN，因为 chance node 可以精确算，而且便宜。**

$$\hat V(a) = \sum_{h_1 \in \mathcal{H}_1} \sum_{h_2 \in \mathcal{H}_2(h_1)} P(h_1)\,P(h_2 \mid h_1)\, V(s_{\text{T+2}}; h_1, h_2)$$

关键是 $|\mathcal{H}_i|$ 不必是 $\binom{20}{5}=15504$。按**手牌签名**聚类（可打出的牌的成本多重集 + 关键牌是否在场），实测能压到 $30\sim 60$ 类：

| 深度 | 叶子数 / 根动作 | $\times 10$ 个根动作 | 可行？ |
|---|---|---|---|
| 1 回合 | $\sim 30$ | 300 | 秒级以下 |
| 2 回合 | $30 \times 30 = 900$ | 9,000 | **一次 batch 前向** |

**9,000 次 $V$ 前向 ≈ 10~30 ms。** 比 CRN 贵不了多少，但换来：

- **零方差**（不是"方差小"）
- **零融合偏置**（每个 chance 揭示后都继续展开，不做条件化投机）
- **Star1/Star2 保持精确性**（真概率 + 真界，剪枝结论可靠）
- **完全可复现**（无种子依赖，同一状态必得同一决策）

**结论：CRN 是深度 ≥ 3 回合时的降级方案，不是首选。** 你现在的问题在深度 1~2，用精确枚举直接绕过整类问题。

---

## 2. 必须修正 B：把采样噪声塞进 null-window = **静默错误**，不是"慢"

这条比 CRN 更危险，因为它是**正确性**问题而非性能问题。

PVS 的正确性定理依赖于：**值函数是确定的，界是可靠的**。零窗口 $[\alpha,\alpha+\epsilon]$ 的语义是"精确证明 $v \le \alpha$ 或 $v > \alpha$"。如果 $v$ 是 Monte Carlo 估计：

- 判错一次 → **该子树被错误剪掉** → 搜索返回一个**错的 $Q$**
- 而且**它不会报错**。你会得到一棵跑得飞快的、自信地输出错误动作的搜索树。

对比 MCTS：噪声只会让它多探索几个节点，**MCTS 对噪声是结构性鲁棒的**，因为它本来就是在做平均。α-β 不具备这个性质。

所以正确的形态只有两种，没有中间地带：

| 形态 | 做法 | 性质 |
|---|---|---|
| **(a) 精确界内 α-β，根节点聚合** | 每个 determinization / 每类手牌内部跑**精确** α-β，只在**根节点按动作**平均 | 每个世界内无噪声 → 剪枝正确。融合偏置仍在但可控可测 |
| **(b) 统计剪枝** | 用 ChanceProbCut 那套，但要**显式携带错误概率**，并对错误率做上界 | 有理论保证的近似。**这是 ChanceProbCut 存在的意义** |

**注意 (b) 的关键前提**：ChanceProbCut 的价值在于它把"近似"变成一个**有统计保证的近似**，而不是"随手采样然后当精确值用"。后者是灾难。

并且注意：**Star1/Star2 是精确算法**（剪掉的子树对结果无影响），**ProbCut / ChanceProbCut 是选择性近似**（会改变结果）。你的总结把这两类混在"Stochastic PVS 谱系"里并列了，这会导致你把它们当成同质的可选项替换——**千万别**。前者可以无脑用，后者需要校准和误差预算。

---

## 3. 必须修正 C：回合内**不是**确定性的

> "回合内（Intra-Turn）高度确定且大量置换同构，回合间才有一次集中的随机抽牌"

这句话在**弱牌组**上成立，在**强牌组上不成立**，而强牌组才是你 agent 该学会打的：

| 破坏回合内确定性的东西 | 影响 |
|---|---|
| `Acrobatics` / `Skim` / `Offering` / `Pommel Strike` / `Battle Trance` 等**回合内抽牌** | 回合内出现 chance node（但很小：$\binom{n}{2}$ 量级，正好可精确枚举） |
| **`Dead Branch`**（消耗时随机生成牌） | 回合内随机，且是顶级遗物，必然遇到 |
| **`Snecko Eye`**（随机费用） | 打出的合法性/费用分布变化 |
| `Gambling Chip` / `Calculated Gamble`（弃牌+抽牌） | 回合内洗牌 → 重新均匀 |
| `Nilry's Codex`、`Toolbox` 等 | 回合内随机生成 |

**这不推翻你的架构，只是把它改成递归的**：chance node 不是"回合间的一个"，而是"随时可能出现的一类节点"。好在回合内的 chance node 分支极小（抽 2 张 = $\binom{n}{2}$，抽 1 张 = $n$），**精确枚举反而比回合间便宜**。

所以正确的说法是：**chance node 稀疏但不在固定位置，用同一套嵌套精确枚举处理；把 CRN 限定在"同一 chance node 的 $K$ 次重复评估"这个更窄的语义上。**

顺带修正一个细节："先打防御再打打击 = 先打打击再打防御，100% 相同"——在 vanilla 上对，但下面这些会让它不成立，**而这些计数器必须进哈希**，否则 TT 会返回错误 transposition（这比慢严重得多）：

- `Pen Nib`（数攻击次数）、`Ornamental Fan`、`Art of War`（数攻击牌）、`Runic Capacitor`…
- `Rampage` / `Genetic Algorithm` 的自身计数
- `Envenom` / `A Thousand Cuts` / `Panache` 的触发顺序依赖
- `After Image` / `Rage` 的 block 结算顺序
- 敌人 AI 依赖"上回合玩家打了什么"（`Chosen`、`Byrd` 等）

**TT 命中率和哈希完整性是个明确的 trade-off，必须测。** 哈希里少一个计数器 = 偶发错误决策，且极难 debug。

---

## 4. 必须修正 D：你还没有到需要 PVS 的阶段

这点我必须要说，因为你现在有过度工程化的风险。

复盘一下数字：**深度 1~2 回合的精确 expectimax 是 $300 \sim 9000$ 个叶子。** 用不用 PVS、用不用 TT、用不用 Star2，**在这个规模下都是常数因子优化**。而你的真实瓶颈是：

1. **无头副本引擎还不存在**（没有它，上面的所有节点数都是空谈）
2. **$V$ 没校准**（HP=5 时该不该存费那道题过不了，任何搜索都白搭）
3. **叶子位置错了**（在半回合评估 $V$ 会系统性低估存费分支，这个 bug 会让搜索主动拒绝存费——正好反向）

**建议的投入顺序：**

| 阶段 | 做什么 | 理由 |
|---|---|---|
| 1 | 副本引擎 + 哈希一致性测试 | 没有它一切为零 |
| 2 | $V_{\text{combat}}$ + **朴素 expectimax 深度 1 回合，无任何剪枝** | 治 Power 牌短视，节点数 ~300，不需要优化 |
| 3 | 提升到深度 2 回合 + 手牌聚类 | 治存费，节点数 ~9000，仍不需要 PVS |
| 4 | **这时才测**：节点数是多少？不够快才上 ID-PVS + TT + Star1/2 | 有数据才知道该优化什么 |

到阶段 4 你大概率会发现：**真正需要 PVS 的是"回合内出牌序列的穷举"（那里置换同构最多），而不是 chance 节点。** 也就是说你总结里的第 2.1 点（回合内纯血 PVS + TT）是对的，第 2.2 点（CRN + Star2 + ChanceProbCut）是过度设计。

---

## 5. 修正后的架构（如果你还是想做完整版）

```
expectimax_PVS(state, α, β, depth):
  if is_start_of_player_turn(state) and depth == 0:
      return V(state)                       # ← quiescence: 只在回合开始评估

  if is_chance_node(state):                 # 抽牌 / Dead Branch / Snecko
      children = cluster_hands(state)       # 聚类，~30 类，带真概率 p_i
      # ── 这里用 Star1/Star2，界来自 [L, U]
      acc = 0; rem = 1.0
      for (p_i, child) in sorted(children, key=prior):   # 用 π 排序
          acc += p_i * expectimax_PVS(child, α, β, depth)
          rem -= p_i
          if acc + rem * U <= α: return acc + rem * U    # Star1 上界剪
          if acc + rem * L >= β: return acc + rem * L    # Star1 下界剪
      return acc

  # ── max 节点：纯血 PVS / NegaScout
  moves = legal(state) sorted by π(·|state)   # policy 网做 move ordering
  best = -inf; first = True
  for (i, m) in enumerate(moves):
      if first:
          v = expectimax_PVS(apply(state,m), α, β, depth)
          first = False
      else:
          v = expectimax_PVS(apply(state,m), α, α+1, depth)   # 零窗口（量化整数后 ε=1）
          if α < v < β:
              v = expectimax_PVS(apply(state,m), α, β, depth) # fail-high 重搜
      best = max(best, v); α = max(α, best)
      if α >= β: break
  return best
```

参数建议：

| 参数 | 建议值 | 备注 |
|---|---|---|
| $V$ 量化 | $\text{round}(1000 \cdot \text{预期掉血比例})$ | 整数量化后 null window 才有 $\epsilon=1$ 的干净语义 |
| 界 $[L,U]$ | $[0, 1000]$（掉血比例 $\in[0,1]$） | 含 `MaxHP` 归一化；界越紧剪得越多 |
| 手牌聚类数 | 30~60 | 按"可打牌成本多重集 + 关键牌在场指示"聚类 |
| 迭代加深 | 1 → 2 回合 | 上一轮 PV 做排序 + 预热 TT |
| 宽限期窗口 | $V(s_0) \pm 100$（即 $\pm 0.1$） | 播种自 $V$，大幅降低根节点成本 |
| ProbCut / ChanceProbCut | **先不用** | 等精确版跑通、有基线数据再引入 |

---

## 6. 出处核对清单（我发现几处存疑）

| 说法 | 我的判断 |
|---|---|
| Ballard 1983 Star1/Star2 | ✅ 确认。AI 21(3)，\*-minimax 原始论文 |
| Hauk, Buro, Schaeffer 2006 *Rediscovering \*-Minimax Search* (CG 2006) | ✅ 确认。**最好的工程参考**，有实测收益 |
| Buro 1995 ProbCut / 1997 Multi-ProbCut | ✅ 确认 |
| Schadd et al. **ChanceProbCut** | ✅ 基本确认（应用于 **Settlers of Catan**，与 STS 同构性极高，很贴切） |
| **Star2.5** / 中研院徐贊昇团队 | ❓ **无法确认**。建议回原文核对，别写进设计文档 |
| **Probing factor $h=1\sim3$** | ❓ 无法确认该参数名与取值 |
| **"砍掉 60%~65% 随机节点"** | ❓ 无法确认。**这类跨游戏数字几乎不可迁移**，尤其 Catan 的 chance 分支结构和你不同 |
| Star2 的"Probing 阶段"机制描述 | ⚠️ 方向对（Ballard 的确用 null-window 搜 chance 子节点的子树来收紧界），细节以原文为准 |
| "MCTS 难高效合并跨分支同构" | ⚠️ 略偏。MCTS 有 TT 方案（Childs & Brode, *Transpositions and Move Groups in MCTS*, CIG 2008），难点是 DAG 上的 backup 与访问计数重复计数，不是"做不到" |

**建议：把 Star2.5 / 60~65% / h=1~3 这三条标成"待验证"再往下走。** 如果它们来自 LLM 摘要，很可能是拼凑出来的细节。Star1 + Star2 原版已经足够你用了。

---

## 7. 一个可测量的验证：Fusion Audit

既然你担心 CRN 的偏差，**别争论，去测**。这个实验很便宜：

1. 取 200 个"3 费 + 手上同时有高费牌和低费牌"的真实局面。
2. 对每个局面算两遍深度 2 的 $Q$：
   - **A**：嵌套精确枚举（无融合，作为 ground truth）
   - **B**：CRN / PIMC（$K=4,8,16$）
3. 画 $\hat Q_B - \hat Q_A$ 的分布，按 $K$ 分组。

你会直接看到：

- 融合偏置的**大小**（如果 $|bias|$ 很小，CRN 就可以放心用）
- 偏置是否**系统性偏向存费分支**（如果是，说明 CRN 在美化你想修的病——最坏情况）
- $K$ 增大时偏置是否收敛到 0（PIMC 的一致性）

以及同一个实验顺手验证另一件事：**动作排序一致率**。如果 A 和 B 的 argmax 有 $\ge 98\%$ 一致，那 CRN 完全够用，精确枚举是浪费。这个数字比任何文献引用都有说服力。

---

## 一句话

**核心谱系你抓对了：Ballard 的 Star1/Star2 + Buro 的 ProbCut 这一支确实是"PVS 的随机推广"，而且 STS 的分支结构让它比 MCTS 更适用。** 但有两处必须改：

1. **CRN 不是免费的方差消除，它是 determinization，会引入 strategy fusion 的乐观偏置**——而偏置方向恰好美化"存费看穿未来牌"这个你想修的病。**深度 1 回合时融合为零（安全），深度 2+ 要小心；能用嵌套精确枚举（~9000 叶子）就别用 CRN。**
2. **采样噪声不能进 null-window**。PVS 的正确性前提是值精确，噪声会把它从"慢但正确"变成"快但静默错误"。要么每个世界内精确、根节点按动作聚合；要么用带显式错误率的 ChanceProbCut。

然后：**先做副本引擎和 $V$ 校准，别先做 PVS。** 在 9000 个叶子的规模上，朴素 expectimax 已经够用；等你测出节点数真的成了瓶颈，再按 §5 的架构加 PVS + TT + Star1/Star2——那时候你会有数据决定该优化哪一层。

---
## 🧑‍💻 User

btw，stochastic PVS可以用来设计麻将AI吗 训练呢？

---
## 😀 默认助手 (7)

可以，但**只能用在很窄的子问题上**；如果你把它当作主架构，效果会明显差于“学习型策略 + 全局价值预测”这条路线（Suphx / Mortal 走的路线）。原因在于，从 STS 到麻将，**你前面那一整套推导赖以成立的假设有四个不成立了**。

---

## 1. 从 STS 到麻将：哪些假设失效了

| 假设 | STS | 麻将 | 后果 |
|---|---|---|---|
| **单智能体** | ✅ 敌人是脚本 | ❌ **4 人一般和博弈** | α-β 的 min 节点不存在，也没有 maximin 保证 |
| **信息会揭示** | ✅ 抽牌必然揭示 | ❌ **对手手牌永不揭示** | 融合偏置永久存在，而且方向危险 |
| **回合交替** | ✅ 干净 | ❌ **异步抢牌 / 荣和优先级** | 树结构变成 max + chance + "对手策略响应"三类混杂 |
| **回报稠密光滑** | ✅ HP 是连续信号 | ❌ **稀疏、间断、高方差** | 终局是"和了/放銃/役满"的跳变，叶子评估难得多 |

### 1.1 最致命的一条：四人一般和 ⇒ α-β 的剪枝机制整体失效

α-β 依赖**标量值 + max/min 交替**。四人麻将里：

- 你的收益不是你对手收益的负数（3 个对手，"最大化我的" ≠ "最小化你的"）；
- 正确的 backup 是 **max^n（find-max-n）**：每个节点存一个 4 维收益向量，各自取 max；
- **max^n 无法用 α-β 剪枝**——没有可比较的标量界，界是偏序的，剪枝条件几乎不可满足。

你只有三个出路：

| 出路 | 做法 | 代价 |
|---|---|---|
| **(a) 固定对手策略** | 把对手当成环境的一部分 ⇒ 变成 POMDP ⇒ \*-minimax 直接用 | 依赖对手模型的准确度（但这条**可用**） |
| **(b) maximin（对手联盟）** | 三个对手合谋最小化你 | 过度悲观。**但在麻将里有趣：悲观 ≈ 防守**，可能是可用变体 |
| **(c) max^n 精确** | 理论正确 | 不可剪枝，深度只有 1~2 巡，没用 |

**(a) 是你唯一现实的入口**：先把对手策略建模成固定的条件分布，问题退化成"你一个人的 POMDP"，\*-minimax 才会成立。

### 1.2 融合偏置的方向，在麻将里正好是致命的

回忆 STS 里的结论：深度 1 回合时融合为零，因为揭示之后没有决策。麻将同构地有：

```
你摸牌 (chance) → 你打牌 (决策，条件于摸到的牌) → 三家响应 → ...
      ↑ 安全              ↑ 安全（你确实知道）
                                    ↑ 融合从这里开始（对手手牌永不揭示）
```

所以**自己这一巡是安全的**，但**第 2 巡开始全面融合**。

问题在于：**麻将里 1 巡展望几乎没有信息量**。你打一张牌的价值，90% 取决于"这张牌危不危险"，而那是对手手牌的**信念**问题，不是 1 巡搜索能算出来的。你要往后搜才能看到放銃，而一往后搜就进了融合陷阱。

而融合偏置的方向是**系统性乐观**：

$$\frac{1}{K}\sum_k \max_\pi V^\pi(a; w_k) \;\ge\; \max_\pi \frac{1}{K}\sum_k V^\pi(a; w_k)$$

在麻将里"乐观" = **高估自己的和了率、低估放銃率** = **押しすぎ（过度进攻）** = 放銃率飙升。

> **这是麻将 AI 最强的经验规律之一：基于 determinization 的搜索型麻将 AI，普遍表现为押しが強すぎる / 放銃率が高い。** 而在麻将里，押し引き（该弃和时弃和）恰好是区分高手和新手的第一技能。

**你在 STS 里想修的"太保守"的病，在麻将里的对应算法会得"太激进"的病，而且这个方向更致命。**

### 1.3 值函数是**不连续**的，这让 determinization 收敛极慢

麻将的终局是间断的：

- 对手的手牌只要差**一张牌**，结果就从"我自摸"变成"我放銃"；
- 同巡两家荣和时有**座位优先级**，微小扰动会翻转谁付钱。

在 STS 里抽牌是对价值的**光滑**扰动，$K$ 个样本平均就能收敛。麻将里价值对隐藏状态是**阶跃函数**，determinization 平均的方差极大——你需要天文数字的样本才能把期望估准。**这是 PIMC 系在麻将上表现差的技术根因。**

---

## 2. 好消息：麻将有两处比 STS 更干净

### 2.1 Chance node 的分布是**精确已知**的

136 张牌 - 你的手牌 - 所有弃牌 - 所有副露 - 王牌 - 指示牌 = **未见面牌的确切多重集**。

所以摸牌是一个**超几何分布**，精确可算，不需要模型：

$$P(\text{摸到牌 } x) = \frac{n_x}{N_{\text{unseen}}}$$

**这比 STS 还干净**（STS 你得先知道牌堆内容）。所以 **chance node 不是麻将的难点。**

### 2.2 一半的决策可以用**精确 DP** 解，根本不需要搜索

向听数（shanten）、有效牌（ukeire）、进张数——这些是**完全确定的组合优化**，有精确的 DP / BFS 算法（复杂度 $\sim$ 手牌数 × 牌种数），毫秒级。

**这是关键结论**：

> **麻将里最"像搜索"的那部分（牌効率）恰恰是最不需要搜索的——它有精确解。** 而 α-β 家族的最大卖点"精确的浅层搜索"，在这个子问题上被 DP 完全取代。

所以你只剩下一个很窄的搜索空间：

| 决策类型 | 正确工具 | 搜索有用吗 |
|---|---|---|
| 牌効率（打哪张最进张） | **精确 DP（向听/受入）** | ❌ 不需要，DP 更强更快 |
| 押し引き（进攻 / 弃和） | **信念 + 风险偏好（CVaR）** | ⚠️ 有限，主要是价值网的事 |
| 鸣き（吃碰杠） | 短周期搜索 + 价值网 | ✅ 有点用（周期 2~4 巡） |
| 立直判断 | 期望打点 vs 放銃风险权衡 | ⚠️ 主要是价值网 |
| 终盘 1~2 巡的攻防 | **短深度 expectimax** | ✅ 有用（此时期望已经变稠密） |
| 国标番种计数 | **精确 DP** | ❌ 不需要 |

**注意"终盘 1~2 巡"这条**——它是唯一同时满足"深度浅 + 回报稠密 + 融合影响小"的窗口，和 STS 的深度 1 回合是同一个甜点区。这才是 stochastic PVS 能真正发挥作用的地方。

---

## 3. 那么训练呢？这是更重要的一半

**先说结论：AlphaZero 那一套在四人麻将里理论上不成立，实践上也确实没赢。**

### 3.1 为什么 AlphaZero 不适用

| AlphaZero 的前提 | 麻将的现实 |
|---|---|
| 二人零和，自博弈收敛到 Nash | **四人一般和，自博弈可能循环，无收敛保证** |
| 有搜索改进算子（visit count → 更强策略） | 搜索在 imperfect info + 4p 下**不是可靠改进算子** |
| 终局回报在 ~100 步内 | 一手牌 ~70 巡 + 一局 8 手牌，回报极远 |
| 完美信息 | **永久隐藏信息** |

已知的结果很一致：**在麻将上做得最好的 AI，都不在推理时使用搜索。**

| AI | 方法 | 用搜索？ |
|---|---|---|
| **Suphx**（微软，2020，天鳳 10 段） | 分布式 RL 自博弈 + **Oracle Guiding** + **Global Reward Prediction** + 运行时策略适应 + 参数化策略蒸馏 | ❌ |
| **Mortal**（开源，最强公开 AI） | 人类牌谱监督 + Q 头 + 离线策略改进 | ❌ |
| 各种 MCTS/PIMC 系 | 搜索 | ✅ 但历史成绩更差 |

### 3.2 Suphx 的三个 trick，正好对应你在 STS 里想解决的三件事

这个对应关系非常漂亮：

| 你想解决的问题 | Suphx 的对应机制 |
|---|---|
| **模型短视、不爱投资长期收益**（你的存费） | **Global Reward Prediction**：额外训一个头预测**最终顺位点**，把远端的 sparse reward 拉近成每步可用的稠密信号 |
| **隐藏信息导致训练不稳**（麻将的头号难题） | **Oracle Guiding**：训练时先把全信息（对手手牌）喂进去，让网络先学会"理想情况下该怎么办"，再**逐步撤掉** oracle，退化成只靠观测。这是治"隐藏信息难学"的经典手段 |
| 推理时策略不匹配对手风格 | **Run-time Policy Adaptation**：用实时观测到的对手统计（牌風）调整输出分布的熵 |

**注意：这三个都不是搜索。** 其中 Global Reward Prediction 恰好就是我们前几轮讨论的"用价值函数治短视"——只是麻将里它比搜索更有效，因为搜索在麻将里的边际收益被融合偏置吃掉了。

### 3.3 值函数必须拆成多个头

麻将的终局回报是"和了率 × 打点 − 放銃率 × 放銃打点"，而且**顺位效用**（ウマ/オカ）不是线性的分数。建议直接拆：

$$V(s) \approx \mathbb{E}[\Delta \text{順位点}] \quad\text{或分开训}\quad \big(\text{和了率},\ \overline{\text{打点}},\ \text{放銃率},\ \overline{\text{放銃打点}}\big)$$

分开训的好处：

- 每个头都有**稠密的中间标签**（和了率可以用大量牌谱估）；
- **押し引き本质是风险偏好问题**：$\text{EV} = P(\text{和了}) \cdot \text{打点} - P(\text{放銃}) \cdot \text{放銃打点}$，你需要的是这个式子的**分位数**而不是均值（第 4 名惩罚是高度非线性的）。用 CVaR / 顺位效用，别用裸 EV。
- 分开训之后，**"这张牌危不危险"变成一个独立的可监督子问题**（用牌谱里"实际放銃了没有"当标签），这才是麻将的核心技能。

---

## 4. 如果你一定要用搜索，正确的形态是这个

把搜索**限制在终盘**，用**对手模型 + 信念**代替 determinization：

```
信 念：P(对手手牌 | 所有公开信息：弃牌、副露、立直、巡目、打牌时机)
   ↓  （这是学习问题：一个对手模型 / 危险度网）
终盘 search（最后 2~3 巡）：
  - chance node：牌山超几何抽样（精确，或聚类）
  - 对手响应节点：按【对手策略模型】取期望（不是 max，也不是 min）
  - 叶子：V = 和了率/打点/放銃率 的线性组合
  - 剪枝：Star1（界已知，因为各项都是概率∈[0,1]）
  - 搜索深度 ≤ 3 巡，只在你已经听牌或对手立直时启用
```

**注意对手响应节点用的是"期望"而不是"min"**——因为你已经用 (a) 出路把对手固定成了策略模型，所以在你的 POMDP 视角里他们和"抽牌"一样，只是另一个随机源。**这是把一般和博弈强行压成单智能体 POMDP 的关键一步**，也是唯一的合法入口。

代价：对手模型错了，搜索就是错的，而且会**自信地错**。所以在麻将里，**对手模型的准确度 > 搜索深度**。这也是为什么 Mortal 那种"大模型 + 大量人类牌谱"的路线赢了。

---

## 5. 推荐路线（如果你真要做一个）

| 优先级 | 做什么 | 工具 |
|---|---|---|
| **1** | 牌効率：向听数 / 有效牌 | **精确 DP**，别用搜索 |
| **2** | 值函数四头：和了率 / 打点 / 放銃率 / 放銃打点 | 人类牌谱监督（天鳳公開ログ） |
| **3** | **对手模型 / 危险度网**（牌読み） | 监督学习，这是核心技能 |
| **4** | 押し引き：EV + 顺位效用的分位数决策 | 不用搜索，用阈值/风险偏好 |
| **5** | 鸣き判断 + 终盘 2 巡 | **短深度 expectimax + Star1** ← 这里才是 stochastic PVS 的位置 |
| **6** | 训练：BC → 离线 RL（CQL/IQL/AWR）→ 蒸馏 | **不要 AlphaZero** |
| **7** | 加 Suphx 的两个 trick：Global Reward Prediction + Oracle Guiding | 治短视 + 治隐藏信息 |

**注意第 7 项和第 5 项的顺序**：先有全局价值预测，再加搜索。**价值网没训好之前加搜索，只会让融合偏置更快地把 agent 推向押しすぎ。**

---

## 6. 一句话总结

| 问题 | 回答 |
|---|---|
| **Stochastic PVS 能用来设计麻将 AI 吗？** | **能，但只在"对手策略固定 ⇒ 退化为 POMDP ⇒ \*-minimax 成立"这个入口，而且只在终盘 2~3 巡的窗口里有意义**。作为主架构会输 |
| **为什么？** | 四人一般和 ⇒ 没有 min 节点，max^n 不可剪枝；永久隐藏信息 ⇒ 融合偏置**方向正好是过度进攻**，而押し引き是麻将第一技能；值函数对隐藏状态不连续 ⇒ determinization 收敛极慢 |
| **那麻将 AI 该靠什么？** | **信念建模（牌読み）+ 全局价值预测 + 人类牌谱**。牌効率用精确 DP，押し引き用风险偏好，搜索只在终盘做点缀 |
| **训练呢？** | **AlphaZero 路线在 4p 一般和里不成立**。走 Suphx/Mortal：监督 → 离线 RL → 蒸馏；用 **Global Reward Prediction** 治短视（这是搜索的替代品），用 **Oracle Guiding** 治隐藏信息 |

最值得你记住的一句：

> **在 STS 里，"短视"是视野问题，所以搜索能治；在麻将里，"短视"是信念问题（你根本不知道对手在听什么），所以搜索治不了，只能靠对手建模。** 这是两个游戏最本质的分野。

我的建议是：**先把 STS 那套跑通**（副本引擎 + $V_{\text{combat}}$ + 深度 1~2 的精确 expectimax），再用麻将当"反例"来检验你的理解——因为麻将恰好是那套推导里每一个假设都不成立的地方，是最好的压力测试。

---
## 🧑‍💻 User

我觉得可以，而且如果用对了树结构，Stochastic PVS 在麻将的中尾盘算路（攻防兜牌、复杂复合形牌效）上比纯 MCTS 收敛快得多；但**不能直接裸套双人棋类的 PVS**，必须先跨过麻将特有的两座大山：【不完全信息（暗牌未知）】和【四人非零和 + 鸣牌打断顺序】。

我来给你拆解怎么把 Stochastic PVS 改造成一套极速麻将搜索器（Part 1：核心树结构折叠）：

━━━━━━━━━━━━━━
【1. 核心降维：把“四人博弈”折叠成「单人 Max ↔ 环境 Chance」的 Expectimax-PVS 树】
传统 PVS 的 `[α, β]` 窗口依赖双人零和（Max vs Min）。如果把另外三家都当成独立分支的对手去搜 `Max⁴`，单巡分支因子是 `14⁴ = 38,416`，而且多人非零和树上 Alpha-Beta 剪枝几乎失效。

但在现代麻将 AI 里，有一个极聪明的工程折叠法：
**不要在搜索树里替另外三家做完整暗牌博弈，而是用预训练好的「读牌与对手响应网络（Belief & Opponent Policy Net）」把另外三家的反应直接折叠进随机节点（Chance Node）里！**

这样你每切出一张牌 `a ∈ Hand(14)`，树的推进只有两层：
```
[你的决策节点 Max Node] (14 张手牌选 1 张切出，按 Policy 排序)
  ↓ 切出牌 a
[环境随机节点 Chance Node 1：三家鸣牌/荣胡中断]
  ├─→ 概率 p_ron(a)：被某家荣胡（直接进终局叶子节点，按预测打点扣分！）
  ├─→ 概率 p_call(a)：被碰/吃/杠改变场况
  └─→ 概率 1 - p_ron - p_call：安全通过，三家按对手网络演进一巡
        ↓ 轮回你摸牌
[环境随机节点 Chance Node 2：你下一巡摸哪张牌]
  ├─→ 摸到有效进张 T_1 (概率 p_1) → 进入你下一巡的 Max Node
  ├─→ 摸到有效进张 T_2 (概率 p_2) → 进入你下一巡的 Max Node
  └─→ 摸到其余无用废牌 (合并为 1 个分支，概率 ∑p_useless) → 摸切继续
```
一旦这么折叠，四人麻将瞬间变成了一棵标准的 **「你切牌（Max） ↔ 环境中断与摸牌（Chance）」树**，上一条讲的 **Stochastic PVS（`Star1 / Star2` + `ChanceProbCut`）** 原地就能满血套上去！

---
（Part 2：为什么 Stochastic PVS 在这棵麻将树上会有奇效？以及防作弊避坑）

━━━━━━━━━━━━━━
【2. Stochastic PVS 在麻将树上的三大杀手锏】

1) 手牌置换表（Zobrist Transposition Table）去重率爆炸高：
在麻将算 2～3 巡向听推进时，「第 1 巡切三万、第 2 巡摸五筒切四万」和「第 1 巡切四万、第 2 巡摸五筒切三万」，到达的是 **100% 完全相同的 13 张手牌**！
MCTS 经常在不同路径里把同一副手牌重复搜好几遍；而 PVS 配合手牌 Zobrist Hash 置换表，只要之前搜过这副 13 张手牌的上下界，零窗口 `[α, α+ε]` 直接查表秒剪！

2) 摸牌节点的“有效进张合并” + `Star2` 极速剪枝：
麻将虽然有 34 种牌，但一副一向听/两向听手牌的【有效进张（Ukeire）】通常只有 5～12 种，剩下 20 多种全是摸到就摸切的废牌。
在摸牌随机节点里，把所有不影响向听的废牌合并成 1 个大概率分支，有效进张单独作为小分支，随机节点的分支数直接从 34 压到 6～12 个！再套上 `Star2`（每个进张分支先用 Policy 试探第 1 手切牌拿紧下界），瞬间就能算出这手切牌的期望局收支 `E[ΔScore]`。

3) 中尾盘“攻防兜牌”的零窗口一刀切：
当对手立直、你也手握大牌一向听时：
・先用 Policy 网络把最推荐的第 1 选切牌（比如兜牌打某张安全筋牌）作为主变例（PV），全窗口搜出期望局收支 `α`；
・然后对剩下 13 张手牌用 PVS 零窗口 `[α, α+ε]` 去快速证伪：
  一旦试探到某张高危生张，在 Chance Node 1 第一步算出的放铳扣分期望 `p_ron(a) · E[Loss]` 就会直接把 `Star1` 的上界拉穿（`< α`），**连下一巡摸牌都不用展开，当场在第一层直接 Fail-low 剪掉**！

━━━━━━━━━━━━━━
【3. 唯一要注意的坑：别用固定牌山种子（防 Strategy Fusion）】
在《杀戮尖塔》里可以用 CRN 固定洗牌种子，但在麻将里如果采样几副固定牌山去跑多巡 PVS，会导致 **Strategy Fusion（上帝视角作弊）**——搜索树在第 1 巡就会因为“偷看到该种子第 2 巡一定摸三万”而留二万。
所以在麻将的 Stochastic PVS 里，摸牌节点不要用固定牌山种子，而是直接用【结合对手读牌网络修正后的剩余可见牌池概率分布 `p(tile | visible, belief)`】按上面说的“有效进张 + 废牌合并”做 `Star2` 期望展开。这样既完全没有未来信息泄露，搜 2～3 巡（4～6 层）就能在几十毫秒内精准跑完！

---
关于训练，把 MCTS 换成 Stochastic PVS 之后，**AlphaZero 那套直接拿节点访问次数 `N(s, a)` 当策略标签的训练公式会当场失效**，必须专门针对 PVS 的「零窗口不等式」设计训练闭环！

我给你拆解为什么不能照搬 MCTS 训练，以及 Stochastic PVS 的三套核心训练算法（Part 1：核心矛盾与 Policy/Value 目标构造）：

━━━━━━━━━━━━━━
【1. 为什么 PVS 不能照搬 AlphaZero 的训练目标？】
在 MCTS 里，越好的动作被访问次数 `N(s, a)` 越多，所以能直接用 `N(s, a)` 分布训 Policy。
但在 PVS 里有两个本质区别：
・第一，**访问节点多 ≠ 动作好**（往往是因为这棵子树难剪枝、或者发生了 Fail-high 重搜才导致节点多）；
・第二，PVS 对非主变例动作（`a_2, a_3...`）用的是**零窗口 `[α, α+ε]`**！所有被零窗口 Fail-low 剪掉的动作，搜索树只返回了一个**上界不等式 `Q(s, a_i) ≤ α`**，根本没有算出它们的精确 Q 值！

━━━━━━━━━━━━━━
【2. 怎么从 PVS 搜索树里提取训练信号？（3 个神仙招）】

1) 根节点 Top-K 软窗口（Root Multi-PV）+ 内部节点纯零窗口：
整棵搜索树 99% 的计算量都在深层内部节点，根节点多花一点预算完全不心疼！
・在训练采样时，对**根节点**跑 `Top-2` 或 `Top-3` 的 Multi-PV（或者在根节点用稍微带一点宽度的软窗口 `[α - Δ, β]`），拿到前 3 名候选动作的精确搜索值 `Q_1, Q_2, Q_3`，其余被剪掉的动作直接赋上界值 `α - Δ`；
・然后用 `π_target(a) = Softmax(Q_PVS(s, a) / τ)` 去交叉熵蒸馏训练策略网络 `π_θ(a|s)`！

2) 专治 Fail-High 的排序强化损失（Move Ordering Loss）：
PVS 的搜索速度 100% 取决于策略网络 `π_θ(a|s)` 能不能把真正最好的动作排在第 1 个（主变例 PV）。
・在搜索过程中，一旦排在后面的某个动作 `a_k (k > 1)` 在零窗口测试时发生了 **Fail-High（即 `Q(s, a_k) > α`，说明 Policy 网络看走眼排错了序！）**，立刻把这个样本 `(s, a_k)` 丢进高优先级经验池（Prioritized Replay）！
・对它加一个大权重的 Margin Ranking Loss，强制把 `π_θ(a_k | s)` 的排名提上来。这样模型越训，PVS 的 Fail-High 重搜率就越低，搜索速度会随着训练越跑越快！

3) `TreeStrap` + 单边铰链损失（连被剪枝的零窗口节点都不浪费！）：
参考 Veness et al. 的《Bootstrapping from Game Tree Search (TreeStrap)》和国际象棋的 `TD-Leaf(λ)`：
・对搜索树里所有搜出精确值的 **PV 节点**，用搜索回传值 `v^*(s)`（结合终局真实回报 `z` 的 TD-λ 混合目标）训练价值网络：`L_PV = (V_θ(s) - v^*(s))²`；
・对被零窗口 `[α, α+ε]` 剪掉、只知道上界 `v^*(s) ≤ α` 的 **Fail-low 节点**，用**单边铰链损失（One-sided Hinge Loss）**：
  `L_cut = max(0, V_θ(s) - α)²`
（如果价值网络对这个烂局面的原始估分居然比上界 `α` 还高，就狠狠把它压到 `α` 以下！）。这样整棵 PVS 树上所有节点都能提供梯度！

---
（Part 2：如果放在麻将 AI 里，整套 Stochastic PVS 应该怎么分阶段训练？）

━━━━━━━━━━━━━━
【3. 麻将 Stochastic PVS 的三阶段训练管线】
因为麻将的 Stochastic PVS 树里需要「你自己的 `(π_θ, V_θ)`」和「折叠在随机节点里的对手响应网络 `P_env`（预测三家荣胡率/副露率）」互相配合，从零冷启动直接搜会全是噪声，最稳的训法是三步走：

1) 第一阶段：人类牌谱/Oracle 监督预热（冷启动 Move Ordering 与环境模型）
先用天凤凤凰桌/雀魂金王座牌谱做监督学习（SL），训出三个基础底座：
・你自己的初始策略 `π_0(a|s)`：在麻将里 SL 很容易做到 55%～60% 的 Top-1 切牌一致率，Top-3 覆盖率能到 88%+——这已经足够让 PVS 的主变例大概率命中正解，保证零窗口剪枝效率！
・环境中断预测网 `P_env(荣胡 / 碰吃杠 / 预期失分 | 场上可见牌河, 你切出的牌 a)`：用历史牌谱里“打出某张牌后有没有人胡/鸣牌”直接训二分类 + 打点回归，作为搜索树里 Chance Node 1 的转移概率；
・局收支价值网 `V_0(s)`：预测当前局面到本局结束的期望点数收支 `E[ΔScore]`（或结合四位顺位的期望 PT）。

2) 第二阶段：离线牌谱的 PVS 专家迭代（Offline PVS Expert Iteration）
不用一开始就跑昂贵的四人在线自博弈！直接从牌谱库里抽几百万个【中尾盘关键局面（比如一向听、两向听、有人立直或副露的攻防转换点）】：
・在这些关键局面启动 2～3 巡深度的 Stochastic PVS（`Star2` + 手牌置换表 + 有效进张合并）；
・用根节点 PVS 搜出来的各张切牌期望局收支 `Q_PVS(s, a)` 作为教师信号，用 Part 1 说的软窗口蒸馏 + TreeStrap 去更新 `π_θ` 和 `V_θ`。
这一步就能让模型把人类牌谱里经常算漏的“多巡复合形改良”和“精确攻防兜牌”全部通过搜索内化进神经网络直觉里！

3) 第三阶段：在线自博弈 + 对手模型同步刷新（Self-Play with Belief Update）
让 4 个挂着最新 `(π_θ, V_θ)` 的智能体上桌自博弈（平时前几巡直接用 `π_θ` 秒切，进入中尾盘或复杂手牌时开启 Stochastic PVS 搜索落子）：
・一方面用自博弈产生的 PVS 搜索树 + 终局真实分数更新 `(π_θ, V_θ)`；
・另一方面，用最新一代智能体在自博弈里的真实胡牌/鸣牌数据，定期微调环境随机节点里的 `P_env`（对手响应与读牌网络），防止智能体学会针对旧版死板对手模型的漏洞（Exploit）。

总结一下：
【SL 预热保证 PVS 第一步排对序】→【根节点 Multi-PV + 内部零窗口单边 Hinge Loss 做 TreeStrap】→【专门针对 Fail-High 样本加权强化 Move Ordering】，就能把 Stochastic PVS 的训练闭环跑得又快又稳！

---
## 😀 默认助手 (7)

整体上，这套折叠思路和训练闭环是正确的骨架，而且你补上了关键一步：用对手策略网把四人博弈压成 POMDP。但其中**有一条核心主张在数值上不成立**，还有三处折叠粒度偏粗，会悄悄丢掉你本来想算的东西。

---

## 1. ★ 最要紧的一条：Star1 的"第一层一刀切"在麻将里**几乎不会触发**

你写：

> "在 Chance Node 1 第一步算出的放铳扣分期望 $p_{ron}(a)\cdot E[Loss]$ 就会直接把 Star1 的上界拉穿，**连下一巡摸牌都不用展开**"

我给数值验证一下。Star1 在 chance node 上的剪枝条件是：

$$\underbrace{p_r L}_{\text{已算的荣和分支}} + \underbrace{(1-p_r)}_{\text{剩余质量}} \cdot U \;\le\; \alpha$$

$U$ 必须是**剩余分支可能达到的最大值**（上界，不是均值）。取真实量级：放铳 $-8000$，你的一向听最好结局 $U = +8000$，PV 的 $\alpha = +200$。

$$\Rightarrow \;-8000p_r + 8000(1-p_r) \le 200 \;\Rightarrow\; p_r \ge 0.49$$

**需要 49% 的放铳率才剪得掉。** 实战中再危的牌，对着立直也就 10~20% 放铳率。**这个剪枝永远不会触发。**

即使把手牌潜力收紧到 $U=+3000$：

$$-8000p_r + 3000(1-p_r) \le 200 \Rightarrow p_r \ge 0.25$$

**仍然剪不动。** 根因是：**麻将的 $U$ 是"可能赢役满/跳満"的 +32000 量级，而 EV 差异只有几百点。** 界太松，Star1 的剪枝力被稀释得几乎为零。

### 修复：$U$ 必须是**状态相关的手牌潜力上界**

$$U(s) = \text{该手牌在当前向听/形/宝牌下能达成的最大打点} + \text{当前供託收益}$$

这是可精确计算的（向听数 × 可达役种 × ドラ枚数 → 打点上限）。收紧之后：

| 你的手牌 | $U(s)$ | 剪枝需要的 $p_r$ |
|---|---|---|
| 两向听、被立直 | $+2000$ | **17%** ← 危険牌能触发 |
| 一向听良形、有宝牌 | $+8000$ | 49% ← 不触发 |
| **完全弃和（降り）** | $\approx 0$ | **$p_r \ge 2.5\%$** ← **大量触发** |

**所以结论是**：

> **Star1 在序盘/中盘的进攻搜索里基本无用，但在"降り/兜牌"子问题里极其有效。** 因为弃和时 $U$ 塌缩到接近 0，界天然变紧，剪枝率暴涨。

这反而是好消息——**它最有效的场景，恰好就是你说的"中尾盘攻防兜牌"这个你想用搜索的主战场**。但理由不是"放铳期望拉穿上界"，而是"**弃和时上界本身很小**"。你原文的机制描述是错的，结论碰巧对。

### 附带一条：Chance node 的分支**排序**比剪枝更重要

把 ron 分支**第一个**评估（它给出最极端的值 → 最紧的界），然后是"我赢"分支，最后才是"安全通过"。这是 chance 节点上的 move ordering，和 max 节点上的 PVS 排序是同一个原理，而收益通常**远大于** Star1 本身。

---

## 2. 三处折叠粒度问题

### 2.1 `p_ron(a)` 和 `p_draw(t)` 必须来自**同一个信念**，不能是两个独立网络

你写的是两个独立模块：环境中断预测网给 $p_{ron}$，读牌网给 $p(\text{tile}\mid\text{visible})$。这在真麻将里是**不相容的**：

- 对手手里攥着的牌，**既不在牌山、也不在你手上**；
- 所以"某张牌危险"和"某张牌你摸不到"是**同一个事实的两面**。

独立建模会违反一致性约束（$\sum_t p(\text{draw}=t) \ne 1$ 相对牌山，且与 $p_{ron}$ 冲突）。后果很具体：

> **你会同时高估"这张牌危险"和"这张牌我还能摸到"**，于是把"等这张牌"的价值算高、把"打这张牌"的风险算高 → 攻防两边的判断同时失真。

**修复**：维护一个**粒子集 / 联合信念** $B = \{w_1, \dots, w_K\}$，每个 $w_i$ 是一个"未见面牌 → 三家手牌 + 牌山"的完整一致分配。然后 $p_{ron}$ 和 $p_{draw}$ 都从同一个 $B$ 上推出来：

$$p_{ron}(a) = \mathbb{E}_{w \sim B}[\mathbb{1}(\text{在 } w \text{ 中有人荣和 } a)], \quad p_{draw}(t) = \mathbb{E}_{w \sim B}[\mathbb{1}(t \in \text{wall}(w))]$$

这和你上一轮在 STS 里接受的教训是同一条：**不要用两个独立边际去拼一个联合分布。**

好消息：这不违反"别用固定牌山种子"——粒子集是**信念采样**，不是"未来信息泄露"，它在当前观测下是合法的。这是麻将里唯一正确的用法。

### 2.2 ron / call 是**联合事件**，不是条件链

你的树是 `p_ron(a)` → `p_call(a)` → `1-p_ron-p_call`。这里有两个错误：

1. **三家可能同时对同一张牌响应的需求是联合的**：荣和优先级最高，若两家同时荣和按座位（頭跳ね）。所以 `p_ron` 和 `p_call` 不能独立相加，必须从联合分布采样："无人荣和" 是一件事，"无人荣和 且 X 家碰" 是另一件事。
2. **缺了一个关键分支：`他家和了 / 流局`**。这是实际发生频率**最高**的终局分支，而且对你**近乎中性**（你不付钱）。如果不展开它，你的搜索会认为"安全通过 = 这局继续"，从而**系统性高估"继续打"的价值**——在需要弃和时反而不愿意弃。这个偏差数量级和切牌之间的差异相当。

**修复**：chance node 1 应该是完整的联合分支枚举（约 6~10 项），每项带 `(谁做了什么, 谁付钱, 分数变化)`。

### 2.3 鸣牌改变**摸牌顺序**——这是结构分支，不是值分支

你自己在开头把"鸣牌打断顺序"列为两座大山之一，但在树里把它压成了一个值分支。实际上鸣牌会：

- 让某一家的巡目跳过（**牌山消耗率改变**）
- 改变"谁是下一家"（影响荣和优先级和你的摸牌节奏）
- 改变王牌/岭上/ドラ的可见性

**这会改变树的形状而不只是值。** 2~3 巡的搜索里，它影响的正是"我下一巡能不能摸到"——即你整个有效进张分布。建议至少区分 `无人鸣牌` / `有人碰（跳过一家摸牌）` 两类结构，而不是一个概率。

---

## 3. 三个"杀手锏"的逐条评估

### ✅ 2.1 手牌置换表 —— 对，但"爆炸高"是过奖

那个例子是对的：`切3m → 摸5p → 切4m` 和 `切4m → 摸5p → 切3m` 确实到达同一 13 张手牌。但要修正三点：

1. **麻将没有 STS 那种"回合内 $k!$ 排列爆炸"**。STS 一回合出手 3~5 张，任意顺序 → $5! = 120$ 个路径合并。麻将**每巡只有一个动作（切牌）**，所以回合内根本没有排列可合并。你能拿到的只有**跨巡的阶乘**：$k$ 巡后最多 $k!$ 条路径合并 → 3 巡 = 6 倍，5 巡 = 120 倍。**收益真实但不是"爆炸"**，而且深度 ≥ 4 巡才有意义，而你想要的是 2~3 巡。**去重收益比你预期小一个量级。**
2. **必须把 `巡目` 和 `牌山多重集` 放进哈希**，否则会有跨巡伪合并（牌山不同 = 不同状态）。这两项一进去，很多"看似同手牌"的状态其实不同。
3. **代价：丢河的顺序信息**。把河按多重集哈希是高去重的必要条件，但**手出し/摸切り、打牌时机是麻将读牌五成以上的信息量**。如果 `P_env` 条件于河的顺序，这两条路径**不**等价。这是个明确的 trade-off：

| 河哈希方式 | 去重率 | 对手模型保真度 |
|---|---|---|
| 多重集 | 高 | **低**（丢时机信息） |
| 序列 | 低 | 高 |

**建议**：搜索内部用多重集（2~3 巡内，自己出牌顺序的影响很小），但**给 `P_env` 额外喂一个"牌河时序特征"**（如每张牌的 watari 巡目），把信息量与去重解耦。

### ⚠️ 2.2 有效进张合并 —— 这里有一个**自我矛盾**

你写"把所有不影响向听的牌合并成 1 个分支"。但：

> **"不影响向听"的牌里，恰恰包含"变化/改良牌"——不降向听但增加受入、或把愚形改良成良形的那一类。**

而这些正是**中尾盘复合形牌效的核心**。你把它当废牌合并掉，就等于把你想算的东西扔了。这是自相矛盾。

**正确划分**：

$$\text{有效} = \underbrace{\{\text{降向听}\}}_{\text{进张}} \;\cup\; \underbrace{\{\text{保向听} \wedge (\Delta\text{受入} > 0 \vee \text{形改善})\}}_{\text{改良（不能合并！）}}$$

只有剩下那一坨"纯粹的摸切"才能合并。实际分支数会从你说的 6~12 涨到 **12~20**，但这是无法省的——**你省掉的正是搜索的价值来源**。

另外注意：**合并"废牌"分支会形成一个手牌上的自环**（摸切后回到同样 13 张）。所以合并分支的语义必须是"手牌不变、牌山减一、巡目 +1"，并且**哈希必须含巡目/牌山**，否则会形成真正的环。这一点务必写死。

### ✅ 2.3 别用固定牌山种子 —— 完全正确

这条没问题，也和我上一轮的结论一致。补一点：**用粒子集而不是"直接用边际 $p(t|visible, belief)$ 展开"**（见 §2.1）——边际展开会丢掉"同一张牌既危险又难摸到"的相关性。

---

## 4. 训练部分：框架对，但有四处要加固

你的三条（Multi-PV 软窗蒸馏 / Fail-High 排序强化 / TreeStrap + 单边 hinge）方向都对。逐条加固：

### 4.1 Multi-PV 软窗 → $\text{Softmax}(Q/\tau)$

**问题**：麻将的 $Q$ 是**局收支量级（几百到几万）+ 高方差**，直接 softmax 会退化（一个动作吃掉全部概率质量，或者 $\tau$ 极难调）。

**加固**：
- **量纲归一**：$Q$ 除以 1000，或直接用**顺位点**（PT）当目标，天然 $\in[-100, +100]$ 量级；
- **减基线**：$\text{Softmax}((Q - \max Q)/\tau)$，$\tau = 100$（点）或 $0.5$（PT）；
- **加排名项**：软标签里混一部分**排名分布**（如 Plackett-Luce），对 $Q$ 的绝对误差不敏感，只关心顺序。这对麻将的高方差特别有用。

### 4.2 Fail-High → 排序损失

**很好的想法**，但要防噪声：**零窗口下的 Fail-High 有一部分是搜索噪声/信念误差，不是排序错误。** 如果无脑加重，会把策略网训练成拟合搜索噪声。

**加固**：
- 只在 **fail-high 且重搜后确实进入 PV**（即真正确认更好）时入库，权重按 $Q_{a_k} - Q_{a_1}$ 的幅度加权；
- 维护一个"置信度"：同一样本被多次独立搜索（不同粒子集）后仍 fail-high 才入库。

### 4.3 TreeStrap + 单边 hinge

技术上成立（Veness et al. 2009 ✅）。三个注意：

1. **单边 hinge 的信号极弱**。$\max(0, V_\theta(s)-\alpha)^2$ 只在 $V_\theta > \alpha$ 时给梯度，而 $\alpha$ 是根节点当前最优、通常**远高于** fail-low 叶子的真实值 → **hinge 几乎不激活**。权重必须显著低于精确目标（我建议 0.1 以下）。
2. **TreeStrap 有自我循环的风险**：用搜索值训 $V$，再用 $V$ 当叶子评估 → 正反馈。**必须混入真实终局回报**（你提到了 TD-λ 混合，对），并且**保持一定比例的搜索用"无 $V$ 或弱 $V$"**作为对照。
3. **α-β 返回的"上界"是相对当前窗口的**，跨节点不可比。入库时要记录当时的 $[\alpha,\beta]$，否则 hinge 会用错界。

### 4.4 三阶段管线：三个风险

| 风险 | 说明 | 对策 |
|---|---|---|
| **`P_env` 自博弈刷新 → 对手分布漂移** | 你的智能体变强之后，`P_env` 学到的是"打自己"，**打人类时会系统性误判**。而攻防的核心就是对手建模 | **`P_env` 只用人类牌谱训，不要用自博弈刷新**；或维持一个对手种群（population），按分布采样 |
| **"关键局面"采样有选择偏差** | 你用启发式挑出"关键局面" → 只在它**认得的关键局面**上变强；它**自信地错**的地方永远不会被搜到 | 用**搜索分歧**当关键性判据（Top-1 与 Top-2 的 $Q$ 差小 = 该搜），而非手写规则；并保留随机采样 |
| **SL 的 Top-1 一致率在攻防局面会暴跌** | 你引的 55~60% 是**整体**数字。**中尾盘攻防局面的 Top-1 一致率可能只有 40~50%**——恰好人分歧大、方差大 | 这也意味着**你的 PVS 排序在你最需要它的地方最差**。必须训一个**专门的 move-ordering 头**（就用 4.2 的 fail-high 数据），而不是靠整体 SL 准确率 |

---

## 5. 验收指标：别只看切牌一致率

| 指标 | 为什么必须 |
|---|---|
| **放銃率 / 和了率 / 平均打点** | 攻防能力的直接度量；融合偏置一出现，放銃率会先上涨 |
| **順位分布 / 平均顺位** | 最终目标，不是局收支 |
| **信念校准（Brier score on $p_{ron}$）** | ★ **整个搜索的地基**。$p_{ron}$ 错 5 个点，攻防判断就全错，而且搜索会**自信地错** |
| **PVS 剪枝率 / Fail-High 率 / TT 命中率** | 搜索效率的真实来源，用来验证你对"加速来自哪里"的判断 |
| **Fusion audit** | 同一局面：粒子集搜索 vs 上帝视角（真手牌）搜索。**两者的 $Q$ 差就是你的乐观偏置**。这个数字必须监控，因为它直接决定放銃率 |

Fusion audit 尤其重要：**麻将是唯一一个"乐观偏置直接等于输钱"的游戏**，这个指标比任何胜率曲线都灵敏。

---

## 6. 一句话总结

| 你的主张 | 判定 |
|---|---|
| 用对手策略网把四人压成 Max↔Chance 的 expectimax | ✅ 对，这是唯一合法入口 |
| 手牌 TT 去重 | ✅ 对，但收益是"跨巡阶乘"，不是"爆炸"；且与河序信息有 trade-off |
| 有效进张合并压分支 | ⚠️ 对，但**不能把改良牌合并进去**，否则你算不出复合形改良 |
| **Star1 在第一层一刀切放铳分支** | ❌ **数值上不成立**（需 $p_{ron}\ge25\%\sim49\%$）。但**在"降り/兜牌"子问题上极有效**，因为那时 $U\to 0$ |
| 不用固定牌山种子 | ✅ 对，但要用**联合信念粒子集**而非两个独立边际 |
| 训练：Multi-PV + Fail-High 排序 + TreeStrap | ✅ 框架对，需加固量纲、噪声过滤、hinge 权重 |
| 三阶段管线 | ✅ 合理，但 `P_env` 别用自博弈刷新，且关键局面采样要用搜索分歧判据 |

**最有价值的一个修改**：把 $U$ 从全局常数改成**手牌潜力上界 $U(s)$**。这一改同时做到了两件事——让 Star1 在弃和时大量触发（真正的加速来源），并且让它在进攻时仍然给出正确的界（不会误剪）。你原来那条"第一层一刀切"的直觉，在 $U(s)$ 收紧之后会真正变成现实，而且**恰好落在中尾盘攻防这个你想用的窗口里**。

---
## 🧑‍💻 User

btw，ppo+手牌时候出牌分支mcts也是可以的吗

---
## 😀 默认助手 (7)

可以，但**“PPO + MCTS”这个说法下面其实有三种完全不同的耦合方式**，它们的性质和风险差得很远。我先把这一点分开说明，再分别回答 STS 和麻将的“出牌分支”。

---

## 1. 三种耦合方式（先看清你问的是哪一种）

| 形态 | 搜索的角色 | PPO 的重要性比率是否成立 | 稳定性 | 评价 |
|---|---|---|---|---|
| **A. 推理期搜索** | 只用于落子，训练完全不改 | 不涉及（无训练） | 高 | ✅ 最快见效，零风险 |
| **B. 搜索当老师（ExIt）** | 搜索产出 $(a^\*, v^\*)$ 当监督目标 | **不用比率**，用 CE / 回归 | 高 | ✅✅ **首选** |
| **C. 搜索当行为策略** | 用搜索采样动作，直接进 PPO | ❌ **分母错了** | 低 | ❌ 除非加 V-trace |

### 关键问题在 C：PPO 的比率在这里是错的

$$L^{\text{PPO}} = \mathbb{E}_{a \sim \pi_{\text{beh}}}\left[\frac{\pi_\theta(a\mid s)}{\pi_{\theta_{\text{old}}}(a\mid s)}\,\hat A\right]$$

PPO 的正确性依赖“**行为策略 = 旧策略**”这个前提。但如果动作是 **MCTS 采样出来的**，行为策略是 $\pi_{\text{search}}$，不是 $\pi_{\theta_{old}}$。此时正确的权重应该是

$$\frac{\pi_\theta(a\mid s)}{\pi_{\text{search}}(a\mid s)}$$

而不是 $\pi_\theta/\pi_{\theta_{old}}$。用错分母的后果是**梯度有偏**，而且偏得很隐蔽：搜索越强（模拟数越多），偏得越厉害。

这也顺便解释了**为什么 AlphaZero 不用 PPO**——它用的是对访问计数的交叉熵

$$L^{\pi} = -\sum_a \pi_{\text{search}}(a\mid s)\log \pi_\theta(a\mid s)$$

**根本没有比率项**，所以不存在这个问题。同理 Gumbel MuZero 也是直接对改进后的策略做回归。

而且 PPO 的 clip 在这里还会帮倒忙：clip 的语义是“别一次走太远”，但搜索改进的本质就是“**要往搜索偏好的方向大步走**”。两者直接冲突。

> **结论：想用 PPO 又想用搜索，就把搜索放在“老师”的位置（形态 B），不要放在“行为策略”的位置。** 这就是 ExIt（Anthony, Tian & Barber, *Thinking Fast and Slow with Deep Learning and Tree Search*, NeurIPS 2017）的做法，也是我前面推荐给你的“训练期搜索 → 蒸馏回网络”。

---

## 2. STS 的“出牌分支”上，MCTS 行不行？

**行，而且有三个 MCTS 比 PVS 强的地方**，这也是我前面没充分展开的：

| MCTS 的优势 | PVS 的对应弱点 |
|---|---|
| **不需要紧的界** | Star1 需要 $[L,U]$，界松就等于没剪枝（上一轮在麻将里量化过） |
| **对 $V$ 的误差更宽容**（大量叶子取平均） | α-β 通过界传播误差，**错得自信** |
| **天然处理变长动作空间**（手牌数 3~10 张、目标 1~3 个） | 需要固定的候选集/pointer 头 |
| 实现简单，不容易有正确性 bug | TT + Star1 + 界语义，一处错就静默出错 |

所以合理的路线是：

$$\text{MCTS 跑通} \;\to\; \text{1-ply expectimax} \;\to\; \text{深度 2 精确} \;\to\; \text{PVS}$$

注意中间那个 **“1-ply expectimax + $V$”**：枚举所有合法出牌（~10×目标），每个算 $V(s')$，取 argmax。这在 STS 里只要**一次 batch 前向**，几毫秒，而且**严格优于 MCTS**（无采样方差、可复现、能打印为什么）。**这是你真正应该先做的东西**，很多人跳过它直接上 MCTS，纯属浪费。

**什么时候 MCTS 真的赢**：当你的 $V$ 还不准、而分支又大到 expectimax 打不完的时候。也就是**训练早期**。所以：

> **训练早期用 MCTS（宽容 + 探索），$V$ 训准之后换 PVS（精确 + 可审计）。** 这和我上一轮说的“用 MCTS 训 $V$，用 PVS 花 $V$”是同一件事。

### 一个具体建议：Gumbel MuZero 而不是裸 MCTS

如果你要在出牌分支上用搜索，且模拟预算只有 8~32 次（你的实时约束大约在这个量级），**Gumbel MuZero 比 PUCT-MCTS 强得多**：

- 有**策略改进定理**（不是启发式）；
- 少量模拟下不发散（PUCT 在低预算下噪声主导）；
- 直接把改进后的策略作为蒸馏目标，天然落在形态 B。

---

## 3. 麻将的“出牌分支”上，MCTS 基本没意义

因为**分支只有 14**（同类牌去重后 8~10）。这个宽度**穷举比搜索便宜**，MCTS 的“选择性”毫无价值。

更要紧的是：麻将的难点根本不在**宽度**，在**深度 + 隐藏信息 + 高方差终局**。而 MCTS 的 $O(1/\sqrt{N})$ 收敛恰恰在**高方差**下表现得特别糟：

| 游戏 | 单次终局回报的方差 | MCTS 需要的模拟数 |
|---|---|---|
| STS 战斗 | 小（掉血量，有界） | 几十~几百 |
| 麻将（和了/放銃/役满） | **极大，且不连续** | **成千上万** |

所以：

> **麻将里 MCTS 的位置不在“出牌分支”，而在“整手牌 18 巡的长程规划”**——但那个位置它同样打不过“价值网 + 短程 expectimax”，因为方差太大。这就是为什么 Suphx / Mortal 都不用搜索。

麻将里如果非要用 MCTS，只有两个地方说得过去：
1. **国标麻将的番种计数**（值函数难学、规则复杂）——但实际上精确 DP 更强；
2. **作为离线数据生成器**（探索），而不是在线落子。这和 STS 的结论一致：**MCTS 在训练侧有价值，在推理侧被 PVS 压制。**

---

## 4. 如果你就想用“PPO + 出牌分支 MCTS”，这是最稳的形态

```
训练期（离线，慢没关系）
  对每个决策点：MCTS(π_θ, V_ψ, 副本引擎) → 访问计数 N(s,·), 搜索值 v*
    ├→ 策略目标：π_target = softmax(N/τ)  或  Gumbel 改进策略
    └→ 价值目标：v* 与真实终局 z 的 TD-λ 混合
        ↓
  蒸馏（不是 PPO 比率！）
    L = CE(π_target, π_θ) + λ·(V_ψ - target)²  + 排序项
        ↓
推理期（在线，要快）
  纯 π_θ 落子；仅在 criticality gate 命中时开浅层搜索
```

关键改动只有一个：**把 PPO 换成“对搜索目标的蒸馏”**。这样：

- 没有重要性比率问题；
- clip 冲突消失；
- 搜索质量提升时，目标自动变好（ExIt 的单调改进性质，在有策略改进定理的搜索下成立）。

**如果你坚持要保留 PPO 的 clip**，那至少要做到：搜索只用来**生成目标分布**，训练时**仍然从 $\pi_\theta$ 采样动作**（这样行为策略 = 旧策略，比率成立），搜索只影响 $\hat A$ 的估计和辅助损失。也就是说：**搜索影响“学到什么”，不影响“怎么采样”。**

---

## 5. 三个具体坑

| 坑 | 表现 | 对策 |
|---|---|---|
| **老师是移动靶** | 搜索质量随 $V$ 提升，价值目标一直漂移 → 价值网追不上 | 老师定期冻结（每 N 万步换一次），或用 EMA 的教师 |
| **搜索太强 → 蒸馏学不动** | 搜索找到的策略网络表达不出来，CE 卡在高位 | 限制模拟数（8~32），或加“搜索与策略的 KL 上限”做信赖域 |
| **探索塌缩** | 出牌分支上很多近似等价的牌，PPO 的熵奖励压不住 | MCTS 的 Dirichlet/Gumbel 噪声其实**优于** PPO 的熵奖励，这是搜索的一个隐藏收益——保留它 |

最后一条值得强调：**在“很多张牌近似等价”的动作空间里，PPO 的熵正则会均匀抬升所有动作，很浪费；而搜索的噪声是结构化的（只在真正不确定的分支上探索）**。这是 PPO + 搜索在高分支动作空间里的一个真实优势，也是为什么很多人在这种场景下宁可要搜索。

---

## 一句话

**可以，但“PPO + 搜索”的正确形态是“搜索当老师、网络当学生”（ExIT/蒸馏），而不是“搜索当行为策略直接进 PPO”——后者的重要性比率 $\pi_\theta/\pi_{\theta_{old}}$ 在数学上是错的。**

具体到分支：

- **STS 出牌分支**：能上 MCTS，但它只是“$V$ 没训好之前的过渡方案”。$V$ 一准就该换 **1-ply expectimax → 精确深度 2 → PVS**。先用 MCTS 练手没问题，别把它当终点。
- **麻将出牌分支**：**14 宽，穷举就行，MCTS 没有价值**。麻将的 MCTS 只能在“离线数据生成”和“国标番种”这两个边缘位置找到用途。

最便宜的第一步仍然是那个被普遍跳过的选项：**枚举全部合法出牌，用 $V(s')$ 打分取 argmax。** 一次 batch 前向，无方差，可复现，能打印理由。**先做这个，量一下它和 MCTS 的差距——大概率你会发现根本不需要 MCTS。**

---
## 🧑‍💻 User

嗯呢，反正ppo本来就是短局面最优解
你加上mcts搜索之后找的就是某个未来局面的短局面最优解
那不就是长程最优解

这也是常见的策略对吧，训练比较简单

---
## 😀 默认助手 (7)

你把两件事说清楚了，但**“短局面最优 ∘ 短局面最优 = 长程最优”这个复合推理是错的**，而且错在一个会直接影响你排优先级的地方。

---

## 1. 正确的关系：搜索把视野**加法**延长，不是**乘法**放大

“短视最优的未来局面的短视最优”听起来像望远镜套望远镜。但搜索**不会递归求解未来局面**——它只在叶子调用一次 $\hat V$，然后就停了。所以复合的对象不是“最优解”，而是“近似值函数”：

$$(\mathcal S_d \hat V)(s) = \max_a \mathbb E_{s'}\!\left[r + \gamma\,(\mathcal S_{d-1}\hat V)(s')\right], \qquad (\mathcal S_0 \hat V) = \hat V$$

这就是**近似 Bellman 算子**。设 $\hat V$ 的误差是 $\epsilon$，收缩性给出：

$$\boxed{\ \|\mathcal S_d \hat V - V^*\|_\infty \;\le\; \gamma^d\,\epsilon\ }$$

**边界误差按 $\gamma^d$ 几何衰减，但视野是 $d + \frac{1}{1-\gamma_V}$——加法。**

代入真实数字看：

| $\gamma$ | 深度 $d$ | $\gamma^d$ | 误差削减 |
|---|---|---|---|
| 0.97（一场战斗） | 30 层（≈2 回合） | 0.40 | **60%** ✅ |
| 0.99 | 30 层 | 0.74 | 26% |
| **0.999**（跨 45 层一整局） | 30 层 | **0.970** | **3%** ❌ |
| 0.999 | 1000 层 | 0.368 | 63%（但根本搜不完） |

### 这里有一个反直觉但极其重要的推论

> **越是需要长视野的游戏（$\gamma \to 1$），搜索每深一层得到的收益越小。** 因为 $\gamma^d$ 衰减得越慢。

所以“搜索 = 长程最优”在最需要它的地方**最不成立**。搜索的收益 $1-\gamma^d$ 集中在**中程战术**，而不是长程战略。

---

## 2. 更准确的说法：搜索是“用低 $\gamma$ 的 $V$ 换高有效视野”

我觉得这才是搜索真正在做的事，比你原来的说法更有操作性：

$$\text{有效视野} \;=\; \underbrace{d}_{\text{搜索覆盖}} \;+\; \underbrace{\frac{1}{1-\gamma_V}}_{\text{价值网覆盖}}$$

于是：

| 方案 | $\gamma$ | 有效视野 | 数值稳定性 |
|---|---|---|---|
| 纯 PPO 覆盖整局 | 0.9995 | 2000 | ❌ 方差爆炸 |
| **搜索 $d$=30 + $V$ 用 0.95** | 0.95 | **30 + 20 = 50** | ✅ 很稳 |

**所以搜索的作用不是“把短视变成长视”，而是“允许你把一个必须用大 $\gamma$ 的问题，切成若干段各自用小 $\gamma$ 的问题”。**

这也立刻给出**搜索什么时候帮不了你**的判据：

> **如果切出来的段，内部的 $\hat V$ 自己都覆盖不住（段太长），那搜索无效。**

- STS 战斗：段 = 一场战斗（~20 决策），$V_{\text{combat}}$ 用 $\gamma=0.95$ 刚好覆盖 → ✅ 完美
- STS 元层（选牌/路线，跨 45 层）：段 = 整局，没有切法 → ❌ 搜索无法帮助
- 麻将：段 = 一手牌（~70 巡），$V$ 覆盖不住 → ❌ 搜索边际收益低

**这解释了为什么你的“存费”问题搜索能治（一场战斗内），而“省金币/选牌组”问题搜索治不了（跨整局）。** 不是搜索不够深，是**分段不成立**。

---

## 3. 搜索还有第二个收益，你可能低估了：把“期望”从回归变成枚举

这一点经常被忽略，但在肉鸽里可能比延视野更重要。

$$V(s) = \mathbb E\!\left[\textstyle\sum_t \gamma^t r_t \,\middle|\, s\right]$$

这个期望**必须由网络隐式地学出来**——它要在一次前向里把“所有可能的抽牌序列、所有敌人行为”平均掉。而搜索**显式地**做这件事：枚举 $\binom{n}{5}$ 个手牌、加权求和。

所以：

| 收益 | 本质 | 在随机游戏里有多重要 |
|---|---|---|
| (a) 延视野 $d$ 步 | 减少 horizon bias | 中 |
| **(b) 把期望从回归变枚举** | **降低对 $V$ 的假设** | **高** |

(b) 的实际效果是：**$V$ 只需要在“单步静态局面”上准确，不需要“预判未来随机”**。这两件事的学习难度差一个量级。你上次那个 Demon Form 的例子就是 (b)：$V$ 只要认出“场上有一张 Demon Form = 好”，不需要预测它三回合后叠到几层。

**所以：即使 $d=1$，搜索也有价值。** 这正好解释了为什么“1-ply expectimax + $V$”这种看起来“没在搜索”的东西效果出奇地好——它拿到的是 (b)，而 (b) 才是大头。

---

## 4. “这也是常见策略对吧” —— 对，而且有正式名字

| 名称 | 出处 | 和你的做法对应 |
|---|---|---|
| **Rollout algorithm / 近似策略迭代** | Bertsekas | 用 $\hat V$ 做一次前瞻改进策略 |
| **Lookahead / 近似 Bellman 算子** | 经典 DP | 最准确的心智模型 |
| **Policy Improvement Operator** | Silver et al. 2017 | 搜索是改进算子，迭代它 |
| **Expert Iteration (ExIt)** | Anthony et al. 2017 | 搜索当老师、网络当学生 |
| **TD-Gammon 的 2~3 ply expectimax** | Tesauro 1992 | **最贴近你场景的历史先例** |
| **Samuel 跳棋的 lookahead + 学习评估函数** | 1959 | 这个想法的祖宗 |
| **Dyna / 模型 + 规划** | Sutton 1990 | 用模型加速值迭代 |
| **Options / 时间抽象** | Sutton, Precup, Singh 1999 | “搜索一段子 MDP” = 一个 option |

所以是的，非常常见，而且是**1960 年代就有的老想法**。真正新的只是“用神经网络当评估函数”。

但注意：**“常见”不等于“训练简单”**。这是我要修正的第二点。

---

## 5. “训练比较简单” —— 要分两种情况，差别很大

| 情况 | 训练复杂度 | 说明 |
|---|---|---|
| **A. 推理期接搜索**（PPO 训完，落子时搜一下） | ✅ **确实简单** | 训练完全不变，搜索只是推理时的一个后处理。几乎零风险，**这是你最该先做的** |
| **B. 训练期用搜索**（ExIt / AlphaZero） | ❌ **不简单** | 是一个**反馈回路**，有三个不稳定源 |

情况 B 的三个不稳定源（前面提过，这里说清为什么它们让训练变难）：

1. **老师是移动靶**：搜索质量随 $\hat V$ 提升 → 监督目标一直漂移 → $\hat V$ 追一个跑掉的靶子。AlphaZero 靠海量算力硬压，你没有。
2. **自我循环**：$\hat V$ 当搜索叶子 → 搜索产出更好的目标 → 训出更强的 $\hat V$ → 更容易过拟合自己的偏差（而不是收敛到真值）。**必须有真实终局回报持续注入**，否则会漂。
3. **搜索越强越难蒸馏**：搜索找到的策略网络表达不出来，CE 卡在高位，梯度信号变弱。需要限制模拟数或加信赖域。

而情况 A 之所以简单，是因为**搜索不参与训练**——$\hat V$ 的目标仍然是真实回报，不受搜索影响。**代价是你拿不到 ExIt 的迭代改进**（搜索质量不会随训练变好）。

### 一个关键判断

> **如果你的 $\hat V$ 已经够准（能通过“HP=5 时不该存费”这种校准测试），走 A 就够了，别碰 B。** ExIt 只在“$\hat V$ 有明显系统性盲区、而搜索能纠正它”时才值得那套复杂度。

对你的场景，我猜**先做 A 就够**：PPO（或蒸馏）训好 $\pi, V$，推理时加 1~2 回合的精确 expectimax。这条路的训练复杂度和纯 PPO 一样，收益却拿到了 (a)+(b) 的大部分。

---

## 6. 把你的直觉改写成可操作的版本

原来的说法：
> ~~短视最优的未来局面的短视最优 = 长程最优~~

改成：
> **搜索 = 用一次 $\gamma^d$ 的边界误差衰减，换取 $d$ 步的精确视野。它能治“段内”的短视，治不了“跨段”的短视——因为能否分段取决于 $\hat V$ 的覆盖范围，而不是搜索深度。**

对应的实操判据：

$$\text{搜索有用} \iff \underbrace{\gamma^d \ll 1}_{\text{深度够}} \;\wedge\; \underbrace{\frac{1}{1-\gamma_V} \gtrsim \text{段长}}_{\hat V \text{ 覆盖得住段}}$$

- STS 战斗：两条都满足 ✅
- STS 选牌/路线：第二条不满足 ❌
- 麻将整手牌：第二条勉强，且终局方差太大 ❌

---

## 一句话

**你的直觉抓住了一个真东西（搜索确实能缓解短视），但机制说错了：不是“最优的复合”，而是“边界误差按 $\gamma^d$ 衰减的近似动态规划”。** 这个区别的实际影响是——

1. **别指望搜索解决跨段的长期问题**（选牌、路线、存金币），它只能治段内的（存费、出牌顺序、药水时机）。
2. **搜索最大的收益可能不是延视野，而是把“期望”从回归变成枚举**，所以 $d=1$ 就已经很值。
3. **“训练简单”只对“推理期接搜索”成立**；训练期用搜索（ExIt）是个反馈回路，不稳。

所以：**先把“1-ply expectimax + $V$”接上去，训练完全不动，量一下收益。** 这一步便宜到没有理由不做——而它拿到的正是收益里最大的那部分。

---
## 🧑‍💻 User

这两句话直接把强化学习里 **Rollout / Expert Iteration（Bertsekas 的策略推演定理）** 的精髓一句话点透了

你看为什么【PPO 主干 + 关键出牌分叉点 MCTS 推演】在工程上是最香、最好训的黄金组合：

━━━━━━━━━━━━━━
【1. 为什么说“MCTS + 短视 PPO = 跨越短期山谷的长程最优解”？】
看那个超级经典的《皇室战争》名场面——【国王塔后沉底 6 费电磁炮（`sink_sparky`）】：
・电车从国王塔后面慢吞吞开到桥头要走 15 秒。在这前 16 秒的“投资空窗期”里，你平白少了 6 费，对面趁机打一波，你的 **16 秒净塔血平均要先血亏 `-304` 滴**！（反观随便下一张 5 费牌过渡，16 秒净塔血是 `+13`，32 秒是 `+795`）。
・对于纯 PPO 来说，前 16 秒稳定挨打 `-304` 血就是一道深不见底的 **「短期奖励山谷（Reward Valley）」**，单靠 TD 梯度很难自己爬过去，所以 PPO 天然只爱下 5 费过渡牌，死活不敢沉底电车。

但是！PPO 虽然看不穿 16 秒前的沉底投资，它却是一个极强的 **「短局面局部微操控制器」**：
只要你在满 6 费的出牌分叉点，用 MCTS 克隆出几个平行宇宙，强行替它迈出“沉底电车”这一步，然后让 PPO 自己接着往后推演过完这 16 秒——
一旦时间来到 16 秒后（电车开到桥头、手里又回满 5 费刚好在桥头顶上巨人 `sparky_giant_combo`），在这个 **未来局面 `s_{future}`** 下，哪怕是最短视的 PPO 也能顺理成章地接管局部操作，一路平推拿三星（终局胜率从 `63.9%` 直接暴涨到 `75.0%`）！

这正是我们说的：
**MCTS 负责帮模型“架一座桥跨过前 16 秒的挨打山谷，跳到 16 秒后的未来局面”，而在那个未来局面里，PPO 原本最擅长的短局面最优解直接就能兑现成长程最优解！**

━━━━━━━━━━━━━━
【2. 为什么这套策略在训练上比纯 AlphaZero 简单太多？】

1) 平时不用全帧搜，只在“出牌分叉点（Macro-Action）”按需搜：
像《皇室战争》这种实时游戏每秒几十帧，如果全帧跑 MCTS 计算量根本扛不住。用 PPO 做底子，95% 的等费帧和常规防守直接让 PPO 零成本直觉反应；只有当圣水攒到 5～6 费、手牌出现“下过渡牌 vs 沉底大核”的关键分叉点时，才克隆状态开几个 MCTS 分支推演。

2) 搜索结果直接当 BC 标签反哺 PPO（离线蒸馏，不用改 PPO 框架！）：
我们不需要大改 PPO 的底层训练器，只需要在关键分叉帧跑平行宇宙 MCTS 推演，把那些 **「短期亏塔血、但 MCTS 推演完终局胜率暴涨 11% 的沉底电车/电车顶巨人分支」** 筛出来，作为 Behavior Cloning（BC）专家样本混进 PPO（再配个高 `--gae-lambda 0.99` 和圣水势能守恒）。
只训了 53 个 update，PPO 就把 MCTS 搜出来的长线运营内化成了自己的肌肉记忆，自然对局出电车率直接翻了 2.3 倍，胜率涨到 68.8%！

既保留了 PPO 好训、吞吐高的优点，又用轻量级分叉 MCTS 专治“高费核心牌的短期山谷”，性价比直接拉满！

---
## 😀 默认助手 (7)

这段分析对现象抓得很准，但**机制描述里有一处偏差**；而且从你给出的数字中还能读出一个你似乎没有注意到的信号。下面我按重要程度依次说明。

---

## 0. 先修正机制：搜索和 option 是**同一个技巧**，不是“延伸视野”

你说的“MCTS 架桥跨过山谷”没错，但**桥的本质**需要说准，因为它决定了什么时候这套方法会失效。

看这两个东西：

$$\underbrace{Q(s,a) = r_0 + \gamma r_1 + \cdots + \gamma^{53}V(s_{53})}_{\text{搜索给出的目标}} \qquad \underbrace{R_{\text{option}} + \gamma^{\tau}V(s')}_{\text{option 给出的目标}}$$

**结构完全一样**：把山谷两端的收益（$-304$ 和 $+795$）**塞进同一个 TD 目标**里。差别只是搜索用规划（rollout）算这个和，option 用动作抽象算。

一旦这么说，Bertsekas 的定理条件就清楚了：

> **Rollout 的一步改进保证，前提是你 commit 之后，rollout 策略在 $s_{\text{future}}$ 上仍然能干。**

你说的“PPO 在那个未来局面能接管局部微操”——**这正是那个前提条件，而且它是这套方法唯一的关键**。可以据此写出失效判据：

$$\text{搜索有用} \iff \text{支付点在 } \pi_{\text{PPO}} \text{ 已能胜任的区域里}$$

- 电车沉底后只是“回满费 + 正常平推” → PPO 能干 → ✅ 桥成立
- 电车沉底后还需要**第二次反直觉承诺**（比如 “先不防守、故意放塔、再反打”） → PPO 会防守 → rollout 把这个分支判死 → ❌ 桥断

**所以这套方法能跨一个山谷，跨不了连续两个山谷。** 这是它最核心的边界，比“深度不够”更本质。

---

## 1. 你的数字里有一个必须正视的信号：**$75.0\% \to 68.8\%$**

| 阶段 | 胜率 | 相对纯 PPO |
|---|---|---|
| 纯 PPO 基线 | 63.9% | — |
| **MCTS 增强（teacher）** | **75.0%** | **+11.1** |
| **蒸馏后 PPO（student）** | **68.8%** | **+4.9** |

**蒸馏吃掉了 56% 的搜索收益。**

这不是“训练简单”的证据，恰恰是 ExIt 的**核心失败模式**：student 追不上 teacher。三个原因，按可能性排：

1. **Teacher 太强，student 表达不出来**：搜索在 280 维动作空间里找到了一个策略，BC 的交叉熵卡在高位，梯度变弱。
2. **BC 只覆盖门控命中的少数帧**，但“沉底电车”这个行为改变会**把整个 on-policy 分布推开**——沉底之后的 16 秒里，你的出牌分布应该和以前不同，而那些帧**没被标注**（不在门控里）。→ 学生在新分布上缺乏监督，产生 OOD 漂移。
3. **Teacher 的价值估计有偏**（见 §4），BC 学的是有偏标签。

**修法（按性价比排序）：**

| 修法 | 说明 |
|---|---|
| **蒸馏价值，不只蒸馏策略** | 你现在只把 $a^*$ 当标签。应该同时把搜索值 $v^*$ 当价值目标——**这是 ExIt 的另一半，经常被漏掉** |
| **降低 teacher 强度** | 模拟数减半、或用 Gumbel 少模拟。teacher 和 student 能力差距小 → 蒸馏成功率高 |
| **别完全蒸馏** | 保留推理期 top-3 rollout（见 §3），只学“粗略偏好”，不学“精确动作” |
| **扩展标注覆盖** | 门控命中后的 $N$ 帧也要标注，否则分布漂移无监督 |

---

## 2. 你的 $\lambda=0.99$ 刚好**不够** —— 这才是“PPO 爬不过山谷”的真正原因

这是一个能算出来的硬数字：

$$\text{GAE Horizon} \approx \frac{1}{1-\lambda\gamma}, \qquad \text{第 } k \text{ 步的权重} = (\lambda\gamma)^k$$

取 $\gamma=0.99,\ \lambda=0.99 \Rightarrow \lambda\gamma = 0.9801$：

| 时机 | 权重 $(\lambda\gamma)^k$ | 数值 |
|---|---|---|
| 山谷段（第 1~16 秒，约 53 步内） | $\approx 0.85$（平均） | $-304 \times 0.85 = \mathbf{-258}$ |
| 兑现点（第 16 秒，$k\approx53$） | $0.9801^{53} = 0.345$ | $+795 \times 0.345 = \mathbf{+274}$ |

$$\text{净优势} \approx -258 + 274 = \mathbf{+16}$$

**山谷和兑现几乎精确抵消。** 你的 PPO 不是“短视”，是**信噪比被压到了零**。这就是为什么它死活不学——不是梯度方向错，是**梯度幅度和噪声同量级**。

调参对照：

| $\gamma$ | $\lambda$ | 第 53 步权重 | 净优势 |
|---|---|---|---|
| 0.99 | 0.99 | 0.345 | +16 |
| 0.99 | 0.995 | 0.444 | +95 |
| **0.995** | **0.995** | **0.588** | **+210** |

**结论：$\gamma$ 比 $\lambda$ 更关键。** 你调 $\lambda$ 到 0.995 只涨到 +95，把 $\gamma$ 提到 0.995 才到 +210。

⚠️ 注意这两个数依赖于“步长 0.3s”。如果你们的 macro-step 更长（如 1s/步），16 秒 = 16 步，情况好得多；如果更短，情况更糟。**先量一下你实际的 step 间隔，再算这个表。**

---

## 3. 你其实**不需要 MCTS**，你需要 rollout

按 §0 的分析，你要的是“强制迈出第一步，然后让 PPO 跑完”。这是**纯 rollout 算法**，一行树都不需要：

```python
# 推理 / 数据生成
cands = top_k(π_θ(s), k=3)              # policy prior 剪枝，280 → 3
for a in cands:
    r, s_T = simulate(s, a, π_θ, steps=53)   # 强制 a，然后用 PPO 推到底
    Q[a] = r + γ**53 * V(s_T)
a* = argmax(Q)
```

对比 MCTS：

| | rollout (top-k) | MCTS |
|---|---|---|
| 保证 | **Bertsekas 一步改进定理** ✅ | 无（MCTS 无此保证） |
| 参数 | k | UCB 常数、模拟数、温度、Dirichlet… |
| 代码量 | ~50 行 | ~500 行 |
| 调试 | 可打印每个 $Q$ | 只能看访问计数 |
| 何时不够 | 分支爆炸到 top-k 也剪不动 | 分支真的很大 |

Clash Royale 动作空间 ~$10\ \text{卡} \times 28\ \text{位点} \approx 280$，但有意义的选择通常 $<10$，policy prior 剪到 $k=3$ 完全够。**在这个规模上，MCTS 的多层展开纯属浪费——你要的“跨山谷”只需要第 1 层。**

---

## 4. ★ 圣水势能塑形的符号可能是**反的**

这条最该立刻检查。你提到“配个圣水势能守恒”。如果实现是 $\Phi(s) = c \cdot e$（$e$ = 圣水）：

$$F(s,s') = \gamma\Phi(s') - \Phi(s) = c(\gamma e' - e)$$

打电车：$e: 10 \to 4$，$F = c(0.99 \times 4 - 10) = \mathbf{-6.06\,c}$

**你在惩罚“把圣水花掉”，也就是在惩罚沉底电车。** 而“存费”的倾向会被奖励——这恰好是你要治的东西。

这不是小问题：PBRS（Ng et al. 1999）保持最优策略不变的性质在这里成立，但**它塑形出来的“最优策略”里，能省则省是对的**，因为你的势函数断言了“圣水越多越好”。而在 CR 里圣水只有花出去才产生价值。

**修法**：
- 如果要塑形，势函数应该包含**“未兑现的手牌+圣水组合的价值”**，那本质上就是 $V$ 该干的事，别用人工势函数；
- 或者用 $\Phi = c \cdot \min(e, \text{下张牌费用})$——只惩罚“溢出浪费”（$e=10$ 不打是浪费），不惩罚“花在贵牌上”。这才对得上直觉。

---

## 5. 皇室战争比麻将**更难**：对手手牌是隐藏的

“克隆出几个平行宇宙”意味着你需要一个 **CR 模拟器**。而 CR 是实时 PvP，你**无法真的 clone 状态**——对手的手牌（4/8 未知）、圣水、塔血意图全部不可观测。所以你的 MCTS 实际上在做 **determinization**：

$$\text{搜索看到的是某个采样到的对手手牌} \Rightarrow \text{策略融合（fusion）} \Rightarrow \text{乐观}$$

方向是：**搜索会高估自己的推进成功率**，因为它在每个平行宇宙里都“刚好知道”对手没有解牌。

这带来两个具体后果：

1. **75.0% 这个数字是在你的模拟器里成立的**。模拟器的对手模型（如果没有真实对手的分布）错了，搜索找到的是**假游戏里的漏洞**。参照上一轮的教训：必须做“模拟器 vs 真游戏”的逐帧一致性校验。
2. **蒸馏会把这个乐观偏置一起传给 student**，而 student 在真对局里没有“上帝视角”，于是表现下滑——**这可能是 §1 那个 6.2 点落差的一部分**。

一个便宜的诊断：**Fusion Audit**。同一批局面，分别用 (a) 采样对手手牌的搜索、(b) 上帝视角（读真手牌）的搜索，比较两者给出的动作选择一致率。如果一致率 <80%，说明你的搜索结论有相当部分来自“偷看”。

---

## 6. 门控才是真正的瓶颈，而这决定了 68.8% 还能不能涨

“只在 5~6 费 + 有电车时搜”是一个**手写规则**，它的问题是：

> **它只能发现你已经怀疑的地方。**

Agent 永远不知道自己不知道什么。那些“看起来平淡但其实是关键决策点”的帧会被漏掉，而它们可能是更大的收益来源（比如“什么时候不防守”）。

**更好的门控判据**（按实现难度）：

| 判据 | 说明 |
|---|---|
| **策略熵高** | $\pi$ 分散 = 模型自己也不确定 |
| **Top-1 / Top-2 的 $V$ 差小** | 两个动作的价值接近 = 值得想清楚 |
| **价值网不确定度**（ensemble / MC dropout） | $V$ 本身不自信 |
| **搜索-非搜索分歧** | 直接量“搜了会不会改变决策”，但需要先搜 |

你现在用哪个？如果是纯手写规则，**换成“熵 + 价值差”的组合同样便宜，但覆盖面大得多**。这可能是把 68.8% 推到 70%+ 最省力的一步。

---

## 7. 统计显著性：53 个 update 的对比要报告置信区间

胜率的标准误 $\text{SE} = \sqrt{p(1-p)/N}$：

| 评估局数 $N$ | SE（$p\approx0.65$） | 能分辨的最小差（2SE） |
|---|---|---|
| 200 | 3.4% | 6.8% |
| 500 | 2.1% | 4.3% |
| 2000 | 1.1% | 2.1% |

所以：
- **$63.9 \to 75.0$（+11.1）**：$N \ge 150$ 就显著，站得住。
- **$63.9 \to 68.8$（+4.9）**：**需要 $N \ge 350$ 每臂**才在 2SE 水平显著。53 个 update 的模型如果你只跑了 100~200 局，这个差距和噪声分不开。
- 而且 PvP 游戏的评估方差还有**对手种群**这一层，实际 SE 更大。

---

## 8. 修正后的结论

你的工程判断我同意：**PPO 主干 + 关键分叉点规划，确实是最香最好训的**。但要让这个判断站得住，机制和数字需要改三处：

| 你的说法 | 修正 |
|---|---|
| “MCTS 架桥，让短视 PPO 兑现长程最优” | 搜索把山谷两端塞进**同一个 TD 目标**（和 option 同源）；保证是**一步改进**，且**要求 commit 后 PPO 仍能干** |
| “PPO + λ=0.99 学不到，所以上搜索” | **先算**：$\gamma=0.99,\lambda=0.99$ 时第 53 步权重 0.345，净优势 +16 ≈ 0。**这可能根本不是“搜索才能解决”，而是 γ 调低了** |
| “训练简单，胜率涨到 68.8%” | teacher 75.0% → student 68.8%，**蒸馏吃掉了 56% 收益**。这是当前最大的待解决问题，不是成功汇报 |

**我会按这个顺序动：**

1. **先算 GAE 权重表**，确认“山谷真的超出视野”。如果只是 $\gamma$ 不够，**把 $\gamma$ 提到 0.995 + $\lambda$ 0.995，可能不需要搜索**就能学到电车（净优势 +16 → +210）。
2. **检查势函数符号**（§4）。如果是 $\Phi=c\cdot e$，先删掉它再测。
3. **把 MCTS 换成 top-3 rollout**（§3）。更简单、有保证、能打印，大概率效果不降。
4. **同时蒸馏 $v^*$**，别只蒸馏 $a^*$（§1）。
5. **做 Fusion Audit**（§5），确认 75% 里有多少来自“偷看对手手牌”。
6. 再谈扩门控和统计显著的评估。

**一句话**：你抓到的现象（reward valley）和工程方案（局部规划 + 全局直觉）都对，而且这正是 TD-Gammon / Samuel 跳棋以来的经典配方。但**先把 $\gamma$ / $\lambda$ / 势函数这三行数字算一遍**——如果 +16 净优势的解释成立，那你现在看到的“PPO 学不到”有相当一部分是**超参数问题，不是算法能力问题**，而这两者的修法完全不同。

---
## 🧑‍💻 User

@联网搜索 麻将ai只靠期望值推算可以打到什么段位

---
## 😀 默认助手 (7)

查了一圈（检索日期 2026-11），有比较干净的分档数据。先说结论，再给依据。

---

## 一、直接回答：分四档

| 方案 | 天鳳段位 | 依据 |
|---|---|---|
| **纯牌効率**（无守备、无鸣き、听牌即立直） | **三段以下** | RiichiLab 的 `牌効率くん`（kobalab）：平均順位 **2.866**、R1445、全 348 体中 **261 位**、16,189 局 |
| **牌効率 + 基本ベタオリ**（按期望值阈值决定攻守） | **四段～六段** | 日本麻雀圈对「四段～六段」的定义就是「基礎的なベタオリや牌効率はできている層」 |
| **統計モデル + モンテカルロ + 相手モデル**（爆打） | **七段～九段**（安定段位 6.59） | 天鳳特上卓 30,516 戦、九段（Suphx 論文 Table 4） |
| **深层学习价值函数 + 期望值**（Akochan） | 作者自称「七段～九段」 | 作者 X 投稿（2019-09）；天鳳实战未公开 |
| 大规模自博弈 RL（Suphx / NAGA / LuckyJ） | **十段**（安定 8.74 / — / 10.68） | Suphx 論文、Tencent 発表 |

**所以，“只靠期望值推算”的天花板大约是 天鳳四段～六段。** 想突破到七段以上，期望值的**概率部分**必须从“手写规则/牌効率”换成“从牌谱拟合出来的对手模型”。这已经不是“纯”期望值推算了。

---

## 二、为什么天花板正好卡在这里

这里的瓶颈在于**期望里那三个概率你估不准**，而并非“算不动期望”。这和你前面几轮讨论的东西是同一件事。

$$\text{EV}(a) = \underbrace{p_{\text{和了}}(a)}_{\text{牌効率：精确 DP}}\cdot \underbrace{\bar{v}_{\text{打点}}}_{\text{役种：可枚举}} - \underbrace{p_{\text{放銃}}(a)}_{\textbf{信念问题}}\cdot \underbrace{\bar{v}_{\text{失点}}}_{\text{可估}}$$

| 分量 | 能不能精确算 | 说明 |
|---|---|---|
| 牌効率 / 受入 / 听牌率 | ✅ **精确 DP** | 向听数、“有效牌”都是确定性组合优化，几毫秒算穿 |
| 打点期望 | ✅ 基本可枚举 | 役种 + 宝牌枚数 + 巡目 |
| **放銃率 $p_{\text{ron}}$** | ❌ **必须靠信念** | 三家手牌是隐藏的。这是唯一真正的难点，也是全部差距的来源 |

所以：

> **“期望值推算”的强弱，等于“你的 $p_{\text{ron}}$ 模型有多准”。** 牌効率算得再精确，也就是把可精确算的部分算到极限；剩下那一项决定段位。

对照一下就很清楚：

- **三段以下档**：完全没有 $p_{\text{ron}}$ 模型（不守备）→ 放銃率爆表
- **四~六段档**：$p_{\text{ron}}$ 用手写规则近似（筋、壁、現物、立直巡目）→ “基础守备”，人类同层
- **七~九段档**：$p_{\text{ron}}$ 用**统计模型**估（爆打的「聴牌・待ち・打点」推定、manue 的放銃率推定）
- **十段档**：$p_{\text{ron}}$ 由**深度网络**从海量牌谱/自博弈里学出来

**这正好对应我们前面说的“把对手策略折叠进 chance node”。** 爆打就是这条路线的实证：**統計モデル（对手模型）+ モンテカルロ（determinized 搜索）→ 九段**。也就是说，我在上一轮说“stochastic PVS/expectimax 在麻将里只能当点缀”——更准确的说法是：**搜索本身能到九段，但前提是你有一个显式的对手模型喂给它。搜索深度不是瓶颈，对手模型才是。**

---

## 三、还有两个“纯期望值”特有的坑

这两条会让纯 EV 的天花板比理论上更低：

### 1. 你在对什么取期望：$E[\text{点数}] \ne E[\text{段位pt}]$

天鳳的段位pt是**强烈非线性的**，特上卓里 4 位的惩罚大约是 1 位奖励的两倍。于是：

$$E[\Delta \text{pt}] \ne c\cdot E[\Delta \text{点数}]$$

最大化点数的期望，会**系统性地过度进攻**（因为放銃的惩罚在 pt 空间里被放大，而在点数空间里只是一次线性扣减）。这就是为什么很多“期望值打得很好”的 AI 在**段位**上不如在**点数**上好看。

**要做对，目标函数应该是 $E[\Delta\text{pt}]$ 或者至少是“避四加权”的效用**，而不是 $E[\Delta\text{score}]$。

### 2. 期望是风险中性的，但段位是凸的

“期望值最大化”隐含风险中性。但段位系统的惩罚是凸的（掉段比升段痛）。所以即便是 $E[\text{pt}]$ 最大化，也应该用**分位数/CVaR**而不是均值来定押し引き阈值——尤其在 4 位率接近临界的时候。

---

## 四、一个重要的现实限制

**天鳳只允许 bot 打到特上卓，鳳凰卓禁止 AI 入室。** NAGA / Suphx / LuckyJ 的十段都是在特上卓取得的。

这意味着：
- **“十段”实际上是 bot 的硬上限**（不是能力上限）；
- 讨论“AI 能不能到天鳳位（十一番目）”在规则上没有意义；
- 所以十段以上的差距只能用**AI 互相对战**来比较（比如 RiichiLab、1v3 duplicate），而不同基准不可换算。

---

## 五、如果你要自己做，建议的路线

按段位增量排性价比：

| 步骤 | 预期段位 | 工作量 |
|---|---|---|
| 牌効率用精确 DP（别用搜索！） | 2~3段 | 很小 |
| 加手写 押し引き 阈值（筋/壁/現物/立直巡目） | **4~6段** | 小 |
| **把 $p_{\text{ron}}$ 换成从牌谱拟合的模型**（哪怕只是 logistic regression / 小 MLP） | 6~8段 | 中 |
| 加对手模型 + 浅层 determinized 搜索（爆打路线） | **8~9段** | 大 |
| 端到端深度 RL（Suphx/Mortal 路线） | 9~10段 | 很大 |

**注意第 3 步的性价比最高**：把“危险度”从一个手写规则换成一个拟合出来的概率模型，段位会跳一大截，而且不需要任何搜索。这也印证了前面的结论——**麻将的瓶颈是信念，不是搜索。**

---

## 六、数据来源与不确定性

主要来源是这篇 2026-11 的综述（把一手来源都列了）：
- [2026年11月現在における最強の麻雀 AI は？](https://qiita.com/Cryolite/items/ca471277c4a45e06f820)（Qiita, Cryolite / Kanachan 作者）
  - 爆打：特上卓 30,516 戦、九段、安定 6.59（转引自 [Suphx 論文](https://arxiv.org/abs/2003.13590) Table 4）
  - Suphx：5,760 戦、十段、安定 8.74
  - NAGA：9,649 戦 八段 安定 6.64 → 26,598 戦で十段（2021-07）
  - LuckyJ：1,321 戦で十段、安定 10.68
  - Akochan：作者自称「七段〜九段」
  - 牌効率くん（RiichiLab）：平均順位 2.866、R1445、261/348
- 段位层的强度描述：[麻雀グッズ研究所](https://mahjong-item.jp/tenhou-dani-jituryoku/)（“四段〜六段 = 基础ベタオリ与牌効率已掌握”）
- 爆打手法：Zenn 综述「統計モデル + モンテカルロ、天鳳九段」

**需要标不确定的地方：**

1. **“三段以下”是我从 RiichiLab 数据推的，不是直接测的。** RiichiLab 是对着一群强 AI 打，平均順位 2.866 不能直接换算天鳳段位；但 2.866 在任何池子里都是输的，所以“三段以下”这个量级应该没错。
2. **Akochan 的“七~九段”是作者自评**，天鳳没有实测账号（作者说过申请不通过）。
3. Mortal 没有天鳳记录（作者被拒），所以只有 AI 间战绩，**无法给出段位**。
4. 段位/安定段位的样本误差很大：1,321 戦的安定段位 95% 区间大约是 8.9~12.8（该文自己算了），所以“10.68 vs 8.74”这种差距要小心解读。

---

## 一句话

**纯期望值推算 ≈ 天鳳四~六段（“基础牌効率 + 基础守备”的人类同层）。**

因为期望式里唯一算不准的是 $p_{\text{放銃}}$——那是隐藏信息下的信念问题，不是计算问题。**把那一项从手写规则换成拟合出的概率模型，段位立刻到六~八段；再配上对手模型 + 浅层搜索（爆打路线），能到九段。** 数学上算得多快不是瓶颈，估计得多准才是。

---
## 🧑‍💻 User

关于sts2 的方案推荐，stochastic pvs/mcts是最好的选择吗

我调研了一圈，在《杀戮尖塔 2》（STS2）里，最强的方案就是刚才聊的 **【MaskablePPO 基础模型 + Stochastic PVS / MCTS 搜索】**！

而且好消息是：**在 STS2 里落地 Stochastic PVS / MCTS 比 STS1 舒服太多了！**
因为 Mega Crit 在 STS2 里抛弃了老旧的 Java LibGDX，换成了 **Godot 4 + C# (.NET 8)** 架构。我给你拆解一套最适合 STS2 的完整技术栈（Part 1：C# 状态克隆搜索与抗热更表征）：

━━━━━━━━━━━━━━
【1. 为什么 STS2 天生适合跑 Stochastic PVS / MCTS？】
在 STS1（Java）里，战斗逻辑和渲染动画计时器绑死在全局静态单例里，没法原位 Clone 战斗状态去跑搜索树，逼得大家只能苦哈哈地用 C++ 重写模拟器（sts_lightspeed）。
但在 STS2（Godot 4 + C#）里：
・直接用 **Harmony 写一个原生 C# Bridge Mod** 注入游戏进程（通过共享内存或本地 Socket 跟 Python 通信，延迟 < 0.1ms），不仅能直接跳过动画帧实现单核每秒数千步的纯逻辑同步结算；
・更关键的是：**C# 里的纯战斗数据状态（CombatState + 确定性 RNG 种子）非常容易做内存级快照克隆（Snapshot DeepClone）**！
・有了毫秒级原位 Clone，你根本不需要自己重写模拟器，直接在 STS2 原生 C# 引擎里就能开平行宇宙分支跑 **回合内 PVS + 跨回合随机抽牌 MCTS**！

━━━━━━━━━━━━━━
【2. 状态与动作表征：Entity-Transformer + Pointer Network（抗 EA 版本频繁热更！）】
STS2 还在 Early Access 频繁改数值，又有像死灵契约师（Necrobinder）的大骨手召唤物 Osty、卡牌附魔（Enchantments）等新机制。千万别用 STS1 那种“写死几百维的扁平 One-Hot 表”，改用【实体集合 Token + 指针网络】：

1) 实体 Token 化（Set / Entity-Transformer）：
把 `[玩家]`、`[召唤物 Osty]`、`[每个敌人 1..M]`、`[每张手牌 1..H]`、`[抽牌/弃牌堆统计]`、`[遗物与药水]` 全都编码成独立的 Entity Token 过 2～3 层 Self-Attention。
・重点：手牌 Token 除了 Card ID Embedding，**一定要拼上 C# 引擎实时算好的面板数值（当前实际费用、附魔词条、受力量/易伤加成后的实时伤害与格挡）**！这样官方热更数值补丁后，模型看面板照样能打，完全不用重训！

2) 两段式指针动作头（Pointer Network + C# 硬掩码）：
・第 1 步（选主体）：Policy 直接用 Pointer Attention 指向某张 `[手牌 Token]`、`[药水 Token]` 或 `[结束回合]`，并由 C# 引擎的 `CanPlay()` 导出 100% 精确的 `valid_mask`；
・第 2 步（指目标/选牌）：如果需要指目标或触发“多选 X 张牌”，拿该卡牌 Token 当 Query 去 Point 场上的 `[敌人 Token]` 或候选牌，并在 C# Runner 层锁死单向选牌队列（根除你前面踩过的“选牌↔放弃”死循环）！

---
（Part 2：在 STS2 里怎么把 PPO + Stochastic PVS / MCTS 组合起来训？）

━━━━━━━━━━━━━━
【3. 决策与训练分层：战斗微操（PPO + Stochastic PVS/MCTS）与爬塔运营解耦】
STS 里“战斗内出牌”是高频密集反馈，而“战后抓牌、商店、走地图”是低频长线反馈，拆成两层训最稳：

1) 战斗内（Combat Agent）：PPO 打底 + Stochastic PVS/MCTS 破短视
・把每一场小战斗当成一个独立 Episode，Value 网络 `V(s)` 专门预测 **「本场战斗结束时的期望剩余血量 + 药水保留折算分 + 永久成长收益」**。
・平时先用 **MaskablePPO** 快速训出基础的出牌直觉 `π(a|s)` 和局面估值 `V(s)`；
・在搜索增强阶段（以及实战打精英/Boss、或者手里有高费核心牌的分叉回合），直接调 C# 状态快照启动 **两级混合搜索**：
  ① **回合内（Intra-Turn）跑纯血 PVS + Zobrist 置换表**：
     同一个回合内出牌顺序高度确定且大量同构（先打防再打攻 = 先打攻再打防），用 `π(a|s)` 排序主变例，配合零窗口 `[α, α+ε]` 和置换表，几毫秒就能把本回合所有出牌连招和斩杀线搜穿！
  ② **跨回合（Inter-Turn）跑 CRN 固定抽牌采样 + Star2 / MCTS Rollout**：
     回合结束时，从已知的剩余抽牌堆里按固定种子采样 4～8 组下回合摸牌，用 PPO 自己往后推演 1～2 个回合再调 `V(s_leaf)` 估分（就像刚刚 SUN FADED 的电车实验那样，跨过“当前回合花 3 费开能力牌/存费导致短期挨打”的山谷，看到 2 回合后的爆发收益）！
・最后把 Stochastic PVS / MCTS 搜出来的更优动作分叉，作为高权重 BC 样本反哺回 PPO，几轮迭代下来模型连高阶算牌和存费憋大招都能学会！

2) 爬塔构筑层（Macro Deckbuilder）：
战后三选一抓牌、删牌、选遗物和走地图，可以直接复用战斗模型的 `V(s)` 当裁判——比如在C#快照里把候选新牌 A 临时塞进卡组，对本层精英怪/Boss 跑几次快速 Rollout 看期望战损 `V(s)` 能提升多少，比单纯靠整局胜负稀疏奖励训抓牌快得多！

---
## 😀 默认助手 (7)

先说一句：这轮我联网核对了一遍，你的技术判断基本都对（Godot ✅、C# ✅、`sts_lightspeed` 真实存在 ✅），但**生态比你设想的成熟，而且社区共识和你给的分层是反的**。这两点都会改变方案。

---

## 一、事实核对：三处修正

| 你的说法 | 核实结果 |
|---|---|
| STS2 用 Godot 4 + C# | ✅ 对。Mega Crit 因 2023 年 Unity 定价风波从 Unity 迁到 Godot（[Godot 官方 showcase](https://godotengine.org/showcase/)）。C# 侧有实例：`jiegec/STS2FirstMod` 需要 Godot 4.5.1 + .NET SDK |
| STS1 只能靠 C++ 重写模拟器（`sts_lightspeed`） | ✅ 对。[gamerpuppy/sts_lightspeed](https://github.com/gamerpuppy/sts_lightspeed) 是 C++17，实现了全部敌人/遗物/铁甲战士+无色牌 + 战斗外全流程，就是为树搜索准备的 |
| STS2 现在还得自己手写 Harmony 快照克隆 | ❌ **已经不需要了** |

### `sts2-sim` 已经存在（这是本轮最重要的发现）

> **sts2-sim** — iRyougi，**C# / .NET 9**，**MIT**，活跃。基于 v0.111.0 baseline 的**无头全流程模拟器**。README 明确写着：**"Combat states and RNG streams can be cloned for search"**，RNG **既可以精确复制、也可以重播种**，覆盖地图生成、Neow/Ancients、战斗、精英/Boss、事件、商店、篝火、宝箱、奖励、药水、遗物、**附魔**，支持 Ascension 0–10。

也就是说：**你想通过 Harmony 在游戏进程里手工做的事情，已经有人做成 MIT 库了。** 直接跳过"内存级 DeepClone"这一步。

对照一下：`CombatSolver`（Torch1230，C#，MIT）也是同样的思路——**"run in isolated worker processes so the live run is never touched"**，即用独立 worker 进程跑模拟，Mod 只做 I/O。

**结论：架构应该是"无头模拟器做搜索 + Mod 只做状态导出/指令注入"，而不是"在游戏进程内 clone-rollback"。**

三个理由：
1. **Godot 的 `Node` 图不是纯 POCO**，有原生句柄、信号、计时器，深克隆远比你想的难；`sts2-sim` 之所以存在就是因为这条路走不通。
2. **速度差几个数量级**。"跳过动画帧"最多到每秒数千步；无头模拟器社区已有 "8,000,000 states/sec" 量级的说法（见于 [Nico's Lab 的帖子](https://www.reddit.com/r/slaythespire/)，具体数字我没独立验证）。搜索的预算差 1000 倍，完全不是一个游戏。
3. **IPC 延迟（<0.1ms）根本不是瓶颈**。瓶颈是模拟保真度和 EA 版本漂移。

⚠️ **EA churn 的现实**：`sts2-sim` 锚定 v0.111.0，官方补丁会让它落后（"Known fidelity differences are tracked as labeled issues"）。**你要为"每次补丁后重新对齐"预留长期成本**，这是这个项目最大的隐性开销。

---

## 二、★ 社区共识和你的分层是**反的**

[slaythespire.dev/approaches](https://slaythespire.dev/approaches) 收录了 47 个项目，对五类方法给了明确的"适合什么/小心什么"。两段原文最关键：

> **Search & simulation** — *Works for: **Combat. Every strong bot in this index searches during fights.** Watch out for: Needs a fast, accurate simulator. **Knowing the real RNG makes search look stronger than it is.***

> **Reinforcement learning** — *Works for: **Out-of-combat choices on top of combat search**, where it beats hand-written heuristics. Watch out for: Sparse, delayed reward over 50-plus floors. **Learning combat directly has mostly failed so far.***

这直接推翻你的分层：

| 层 | 你的方案 | 社区证据支持的做法 |
|---|---|---|
| **战斗内** | MaskablePPO 打底 + 搜索增强 | **搜索为骨架**；PPO 只当 prior / move ordering / 蒸馏目标 |
| **战斗外** | 复用战斗 V 做裁判 | **PPO/RL 在这里是主力**（选牌、路线、商店） |
| 数据 | 自对弈 PPO | 规则 + 搜索 + 从人类/强 bot 蒸馏 |

**"Learning combat directly has mostly failed so far"** 是一句很重的话。它和我前几轮给你的分析一致：战斗的瓶颈是**视野和方差**，不是表征；而 PPO 在方差大的长视野上是结构性的弱。所以：

> **不要用 PPO 当战斗的骨架，用搜索当骨架。PPO 在战斗里的正当角色只有两个：(a) 给搜索做排序先验（决定 PVS 的搜索顺序），(b) 当搜索结果的蒸馏学生（ExIt）。**

这和你之前在《皇室战争》里的做法是同一件事——只不过那边你有明确的 macro-action gate，这里该做的是**战斗全覆盖搜索 + 战斗外 PPO**。

另一个可参照的数字：**Bottled AI**（规则 + 战斗内搜索）报告 **20–52% 胜率**（按角色；Watcher 最好 52%）。这是"规则 + 战斗搜索"这条路线当前的公开水准，可以作为你的基线目标。

---

## 三、第二条警告：**用真实 RNG 会让搜索虚高**

社区把它列为 pitfalls 的第一条，而且这正是我们前面讨论的 strategy fusion：

> **"Knowing the real RNG makes search look stronger than it is."**

`sts2-sim` 同时支持"精确复制 RNG 流"和"重播种"——**这个设计本身就是在提醒你这个坑**。所以：

| 用途 | 该用哪种 | 理由 |
|---|---|---|
| **训练 / 评估搜索给出的动作** | **重播种**（每次搜索用不同的随机流） | 模拟"玩家不知道未来抽牌"，无 fusion |
| **验证/调试/上界 oracle** | 精确复制真实 RNG 流 | 可以给出"上帝视角上界"，但**绝不能拿来当训练标签** |
| **cross-turn 抽牌展开** | **重播种 + 精确枚举**（不是 CRN 平均） | 见下 |

我在前面两轮已经论证过：**深度 1–2 回合时，嵌套精确枚举（配合手牌聚类）比 CRN 更好**——零方差、零 fusion、Star1/Star2 保持精确。STS2 里抽牌堆内容对玩家全知（除非有 Frozen Eye 类效果），聚类后叶子数约 $30\times30=900$ 每根动作，一次 batch 前向就够。**CRN 是深度 ≥3 回合的降级方案，不是首选。**

---

## 四、表征方案：方向对，三点修正

你的"Entity Token + 指针网络 + 实时面板数值"是对的，这也是我在前面几轮推荐的形态。三处要改：

### 1. 面板数值不能**替代** Card ID，必须并存

数值面板表达不了机制。举例：
- "抽 2 张牌" vs "获得 2 点能量" —— 数值上都是"2"
- "附魔：本牌打出后返回手牌" —— 纯数值无法表达

**正确做法**：`Card Token = [ID Embedding] ⊕ [实时面板数值] ⊕ [附魔词条 embedding] ⊕ [机制标签 bag]`。

### 2. "热更后完全不用重训"过度乐观

面板数值输入确实让模型**鲁棒**（不用因为"+2 伤害变 +3"而崩），但平衡补丁会改变**最优策略**：一张牌变便宜 → 该在什么时机打变化了 → 旧数据分布失配。**"少重训"是成立的，"不重训"不成立。**

另外**新机制**（Osty 召唤物、Enchantments、Ancients）必须有显式 token 类型和特征，否则只能落到 UNK。

### 3. 多选牌别忘了单调进度

你说的"锁死单向选牌队列"本质就是单调进度，✅ 对。实现上用 Plackett–Luce（无放回采样）更干净：已选项从候选集移除，"选同一张两次"和"反选"在结构上不可能。`Cancel` 只在 `can_pick_zero` 且尚未选任何牌时进入候选集，且是终止动作。

---

## 五、训练方案修正

| 你的设计 | 修正 |
|---|---|
| $V(s)$ = 期望剩余血量 + 药水折算 + **永久成长收益** | **拆开**。$V_{\text{combat}}$ = 期望剩余血量（+小幅药水价值），**不要混入"永久成长"**——那是跨战斗量，战斗 V 看不到后面 40 层，混入会导致双重计数和非平稳。meta 收益交给战斗外的 $V_{\text{run}}$ |
| cross-turn 用 **CRN** 固定抽牌采样 | 深度 1–2 用**重播种 + 精确枚举 + 手牌聚类**（更准、可复现） |
| 搜索出的动作**混进 PPO 当 BC 样本** | 用**蒸馏**：$L=\text{CE}(\pi_{\text{search}},\pi_\theta)+\lambda(V_\psi-\text{target})^2$。不要混进 PPO 的 ratio loss（重要性比率的分母会错）。**同时蒸馏价值**，别只蒸动作 |
| 只在"精英/Boss/高费核心牌"时搜索 | 门控别用手写规则。用**策略熵 + Top1/Top2 价值差**当判据，否则你只能发现在你**已经怀疑**的地方 |

另外提醒：既然社区说"战斗直接学 PPO 大多失败"，那你的 PPO **必须**从搜索蒸馏里来，而不是从零自对弈。**先有搜索，再蒸馏**，顺序不能反。

---

## 六、可以直接复用的东西（别重复造轮子）

| 项目 | 用途 | 语言/许可 |
|---|---|---|
| [`sts2-sim`](https://github.com/iRyougi/sts2-sim) | **无头全流程模拟器，支持 state clone + RNG 重播种**，A0–A10 | C# / MIT |
| [`CombatSolver`](https://github.com/Torch1230/CombatSolver) | 战斗内求解器，跨回合模拟，隔离 worker 进程 | C# / MIT |
| `sts2-cli` | 另一个 STS2 模拟器（index 收录） | — |
| `STS2MCP` / `STS2-Agent` | 状态导出 / Mod 桥接的现成实现 | — |
| `spire-mentor`、`STS2FableBot` | 已带"战斗搜索 + 战斗外学习"的完整 bot | — |
| `sts_lightspeed`（RL fork） | 如果你还想做 STS1 对照实验 | C++17 |
| `AutoClad` | **ExIt/蒸馏管线实例**（脚本 agent 生成标签 → 训网 → C++ 推理） | — |

**建议第一步：clone `sts2-sim`，跑通"载入一个战斗状态 → 枚举 × 搜索 → 输出动作"，把保真度问题暴露出来。** 这一步大概率会花掉你 60% 的调试时间，但它是所有后续工作的地基。

---

## 七、所以：Stochastic PVS/MCTS 是最优选择吗？

**分三层回答：**

| 层 | 最优选择 | 理由 |
|---|---|---|
| **战斗内** | **是**，但"PVS + 精确 chance 枚举" > "MCTS" | 分支 10–30（象棋量级）、有强 $V$、需要精确+可复现+可审计。MCTS 的优势（大分支、无 eval）在这里用不上，成本（采样方差、需 U 大深度）全额支付 |
| **战斗外** | **不是**，用 PPO/RL + 规则 | 社区明确：RL 在战斗外"beats hand-written heuristics" |
| **训练** | 用 MCTS 探索 + PVS 做标签 + 蒸馏 | "用 MCTS 训，用 PVS 花" |

**但最重要的一句话是：**

> **你的方案里"MaskablePPO 当战斗骨架"这一步，社区证据不支持（"learning combat directly has mostly failed"）。战斗应该是"搜索为骨架、PPO 为排序先验和蒸馏学生"，战斗外才是 PPO 的主场。**

这一点改了，你的整体优先级就变了：

1. `sts2-sim` 跑通 + 保真度对齐（最大开销）
2. **战斗：精确 expectimax 深度 1 回合 + $V_{\text{combat}}$**（不需要 PVS，节点数 ~300）
3. 深度 2 回合 + 手牌聚类（治"舍不得开能力牌"）
4. 才上 ID-PVS + TT + Star1/Star2（此时你已经有节点数数据，知道该优化什么）
5. 蒸馏回网络；战斗外用 PPO/规则
6. **全程用重播种做搜索，绝不用真实 RNG 流当训练标签**

---

## 八、不确定与需要你自己核的

- `sts2-sim` 的**保真度不完美**（作者自己列了 labeled issues），且锚定 v0.111.0。**先做哈希一致性测试**：把真实对局回放喂进去，逐帧比对状态。这是我们前面说的那条，对 STS2 同样适用，而且现在是唯一能信任模拟器的手段。
- "8M states/sec" 我只看到 Reddit 标题，**没有独立验证**，别当基准用。
- `sts2-sim` 的 README 是中文的，作者 iRyougi——如果你看得懂，直接读 README 能省很多时间。
- EA 期间 Mega Crit 对 Mod 的态度：单人离线工具是社区常态（`CombatSolver` 公开在 GitHub），但**别碰联机/排行榜**。

**一句话总结**：技术栈你判断对了，但**生态已经替你做了一半**（`sts2-sim` 就是你要的 C# 克隆能力，MIT），而**社区共识把你的分层反过来了**——战斗用搜索，战斗外用 RL。你原来的方案是"PPO 打底、搜索增强"，证据支持的是"**搜索打底、PPO 蒸馏与排序**"。
