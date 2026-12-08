# MoE专家特化机制解析

## 🧑‍💻 User

specialization是不是得猛堆数据和flops才有吗
感觉moe llm前1000b感觉都很难学出expert specialization

---
## 😀 默认助手 (7)

## 先说结论

**不是。** 在 MoE 里，specialization 更像是 $\text{(架构自由度)} \times \text{(数据异质性)} \times \text{(优化压力的方向)}$ 的函数，而不是 token 数量 $T$ 的函数。增加数据和 FLOPs 只能把 specialization 从“数学上不可能”变成“有可能”，并不能保证它真的出现。

而且你的观察大概率对了一半：**在 1000B tokens 内看不到“语义化专化”是常态**；但“看不到”很大程度上是因为**用错了观测层面**。如果你在 routing 频率上寻找 domain 聚类，那么即便 10T tokens 也未必找得到。

---

## 把 “expert specialization” 拆成三层

| 层面 | 测什么 | 什么时候出现 | 典型证据 |
|---|---|---|---|
| **Routing 层** | 哪些 token 被分到哪个 expert | **极早**（前几十 B 就基本定型） | OpenMoE：650M–34B、训练 **>1T tokens**，结论是 *context-independent specialization*——路由主要由 **token ID** 决定，几乎不看上下文，而且在前 1T tokens 内极为早期固定 |
| **Contribution / functional 层** | 每个 expert 对哪些 feature / domain 的残差贡献大 | 大模型上确实有，且**很细粒度** | SAE 分析 Qwen3-30B-A3B：expert 的**贡献**比 gating 权重集中得多，多数 latent 只被 1–2 个 expert 主导；一级是 code / math / text-formatting，再往下是 Java vs 前端、几何 vs 算术 |
| **Neuron 层** | expert 内部哪些神经元承载某个域 | 一直存在，且**持续重排** | RAMP：同域样本的 domain-specialized neuron 集合重叠 58–74%，跨域只有 15–24%；但 **expert 级重要性排名稳定，neuron 级重要性在 pretrain 各 checkpoint 之间一直在变** |

所以“1000B 学不出 specialization”往往意味着：**routing 层早就固定了（而且固定的是 token-ID 那种假专化），但你看到的不动；真正在演化的 neuron 层被 expert 级的粗粒度统计掩盖了。**

---

## 为什么“增加数据”不是关键变量

<details>
<summary><b>1. 负载均衡 loss 和专化在目标上是冲突的（结构性矛盾，增加数据无法解决）</b></summary>

辅助 load-balance loss 会鼓励各 expert 均匀被使用，而专化意味着**不均匀**。这是一个 structural tension，不是样本量问题。反过来完全去掉 aux loss 又容易 router collapse。现在的折中是 aux-loss-free 的 bias 更新、router z-loss、sigmoid + normalized gating 这类做法。
</details>

<details>
<summary><b>2. 通用知识必须被“每个 expert 各学一遍”，冗余无法避免</b></summary>

`DeepSeekMoE` 的动机已经明确说明：常规 top-$K$ MoE “难以保证 expert specialization（每个 expert 获得不重叠、focused 的知识）”，所以要用 ① fine-grained（切成 $mN$ 个、激活 $mK$ 个）② shared expert 隔离出公共知识。**专化来自专门腾出结构空间，而不是让模型自己发现。**
</details>

<details>
<summary><b>3. 语言建模目标从来不奖励专化</b></summary>

你只被 next-token loss 监督。两个 expert 学同一件事，loss 不会增加。要让专化出现，你需要**额外信号**：类别条件 bias、正交梯度、任务标签、数据课程。这些都是显式施加的。已有工作正是用 category-conditioned expert-selection bias 强行把类别推向不同 expert 子集。
</details>

<details>
<summary><b>4. 而且“专化”未必是好事——它可能是过拟合的副产品</b></summary>

有工作（MoE 在重复数据上的退化）发现：MoE 在数据重复下比 dense 退化更快，而且 **“routing 普遍在训练早期就稳定” + “expert specialization 与对重复数据的过拟合正相关”**。也就是说，你在 1000B tokens 内测到更多“专化”，有时只是记忆化在增强，而不是能力在分化。
</details>

---

## 一个容易被忽略的定量对照

“类别条件 expert bias” 那篇给出的换算最有说服力：

- 小模型上，强行诱导类别对齐专化的收益 $\approx$ **多训练 18.5% 的 baseline tokens**
- 到 **10.6B** 规模，同样收益只剩 $\approx$ **多训练 2.7% tokens**

**含义**：规模越大，“人为促成专化”的边际收益越小。大模型更倾向于学一个**混合、共享、部分重叠**的表示，那比清晰分工更省 capacity。所以如果你的目标是“性能”，增加数据和 FLOPs 的收益主要来自 **conditional capacity**，不是来自 specialization。

---

## 但也不要倒过来理解成“专化是伪命题”

反方向证据同样明确：

- `Specialization Before Routing`（2612.03136）：routed expert **经常不是它被分配给的那批输入的最优预测器**，路由受 hidden state 的几何结构影响更大；作者用 router-free 的竞争式训练拿到了高得多的专化度。→ **现在的 router 本身是欠优化的，专化还有大量 headroom，只是不会被“单纯增加数据”自动填满。**
- SAE 那篇在 Qwen3-30B-A3B 上确实看到了**层级化的分工**（domain → 子领域），而且 feature 重叠几乎只发生在同域相邻子域之间。→ **规模大了专化是存在的，只是它不是“一 expert 一 domain”的干净切分。**

---

## 如果你在训 / 在验证这件事

<details>
<summary><b>该测什么（指标）</b></summary>

- ❌ 用 routing 频率做 domain 聚类（会被 token-ID 效应污染，OpenMoE 的老问题）
- ✅ **contribution-based**：$\sum_{\text{token}} \alpha_{i,e}\cdot\|f_e(h)\|$，看 expert 对残差的**实际贡献**而非被选次数
- ✅ SAE 在 MoE 层输出上训，把 latent 的 pre-activation 按 expert 精确分解（encoder 是仿射的，可以精确归因）
- ✅ expert swap / ablation / 强制 misroute 的 **excess loss**
- ✅ co-activation 矩阵稀疏度、$I(\text{token feature}; \text{expert})$ 互信息
- ✅ **匹配容量对照**：同样激活参数的 shared-only / dense baseline，用来区分 gain 来自 capacity 还是 specialization
</details>

<details>
<summary><b>该改什么（架构 / 训练）</b></summary>

- fine-grained expert 切分 + shared expert（这是目前最有效的一步）
- 弱化 aux loss：aux-loss-free bias 更新、router z-loss；考虑 sigmoid + normalized gating
- 想要 category 级专化，就用**显式类别 bias**，但要清楚它等价于“多喂几个 % token”，规模越大越不值
- 想要 domain 专化又不想赌预训练：**upcycle / 先 dense 预训练再 MoE 化**，或者等到 continual pretrain / SFT 阶段（那里任务边界清晰，专化来得快且可测）
</details>

---

## 一句话回答你

> specialization 不是 1000B tokens 的函数，而是“架构给不给位置（fine-grained + shared）、数据有没有异质性、优化压力有没有朝那个方向推”的函数。前 1000B 看不到，通常不是“量不够”，而是 **routing 层早就定型了、neuron 层还没长成、而你恰好在 routing 层找**——这时候把数据加到 10T，你也只是把同一个 token-ID 路由表练得更准而已。

如果你想进一步确认自己属于哪种情况，可以告诉我：模型规模 / 激活参数、$N$ 与 top-$K$、有没有 shared expert、aux loss 系数、以及你现在的“专化”是怎么测的——我可以帮你判断是架构问题、指标问题，还是单纯还没到那个 token 量。

---
## 🧑‍💻 User

我感觉
moe的设计其实不算合理，靠任务语义驱动的专家学习是很难统计到专业类型的
模型并没有对这方面很强的偏好
如果一个batch内包含的任务类型更多其实很容易导致专家越来越趋于平均
真正有很强偏好的其实不是这个
除非你有办法让每个batch的task全是同一类型的，但是这几乎不可能，先不说分类，每个样本可能数据类型比如分辨率、比例都不一样，很难组成一个高效batch
除非你用抵消直接拼tok或者全部裁掉样本信息保持统一
这样模型确实有可能学到更强的专业化
所以moe并不好用
到时候练出来可能变成了几乎只选择固定几组专家
坍塌等问题 浪费了不少参数
感觉还是dense来得实在
想在不显著增加flops情况下换容量还是有代价的

---
## 😀 默认助手 (7)

## 先说明：你直觉中最关键的部分，可以用一个约束来准确概括

你想说的不是“MoE 学不出专化”，而是更明确的一点：

> **负载均衡约束的是 routing 的边际分布 $p(e)$，而专化需要的是条件分布 $p(e\mid x)$ 足够尖锐。你的 loss 只约束前者，对后者没有任何压力。**

均衡 loss 迫使 $\frac{1}{|\mathcal{B}|}\sum_i \alpha_{i,e}$ 对所有 $e$ 大致相等。这意味着，**在期望意义上，每个专家看到的 domain 混合比例 ≈ 语料本身的比例**。这正是你说的“专家趋于平均”，而且这不是训练不充分，而是 **objective 直接写出来的结果**。专化只能在“边际均匀 + 条件尖锐”这个夹缝中存在，但没有任何项在推动条件变尖锐。

这比“数据不够/flops 不够”要本质得多，也是为什么把 1000B 加到 10T 也解决不了。

---

## 你说的几个机制，我逐条梳理一遍

<details>
<summary><b>① “batch 内任务类型多 → 专家平均”：机制在专家参数的梯度上，不在 router 上</b></summary>

router 是 per-token 的，理论上完全可以在一个 mixed batch 里做得很尖锐。真正被平均的是**专家参数的更新**：

$$\Delta\theta_e \propto -\sum_{i\in\mathcal{B}} \alpha_{i,e}\,\nabla_{\theta_e}\ell_i$$

只要 $\alpha_{i,e}>0$ 的 token 来自多个域，$\theta_e$ 就是在拟合一个**加权混合分布**，最优解就是“各域条件分布的折中”。

更麻烦的是这是个**正反馈**：早期各域的 hidden state $h$ 高度纠缠（因为 $h$ 是所有域共享训练的）→ router 在 $h$ 空间里的决策边界是超平面，而域在早期根本线性不可分 → 路由噪声大 → 每个专家都吃到杂样 → 专家收敛到“平均解” → $h$ 进一步不可分。**自我强化的平均化。** 这解释了两件事：为什么加数据没用，以及为什么 shared expert + fine-grained 有效（shared expert 把低方差公共成分吸走，剩下的残差更可分）。
</details>

<details>
<summary><b>② “真正有强偏好的是别的东西” — 你猜对了，而且是可测的</b></summary>

模型确实有很强的偏好，但偏好的是**浅层特征**：token ID、书写系统/语言、位置、标点/格式、词频、句法角色。OpenMoE（650M–34B，训练 **>1T tokens**）的结论就叫 *context-independent specialization*：路由**主要由 token ID 决定，几乎不看上下文**，而且在前 1T tokens 内很早就固定。

所以更准确的说法不是“模型没有偏好”，而是：**模型偏好的是信息论上最容易提取、在 $h$ 里最线性可分的那个维度，而任务语义恰好不是它。** 你想让它按 domain 分组，它按“这个词长什么样”分组——后者用一层就能分开，前者不能。
</details>

<details>
<summary><b>③ “最后变成只选固定几组专家 / 浪费参数” — 定量上你是对的，而且浪费可以被量出来</b></summary>

要区分三种病理，混在一起会误判：

| 病理 | 表现 | 是否常见 |
|---|---|---|
| hard collapse | 几乎所有 token 挤到少数专家 | 现代 recipe 下**少见**（bias 更新基本按住了） |
| **冗余**（你说的“浪费参数”） | routing 均衡，但多个专家功能几乎重合 | **这才是常态** |
| functional collapse | 所有专家算出相似函数 | 中等 |

“冗余”有多严重可以直接量化：在 MoE 上做 neuron 级剪枝，**保留 75% 神经元仍能保住 91–98% 的性能**；保留 50% 可省 36–43% 显存、prefill 吞吐 +17–39%。换句话说，**“一半的参数是可以扔的”这件事是有测量支撑的**，你的直觉不冤。

另外一个反直觉数据：**routed expert 经常不是它自己被分配的那批输入的最优预测器**（路由更多被 hidden state 的几何结构支配，而不是语义）。这就是“你付了 N 个专家的显存，却拿到一个被 router 噪声打折的专家集合”。
</details>

---

## 但你有一个地方低估了：MoE 的收益从来不是来自专化

这是我认为你论证里唯一需要修正的地方。专化是**诊断指标**，不是**目标**。判断 MoE 该看 loss-per-FLOP 和 loss-per-byte，而不是看路由语义干不干净。

- FLAME-MoE：相同 FLOPs 下比 dense 高最多 **3.4** 个点平均分
- DeepSeekMoE 16B ≈ LLaMA2 7B，但只花 **~40%** 算力

所以“不专化但仍然赢”是常态，甚至是主流。**真正会毁掉 MoE 的不是“不专化”，是“容量退化成了冗余”——那时候你确实只为内存付了钱、没换来 loss。**

另外有个数据直接打在你的“dense 实在”上：MoE 在**数据重复**下比 dense 退化更快（dense 80M 能重复 8× 基本不掉，MoE 4× 就开始掉），而且**退化速度由总参数而非激活参数决定**。所以 MoE 的真实代价里有一条常被忽略：**它的有效 token 需求更高**。如果你本来就 data-constrained，这个账很难算正。

---

## 你的“同质 batch”方案：能 work，但代价是硬件利用率崩掉

<details>
<summary><b>为什么这个方向对，但现实中很少有人这么做</b></summary>

你的提议本质是“让每个 micro-batch 的 domain 纯”。这在**统计上**确实最接近专化所需的条件，但会撞上三堵墙：

1. **load balance 在每个 step 崩掉。** MoE 的高效前提是每个 expert-FFN 的 token 数大致相等，否则 all-to-all 里就是 padding / dropping。同质 batch 会让“这个域对应的专家”吃满、“其他专家”空转 → GPU 利用率骤降，你省下的 FLOPs 又被利用率吃掉。**这是最硬的一堵墙：负载均衡是硬件约束，专化是统计偏好，二者直接对立。** 你说的“设计不合理”，最锋利的版本就是这个。
2. **破坏 i.i.d. 采样。** 域间对比信号消失后，模型更容易在对齐分布上过拟合（而且专化和“对重复数据的过拟合”是正相关的，这点已有实证）。
3. **形状归一化会删掉信息。** 你说的“拼 tok / 全裁掉”能消除分辨率这个伪路由特征，但同时删掉了“长度/形状本身就携带任务信息”的部分。padding 到统一长度也一样——masked token 不参与计算，imbalance 仍在。
</details>

顺带说，**变分辨率/多模态场景下你的批评最成立**：token 数随样本剧烈变化 → 既造成 load imbalance，又让 router 更容易锁在 resolution/aspect-ratio 上而不是语义上。这不是“裁成统一形状”能优雅解决的问题，生产系统的做法是 capacity factor + 无丢弃路由 + packing with masks，本质是**把不均衡吸收掉而不是消除掉**。

---

## 如果你想认真做这个方向：有两个东西直接对应你说的矛盾

<details>
<summary><b>1. 用 OT / Sinkhorn 把边际变成硬约束，解放条件分布</b></summary>

你抱怨的根源是 aux loss 用**惩罚项**去压边际，于是“逼均衡”和“要尖锐”在做梯度上的拉扯。

替代方案是把均衡写成**硬约束**：对 $\alpha$ 做 Sinkhorn 归一化，使 $\sum_i \alpha_{i,e}$ 严格等于 $|\mathcal{B}|/N$，同时不惩罚 $\alpha$ 的尖锐程度。这样边际由构造保证均匀，$\alpha$ 可以尽情尖锐——**正好是“边际均匀、条件尖锐”你想要的那个解空间**，而不是在均衡与专化之间二选一。
</details>

<details>
<summary><b>2. Expert-choice routing：把你说的“同质 batch”搬到路由层</b></summary>

你的直觉是“每个 batch 里只有一类 task 最好”。expert-choice 就是这件事的正确抽象：**让专家自己挑 token**（每个专家取 top-$c$），于是每个专家天然拥有一批它自己定义的同质样本，同时**不需要在数据层做分类和重采样**。

代价要说清楚：每个专家的负载变成可变（序列级不均衡），而且非因果，**不能用于自回归生成**——所以通常只在 encoder / 非因果场景或训练阶段用。但如果你在探索“专化到底能带来多少收益”，它是最干净的实验台。
</details>

---

## 结论

你的判断我能接受的版本是：

> **“在不显著增加 FLOPs 的前提下换容量”确实有代价，而这个代价主要不从 loss 里体现。** 你付的货币是：显存常驻、all-to-all 通信、latency 方差、batch-size 约束、训练稳定性、以及**更高的有效 token 需求**。

所以不是“MoE 不好用”，而是：**MoE 是一笔“用内存和系统复杂度买 loss”的交易，而且这笔交易的记账单位经常被搞错。** 如果你的瓶颈是 FLOPs 且数据充足，这笔交易划算（dense 同 FLOPs 下确实更差）；如果你的瓶颈是显存、带宽、或者数据（要重复训练），那 dense 或“只在少数层用 MoE”更实在——你的结论在**后一种情形**下完全成立，只是不是因为“专化没学到”。

而“专化学不出来”这件事，我不认为该归因于 MoE 这个架构不行，而该归因于：**现代 sparse MoE 只保留了 top-$K$ + LM loss，把原始 MoE 里“每个专家拥有一个局部区域”的 division-of-labor 目标整个丢掉了。** “expert”这个词在这里是历史遗留的误称——它实际上是 conditional-compute FFN。你觉得设计不合理，很大程度上是因为**名字承诺的东西，目标函数根本没在优化。**

要不要我帮你把这个判断转成一个能跑的最小对照实验？比如在 FLAME-MoE 这种全开放 checkpoint 上比三种 routing（aux-loss / aux-loss-free bias / Sinkhorn），用 contribution-based 指标而非 routing 频率去测专化——这样能直接验证“是 objective 的问题还是容量的问题”。

---
## 🧑‍💻 User

稀释计算是这样的 都有代价
moe的代价可能偏高，那种机制想要学习到高度优化的专业化是很难的
但是我那个设计可能更不适合专家化学习形成，因为正常moe是每个专家几乎都是一样的，可以公平竞争
但是我的那个机制其实没那么公平 或者说数据性质不太好
所以昨天实验的结果就是坍塌 只选择固定位置

---
## 😀 默认助手 (7)

## 先修正一个可能的归因错误

你把它归到“不公平”，但我认为主要原因是：**位置是捷径，而你的数据布局把标签从位置泄漏出去了**。这两件事的修法完全不同。

不过你对“公平竞争”的直觉是对的，而且比你说的更精确：

> **在标准 MoE 中，专家完全可交换：初始化同分布、优化器相同、没有顺序先验。因此 loss 对专家排列不变，对称性只能靠数据自发破缺。破缺方向 ≈ batch 上 $h$ 的最大方差方向。**

也就是说，“公平”并不保证专化，它保证**破缺方向由数据方差决定**。所以：

$$\text{破缺方向} \approx \arg\max_{v}\ \mathrm{Var}_{\mathcal{B}}(v^\top h)$$

你的数据里，如果打包后**位置区间和文档/域一一对应**，位置的跨样本方差会压倒内容方差；router 会立刻锁死位置，并且**这个解在训练集上是最优解**，并非“学歪了”。

<details>
<summary><b>为什么位置泄漏是致命的（而不只是“不够语义”）</b></summary>

假设你把样本拼成定长序列，第 $d$ 个文档固定占用 $[512d, 512(d+1))$。那么位置 $t$ 满足 $d=\lfloor t/512\rfloor$，**位置是 domain 的完美编码**。

router 只需要学一个查表 $e = f(\lfloor t/512 \rfloor)$，就能把每个域送到固定专家，loss 立刻下降，而且这个解**比按内容路由容易得多**（内容需要先学会语义才能分）。

后果有三个，其中第三个最危险：

1. **换打包顺序就崩**。位置→域的映射变了，专家分工全乱。
2. **失去 per-token 自适应性**。同一段文本内的转折、代码块、数学式全部走同一个专家，MoE 退化成“分段 dense”。
3. **在 eval 上可能看起来正常甚至更好**（如果 eval 也用同样布局打包）→ **静默失败**。你测 perplexity 没问题，但 MoE 的 conditional capacity 一点没用上。

所以你昨天那个“坍塌只选固定位置”，如果 loss 曲线是好的，它大概率**不是坍塌，而是找到了捷径**。这两者的区别是：坍塌是 loss 变差，捷径是 loss 变好但泛化/自适应性变差。**先确认你的 loss 属于哪一种。**
</details>

---

## “只选固定位置”的四个可能原因，和各自 10 分钟的判别实验

| 假设 | 判别实验 | 若成立的特征信号 |
|---|---|---|
| **A. 位置泄漏**（打包顺序固定） | 每个 step 随机打乱文档顺序后重打包，只看 routing 熵是否回升 | 打乱后 routing 分布显著变化 → 是 A |
| **B. 稀释过度**（soft/大 $K$/密集加权） | 把 $K$ 降到 1（硬 top-1），看专化度是否突然出现 | 降 $K$ 后专化上升 → 是 B |
| **C. 早期锁死**（无噪声，rich-get-richer） | 记录 routing 在训练前 1–5% step 的演化 | routing 在前几千步就固定 → 是 C |
| **D. 真的不公平**（预置不对称） | 把所有专家重新初始化为同一分布（或对专家参数做随机置换）重跑 | 结果敏感 → 是 D |

判定优先级建议 **A > B > C > D**。因为 A 是数据层的事，改一下 dataloader 就能证伪，最便宜。

---

## 逐条修正建议（按代价从低到高）

<details>
<summary><b>对 A：位置去相关（这是我最建议你第一个做的）</b></summary>

1. **每个 step 随机化文档顺序**再打包（不是固定 sort-by-domain），让位置与域去相关。
2. 如果必须定长：把 padding 随机撒在**不同位置**而不是全堆在尾部（否则 padding 位置本身成了特征）。
3. **router 的输入做位置解耦**：对 $h_t$ 减去（或投影掉）位置编码分量，或者 router 只看 `h_t` 的归一化内容部分。等价于强迫 router 在“与位置正交的子空间”里决策。
4. 极端但有效的诊断：训练一个 **position-only 的 router**（输入只有 $t$）看它能达到多少 loss。如果它已经很好，说明你所有内容路由的收益上限被位置解释掉了，问题确认。
</details>

<details>
<summary><b>对 B：稀释计算 → 减少混合，增加决断</b></summary>

“稀释”有两种，机制不同：

- **soft gating（大 $K$ 或全专家加权）**：每个专家拿到的梯度 $\propto \alpha_{i,e}$，$\alpha$ 很小时梯度信号被稀释到噪声以下，router 的内容分量永远长不起来 → 最后只剩先验（位置）。**修法：硬 top-1/top-2 + 温度退火，或对 $\alpha$ 做 sharpening。**
- **residual 稀释**：专家输出被平均进残差后，单个专家的贡献被共享通路淹没 → 专家没有动力分化。**修法：提高专家输出的有效权重，或减小 shared path 的容量（shared expert 太强会杀死 routed 专化）。**

一个具体的健康指标：$\displaystyle \frac{\sum_{i}\alpha_{i,e}}{\max_e \sum_i \alpha_{i,e}}$ 和 $\displaystyle \mathbb{E}_i\left[-\sum_e \alpha_{i,e}\log \alpha_{i,e}\right]$。**如果 routing 熵接近 $\log N$，就是均匀稀释；如果接近 0 且只与 $t$ 相关，就是位置锁死。** 两个都坏，但要的东西在中间。
</details>

<details>
<summary><b>对 C：早锁期</b></summary>

已有多个全开放训练在这一点上结论一致：**routing 在训练极早期就稳定，之后几乎不变**（FLAME-MoE、OpenMoE，以及 MoE 数据重复那篇都提到）。

对应的操作：**在早期保持 router 的可塑性**。router logits 加小方差噪声并退火到 0、router 用更大学习率或 warmup 更长、前若干 step 用较高的路由器 dropout。原理是让对称破缺发生在“内容信号已经可用”之后，而不是在 $h$ 还很纠缠的时候先破掉。
</details>

<details>
<summary><b>对 D：如果你确实破坏了可交换性</b></summary>

任何“给某些专家先验优势”的设计，都会把破缺方向从数据驱动变成设计驱动：预置分组、层间共享 router、专家不同初始化尺度、层级路由的固定划分，全都是这类。

**一个便宜的自检**：训练结束后对专家参数做随机置换 $\pi$，重跑 routing。如果 routing 结构大幅变化，说明你的结构对专家身份敏感（不公平）；如果几乎不变且仍集中在固定位置，说明是 A/B。
</details>

---

## 但更重要的是：你的 success criterion 可能设错了

> “那种机制想要学习到高度优化的专业化是很难的”

对，但**这不只是你机制的问题**。现在有相当扎实的证据表明：**即使在大规模、配方成熟的生产 MoE 里，“高度优化的专化”也没被实现**——routed expert 经常不是它自己那批 token 的最优预测器，路由更多由 $h$ 的几何结构支配而非语义。

而且专化的**可测形态**跟你想要的也不同：

- **expert 级**看起来均匀、无专化；
- 但 **neuron 级**同域重叠 58–74%、跨域只有 15–24%，而且 neuron 重要性在 pretraining 各个 checkpoint 之间**一直在重排**（expert 级排名却稳定）。

所以“expert 级 routing 看起来没有专化”是**预期的观测结果**，不是失败。如果你拿“某个 expert = 某个域”当成功标准，你会一直得到“失败”的读数，然后去改一个本来没坏的东西。

**建议换成 contribution 级指标**：

$$\text{Spec}(e) = \frac{\mathrm{Var}_{\text{domain}}\big(\mathbb{E}[\alpha_{i,e}\|f_e(h_i)\| \mid d]\big)}{\mathbb{E}[\alpha_{i,e}\|f_e(h_i)\|]}$$

即“专家对残差的**实际贡献**在域间的差异”，而不是“它被选了多少次”。gating 权重可以很均匀，而贡献高度集中——这两个量在真实模型里差异很大。

---

## 结论

1. **“坍塌到固定位置”几乎肯定是位置泄漏 + 稀释的组合，而不是“对称性被破坏”**。修法在数据布局和 $K$/温度上，不在专家初始化上。
2. **“公平竞争”是对的，但它保证的是“沿最大方差方向破缺”，不是“沿语义破缺”**。你的数据让位置成了最大方差方向。
3. **别用“高度优化的专化”当目标**。这个目标在大规模实践中也没被达成；换成 contribution 集中度 + 同域/跨域一致性，你能看到真实的信号。
4. 而且**如果位置坍塌的模型 loss 是好的，它可能没坏**——只是 MoE 退化成了分段 dense，你付了显存没换到 conditional compute。先查 loss-per-FLOP 对不对得起参数。

---

如果你愿意说一下这几点，我可以帮你定位到具体那一项：

1. 你的“稀释计算”具体是什么——soft 加权、大 $K$、还是某种 expert 输出的平均/池化？
2. 序列是定长打包还是变长？打包顺序是否固定（比如按长度或按域 sort）？
3. routing 是 per-token 还是 per-sample / per-position？
4. “固定位置”是指**绝对位置区间**，还是指**序列内的相对位置**（比如总在开头/结尾）？

第 4 点尤其关键：如果是“总在开头那几个 token 走某个专家”，那是 `drop-towards-the-end` 的镜像现象（边界 token 统计特殊），跟位置泄漏是不同的问题。

---
## 🧑‍💻 User

直到目前基本上没有稳定形成分化的方法
不可能靠人工指定的
不过 我觉得是不是可以外接一个视觉文本编码来分辨样本占比并直接按照记忆选择专家和更新路由？
直到稳定后放开让路由自动分辨
但是batch内样本混也是问题

---
## 😀 默认助手 (7)

## 方向判断：你关注的是真问题，但有三处容易出问题

先说对的部分：

- **你要解决的是“语义空间在初始化时不可用”**。这确实是 router 学不出内容路由的根本原因之一：早期 $h$ 里域不可分，router 只能抓位置和 token-ID。用**外部预训练编码器提供一个已经解耦好的语义空间**，直接绕过了这个问题。这在思路上比我前面说的“加噪声保持可塑性”更根本。
- **绕过学习型 router 这个方向，和当前前沿是一致的**。最近的工作直接说了：routed MoE 在预测性能上是次优的，被路由到的专家经常不是它那批 token 的最优预测器，router-free 的竞争式训练能拿到高得多的专化。所以“不信任 router”不是你的偏见。

但下面三处会出问题，其中第一处最严重。

---

## 先纠正一个逻辑：batch 混采不是独立原因

你说“batch 内样本混也是问题”——这个判断**只在 routing 不完美时成立**。看一下就清楚了。

设硬指派 $\pi: x \mapsto e$，专家参数梯度是

$$\nabla_{\theta_e}L=\sum_{i\in\mathcal{B}}\mathbb{1}[\pi(x_i)=e]\,\nabla_{\theta_e}\ell_i$$

如果 $\pi$ 是**域纯的**（域 $d$ 的 token 一定去 $e_d$），那么这个求和里只包含域 $d_e$ 的 token，**batch 里混了什么都不影响**。污染项只在 $\pi$ 有噪声时出现：

$$\text{contamination}_e=\sum_{i:\,d_i\neq d_e}\mathbb{1}[\pi(x_i)=e]\,\nabla_{\theta_e}\ell_i$$

它的大小正比于 **batch 的域多样性 × 路由错误率**。所以：

> **batch 混采是路由误差的放大器，不是独立病因。** 路由错了它才害你；路由准了它无害。

而反过来，**混采对 router 是有益的**：router 需要在一个 batch 里看到多个域才能学到决策边界；如果每个 batch 只有一个域，它永远见不到对比信号，就退化成查表。**混采对专家有害、对路由器有益。** 这个不对称很重要，它意味着你**不该去均匀化 batch**，而该去提高路由精度。你那个方案如果真的有效，它会**自动**解决 batch 问题——所以你的方案比你自己以为的更有动机。

---

## 三个容易出问题的点

<details>
<summary><b>① 粒度错配：外部编码器给的是“样本类型”，router 要的是“token 去哪”</b></summary>

这是最严重的一条。CLIP-style 编码器输出的是**样本级 / 图像区域级**的描述子，而路由是 per-token 决策。你用样本级标签指派专家，得到的就是“整篇文档走固定几个专家”——**这正是位置路由的退化形态，只不过标签更干净**。你付了 $N$ 倍显存，MoE 退化成“分段 dense”，per-token 自适应能力归零。

而且更细的证据表明，真实的专化轴远比“样本类型”细：在 Qwen3-30B-A3B 上按 SAE 归因，一级是 code / math / text-formatting，往下一层是 **Java vs 前端、几何 vs 算术与多项式**，而 feature 重叠只发生在**同域相邻子域**之间。样本级类型只给了你层级的最上面一层，这一层大概率**打不过模型自己学出来的东西**。

**如果你要做，必须是“软先验 + token 级细化”**：外部编码器给一个 $p_{\text{prior}}(e\mid \text{sample})$，router 在这个先验下做 per-token 的修正，而不是硬指派。
</details>

<details>
<summary><b>② 空间不对齐：CLIP 相似 ≠ 哪个 FFN 对这个 token 更好</b></summary>

外部编码器的相似度语义是“看起来像不像”，而你要的是“哪个专家的参数最适合这个 token”。两个 CLIP 意义上几乎相同的样本，可能一个是长推理链、一个是纯复制，需要完全不同的专家。

而且**“最佳专家”这个标签本身不可观测**——你蒸馏的是一个 proxy 的 proxy。所以外部编码器的价值完全取决于它和真标签的相关性，而没人测过这个相关性。
</details>

<details>
<summary><b>③ 硬指派 → 负载崩；“稳定后放开” → 漂移</b></summary>

**硬指派的不均衡**：外部编码器的簇天然不均衡（网页文本就不是均匀的）。硬指派等于把不均衡写进架构，而 aux loss 在你硬指派时是无效的。你只能靠 capacity factor + 丢弃，而按类别丢弃 = **系统性丢少数域**。这条路上已有前车之鉴：显式类别 bias 在 10.6B 规模上只折合 **+2.7% tokens**（小模型上 18.5%），收益随规模递减。

**释放的陷阱**：专家是在 teacher 的 routing 分布上训出来的。你一放开，router 一移动，专家就见到没训过的输入分布，同时 router 的梯度又耦合到专家质量上 → 经典正反馈：**router 漂 → 专家退化 → router 漂更多 → 坍塌**。或者反向失败：router 老老实实回到 teacher 的解，你等于**从来没“放开”过**。

安全释放需要三件事同时做：
1. 慢退火 + 对 teacher 的 KL / consistency 约束（不是一步切到 0）
2. **专家对路由扰动鲁棒**——这正是“训练时故意错路由”那类方法要解决的，它测到强制 mid-$k$ 错路的 excess loss 降低 4.3%
3. 监控释放前后是否还在同一个 basin（用 routing 分布距离，不要用 loss）
</details>

---

## 在动手之前，先做一个实验来排除这条路线

这个实验会告诉你整个方向**值不值得做**，而且不需要外部编码器，一天能跑完。三个 oracle，测上界：

| Oracle | 怎么造 | 它回答什么 |
|---|---|---|
| **$O_1$** 样本级 oracle 指派 | 用你的外部编码器聚类，**直接按簇硬指派专家**，其余照常训练 | **你方案的天花板** |
| **$O_2$** token 级 oracle 指派 | 每步对每个 token 算 $\arg\min_e \ell(x_t; e)$，按最优专家指派 | 粒度错配的代价 |
| **$O_3$** 学习型 router | 你现在的 baseline | 现状 |

判读方式很干脆：

- **$O_1 \approx O_3$** → 外部编码器路线没有空间，直接放弃。这是大概率结果。
- **$O_1 \ll O_2$** → **粒度错配是硬约束**。你必须做到 token 级外部信号，样本级标签注定浪费。这时整个方案要重新设计。
- **$O_1 \gg O_3$ 且 $O_1$ 接近 $O_2$** → 值得做，而且你已经知道该往哪走。

> 注意 $O_1$/$O_2$ 是**上界**，也就是“假设 teacher 完美且不漂移”时的性能。真实系统只会更差。所以如果连上界都不比学习型 router 好，后面所有工程都是白费。

这个实验还有一个附带好处：它会同时告诉你 **“外部语义信息到底是不是有效”**。如果 oracle 指派都救不了，那说明问题根本不在 router，而在“专家参数在混合梯度下就是要平均”——那就回到我上一条说的，是 objective 层面的问题，不是路由层面的问题。

---

## 如果 $O_1$ 赢了，怎么做才不崩

<details>
<summary><b>四个设计约束</b></summary>

1. **先验，不要指派。** 外部编码器只产出 logit 偏置 $\beta_e(\text{sample})$，加到 router logits 上；router 保持 per-token 自由，也保持均衡 loss 可作用。这样既不破坏负载均衡，也不需要 teacher 一定对。

2. **memory 用“冻结的历史 key”，这正是已有的做法。** 你想要的那个“记忆”，在持续学习 MoE 里已经有实现：**每个专家配一个 learnable retrieval key，历史 key 冻结、新 key 加正交惩罚**。这比一个全局查表更鲁棒，因为 key 可以随专家漂移而不失效。

3. **粒度对齐**：如果坚持样本级信号，就**在段/块级用**（比如每 512 token 一个 chunk），而不是整样本。这是 token 级和样本级之间的折中，而且天然和你的打包长度对齐。

4. **释放时不要“放开 router”，要“放开 router 对先验的依赖”**：把 $\beta$ 的系数从 1 退火到 0，同时保留 KL 锚点。这样 router 是**继承**了一个好 basin 再微调，而不是跳到一个新问题。
</details>

---

## 一句判断

> 你的想法**动机是对的**（绕过早期不可用的语义空间），**机制方向也对**（外部语义 + 记忆式路由 + 先硬后软），但**默认了“专化轴 = 样本类型”这个前提**——而这个前提大概率是错的，真实的轴更细、更局部、且互相重叠。
>
> 所以先测 $O_1$ vs $O_2$ 这个粒度 gap。**如果样本级 oracle 打不过 token 级 oracle 很多，那你就得把外部编码器换成 token/段级的，或者干脆别用外部编码器。**

还有一个成本你可能会忽略：外部编码器给每个 sample 跑一次前向，在训练主干的 FLOPs 里不是零。如果它只换来几个百分点的等效 token，那这笔账和 MoE 本身那笔账一样不划算。

要不要我把 $O_1$/$O_2$/$O_3$ 这个实验具体化成一份可执行的协议（数据布局、怎么估 per-token 最优专家而不爆显存、怎么保证三个 oracle 的 FLOPs 可比）？这部分细节决定了实验结论能不能信。
