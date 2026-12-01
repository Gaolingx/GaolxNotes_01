# 黎曼猜想的AI与人类同日证明之争

## 🧑‍💻 User

最近黎曼猜想有啥news

---
## 😀 默认助手 (7)

我来搜索一下最近的黎曼猜想相关动态。

## 简答

**就在昨天（2026年11月20日），黎曼猜想经历了一天的重大连环进展**：Anthropic 的数学家 Levent Alpöge 宣称与 Claude 一起给出了 RH（以及 Dirichlet L 函数的 GRH）的证明，并且是**完整的 Lean 4 形式化**；几小时后，AMS 主席 Ravi Vakil 紧急公开了 Stanford 的 Alessandro Masullo 积 12 年之功、**纯人类**完成的 940 页 GRH 证明稿。到目前（11月21日）为止：Lean 那一份已经通过多套独立内核的机器验证，但**没有人能把它讲给人类听懂**；人类那一份还完全没有被验证。

> 说明：以下内容来自 11月20–21日的一手报道与验证页面（Nature、Science、SciAm、TechCrunch、MIT Sutherland 验证页、Vakil 博客等）。这些说法都是当天出现的，几小时内就可能被推翻或修订，Clay 研究所目前仍把 RH 列为未解。

---

<details>
<summary><b>一、AI 这边：Alpöge × Claude 的 Lean 证明（状态：机器端基本通过）</b></summary>

**是什么**
- Alpöge 在个人网站挂出 4 页说明 [alpo.ge/remark.pdf](https://alpo.ge/remark.pdf)，正文只有思路梗概，真正的“证明”是 14 个 Lean 归档部件。他自述最后冲刺只用了 **41 天**，方法是“从有限域类比出发”，Claude 提供了关键步骤（包括 theta lift 链的长度该取多少）并协助形式化。
- 声称同时解决 **RH** 和 **Dirichlet L 函数的 GRH**；他把“扩大后的 RH（Extended RH）”列为未来工作。

**机器验证做到哪一步了**（MIT 的 Andrew Sutherland 独立跑，页面 2026-11-20 22:05 UTC 最后更新）
- 175,187 个模块全部编译通过（Lean v4.33.1 / Mathlib v4.33.1），零错误；
- 五个主定理的 `#print axioms` 只依赖 `propext`、`Classical.choice`、`Quot.sound` 三条标准公理，环境里没有额外公理；
- `leanchecker` 全量重放 175,187/175,187 通过；两个**独立实现的 Rust 内核 `nanoda` 与 `con-leche`** 接受完整导出证明；`lean4lean` 也全部通过；
- 关键的一点：`con-leche --compare` 把五个定理与“挑战陈述”做了**陈述匹配**，用的就是 Mathlib 自己的定义
  $$\texttt{RiemannHypothesis}:\ \forall s,\ \zeta(s)=0,\ s\neq -2n,\ s\neq 1 \Rightarrow \mathrm{Re}(s)=\tfrac12$$
  这消除了“证了一个假命题”这类最常见的形式化陷阱。
- 还没跑完的：`lake comparator` 端到端、Lean 默认内核/paranoid 内核对导出的重放（单线程，很慢）。

**质疑与争议**
- 多伦多大学的 Andrew Granville 直说那 4 页文档“garbled（乱七八糟）”，认为他应该先把人类可读的稿子写清楚再发布；并暗示发布时点与商业动机有关。
- 时点确实尴尬：Anthropic 刚完成 IPO（估值一度 1.5 万亿美元，11月19日股价下跌），Alpöge 自己写道“这个时机很糟糕”“但关于时机的那个犬儒解读是错的”。
- 牛津的 James Maynard（菲尔兹奖）态度是标准学者式：“**如果**完全核对无误，这显然是数学史上的里程碑。”

**真正的缺口**：机器验证的是“形式陈述在 Lean 里成立”，不等于数学界理解了**为什么**成立。这被普遍认为是这轮事件最要命的问题：数学是靠人传人、靠“因为所以”的直觉生长的，而不是靠 175,187 个模块。
</details>

<details>
<summary><b>二、人类这边：Masullo 的 940 页 GRH 稿（状态：完全未验证）</b></summary>

- 当天上午 11:18，Vakil 在博客发了 “Hurried Announcement: Alessandro Masullo GRH”，把 Alessandro Maria Masullo（Stanford，Conrad 门下）的 940 页手稿 *The Music of the Primes* 直接公开。
- 背景：Brian Conrad 已私下审阅数月并给出大量反馈，"so far looking good"；原计划是给 Masullo 一年时间打磨，再经足够多人过目后宣布。Vakil 说自己在“两个都不好吃的选项”里选了立刻公开——**让社区抢在 AI 叙事定型之前看到它**。
- Masullo 自述这是 12 年工作；10 月中旬曾把方法提纲寄给 Peter Sarnak，11 月 15 日在 IAS 与 Sarnak、Conrad 在黑板上过了 4 个半小时。他的引言里有一句话被广泛引用：“**我们还在这里。我们活得好好的。我们哪儿也不去。**”
- 与 Alpöge 那份相反：它**没有**形式化，所以“看起来对”和“是对的”之间还有巨大距离；Conrad 对 SciAm 说判定该方法是否成功“还需要论文达到更终稿的状态，目前正在大改”。
</details>

<details>
<summary><b>三、同一周的更大背景：“mathocalypse”与 quasi-RH</b></summary>

这不是孤立事件，2026 年整年数学界都在 AI 的冲击波里：

- **10月6日**：OpenAI 一次性公布 **377 条**结果，其中一条声称解决 **“quasi-Riemann hypothesis”**（RH 的一个弱化版本）。这一条已被人类专家真正消化：Stanford 的 Jared Duker Lichtman 称它是“迄今 AI 对数学最重要的成果，且领先幅度很大”；NYU 的 Maksym Radziwiłł 说后果“staggering（惊人）”——“**RH 的绝大多数推论其实已经从 quasi-RH 得到了**”。Quanta 在 10月19日专门写了长文解释它，重点在于：这次证明**没有引入新概念**，而是把已知工具做了惊人的综合。
- **11月20日同日**：Alpöge 与 Tristan Buckmaster 还放出 Navier–Stokes 方程相关的另一份证明；Terry Tao 当天就在博客上写了 “Unforced Euler singularity, unforced Navier–Stokes singularity, and the generalized Riemann hypothesis”，把这几件事串起来谈。
- 社交层面：HN 上 “Hurried Announcement: Alessandro Masullo GRH” 冲到 1778 分、800 条评论；Scott Aaronson 的帖子标题干脆叫“随机鹦鹉们似乎证明了黎曼猜想”。

关键语境是：**这次不是“AI 又发论文了”，而是“一天之内出现了两个互相竞争、且都被重量级人物背书的 RH 声明”**，其中一个还是纯人类、12 年、940 页。人类与 AI 在同一个问题上正面撞车，这才是新闻的核心。
</details>

<details>
<summary><b>四、如果你想自己判断：三个真正的关键点</b></summary>

1. **“GRH”到底证了什么**：Sutherland 页面明确写了 “GRH here means Dirichlet L-functions only”。这不是对所有数域、所有自守 L 函数的最强形式。宣称与形式陈述之间的这个落差，是后续最可能出问题的地方。
2. **形式化的可信度取决于什么**：公理干净 + 陈述匹配 + 独立内核 = 非常强。但依然依赖“内核本身正确”和“Mathlib 的定义就是大家想证的东西”。Sutherland 自己列了 caveats：构建在无沙箱云机器上、是直接调 `lean` 而非 `lake build`（只抽样 77 个模块做过逐字节对比）等。
3. **Clay 奖的流程**：$1,000,000 的要求不是“有证明”，而是正式发表 + 两年等待期 + 数学界普遍接受。所以即便一切为真，官方“解决”也是两年后的事。
</details>

---

### 时间线速览（2026年11月）

| 时间 | 事件 |
|---|---|
| 11月15日（周日） | Masullo 在 IAS 与 Sarnak、Conrad 过黑板；当晚 Alpöge 给 Dario Amodei 发消息说要发布 RH |
| 11月19日 | Anthropic 上市后估值回落 |
| 11月20日 08:07 | Alpöge 4 页说明 + 14 个 Lean 部件上线 |
| 11月20日 09:43 / 11:17 | Sutherland 独立构建 175,187 模块零错误 / Lean 内核重放通过 |
| 11月20日 11:18 | Vakil 公开 Masullo 940 页 GRH 稿 |
| 11月20日 12:05 / 19:05 / 21:19 | `nanoda`、`con-leche` 接受完整证明导出；`--compare` 通过陈述匹配 |
| 11月20日 22:05 | Sutherland 页面最后更新：`lake comparator` 端到端 + Lean 默认内核重放**仍在跑** |

---

**一句话总结**：这次真正的新鲜事，是“**Lean 已经判定那份形式化证明是对的，但还没有人读懂它**”；而且同一天，人类拿出一份 940 页的竞争稿，提醒所有人这场竞赛远未结束。接下来几天值得关注：`lake comparator` 的最终结果、数学界对 Lean 陈述与标准 RH/GRH 之间落差的审计，以及 Masullo 稿子的第一批实质反馈。

要不要我盯着 MIT 那个验证页面（`math.mit.edu/~drew/grh/`）和 Zulip 上的讨论，有更新再给你汇总？
