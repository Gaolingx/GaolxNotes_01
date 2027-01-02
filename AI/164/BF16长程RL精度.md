# BF16长程RL精度

## 🧑‍💻 User

bf16我记得不是可以通过随机舍入做到数学上期望无偏来着
那bf16做长程rl真的有精度问题吗

---
## 😀 默认助手 (7)

**结论先说**：你记的没错，但“期望无偏”这个保证只覆盖了 bf16 失效原因中的一小部分；而长程 RL 恰恰聚集在它覆盖不了的地方。因此答案是：bf16 做长程 RL 确实仍有精度问题，但问题通常不是“舍入有偏”。

## 无偏的前提，比你想的更窄

SR（随机舍入）的 $\mathbb{E}[\mathrm{SR}(x)]=x$ 成立，但要求：

1. **单个标量、一次舍入**：输入是精确值。如果输入本身来自另一层 bf16 舍入，误差链条上每环都得同时无偏、彼此条件独立。
2. **后续运算线性**：$\mathbb{E}[f(x+\epsilon)] = f(x)$ 只在 $f$ 仿射时成立。softmax、log、exp、LayerNorm/RMSNorm、平方/开方、clip、max 都不满足。二阶偏置是 $O(\sigma^2)$：$\sigma\sim2^{-7}$ 时相对量级约 $10^{-5}$，看着小，但见下。
3. **不经过任何“阈值”**：clip 判定、top-p / 采样、MoE 路由、动笔就是离散决策。此处误差不是零均值抖动，而是“按错误概率翻转一次”，且不可逆、无法靠平均消掉。

另外，SR 不是免费的：在同样输入分布下，**SR 的单次误差 std 约是 round-to-nearest 的 $\sqrt2$ 倍**（受支撑上界会从 $2^{-9}$ 扩到 $2^{-7}$）。它换来的是消掉偏置，代价是增加方差。

## 长程为什么专门放大这件事

RL 里有两种量，命运完全不同：

| 量的类型 | 例子 | 能否被平均 | SR 的无偏管用吗 |
|---|---|---|---|
| 大量重复平均的量 | 权重更新、梯度累积、Adam 的 $m,v$ | 能（$10^5$–$10^9$ 次） | ✅ 有用，偏置被平均掉 |
| 每个样本必须算准的量 | 单 token logprob 差、单序列 KL、ratio、clip 判定、TD 目标 | 不能 | ❌ 无偏没法用，需要的是**位数** |

长程 RL 的麻烦全在第二类：

- **logprob 差是“相减”，不是“相加”**。$|\log p|\sim O(1$–$10)$，而 $\log\pi_\theta-\log\pi_{\text{old}}$ 的真值只有 $10^{-3}$–$10^{-2}$ 量级。bf16 在 $|\log p|\approx2$ 处绝对误差约 $4\times10^{-3}$，相减后相对误差超过 100%，连正负号都可能翻。序列级 ratio 更糟：1000 token 的差累加，噪声按 $\sqrt{T}$ 走到 $\sim0.13$ nats，而健康序列 KL 通常只有 $0.01$–$0.1$ nats，噪声比信号大。这里 SR 完全无能为力：无偏的 $0.13$ nats 抖动照样毁掉 ratio。
- **sparse reward 的 SNR 结构**。长程任务常只有终端一个奖励：$T$ 步都注入噪声，信号只在一端。SNR 随 $T$ 按 $1/\sqrt{T}$ 恶化，长程越长越差，这正是长程 RL 的定义域。
- **bootstrapping 对偏置比对噪声更狠**。带噪自举误差：偏置 $\to \epsilon/(1-\gamma)$，方差 $\to \sigma^2/(1-\gamma^2)$。也就是说长程其实更该怕偏置：这里 SR 确实有价值；但它只能消除“线性累加类”的偏置，非线性算子产生的 $O(\sigma^2)$ 二阶偏置仍然进入 $1/(1-\gamma)$ 的放大通道。
- **swamping（小增量被吞）**：给累加器 $A$ 加一个 $<2^{-7}A$ 的增量，bf16 的最近舍入会直接吞掉。Adam 里 $\beta_2=0.999$ 的相对增量是 $10^{-3}$，只有间距的 0.13 倍，87% 的步数什么也没发生。**这是 SR 真正能救的经典场景**（也正是它最该用的地方：累加器、EMA、running stats）。

## 实践里真正踩雷的位置

不是 matmul 的舍入，而是这些：

1. **rollout 引擎与训练器的 logprob 不一致**。这个问题最致命，也最常被误当成“bf16 精度问题”。vLLM/SGLang 和 trainer 的 kernel、归约顺序、softmax 实现都不同，就算全 fp32 也会有 $10^{-3}$–$10^{-2}$ 的系统性偏移。它是**确定性偏置**，不是零均值噪声；SR 一点都救不了，只能靠对齐 kernel + 重要性采样截断修。长序列下它会随 $T$ 累积，直接让 KL 变负、run 崩掉。
2. **放错 fp32 的位置**：log-softmax 的归约、vocab 维（128k）求和、LayerNorm/RMSNorm 统计量、loss、reward/advantage 的 batch 统计、优化器状态。
3. **bf16 存中间量再相减/求差**（上面那条）。
4. **fp8 才有的问题**：block scaling、attention softmax、专家激活量化。bf16 有 fp32 的 8 位指数，**动态范围不是问题**（不像 fp16 要 loss scaling、小 advantage 会下溢），它唯一的短板就是 7 位尾数——所以 bf16 在 RL 里比 fp16 宽容得多。

## 所以到底“有精度问题吗”

- **按“bf16 算 matmul + fp32 累加/统计/优化器状态/logprob”的标准做法**：长程 RL 基本没问题，这是目前预训练和 RL 的通用配置，代价只是很小的质量衰减。
- **报告出来的“长程 RL 精度崩坏”，溯源基本都不是 matmul 舍入偏置**，而是上面 1–3 条：一处该放 fp32 的地方留在了 bf16，或 rollout 与训练器不对齐。前者 SR 部分能救（累加类），后者 SR 完全救不了。
- **什么时候该认真考虑 SR**：权重/EMA 的 swamping（低学习率、大权重、小增量，$\Delta w/w < 2^{-8}$）、优化器状态想放低精度、累加器缩短位数。这些地方 RN 的失效**恰恰是偏置型**，SR 的 $\sqrt2$ 方差换无偏偏置很划算。但记得 SR 必须作用在**累加器**上，只在换操作数时 SR 收益有限。
- **什么时候别指望 SR**：logprob 差、ratio、KL、clip 判定、MoE 路由、任何要“这一条样本算对”的量。那里要的是 fp32（或 Kahan/双路累加），不是随机化。

<details>
<summary>一句话版本</summary>

**“期望无偏”说的是算术层；长程 RL 的精度问题出在“相减的位数”、“阈值的翻转”和“引擎不一致”这三层，它们都不在 SR 的保证范围内；SR 能修的是 swamping 这类偏置型失效，而那恰好不是“长程”特有的。**

</details>

顺带一句不确定的话：SR 在 LLM 训练里的硬件/论文支持（TPU、Instinct、Blackwell 的 SR 转换指令，以及近两年若干“SR 让低精度训练逼近 fp32”的工作）我印象是有的，但具体数字和最优配置我没法在这里保证准确，值得你自己核一下原文；上面这些机制性推导不依赖它们。

---
## 🧑‍💻 User

sc（score centring）是从理论算法层面缓解了问题，而非工程补丁
有了sc之后，如果训推用的卡不是同一家公司的，我都完全不惊讶的
应该是近两年来rl infra最大突破了

也有可能是模型自带qat
预训练就mxfp8了
而且mxfp本身性质也贴合weight分布吧
另外，原生低精度+swiglu clamp+各种神秘残差等数值稳定性方法砍掉离群激活和雷霆大梯度（k3、dsv4等，建议联网查证

---
## 😀 默认助手 (7)

查了一下，主要几条都对得上，不过有两处细节要修正：K3 采用的并不是 SwiGLU clamp；K3 的 QAT 从 SFT 阶段才开始，DSV4 的 MXFP4 也并非在预训练时启用。关键结论先说：

## SC 确实不是工程补丁，我上一轮漏了它

Paper: [arXiv:2609.20807](https://arxiv.org/abs/2609.20807), Marek & Ryabinin（Together AI），2026-09-17。

它把 TIM 下的策略梯度期望按每一步 prefix 做了一次分解，记号 $q$=sampler，$p$=trainer，$s_v=\nabla_\theta\log p_v$：

$$
\mathbb{E}_q[R\,s_{y_t}] = \underbrace{\mathbb{E}_q[R]\,\bar s}_{\text{drift}} + \underbrace{\mathrm{Cov}_q(R, s_{y_t})}_{\text{signal}},\qquad \bar s=\sum_v q_v s_v
$$

关键点：$\bar s=\nabla_\theta\sum_v q_v\log p_v = -\nabla_\theta \mathrm{CE}(q,p)$，所以 vanilla PG 在 TIM 下，相当于按 **prefix 的期望回报加权，朝 sampler 做蒸馏**。而 sampler 是 trainer 的量化或过期副本，每步训练结束后又会被同步回 trainer，于是形成正反馈，drift 逐步累积。这正解释了上一轮所说“确定性偏置”为什么会不断累积。

修法是 $\tilde s_{y_t}=s_{y_t}-\bar s$；因为 $\mathbb{E}_q[\tilde s]=0$ 在**每个 prefix 上精确成立**，drift 项就被整项消掉，剩下 $\mathrm{Cov}_q(R,s)$。和 on-policy 相比，差别只在于协方差测在 $q$ 还是 $p$ 下；on-policy 时这项为 no-op。实现只要 sampler 的 top-k logprobs（$k=128$，实际 $k=32$ 也够）+ 尾部用 trainer 分布按质量比 resize，做 stop-gradient：

$$
L=-R\Big(\log p_{y_t}-\sum_{v\in H}\mathrm{sg}\,[q_v-\rho\,p_v]\log p_v\Big)
$$

我上一轮说只能靠对齐 kernel + IS 截断，这是错的。IS 也消 drift，但它是乘性的、有重尾、必须截断（截断又把 drift 请回来）；SC 加性、给 prefix 就确定、不抬方差，而且能与 IS 复合。它还把“group centering 消不掉 drift”讲清楚了——drift 是 prefix 级的，正确 prefix 已经含错的情况下，优势的期望就是负的。

## 训推用不同公司的卡：我同意，但条件不在“卡”

SC 把依赖从“bitwise 对齐 + 同精度 + 同 kernel”降成了三项接口要求：同 tokenizer/词表、sampler 报采样 token 的 logprob 与 top-k logprobs（每 token 128 个 float，可忽略）、温度的分布定义一致。**硬件、精度、核函数都不用对齐**——量化 mismatch 是它实验里最重才拉开差距的设定。

不过依赖变成了“logprob 可导出”：闭源 serving API 未必提供 top-k logprobs。另外它只消“会累积的 drift”，$q$ 与 $p$ 的协方差差仍在（有界、不累积）。

顺便说，现在三种路线在并行：SC（容忍不同）、K3 的“rollout 和训练共用同一量化方案”来 eliminate TIM（同栈）、DSV4/Thinking Machines 的 batch-invariant + deterministic kernels 做到 bitwise 可复现（对齐）。三者不冲突，可以叠。

## QAT / MXFP：查证结果

| | Kimi K3 | DeepSeek-V4 |
|---|---|---|
| 预训练 | 未在报告里给精度（**不是**“预训练就 mxfp8”） | FP8 mixed（V3 一脉） |
| 低精度从哪开始 | **SFT 起** QAT 全程（含 RL） | **后训练** QAT（FP4），预训练 FP8 |
| 专家权重 | MXFP4 | MXFP4 |
| 激活 | MXFP8 | FP8/高精度，indexer 里 QK 与 score 另算 |
| 非专家 | 保持更高精度 | FP8 |
| rollout | 与训练同量化方案 | 直接用 native FP4 权重 |

- **K3 §4.1.4**：只压 MoE 专家权重到 MXFP4、激活 MXFP8；attention 投影、latent MoE 投影、shared experts、router 都保持高精度。原文说“During RL, rollout and training share the same quantization scheme — eliminating the train–inference mismatch”。
- **DSV4 §5.2.1**：MXFP4 打两块——MoE 专家权重、CSA indexer 的 QK 路径；FP32 master → FP4 → dequant 回 FP8 计算，并强调 **FP4→FP8 的 dequant 是无损的**（E4M3 比 E2M1 多 2 位指数，只要 1×32 子块的 scale 比在 128×128 块内不超阈值就吸得住），backward 用 STE；indexer score 还从 FP32 压到 BF16，top-k 选择器 2× 加速、保留 99.7% recall。
- “MXFP 贴合 weight 分布”我觉得你判断对：MXFP 是 1×32 块共享 E8M0 指数 + 极短 mantissa，专门解决“块内均匀、块间跨度大”的分布；权重比激活块内更均匀、离群更少。两家只把 **MoE 专家权重**压到 MXFP4、激活停在 MXFP8/FP8，这本身就是“MXFP 更适合 weight 而非 activation”的实践表态；DSV4 的无损 dequant 论证等价于“权重 block scale 比值有界”的实证。

## 离群激活和“雷霆大梯度”：都查到了，但 K3 不是 clamp

**DSV4 §4.2.3（Mitigating Training Instability）**自己写：loss spike 与 MoE 层 outlier 强相关，routing 会加剧，两个技巧是：

1. **Anticipatory Routing**：routing index 用 $\theta_{t-\Delta t}$ 的旧参数提前算好并缓存，backbone 用 $\theta_t$；只在检测到 spike 时才短回滚 + 切到该模式，平时不触发（该模式开销约 20%）。作者明说机理“remains an open question”。
2. **SwiGLU Clamping**：linear 分量 clamp 到 $[-10,10]$，gate 分量上限 clamp 到 10，“effectively eliminates outliers…without compromising performance”。

配套还有：QK 每头 RMSNorm（“avoids exploding attention logits”）、attention sink、mHC（Sinkhorn-Knopp 20 步的流形约束超连接，就是你说的“神秘残差”）、Muon（有专门 Avoiding Exploding Attention Logits 小节）、前 3 层 MoE 用 hash routing。

**K3 用的是 SiTU-GLU（Sigmoid Tanh Unit GLU），不是硬 clamp**：$\mathrm{softcap}(x,\beta)=\beta\tanh(x/\beta)$ 分别套在 gate（$\beta_1=4$）和 up（$\beta_2=25$）分支，输出上界 $|f|\le \beta_1\beta_2=100$。论文动机原话：SwiGLU 两个乘子都无界，大坐标撞一起会产生激活 outlier、低精度下溢出；并且“Unlike hard clamping of gate pre-activations, the smooth cap preserves nonzero gradients away from saturation boundaries”。配套：Stable LatentMoE（up-projection 前 RMSNorm、SiTU-GLU、Quantile Balancing）、Attention Residuals（“神秘残差”：每层用学到的 pseudo-query 去 attention 之前所有层的表示）、Per-Head Muon、KDA lower-bounded decay。

## 我保留的两点

- SC 的证据链还窄：Qwen3-0.6B（Countdown）和 Qwen3-30B-A3B-Base（INTELLECT-2 math），且 TIM 是**故意放大**的（因为测试很难在短 run 里用自然设定跑出统计显著差异）。所以我说“像范式级”，但“近两年最大突破”得等 frontier 规模复现。它论文里也提到业界分歧（有人见 fp8 rollout 很稳，有人在 bf16 采样下照样 diverge），SC 的解释是同一 drift 的时间尺度问题，有几分自洽但未定论。
- 架构那些手段 DSV4 自己承认机理不明；clamp 到底是不是无损（他们说无性能损失），以及 softcap 的 $\beta$ 取值是否普适，这些是配方级经验，不是 SC 那种可证的估计量修正。两条线解决不同层面的问题：SC 管“估计量 drift”，clamp/残差/QAT 管“低精度表示 + outlier”，一个要 logprob 接口，一个要架构与训练配方配合。SC 把前一层的“工程对齐”降级为算法项，后者让“原生 fp4 权重 + fp8 激活”在长程 RL 里真的能跑——所以你两个方向的直觉我都同意，只是版本要按上面修正。
