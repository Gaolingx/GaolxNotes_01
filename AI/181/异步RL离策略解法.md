# 异步RL离策略解法

## 🧑‍💻 User

async rl的off policy问题各家怎么解决的

---
## 😀 默认助手 (7)

# Async RL 的 Off-Policy 问题：各家解法综述

## 一句话总结

async RL 的“off-policy”其实是**四件事**叠在一起：**stale（权重版本滞后）**、**train–inference mismatch（vLLM/SGLang 与训练引擎算出的 logprob 不一样）**、**partial rollout / 权重在途更新（一条轨迹由多个版本拼成）**、**buffer 复用**。各家做法可归到三条主线：**系统侧把 staleness 关进笼子**、**算法侧做 importance correction（clip / mask / 解耦 trust region / 序列级 ratio）**、**从源头消掉 mismatch（路由 replay、重算 logprob、确定性 kernel）**。2025 年的代表是 AReaL 的 Decoupled PPO、IcePop、TIS、CISPO、GSPO、M2PO；2026 年则往「第二矩 / 熵归一化 trust region、ESS 自适应、advantage/critic 侧校正、sampler 不可信时的 Gumbel substitution」走。

---

## 二、先把问题拆开

设行为策略为 $\mu$（真正采样时的那个策略），learner 为 $\pi_\theta$。token 级 ratio 为 $w_t=\frac{\pi_\theta(a_t\mid s_t)}{\mu(a_t\mid s_t)}$。

| 来源 | 具体表现 | 为什么麻烦 |
|---|---|---|
| **Staleness（版本滞后）** | rollout 用的是 $k$ 个版本前的权重 | $\mu=\pi_{\theta_{t-k}}$，$k$ 越大 IS 方差越大 |
| **Train–inference mismatch** | 同权重下训练引擎和推理引擎的 $\log p$ 不同：精度（FP8/BF16）、kernel、KV 量化、top-p 截断、**MoE 路由翻转** | ratio 系统性偏离 1；Ring-1T 给出“误差复合”结论 $\delta_{t+1}\ge(1+\tfrac{\eta}{2}\mu)\,\delta_t$ |
| **轨迹拼接** | 打断续写 / in-flight 权重更新 / partial rollout：一条轨迹的 token 来自 $\theta_t,\theta_{t+1},\dots$ | 破坏 PPO 的“同一 $\pi_{\text{old}}$”假设 |
| **Buffer / 多轮更新** | PPO 多个 mini-batch epoch、replay buffer | 同一批数据被反复用 → 隐式 off-policy |

一句话：**无偏的 IS 方差爆炸，clip 掉的有偏**——各家就是在这个权衡里选不同切法，外加把 staleness 限在算法扛得住的范围内。

---

## 三、六条技术路线（各家在此打擂台）

### A. 系统侧：把 staleness 关进笼子

- **AReaL（蚂蚁 inclusionAI + 清华 IIIS）**：显式 staleness 上限 $\eta$，提交生成请求时强制
  $$\left\lfloor \frac{N_r-1}{B}\right\rfloor \le i+\eta$$
  超限的请求直接拒绝，并且**优先消费最旧的样本**。消融显示 $\eta\le 8$ 时最终性能几乎不掉。另外有 **interruptible generation**：生成中途被新权重打断 → 丢弃 KV cache、用新权重重算 KV 后继续。
- **PipelineRL**（arXiv 2509.19128）：**in-flight weight updates**——生成过程中把最新权重不断推给推理引擎，把数据新鲜度拉到接近 on-policy，同时保住利用率（约 2× 加速）。
- **AsyncFlow**（arXiv 2507.01663）：producer–consumer 流式架构，**在 staleness 阈值内“推迟参数更新”**来自动重叠。
- **C3PO++（Ring-1T）**：token budget 下动态切分长 rollout，解决长尾、让超长序列可续写复用。
- **Partial rollout（Kimi K1.5 / K2）**：长尾轨迹暂停、下一轮 RL iteration 续写（代价是天然跨版本，见 C/D 的算法侧补偿）。
- **“true on-policy”**（Miles v0.1，RadixArk，基于 slime）：把 rollout 与训练的 logprob/路由彻底对齐，尽量让 mismatch 不存在。

> 经验结论（AReaL 消融）：**即使换了算法，staleness 无限大仍然劣于 oracle**——算法不能替代 staleness 控制。

### B. Token 级：截断 / 掩码 / 权重侧 clip

- **TIS（Truncated Importance Sampling，Yao et al. 2025）**：$w_t=\min\!\left(\frac{\pi_\theta}{\pi_{\text{infer}}},\,C\right)$，权重 detach 后乘梯度。事实标准 baseline，几乎所有框架都有一键开关（slime、verl、AReaL 的 recipe 等）。
- **MIS（Masked IS）**：ratio 越界就**把该 token 的梯度置 0**（只 mask 不 scale）。
- **IcePop（Ring-1T，Ling Team / inclusionAI）**：双边界 mask + train 侧 ratio：
  $$\mathcal M(k)=\begin{cases}k,& k\in[\alpha,\beta]\\ 0,&\text{otherwise}\end{cases},\qquad k=\frac{\pi_{\text{train}}(\cdot;\theta_{\text{old}})}{\pi_{\text{infer}}(\cdot;\theta_{\text{old}})}$$
  即用**训练引擎**的 $\pi_{\text{train}}(\theta)/\pi_{\text{train}}(\theta_{\text{old}})$ 算 PPO ratio，用 train/infer 的**概率差异比**做 token 级屏蔽，只保留 $\alpha\le k\le\beta$ 的 token，其余全部丢弃。专门针对 MoE 的 train–inference mismatch。
- **CISPO（MiniMax-M1）**：给 IS 权重做「截断 + stop-grad」，不 clip 策略梯度项本身：
  $$\mathcal L=\mathbb E\Big[\operatorname{sg}\big(\operatorname{clip}(r_t,0,C)\big)\,\hat A_t\,\log \pi_\theta(a_t\mid s_t)\Big]$$
  方差小、对长 CoT 稳。
- **2026 的变体**（<details>里展开）：**GIPO**（用 log-ratio 的高斯软权重替代硬 clip）、**DPPO**（把 PPO 的 ratio 近端判据换成 behavior/train 的**概率散度**）、**Predictive Divergence Masks**、**ENTR**（用 token 熵归一化 ratio 再设阈值）、**Score Centering**、**SN-Bridge**（自归一化 + baseline 联合归一化）、**Gumbel Substitution**（不信任 sampler 上报的 $q$，用公共 Gumbel 噪声让 trainer 自己“重采”）。

### C. 序列级 IS / trust region 的形状

- **GSPO（Qwen）**：序列级 ratio
  $$\omega_i(\theta)=\left(\frac{\pi_\theta(y_i\mid x)}{\pi_{\theta_{\text{old}}}(y_i\mid x)}\right)^{1/|y_i|}=\exp\!\left(\frac1{|y_i|}\sum_t \log\frac{\pi_\theta(y_{i,t}\mid\cdot)}{\pi_{\theta_{\text{old}}}(y_{i,t}\mid\cdot)}\right)$$
  再对 $\omega_i$ 做 clip。长度归一化让 MoE 与长 CoT 稳定，Qwen3 起作为主力目标。
- **M2PO（“Prosperity before Collapse”，CMU，2510.01161）**：约束 importance weight 的**二阶矩**，只 mask 极端 outlier；stale 到 **256 个优化步**仍匹配 on-policy，clip token 比例从 1.22% 降到 0.06%。
- **VESPO**（2602.10693）：变分形式推出序列级 IS 权重的闭式 reshaping kernel，带显式方差上界，staleness 64× 仍稳。
- **Tapered Off-Policy REINFORCE**（NeurIPS 2025）、**F-TIS**（2026）等：按 staleness 对 IS 衰减 / 过滤。

### D. 解耦 PPO：换 trust-region 锚点

**AReaL 的 Decoupled PPO**（源自 Hilton et al. 的 batch-size-invariance）——把 behavior policy 和 proximal policy 拆开：

$$J(\theta)=\mathbb E\Bigg[\sum_t \frac{\pi_{\text{prox}}}{\pi_{\text{behav}}}\min\Big(u_t^{\text{prox}}\hat A_t,\ \operatorname{clip}\big(u_t^{\text{prox}},1-\epsilon,1+\epsilon\big)\hat A_t\Big)\Bigg],\qquad u_t^{\text{prox}}=\frac{\pi_\theta}{\pi_{\text{prox}}}$$

- $\pi_{\text{behav}}$ 只负责 IS 纠偏（$\pi_{\text{prox}}/\pi_{\text{behav}}$ 是 detach 系数）；
- $\pi_{\text{prox}}$ 是“近期策略”（实现 = 每次 update 前的参数），trust region 围绕它而不是围绕陈旧的 behavior policy；
- 附带好处：Proposition 1 证明**一条轨迹由多个版本拼成 ≡ 存在单一 behavior policy**，所以 interruptible generation 合法。
- 消融（1.5B，math，AIME24）：$\eta=4$ 时 naive PPO 23.3 → decoupled 42.2；$\eta=8$ 时 35.7 → 41.0。
- **A-3PO**（2512.06547）：$\pi_{\text{prox}}$ 每步额外前向太贵 → 用插值近似，1.8× 加速，已在 AReaL 仓库。

### E. 把校正做到 advantage / critic 侧

- **COPC**（2610.09597）：只看 policy 侧不够，**advantage 也有 staleness**（behavior policy 续写造成的误差）；联合校正 = token 级 ratio masking + 对 TD residual 做双侧 clipped-ratio 加权；64 步 staleness 仍稳，1.7× 加速。
- **BRACE**（2609.09783）：**stale critic** 会被旧 behavior policy 拉偏 → 前缀有限 horizon 校正 + 常数权重 MC 尾；50 步 off-policy 稳定，2.46× 加速。
- **VCPO**（MIT HAN Lab, Song Han；2602.17616）：高 staleness 下 IS 权重重尾 → **有效样本量 ESS** $=\frac{(\sum w_i)^2}{\sum w_i^2}$ 崩溃 → 用 ESS 动态缩放学习率 + 闭式 min-variance baseline $\hat b^*=\frac{\sum_i w_i^2\hat A_i}{\sum_i w_i^2}$（不需要 critic）；128 步 off-policy 稳定，2.5× 加速。

### F. 从源头消掉 mismatch

- **R3: Rollout Routing Replay**（2510.11370）：记录推理引擎的 MoE 路由分布，训练时 replay，显著降低 KL；比 GSPO / TIS 更稳。
- **RDC: Router Drift Control**（2610.21682）：R3 会引入梯度偏差 → 改用“路由分歧”当 staleness 信号做 **sequence-level 过滤**；与 TIS 组合比 TIS 高 5.5 分。
- **PR2: Predictive Routing Replay**（2606.00395）；**QaRL**（量化推理对齐的 RL，ACL 2026）。
- **确定性 kernel**：Thinking Machines 的 *Defeating Nondeterminism* 指出 batch-invariance 问题——把 mismatch 在 kernel 层消掉，而不是事后校正。
- **训练侧重算 logprob**：AReaL/IcePop 都用**训练引擎**算 $\theta_{\text{old}}$ 的 logprob 做 ratio，避免 infer 侧概率“污染”目标函数。

---

## 四、各家速查表

| 团队 / 项目 | 场景 | Off-policy 处理 | 备注 |
|---|---|---|---|
| **AReaL**（蚂蚁 inclusionAI + 清华） | 全异步 | staleness cap $\eta$ + Decoupled PPO（$\pi_{\text{prox}}$）+ interruptible generation；A-3PO 近似 $\pi_{\text{prox}}$ | 2.77× 加速，$\eta\le8$ 几乎无损 |
| **Ling / Ring（IcePop）** | 1T MoE，全异步 ASystem | train/infer 比双边界 mask；PPO ratio 用 train 侧概率；C3PO++ | 针对 train–inference mismatch |
| **Qwen** | 同步为主 | **GSPO** 序列级 IS ratio | 长度归一化 |
| **MiniMax（M1/M2）** | — | **CISPO**：clip IS 权重 + stop-grad | 轻量稳定 |
| **Moonshot Kimi** | colocated 同步（K1.5/K2） | K1.5 的 OMD 式目标 + **partial rollout**；MoE 路由一致性（R3 系） | K2 报告：partial rollout 只为解决长尾 |
| **CMU（M2PO）** | 高 staleness | 二阶矩 trust region | 256 步 staleness |
| **MIT HAN Lab（VCPO）** | 高 staleness | ESS 自适应 LR + min-var baseline | 128 步 staleness |
| **PipelineRL** | async 长序列 | in-flight weight update | ~2× |
| **AsyncFlow** | 流式异步 | staleness 阈值内推迟参数更新 | 1.59× 吞吐 |
| **Miles / slime**（RadixArk / 社区） | production、agentic | “true-on-policy” 对齐；slime 生态常用 TIS 等开关 | Miles v0.1：GLM-5.2 744B-A40B，64×GB300 |
| **开源框架** | verl（ByteDance）、ROLL（阿里）、Trinity-RFT、SkyRL、NeMo RL、Agent Lightning | 都提供 async 模式 + staleness 上限 + TIS 类开关 | 各家参数不同 |

<details>
<summary><b>展开：2026 年新方法清单（按类别）</b></summary>

- **Trust region 形状**：ENTR（熵归一化阈值，2607.22186，30 个版本 staleness，2.6×）、DPPO / Predictive Divergence Masks（2607.10848）、GIPO（2603.03955）、Stale-but-Stable（staleness-adaptive trust region）
- **序列级 / 变分**：VESPO（2602.10693）、Tapered Off-Policy REINFORCE（NeurIPS 2025）
- **无偏 + 低方差技巧**：Score Centering（2609.20807）、SN-Bridge（2612.08480）、Gumbel Substitution（2611.27375）
- **advantage / critic 侧**：COPC（2610.09597）、BRACE（2609.09783）
- **MoE 路由**：RDC（2610.21682）、PR2（2606.00395）、QaRL（ACL 2026）
- **系统**：DORA（2604.26256）、D-ARL（ICML 2026）、LlamaRL（2505.24034）、Relax、Miles v0.1（2609.08368）
- **诊断类**：*On the Origin and Evolution of Training-Inference Mismatch*（2610.40945）、*Zero-Mismatch Reference*（2605.14220）、*Missing Old Logits in Asynchronous Agentic RL*（2605.12070）
- **综述**：*Generate, Filter, Control, Replay: Rollout Strategies for LLM RL*（2605.02913）

</details>

---

## 五、实践怎么选（一页 checklist）

1. **先测 mismatch，再谈算法**：同权重下对比 infer 与 train 的 logprob 分布（KL、ratio 分位数）。mismatch 大（MoE/FP8）→ 先做 R3/RDC 路由对齐或训练侧重算 logprob，再上 TIS/IcePop。
2. **staleness 小（≤2–4 版本），mismatch 为主**：TIS（截断常数 2–5，权重 detach）+ mask 型（IcePop/MIS）。
3. **staleness 大（8–256 版本）**：换 trust-region 锚点——Decoupled PPO（+A-3PO 省前向）、序列级 GSPO/M2PO/VESPO，配 VCPO 的 ESS 自适应 LR。
4. **长序列 / 长 CoT**：优先序列级 ratio（GSPO、VESPO），避免 token 级连乘指数爆炸。
5. **Agentic 多轮**：advantage 侧也要校正（COPC/BRACE），并处理“跨版本轨迹的旧 logits 丢失”（2605.12070）。
6. **系统工程经验**：别让算法硬扛无限 staleness（AReaL 消融）；用 staleness cap、优先消费旧样本、in-flight 权重更新（PipelineRL）把“算法工作量”降到最低。
7. **有 critic 的 PPO**：注意 stale critic 的偏置（BRACE）；有 group baseline 的 GRPO 类可先用 VCPO 的闭式 min-var baseline 降方差。

---

<details>
<summary><b>参考文献（可点开看）</b></summary>

- AReaL: arXiv 2505.24298（v5, 2026-03）；A-3PO: 2512.06547
- Ring-1T / IcePop: 2510.18855；C3PO++ 同文
- PipelineRL: 2509.19128（TMLR 2026）；AsyncFlow: 2507.01663
- GSPO（Qwen）: 2507.18071；CISPO（MiniMax-M1）: 2506.13585
- M2PO: 2510.01161；VCPO: 2602.17616；VESPO: 2602.10693；ENTR: 2607.22186
- COPC: 2610.09597；BRACE: 2609.09783；R3: 2510.11370；RDC: 2610.21682
- Gumbel Substitution: 2611.27375；SN-Bridge: 2612.08480；Score Centering: 2609.20807
- Miles v0.1: 2609.08368；Kimi K2: 2507.20534；Asynchronous RLHF: 2410.18252（ICLR 2025）
- 诊断/综述：2610.40945、2605.14220、2605.12070、2605.02913

</details>

**可信度说明**：表中带 arXiv 编号的均来自论文原文（AReaL 的公式、IcePop 的目标函数、K2 的 RL 章节为逐段核对）；未编号的框架细节（如 slime/verl 的默认开关、GLM/DeepSeek 的内部做法）公开信息较少，用的是社区通行说法，拿不准的地方已改用“框架层提供”这类表述。
