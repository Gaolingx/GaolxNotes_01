# MoE权重融合与专家合并

## 🧑‍💻 User

我们发现 MOE不一定要topK gather、还可以把FFN权重融合在一起形成一个新的FFN 然后我们发现这个想法25年就有人搞过了

---
## 😀 默认助手 (7)

## 先说结论

1. 把这个操作写成公式后，它的一般形式早在 2019 年就被提出过（CondConv 中 $\tilde W=\sum_i\alpha_i(x)W_i$），2023 年 SMEAR 直接把它称为 “soft merging”，用于让路由可微。因此，2025 年并不是“第一次有人做”，而是这个做法重新出现在 serving 场景中的一次回归。
2. 但更关键的是：如果只按“每个 token 把 top-k 的 $\alpha_i$ 拿去加权平均专家权重，再跑一次 FFN”这个最朴素的形态来做，代价计算很可能会不划算，因为它的 MAC 比 top-k gather 多，HBM 字节却完全一样。 因此，那篇 2025 年的文章一定还绑定了别的结构（共享基底、低秩、分组摊薄或分布式换通信中的某种），否则无法解释它的收益。
3. 真正没有被做掉的空间，是把“融合是近似”这一缺陷转化为一个可训练的约束：只要让被共同选中的专家的 up 投影共线，融合就会严格成立。这是架构层面的事，比“再写一版 kernel”更有价值。

---

## 一、先把想法写成公式

专家 $i$：$E_i(x)=W_{2i}\,\sigma(W_{1i}x)$，$W_{1i}\in\mathbb{R}^{h\times d}$、$W_{2i}\in\mathbb{R}^{d\times h}$，gate 权重 $\alpha_i\ge 0,\ \sum_{i\in S}\alpha_i=1$。

$$\text{top-k gather：}\quad y=\sum_{i\in S}\alpha_i\,W_{2i}\,\sigma(W_{1i}x)$$

$$\text{权重融合：}\quad \tilde W_1=\sum_{i\in S}\alpha_i W_{1i},\quad \tilde W_2=\sum_{i\in S}\alpha_i W_{2i},\quad \tilde y=\tilde W_2\,\sigma(\tilde W_1 x)$$

这两个式子的差别只有一处：$\sum$ 与 $\sigma$ 能否交换顺序。所有的问题和所有的机会都在这里。

---

## 二、代价计算（这一步决定 novelty 在哪里）

设 $h\cdot d$ 为单个专家矩阵的元素数，忽略 dispatch 的激活字节：

| 方案 | 读权重字节 | MAC（每个 token） | 不规则性 |
|---|---|---|---|
| top-k gather | $2khd$ | $2khd$ | dispatch/combine + grouped GEMM（$k$ 个形状不一的 GEMM） |
| 逐 token 融合 | $2khd$ | $2khd+2hd$ | 一次规则 dense GEMM，无 scatter/gather |
| 按 expert-set 分桶融合（组内 $T$ 个 token 共用一个 $\tilde W$） | $\dfrac{2khd}{T}+2hd$ | $\dfrac{2hd(k-1)}{T}+2hd$ | 同上 + 分桶开销 |

由此可以得出几个不那么讨喜的结论：

- **在 decode、bsz=1 的情况下，逐 token 融合是严格亏的**：两种方案读取的权重字节数相同，而融合还要多计算一次 FFN 的权重，以及 $k-1$ 次矩阵加法。它唯一省下的是 kernel launch、grouped GEMM 的分片和 dispatch 的同步开销；这些开销确实存在，尤其当 $k$ 很大时，例如细粒度 MoE 的 top-32/64 会变成 64 个“1 个 token 的 GEMM”，延迟基本由这些开销决定。但这属于系统工程优化，用“算得更多但请求更少”换取性能。
- **在 prefill 场景下基本行不通**：per-token 的 $\tilde W$ 意味着每个 token 都有一组不同的权重，GEMM 无法合并，会被迫按照 expert 签名分桶；而 $C(64,6)$ 这个量级的签名组合基本没有重复。因此，融合只在 decode 场景下有意义。
- **只有当 $\tilde W$ 能被摊薄，或者能被更省地构造出来时，这笔代价才可能划算**；这指向两条真正有可行性的路线：
  - 专家参数化改成 base + 低秩增量：$W_{1i}=W_1^{(0)}+u_iv_i^\top$。此时 $\tilde W_1=W_1^{(0)}+\sum_i\alpha_i u_iv_i^\top$，基底只读一次，可以跨所有 token 与所有专家摊薄，代价从 $O(khd)$ 降到 $O(hd+k(h+d))$。
  - 在分布式或 expert-parallel 场景中：把 all-to-all token dispatch 换成通信量极小的权重增量广播；省下的是激活字节，这条路线换来的收益是真实的。

> 如果那篇 2025 年的工作给出的收益数字是在“单机、bsz=1、纯逐 token 融合”的条件下测得的，那么按上面的方案，从 FLOPs 与 HBM 字节来看应该持平或亏本。我建议你直接查看它的 baseline 是如何开启的，例如它是否把 grouped GEMM 换掉了，或者它实际比较的是 dispatch 开销。

---

## 三、误差来源：融合严格成立的条件

<details>
<summary><b>误差界与精确性条件（展开看推导）</b></summary>

设 $\sigma$ 为 1-Lipschitz（ReLU；SiLU/GELU 在局部满足该性质），$B=\max_{i\in S}\lVert W_{2i}\rVert_2$：

$$y-\tilde y=\sum_{i\in S}\alpha_i W_{2i}\big[\sigma(W_{1i}x)-\sigma(\tilde W_1 x)\big]$$

$$\Rightarrow\ \lVert y-\tilde y\rVert\ \le\ B\,\lVert x\rVert\sum_{i\in S}\alpha_i\big\lVert W_{1i}-\tilde W_1\big\rVert_2$$

右边就是被选中的 $W_{1i}$ 的加权平均绝对偏差，也就是路由离散度。这是一个可以直接测量的量：取验证集，统计同一次 top-k 里 $W_{1i}$ 的余弦相似度，或者 $\mathrm{pre\text{-}act}$ 的 cos；如果它很低，就说明“在现成 checkpoint 上逐 token 融合”不可行，不必做实验就已经有了结论。

精确性条件更明确：若 $W_{1i}=c_iW_1$，$c_i>0$，且共同作用于同一方向，则在 $\sigma$ 正齐次（ReLU）的条件下有

$$\sigma(\tilde W_1x)=\Big(\sum_j\alpha_jc_j\Big)\sigma(W_1x)\ \Rightarrow\ y=\tilde W_2\,\sigma(\tilde W_1x)\ \text{严格成立},\ \ \tilde W_2=\frac{\sum_i\alpha_ic_iW_{2i}}{\sum_i\alpha_ic_i}$$

也就是说：up 投影共线且同向，并且 down 投影按 $c_i$ 重归一后再融合。SiLU/GELU 不是正齐次，但误差仍由上面的离散度界控制。

工程上这句话可以翻译成一个架构原则：**让 MoE 只在下投影上“专家化”（share-up / vary-down），融合就是零误差的**；此时推理就是一个 up-GEMM 加一个融合后的 down-GEMM，没有 gather，也没有近似。

</details>

---

## 四、相关工作的脉络

| 工作 | 融合位置 | 粒度 | 目的 | 和你这个想法的差别 |
|---|---|---|---|---|
| CondConv (2019) | $\sum\alpha_iW_i$ 直接合并卷积核 | per-example | **效率** | 结构完全相同，只是属于 CNN 时代 |
| SMEAR (2023, 2306.03745) | 加权平均全部专家参数 | per-token | 让路由可微 | 明确提到“不显著增加计算” |
| MergeMoE (2510.14436) | 从输出视角做最优合并矩阵 | 静态 | 压缩 | 完全丢弃路由 |
| REAP (2510.13999) | 主张剪枝优于合并 | 静态 | 压缩 | 指出合并存在“失去细粒度路由控制”导致的不可约误差 |
| Sub-MoE (2506.23266) / PuzzleMoE (2511.04805) / NAMEx (2510.16138) / RoleMerge (2608.04454) / UniMoMo (2608.08627) | 静态专家池合并 | 静态 | 压缩/部署 | 属于另一个问题（缩小专家池） |
| MoL / 递归 Transformer 的 expert merging (2512.12880) | 推理时剪成单个 adapter | 静态 | 部署 | 最接近“融合成一个 FFN”，但为 LoRA 专家 |
| ExFusion (2603.27965) | 训练中合并成单个专家前向 | 全局 | 训练效率 | 代数相同，目标为训练 |

要点在于：**“expert merging”这个短语在 2025 年之后基本被压缩工作占用了**（目标是缩小参数池），而你所说的是运行期的 per-token 权重融合（目标是换掉 gather 和 grouped GEMM）。两者代数相同、目标完全不同，检索时很容易被淹没。这也是为什么你只能靠记忆找到那篇 2025 年的文章。

---

## 五、如果还想继续推进，剩下的空间（按可行性排序）

1. **把“近似”变成“可训练”**（我认为最值得做）：加一个 merge-compatibility 正则，约束共同路由的专家，使其 $W_1$ 共线、pre-activation 同向；或者直接改成 share-up / vary-down 参数化，使融合**零误差**。这样“k→1”就不再是近似技巧，而是架构保证，它的贡献会从“一个 kernel 优化”升级为“一种可证明无损的 MoE 推理形式”。
2. **base + 低秩增量参数化**，让 $\tilde W=W^{(0)}+\sum\alpha_iu_iv_i^\top$ 的构造成本摊薄到 $O(hd+k(h+d))$，使代价计算真正划算（此时读取字节少于 $2khd$，才有实质收益）。
3. **先做诊断，再决定是否写 kernel**：测量 $\sum_i\alpha_i\lVert W_{1i}-\tilde W_1\rVert$ 在真实模型（Mixtral、DeepSeek、Qwen-MoE）上的分布，按层、按 token 位置和按任务类型分别观察。如果结论是“只有少数层或少数 token 的离散度足够低，所以可以做自适应 k→1”，这本身就可以支撑一篇论文，而且结论对社区有用，因为它是负结果也能发表。
4. **分布式场景换通信**：用权重增量广播替代 token all-to-all，压缩比 = (激活字节)/(增量字节)；在 decode 且小 batch 时，这可能是唯一条件成立的收益来源。
5. 纯 kernel 层面的“不物化 $\tilde W$”（片上融合，节省 launch 与 sync）：只有工程价值，审稿人会问“为什么不用 grouped GEMM”，需要非常强的硬件理由。

---

## 六、需要你确认的事项

你那篇 2025 年的工作，能不能给出标题或 arXiv 号？我搜到的 2025 年“expert merging”几乎全是静态压缩路线（MergeMoE、REAP、Sub-MoE、PuzzleMoE、NAMEx），**没有**找到明确以“逐 token 把 top-k 权重融合成单个 FFN 以消除 gather”为核心主张的文章，只能靠你给的信息来定位。拿到题目后，我会逐条核对它的差别：它的代价计算是否成立、误差如何处理、在 prefill 场景下如何处理、是否做了 base + 低秩结构。如果它已经把第 1、2 条做了，那你的 delta 就要往“无损性证明 + 自适应 k”这个方向走；如果它只是朴素融合加上一个 kernel，那么在我看来，这反而给你留了很大的空间。
