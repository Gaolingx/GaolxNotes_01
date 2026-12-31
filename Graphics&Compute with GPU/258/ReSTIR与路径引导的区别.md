# ReSTIR与路径引导的区别

## 🧑‍💻 User

restir di/gi/pt严格意义上不算路径引导path guiding？

---
## 😀 默认助手 (7)

## 结论

**严格按文献的分类来说：不算。** ReSTIR DI/GI/PT 属于 **resampling / sample reuse（重采样与样本复用）** 这一族，具体来说是 RIS / GRIS（generalized resampling importance sampling）加时空 reservoir；而 **path guiding（路径引导）** 指的是另一件事：**在场景中显式地学习、表示并查询一个采样分布（通常是某个顶点上的方向分布或路径分布），然后用这个分布去采样新的方向或路径**。

两者目标相同：都用（近似）被积函数的分布做重要性采样来降方差；但机制不同：**一个是“造分布、按分布采样”，另一个是“从已有的候选样本池里挑”**。

---

## 判据对比

| 维度 | Path Guiding（严格意义的路径引导） | ReSTIR DI/GI/PT |
|---|---|---|
| 操作对象 | 方向或路径的**概率分布** $p(\omega)$ | 一批**已生成的候选样本** $\{x_i\}$ |
| 是否产生新方向 | 是，按学到的 PDF 采样 | 否（DI/GI 只是选择与重加权；PT 复用并做 shift/connect，仍是在池子里挑） |
| 分布表示方式 | **显式、可查询、可插值**：vMF 混合、dTree/八叉树、hash grid、神经网络 | **隐式、经验式**：只在当前 shading point 的 reservoir 内有效，不可跨点查询 |
| 学习或拟合 | 有，在线拟合 incident radiance 或 importance 场 | 无拟合，只有加权 reservoir 合并 |
| 信息源 | 历史光线样本 → 全局辐射度模型 | 邻域像素与上一帧的 reservoir（依赖时空相关性） |
| 偏差性质 | 在线学习会让 PDF 依赖样本本身 → 严格无偏性被破坏（通常只有一致性） | RIS 本身无偏，但时空复用跨了不同积分域 → 需 validation、随机复用等控制偏差，实时实现常接受有偏 |
| 典型强项 | 更难处理的传输：高光泽、SDS、caustics、介质、portal、小光源、相机侧首次方向就难命中 | 海量光源、动态场景、实时、路径退化（PT） |
| 并行性 | 显式 PG 可并行；MCMC 类引导不可 | GPU 并行、无 Markov 链 |

---

## 为什么容易混为一谈

<details>
<summary>展开：功能上确实“像”，所以口头上常被归为一类</summary>

1. **两者的目标分布本质上是同一个**：都是 $f(x)L_i(x)$ 这个乘积。PA 有 product importance sampling（Herholz et al. 2016），ReSTIR 的 RIS 目标也是这个乘积，只不过前者拟合模型、后者用候选样本经验估计。
2. **ReSTIR 的 RIS 其实隐式定义了一个目标分布**。若 proposal 为 $p_i$、权重 $w_i(x)=f(x)/(M p_i(x))$，则
   $$\hat p(x)\ \propto\ \frac{1}{M}\sum_{i=1}^{M} w_i(x)\,p_i(x)\ \propto\ f(x)$$
   也就是说，它**等价于**“用一个候选池加权得到的经验分布对 $f$ 做一次重要性采样”。这层数学上的相似性正是混淆的源头。
3. **时间复用本质上也是“用过去的信息指导当前的采样”**，在广义上确实是一种 adaptive/guided sampling；PPT 与 GDC talk 里“ReSTIR 也算一种引导”的说法多半来源于此。

但差别在“**模型 vs 一次性的样本**”：path guiding 给你一个**连续、可复用、可查询的分布**（同一点可以反复采样，任意 BSDF 都能乘上去），ReSTIR 只给你**一次性的样本选择结果**。没有连续分布模型，就谈不上在严格意义上的引导。

</details>

<details>
<summary>展开：ReSTIR DI 的特殊性——它甚至不“引导方向”</summary>

ReSTIR DI 本质上属于 **many-light / light-selection importance sampling 的复用版**（与 lightcuts、importance-driven light sampling 同族），它在光源维度上选样本，与方向分布建模无关。把它叫 path guiding 就更牵强了。

ReSTIR GI 开始对次级方向或路径做复用，ReSTIR PT（Lin et al. 2022，GRIS 框架）复用整条子路径并做 shift 变换，**“引导路径选择”的直觉最强**；但它依然是通过“从已有样本池中挑选并重加权”来实现的，作者本人也是把它定位为 **generalized resampling & reuse** 框架，而不是 path guiding。

</details>

---

## 实践上怎么表述比较稳妥

- 严谨写法：
  > “ReSTIR 是一种基于 reservoir 的 **时空重要性重采样（spatiotemporal importance resampling）** 方法；它与 path guiding 同属重要性采样的方差缩减手段，但属于 **resampling/reuse** 家族，而不是通过学习显式辐射度分布来采样。”
- 需要强调互补性时：
  > “Path guiding 与 ReSTIR 目标分布一致、机制正交：前者提供**全局可查询的连续分布**，处理‘根本采不到’的难传输；后者提供**可并行的一次性样本复用**，处理‘采到了但利用率低’的多光源/动态场景。二者可以混合（用 PG 分布作为 RIS 的 proposal，或让 reservoir 携带分布信息）。”

**一句话**：严格意义上，ReSTIR DI/GI/PT 不是 path guiding；广义的“引导采样”说法能成立，但写论文、做 taxonomoy（分类）时应当把它们分在 resampling 与 path guiding 两个不同的分支。

---
## 🧑‍💻 User

那RTXPT1.9的NEE-AT算吗

---
## 😀 默认助手 (7)

## 结论

**严格意义仍然不算 path guiding**——但它是 RTXPT 中**最接近“引导”精神**的那类东西：它确实在**构造并查询一个显式的、自适应的采样分布**，并且**从该分布中采样**；只是这个分布定义在“**选哪个光源（离散光源索引）**”这个域上，而不是在“**往哪个方向射**”的方向/路径空间域上。

官方自己的措辞也是这个意思（`Docs/Design.md`）：

> “Guided light sampling, provided by NEE-AT (our **feedback-based, temporally adaptive light importance sampling**), is essential for high baseline signal quality.”

并且同一份文档在说 SHaRC 时明说：

> “Without SHaRC (**and with no path guiding**), the indirect path-traced signal is too noisy…”

——RTXPT 自认**没有** path guiding。

---

## NEE-AT 1.9 实际做了什么（据 Design.md 与 `Rtxpt/Shaders/Libraries/NEE-AT/*`）

<details>
<summary>展开：算法结构（global sampler + per-tile local sampler + 反馈 reservoir）</summary>

1. **Global light sampler**（Early Light Update 构建）
   - 光源列表：envmap 四叉树 proxy 光源 + 解析光 + 发光三角形 + light clusters（1.9 起支持到 **2M** 光源，并把密集发光三角形聚簇成 light LOD）。
   - 每个光源的权重 = **光源发射功率** × **上一帧的 per-pixel 采样反馈**（“one contribution-weighted light pick per pixel”）——大致是
     $$w_i \;\propto\; \text{power}_i \cdot \text{feedback}_i^{\gamma}$$
     代码里 `DAMPEN_GLOBAL_FEEDBACK_EXP = 0.65`（全局反馈做衰减，“已被全局高概率选中的光源不必再高权重”），`BOOST_FEEDBACK_EXP = 0.40`（**新出现/变化的光源**额外 boost）。
2. **Local (per-tile) sampler**（Late Light Update 构建）
   - 每个屏幕 tile 一个局部采样器（Low: 8×8 tile / 128 proxies；High: 256；Ultra: 6×6 / 512，二分查找 8–10 步）。
   - 由上一帧 per-pixel feedback 经 **深度/运动矢量重投影 + 遮挡拒绝** 得到，即**屏幕空间**结构，不是世界空间附着在表面点上的辐射度场。
3. **反馈怎么来的**
   - 主 pass 里每像素做一次**贡献加权**的光源 pick，写进 `FeedbackReservoir`——一个加权蓄水池（`Add` 按 $w/\sum w$ 概率替换、`Merge` 合并邻域），只保留“候选光源索引 + 总权重”，注释写着 *“our reuse is entirely statistical, we don't actually keep the weights”*。
   - 另有 ping-pong 的 current/historic 权重缓冲、2×2 tile 的 **early feedback** 低分辨率预通道处理 disocclusion、以及可选的 **BSDF 命中发光面/天空的反馈**（加速收敛但可能增加收敛后噪声）。
4. **它怎么用这个分布**：按权重**抽一个光源索引，再新发一条 shadow ray**。用的是**分布**，不是从样本池里挑。

</details>

---

## 逐条对照上次的判据

| 判据（严格 path guiding） | NEE-AT 1.9 |
|---|---|
| 是否构造**显式**分布 | ✅ per-light 权重 + per-tile 局部采样器，可查询、可反复采样 |
| 是否**从分布采样**（而非从样本池挑） | ✅ 按分布抽光源再发新阴影射线 |
| 域是不是**方向 / 路径空间** | ❌ 离散**光源索引**域；完全不涉及 BSDF 方向分布 |
| 空间结构 | ⚠️ **屏幕空间 tile** + 重投影；不是世界空间逐点可查询的辐射度/importance 场 |
| 是否用历史样本学习 | ✅ 上一帧贡献反馈 |
| 是否严格无偏 | ❌ 权重依赖历史样本 → 有偏（与在线 PG 一样是“一致性换质量”）；用 power prior、boost、反馈衰减兜底 |
| 引不引导次级/路径方向 | ❌ 只决定 NEE 连哪盏灯 |

---

## 更准确的定位：“光源选择域”的引导采样

把两个域并列看，结构就清楚了：

| | **显式分布 + 采样** | **样本池重采样** |
|---|---|---|
| 方向 / 路径域 | **path guiding**（dTree / vMF / neural） | RIS / **ReSTIR GI/PT**（GRIS） |
| 离散光源域 | **NEE-AT**（guided light sampling / adaptive light importance sampling） | **ReSTIR DI**（reservoir 选光源） |

- 所以：**NEE-AT ≈ 光源选择域里的 path guiding**，和 ReSTIR DI 解的是同一个问题（direct lighting 的光源选择），只是前者“学分布再采样”，后者“从 reservoir 里重采样”。
- 这也是它和上次说的 ReSTIR 的**本质差别**：NEE-AT 真的有 PDF、真的按 PDF 抽新样本；ReSTIR 只有一次性的加权样本选择，没有可查询的分布模型。
- 但它和 path guiding 的差别同样是本质的：path guiding 的“分布”是**逐顶点、方向域、可乘 BSDF** 的；NEE-AT 的“分布”是**屏幕 tile 级、离散光源索引**的，对“BSDF 方向采不到光”的难点（高光泽 SDS、caustics、相机侧难命中）完全无能为力——那正是 PG 的用武之地。

**名词建议**：论文/严谨场合写 *guided (adaptive) light importance sampling* / *guided light sampling* 或 *light sampling distribution adaptation*，不要写 *path guiding*；中文口语里说“NEE-AT 是一种光源域的引导（光选引导）”是可以接受的，但和 SIGGRAPH 语境的 path guiding 不是一回事。

顺带一句 RTXPT 1.9 的现状：在默认 DLSS-RR 流程里，**ReSTIR DI/GI 只是 fallback**，主路径是 NEE-AT + SHaRC + DLSS-RR，整条线依然没有传统意义的 path guiding（差异全部交给去噪和缓存来补）。
