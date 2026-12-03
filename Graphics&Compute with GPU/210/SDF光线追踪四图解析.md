# SDF光线追踪四图解析

## 🧑‍💻 User

image 1f1e176a2311985df14ea84d3e73c9e4.png b3fce5e03dc9c5b4a4c11c6c2e73e8b3.png a78ab1d4c88e5a0a1bfbf0d90847dbb6.png 分别解释这几张图

![image](assets/img-e1f302db-f5a5-4027-ad1d-138885ed3d16.png)

![1f1e176a2311985df14ea84d3e73c9e4.png](assets/img-838a0c56-15de-4d20-b1f6-718e2ba43b58.png)

![b3fce5e03dc9c5b4a4c11c6c2e73e8b3.png](assets/img-629bd7a9-f1c4-452a-bf73-9eef1d235851.png)

![a78ab1d4c88e5a0a1bfbf0d90847dbb6.png](assets/img-ac2d4d45-e5c2-4bc7-997e-71ff71c74304.png)

---
## 😀 默认助手 (7)

下面逐张解释这四张图（它们来自同一个技术演讲，讲的是**用有符号距离场（SDF）做光线追踪**、并与硬件光线追踪（HWRT）对比取舍的一套渲染方案）。

---

# 图 1：Mesh SDF Tracing（网格 SDF 的光线追踪基本流程）

<details>
<summary><b>这张图讲的是“如何用 raymarching 打到 Mesh SDF 表面并着色”的最小闭环</b>（点击展开细节）</summary>

**三条流程要点：**

1. **Raymarch and step mips** `[Aaltonen 2012]`
   用 mipmap 加速步进——离表面远时读**低分辨率 mip**（每 texel 覆盖很大一块空间，一步可以跨越很长的空区域），离表面很近时切换到**高分辨率 mip**（精度足够、不会穿模）。这就是自适应 sphere tracing：
   
   $$\mathbf{p}_{k+1} = \mathbf{p}_k + d_{\text{mip}_k}(\mathbf{p}_k)\cdot \mathbf{d},\qquad \text{mip}_k = f\big(d_{\text{mip}}(\mathbf{p}_k)\big)$$
   
   距离场越大 → mip 越低 → 步长越大；这正是“空区域大步跨越”的来源。

2. **Force 64th iteration to hit**
   把迭代次数硬性截断到 64 次。如果 64 步还没收敛，就**在当前位置直接判定为命中**。这是纯性能考虑：避免少数光线无限步进，产生难以预测的帧时间（tail latency）。副作用是极少数掠射光线会出现“假命中”（hit 距离略微不准），但视觉上几乎不可见。

3. **Evaluate normal at hit point，6 samples, ±0.5 voxel for gradient**
   命中后用**中心差分**求几何法线，6 个采样点（x/y/z 各 ±0.5 voxel），即
   $$\mathbf{n} \approx \text{normalize}\Big( \tfrac{\partial d}{\partial x}, \tfrac{\partial d}{\partial y}, \tfrac{\partial d}{\partial z}\Big)$$
   ±0.5 voxel 的偏移量很关键：太小会被量化噪声放大，太大会把细节法线抹平。
   最后**Sample surface cache**——法线只用来决定从预计算的表面缓存（卡片式辐照度/材质缓存）里怎么取光照，所以法线的质量会直接决定观感。

**下面三张对比图分别验证了链条上的每一环：**

| 图 | 内容 | 说明 |
|---|---|---|
| **Mesh SDF** | 灰白“泥巴”外观 | 只有几何与距离场求交/法线，没有材质与光照缓存，所以看起来像素模 |
| **Mesh SDF Normal** | 黄绿/青粉色块 | 法线可视化（法线编码成颜色）。可以看到侧面亮、顶面偏黄绿、凹陷处有色差——说明差分法线是正确的，没有噪点 |
| **Shaded Mesh SDF** | 有石头纹理、明暗、天光 | 用上面的法线去 surface cache 里采样材质+光照，得到最终结果 |

**结论**：这套“SDF 求交 + 差分法线 + 查表面缓存”的组合，能在不使用 RT Core 的情况下得到接近离线渲染的静态几何细节——代价是光照是**预计算/缓存**的（不能自由变化、动态物体受限）。

</details>

---

# 图 2：Tracing Tradeoffs（各种追踪方式的“成本—精度”权衡图）

<details>
<summary><b>这是一张定位图：横轴精度、纵轴成本，把所有候选方案摆在一条曲线上</b></summary>

**横轴 = Accuracy（精度）**，**纵轴 = Cost（成本，含 ALU、带宽、内存、遍历开销）**。图中那条斜向的明暗分界大致就是“性价比前沿”：越往左上，越不划算。

各个点逐个解释：

- **Global SDF（全局距离场，clipmap）**：成本最低、精度最低。因为它分辨率低（米级），只能表示大尺度遮挡，细节全丢。定位是“兜底”方案——保证任何情况下都有结果。
- **Linear Screen（线性屏幕空间追踪）**：在深度缓冲里线性步进。便宜，但只能追到屏幕内可见的东西，画面边缘会“断”，细长物体容易漏。
- **HZB Screen（层次 Z 缓冲屏幕追踪）**：用 Hi-Z 金字塔做分级步进，比线性屏幕追踪更快也更可靠，命中率更高；但本质仍是屏幕空间，屏幕外的东西照样追不到。
- **Mesh SDF**：每物体/每网格的距离场，精度明显高于 Global SDF，成本也明显上升。好处是**不依赖屏幕空间**（屏幕外的物体也能命中），是图 1 讲的那套。
- **HW + Surface Cache**：用 RT Core 做硬件求交（精度高、天然正确），但命中后只**查表面缓存**拿预计算辐照度，不做真正光照，所以精度/成本落在中间偏上。
- **HW + Hit Lighting**（虚线框 + 向上箭头）：“硬件求交 + 在命中点真正算光照”的多光源着色，成本已经**溢出图表**——箭头表示成本还在往上跑。

**演讲者的核心结论（图下文字）：**
- Global SDF 最快但最不准，**必须被更准的方法补足**（屏幕追踪或 Mesh SDF）。
- 硬件光追很准但很贵，而且**没有“降档”空间**——你没法像 SDF 那样调低分辨率/mip 来换性能，它一旦开启就是那个价。
- HW + Hit Lighting 贵到“off the graph”，实际项目里基本无法上（这也直接引出图 3 的实测）。

</details>

---

# 图 3：`"Lumen in the Land of Nanite"` – UE5 Demo 实测数据

<details>
<summary><b>用真实 Demo 场景把图 2 的“成本差”量化成毫秒数</b></summary>

**测试条件：PS5，1080p。**

| 项目 | Global SDF | HWRT（硬件光追） | 倍数 |
|---|---|---|---|
| Final Gather tracing | **0.94 ms** | **10.03 ms** | ≈ 10.7× |
| Reflection tracing | **0.04 ms** | **0.46 ms** | ≈ 11.5× |

**为什么差十倍以上？** 关键在场景的几何组织方式，也就是下面文字说的事：

> 这个场景本质上是 Nanite 的压力测试：洞穴表面**几乎每个点都被约一百个互相重叠的网格覆盖**。

- **HWRT** 需要让光线去**遍历每一个重叠的 BVH/mesh**，一条光线要穿过上百层三角形壳。这是几何求交次数随内容重叠度**线性恶化**——所以贵到“根本没法发布（never shippable）”。
- **SDF** 那边看到的是**已经合并（merged）的表示**：不管原场景堆了一百层还是三百层，距离场里就是“一个表面”。求交成本与**遮挡复杂度**基本无关。这就是 SDF 在这种“Nanite 式高密度重叠”内容上的结构性优势。

**下方三张图：**
- 左：整幅画面（石谷/峡谷景观），橙色方框标出被放大的区域。
- 中：**Global SDF** 的局部结果——暗、糊，细节和接触阴影丢失，只有很粗糙的大尺度遮蔽。
- 右：**HWRT** 的局部结果——细节明显更好，明暗层次更丰富，但代价是 10 ms 级别。

**要点**：这张图是“选择 SDF 而不是纯 HWRT”的**实证依据**——在 Nanite 级别的高重叠内容里，SDF 不是“省一点”的妥协，而是“能不能跑得动”的分界线；HWRT 的精度优势在这个内容上换不来可交互的帧时间。

</details>

---

# 图 4：Mesh SDF Cone Tracing（把“射线”换成“锥体”，用于软阴影/漫反射 GI）

<details>
<summary><b>从“细光线”升级到“有张角的锥体”，一次拿到预滤波的软结果</b></summary>

**三条技术要点：**

1. **Surface Cache mip selection based on cone intersection size**
   锥体与表面相交时，相交区域有一个半径。以距离 $d$、半角 $\theta$ 计：
   $$r_i = d\tan\theta$$
   然后按 $r_i$ 相对于 texel 尺寸选 mip 级别：
   $$\ell = \log_2\!\frac{r_i}{\Delta_{\text{texel}}}$$
   于是锥越粗、越远，就采越模糊的 mip。这就叫**预滤波（prefiltered）**：模糊量在物理上与锥的立体角一致，因此不会出现“模糊得不自然”或“采样不足产生噪点”。这正是它相对普通 raymarch 的核心增益——**用更少的采样拿到光滑的软阴影/漫反射，不需要去噪器**。

2. **Cone occlusion approximation using distance to surface**
   锥体“擦边没打中”怎么办？沿锥轴到表面的距离 $s$ 可以用来估计遮挡程度：近擦边 = 部分遮挡，远 = 不遮挡。演讲者指出这本质上是**一个透明度（transparency）问题**，于是可以近似
   $$\alpha \approx \text{clamp}\Big(1 - \frac{s}{r},\ 0,\ 1\Big)$$
   也就是把 SDF 的距离值当作“有多少百分比被挡住”的软遮挡度量（与软阴影/SDF 环境光遮蔽是同一套思路）。

3. **Separate surfaces blended with Weighted Blended OIT** `[McGuire 2013]`
   因为是**锥体**，一次可能同时“半命中”多个不同网格（而且顺序不确定，无法正常地前后混合）。解决方案是把这些部分命中当成半透明片元，用 **加权混合顺序无关透明** 累积：
   $$C = \frac{\sum_i c_i\alpha_i w(z_i)}{\sum_i \alpha_i w(z_i)},\qquad w(z)=\frac{1}{(\epsilon + z)^p}$$
   演讲者坦率地给出了局限：对**主光线 + 长距离**泄漏（leaking）很明显，但对**漫反射间接光的近距离**泄漏小得多——所以这套方法只用在 diffuse GI/软阴影这种场景里是合适的。

**下方两张对比图：**
- **Narrow cone（窄锥）**：接近普通光线追踪。阴影和接触遮蔽**边缘硬**、有锯齿/块状噪点（可以看方块的投影边缘和球体阴影边界的阶梯感），这也正是需要大量采样/去噪的根源。
- **Wide cone（宽锥）**：明显模糊，但**没有任何硬边**。球、方块、红墙的软阴影自然融合，看不到噪点。演讲者最后一句就是这个意思：“右边能看到锥体追踪是成立的，因为没有会造成噪声的硬边。”

**要点**：Cone tracing 是 Mesh SDF 这套体系的“自然延伸”——同一份距离场 + 表面缓存，既能做镜面/反射的精确定位（细光线），也能一次拿到低频的、无噪的软光照（粗锥），从而替代掉大量随机采样射线。

---

## 四张图的整体逻辑链

$$
\underbrace{\text{图1：Mesh SDF 怎么追}}_{\text{基本机制}}
\ \to\ \underbrace{\text{图2：各方案成本/精度定位}}_{\text{为什么选它}}
\ \to\ \underbrace{\text{图3：实测 ms 数}}_{\text{实证}}
\ \to\ \underbrace{\text{图4：升级为锥体}}_{\text{如何把低频光照也做好}}
$$

一句话总结：**用 SDF（而非三角面）做可见性与光照的求交，是为了让成本与场景几何的重叠复杂度脱钩；用 mip 步进、迭代上限、差分法线和表面缓存换来可预测的毫秒级预算；再用锥体追踪 + WBOIT 把软光照一次预滤波掉，绕开“高采样 + 去噪”的老路。**

---
## 🧑‍💻 User

lumen swrt是靠大量那种proxy离线生成的取近似 这样trace的空间结构简单很多
至于这块感觉就是纯工程的东西了image 

![image](assets/img-84329040-20ad-4060-a9c5-5a4bb7e23ff1.png)

---
## 😀 默认助手 (7)

你的判断大体对，不过我想把“工程”这两个字拆开看，因为这个 pipeline 恰恰是**上一张图中成本与精度权衡得到工程化实现的直接产物**。

---

## 这张图讲的是什么

它说明的是一个**分层回退（fallback cascade）**，并非某一种追踪算法：一条光线按四个精度层级依次递减地处理，每一层只处理上一层未能命中的光线，并且**从上一层的终止位置继续前进**，而不是重新起点。

| 层级 | 加速结构 | 优点 | 失败情况 | 代价 |
|---|---|---|---|---|
| **Screen Space Traces** | 深度缓冲 + Hi-Z | 最准（就是真实几何），最便宜 | 屏幕外、背后、屏幕边缘全部漏；模糊/半透明无效 | 极低 |
| **Mesh SDF Traces** | 每物体距离场 | 命中屏幕外真几何，细节好 | 有距离上限（只做*短*追踪）；薄几何/镂空易穿 | 中 |
| **Global SDF Traces** | clipmap 全局距离场 | **永不落空**、无接缝、与几何数量解耦 | 分辨率极低，米级细节全丢，漏光严重 | 低 |
| **Skylight** | — | 保证一定返回结果，从而终止该分支 | 无遮挡信息，室内会出现不自然的亮面 | ≈0 |

图中那张偏彩色的图是**世界法线调试视图**（RGB = 法线），不是最终着色。它是用来一眼检查“光线到底有没有打到正确的东西”的：墙面有平滑渐变、书架边缘锐利、书本和小花瓶各自有独立法线，说明三层都真的命中了真实几何；而书架上那些色带和“糊成一团”区域正是 SDF 分辨率不足的痕迹。

---

## 关于“proxy 是离线生成的，所以空间结构简单很多”

这一点成立，但需要澄清一处常见误读：

- **Mesh SDF 是构建期（import/DDC）离线生成**的，由有向距离场体素化得到，这部分确实属于“离线 proxy”。
- **Surface Cache 也是预生成**的，但它的生成由需求触发：按卡片（card）参数化，把材质和光照烘焙进去（运行时惰性烘焙）。**这是整条管线的精度上限所在**：着色精度由烘焙数据决定，并不由 trace 决定。
- **Global SDF 是运行时每帧组装的**，由 Mesh SDF 向下重采样、注入并传播得到。因此它会有滞后和扩散（propagation lag），遇到动态物体会“慢半拍”；这也是它当兜底层能“永不落空”的原因，因为它的定义域是连续的。

所以“简单”的准确说法是：**把“一条光线在 BVH 里穿过上百层重叠三角形”的问题，换成了“在三张 3D 纹理里做距离场步进”的问题。** 追踪成本从 $O(\text{几何重叠度})$ 变成 $O(\text{行进距离}/\text{体素尺寸})$，与 Nanite 那种叠一百层的内容彻底无关（也就是上一张幻灯片给出的 11 倍性能差距的结构性来源）。

代价也随之被转移了，而且转移得很彻底：

- 细节分辨率有限，导致细小物体和薄结构丢失、接触阴影偏软；
- 距离场本质上是凸近似，导致**漏光**（光从墙角、沙发缝里渗出来），这是 Lumen SDF 路径最典型的瑕疵；
- 差分法线会显得圆润、难以表现细节，需要法线重定向和大量 TAA/降噪来掩盖；
- 静态化：在这条路径上，会动的物体拿不到高质量的 Mesh SDF 与 Surface Cache（早期版本只能被全局 SDF 大致表示）。

---

## 是否全是“纯工程”：一半一半

**属于工程的部分**（确实不少）：
每层用哪种结构、每一步的 epsilon 和起点偏移怎么防止自交、层间距离怎么衔接、只用几层、每层保留百分之几的光线继续向下传递、在 GPU 上用什么数据布局去执行——这些都是工程量。

**不属于“纯工程”、被低估的部分**（我认为这才是真正困难的部分）：

1. **层间一致性（error consistency）**。每层的 bias 方向不同：屏幕空间是“漏”，Mesh SDF 是“糊”，Global SDF 是“渗”。把不同 bias 的结果拼在同一张画面上，会产生**分层可见的边界**。屏幕边缘那一圈尤其明显：叠在屏幕内的部分清晰，一出屏就骤然变糊。TV 和美术的第一反应就是“这里为什么有一道疤”。要消除它，就得在层间做误差补偿，不能让下游单位成本直接接管。这部分不是纯搭积木。
2. **级联是一份手写的采样预算分配**。这条链本质上把上一张图中的那条帕累托前沿，变成了按光线百分比分配的预算：90% 的光线在第一层就命中结束，9% 落到第二层，0.9% 落到第三层。**每层保留多少光线、如何判定“这条光线值得往下传递”**，决定了整帧成本；这是设计决策，不是实现细节。
3. **着色精度上限在 bake 阶段**。既然命中后着色只查 Surface Cache，那卡片参数化、mip 选择、dilation、泄漏修补就成了主要矛盾；光线追踪反倒只是查表。也就是说，这套系统的瓶颈其实在数据管线，不在 trace kernel。
4. **终止保证**。最后落到 Skylight 这一步的设计很关键：它让 cascade 成为**全函数**，因此任何光线都有明确答案、没有未定义分支、没有无限循环。加上图 1 中的“强制第 64 次迭代命中”，你会看到同一个设计哲学反复出现：**用可控的偏差换取有界的执行时间**。这不是工程习惯，这几乎是这套渲染器唯一的立足点。

---

## 一个我认为比较准确的概括

图 1 里的 **mip 步进**是“空间上的 LOD”：远处用粗 mip，近处用细 mip。
这张图的 **pipeline** 是“算法上的 LOD”：便宜但会漏的算法先跑，剩下的残差交给越来越贵、越来越准的算法。

两者是同一个思想在两个尺度上的应用。所以你的评价我同意一半：**单个 tracer 的实现确实是工程**；但**“把三种异质、各有系统性偏差的近似拼成一个看起来统一的结果”**，这是这类渲染器真正的核心工作内容，也是它和“直接上硬件光追”之间最根本的分野，因为后者根本不需要做这件事。

> 顺带一句：这个设计有个隐藏结论：**如果哪一天 HWRT 变便宜了，这套级联也不会消失，只会变成“屏幕空间 → HWRT → SDF 兜底”**。因为“兜底”的那一层解决的问题从来不是速度，而是“结果必须存在”，硬件光追也无法提供这个保证（屏幕外、纹理缺失、BVH 更新滞后时它照样会给你不确定的结果）。

---
## 🧑‍💻 User

image image 这个图解释了什么

![image](assets/img-18afba88-ec5d-4c53-a2bb-c8f85dcd2954.png)

![image](assets/img-941df5f0-4576-44fa-8329-1a622dbd512b.png)

---
## 🧑‍💻 User

image 这个图解释了什么

![image](assets/img-18afba88-ec5d-4c53-a2bb-c8f85dcd2954.png)

---
## 😀 默认助手 (7)

这两张图是 SIGGRAPH 2022 的 Lumen 课程里给出的**硬件光追路径的两种架构**：都是同一个“屏幕空间 + 硬件求交”的前段，区别只在**命中之后怎么着色**。它们正好对应你之前看到的权衡图中右边那两个框：`HW + Surface Cache` 和 `HW + Hit Lighting`。

---

# 图 1：Surface-Cache Pipeline（“快速路径”）

<details>
<summary><b>核心思想：为了保证速度，主动限制架构能力，让快速路径永远不需要动态材质求值（展开看细节）</b></summary>

## 三条硬性约束

| 约束 | 做法 | 目的 |
|---|---|---|
| **No Any-Hit Shader (AHS)** | 强制 BVH 里所有物体都是 **opaque** | 让遍历成为纯粹的“找到最近命中就返回” |
| **修一刀 CHS（Closest-Hit Shader）** | 所有材质**共用一个** CHS，只读两样东西：几何法线 + surface cache 参数化（卡片 UV/重心坐标） | 消除按材质分派 shader 的开销 |
| **光照放到 RGS（Ray Generation Shader）里算** | 命中点完成 **normal-weighted surface cache evaluation** | 求交与着色解耦，着色波内相干 |

**为什么禁 AHS 是关键收益？**
Any-hit shader 要求每次候选相交都回调 shader 判断“这次命中算不算”，这会：
- 让遍历反序列化，无法批量前进；
- 每个候选都要经 SBT（shader binding table）间接跳转；
- 失去“最近命中即可退出”的早退优化；
- 半透明/alpha test 让一个交点可能被拒绝多次，最坏情况下遍历成本爆炸。

强制 opaque 后，遍历的接口约定变成一句话：**“给我最近的、无条件接受的命中”**。这是硬件最能加速的形态。

**“只有一个 CHS”也是同样道理。** 按材质分派 CHS 意味着：SBT 条目按材质爆炸、波内分支、寄存器压力被最复杂的着色器拉满、占用率下降。换成一个只做两次纹理读取的超小 CHS，占用率能保持很高，整个 pass 变成**带宽受限而非算力受限**——这正是它便宜的原因。

**normal-weighted surface cache evaluation** 指的是：命中点会落在卡片边缘/接缝处，单一 fetch 会有缝，
$$L_o \approx \frac{\sum_j w_j(\mathbf{n})\, c_j}{\sum_j w_j(\mathbf{n})}$$
按法线与各卡片朝向的贴合度加权混合，从而把卡片参数化的接缝抹平。

## 流程图只讲到“两条出口”

```
Screen tracing ──► Trace + Surface Cache ──► Skylight
```

注意：**这里没有第二步**。一条光线最多经历两次查找（屏幕空间 → 硬件求交），然后要么查到缓存里的辐照度，要么落到天空光。**整个 pass 是一次 megakernel，没有任何按射线类型的分支或重排。**

这就是“embracing the surface cache”的实际含意：不是“顺便用了下缓存”，而是**把整套架构设计成离开缓存就无法成立**，以此来换取上面那些性能保证。

</details>

---

# 图 2：Hit-Lighting Pipeline（在同一个前段上接第二段）

<details>
<summary><b>关键是在 Pass 1 的命中结果上加了 Sort 和 Retrace，让“真材质 + 真光源”只在一小部分光线上跑（展开看细节）</b></summary>

流程图变成：

```
Screen tracing ──► Trace + Surface Cache ──┬──► Skylight
                                          └──► Sort ──► Retrace + Hit Lighting
```

**注意 `Trace + Surface Cache` 这个框还在。** 这一点最重要：hit lighting **不是另起一条管线**，而是把 surface-cache pass 当成**前置的可见性 pass**。第一次遍历输出一张紧凑的“命中缓冲”（命中距离、法线、卡片参数、物体 ID），然后：

1. **Sort**：按物体/材质 ID 对命中做排序与压缩。
   目的两个：① 让后续动态材质求值**波内相干**（同一波基本是同一材质，没有发散）；② 允许**只挑一部分命中**送去昂贵路径，而不是全量。

2. **Retrace + Hit Lighting**：对选中的那一小批射线**重新遍历一次**，这次才取完整的三角形/重心坐标信息，跑**真正的材质 shader**，在命中点做**真实光源求值 + 阴影射线**。

**为什么要 retrace 而不是第一次就存下来？**
因为 Pass 1 的设计目标是**低带宽**：只存着色必需的最少几个字节。把完整命中信息（三角形索引、材质指针、UV 导数……）全存下来，会让命中缓冲的带宽和容量翻几倍，而这笔钱要为**所有**光线付，可只有很小比例的射线需要它。Retrace 的付费方式是“**只为需要的那部分付一次遍历**”——这是一笔很划算的交易，尤其因为排序后这次遍历的相干性远好于随机重追。

**Per-ray 可选调用**：这正是这套两段式结构带来的灵活性。演讲里举的例子是“**没有 surface cache 参数化的网格必须走 hit lighting**”；实际上透射/水、以及打开了 `Hit Lighting for Reflections` 的反射，都走这条路。

**为什么它贵那么多？**（回到之前 0.94 ms vs 10.03 ms 的差距）
- 多一次完整遍历（¥traversal）；
- 真材质 shader：纹理采样、法线贴图、各向异性等，成本比“读一个缓存 texel”高一到两个数量级；
- **阴影射线**：每个光源都要再追一次，光线数量随光源数线性增长；
- 波内发散回来了（材质不同、光源不同），占用率下降。

用 $T$ 表示遍历成本、$S$ 表示着色成本：
$$T_{\text{cache}} \approx T + \epsilon,\qquad T_{\text{hit}} \approx 2T + S\cdot N_{\text{lights}}\cdot \text{shadow-rays}$$
$\epsilon$ 只是几次纹理读取，而第二项是一个“**双层嵌套的射线数放大**”（可见性光线 × 光源数 × 阴影光线）。

</details>

---

# 两张图对照

| | **Surface-Cache Pipeline** | **Hit-Lighting Pipeline** |
|---|---|---|
| 架构 | 单 pass，求交+着色合一 | 两 pass：可见性 pass + 着色 pass |
| 遍历次数 | 1 | 2（只对选中的命中） |
| 材质 | 统一 CHS，无材质求值 | 真材质 shader |
| 光源 | 无（缓存里已有预积分辐照度） | 真实光源 + 阴影射线 |
| 透明度 | **不支持**（强制 opaque） | 可支持 |
| 动态材质/动态光 | 不支持 | 支持 |
| 相干性 | 天然相干（无分支） | 需要 Sort 才相干 |
| 成本 | 低 | 高（图 2 里已“off the graph”） |
| 定位 | 默认快速路径 | 按射线可选的高质量路径 |

---

# 为什么这个设计值得单独讲一页

它其实回答了一个很本质的问题：**“动态材质求值”这件事究竟该在管线的哪个位置付费？**

- 直觉做法是把 CHS 做成按材质分派、在命中处直接着色——省一次遍历，但让**每一条射线**都背上最贵着色器的寄存器压力和波内发散。
- Lumen HWRT 的做法是把它**推迟并隔离**：Pass 1 只做“**命中在哪里、法线是什么、对应缓存哪里**”这三个问题（这恰好是 surface cache 需要的全部信息），把“**那里长什么样**”推到 Pass 2，并且**按射线选择性付费**。

这和 raster 时代从 forward → **deferred shading** 的动机完全同构：先统一地解可见性，再对可见的东西相干地着色。**只不过这里的“可见性”是光线遍历出来的。**

而它之所以能做，恰恰因为图 1 那条“embracing the surface cache”的赌注——**只要把 MP（材质参数）从命中的必答项降级成可选项**，两段式才成立。所以图 1 不是图 2 的对照组，而是图 2 的前置条件：先造一个“不需要材质也能出图”的廉价前段，才谈得上在它后面按需挂一个昂贵后段。

---

## 一个常被忽略的代价（图 1 隐含的）

“强制 opaque”是为了遍历速度，但语义上是有损的：**alpha-test 的植被、栅栏、镂空牌匾在这个 pass 里会变成实心块**。所以早期 Lumen 硬件路径在树叶反射上的“糊成一片/漏光”不是 bug，而是这个假设的直接后果——这也是为什么 hit-lighting 那条路后来必须存在（叶片的材质与 alpha 需要在命中点真实求值）。**性能约束一旦写进“物体必须 opaque”这种全局假设，就会在美术内容上以可见的方式回来要账。**

---
## 🧑‍💻 User

哪个是ue5目前主推的hwrt实践？

---
## 😀 默认助手 (7)

查了一下当前官方文档（UE 5.9 的 Lumen Technical Details），结论比较明确：**UE5 主推的是图 1（Surface-Cache Pipeline）作为骨架和默认，图 2 的 Hit-Lighting 只是官方给出的“按需升级项”，而且只对反射开。**

---

## 直接回答

| 问题 | 答案 |
|---|---|
| Lumen 默认用哪种光追 | **软件光追（SDF）**，HWRT 需要显式开启（新工程模板在较新版本里默认打开 `Support Hardware Ray Tracing`） |
| HWRT 开启后的默认着色模式 | **`Ray Lighting Mode = Surface Cache`**，即图 1 |
| 官方推荐的“高质量”实践 | **`Ray Lighting Mode = Hit Lighting for Reflections`**，即图 2，且**只作用于反射** |
| 能不能全场景走图 2 | 实际项目里不行，GI/final gather 仍走 surface cache |

文档原话（关键三句）：

> "Lumen uses its Surface Cache for lighting reflection rays **by default** since it is **significantly faster** to render."
>
> "Software Ray Tracing is the **only performant option** in scenes with many overlapping instances, while Hardware Ray Tracing is the **only way to achieve high quality mirror reflections**."
>
> "Wanting Highest Quality Mirror Reflections Even if Not Performant" → 把 Ray Lighting Mode 设为 Hit Lighting for Reflections。可以设在 **Project Settings**（全项目），也可以设在 **Post Process Volume**（单镜头/单视角）。

最后那句尤其重要：**Hit Lighting 的官方用法是“per-shot 或 PPV 级临时打开”**，而不是全局常开——这正好对应图 2 里那个 "optionally invoke dynamic evaluation on a **per-ray** basis" 的设计意图。

---

## 所以两张图不是竞品，是同一管线的两个档

```
必然路径：Screen Trace ──► Trace + Surface Cache ──► Skylight
                                        │
                          Ray Lighting Mode 开关
                                        │
                                        └──(可选) Sort ──► Retrace + Hit Lighting
```

图 1 是**必须存在的公共前段**，图 2 是**挂在它后面、有条件才走的第二段**。这解释了为什么图 2 的流程图里 `Trace + Surface Cache` 那个框没被删掉——它不是被替代，是被复用为前提。

---

## 实践中的分工（这就是“主推实践”的实操形态）

| 内容 | 官方推荐做法 |
|---|---|
| **反射**（金属、玻璃、湿地板、镜面） | **HWRT + Hit Lighting for Reflections**。因为反射是 1 spp、低 roughness、光线数少，多一次遍历＋材质求值付得起；而 surface cache 的糊在镜面里最刺眼（文档举例：墙和台阶的 specular highlight 在反射里消失了） |
| **GI / Final Gather** | **Surface cache（绝不开 hit lighting）**。这就是前面那组 $0.94\text{ ms}$ vs $10.03\text{ ms}$ 的原因 |
| **大世界远景** | **HWRT + Far Field**（`r.LumenScene.FarField=1`，需 HLOD1），SWRT 只覆盖 200m |
| **高重叠实例 / kitbash / 密集 Nanite** | **SWRT（Global Tracing，默认）**，文档明确说这是唯一可行的 |
| **骨骼网格** | 只有 HWRT 能追（SWRT 不支持 skinned mesh 的 BVH） |

---

## 一个和你上一条判断呼应的点

你说“Lumen SWRT 靠大量 proxy 离线生成”——官方文档里 HWRT 这条路也有同样的东西，而且现在是默认：

> 新的 **`Generate Ray Tracing Proxies`**（新工程默认开启）让 Nanite 网格用**专门的轻量 RT proxy** 参与求交，而不是用 fallback mesh；`Show > Nanite > Meshes` 关掉就能看到 Lumen 实际追的是什么。

也就是说：**hardware ray tracing 在 UE5 里追的也不是原始三角形，而是离线生成的 proxy。** 你上一轮的直觉其实对整个 Lumen 都成立——真正的几何只用于光栅化，参与 trace 的永远是某种 relief 后的替身。区别只是 SDF 替身是体素场，HWRT 替身是低模三角形。

---

## 需要注意的版本差异

- **`Surface Cache` 是长期默认**，这一点从 5.0 到 5.9 没变。
- **HWRT 的默认开启状态变过**：早期版本需要手动勾选两个 Project Settings 项并重启；较新版本（新工程模板）默认打开。旧工程升级时要自己确认。
- **图 2 里那个“sort”在官方文档里没有对应的可调项**——它是 Lumen HWRT 内部实现的一部分，不是美术/TA 能调的旋钮。你能调的只有 `Ray Lighting Mode` 这一个三态开关（项目级 / PPV 级 / 关）。这其实印证了你之前那句“这块感觉就是纯工程的东西”：**对外暴露的只有“要多准”这一个开关，其余全部由引擎内部决定。**

> 如果你是在做实际项目选型：**默认跑通 SWRT，然后在“有镜面”的镜头单独开 Hit Lighting for Reflections 并测住 ms**——这是 Epic 自己在 Matrix Awakens 和 Fortnite 上的做法，也是文档唯一明确背书的工作流。

---
## 🧑‍💻 User

图 1：Surface-Cache Pipeline（“快速路径”）
为什么没有去掉ss，直接全ray tracing？

---
## 😀 默认助手 (7)

## 一句话结论

因为**屏幕空间追踪追的是“最终画面上的三角形”，而硬件光追追的是“proxy 的三角形”**。这两者的差别不在于贵不贵，而在于“准的是哪个东西”。把 SS 删掉，你并没有得到“更准的画面”，只得到了“更贵、并且还错位”的画面。

---

## 原因 1：SS 不是“廉价替代品”，它是**唯一和像素表示一致的求交**

| | 参与求交的几何 |
|---|---|
| **Screen Trace** | 深度缓冲里的东西 = 你**眼睛看到的那个**：Nanite full-detail 三角形、蒙皮后的姿态、WPO 位移后的形状、贴花、decals、粒子 |
| **HWRT** | BVH 里的东西 = **RT proxy / fallback mesh**（`Generate Ray Tracing Proxies` 生成的轻量替身），与真实几何存在误差 |

所以屏幕内追到的东西，和渲染出来的是**逐像素自洽**的；而 HWRT 追到的是另一个“差不多但不一样”的世界。这就是为什么官方文档把 SS 的功能定位写成：

> "Screen tracing supports any geometry type and is useful for **covering up mismatches between the Lumen Scene and triangle scene**."

它最重要的作用不是省钱，而是修补两个表示之间的缝隙。删掉它，镜子会立刻暴露：镂空变实心、薄片消失、物体边缘错位、骨骼网格错帧。**这些错误靠加钱修不好，因为钱买不到“另一个表示的正确性”。**

---

## 原因 2：成本结构上，把最便宜的一层删掉是最差的删法

设落到第 $k$ 层的光线比例 $p_k$、该层单位成本 $c_k$，总成本

$$C = \sum_k p_k\, c_k,\qquad c_1 \ll c_2 \ll c_3$$

SS 的单位成本是“读一次深度 + 一次 HZB 步进”的量级，**几十微秒**级别；HWRT 是一整个 BVH 遍历 + SBT 跳转。而 $p_1$ 通常很大（屏幕内近场是 GI 的主要贡献来源）。删掉第一层不是把 $C$ 变成 $C - p_1 c_1$，而是**把 $p_1$ 整块挪到 $c_2$ 上**：

$$C' = p_1 c_2 + p_2 c_2 + \cdots \approx C + p_1(c_2 - c_1)$$

而 $c_2 - c_1$ 是量级差。这就是为什么“顺序”本身就是优化：**按单位成本递增排序执行，永远是最优的**，而屏幕空间恰好是最便宜的那一层。

另外 SS **不消耗 RT core**：它在 GTX 1070 这种没有硬件光追的卡上照样跑，是整个系统的性能下限（perf floor）。删掉它，等于把最低硬件档直接砍掉。

---

## 原因 3：去掉 SS **也不会让画面变成“正确”**，因为着色那一步是近似的

这是最关键、也最少被讨论的一点。

Lumen 的着色是 surface cache 查表（图 1）或者低频材质求值（图 2），**辐照度本身就是预滤波、降采样、被多帧摊销过的**。所以就算你把求交做到 100% 精确：

$$\text{最终图像} = \underbrace{\text{精确的 }x}_{\text{升级的是这个}} \;\text{查}\;\underbrace{\text{近似的 }L_o}_{\text{瓶颈在这里}}$$

**你会花十倍的钱，去买一个“精确的模糊”。** 在着色层的近似没有解开之前，把求交做到极致，边际视觉收益极低——这正是图 1 整个设计自洽的地方：**SS + 低精求交 + 缓存着色，是一组同精度的配套方案。单升其中一环，成本和画质就脱钩了。**

---

## 原因 4：全 HWRT 还会引入几笔 SS 本来完全不用付的钱

- **BLAS 更新**：蒙皮网格每帧重建加速结构，成本与蒙皮三角形数成正比。SS 读的是已经光栅化好的深度，**对动态物体零额外成本**。
- **内容可以“放过”**：`Visible in Ray Tracing = false` 的物体在 HWRT 里不存在，但 SS 里它一定在。
- **能量方向**：删掉 SS → 更多光线落到全局 SDF / SkyLight → 室内漏光、反射边界“突然变糊/突然变黑”的过渡更明显。SS 恰好把这段过渡抹平了。

---

## 但有一点要说清楚：**Epic 是允许你关的**，而且有时应该关

关掉的位置：`Show > Lumen > Screen Traces`，或 PPV 里的 Lumen GI / Reflections 的 Screen Traces 开关。

文档也点明了 SS 的真实代价：

> "The disadvantage in using screen traces is that they **greatly limit controls for art direction**… Setting a large **Indirect Lighting Scale** on a light will cause **view-dependent** global illumination."

也就是说，SS 让间接光变成**视角相关**的：你转头，GI 就变。对于需要强美术控制、或者风格化、或者镜头要扫过复杂遮挡的场景，**SS 的伪影可能比 proxy 的错位更难看**——这种情况下关掉反而更好。

所以正确的表述不是“SS 必须留”，而是：

| 场景 | 建议 |
|---|---|
| 默认/通用（写实、室内、开放世界） | **留 SS**，proxy 错位比 SS 伪影更扎眼 |
| 强美术控制 / 视角相关的 GI 不可接受 | 关 SS，接受 proxy 精度 |
| 镜面反射为主（金属、玻璃、水面） | 留 SS **并且** 开 Hit Lighting for Reflections |
| 动态物体/骨骼网格密集 | 留 SS（省 BLAS 重建），HWRT 只负责静态那部分 |

---

## 一句话总结

> **“全部硬件光追”不是一个可以靠加预算到达的目标，因为它追的不是你要看的东西。** 只要最终的几何表示是光栅化三角形、最终的着色表示是预滤波缓存，屏幕空间追踪就必须留在链条最前面——它是这套近似体系里**唯一和像素对齐的那一环**。

---
## 🧑‍💻 User

问题来了，lumen hwrt怎么知道它哪些部分走了ss 哪些部分走raytracing？
也就是说ss命中了就取命中点 不然就走rt 最后填sky颜色？

---
## 😀 默认助手 (7)

你的理解是**对的**，但“知道”这件事的机制比“一张分类图”要简单得多，也微妙得多：**它不做记录，它只是同一个 shader 里的一条 `if`。**

---

## 一、控制流确实就是你说的那条链

在 Lumen HWRT 里，一条光线在**同一个线程/同一个波**里顺序尝试：

```hlsl
float3 TraceRay(float3 Origin, float3 Dir, float MaxDist){
    float HitT;
    // ① 屏幕空间：跟 HZB（当前帧深度金字塔）求交
    if (ScreenSpaceTrace(HZB, Origin, Dir, MaxDist, HitT) && ThincknessTest(HitT)) {
        return FetchScreenRadiance(Origin + Dir * HitT);   // 命中就用屏幕上的像素
    }

    // ② 硬件光追：inline ray query，同一线程内直接发起
    RayQuery<RAY_FLAG_CULL_NON_OPAQUE> rq;
    rq.TraceRayInline(TLAS, RAY_FLAG_NONE, 0xFF, RayDesc{...});
    rq.Proceed();
    if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        return EvaluateSurfaceCache(rq.CommittedTriangleBarycentrics());
        //  或 Hit Lighting：真材质 + 光源 + 阴影射线（那张第二段图）
    }

    // ③ 落空：方向性查天光 / Far Field
    return SampleSkyLight(Dir);
}
```

所以“哪些部分走了 SS、哪些走了 RT”这句话在引擎里**没有对应数据结构**。决定就是那个函数的返回值（命中距离或 miss），用完即弃。

> 关键前提：Lumen 的 HWRT 用的是 **inline ray query**（`r.RayTracing.Inline`），也就是**在普通的 compute/pixel shader 里直接发一条 ray**，不需要独立的 RayGen dispatch，也没有 SBT 跳转。这正是 `Surface-Cache Pipeline` 那张图能成立的原因——因为“硬件光追”不是另一个 pass，而是**这个 shader 里的一个函数调用**。

---

## 二、两种实现形态（决定了“痕迹”在哪）

| 形态 | 做法 | “路径信息”存在哪 |
|---|---|---|
| **Inline（Lumen 首选）** | 同一个 shader 内分支：SS 失败 → 原地发 ray query | **不存在**。只有一个返回值 |
| **分离 Pass + 压缩** | SS pass 输出标记，把落空的光线**压缩成索引表**，再发一个更小的 RT dispatch | 一张索引表（瞬时，用完即弃） |

分离式的好处是**相干性**（RT dispatch 里没有“已经命中的死 lane”），坏处是多一次带宽往返。Lumen 两种都用过（随版本和平台变化），但只有 inline 形态才能解释你前面那张图里“单 pass / 无 AHS / 单 CHS”的表述。

**而“逐像素判断走了哪条路”这种全局台账，Lumen 从来不做**，因为没人需要它——除了调试。

---

## 三、落空链其实不止两级（你的“最后填天空色”需要修正三处）

### 修正 1：落空之后不一定是天空

| 光的类型 | 实际链 |
|---|---|
| **GI（final gather）** | SS → SWRT/HWRT → **Far Field（HLOD，追到 10 km）** → SkyLight |
| **反射** | SS → HWRT/SWRT → 若 roughness > `MaxRoughnessToTrace` **根本不发这条光线**，直接用 surface cache 的 specular → SkyLight |
| **薄几何/半透明** | SS 能看到（它看到的是最终像素），RT 里可能根本没有 |

所以“填 sky”只在**真的什么都没打到**的时候发生，而且**不是填一个常数颜色**——

### 修正 2：“填天空色”是**按光线方向查天光**

```hlsl
return SkyLight.SampleSH(Dir) + SkyAtmosphere.Rayleigh(Dir);
```
方向错了，室内反射里的窗光就全歪了。而且太阳/雾/高度雾也在这里接进来。这就是为什么“漏天”看起来“像光从墙缝里透进来”而不是“像贴了张天空球”。

### 修正 3：SS 的“命中”还要过验证才作数

`ScreenSpaceTrace` 返回 true **不等于**接受，还要过：
- **厚度测试**（$\Delta z <$ HZB 该 tile 的 max depth 差）——否则远处物体的深度会被当成近处表面，“穿墙命中”；
- **不能命在表面背后**（`ray passes behind a surface` 的检测，官方文档明确提了这一点）；
- 命中点不能在透明/水面前被截断；
- 且 SS 的**最大追踪距离是有限的**（`MaxTraceDistance`），超了就直接判 miss。

这也是为什么 SS 的失败是“**结构性的、成片的**”而不是随机的：**屏幕边缘外、摄像机背后、遮挡物之后**一片全都走 RT——于是你在镜子里能直接看到一个“SS 覆盖区 / RT 接手区”的分界线（这正是 Lumen 最典型的可见伪影之一）。

---

## 四、那么真正被“记住”的是什么？

不是“我走了 SS”，而是**这一条光线走了多远**。

$$t_\text{hit}\ \text{（trace distance）}\ \longrightarrow\ \text{降噪器的置信度权重}$$

Lumen 的时域累积需要知道“这个样本可不可信”，而它用的代理量是**光线长度和命中距离**：短光线（多为 SS 命中或近场命中）权重高、抖动小；长光线（RT/落空）权重低、易被时间域稀释。**这个信号是连续的、和“方法”无关**——所以引擎根本不需要知道“你走的是哪条路”。

这也是为什么关掉 SS 之后画面不会“缺一块”，而是**整体的锐度和接触细节掉一档**、反射边界变糊——因为大量原本的“短距离高置信度样本”变成了“长距离低置信度样本”。

---

## 五、你想亲眼看“哪些走了什么”的话

引擎里确实有这两把尺子，但它们是**调试可视化**，不是运行时状态：

- `Show > Lumen > Screen Traces` 开关：关掉它，画面立即退化为“纯 Lumen Scene（SDF/proxy）”的结果——**这就是“去掉 SS 长什么样”的最小实验**。
- `Dedicated Reflection Rays` 视图模式：把“这一像素是否发了独立反射光线”染成红/绿。
- PPV 里的 `Lumen Reflections → Screen Traces` 开关：可以逐镜头关。

---

## 六、回到你的原话

> “ss 命中了就取命中点，不然就走 rt，最后填 sky 颜色”

**结构完全正确**，只需补三点：

1. **“走哪条路”是逐光线的瞬时分支**，不是画面分区、也不落盘；唯一的持久信号是 trace distance。
2. **SS 命中要先通过深度/厚度验证**，否则会穿墙；SS 的 miss 是成片的（屏幕外、遮挡后），所以边界可见。
3. **落空链更长**（Far Field / roughness 阈值 / reflection capture 都可能是终点），且“sky”是**按方向查的天光 + 大气**，不是常数色。

一句话：**Lumen 不需要“知道”哪些部分走了 SS，因为它把“用最便宜的近似先试，失败就当场升级”写成了代码本身。** 这也是为什么那张 `Surface-Cache Pipeline` 图能只用三个方框就画完整条链路——**分支是局部的，链路是全局的，而全局性只体现在“每个人都从最便宜的那一步开始”。**

---
## 🧑‍💻 User

省流：
1. 纯swrt基本就是屏幕空间+proxy 全miss了再考虑fallback到env/sky（
屏幕空间精度高 但是marching不到地方就是空洞
sdf mesh proxy精度低但是可以trace到屏幕空间外东西（近似的
2. hwrt就是在此基础上把sdf mesh proxy换成了实打实的tlas光追加速结构（可以理解成更高精度的proxy吗） 配合surfacecache(查表算光照)提高性能 ss那套还是得留着
刚好就互补了
然后不知道随着ue不断更新这套pipeline进行了哪些升级呢
如果我们要自己搭建一个类似的hybrid raytracing pipeline可以不做surfacecache吗，有没有推荐的recipe

---
## 😀 默认助手 (7)

## 先修正省流里的三处（尤其第 2 点，这是个常见误解）

<details>
<summary><b>第 2 点“HWRT 把 proxy 换成实打实的几何”——不完全对，而且这个误解会带偏你自己的设计</b></summary>

**TLAS 是真的，但里面的 BLAS 内容仍然是替身。**

| | SWRT | **HWRT** |
|---|---|---|
| 参与求交的表示 | 体素距离场（Mesh SDF → 合并成 Global SDF） | BVH 里的**三角形** |
| Nanite 网格追的是什么 | 从完整网格生成的距离场 | **RT proxy 或 fallback mesh**（`Generate Ray Tracing Proxies`，新工程默认开） |
| 非 Nanite 网格 | 同上 | 实际网格的 LOD（也可配 LOD bias） |
| 蒙皮网格 | **不支持** | 支持（BLAS 每帧更新，成本 ∝ 三角形数） |

所以“更高精度的 proxy”这个说法**方向上是对的**（从分米/米级体素跳到像素级三角形，精度是量变），但漏掉了一个**质变**：

> **SDF 的失败模式是“定性”的，不是“精度不够”。**

SDF 永远做不好：薄壁、镂空、单面、内部空腔、细长结构、WPO 位移、蒙皮。这些不是“再细一点就对”，是**从表示上就不存在这个信息**。而 BVH 有。所以 HWRT 换来的核心不是“更准”，而是“**能表示的东西变多了**”。

这也顺带解释了为什么 UE 还要专门做 RT proxy：proxy 再简也是**闭合三角形**，而 fallback mesh 太粗会造成自交和漏光——所以 proxy 的精度要卡在“能代表形状”而不是“能代表细节”。

**你的其他两点我都同意**，只补一句：SWRT 内部其实还有两级（`Detail Tracing` 用 Mesh SDF 追前 2m + Global SDF 追剩余；`Global Tracing` 全用合并场），默认是后者。

</details>

---

## 一、UE 这些年对这条 pipeline 的升级（按主题，不是精确 changelog）

> 版本号我标了可信度，具体请以对应版本 release notes 为准——但**趋势**是明确的。

| 主题 | 变化 | 对 pipeline 的意义 | 版本（约） |
|---|---|---|---|
| **执行模型** | HWRT 从 dispatch + SBT 模型转向 **inline ray query**（`r.RayTracing.Inline`），在普通 compute 里直接发 ray | 这正是 **SIGGRAPH 2022 那两张图的前提**：没有独立 RayGen pass、没有 AHS/CHS 开销。HWRT 成本因此大幅下降，才让“只在反射上开 hit lighting”变得现实 | 5.1 起（较确定） |
| **远场** | **Far Field**：用 HLOD1 追到 10 km（`r.LumenScene.FarField`） | 补上“遮挡物在 Screen Trace 之外、且超出 MaxTraceDistance”的那个洞 | 5.1–5.3（较确定） |
| **几何替身** | **RT proxies** 取代 Nanite fallback mesh | 直接降低 HWRT 与 Nanite 全精度几何的 mismatch（就是 SS 要遮的那道缝） | 5.6 前后（较确定） |
| **光照质量** | Lumen Scene 的**直接光用 HWRT 算阴影**，改进 surface cache 里被烘进去的辐照度；卡片参数化改进（骨骼网格 6 张自动卡、spline 重拟合、`Max Lumen Mesh Cards`） | surface cache 的质量不再是瓶颈，**这让 default 的 surface cache 路径续命** | 5.3–5.5（中等确信） |
| **光源规模** | **MegaLights**：海量光源 + 光追阴影，用随机采样 + 复用 | **最实质的冲击**：它绕开了“hit lighting 随光源数线性爆炸”这个前提（前面 $2T + S\cdot N_\text{lights}$ 那项） | 5.5（确定） |
| **真值** | Path Tracer / RR 成熟，作为 ground truth | 让你能量化“这条 hybrid 链每一层欠了多少” | 5.4+ |
| **默认值** | 新工程的 HWRT 默认开启（当前文档表述为 "enabled by default"） | 定位从“质量选项”变成“默认档”，SWRT 退为**没有 RT core 时的 fallback** | 新版（确定） |

**趋势总结成一句**：UE 这几年不是在“让 proxy 更准”，而是在做两件事 ——
1. **把 proxy 的误差挪到 SS 能遮住的地方**（RT proxy、Far Field）；
2. **把“每命中点求值”的成本压扁**（inline RT、卡片改进、MegaLights 的随机复用）。

这两件事都是在**保 surface cache**的前提下做的。所以下一个问题很自然：

---

## 二、能不能不做 Surface Cache？

**能，而且很多情况下你该考虑不做。** 但要先看清 surface cache 到底是**为哪三个问题**存在的——它是三个问题的合并解，砍掉它，你就得分别回答这三个问题。

| Surface Cache 解决的问题 | 如果不用它，你必须替代成 |
|---|---|
| ① 命中点的**材质+光照求值**要极便宜（百万级命中点 × 多光源） | 只求值**解析光源**（不带法线贴图、不跑材质图），或 upfront 降级为“flat lighting”；或上 ReSTIR 类复用 |
| ② **多跳 GI** 的成本要用帧间摊销压掉 | **世界空间辐照度缓存**（DDGI / hash-grid SH），把第 2 跳变成“查探针”而不是“发光线” |
| ③ **屏幕外/远处**也要有个答案 | BVH 覆盖全场景（贵）、或 HLOD/impostor、或**保留 SDF 只管远场** |

### 决策表

| 你的情况 | 建议 |
|---|---|
| 目标 PC / 高端主机、有 RT core、能跑 1–2 spp + 好降噪器 | **可以不做 surface cache**，走 hit lighting + radiance cache |
| 目标 base PS5/XSX @60fps、室内多光源、需要 2+ 跳 | **别砍**，或者砍成“只对反射用 hit lighting” |
| 场景动态性强（大量骨骼/变形）、内容频繁变化 | **倾向不做**（surface cache 的 bake/更新是负担），但你得自己解决 BLAS 更新预算 |
| 强美术控制、不接受 view-dependent GI | **倾向不做**（SS 会让你不能自由调 indirect intensity） |
| 风格化/低多边形/大色块（例如 Dota、Fortnite 风） | **不做舒服很多**——surface cache 的“糊”在这种画风里没收益 |

⚠️ 还有一个常被忽略的代价：**不做 surface cache 就不会有“白送的软阴影/软 AO”**。SDF 的“沿锥轴到表面的距离”是个免费的软遮挡信号（就是你那张 cone tracing 图的思想）。换成纯 BVH 后，软阴影要么追多根光线，要么靠 denoiser 硬抹。**这是纯 BVH 方案最容易忽略的一笔损失。**

---

## 三、Recipe：一个“无 surface cache”的分层 hybrid tracer

<details>
<summary><b>完整架构（点击展开）</b></summary>

### 分层结构

```
[G-buffer: depth / normal / roughness / motion]
        │
        ▼
① HZB Screen Trace  ──hit──► 取屏幕像素辐射度（最精确、最便宜）
        │ miss
        ▼
② Inline RayQuery → TLAS ──hit──► Hit Lighting
        │                        （解析光源 + 1 根阴影射线，材质简化）
        │ miss
        ▼
③ Far Field：SDF clipmap / HLOD（只求"有没有"，不求"有多准"）
        │ miss
        ▼
④ 天空 + 大气（按方向查 SH / sky atmosphere cubemap）
        │
        ▼
⑤ Denoise（NRD / SVGF 类）+ 时域累积（用 trace distance 作置信度）
```

### 关键设计决策（这几条决定成败）

**1. 强制 opaque + 禁 AHS。** 不管你用不用 surface cache，这一条都该抄。它把遍历的契约变成“给我最近命中”，是最大的一笔性能红利。alpha-test 的内容（远处植被、栅栏）用**单独一个 masked pass** 处理，或者接受它在这条链里是实心。

**2. 把“求交”和“着色”拆成两个 pass，用紧凑 descriptor 传递。**
```hlsl
struct FHitDescriptor { float3 PosWS; float3 Normal; uint ObjectId; float2 UV; };
```
pass 1 只写这个（约 32–48 B/光线），pass 2 按 `ObjectId` 排序后再跑材质 shader。**这不是 Lumen 的 surface cache 思路，而是 deferred shading 的思路**——它不需要任何预烘焙参数化，只需要一次排序。这是“去掉 surface cache 但保留相干性”的正解。

**3. 用“随机选择”代替“硬边界切换”（最关键的一条）。**
SS 和 RT 的精度不同，硬 if-else 会在边界留一道可见的缝。改成：
```hlsl
float pSS = saturate(SSConfidence(Dir, DistanceToScreenEdge, EstimatedHitDist));
if (Rand(seed) < pSS)  { try SS }   // 否则直接走 RT
```
把“结构性的缝”变成“**随机噪声**”，再交给时域累积和 denoiser 吃掉。**11–15 年后的所有混合管线都在用这招的变体**（ReSTIR 的光源选择、Lumen 的 stochastic shadow 等都是同一族）。这是我认为最值得记住的一条 recipe。

**4. 用世界空间辐照度缓存替代 surface cache 的第 2 跳。**
- 选 **DDGI**（Majercik et al., JCGT 2019）：探针网格 + 光线更新 + SH 存储，成熟、稳健、有现成实现（RTXGI）。
- 或 **hash-grid radiance cache**（世界空间哈希网格，按需分配）——动态场景适配更好，但实现复杂度高。
- 或 **ReSTIR GI**：1 spp 靠 reservoir 复用，不需要任何缓存结构，噪声大但完全无 bake。适合“全动态”的内容。

**5. 预算控制要写进代码，不是写进文档。**
- 每条光线设**迭代/距离上限**，超了就在当前位置当命中（就是你图 1 里那个“force 64th iteration”的思想）；
- 光线数量按像素按帧**统计定额**（半分辨率 × spp × pass），1080p 半分辨率 1 spp ≈ $0.5\text{M}$ 条/帧——这是个可靠的量级锚点；
- **如果 denoiser 吃掉了 30%+ 帧时间，说明你的采样预算分配错了**，加 spp 不如加复用。

**6. 远场用 SDF 不是为了光照，是为了“不落空”。**
这条最反直觉：**你可以对近场用 BVH、对远场用 SDF**，正好和 Lumen 相反。远场不需要精度、只需要“有遮挡物”，SDF clipmap 是完美的远近场加速器，而且它提供“永不落空”的终止保证。

</details>

---

## 四、最小可行版本路线（我建议的顺序）

| 阶段 | 内容 | 预期效果 | 工作量 |
|---|---|---|---|
| **MVP** | HZB SS trace → inline RayQuery（真实网格、opaque-only、无阴影的解析光源 1 跳）→ 天空；输出 + 降噪器输入 | 反射和 1 跳 GI 就能“看起来对” | 1–2 周 |
| **+1** | 随机选择 SS/RT 交接 + 时域累积（trace distance 作权重） | 消掉那道缝，这是“能不能看”的分界 | 1 周 |
| **+2** | 两个 pass：hit descriptor + 排序 + 材质着色（**这一步是 surface cache 的替代品**） | 支持真实材质，不再需要任何 bake | 1–2 周 |
| **+3** | DDGI 或 ReSTIR GI 做第 2 跳 | 多跳 GI，动态光可自由变 | 2–4 周 |
| **+4** | 远场 SDF clipmap 兜底 + 天空大气 | 屏幕外/超远处不漏天 | 2 周 |

---

## 五、值得直接读的实现（省你自己踩坑）

- **Falcor**（NVIDIA）：开源框架，同时含 PathTracer / RTXDI / DDGI / NRD 的集成样例，是搭 hybrid 管线最好的起点。
- **RTXGI（DDGI）** 与 **RTXDI（ReSTIR）**：分别是“缓存式”和“复用式”两条替代 surface cache 的路线，代码质量高、文档诚实。
- **UE 源码本身**：`LumenScreenTracing` / `LumenHardwareRayTracing` / `LumenReflections` / `LumenSurfaceCache` 这几组文件是最好的文档——尤其看它**在 SS 失败后怎么把光线压实（compaction）再发出去**，以及 `Ray Lighting Mode` 的 switch 到底切了什么。
- **论文**：Majercik et al. *Dynamic Diffuse Global Illumination with Ray-Traced Irradiance Fields*（DDGI 原著）、Ouyang et al. *ReSTIR GI*、以及 McGuire 那篇 WBOIT（你前面 cone tracing 里已经用到了）。

---

## 一句话回答你的三个问题

1. **省流基本对**，只有一处要改：HWRT 追的**仍是 proxy**，它赢在“能表示的东西变多了”，不是“变准了”。
2. **UE 的升级主线**是：inline RT 降成本 → RT proxy / Far Field 补误差 → MegaLights 把“光源数”这项成本压掉。**surface cache 一直没被砍，因为它是三个问题的合并解**。
3. **可以不做 surface cache**，但你要分别替代它的三件事（便宜求值 / 多跳摊销 / 屏幕外兜底）。**最值得抄的两条**：把“求交-着色”拆成 descriptor+排序（替代参数化），以及用**随机选择**代替硬边界交接（消缝）。
