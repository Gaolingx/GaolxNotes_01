# DDGI可缓冲SSGI与天空漫反射层

## 🧑‍💻 User

ddgi能不能充当ssgi和sky/reflectionprobe之间的缓冲层

---
## 😀 默认助手 (7)

## 先给结论

**在漫反射通路上：可以，而且 DDGI 是目前最合适的“中间层”人选之一。**
**在高光通路上：不行。** DDGI 存的是 irradiance（余弦加权、低阶方向信息），不是 radiance field，因此无法在 SSR/SSGI 反射与 reflection probe 之间做缓冲。那一段需要另一种数据结构（radiance probe / 预滤波辐射度探针），DDGI 只能贡献其中的**遮挡项**。

换个说法：DDGI 适合充当中间的**“世界空间低频光传输缓存”**；它是一个真实存在的、带距离信息的空间结构，而不只是“另一个备胎光源”。

---

## 一、分层的合理性：这三者本来就在不同频段

| 层 | 有效频段 | 空间域 | 时域稳定性 | 知道自己“不知道”吗 |
|---|---|---|---|---|
| SSGI | 高（逐像素） | 仅屏幕内，视空间 | 差（噪声、闪烁、重投影拉伸） | 部分知道（ray miss / 屏幕边缘） |
| **DDGI** | **中（探针网格插值）** | **世界空间，含屏外** | **好（hysteresis + 轮转更新）** | **知道（distance moments + 方向可见性）** |
| Sky / reflection probe | 极低（无限远假设） | 世界空间但无局部性 | 极好 | 不知道 |

SSGI 的固有缺陷是**没有屏外信息**；sky/probe 的固有缺陷是**没有局部遮挡与视差**。这两类缺陷正好落在 DDGI 的分辨率区间内。所以从频率域看，这本来就是一条天然的 LOD 链，DDGI 补的是 SSGI 和 probe 之间真正空出来的那一段，中间并不存在“随便塞一层”的问题。

## 二、DDGI 作为中间层的三个独特资产

这是它比“给个 ambient 常数”或“多叠一个 cubemap”强的地方：

1. **距离矩（mean/variance depth per octahedral texel）**
   它能回答“沿这个方向多远才碰到东西”。这正是 SSGI 掉线时最缺的一个量。有了它，SSGI→probe 的切换权重可以按物理量来算，而不是凭启发式：
   $$V(d)=\frac{\sigma^2}{\sigma^2+(d-\mu)^2},\quad d>\mu$$
   这让“天空可见度”“反射探针遮挡”“SSGI 回退距离”三者共用同一个信号，无需各写一套 AO。

2. **方向性可见性 → bent normal / sky occlusion**
   sky 层最尴尬的是只会给“全向天空”，实际上墙角和室内应被遮挡。DDGI 每格 texel 的可见性天然编码了**部分天空可见度**，可以让 sky 从“全向常量”升级成“方向正确的低频天空项”。

3. **世界空间 + 时间累积 = 天然的噪声吸收器**
   SSGI 的高频噪声进入 DDGI 的 hysteresis（典型 0.95~0.99）后被低通，同时保住了高频细节的“均值”。这就是字面意义的缓冲：**它具有缓存和低通滤波的作用，并非只是一个 fallback**。

## 三、三种“缓冲”语义，分别作答

- **A. 回退链上的一级**（SSGI miss → DDGI → probe）→ ✅ 成立，最主流用法。
- **B. 时域噪声/延迟的储层**（吸收 SSGI 抖动、跨帧携带屏外辐射度）→ ✅ 成立，且是 DDGI 的强项。
- **C. 预算调节者**（让 SSGI 只追近处、probe 更新频率降低）→ ✅ 成立，而且是**最有价值的收益**：SSGI 的 ray 本来就会在屏幕边缘截断，既然远处必然由 DDGI 决定，SSGI 就只需追 2~5 米，ray 步数可大幅缩减。

## 四、漫反射链路的具体接法

关键原则：**分区，而不是相加**。

```hlsl
// 逐像素
float  w_s = SsgiConfidence(rayHit, depthDelta, screenEdgeDist, roughness);
half3  L_ssgi = SampleSsgi(uv);
half3  L_ddgi = SampleDdgiProbeGrid(worldPos, normal);

// DDGI 已经含了 sky（它的 ray 就以 sky model 为源头）
// 所以不要 L_diff = L_ssgi + L_ddgi + L_sky
half3 L_diff = lerp(L_ddgi, L_ssgi, w_s);   // sky 不再单独叠加
```

配套必须做的两件事：

1. **能量归一化（calibration pass）**：统计两者都有效的像素区域，把 DDGI 的均值缩放到与 SSGI 一致。否则 SSGI 一掉线，亮度会跳变；这是“回退接缝”最常见的成因。
2. **归一化权重而非硬切**：$w_s$ 必须随屏幕边缘距离、$z$-delta、探针网格到表面的距离平滑衰减。硬切在探针网格分辨率（典型 1~2 m）下一定会看到网格状边界。

## 五、高光链路：DDGI 只贡献遮挡，不贡献卡片

这是题目里最容易答错的一半：

- DDGI 的 irradiance 是**已对半球积分**的量，无法还原出方向性 radiance，因此**做不出锐利或半锐利的反射**。
- 但是 DDGI 的距离与可见性非常适合给 reflection probe 做 **reflection occlusion**：用 $\mu,\sigma^2$ 判断“这个反射方向上是否被近处几何挡住”，对 probe 采样结果施加方向性衰减。这一步正好弥补了 probe “无缝跨房间漏光”的老毛病。
- 在 roughness ≈ 0.6–0.9 的中间段，可以用 DDGI 的 irradiance 做**弥散近似高光**（本质上等价于把 probe 的 mip 换成更低的 SH 阶），但这已经是在占用“radiance probe”该干的活，只是用 DDGI 的数据勉力近似。
- 若要真正补齐高光的三层结构，需要的是**DDGI 结构的 radiance 版本**：同样网格、同样距离矩，只是每格存预滤波 cubemap/SH 而非标量 irradiance（Northlight 的 SH 探针、以及 UE Lumen 的 surface cache 都属于这一类）。

所以准确表述是：**DDGI 能做“漫反射链”的中间层，以及“高光链”的遮挡调节器；它不是高光链的中间层本体。**

<details>
<summary>六、必须小心的几个问题（展开）</summary>

1. **双重计算**：SSGI 与 DDGI 算的是同一个物理量。分区时务必保证半球划分互斥（屏内/屏外），且 DDGI 的 ray 打到表面时采样的是含 SSGI 修正的辐射度，否则两侧亮度和色温会对不上。
2. **反馈增益**：DDGI 的探针被自己的输出照亮，形成正反馈。必须排除自贡献（例如 ray 命中点在探针所属格内时降权）、并对 hysteresis 做能量钳制。
3. **滞后**：动态光/动态几何下 DDGI 会“拖影”。作为 fallback 它给的是**过时但合理的**光照，通常优于 sky，但要给探针打新鲜度标记，几何变化时做 probe relocation / classification，否则新开门洞内会被旧照度填满。
4. **走漏（leak）**：薄墙、小房间、高对比光柱会被三线性插值抹平。需要 backface culling、normal bias、Chebyshev 加权、border texel。这是 DDGI 作为中间层最容易被苛责的地方，因此它更适合补“低频大尺度”缺失（隔壁红墙的染色），不适合补高频细节。
5. **探针分辨率 vs. 场景尺度**：大地图要级联探针网格，否则格距一放大，中间层就退化成第二层 probe，失去存在意义。
6. **不要期待 DDGI 救焦散/小面积发光体**：体素化照度场对这些天生不友好。
</details>

<details>
<summary>七、工业实现佐证（展开）</summary>

- **UE5 Lumen**：屏幕追踪（高频）→ surface cache + 全局距离场（中频，即“缓冲层”）→ skylight 预计算探针（低频）。结构与本题命题完全同构，只是中频层用的是 surface cache 而非 DDGI。
- **Northlight（Control / Alan Wake 2）**：每探针 4 阶 SH、可迁移可重定位，屏外 GI 与 AO 全由它承担，SSGI 只做修正。这是“DDGI 思想 + 更高方向阶”的生产级版本。
- **Godot 4 SDFGI**：SDF 级联，同样承担“SSGI 与 sky 之间”的角色。
- **RTXGI / DDGI 原论文**：本身就把 DDGI 定位为可与 SSGI、probe 共存的低频层。
</details>

## 八、一句话决策清单

| 你的诉求 | DDGI 合适吗 |
|---|---|
| 补 SSGI 屏外漏光、跨房间染色 | ✅ 强项 |
| 吸收 SSGI 时域噪声、跨帧携带辐射度 | ✅ 强项 |
| 给 sky 提供方向性遮挡（bent normal） | ✅ 强项 |
| 让 SSGI 只追近距、降低 ray 预算 | ✅ 强项 |
| 替代或缓冲 **reflection probe** 的镜面反射 | ❌ 数据结构不够 |
| 做 reflection probe 的方向性遮挡修正 | ✅ 可行且有效 |
| 替代锐利反射 / 接触硬化 | ❌ 绝对不行 |

**总结**：DDGI 可以作为 SSGI 与 sky 之间的缓冲层，而且它同时提供了距离和方向性可见性，这两样东西 sky/probe 给不了，SSGI 给不全，因此它是这个位置上性价比最高的方案；但把它理解成“连 reflection probe 也能缓冲”，就是把 irradiance 当成了 radiance，那一段必须换成 radiance probe 结构。
