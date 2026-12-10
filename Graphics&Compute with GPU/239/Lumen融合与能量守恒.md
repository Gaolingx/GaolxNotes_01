# Lumen融合与能量守恒

## 🧑‍💻 User

ue5里面有多条path（global/mesh sdf、screen probe、hwrt），lumen是怎么把他们融合起来的，怎么保证能量守恒

---
## 😀 默认助手 (7)

# Lumen 的"多路径融合"与能量守恒

先说结论，因为这决定了后面所有细节怎么理解：

> **Lumen 并不是把三条路径各自算完后加权平均。HWRT 和 SDF 是同一处 trace 的两种可替换后端，彼此互斥（不是叠加）；Screen Trace 与远场之间，是逐 ray / 逐像素的互补选择；Screen Probe 是采样与重建的框架，不是第四条光路。真正的"融合"发生在四个维度上：空间、时间、分辨率、管线。**

之前试图抓官方 Technical Details 文档复核（站点是纯 JS 渲染，抓到的是脚本壳），所以下面涉及的 cvar / 函数名请以你手上的引擎版本为准，概念和数学结构是稳定的。

---

## 一、先摆清楚层级：谁在融合谁

Lumen 的全局光照有两个**消费者**（consumer），它们共用同一套 trace 后端：

| 消费者 | 采样单位 | 输出 |
|---|---|---|
| **Diffuse Final Gather**（`ScreenProbeGather`） | 屏幕空间 probe（默认 16×16 像素一格）+ 世界空间 **Radiance Cache** brick | 间接漫反射 irradiance |
| **Reflections**（`LumenReflections`） | 逐像素 ray | 间接镜面 radiance |

它们共享的**几何/光照代理**是：

- **Lumen Scene / Surface Cache**：Mesh Card 光栅化出的 surface cache（albedo / normal / emissive / 直接光 radiance），是真正的"能量仓库"；
- **距离场**：Global SDF（clipmap，用于长距 trace）+ Mesh SDF（逐 mesh，精确但贵）；
- **HWRT**：平台支持时可作 BVH trace 后端，命中点可以走"Surface Cache 着色"或"Hit Lighting"（现场读材质 + 阴影）。

```text
GBuffer: Depth / Normal / HZB / 屏幕颜色
   │
   ├─► Diffuse Final Gather
   │     Screen Probes (16×16 px grid, 每 probe 一组分布在半球/八面体上的 ray)
   │        └ 每条 ray:
   │             ① Screen Trace (HZB march)   ──hit──► 用屏幕颜色着色
   │             ② miss ──► Far-field Trace: Global SDF / Mesh SDF / HWRT
   │                            hit ──► 查 Surface Cache radiance
   │        └ 写入 probe 的方向性 radiance (SH / octahedral)
   │        └ 灌入 World-space Radiance Cache (brick, 跨帧迭代 = 多 bounce)
   │        └ 空间滤波 + probe 双边上采样 + 时间累积 ──► 间接漫反射
   │
   └─► Reflections
         逐像素 ray:  Screen Trace ─hit─► 屏幕颜色
                      miss ──► 远场 (radiance cache / SDF trace)
                      └ 按 confidence 融合 + 时间累积 ──► 间接镜面
```

---

## 二、融合的四个维度（这是回答"怎么融合"的核心）

### L1. 空间融合：**逐 ray 的路径选择**，不是加权求和

这是最关键、也最容易被误解的一点。

一条 diffuse ray 的流程是**排他性 if/else**：

```hlsl
// 概念伪代码
float3 Radiance = 0;
if (TraceScreenSpaceRay(Ray, Hit))        Radiance = ShadeFromScreenColor(Hit);
else if (TraceFarField(Ray, Hit))         Radiance = SurfaceCacheRadiance(Hit);  // SDF 或 HWRT
// 整个 ray 只产生一次 radiance 采样
```

因此这里**不存在 double counting 的物理可能**：一条 ray 只贡献一个 $L_i$ 样本。Screen Trace 是"近场高频"（精确、有全分辨率着色），SDF/HWRT 是"远场低频"（便宜、但依赖 surface cache 的分辨率）。

融合发生在**边界处**，用距离和可信度做软过渡（细节见 `details`）：

<details>
<summary>边界处的三个具体处理</summary>

1. **Screen trace 距离上限**（`ScreenTraceDistance` 类 cvar）：超过一定距离就不追，直接交给远场，避免 HZB 长距 march 的误差与开销。
2. **背面剔除 / 厚度测试**：screen trace 命中的背面、以及深度跳变前后"隔墙命中"的情况会被判为无效，退回远场。这是 SSR 类技术漏光的经典来源。
3. **命中有效性权重**：屏幕边缘、深度不连续处的命中会给一个低于 1 的 weight，在滤波阶段按 $c$ 混合，形式就是
$$L=\left(1-c\right)L_{\text{far}}+c\,L_{\text{scr}}$$
其中 $c$ 来自 hit distance / 屏幕边缘距离 / 深度差，而不是常数。这就是"融合"在像素层面的实际公式。

</details>

### L2. 时间融合：指数滑动平均，权重和为 1

$$L_t^{\text{accum}} = \alpha L_t + (1-\alpha)L_{t-1}^{\text{accum}},\qquad \alpha\in(0,1]$$

$\alpha$ 由"该像素的几何/光照变化程度 + 累积帧数上限"决定；reprojection 失败时退回 $\alpha=1$（丢 history）。因为 $L_t^{\text{accum}}$ 是同一物理量的凸组合，**本身不改变能量**——它是方差缩减手段，不是光照项。

### L3. 分辨率融合：probe → pixel、probe → radiance cache

- **probe → pixel**：tile 内插值用双边权重（深度 / normal 相似度），并对 probe 角度上的 radiance 做方向性重建。
- **probe → world-space radiance cache**：把 probe 的结果散点写入世界空间 brick，构成"离线可查询的照明场"，这既是远场 diffuse 的数据源，也是**多 bounce 的迭代载体**（见下）。

这一层是"低分辨率算、高分辨率重建"，所以**不守恒的风险点在于重建滤波的权重归一化**：所有双边滤波核必须做 $\sum w = 1$ 的归一化，否则要么变亮要么变暗。Lumen 里所有 spatial filter 都显式除权重和，这一点是硬性要求。

### L4. 管线融合：**Lumen 只"替换"，不"叠加"**

| 原来 | Lumen 开启后 |
|---|---|
| 预计算/SSGI 间接漫反射 | 被 Final Gather **替换** |
| SSR 反射 | 被 Lumen Reflections **替换**（不是相加） |
| Skylight 的 diffuse IBL | 被 Lumen **替换**（否则天光会被计两次） |
| 直接光 + 阴影 | **不走 Lumen**（除 HWRT Hit Lighting 可从表面重新求直接光） |

这条"替换而非叠加"的纪律，比任何单点的能量补偿都重要。误配（比如同时开 SSR 和 Lumen Reflections 的某些组合、或天光 IBL 没关）是"过曝/变亮"的头号工程原因。

---

## 三、能量守恒是怎么保证的

把它拆成 6 个独立的机制，缺一不可：

### 1. BRDF 归一化（基础）

漫反射用归一化的 Lambert：$f_d=\rho_d/\pi$。Lumen 的 Surface Cache 存的是**出射 radiance**（不是 irradiance、不是 albedo），取用时再乘 BRDF。任何"存 irradiance 却当 radiance 用"或反之的错配，都会带出 $\pi$ 倍的错误。

### 2. 重要性采样 + pdf 除法（真正的守恒来源）

渲染方程与它的蒙特卡洛估计：

$$L_o=\int_\Omega f_r(\omega_i,\omega_o)L_i(\omega_i)\,|\cos\theta_i|\,d\omega_i \;\approx\; \frac{1}{N}\sum_{k=1}^{N}\frac{f_r(\omega_k,\omega_o)\,L_i(\omega_k)\,|\cos\theta_k|}{p(\omega_k)}$$

只要 $p$ 与采样分布一致、分母不省，估计量**无偏**。对余弦采样 $p=\cos\theta/\pi$ 代入：

$$\hat L_o=\frac{1}{N}\sum_{k=1}^{N}\rho_d\,L_i(\omega_k)$$

这个式子很说明问题：**albedo 直接以乘子形式出现，$\rho_d\le 1$ 保证了单次散射不放大能量**。这就是"能量守恒"在第一性原理层面的落实——不是靠事后 clamp，而是靠估计量本身无偏 + albedo 有界。

对 GGX 镜面则用 VNDF 采样，同理除以对应 pdf，NDF 归一化保证半球积分为 1。

### 3. 多 bounce = 迭代 Neumann 级数，不是"算两次 GI"

$$L=L_e+TL \quad\Rightarrow\quad L=(I-T)^{-1}L_e=\sum_{k\ge 0}T^kL_e=L_e+TL_e+T^2L_e+\cdots$$

Lumen 用**上一帧的间接光**作为本帧的入射光（radiance cache 跨帧迭代），实际上就在逐次逼近这个级数。收敛条件是 $T$ 的谱半径 $<1$，物理上就是"每次反弹被 albedo 与几何遮挡衰减"。因此：

- 收敛 → 能量守恒、无限 bounce 的正确解；
- 不收敛（temporal feedback 增益 > 1）→ **能量爆炸**，这是 Lumen 里最危险的失真模式。

所以必须配：历史的 neighborhood clamp / 方差裁剪、firefly clamp（截掉蒙特卡洛长尾的巨大样本）、`MaxFramesAccumulated` 上限。注意 firefly clamp 是**有偏**的（会微弱损失能量），这是性能与正确性的显式取舍。

### 4. 多条独立估计之间用 MIS 式权重（和为 1）

当某处确实存在两条独立估计（典型：反射的 SSR 通道与远场 radiance cache），用 balance heuristic：

$$F=\sum_i w_i(\omega)\frac{f_i(\omega)}{p_i(\omega)},\qquad w_i(\omega)=\frac{p_i(\omega)}{\sum_j p_j(\omega)},\qquad \sum_i w_i=1$$

$\sum w_i=1$ 是硬约束：**只要权重和为 1，无论两条路径的比例如何，期望值都等于真实积分**。这就是"融合"在线性组合意义下不破坏守恒的数学保证。实践上 Lumen 用近似（按置信度、按 screen trace 覆盖率），所以工程细节会有小偏差，但框架是这个。

### 5. 单次采样原则（避免重复计入）

- 一条 ray 只产生一个 $L_i$：见 L1。
- 直接光遮蔽（AO / short-range AO）是**乘性遮挡**，不是加性光照项；它作用在"还没有被 GI 覆盖的近场遮蔽"上，不能和已含遮挡的 GI 再乘一遍。
- 二次光源（emissive）既进 surface cache 的 radiance，也会被最终 gather 采到，但**不能同时又被当作直接光加一次**。

### 6. 缺信息时"补"，不"清零"也不"加倍"

屏幕外 / 被遮挡区域的 GI，靠 SDF 远场 + radiance cache 补（能量可能略低，但方向正确）。反过来，绝不能因为 screen trace miss 就乘个 >1 的补偿系数——那是"假守恒"，会随视角闪烁。

---

## 四、为什么实践中还是"看起来能量不对"

<details>
<summary>常见失真与对应机制（点开）</summary>

| 现象 | 根因 | 机制层面 |
|---|---|---|
| 屏幕边缘 GI 变暗/闪 | screen trace 覆盖率骤降，远场分辨率不足 | Surface Cache card 覆盖率 < 1，能量在"卡缝"处丢失 |
| 漏光（light leaking） | SDF 是保守近似、无 self-occlusion 细节 | Mesh SDF 精度、Global SDF clipmap 分辨率 |
| 关掉 HWRT 后整体变暗/变色 | SDF 命中点只能取 Surface Cache radiance | 缺少 Hit Lighting，只有低频出射光 |
| 长时累积后缓慢变亮 | temporal feedback 增益 > 1 | Neumann 级数不收敛，需 clamp |
| 反射切换 HWRT on/off 跳变 | 两条后端几何/着色不同 | 不是能量问题，是 A/B 一致性 |

调试三板斧（名字随版本可能变）：

```text
r.Lumen.ScreenProbeGather.ScreenTraces 0/1     // 孤立看远场贡献
r.Lumen.HardwareRayTracing 0/1                 // 孤立看 SDF 后端
r.Lumen.Visualize <n>                          // 可视化 probe / radiance cache / trace 命中
r.Lumen.Reflections.ScreenTraces 0/1
```

对比"关 screen trace 前后的全屏平均亮度"，能最快定位能量到底丢/多在哪一层。

</details>

---

## 五、一句话总结

**"融合"不是求平均，而是：同一处积分用一套无偏的蒙特卡洛估计，ray 的路径选择是排他的 if/else，独立估计之间用权重和为 1 的 MIS 式组合，多 bounce 用迭代级数逼近而不是叠加，分辨率上用权重归一化的滤波重建，管线上用"替换"而非"叠加"。** 能量守恒的保证不来自某个补偿系数，而来自 $\frac{1}{N}\sum\frac{f L_i\cos}{p}$ 的无偏性、$\sum w_i=1$ 的归一化、以及 $\rho_d\le1$ 带来的级数收敛。

如果你是在排查具体场景的亮度问题，把"现象 + 当前 cvar 组合 + 是否开 HWRT/Hit Lighting"发我，我可以帮你定位到上面哪一层。
