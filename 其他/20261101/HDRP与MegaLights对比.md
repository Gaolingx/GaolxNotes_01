# HDRP与MegaLights对比

## 🧑‍💻 User

hdrp fptl光照是什么

---
## 😀 默认助手 (7)

这是两个不同层面的缩写组合，我先确认一下背景——**HDRP** 基本可以确定是 Unity 的 High Definition Render Pipeline，但 **FPTL** 在图形/游戏领域并不是一个通用术语，它更像是某个工作室或项目内部的简称。

## HDRP 是什么（背景确认）

Unity HDRP 是面向 PC/主机高保真的可编程渲染管线，特征是物理光照单位（lux/EV）、PBR 材质、体积雾、屏幕空间阴影、光追、前向+延迟混合渲染等。你问的"光照"如果落在 HDRP 语境，通常指它的 **Lighting 子系统**：实时光源 + 烘焙光照（Lightmap Probe Volume）+ 屏幕空间 GI + 体积光。

## FPTL 的几种可能指代

| 可能 | 全称 | 与光照的关系 |
|---|---|---|
| **Forward+ / Tiled Forward** | Forward+（Forward Plus）Tiled Lighting | 最可能。即"基于屏幕分块的前向光照剔除"，先按 tile 裁剪光源再逐像素着色。HDRP 的前向渲染路径本质上就是这个思路 |
| **Forward PBR Tiled Lighting** | 某公司内部命名 | 同上，只是加了 PBR 前缀的内部叫法 |
| **FPTL = Full Precomputed Transform Lighting** | 自造词 | 无标准出处 |
| **其他项目内部简称** | — | 需看具体文档 |

```text
Tiled Forward 光照流程（Forward+ 思路）
1. 深度预Pass  → 得到屏幕深度
2. 分 Tile(如 16×16)
3. 每 Tile 计算光锥体 → 剔除不相交光源 → 写入 Light Index List
4. 着色 Pass 只遍历本 Tile 的灯
```

## 需要你补充的信息

为了给出准确答案而不是猜，麻烦告诉我其中一点：

1. **出处**：这个词你在哪看到的？（Unity 官方文档 / 某教程 / 公司内部 Wiki / 招聘 JD / 论文）
2. **上下文**：是不是和 HDRP 的 Custom Pass、光追、或某个 Shader Graph 节点一起出现？
3. **语言**：中文社区还是英文资料？

---

如果你说的就是 **HDRP 里按 tile 分块的前向光照**，核心要点可以概括为：

> HDRP 默认前向路径会构建屏幕空间的光源 tile/cluster 剔除结构，逐像素只评估影响该区域的光源，从而在大量动态光源场景下把复杂度从 $O(\text{pixels} \times \text{lights})$ 降到接近 $O(\text{pixels} \times \text{lights per tile})$，这也是它相比传统前向渲染能撑住几十上百盏实时光的原因。

把出处贴给我，我可以帮你确认 FPTL 究竟是上面哪一项，并展开到具体的光照参数与调试方法。

---
## 🧑‍💻 User

联网查查和ue5.6之后的megalight实现有什么区别

---
## 😀 默认助手 (7)

我先查一下 UE 5.6 之后 MegaLights 的实现细节，再和前面讨论的 HDRP Forward+ 分块前向光照做对比。

查到官方文档和 SIGGRAPH 2025 的分享要点后，两者的差异可以概括为一句话：

> **两者做的是同一件事（用屏幕分块筛出候选光源），但分流之后的处理完全不同：HDRP 是"每块算出确定的光源列表，逐个精确着色"，MegaLights 是"每像素只抽几条随机光线去打重要的灯，再靠时域降噪收敛"。**

## 一、MegaLights 官方实现要点（UE 5.6+）

<details>
<summary><b>展开：Epic 官方文档/演讲的技术定性</b></summary>

来自 Epic 官方文档（`megalights-in-unreal-engine`）与 SIGGRAPH 2025《Stochastic Direct Lighting in Unreal Engine 5》（Narkowicz / Costa）：

- 定位：**随机直接光照（stochastic direct lighting）**，用重要性采样求直接光照，每像素追踪**固定数量**的光线打向"重要的"光源；命中即把该光源贡献累加到像素。
- **Besoin 的能量裁剪与 Lumen 共享**：`r.LightCulling.*`（`MinSampleWeight`、`LightAttenuationFalloff`）——这就是"哪些灯值得采样"的筛选器。
- **光线引导（ray guiding）**：把更多样本导向可能影响该像素的灯，更少导向很可能被遮挡的灯，从而在**固定样本预算**下榨出最好质量。
- **屏幕空间追踪 + HWRT 混合**：先打短保守屏幕空间光线抓小细节，跑出屏幕/被挡/超长则从最后有效位置转硬件光追。
- **降噪器**承担最终重建：复杂度高时会出现模糊/重影/噪点。
- **核心取舍被官方明说**：
  > 延迟着色 = 质量恒定、开销随灯数增长；MegaLights = 开销恒定、质量随光照复杂度下降。
- 取代了：阴影贴图 / 距离场阴影 / 光追阴影 / 延迟着色的 BRDF 与光源求值 / 体积雾的阴影与求值 / VSM 投影。
- 有 `TileClassificationMark` 这一 pass（`r.StochasticLighting.AsyncCompute`），说明**分块分类仍然存在**，只是它的产物不是"逐灯精确求值列表"，而是喂给随机采样的 tile 信息。
- 采样参数：`r.MegaLights.NumSamplesPerPixel`（默认 4，per **half-res** pixel）、`r.MegaLights.DownsampleMode`。
- 明确限制：**与前向渲染器不兼容**；不支持移动端/Switch/上世代主机。

</details>

## 二、关键差异对照

| 维度 | HDRP Forward+（分块前向） | UE 5.6+ MegaLights |
|---|---|---|
| 基本策略 | **确定性**：每 tile 算光源列表，逐像素遍历全部相关灯 | **随机性**：每像素固定 N 条光线，依概率打灯 |
| 开销随灯数 | 每 tile 灯多则线性涨（虽比传统前向好得多） | **近乎恒定**，靠降采样+固定样本撑住 |
| 开销随画面 | 与像素数×每tile灯数相关 | 与分辨率、`DownsampleMode`、样本数、BVH 质量相关 |
| 光源数量上限 | 实际受 tile 内存/列表长度/带宽限制 | 数量级放开，代价是质量随复杂度衰减 |
| 阴影 | 阴影贴图/屏幕空间阴影/光追阴影各自独立 pass | 阴影射线与光照**同一 pass 统一处理**，阴影几乎"免费" |
| 软阴影 | 面积光阴影需专门近似（PCSS/光追） | 光追天然出**正确的面积光柔和阴影** |
| 噪声 | 无（确定性） | 有，靠时域累积+降噪器消除；会 blurring/ghosting |
| 降采样 | 一般像素级求值 | 默认半分辨率采样再上采样 |
| 与前向渲染关系 | **就是前向路径** | **不兼容前向渲染** |

## 三、本质区别在哪

```text
HDRP Forward+ :
  tile 内灯集合 L(pixel)  ──►  逐灯精确 BRDF 求值  ──►  直接出图（无噪声）

MegaLights :
  light culling + tile 分类 ──► 每像素抽 N 条光线，按重要性选灯
                            ──► 命中才累加  ──► 时域累积 + 降噪  ──► 出图
```

这是**"精确求值"与"蒙特卡洛估计"**的分野，而不是"分块 vs 不分块"的分野。MegaLights 内部同样做分块分类（`TileClassificationMark`），所以它更接近"**Forward+ 的思想 + ReSTIR 式重采样 + 光追阴影**"的组合，而不是对 Forward+ 的替代方案。

## 四、实践层面的含义

<details>
<summary><b>展开：工程选择上的实际影响</b></summary>

1. **美术自由度的转移**：MegaLights 让"几百上千盏带阴影的区域光"成为可能，但要求你**把灯做小、边界收紧、别塞进几何体里**——灯边界过大或塞在墙里会浪费样本、把噪声带进画面（官方专门提到用 `r.MegaLights.Visualize.LightComplexity` 排查"偷样本"的灯）。
2. **"灯多不怕"但"灯乱很怕"**：光锥角、rect light barn doors、衰减半径都要收，本质是在替重要性采样减负。
3. **太阳光仍建议走 VSM + 延迟**：官方推荐强定向光不用 MegaLights，只用它处理弱/柔的局部光。
4. **一定要和 Lumen HWRT 同开**：共享 RT
