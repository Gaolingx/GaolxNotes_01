# 迪士尼与GGX区别

## 🧑‍💻 User

计算机图形学中，DisneyBRDF、GGX都是分别做什么的？

---
## 😀 默认助手 (7)

# 先给结论：两者不在同一个层级

一句话概括：

- **Disney BRDF** 是一个“完整的材质着色模型 + 参数化框架”，回答“一个表面整体怎么反射光”。
- **GGX** 是这个框架里**高光项使用的那一个微表面法线分布函数（NDF, 即 $D$ 项）**，回答“微观表面朝向怎么分布，高光多宽、拖尾多长”。

也就是说，GGX 是 Disney BRDF 的**一个零件**，只是这个零件后来几乎成了行业默认标准。

| | Disney BRDF | GGX |
|---|---|---|
| 层级 | 整套材质模型、BSDF 参数体系 | 微表面模型中的法线分布函数 $D$ |
| 来源 | Burley, *Physically-Based Shading at Disney*, 2012（SIGGRAPH 课程） | Trowbridge & Reitz 1975；Walter et al. 2007 引入图形学并命名 |
| 解决问题 | 让美术用少量直觉参数描述任意真实材质 | 让高光形状匹配实测 BRDF 的长拖尾 |
| 输出 | 一个 $f_r(\omega_i,\omega_o)$ 完整表达式 | 一个标量函数 $D(\mathbf{h})$ |
| 依赖关系 | 包含 diffuse + 多层 specular + sheen + clearcoat…，其中 specular 用 GGX | 不依赖 Disney，可被任何 BRDF 使用 |

---

# 一、Disney BRDF 做什么

## 1. 设计动机

2012 年之前，影视与游戏各自手写 BRDF，参数（$K_d, K_s, n$ 之类）与物理量脱钩，美术调参靠试错。Burley 的目标是：

> 用**一组统一、语义直观、取值范围合理（大多 $[0,1]$）的参数**，覆盖迪士尼动画里几乎所有材质，并且近似满足能量守恒。

注意它的标题是 *Physically-Based Shading* 而不是 *Physically Based*：Burley 自己说过这是一套**“artist-facing 的实用近似”**，部分参数（如 $F_{D90}$、sheen 的形状）是经验拟合，并非严格物理推导。

## 2. 参数表（核心）

| 参数 | 作用 |
|---|---|
| `baseColor` | 漫反射反照率、金属的 $F_0$ |
| `metallic` | 0 为电介质，1 为金属；控制 diffuse 与 specular 的分配，$F_0$ 在 0.04 与 baseColor 之间插值 |
| `roughness` | 粗糙度，驱动高光宽度**和**漫反射的复古散射项 |
| `specular` | 电介质 $F_0$ 的缩放（0.5 对应 0.04） |
| `subsurface` | 次表面散射近似（Hanrahan-Krueger 型 + 可调折射率式项） |
| `anisotropic` | 各向异性，拉伸高光 |
| `sheen` / `sheenTint` | 布料类边缘逆反射光泽 |
| `clearcoat` / `clearcoatGloss` | 车漆、清漆的第二层高光（固定 $F_0=0.04$ 的 GGX） |
| `specularTint` | 让电介质高光带颜色（非物理但有用） |
| 2015 后续 | 加入 `iridescence`、`anisotropy` 修正、sheen 改为可选方案（Charlie / sheen LTC） |

## 3. 结构要点

- **分层**：diffuse 层 + 主 specular 层 + sheen 层 + clearcoat 层，每层有能量分配（如 $1 - F$ 衰减下层）。
- **两套 diffuse**：默认 Burley diffuse（含粗糙度相关的 retro-reflection），或可选 Hanrahan-Krueger 型次表面。
- **specular 主干就是微表面模型**：$f_s = \dfrac{D\,G\,F}{4\cos\theta_i\cos\theta_o}$，其中 **$D$ 选 GGX**，$G$ 选 Smith，$F$ 用 Schlick。这是“Disney BRDF 用 GGX”的确切含义。

Burley diffuse 的经典形式（注意它把 roughness 引入漫反射）：

$$
f_d = \frac{\text{baseColor}}{\pi}\Big(1+(F_{D90}-1)(1-\cos\theta_i)^5\Big)\Big(1+(F_{D90}-1)(1-\cos\theta_o)^5\Big),\quad F_{D90}=0.5+2\,\text{roughness}\cos^2\theta_d
$$

## 4. 它的遗产

`Disney principled BSDF` 成了行业“通用材质接口”：Pixar RenderMan、Arnold `standard_surface`、Blender `Principled BSDF`、UE 的 `Subsurface/Cloth` 模型、glTF 的 `KHR_materials_*` 扩展、USD `UsdPreviewSurface`，全都是它的直系或旁系后代。**这才是它真正的历史地位：统一了参数语义，而非提出新的物理模型。**

---

# 二、GGX 做什么

## 1. 在微表面模型中的位置

微表面理论把表面看作大量朝向各异的微镜面，宏观 BRDF 为：

$$
f_r(\omega_i,\omega_o)=\frac{F(\omega_i,\mathbf{h})\,G(\omega_i,\omega_o,\mathbf{h})\,D(\mathbf{h})}{4\cos\theta_i\cos\theta_o},\qquad \mathbf{h}=\frac{\omega_i+\omega_o}{\|\omega_i+\omega_o\|}
$$

- $D$：微表面法线分布（**GGX 就在这里**）
- $G$：几何遮蔽-阴影（常用 Smith，与 $D$ 配对）
- $F$：菲涅耳（常用 Schlick）

## 2. GGX 的公式

GGX 又名 **Trowbridge-Reitz** 分布：

$$
D_{\text{GGX}}(\mathbf{h})=\frac{\alpha^2}{\pi\big((\mathbf{n}\cdot\mathbf{h})^2(\alpha^2-1)+1\big)^2}
=\frac{\alpha^2}{\pi\cos^4\theta_h\,(\alpha^2+\tan^2\theta_h)^2}
$$

其中 $\alpha$ 是粗糙度参数。Disney 与 UE4 使用 **$\alpha=\text{roughness}^2$**（“perceptual linear” 映射，让滑杆变化更均匀），别的实现也有 $\alpha=\text{roughness}$ 的。

## 3. 它解决的关键问题：拖尾

和 Beckmann 分布相比，GGX 的 $D$ 在 $\theta_h\to90°$ 处衰减是**多项式（$\sim 1/\theta^4$）而非指数**，即所谓 **long tail**。

- Beckmann：高光边缘掉得快，看起来像“干净的塑料球”。
- GGX：高光有细长、柔和的外围拖尾，**更接近实测金属、塑料、皮肤数据**。

Burley 在 Disney 论文里对比实测 BRDF 后明确选了 GGX，理由正是这个长尾，而 Beckmann 无法拟合，而且 GGX 成本相当。这是 GGX 成为行业默认的直接原因。

## 4. 必须配套的三件事（否则“GGX”是残废的）

<details>
<summary>展开：Smith 几何项 / 多散射补偿 / VNDF 采样</summary>

**(a) 高度相关 Smith $G_2$**

只用 $D$ 会严重高估掠射角能量。标准做法是与 GGX 配对的高度相关 Smith 可见性项：

$$
V=\frac{0.5}{\cos\theta_i\sqrt{\cos^2\theta_o(1-\alpha^2)+\alpha^2}+\cos\theta_o\sqrt{\cos^2\theta_i(1-\alpha^2)+\alpha^2}},\qquad G_2=4\cos\theta_i\cos\theta_o V
$$

渲染里通常直接把 $D\cdot V$ 当整体实现，省一次除法。

**(b) 多散射能量补偿**

单次散射 GGX 在粗糙度高、掠射角大时会**丢失几十个百分点能量**（$\alpha=1$ 时最严重），导致“越粗糙越暗”。工业界方案：

- Turquin 2019 / Fdez-Agüera 2019 的解析多散射项
- Karis 的 **split-sum IBL + 环境 BRDF LUT**
- 或简单地乘一个 $1+F_0\cdot(\text{某经验项})$ 的能量补偿

**(c) 重要性采样要用 VNDF**

对 $D(\mathbf{h})\cos\theta_h$ 采样是旧做法；Heitz 2018 的 **采样可见法线分布（VNDF）** 在高粗糙度下方差显著更低，是现在离线/实时都推荐的做法。

</details>

---

# 三、关系与常见误区

1. **“Disney BRDF 和 GGX 是竞品”** —— 错。Disney 是“菜谱”，GGX 是“其中一种高光酱料”。你可以用 Beckmann 做 Disney BRDF（Burley 论文里就对比过），也可以用 GGX 做完全非 Disney 的 BRDF（如 UE4 的 `DefaultLit` 其实更接近“GGX + 简化参数”，而不是完整 Disney）。
2. **“Blender 的 Principled BSDF 就是 Disney BRDF”** —— 血统上是，但实现已改（如 4.0 后的 multi-scatter GGX、多层 clearcoat、sheen 换用 Zeltner 的 LTC sheen），参数含义与 2012 论文有偏移。
3. **“roughness 就是 $\alpha$”** —— 取决于工程约定，跨引擎搬运材质时这是最常见的对不上的地方。
4. **只实现 $D_{GGX}$ 不做 $G$ 与能量补偿** —— 视觉上表现为“高光很漂亮、但粗糙物体过暗、掠射角发黑或爆白”。
5. **GGX 在漫反射上没有定义** —— diffuse 是另一套（Lambert / Burley / Oren-Nayar / LTC）。GGX 只管高光。

---

# 四、最小可用实现清单

如果你要落地一个“Disney + GGX”材质：

```
需要：
  D_GGX(α)                      α = roughness²
  V_SmithGGXCorrelated(α)       → 与 D 合成 D*V
  F_Schlick(F0)                 F0 = mix(0.04*specular, baseColor, metallic)
  diffuse = Burley 或 Lambert   × (1-F)(1-metallic)
  多层：clearcoat(GGX, F0=0.04) / sheen
  能量：multiscatter 补偿
  IBL：split-sum（prefiltered env + BRDF LUT）
  采样：GGX VNDF importance sampling
```

一句话收尾：**Disney BRDF 定义“材质长什么样、怎么调”，GGX 定义“高光本身怎么算”**。前者是 2012 年的一次参数化统一，后者是 1975 年一个分布函数在 2007 年后被重新发现、又因 Disney 的背书而成为事实标准。
