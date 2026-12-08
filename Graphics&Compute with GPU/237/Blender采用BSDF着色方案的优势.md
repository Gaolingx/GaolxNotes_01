# Blender采用BSDF着色方案的优势

## 🧑‍💻 User

BSDF有什么优点，为什么blender采用这种着色器方案

---
## 😀 默认助手 (7)

## 一、BSDF 是什么

BSDF（Bidirectional Scattering Distribution Function，双向散射分布函数）用一个函数描述"光从某个方向进来、会往哪些方向出去"：

$$f_s(\omega_i, \omega_o) = \frac{\mathrm{d}L_o(\omega_o)}{\mathrm{d}E_i(\omega_i)} = \frac{\mathrm{d}L_o(\omega_o)}{L_i(\omega_i)\cos\theta_i \,\mathrm{d}\omega_i}$$

渲染方程就是拿它做积分：

$$L_o(p,\omega_o) = \int_{H^2} f_s(p,\omega_i,\omega_o)\, L_i(p,\omega_i)\,|\cos\theta_i|\,\mathrm{d}\omega_i$$

它把 **BRDF（反射）+ BTDF（透射）** 统一成一个概念——这正是名字里 "S"（Scattering）的由来：反射、折射、次表面散射、绒毛散射，在这个框架里只是同一个函数的不同分布形状。

---

## 二、BSDF 的优点

**1. 物理上可验证，而不是"看起来像"**

BSDF 有两条硬性约束，非物理着色器（比如老 Blender Internal 的 Phong/Blinn、Toon 的任意调参）通常不满足：

| 性质 | 数学表达 | 实际意义 |
|---|---|---|
| 非负性 | $f_s \ge 0$ | 不会"吸收掉负的光" |
| 能量守恒 | $\int_{H^2} f_s \cos\theta_o\,\mathrm{d}\omega_o \le 1$ | 不会凭空发光（无自发光项时） |
| Helmholtz 互易性 | $f_s(\omega_i \to \omega_o) = f_s(\omega_o \to \omega_i)$ | 光路可逆 |

能量守恒直接对应一个工程检验手段——**white furnace test**（白色熔炉测试）：把物体放进均匀白环境，物理正确的材质应该"消失"。这是 BSDF 带来的可自动化验证能力，任意手搓的着色模型做不到。

**2. 可组合、可分层**

BSDF 是线性算子，所以能合法地做加权混合与叠加：

$$f_{\text{layer}} = w_1 f_1 + w_2 f_2, \qquad \sum w_i \le 1$$

现实材质几乎都是"多层"的：清漆层 + 漫反射底 + 各向异性高光。BSDF 让"分层"成为数学上正当的操作（Kelemen/Smith 分层模型、coat 层），而不是美术上的勉强拼凑。

**3. 自带采样能力 —— 对路径追踪是刚需**

这是最关键、也最容易被忽略的一点。BSDF 不只是"求值函数"，它同时给出**概率密度**：

- `eval(wi, wo)`：求 $f_s$
- `sample(wi)` → 返回方向 + pdf：按 $f_s \cos\theta$ 的重要性采样
- `pdf(wi, wo)`：给 MIS（多重重要性采样）用

Monte Carlo 积分要做到无偏且低噪声，必须能用 BSDF 自己当采样分布（"按 BSDF 采样"）再与光源采样做 MIS 加权。**没有 BSDF 接口，就无法做正确的 MIS，也就无法在室内场景、光滑金属、小光源这些常见情形下收敛。**

**4. 双向算法与复用**

互易性让同一份 BSDF 代码在正向（相机出发）、反向（光源出发）都能用，这是 BDPT、光子映射（photon mapping）、光追降噪/引导等算法的前提。Blender 的 Cycles 正是靠这个支持 Light Path / 双向相关特性。

**5. 抽象边界清晰**

BSDF 把"材质长什么样"和"怎么解渲染方程"解耦：
- 着色端只负责产生 closure（closure = 待积分的 BSDF 项）
- 积分器/光栅器只认 `eval / sample / pdf / albedo` 这套接口

于是 Cycles（CPU/CUDA/OptiX/OSL）和 EEVEE 可以用同一套材质语义，且新增一个 BSDF 只需实现接口，无需改积分器。

---

## 三、Blender 为什么选这套方案

<details>
<summary><b>1. Cycles 是路径追踪器，物理正确是唯一可行路线（点击展开）</b></summary>

Cycles（2011 年，Brecht van Lommel）从第一天就是无偏路径追踪。路径追踪的收敛性依赖重要性采样，而重要性采样依赖 BSDF 的 pdf——所以它**必须**以 BSDF 为基本单元，这不是审美选择，是算法结构决定的。

反过来，如果材质不是能量守恒的，路径追踪的"光路弹射"会在多次反弹后把能量放大或衰减，产生无法用"调参"修复的偏暗/偏亮，尤其在多次反弹的室内、玻璃、白墙场景。

</details>

<details>
<summary><b>2. Principled BSDF：把 BSDF 变成一个"人类可用"的旋钮面板</b></summary>

纯 BSDF 的参数（Fresnel 的 $F_0$、微表面分布、Smith G、单次散射反照率）对美术不友好。Blender 4.x 的 **Principled BSDF** 是这一矛盾的工程解法：

- 底层仍是物理正确的分层 BSDF 合集（漫反射 + GGX 镜面 + 透射 + 次表面 + Sheen + Coat + 各向异性 + 薄膜干涉）
- 上层暴露 Base Color / Metallic / Roughness / IOR / Transmission 这类直觉参数
- 内部做能量守恒的耦合（如 transmission 时自动处理折射率与 Fresnel、coat 的能量遮挡）

它同时是 Blender 的**互操作枢纽**：glTF 2.0 的 metallic-roughness、USD Preview Surface、MaterialX 都是 BSDF/closure 语义，Blender 的 Principled 与它们几乎一一对应，这是资产在 Blender ↔ UE ↔ Houdini ↔ 三维管线之间能来回走的关键。

</details>

<details>
<summary><b>3. 节点系统：closure 作为一等公民（4.0 的关键设计）</b></summary>

Blender 的着色器节点树里，Shader 插槽在 4.0 之后被明确为 **Closure 类型**：

- `Add Shader` / `Mix Shader` = 对 closure 做线性组合 $\sum w_i f_i$
- Mix 节点（4.0 起支持 closure 类型）= 更灵活的分层/混合
- 这意味着"材质图"本质上是在**构造一个 BSDF 表达式树**，而不是在"计算一个颜色"

对比一下：如果着色器只输出颜色（像传统 forward 光栅化），就无法表达"高光很锐 + 漫反射很糙"这种方向性差异——而 closure 可以。

</details>

<details>
<summary><b>4. EEVEE 的演进：从近似走向同一语义</b></summary>

EEVEE 是光栅化器，早期用简化 BRDF + 屏幕空间近似。但 EEVEE Next（4.2+）走向了 light probe / 光照缓存 / 屏幕空间光追，材质语义与 Cycles 进一步对齐——因为**只要两边都是 closure 语义，同一套节点树才能在两个引擎间保持视觉一致**。这也是 Blender 坚持 BSDF 模型的一个现实理由：单一材质系统，双引擎渲染。

</details>

<details>
<summary><b>5. OSL 与学术对齐</b></summary>

Cycles 支持 Open Shading Language，其 API 就是 `closure color`、`microfacet`、`diffuse`、`oren_nayar` 这套 BSDF 原语。这使 Blender 能直接吸收 RenderMan/Arnold 系的研究成果（GGX、多重散射微表面、Kulla-Conty 能量补偿等），也方便研究者复现论文。

</details>

---

## 四、代价与边界（诚实部分）

BSDF 不是万能的，Blender 也确实因此受限：

- **非物理效果需要"逃逸阀"**：Toon BSDF、Emission、以及 4.x 的 `Shader to RGB`（仅 EEVEE）就是例外通道。真实感与风格化在同一个系统里必然有张力。
- **不覆盖的现象**：荧光（能量下转换，非互易）、偏振、衍射、非线性光学——这些需要更一般的散射框架，BSDF 只能近似或放弃。
- **体积散射不在 BSDF 里**：那用的是 phase function（Henyey-Greenstein 等），数学结构类似但不是 BSDF；Blender 用 Volume Shader 单独处理。
- **物理正确 ≠ 好看**：很多人抱怨 Principled 的默认 Roughness/高光"塑料感"，本质是物理模型缺少真实材质的细节（污渍、微观结构、非均匀性），只能靠贴图和分层去补。
- **性能代价**：重要性采样和多次反弹带来噪声，Blender 靠 OptiX/OIDN 降噪 + 自适应采样来补偿——这些技术本身也依赖 BSDF 提供的 pdf 信息。

---

## 五、一句话总结

> BSDF 把"材质"从**画出来的颜色**变成**可积分、可采样、可验证的物理函数**。Blender 选择它，是因为 Cycles 的无偏路径追踪在算法上必须依赖 BSDF 的重要性采样，而 closure 化的节点系统又让这一数学结构直接暴露给艺术家、并与 glTF/USD/MaterialX 等外部标准自然对齐——**物理正确性在这里不是营销词，而是让渲染方程能被高效、无偏地解出来的工程前提**。
