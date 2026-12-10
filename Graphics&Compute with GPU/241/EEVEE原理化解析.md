# EEVEE原理化解析

## 🧑‍💻 User

blender的eevee next渲染器是完整的原理化bsdf模型吗？

---
## 😀 默认助手 (7)

## 结论

不是。这个问题的前提把两个不同层次的概念混在了一起：

- **`Principled BSDF` 是一个着色模型（shading model / BRDF 描述）**，它是材质节点，与渲染器无关。
- **EEVEE Next 是一个渲染器（光栅化+屏幕空间光线追踪的管线）**，它并没有“是”某个 BSDF 模型，它只是**求值**（evaluate）你连进它的 BSDF，并**近似**地完成光传输。

所以更准确的问法是：**“EEVEE Next 对 Principled BSDF 的支持是否完整？”** 答案仍然是**不完整**，而且“不完整”发生在两个互相独立的层面：BRDF 层面和光传输层面。

| 层面 | 属于什么 | 在 EEVEE Next 中的状态 |
|---|---|---|
| ① 表面响应函数（各 lobe 是否存在、能量是否守恒） | Principled BSDF 的数学定义 | 大体实现，但**若干输入完全未实现** |
| ② 光传输（求解渲染方程） | 渲染器的职责 | **强近似**：屏幕空间、单次折射、单次散射体积等 |

渲染方程 $\;L_o = L_e + \int_{\Omega} f_r(\omega_i,\omega_o)\, L_i(\omega_i)\cos\theta_i \, d\omega_i\;$ 中，Principled BSDF 只定义了 $f_r$；EEVEE Next 必须处理的是积分 $\int_{\Omega}$，而它并不做路径追踪，只做屏幕空间近似。这就是“原理化”与“完整求解”之间的差别。

---

## ② 光传输层面：EEVEE Next 本质上不完整

官方手册在 Shader Nodes 一节写得很直接：

> All BSDF's are using approximations to achieve realtime performance so there will always be small differences between Cycles and EEVEE.

具体近似（节选自当前手册 Limitations 页）：

- **屏幕空间光线追踪**：不用射线–三角求交，只用深度缓冲近似场景 “，只有视野内、且最前面那一层像素可知”。后果：效果在屏幕边缘消失、遮挡物后面不参与计算、`Blended` 材质不参与、需要手调 `Thickness` 参数。
- **折射只正确建模一次**：`Only one refraction event is correctly modeled`，第二次折射只能靠 `Thickness` 工作流去“假装”。
- **体积仅单次散射**：`Only single scattering is supported`；体积只在相机射线上渲染，不出现在反射/折射/探针里；体积阴影不投影到实体。
- **间接光/探针**：`Light probe capture does not support specular reflections. Specular energy is treated as diffuse.` 没有真正的路径追踪 GI，也没有焦散。
- **精度**：除节点树求值用 32 位外，管线整体是 **half precision (16-bit)** 浮点，暗部/高动态范围容易出条带。
- 光源数量上限 4096、探针球 128 个、平面探针视锥内 16 个；光源不支持节点树。

这些是**渲染器架构层面**的取舍，与你的材质怎么连无关：哪怕你只用一个最朴素的 Principled BSDF，玻璃、皮肤、焦散也不可能和 Cycles 完全一致。

---

## ① BRDF 层面：Principled 的哪些部分 EEVEE 根本没实现

手册 “Supported Nodes” 页针对 Principled BSDF 的原话是：

> **Principled BSDF** — Cumulative limitations from Diffuse BSDF, Glossy BSDF, Refraction BSDF and Subsurface Scattering. **Anisotropy is not supported. The Sheen layer is a crude approximation.**

另外 Principled BSDF 页面明确标注为 **Cycles Only** 的输入有：`Diffuse > Roughness`（Oren-Nayar）、`Subsurface > Method`(Random Walk 系列 / IOR / Anisotropy)、`Specular > Anisotropy` 与 `Anisotropic Rotation`、`Transmission > Dispersion Scale / Abbe Number`、`Thin Film`（厚度/IOR）。

<details>
<summary><b>逐层支持度明细（点击展开）</b></summary>

| Principled 层 | EEVEE Next | 说明 |
|---|---|---|
| Base Color / Metallic / Alpha | ✅ | 基础可用 |
| Diffuse（Lambert） | ✅ 近似 | **Oren-Nayar 粗糙漫反射不支持**，Diffuse 只有 Lambert |
| Specular 反射 | ✅ 近似 | 支持 `GGX` 与 `Multiscatter GGX` 两种分布（能量补偿可用） |
| Specular Tint / IOR Level | ✅ 近似 | 非金属掠射仍走白，真实 IOR 色散不建模 |
| **Anisotropy / Anisotropic Rotation** | ❌ | 手册明确 “Anisotropy is not supported” → 拉丝金属、各向异性高光做不了 |
| Transmission（玻璃/液体） | ⚠️ 近似 | 屏幕空间 `Raytraced Transmission`，**只正确建模一次折射** |
| **Dispersion（色散）** | ❌ | Cycles Only |
| **Thin Film（薄膜干涉）** | ❌ | Cycles Only → 肥皂泡、油膜、镀膜虹彩做不出来 |
| Subsurface | ⚠️ 近似 | 支持任意半径、任意数量 BSSRDF，不漏光、无明显能量损失；但 **Random Walk / SSS IOR / 各向异性不支持** |
| Coat | ✅ 近似 | 可用 |
| **Sheen** | ⚠️ | 官方称 “crude approximation”，粗糙绒毛感弱 |
| Emission | ✅ | 可用（在 Coat/Sheen 之下） |
| Thin Wall Mode | ✅ | 需 `Thickness = 0` + `Thickness Mode = Slab` |
| Principled Volume | ⚠️ | 单次散射；重叠体积的各向异性参数会被混合平均（物理不正确） |

</details>

顺带说明一点：
- **旧版 EEVEE 的限制更重**：4.2 的 EEVEE Next 重写后，“EEVEE now uses screen space ray tracing for every BSDF. There is no longer any limitation to the number of BSDFs”，SSS 也变成“任意 BSSRDF、任意半径、不漏光”。
- 近几版 Principled BSDF 节点本身已按 **OpenPBR Surface** 的层结构（metal/diffuse/subsurface/transmission + specular + coat + sheen + thin film）组织，所以“原理化模型”这个词在 5.x 语境下更接近 OpenPBR；但 EEVEE 的实现覆盖面并没有随节点定义一起补齐。

---

## 实践上的判断标准

- **EEVEE Next 够用**：实时预览、动画/风格化、绝大多数不透明 PBR 材质、粗糙金属、布料（不要苛求 sheen 细节）、简单玻璃（单片、厚薄可控）。
- **必须用 Cycles**：多次折射/嵌套玻璃、色散（棱镜、钻石火彩）、薄膜干涉（气泡/油膜/镜头镀膜）、各向异性（拉丝、CD 盘面）、可信的焦散与真 GI、需要和 Principled 定义严格一致的 look-dev 交付。

一个常用做法是：**在 Cycles 里定 look，再回到 EEVEE 微调**（尤其 `Thickness`、`Raytraced Transmission`、clamp 值与探针），而不是假设两者会给出同一结果。

> 版本说明：以上引用取自 Blender 官方手册（`manual/latest`，当前对应 5.3 开发版）的 *EEVEE › Limitations* 与 *Supported Nodes* 页；EEVEE Next 自 4.2 引入后各版本细节有增补，但“近似实现、非完整原理化求解”这一结论在 4.2–5.x 都成立。
