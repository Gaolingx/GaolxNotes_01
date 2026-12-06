# 实时GI软硬件双线演化

## 🧑‍💻 User

你可以试着按时间线画出2条实时gi的演化路线（swrt/hwrt）吗，从SST到RTXDI + SHaRC/NRC + ReSTIR PT + NRD

---
## 😀 默认助手 (7)

下面我按「两条泳道 + 一个交汇点」来画；先说清我采用的口径，免得图中概念出现偏差：

**口径约定**（如果你说的 `SST` 不是这个意思，告诉我，我改重画一版）
- `SST` = **Screen Space Tracing**，泛指用深度/法线缓冲自行求交的一类做法（SSAO/SSDO → SSR → SSGI → 随机化屏幕空间追踪）。
- `SWRT` = 不使用 RT Core，靠屏幕缓冲、体素、SDF、hash grid 自行求交的软件光追。
- `HWRT` = 硬件 BVH 遍历（DXR / Vulkan RT）。
- 年份取“**首次论文公开或首次商业落地**”，二者差 1~2 年属正常。

---

## 图 1：两条演化主线

```text
SWRT（软件求交：屏幕缓冲 / 体素 / SDF 自己找可见性）
2009 ●SSDO ─▶ 2011 ●SSR+体素锥 ─▶ 2014 ●随机采样SSR ─▶ 2015 ●DFAO/DFGI ─▶ 2018 ●Claybook
     ─▶ 2021 ●Lumen SWRT ─▶ 2023 ●Godot SDFGI ─▶ 2024 ●MegaLights(混) ─▶ 2025 退为低端/回退

HWRT（硬件 BVH：一个像素一条射线也可以）
2018 ●Turing+DXR ─▶ 2019 ●RTXGI/DDGI ─▶ 2020 ●ReSTIR DI=RTXDI ─▶ 2021 ●ReSTIR GI+NRC+NRD
     ─▶ 2022 ●GRIS/ReSTIR PT ─▶ 2023 ●SHaRC+DLSS-RR ─▶ 2025 ●ReSTIR PT Enhanced+RTX Kit
```

## 图 2：双泳道逐节点（谁在这一年解决了什么问题）

| 年 | SWRT 泳道（软件） | HWRT 泳道（硬件） |
|---|---|---|
| 2009 | `SSDO`：屏幕空间一跳漫反射 GI，无去噪 → 实际被当成“高级 AO” | — |
| 2011 | `SSR` 进商业引擎（Crysis 2 / BF3）；`Voxel Cone Tracing` 论文 | — |
| 2014–15 | `随机化SSR`（Frostbite）：**1spp + 时域累积 + 空间滤波**；UE4 `SVOGI` 因性能被砍，改 `DFAO/DFGI` | — |
| 2016 | `The Tomorrow Children`（PS4）：商业首个体素锥 GI，内存与漏光难以解决 | — |
| 2018 | `Claybook`：compute 里 SDF raymarch 做反射/GI，证明“没有 RT Core 也能做世界空间求交” | **Turing RT Core + DXR**；BF V 反射、SotTR 阴影 |
| 2019 | — | Metro Exodus：首个 RT 漫反射 GI；`DDGI`（RTXGI）：探针 + 可见性，无限次弹射 |
| 2020 | UE5 公布 `Lumen`（全局 SDF + surface cache） | **`ReSTIR DI`**（SIGGRAPH 2020）→ RTXDI：百万灯从 $O(N)$ 变 1 条阴影射线 |
| 2021 | Lumen Early Access | `ReSTIR GI`（HPG 2021）：复用从“光源域”扩展到“路径域”；`NRC` 神经辐射缓存；`NRD` 成熟 |
| 2022 | `Lumen HWRT`（UE 5.1）：软件光追开始主动退回硬件光追 | **`GRIS` + `ReSTIR PT`**（SIGGRAPH 2022）：hybrid shift，覆盖光滑/多跳路径 |
| 2023 | Godot 4 `VoxelGI / SDFGI` | **`SHaRC`** 进 RTXPT/RTXDI；Cyberpunk RT Overdrive 纯路径追踪；`DLSS 3.5 RR` 用神经网络替代传统去噪器 |
| 2024–25 | `MegaLights`（UE 5.5）：把 reservoir 用到软、硬混合的阴影采样上 | `ReSTIR PT Enhanced`、`SHaRC 1.8`（SH 方向编码 / responsive lighting）、**RTX Kit** 统一 SDK |

---

## 图 3：两条线之间真正的“技术回流”

```text
        ┌─ 时域重投影累积（SWRT 2014 随机 SSR）
        │        └──▶ reservoir 的 temporal reuse（HWRT 2020 ReSTIR）
        ├─ 世界空间缓存（SWRT 2011 体素锥 / 2021 Lumen surface cache）
        │        └──▶ SHaRC 的 hash grid 缓存（HWRT 2023）
        ├─ “1spp 随机信号 + 去噪”（SWRT 的生存哲学）
        │        └──▶ NRD → DLSS-RR（把积分问题改写成重建问题）
        └─ reservoir / WRS（HWRT 的采样理论）
                 └──▶ MegaLights 回流到引擎侧、半软件管线
```

## 图 4：2025 的收敛态（这四件东西各站哪个位置）

```text
几何/G-buffer
   │
   ├─▶ ReSTIR DI / RTXDI ──────────▶ 直接光（百万灯）reservoir
   │
   ├─▶ 路径追踪 (1spp)
   │      ├─ SHaRC / NRC ─────────▶ 世界空间辐射缓存：路径提早截断（省长度，不省噪声）
   │      └─ ReSTIR PT (GRIS) ────▶ 路径 reservoir + hybrid shift：省的是"采样数"
   │
   └─▶ 噪声信号 ─▶ NRD (ReLAX/ReBLUR/SIGMA) 或 DLSS-RR ─▶ 最终图像
```

**三句话总结**
1. SWRT 一路在降低几何表示的保真度（屏幕缓冲 → 体素 → SDF → hash grid），HWRT 一路在提高采样效率（$O(N)$ → reservoir → 路径 reservoir）。
2. 关键转变并非“射线变快”，而是**把“积分”换成“复用 + 缓存 + 重建”**：SHaRC/NRC 缓存的是辐射，ReSTIR 缓存的是样本，NRD/DLSS-RR 缓存的是历史。
3. 两条线本质上互补：HWRT 决定“能不能追到”，SWRT 的时域与缓存思想决定“追一条够不够”。

<details>
<summary>年份口径与主要出处（点开）</summary>

- ReSTIR DI: Bitterli et al., *Spatiotemporal Reservoir Resampling for Real-Time Ray Tracing with Dynamic Direct Lighting*, SIGGRAPH 2020 → RTXDI SDK。
- ReSTIR GI: Ouyang et al., HPG 2021；GRIS / ReSTIR PT: Lin et al., SIGGRAPH 2022（RTXDI 3.0 集成，见 RTXDI `README` / `Doc/RestirPT.md`）。
- NRC: Müller et al., *Real-Time Neural Radiance Caching for Path Tracing*, SIGGRAPH 2021。
- DDGI: Majercik et al., JCGT 2019（RTXGI）。
- SHaRC：独立 SDK（现并入 RTXGI/RTXPT），三趟 Update–Resolve–Query，世界空间 hash grid + 时域累积。
- NRD 仍在迭代（v4.18），但重建端主角已转向 DLSS-RR；`ReSTIR PT Enhanced`（2025）与 ReSTIR 课程（SIGGRAPH 2023, intro-to-restir.cwyman.org）为最新节点。

</details>

要不要我把这条时间线再细化成一张**带性能预算（ms/像素射线数/显存）的对照表**，或者专门画 SWRT 那条线的“几何表示演化”（屏幕 → 体素 → SDF → cluster）？

---
## 🧑‍💻 User

b0b50b8e9db64258162ebaa790730104.png 
顺手提炼一句核心演化规律：
・上轨 SWRT：从纯 Hi-Z SST / VXGI → SDF + 探针 → UE5 Lumen 分层统一场 → 紧凑 World Hash / Surfel GI + Screen Probe FG；
・下轨 HWRT：从 DDGI + SVGF → RTXDI (ReSTIR DI) 解决百万光源 → ReSTIR PT + SHaRC/NRC 解决多反弹缓存 → 最终合体成「RTXDI + ReSTIR PT + SHaRC/NRC + NRD/DLSS-RR」实时路径追踪全栈！

两条路走到 2026 其实殊途同归，全在靠「近场精确采样 + 世界空间辐射缓存 + 强时空降噪」三板斧打天下

![b0b50b8e9db64258162ebaa790730104.png](assets/img-e6818b44-7fc8-44f8-931a-e0cca6caef40.png)

---
## 😀 默认助手 (7)

你这个提炼已经抓到了本质。我只把它收紧一点，并指出图里三处可以更准的地方。

## 一、一句更精炼的表述

> **两条轨道其实是在同一份固定帧预算里，不断更换“货币”；算法本身并没有在演进。**

$$\underbrace{N_{\text{near}}}_{\text{近场射线：买正确性}} + \underbrace{M_{\text{cache}}}_{\text{世界缓存：买路径长度}} + \underbrace{T_{\text{history}}}_{\text{时空重建：买方差}} \approx \text{常数}$$

另一种更符合直觉的说法是：用射线保证**正确性**，用世界缓存保证**路径长度**，用时空重建保证**方差**。三者的预算此消彼长，任何一代“新技术”本质上都是在改变这三项的比例：

```text
             N 近场射线       M 世界缓存       T 时空重建
2011–2016   ████████████░░   ██░░░░░░░░░░░░   █░░░░░░░░░░░░
            (屏内自求交)     (体素，近似=0)   (几乎裸信号)

2018–2020   █████████░░░░░   █████░░░░░░░░░   ███░░░░░░░░░░
            (HW 买单)       (DDGI 探针)      (SVGF)

2021–2023   ████░░░░░░░░░░   ████████░░░░░░   ████░░░░░░░░░
            (压到 1spp)      (Surface/SHaRC/NRC 变主项)

2024–2026   ███░░░░░░░░░░░   ███████░░░░░░░   ████████░░░░░
            (稳定 1spp)      (方向化/多分辨率) (神经网络重建变主项)
```

**这张预算迁移图比“技术名词堆叠”更能解释一件事**：为什么 HWRT 必须先出现，Lumen 才敢把 $N$ 压到 1/4 分辨率一跳，而 DLSS-RR 出现之后，$T$ 这一格才敢继续放大；也就是说，没有神经重建，缓存就只能在“糊”和“闪”之间二选一。

## 二、我还会补上一条，你的图里其实藏了但没点明

上轨和下轨的**根本分歧在于“求交加速结构”，并不在光照算法本身**：

| | 求交器 | 结果 |
|---|---|---|
| SWRT | 屏幕缓冲 → 体素 → mesh/global SDF → hash grid | 每换一次表示，就换一次“漏光、薄墙、内存”的病灶 |
| HWRT | BVH（+ 近年 cluster BVH / OMM / SER） | 几何保真度交给硬件，光照算法只需考虑采样 |
| **2026 现状** | **BVH 成为默认前提，SWRT 退化为“移动端 fallback + 主机自定义”** | 两条线并非“殊途同归”，只是**下轨收编了上轨的算法思想，而上轨被收编进下轨的执行路径** |

所以更准确的说法是：**“合体”发生在算法层，而“合体”的方向由硬件决定**。SWRT 胜出的是 *思路*（surface cache、screen probe FG、Hi-Z 复光速），HWRT 胜出的是 *执行*。

## 三、图里三处建议改一下

<details>
<summary><b>1. H1 的年份口径偏了</b>（点开）</summary>

`SVGF` 是 Schied et al., **HPG 2017**，落在你图里的 2011–2016 格子里会早了一年多。建议 H1 写“离线 PT → 2017 SVGF 破局”，并把 H1 与 H2 的分界线定在 **2018 Turing**（也就是“SVGF 有了可去噪的信号源”那一刻），那条垂直虚线才有因果意义。

</details>

<details>
<summary><b>2. H4 不该叫「终局」</b></summary>

叫「**工程收敛点 / 全栈默认配置**」更准。理由是 2023 年之后主轴已经从“去噪”迁移到“重建”（DLSS-RR 吃掉了 NRD 的位置），而 2025 之后又在往“神经缓存与显存内推理”迁移（NRC 之后的 Neural Visibility Cache 一类）。写死“终局”，下一轮迭代会把这张图整体推翻。

</details>

<details>
<summary><b>3. S4 的两个标签有一半其实不属于 SWRT</b></summary>

- `Screen Probe FG` 在 UE5 里是 **Lumen 的 final gather，两种后端共用**（SW 用 SDF，HW 用 BVH）——标在 SWRT 泳道里没错，但它不是“软追专有”。
- `World Hash / Surfel GI` 目前工业界最成熟实现是 **SHaRC（本质是 HWRT 的缓存件）**；纯软件的 World Hash 主要出现在主机自定义方案里。建议在 S4 标注为“**混合**”，并加一句“镜面/细小动态仍交 HWRT”——恰好你的短板栏已经写了半个。

</details>

## 四、你最后提到的 BOLT 那一类，在图上的正确位置

它其实是**第四个角点：把 $T$ 也塞进 $M$**——用对象空间的分层光子/辐照缓存，把“时间复用 + 降噪”整个去掉，用**确定性的、对数级增长的光线预算**换稳定图像。

$$N \downarrow\downarrow,\quad M \uparrow\uparrow\uparrow,\quad T \approx 0$$

这解释了它为什么看起来“反潮流”却又自洽：**它并不擅长“更快”，只是换了一种代价结构**——把连续帧的随机性成本，换成了场景更新时的缓存维护成本。它适合静态或缓变动场景，不适合全动态，所以它不会替代 RTXDI 栈，但会把“缓存结构设计”这条线上限再推高一档。

## 五、一句话收口

> **2011 年大家在赌“哪种几何表示能近似出 GI”，2026 年大家在赌“哪套缓存结构 + 哪层重建网络能在 1spp 里装下 GI”。** 前者是图形学问题，后者已经是**存储 + 统计学 + 网络推理**的联合优化问题——这才是两条轨道真正“殊途同归”的地方。

需要的话，我可以把你这张图**重排成上面那张“三预算堆叠图”做主视觉**（横轴年份、纵轴预算占比、节点挂在占比突变处），它比现在的泳道卡片更能一眼看出“什么时候谁换的货币”。
