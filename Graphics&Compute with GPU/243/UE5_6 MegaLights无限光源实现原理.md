# UE5.6 MegaLights无限光源实现原理

## 🧑‍💻 User

ue5.6的megalights是如何实现理论上无限光源的，几万盏灯同屏别说overdraw了，光light culling就压力炸开吧

---
## 😀 默认助手 (7)

我先翻了 Epic 官方的 MegaLights 文档（含 5.6 版对应内容），结合实现层面的推演来回答你这几个问题。

## 结论先行

> MegaLights 并没有让"处理所有灯"变得更快，它的真正做法是**从不处理所有灯**。
>
> 它把直接光照从**确定性求和**（对每像素覆盖所有灯）换成**蒙特卡洛重要性采样**（每像素固定 1~2 个样本抽几盏灯），把阴影从**逐灯预生成 shadow map** 换成**所有灯共享一次 BVH 构建 + 按需发射光线**，把剩下的方差交给**时空降噪器**。
>
> 于是成本的衡量标准从 **"光源数量"** 变成 **"像素数 × 采样数 + 运动/几何复杂度"**。所谓"理论上无限"，意思是光源数量**只以 $\log N$ 或 $O(N)$ 的廉价项**进入成本，而不进入着色和阴影成本。

你担心的 light culling 和 overdraw 压力，恰恰是它**主动消灭的两项**成本。但 culling 并未完全消失——它改变了形态和数量级（见第 4 节，Epic 自己在文档里承认还留着这一项）。

---

## 1. 传统管线为什么一定会崩

以 1080p、8×8 tile 为例：约 32.4k 个 tile。假设场景里有 30k 盏点光，平均每盏覆盖 100×100 像素（在很多情况下算保守，实际室内场景单灯覆盖面积会更大）：

| 成本项 | 传统 Deferred / Clustered | 数量级 |
|---|---|---|
| Tile 灯列表构建 | $\sum_{tiles} \lvert L_{tile}\rvert$ | 若每 tile 200 盏 → **650 万条**列表项，且是每帧重建 |
| 着色 | $\sum_{px} \lvert L_{px}\rvert \cdot T_{eval}$ | 30k × 10⁴ px ≈ **3 亿次** 灯-BRDF 评估 |
| Overdraw | 每盏灯一个全屏或代理几何 pass | **30k 次** additive 混合写入 lighting buffer |
| 阴影 | 每灯一张 shadow map / 一套 VSM page | 30k 次阴影深度绘制 + 巨量显存 |

三点结构性原因：

1. **列表构建是线性的**：$\sum_{tiles}\lvert L_{tile}\rvert$ 在灯密集时就是灯数 × 覆盖面积，无法避免。
2. **着色是线性的**：deferred 的"常数质量"意味着"灯越多越贵"，这是文档原话（"Deferred Shading has a constant lighting quality, the GPU cost increases with the number of lights"）。
3. **阴影是 O(灯)**：VSM 也好，shadow map 也好，都是**每盏灯独立**的深度资源。你不可能给 30k 盏灯都分配 page。

所以你的直觉完全正确：**老管线的瓶颈在"灯数"这一维上，而且是最坏的一维。**

---

## 2. MegaLights 的核心机制

官方定义的一句话是：*"MegaLights is a stochastic direct lighting technique, which solves direct lighting though importance sampling of lights. It traces a fixed number of rays per pixel towards important light sources."*

拆成四层来看：

### 2.1 固定采样预算：每像素只算 $S$ 盏灯

每个像素（实际是 downsampled 像素）每帧只取固定数量的样本，默认很小（`r.MegaLights.NumSamplesPerPixel`，常见配置就是 1），每个样本按**能量/重要性分布**抽一盏灯：

$$\hat{L}(x)=\frac{1}{S}\sum_{i=1}^{S}\frac{f(x,l_i)}{p(l_i\mid x)}$$

- $f$ 是灯的 BRDF 贡献，$p$ 是灯被抽中的概率密度。
- 估计是**无偏**的，代价是高方差；方差被交给降噪器处理，不再靠增加采样数。
- 因此单像素成本是 $O(S)$，**与灯数 $N$ 无关**。

这是整个方案的第一性原理：**把成本放在"每像素固定预算"上，把质量降级为"每个像素附近光源复杂度"的函数**——灯越密，噪声越大、降噪越模糊，但**帧率不掉**。

### 2.2 能量驱动的 light culling（并非"全部进列表"）

它跟 Lumen 共用同一套 culling 机制（`r.LightCulling.*`），核心是**用能量上界来剔除**，不需要把所有灯都映射进 tile：

- 每盏灯可以算一个到该像素/该 tile 的**贡献上界**（亮度 × 立体角 × 衰减 × 能量积分）。
- 低于阈值（`r.LightCulling.MinSampleWeight`）的灯直接不进入采样分布——它们"太小以至于不影响结果"。
- `r.LightCulling.LightAttenuationFalloff` 可以人为调陡衰减曲线，把灯的作用半径**强行收紧**，从源头减少影响范围（代价是砍掉一部分光能）。
- `TileClassificationMark` 是屏幕空间粗粒度标记 pass，给后续采样提供"这块区域有哪些候选灯"的粗索引，不涉及逐灯着色。

关键区别在于：**culling 的结果只用于"建立采样分布"，并不用于"逐灯着色"**。构建一个 650 万条的候选表，和把 650 万条都做 BRDF+阴影，不是一个量级的事——后者要跑完整 PBR + 光线求交。

### 2.3 Ray Guiding：把采样往"可能看得见"的灯上引导

这是文档里特别强调、也最容易被忽略的一环。它在真正采样之前，用**屏幕空间信息**做一轮引导：

1. 先投一条很短的**保守屏幕空间光线**，抓 RT 场景里丢失的细小几何。
2. 光线出屏、被挡或走满长度，就从最后一个有效点继续用**硬件光追**投。
3. 引导会**减少**投向"很可能被遮挡"的灯的光线数，但仍会**周期性**采样这些灯，以检测它们是否重新可见。

这就是为什么它能用 1~2 spp 还看得过去：样本预算被集中在信息量最高的方向上。

> 副作用（文档明确警告）：**不要放包围盒覆盖全场景的灯**，比如一个巨大的方向光或巨型 rect light——引导会把样本持续浪费在"永远不可见"的灯上，室内噪点会明显上升。方向光默认关（`r.MegaLights.DirectionalLights 1` 才开），官方建议太阳这类强方向光继续交给 Deferred + VSM。

### 2.4 阴影：共享 BVH，光线替代 shadow map

这是"几万盏灯"能成立的另一半，可能比采样本身更关键：

| 阴影方式 | 每灯成本 | 说明 |
|---|---|---|
| **Ray Tracing（默认，推荐）** | **≈0 每灯额外成本** | 全场景只有**一棵 RT Scene/BVH**，由所有灯共享；成本是"发射了多少光线"，与"有多少盏灯"无关。能出正确面光源软阴影。精度取决于简化后的 Nanite fallback 网格。 |
| **VSM（可选，逐灯设置）** | 高：每灯独立的深度生成 + CPU/内存/GPU 开销 | 保留完整 Nanite 细节，但只能近似面光源软阴影。文档说"should be used sparingly（应谨慎使用）"。 |

对比传统：**30k 盏灯 = 30k 套阴影资源**；MegaLights RT 路径下 **30k 盏灯 = 1 棵 BVH**。这就是量变到质变的地方。

另外，一个统一的 pass 直接**替换掉了**：Shadow Maps、Distance Field Shadows、Ray Traced Shadows、Deferred Shading 的 BRDF/光照求值、Volumetric Fog 的阴影与光照求值、VSM 投影。pass 数量、带宽、light buffer 的 overdraw 全部作废。

### 2.5 降噪器：用质量换帧率的关键

最终所有累积光照进入时空降噪器（复用 Lumen 的降噪设施），从稀疏、带噪的输入重建直接光照。文档原话：光照复杂度上升后，降噪器要做更多工作，表现为**光照变模糊或鬼影**。

---

## 3. 成本公式与量级对比

$$\text{Cost}_{\text{MegaLights}} \approx P_{\text{ds}}\cdot S\cdot\big(T_{\text{select}}+T_{\text{ray}}+T_{\text{shade}}\big) + T_{\text{tile}} + T_{\text{denoise}} + O(N)_{\text{upload}}$$

$$\text{Cost}_{\text{Deferred}} \approx \sum_{\text{tiles}}\sum_{l\in L_{\text{tile}}} T_{\text{eval}} + \underbrace{O(N)}_{\text{每灯 shadow depth}}$$

- $P_{\text{ds}}$：**降采样后**的像素数（`r.MegaLights.DownsampleMode`），这一步等于又减少了 2~4 倍的工作量。
- 灯数 $N$ 的影响被压缩到 $O(N)$ 的数据上传/BVH 插入，以及 $T_{\text{tile}}$ 里的粗粒度 bounds 测试。

**数量级估算（1080p，30k 灯）**：

| | 传统 | MegaLights |
|---|---|---|
| 灯评估次数 | ~3 亿 | ~52 万（2× 降采样 × 1 spp） |
| 阴影光线 / 深度 pass | 30k 套阴影资源 | ~52 万条共享 BVH 光线 |
| 全屏 pass 数 | 30k + N | **1** |

约 **500~600 倍**的差值，这就是"理论上无限"的来源。

---

## 4. 那么 light culling 到底还炸不炸？——部分炸，但量级完全不同

我不会只报喜。Epic 官方在 Performance 段里明确说了成本有三个主要因素，第三个是：

> *"The third factor is the number of overlapping lights per pixel. All lights affecting a given pixel have to be estimated in order to select good samples. While the cost is much smaller than deferred light evaluation it still can get expensive if lights don't have tight culling radius or are clustered in one spot."*

翻译成成本项就是：**$T_{\text{tile}} \propto \sum_{\text{cells}}\lvert L_{\text{cell}}\rvert$ 这一项依然存在**。它没有消失，只是：

1. 格子分辨率更低（粗粒度分类，不是逐像素）；
2. 只做包围体/能量上界测试，不做 BRDF + 光线；
3. 可以被 `MinSampleWeight` 和衰减收紧大幅削减。

**所以真正的边界条件是"每像素/每格重叠灯数"，不是"场景总灯数"。** 30k 盏灯散布在开放世界里完全没问题；30k 盏灯堆在同一个 10 米见方的密室里，就会退化成"灯遮挡灯、降噪器抹糊、画质崩"。官方给的解法很朴素：**把密集小灯合并成面光源、收紧包围盒和衰减。**

---

## 5. 代价清单（决定它能不能用在你的项目里）

<details>
<summary><b>画质与兼容性代价（展开）</b></summary>

1. **需要硬件光追**：`Support Hardware Ray Tracing` 打开才有 MegaLights 选项。不支持移动端、Switch、PS4/XB1；要 SM6 + wave ops。
2. **与 Forward Renderer 不兼容**。
3. **不支持**：水体、云、异质体积、局部体积雾。
4. **降噪伪影**：高光复杂场景下模糊、快速运动或遮挡边缘出现 ghosting/lag。高频细节（锐利阴影边缘、小光斑）会被抹平。
5. **RT Scene 精度就是阴影精度上限**：依赖 Nanite fallback 网格自动简化 + 更激进的 culling（`r.RayTracing.Culling.*`），会出自我遮挡、漏光、远处阴影消失。动画顶点有数量预算（需要简化 + 分时动画）。
6. **屏幕空间光线的固有问题**：alpha mask 默认只有 SST 能正确处理（`r.MegaLights.HardwareRayTracing.EvaluateMaterialMode 1` 能开 RT 的 alpha mask，开销不小）；不可见 shadow caster 会被 SST 打穿。
7. **纹理化 rect light 这类重灯**在 BRDF 复杂时仍有额外成本。

</details>

<details>
<summary><b>5.5 → 5.6 的关键变化（据官方文档整理，建议以你们引擎版本的 Release Notes 为准）</b></summary>

5.5 是 Experimental 首秀，5.6 升到 Beta 并把周边系统补齐，主要是把"只能照亮不透明物体"扩到全管线：

- **Lit Translucency + Volumetric Fog**：用同一套重要性采样在半透明光照体积和体积雾的 froxel 上做随机光照与阴影，**共享同一个 froxel 体积**，所以两者采样/追踪工作可以复用（`r.MegaLights.Volume.GridPixelSize` / `GridSizeZ`）。
- **Forward Shaded Translucency 分层**：最前层单独一个 pass 做全质量逐像素直接光；后面各层走体积近似（漫反射直接读体积，镜面光用单一主导光方向近似）。注意：**屏上大量半透明时这个 front layer pass 开销明显**（`r.MegaLights.FrontLayerTranslucency.SoftShadows` / `.TexturedRectLights` 可单独关）。
- **Light Function**：支持，但需 Light Function Atlas。
- **Niagara 粒子光**：支持并可投射阴影（`r.MegaLights.SimpleLightMode`）。
- **调试工具**：`r.MegaLights.Visualize.LightComplexity` 把"某像素被哪些灯影响、权重比多少"直接画出来，还带采样成本热力图——排查"偷采样"的强光很好用。
- **Async Compute 选项**：`r.MegaLights.AsyncCompute.Volume` / `.GenerateSamples`，默认关（Lumen 通常更值得占 compute 队列）。

</details>

---

## 6. 一句话复盘你的疑问

- **"overdraw 怎么办？"** → 已经没有 per-light 的 overdraw 了，因为它不再是"每盏灯一个 pass 往 lighting buffer 累加"，而是**一个 pass 里每像素抽几盏灯**。
- **"light culling 压力炸开？"** → 它把 per-pixel 的"遍历所有覆盖灯"降级成 per-tile 的"粗略候选 + 能量阈值筛选"，再把真正的开销挪到**固定 spp 的射线**上。剩下的 $\sum \lvert L_{cell}\rvert$ 项确实还在，但只做 bounds test，不做着色，量级差 2~3 个数量级。
- **"理论上无限？"** → 严格说是 **"着色与阴影成本对 $N$ 解耦"**。$N$ 仍然进入：灯数据上传、候选列表构建、以及最要命的**每像素重叠灯数导致的方差/降噪压力**。真正"无限"的系统不存在，MegaLights 只是把成本限制在了一个**对美术友好的维度**（局部密度）上，而不是一个**对项目规模致命的维度**（全局灯数）上。

如果你在做具体项目，最有性价比的三件事：**① 全项目统一走 RT 阴影别用 VSM；② 所有灯收紧衰减/包围盒（`r.LightCulling.LightAttenuationFalloff`）；③ 用 Light Complexity 视图把所有"藏在墙里的强光"找出来处理掉。**
