# UE5距离场与软阴影原理

## 🧑‍💻 User

我听说ue5引擎的shader的有个技术就是把光线到某个点的距离变成场，但是我想不起来了，给我讲一讲？

---
## 😀 默认助手 (7)

你要找的很可能是 **Distance Field（距离场）** 这套技术；在 UE5 里它对应的系统叫 **Mesh Distance Field / Global Distance Field（网格距离场 / 全局距离场）**，具体到光照上则是 **Distance Field Shadows（DF 阴影）**、**Distance Field Ambient Occlusion（DFAO）**，以及 Lumen 的 **软件光追（Software Ray Tracing）**。

## 一句话核心

把场景几何体预先烘焙成一张 **3D 纹理**，每个体素存“该点到最近表面的距离”（在物体内部为负值，所以叫 Signed）。之后想求“某个点离遮挡物有多远”，只需 **采样一次三线性插值**，无需遍历三角形。这个把几何查询变成查表的操作，就是你所说的“距离变成场”。

$$f(\mathbf{p}) = \operatorname{sign}(\mathbf{p}) \cdot \min_{\mathbf{q} \in \partial\Omega} \lVert \mathbf{p} - \mathbf{q} \rVert$$

## 它为什么能直接服务光照：球体步进

距离场有个关键性质：**以 $\mathbf{p}$ 为中心、半径 $f(\mathbf{p})$ 的球内一定没有表面**。因此光线路着 $\mathbf{d}$ 前进时，可以放心地按读到的值整段跳过去：

$$t_{n+1} = t_n + \left| f(\mathbf{p} + t_n\mathbf{d}) \right|$$

这就是 **Sphere Tracing**（John Hart, 1996）。它最明显的优势是 **对空区域能大步前进**，只有贴近表面时才逐步减速；因此一条阴影射线通常几步就能走完，性能远优于逐三角形求交。

## 关键在“半影”：距离场怎么变成软阴影

这里正是把“距离”变成“场”、再用于光照的经典用法。在射线前进过程中记录并取最小值：

$$k = \min_t \frac{f(\mathbf{p} + t\mathbf{d})}{t}$$

几何含义是：射线在距离 $t$ 处，周围有一个半径 $f$ 的“空球”；这个球对射线起点张成的 **半锥角** 约为 $\arcsin(f/t)$。把这个锥角与光源的角半径比较，就得到软阴影的可见度：

$$\text{visibility} \approx \operatorname{saturate}\!\left( \frac{L}{r} \cdot k \right)$$

其中 $L$ 是到光源的距离、$r$ 是光源半径。$k$ 越小，表示遮挡物离光线越近，也就是本影；$k$ 越大，表示遮挡物越远，也就是半影越柔和。**不增加任何采样，只靠距离值就得到了物理上合理的半影**，这也是 HBAO、SSAO 那类屏幕空间方法难以获得的效果（屏幕空间方法还受深度无法表示视外遮挡的限制）。

UE 的 `DistanceFieldShadowing.usf` 就是按这个思路实现的：它沿阴影方向对 Global DF 做步进，再用 `r.DistanceFields.ShadowPenumbra` 和光源角半径换算软硬程度。

<details>
<summary><b>UE5 里的实际数据管线（点开看）</b></summary>

**1. Mesh Distance Field（离线生成）**
- 每个 Static Mesh 在编辑器里按 `DistanceFieldResolutionScale` 生成一张体积纹理，经过 **Mesh Distance Fields** 项目设置开关。
- 8-bit 精度、分辨率很低（相对几何尺寸），所以边缘会有阶梯感和“漏光”。
- 默认跟随 LOD0 生成；需要时可用 `Distance Field Replacement Mesh` 指定替身。

**2. Global Distance Field（每帧合成）**
- 以相机为中心的一组 **嵌套 clipmap**：越靠近相机越精细，往外每一级范围翻倍、分辨率减半。
- 每帧把视野内各个 Mesh DF 合成进去（`.usf` 里对应 `DistanceFieldComposite` 一类 pass），所以移动物体、变形、破坏都能反映出来。
- Lumen 和 DF 阴影都从这里采样。

**3. 着色器里能直接调的函数**（`DistanceFieldCommon.ush`）
- `GetDistanceToNearestSurfaceGlobal(WorldPos)`、`GetDistanceToNearestSurfaceMesh(...)`
- `GetDistanceFieldGradient(WorldPos)`：梯度就是“指向最近表面的方向”，归一化后当作近似的表面朝向；DFAO 用它求 bent normal（弯曲法线），这也是让遮蔽效果带上方向性的地方。
- 材质编辑器里也有 `DistanceToNearestSurface`、`DistanceFieldGradient` 节点，常用来做靠墙处的雪、湿痕和苔藓。

**4. 三个消费者**
| 系统 | 干什么 | 状态 |
|---|---|---|
| DF Shadows | 静态或动态光源的软阴影，替代远处 CSM | 默认可用 |
| DFAO | 天空/静态光在物体附近与相互之间的遮蔽，需要开启 Skylight 的 Distance Field AO | 默认可用 |
| Lumen Software RT | 硬件光追不可用时的回退方案，沿 Global DF 追踪 | UE5 主力之一 |
| DFGI | UE4 时代用它实现动态 GI | UE5 已被 Lumen 取代 |

</details>

## 优缺点总结

| 优点 | 限制 |
|---|---|
| 求交成本极低（查 3D 纹理） | 分辨率低，细节和接触处精度差 |
| 天然支持软阴影与半影 | 薄墙壁、细杆件会漏光 |
| 不依赖屏幕空间，能表示屏幕外遮挡 | 每帧合成 GDF 有开销，动态物体有延迟 |
| 能和材质拓扑联动做各种“距离场特效” | 需要额外内存，半透明/植被/骨骼网格支持有限 |

## 如果你记的不是这个

<details>
<summary>几个容易混淆的候选</summary>

- **Radiance / Irradiance Field、Light Probe Field**：把“某方向的入射光”变成场，是 **方向** 的场，并非距离。
- **Light Propagation Volumes (LPV)**：把光在体素网格里传播，也不涉及距离场。
- **Voxel Cone Tracing**：把场景体素化成反照率与法线，再沿锥体跟踪；做 GI 的思路相似，但载体是体素，并非距离场。
- **Surface Cache、Radiance Cache（Lumen）**：存的是光照缓存，并不存距离。
- **Inigo Quilez 的 SDF soft shadow 教程**：UE 那套半影公式的来源，想抠原理可以直接读。

</details>

一句话记忆法：**距离场 = “到最近表面的距离”被预先做成 3D 纹理；于是光沿射线读一次值就能安全跳一下，顺便从 $f/t$ 的最小值得出这束光被挡得有多硬。**

---
## 🧑‍💻 User

那screenspace probe和final gather又是干嘛的

---
## 😀 默认助手 (7)

这两个概念都是 **Lumen 的辐射缓存（radiance cache）体系**里的环节，而且它们是同一套机制的不同层级：**Screen Probe 负责在屏幕空间进行粗粒度采样，Final Gather 负责把结果精细还原到每个像素**。

## 先看 Lumen 的三层缓存结构

Lumen 无法让每个像素都跑几十根高质量光线，因为开销太大。它的做法是**先稀疏采样，再插值**，分三层：

| 层级 | 空间 | 分辨率 | 负责 |
|---|---|---|---|
| **Radiance Cache** | 世界空间三向网格 | 非常稀疏 | 屏幕外 / 远场 / 光追 miss 的兜底 |
| **Screen Probe** | 屏幕空间 2D 网格 | 1 个 probe / 16×16 像素 | 近场、可见区域的精确间接光 |
| **Final Gather** | 全分辨率像素 | 1:1 | 把 probe 结果双边上采样，输出最终 G-Buffer 间接光 |

从下往上计算依次完成：从粗糙到精细、从世界空间到屏幕空间、从稀疏到密集。**这是典型的“将噪声逐步精炼并分摊到多个 pass”的结构。**

## Screen Probe：屏幕空间探针

<details open>
<summary><b>它是什么</b></summary>

在屏幕上按固定间距（默认 **16×16 像素**一个）铺一层 2D 网格，每个格子中心放一个“探针”。每个探针：

1. 从该像素重建世界位置 `WorldPos` 和法线。
2. 用 **八面体映射（octahedral map）** 把半球方向展开成一张小图，默认 8×8 = 64 个 texel。
3. 每个 texel **发射一根光线**（随机抖动 + 时间累积），进入 Lumen 的追踪流程（硬件 BVH / Mesh SDF / Global DF / Surface Cache）。
4. 命中的辐射度写回这张小图，然后经过**时间重投影**（reproject 到上一帧）与**空间滤波**（3 遍左右）去噪。

结果就是一张低分辨率但每格质量不错的“入射辐照度图集”（probe atlas）。

</details>

**为什么放在屏幕空间？** 有三个非常实际的好处：

- **插值容易**：探针的 2D 网格和屏幕像素对齐，任意像素都能用双线性找到 4 个邻居探针，并做双边上采样。
- **重投影容易**：把探针位置投影回上一帧就能复用历史，做时间累积几乎零成本。
- **自适应**：探针密度天然跟随像素密度，近处遮挡细节多的地方自然拿到了更多采样。

代价也很清楚：**屏幕外没有探针**，所以从摄像机看不到的几何体反射过来的光只能依靠 Radiance Cache；发生 disocclusion 时，比如镜头切到物体背面，也没有历史可复用，会产生拖影或噪点。

**本质**：这是屏幕空间的 Monte Carlo 采样，通过八面体半球图和低分辨率网格，把每个像素几十根光线的开销换成每 16×16 像素一共几十根光线。

## Final Gather：把稀疏探针还原成全分辨率

<details open>
<summary><b>它做什么</b></summary>

Final Gather 是一个**全分辨率的延迟渲染 pass**。对每个像素：

1. 计算它所在的 probe 网格坐标，取周围 4 个探针的辐照度。
2. 用类似联合双边上采样（joint bilateral upsampling）的权重融合：

$$E(\mathbf{p}) \approx \frac{\sum_{i} w_i \mathbf{E}_i}{\sum_{i} w_i}, \qquad w_i = w_{\text{depth}}(z_\mathbf{p}, z_i)\cdot w_{\text{normal}}(\mathbf{n}_\mathbf{p}\cdot \mathbf{n}_i)\cdot w_{\text{2D}}(d_i)$$

3. 深度和法线权重是关键；如果只做双线性插值，探针会跨越轮廓泄漏，导致物体边缘外发光。可以把它理解为“在屏幕空间判断相邻像素是否属于同一个表面”。
4. 输出到间接漫反射（diffuse indirect）和光泽反射（glossy reflections）缓冲区。

所以 Final Gather 并不进行光线追踪；它的职责是去噪和保持最终画质，因此它最怕两种情况：探针密度不够，表现为粗糙的块状伪影；以及深度权重调不好，表现为边缘漏光或细节丢失。

</details>

## 一个容易混淆的地方：PPV 里那个 “Final Gather”

在 Post Process Volume 里打开 **Lumen Global Illumination** 时，会看到 **Method: Final Gather / Radiosity**。这里的 “Final Gather” 是 **GI 的实现方法名**，并非单独的 pass：

- **Final Gather**：使用屏幕探针 + 屏幕追踪 + Radiance Cache，质量高，依赖屏幕上有内容。
- **Radiosity**：只使用 Surface Cache 和世界空间探针，不追踪屏幕信息，对屏幕外场景更稳健，但近场细节和接触处更模糊；主要用于大场景、远景或性能受限的情况。

同名的 “Final Gather **Quality**” 滑块控制的就是屏幕探针的分辨率、光线数和滤波等级。

## 三者的协作流程（一帧内）

```
Surface Cache 更新 / 直接光写卡片
        │
        ├─→ Radiance Cache 追踪（世界空间，稀疏，只更新一部分）
        │
        └─→ Screen Probe 追踪 ── miss 时回退查 Radiance Cache
                    │
                    ↓  时间重投影 + 空间滤波
              Final Gather（全分辨率插值，双边上采样）
                    │
                    ↓
        间接漫反射 → 参与最终光照 / 间接镜面 → 反射合成
```

## 相关调参速查

| cvar | 作用 | 备注 |
|---|---|---|
| `r.Lumen.ScreenProbeGather.DownsampleFactor` | 探针间距，默认 16 | 调小更精细但成本线性上升 |
| `r.Lumen.ScreenProbeGather.TracingOctahedronResolution` | 每个探针的方向数，默认 8，即 64 个 | 降低到 4 会明显噪 |
| `r.Lumen.ScreenProbeGather.SpatialFilterNumPasses` | 空间滤波遍数，默认 3 | 可以大幅降低噪点，但会损失细节 |
| `r.Lumen.ScreenProbeGather.RadianceCache` | 是否用世界空间缓存兜底 | 关闭后屏幕外的光会变黑 |
| `r.Lumen.ScreenProbeGather.ShortRangeAO` | 短距离 AO 补偿 | 用于改善探针在接触处的精度 |
| `r.Lumen.ScreenProbeGather.MaxRayIntensity` | 单根光线的亮度上限，用于抑制漏光 | 室内小窗户场景下很常调 |
| `r.Lumen.ScreenProbeGather.TemporalFilterProbes` | 历史累积质量 | 镜头快速移动时可能需要调低 |

## 一句话记忆

在 Lumen 中，**Radiance Cache 负责获取世界空间中屏幕外的光，Screen Probe 负责获取屏幕上看得见的光，Final Gather 负责把这两份粗糙结果平滑地铺满每一个像素，同时不在物体轮廓上出错**。你看到的中那个 “Method: Final Gather” 只是选了这套方案，并非某个单独的 GPU pass。
