# SSR局限与粗糙面多次反弹染色高光

## 🧑‍💻 User

image  image 怎么感觉这ssr已经承担了gi的职责了

![image](assets/img-349c0efb-f77b-4230-8793-42bc7b354a9f.png)

![image](assets/img-bc568cb3-cac4-4edc-858a-2e0d70a4d072.png)

---
## 😀 默认助手 (7)

你的直觉基本是对的，但更准确的说法是：**SSR 本来就属于 GI 的“间接高光”分支**，并不只是负责添加镜面效果。HDRP 把间接光拆成两半：

$$
L_o
= \underbrace{\int_{\Omega} f_d\,L_i\cos\theta\,d\omega}_{\text{间接漫反射：SSGI / 光照贴图 / Light Probe}}
+
\underbrace{\int_{\Omega} f_s\,L_i\cos\theta\,d\omega}_{\text{间接高光：SSR / 反射探针 / 光追反射}}
$$

两者都是 GI，只是传统实时管线把漫反射部分交给光照贴图和 probe，把高光部分交给 reflection probe 和 SSR。UE 的 Lumen 更直接，把 reflections 和 diffuse GI 都归进同一套 GI 系统。

## 图里真正发生了什么

两张图的关键差异只有一个：`Smoothness Fade Start` 从 `0.7` 改成了 `0`（`Minimum Smoothness` 两边都是 `0`）。

- **第一张图（0.7）**：Sponza 里砖墙、石地、拱顶这些材质的 smoothness 大多低于 0.7。HDRP SSR 对低 smoothness 材质会逐渐淡出，于是粗糙表面的间接高光主要由**反射探针、天空和环境**提供。你的环境偏冷，画面就偏冷灰蓝。
- **第二张图（0）**：等于关闭了粗糙度阈值，几乎所有表面都按完整权重使用 SSR。粗糙度高时，GGX 高光瓣很宽，SSR 通过屏幕空间采样或锥形追踪得到的只是**屏幕颜色的低频模糊**（再加上 `Denoiser Radius = 8` 的大范围降噪），这相当于把屏幕上被暖色直接光照亮的区域扩散到周围表面，看起来就是漫反射 color bleeding，也就是 GI。
- **掠射角 Fresnel 增强**：走廊墙面和地面有大量掠射视角，电介质的 Fresnel 会趋近 1，高光反射占比大增，于是暖色扩张到接近整个通道。

<details>
<summary>还有两个会放大这种观感的设置（点开）</summary>

- `Tracing` 是 `Mixed (Preview)`：如果 HDRP Asset 启用了 Ray Tracing，这实际是屏幕空间追踪和硬件光追的混合反射，屏幕外或未命中的部分可以由光追补上，已经不是纯 SSR。可在 HDRP Asset 的 Ray Tracing 和 SSR 相关设置里确认；如果没开光追，Mixed 会退化为屏幕空间方案。
- `Screen Space Global Illumination` 同时是开启的：半分辨率、`Max Ray Steps = 48`、带 denoiser。它提供一次反弹的间接漫反射，和 SSR 叠加后 GI 观感更强；两者在颜色缓冲和时域复用上也可能有耦合，具体取决于 HDRP pass 顺序。

</details>

## 为什么粗糙高光看起来像 diffuse GI

当 roughness 增大时，高光瓣展宽：

$$
\int_{\Omega} f_s(\omega_i,\omega_o)\,L_i(\omega_i)\cos\theta_i\,d\omega_i
$$

$f_s$ 变得很宽、很低频，对屏幕颜色的 mip/锥形采样等价于对周围环境做低通滤波。它的形态就是一个“带 F0/Fresnel 染色的辐照度收集器”，和漫反射 GI 的差别只剩下核函数和染色权重。所以 SSR 在大范围粗糙表面上产生暖色溢光并不奇怪：它算的正是**一次反弹的 specular GI**。

## 但它并不是完整 GI

- **单次反弹**：命中点取的是主光照和现有间接光的结果，没有二次以上染色；SSGI 同样只是单次反弹的屏幕空间方案。两者相加也不等于 multi-bounce solver。
- **屏幕空间**：只有当前视点可见的一层表面，屏幕外、背面、相机背后没有数据，只能靠 probe/光追回退；转头或移动相机后颜色会变，屏幕边缘会出现 fade 和接缝。
- **视点相关**：屏幕空间的“染色”不是世界空间固定的多次反弹结果。
- **mip 泄漏**：粗糙度大时采样低 mip，前景暖色会跨深度边缘漏到背景，形成假的 color bleeding。
- **能量与物理近似**：把 `Smoothness Fade Start` 拉到 0，等于让 SSR 强行覆盖到近漫反射材质；宽瓣下 SSR 近似最不可靠，它和 probe 的替换或混合只是近似，容易不守恒或重复计入。
- **噪声与时域问题**：粗糙 SSR 方差大，靠大半径 denoiser 抹平，细节丢失，可能闪烁或拖影；`Clamp Value = 0.8` 只是抑制 firefly。

## 想验证和调整

- 分别开关 SSR 和 SSGI，观察暖色主要来自哪一支；
- 用 Rendering Debugger 的 Lighting 视图查看 `Indirect Diffuse`、`Indirect Specular`、`Direct` 分量；
- 检查 Volume：`Visual Environment`（sky/ambient）、`Indirect Lighting Controller` 的 Indirect Diffuse/Specular Multiplier、Reflection Probe。第一张图的冷色大概率来自环境或探针；
- 检查 HDRP Asset 的 Ray Tracing 与 `Tracing = Mixed` 是否真的走光追；
- 合理设置不要把 `Smoothness Fade Start` 拉到 0：光滑表面用 SSR/光追，粗糙表面的间接高光交给 SSGI/probe/烘焙，避免 SSR 承担近似效果最差的那部分；
- 需要真正的多 bounce、屏幕外染色时，只能靠光追/路径追踪、DDGI、辐射度缓存等方案。

**总结**：图里不能说是 SSR 越界变成了 GI；它本来就是 GI 的高光分支，而粗糙表面的宽瓣把它的输出变成了低频环境染色；`Smoothness Fade Start = 0` 让它接管了原本由偏冷探针负责的粗糙表面间接高光，屏幕内容偏暖，于是整个场景看起来像被 GI 重新染色。它承担的是“屏幕空间一次反弹的 specular GI”，不是完整的多反弹 GI。

---
## 🧑‍💻 User

image 为什么不使用光线追踪整个画面结构直接坏掉了，为什么仅凭ssr很难做出大范围粗糙物体表面经过光线多次反弹染色的高光效果

![image](assets/img-59ddc3ef-490e-44e0-9871-e1c728efa335.png)

---
## 😀 默认助手 (7)

这次画面崩掉并不意外：你几乎把所有让纯屏幕空间 SSR 失效的条件都叠加在了一起。

前后两张图的关键变化是：

- `Tracing`：`Mixed (Preview)` → `Ray Marching`
- `Algorithm`：`Approximation`
- `Minimum Smoothness` 和 `Smoothness Fade Start` 仍为 `0`
- 还开着 `Reflect Sky`，`Object Thickness = 0.01`，`Max Ray Steps = 32`

`Mixed (Preview)` 里光追参与工作，能补屏幕外信息；`Ray Marching` 是**纯屏幕空间**，只剩当前帧 G-buffer 里的数据。前者关闭后，全屏粗糙表面的间接高光就由纯 SSR 硬算，结构自然崩坏。

## 为什么不用光追后画面直接坏掉

SSR 的输入只有当前相机的一帧：颜色、深度、法线。它没有场景 BVH，不掌握世界空间几何。它做的是图像空间射线步进，不是场景查询。

1. **屏幕外信息不存在**：粗糙表面的高光瓣很宽，需要向半球各方向采样。很多方向指向屏幕外、相机背后、物体背面或遮挡物后面，纯 Ray Marching 只能 miss，然后回退到天空或反射探针。`Reflect Sky` 会让未命中的方向直接采样天空，于是屏幕内暖色几何和屏幕外天空的切换形成冷暖斑块和硬边。
2. **屏幕只有单层深度**：SSR 把场景当成高度场，没有体积和厚度概念。`Object Thickness = 0.01` 在石柱、墙体尺度下非常小，射线容易穿薄物或错误命中远处屏幕像素，造成漏光、错误遮挡和细结构闪烁。
3. **粗糙表面需要的采样量远超 SSR**：`Max Ray Steps = 32` 加 `Algorithm = Approximation`，是低步数、近似步进。粗糙度越大，高光瓣越宽，单像素需要的方向采样越多；采样不足会带来巨大方差。降噪只能把噪声抹成斑块，不能补回缺失的屏幕外能量，这正是地面雪花点和墙面花斑的来源。
4. **屏幕边缘和视点依赖**：`Screen Edge Fade Distance = 0.1` 在屏幕边缘淡出 SSR；大范围、长路径的反射很容易离开屏幕，所以墙面、地面和柱子的整体明暗关系会随视角变化，显得不稳定。
5. **SSGI 也在退化或互相影响**：如果 SSGI 的 `Mixed (Preview)` 同样依赖光追而光追被关闭，diffuse 部分也会退化；即使没关，SSR 的错误高光已经覆盖大部分表面。

“画面结构坏了”的视觉原因是：大面积间接光本应**低频、平滑、空间一致**；现在被高频噪声、mip 漏色和错误 fallback 填满，墙面起伏、接触关系和遮挡层次被噪声淹没。

## 为什么纯 SSR 做不了“大范围粗糙表面多次反弹染色的高光”

这是三个根本限制共同导致的。

### 1. 粗糙高光需要半球积分，不是单条反射线

$$
L_o^{\text{spec}}(x,\omega_o)
=\int_{\Omega^+} f_s(x,\omega_i,\omega_o)\,
L_i(x,\omega_i)\,(\mathbf n\cdot\omega_i)\,d\omega_i
$$

- 光滑镜面：$f_s$ 接近 delta 函数，只查一个方向，SSR 很适合。
- 粗糙表面：$f_s$ 是宽瓣，需要整个半球的入射辐射 $L_i$。屏幕只提供可见的一小部分；屏幕外、背面和被遮挡方向没有数据。roughness 越大，缺失比例越高，miss 和 fallback 越多，噪声越大。

### 2. 多次反弹是递归求解，SSR 只做一段屏幕空间路径

要得到“太阳 → A → B → C → 相机”，必须知道 B 的入射辐射里包含 B 自身的间接光。SSR 的一次步进只从当前像素走到屏幕内另一个可见像素；它采样当前颜色缓冲，并非完整多 bounce 辐射场。

- SSGI 是一次反弹的 diffuse。
- SSR 是一次反弹的 specular。
- **SSR + SSGI 不等于两次反弹**；它们只是两个不同 BRDF lobe 各做一次反弹，没有递归收敛。
- 真正的多次反弹染色需要世界空间迭代：path tracing、ray-traced GI、DDGI、辐射度缓存或烘焙光照图。

### 3. 大范围会让屏幕空间近似彻底失效

- 大范围反射路径长，穿出屏幕概率高；`Screen Edge Fade`、屏幕裁剪和 fallback 会把不同照明域的辐射拼在一起，造成假斑块、漏光和不守恒。
- 粗糙 SSR 用屏幕 mip 或随机采样近似宽瓣，会跨深度边缘把前景颜色涂到背景上。这不是物理 color bleeding，而且是视点相关的。
- 对砖石、石膏这类粗糙电介质，镜面 F0 只有约 4%，只有掠射角因 Fresnel 才变强。**大范围暖色溢色主要属于 diffuse GI，而不是 SSR 高光**。强行让 SSR 覆盖近漫反射材质，相当于用错误的 BRDF 分支和缺失的数据去伪造 GI，结果必然难以稳定。

| 方案 | 数据范围 | 反弹 | 粗糙高光 | 主要问题 |
|---|---|---|---|---|
| 纯 SSR Ray Marching | 当前屏幕一层 | 1 | 很差 | 屏幕外缺失、噪声、厚度错误、视点相关 |
| RT 反射 | 世界空间 BVH | 1 | 好一些 | 仍需降噪；一般不是多 bounce |
| RTGI / Path Tracing | 世界空间 | 多次 | 物理正确 | 昂贵、噪声大、版本和硬件门槛 |
| 烘焙 GI / DDGI / 探针 | 世界空间缓存 | 可多 bounce | 主要是 diffuse；探针提供静态高光 | 静态、动态受限、精度有限 |

<details>
<summary>针对这套设置的调整方向</summary>

- 如果硬件和 HDRP Asset 支持 Ray Tracing，把这套画面的 SSR 用回 `Mixed` 或 `Ray Tracing`，不要用 `Ray Marching` 覆盖全屏粗糙表面；同时检查 HDRP Asset 的 Ray Tracing 是否真正开启。
- 即使打开 RT 反射，通常也只是单次反弹；要多次反弹染色，需要 RTGI、path tracing、DDGI 或预计算 GI。
- 必须用纯 SSR 时，把 `Smoothness Fade Start` 调回合理值，例如 0.5 到 0.8，并把 `Minimum Smoothness` 提到大于 0；SSR 只负责光滑、湿润或金属表面，粗糙表面的间接光交给 SSGI、反射探针或光照贴图。
- `Algorithm = Approximation`、32 步、`Object Thickness = 0.01` 都过于激进；若要保留 SSR，需要提高质量、更多步数、按场景尺度调 thickness，并放开 Full Resolution 和降噪半径的控制，不要用大半径降噪掩盖缺失能量。
- 如果目标是“大范围粗糙物体表面经过多次反弹染色的高光效果”，正确工具是全局 GI 求解器；SSR 的合理定位始终是**光滑表面的单次屏幕空间高光近似**。

</details>

总结：画面坏掉，是因为把纯屏幕空间方法用在了需要“全局可见性 + 宽瓣半球积分 + 多次递归弹射”的问题上。之前光追补上了屏幕外信息；关掉它，SSR 的信息瓶颈和噪声就完全暴露出来了。

---
## 🧑‍💻 User

一眼锁定右侧 Inspector 里的罪魁祸首：我们把 Screen Space Reflection（Mixed RTR）的 Minimum Smoothness 设为 0，又把图 2 的 Smoothness Fade Start 从 0.7 直接拉到了 0！

这里面有三个非常物理的原因让 RTR 看起来直接接管了 GI 的活：
1. 宽瓣 GGX 在高粗糙度下本来就接近漫反射半球积分
把 Smoothness Fade Start 拉到 0 后，HDRP 强行对 Sponza 全场景的粗糙石板地和砖墙以 100% 权重发射宽瓣 GGX 反射光线，再加上你的 Denoiser Radius 开到了 8，糊开之后视觉上就跟间接漫反射 GI 极其相似；
2. 走廊大掠射角（Grazing Angle）拉满了菲涅尔权重
虽然石板和砖墙是非金属（正入射 F0 只有约 4%），但你这个长廊视角几乎全是贴地/贴墙的大掠射角，菲涅尔反射权重会飙升，直接把隔壁庭院的暖黄色光大面积反射铺满了整条走廊；
3. 图 1 显蓝是因为回退到了冷色调默认探针
图 1 里 Fade Start = 0.7，低于 0.7 的粗糙砖石全部按比例衰减回退到了偏冷蓝的天空/默认 Reflection Probe；图 2 取消衰减后不再混入冷蓝探针，冷暖反差瞬间拉满，所以看起来就像“突然多了一层暖色 GI”。

不过实战里不建议真拿 RTR 这么顶替 GI：所有粗糙表面全追高发散 GGX 射线非常吃性能，而且地面容易泛出一层塑料/湿石板般的掠射油光。常规做法还是把 Minimum Smoothness / Fade Start 留一点阈值，把漫反射暖光回弹交给 SSGI/RTGI，同时检查一下场景默认 Sky/Reflection Probe 是不是给得太蓝了～

---
既然RTR可以当GI用，那这个和PT不很像了吗，干嘛还分gi和di

---
## 😀 默认助手 (7)

先把缩写统一一下：`RTR` 是 Ray Traced Reflections（这里指半混合/光线追踪反射），`PT` 是 Path Tracing；`DI` 通常指 Direct Illumination。

你的三点分析基本成立，只是第 1 点补一个限定：**高粗糙度 GGX 只是高光瓣变宽，不是变成 Lambertian 漫反射。** 它在 Fresnel、F0 能量、单散射能量损失、多次散射补偿上都和 diffuse 不同。HDRP 用宽瓣采样加大降噪把它抹成了“像漫反射 GI”，这是视觉近似，并非 BRDF 等价。而且画面里大面积暖色其实是 SSR、SSGI、探针和 Fresnel 共同作用的结果；砖墙、石膏上的大面积暖色染色，物理上本来主要属于 diffuse GI。

## RTR 和 PT 像，但只是“局部像”

它们确实共享同一个核心操作：**从表面发一条光线，到世界空间求交，取回命中的入射辐射**。RTR 用 BVH 追第一段射线时，和 PT 的第一 bounce 在实现上很像。SSGI 也类似，只是改成追 diffuse 方向。

但完整的光照传输是递归的：

$$
L_o(x,\omega_o)
= L_e(x,\omega_o)
+ \int_\Omega \big(f_d(x,\omega_i,\omega_o)+f_s(x,\omega_i,\omega_o)\big)
L_i(x,\omega_i)\,\cos\theta_i\,d\omega_i
$$

其中 $L_i$ 本身又包含其他表面的反射：

$$
L_i = L_e + \mathcal{T}L_i
\quad\Longrightarrow\quad
L = L_{\text{direct}} + L_{\text{1-b}} + L_{\text{2-b}} + L_{\text{3-b}} + \cdots
$$

- **RTR**：只计算一次反射事件，只覆盖 $f_s$ 这一项，并且采到的入射辐射是屏幕/光追命中的当前颜色或近似环境，不会递归回传；最多再靠降噪做成低频外观。
- **SSGI / RTGI（常见实现）**：主要是 diffuse 的一次反弹近似，也不是完整多 bounce。
- **PT**：在每次命中点都采样光源的直接项（NEE / 阴影射线），再用 BSDF 采样继续下一次反弹，用 MIS、Russian Roulette 等估计任意长度的路径，最后把 direct + 全部 indirect 加起来。

所以 **RTR 是“完整 GI 里的单 bounce 高光项”的实时近似，PT 是“解完整渲染方程的算法”**。RTR 偶尔能伪装出 GI 的观感，不代表它和 PT 等价；它缺少的是：

- diffuse 间接光；
- 多次反弹；
- 递归能量传递；
- 对全部方向半球积分和光源采样；
- 真正的能量守恒与无偏性（RT 反射加降噪是带偏置的实时近似）。

高粗糙度下 RTR 看起来像 GI，只是因为宽瓣把“局部高光”变成了对周围环境的大范围低通采样，再被降噪抹平；这并不改变它只做了一个 specular bounce 的事实。

## 那为什么还分 GI 和 DI？

因为 GI 和 DI 是**同一套传输方程里的路径分类**，区分两者主要是为了工程实现和采样策略，并不代表两种物理机制。

- **DI（直接光）**：光源直接照到表面，中间没有其他表面弹射。阴影边缘锐利、高频细节多，可以用 shadow map、逐光源循环快速算。
- **GI（间接光）**：光线经过至少一次其他表面弹射。低频、颜色串色、软阴影、接触处提亮，噪声大且昂贵。
- 两者相加才是完整解。PT 虽然叫“路径追踪”，它算的是完整的 direct + indirect，并不是只算 GI。PT 里仍然要单独做 direct：每个命中点向光源发射 NEE 阴影射线，再采样 BSDF 续接间接路径；这只是为降低方差，并不表示物理上把光拆成两个系统。

实时管线（比如 HDRP）会拆开做，是因为：

- 直接光需要高质量阴影和逐光源 BRDF；
- 间接光需要大范围空间信息、降噪、时域复用、缓存或探针；
- `Screen Space Global Illumination` 实际上只是 diffuse 一次反弹的屏幕空间近似；
- RTR 只是 specular 的一次反弹近似；
- 反射探针、光照贴图、DDGI、RTGI 各自补不同部分。

因此工程上才有“DI pass + GI pass + 反射”这种结构。RTR 并没有取消 DI，也没有取代 GI；它只是把原来由反射探针负责的**间接高光项**换成屏幕空间/光追的近似。RTR 可以冒充 GI 的某些画面，但它无法覆盖 diffuse 间接光、多 bounce 和全局能量传递；`SSR + SSGI` 也不等于做两次反弹，它们只是两个 BRDF 分支各做一次反弹。

<details>
<summary>顺带澄清：如果 DI 指 Diffuse Indirect</summary>

如果这里的 DI 指的是 Diffuse Indirect，那么分类轴就变成 BRDF lobe：一项是 diffuse 间接光，一项是 specular 间接光。两者都属于 GI，只是同一个积分里的 $f_d$ 和 $f_s$ 两项。RTR 只碰 $f_s$，SSGI 只碰 $f_d$——仍然是分项近似，不是两套独立物理。

</details>

## 回到实战

- **RTR 当 GI 用**：只适合作为特定镜头下的视觉 hack；在粗糙表面全屏追高光、再加降噪，性能开销大，且容易泛出掠射油光/塑料感；相机移动、光源在屏幕外、需要多次反弹染色时就会露馅。
- **常规做法**：直接光继续用主光照；光滑/湿润/金属表面用 RTR 做单 bounce 高光；rough 表面的间接高光交给反射探针或 SSGI；大面积漫反射染色交给 SSGI、RTGI、DDGI 或烘焙 GI。
- **要真正接近 PT 的完整多 bounce 效果**：需要路径追踪，或者实时的 RTGI/DDGI + 降噪/时域累积 + 探针混合；单纯把 RTR 的粗糙度阈值拉到 0，并不能变成 PT。

一句话：**RTR 像是在 PT 路径空间里只保留了“一段 specular 反弹”并加了模糊降噪；PT 是把所有路径类型、所有反弹深度都解出来。GI/DI 是传输路径的命名和管线分工，不是两套互相替代的物理。**

---
## 🧑‍💻 User

不过我玩过的端游/手游里面，开启ssr确实大部分时候除了镜面反射能看到倒影没区别感觉，好浪费，这种“冒充”DiffuseGI必须得是开rt的3a才有的效果吗

---
## 😀 默认助手 (7)

不是必须。你在端游和手游里看到的“开 SSR 只有镜面倒影变化”，才说明设置是正常的。它恰好说明：**游戏里的 diffuse GI 早就在别的地方算好了，SSR 只负责间接高光层。**

## 为什么游戏里 SSR 只有镜面变化

商用游戏通常不会把 `Smoothness Fade Start` 拉到 0，让 SSR 覆盖粗糙砖墙。原因是：

- 粗糙表面上的宽瓣高光每次像素都要采样很多方向，太贵；
- 屏幕空间只有可见的一层信息，粗糙表面大量方向会离开屏幕，噪声和闪烁严重；
- 降噪只能去掉噪声，补不回缺失的屏幕外能量，还容易出现 TAA 拖影和“塑料、湿石板”油光；
- 砖石、石膏这类粗糙电介质正入射高光只有约 4%，只有掠射角才因 Fresnel 变亮，物理上大面积暖色染色主要来自 **diffuse GI**，并非 SSR 高光。

更关键的是：**游戏里的反射探针和光照贴图是按场景烘焙好的**。粗糙表面的 fallback 探针本身就带暖色反弹，不会像 Sponza 默认天空探针那样偏冷蓝。所以关闭 SSR 后：

- 烘焙 GI、光照探针和 SSGI 提供的漫反射暖色仍在；
- 只有光滑表面上的倒影被去掉；
- 整体画面看起来自然只有镜面和湿地面变化大。

你截图里一改 SSR 整个走廊变暖，是因为冷探针回退被暖色 SSR 替换，再加上 SSGI、降噪和掠射 Fresnel 一起放大。这是 demo 或调试环境下的“探针失配”现象，不是常规游戏里的典型 SSR 表现。

## 不开 RT 也能做 Diffuse GI

| 方案 | 是否需要硬件光追 | 动态性 | 反弹 | 常见场景 |
|---|---|---|---|---|
| Lightmap、Radiosity 烘焙 | 不需要 | 静态 | 多次 diffuse bounce | 手游、端游、主机大量使用 |
| Light Probe、SH Probe、Irradiance Volume | 不需要 | 探针静态、动态物体可采样 | 预处理或探针插值 | 几乎所有游戏 |
| Reflection Probe、Cubemap、Planar Reflection | 不需要 | 静态捕获或局部动态 | 高光近似 | 粗糙或镜面反射的 fallback |
| SSGI | 不需要 | 动态 | 1 bounce 屏幕空间 diffuse | UE、HDRP 等高端 PC/主机 |
| Lumen Software、VXGI、DDGI | 通常不需要硬件 RT | 动态 | 近似多 bounce | UE5、PC/主机；重，移动端少 |
| RT Reflections | 需要 RT | 动态 | 1 bounce specular | AAA 的 RT 反射模式 |
| RTGI、Path Tracing | 需要 RT 加速 | 动态 | 多次 bounce，物理正确 | 高端 AAA、离线渲染 |

所以：

- **Diffuse GI 本身并不依赖光追**；最有性价比的方式一直是烘焙、探针和 SSGI；
- 你截图里的“粗糙 SSR 冒充 diffuse GI”**没有 RT 也能出现**；纯 `Ray Marching` 就能做，只是容易画面崩坏、噪声大、视角相关，不适合直接作为正式游戏的 GI 主方案；
- 稳定、动态、大范围、多次反弹的 GI 才需要 RTGI 或 Path Tracing。

## 开了 RT 的 3A 也未必有真正的 Diffuse GI

很多“支持 RT”的端游其实只做：

- RT 反射：海水、玻璃、金属、大理石上的倒影更完整；
- RT 阴影或 RTAO；
- 但 diffuse GI 仍然靠烘焙和探针，所以开不开 RT 对整体漫反射暖色影响不大。

真正把 diffuse GI 交给光追的，是 **RTGI 或 Path Tracing 模式**，不是“光追开关”本身：

- `Battlefield V` 那类早期 RT 游戏主要用 RT 反射；
- `Metro Exodus Enhanced` 用的是 RTGI；
- `Cyberpunk 2077` 的 RT Overdrive 是 Path Tracing，才接近完整光追 GI；
- UE5 的 Lumen 有软件追踪路径，不依赖硬件 RT 也能做动态 GI 和反射；主机、PC 上都有使用；
- `Fortnite` 这类 UE5 游戏利用 Lumen，并不是“必须 RTX 才有 GI”。

## 手游为什么更少见

手游主流仍是：

- 烘焙 Lightmap、SH 探针和 Cubemap；
- 水面用平面反射或简单 SSR；
- 展台、玻璃、金属才用低成本反射探针。

原因是移动 GPU 对屏幕空间 pass 的带宽和填充率很敏感，粗糙 SSR 代价更高；SSGI、Lumen 级别的动态 GI 在移动端还很重。近两年旗舰手机 SoC 开始支持硬件光追，但实际游戏里大量用 RTGI 或 Path Tracing 的还很少，更多是局部反射、阴影或演示。

## 所以“好浪费”吗？

分情况：

- 如果玩家看到开 SSR 只多了镜面倒影，说明 SSGI 或烘焙 GI 已经在正常工作，SSR 只是在做它该做的高光部分；
- 如果游戏画面里只有水面、玻璃等少量光滑区域，却开了全屏高成本 SSR，这确实可能性价比低，用平面反射或 cubemap 更划算；
- SSR 真正有价值的是屏幕内大面积动态反射：移动光源、角色、载具、动态场景在湿地面、金属、玻璃上的倒影，探针无法实时更新这些内容；
- 对粗糙表面，游戏正确做法通常是让 `Smoothness Fade Start` 保持阈值，把高光交给反射探针，把 diffuse 交给烘焙、SSGI 或 RTGI。

一句话：**“SSR 只有镜面变化”是正常表现，不是浪费；“SSR 冒充 Diffuse GI”也不是 RT 3A 专属，而是屏幕空间宽瓣反射的视觉 hack，能在没有 RT 时出现，但通常不稳定、不物理、不适合作为正式 GI 方案。**真正稳的多 bounce Diffuse GI 可以靠烘焙、探针、SSGI 或 Lumen Software；硬件 RT 和 Path Tracing 只是高端的完全动态方案，并非唯一途径。
