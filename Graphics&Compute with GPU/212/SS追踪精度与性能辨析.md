# SS追踪精度与性能辨析

## 🧑‍💻 User

说起来ss tracing算法不是很成熟了吗，第一步是通过depth pyramid pass gen hiz mip chain 启发式搜索，理论上是比固定步长省的 而且精度估计也更好来着

---
## 😀 默认助手 (7)

成熟是真的成熟，但你那两句话里，“省”和“精度更好”我都想打个折——而且是两个不同的、可以分别反驳的命题。

## 1. 先确认成熟度

是成熟到“everyone ships it”了：Uludag 2014 的 Hi-Z cone tracing（Frostbite）、McGuire & Mara 2014 的 screen-space DDA（精确基线）、Lumen 的 screen trace 走 HZB、FFX SSSR 也有层级 march。所以今天的 bar 早就不是“有没有”，而是“漏不漏、抖不抖、出屏怎么办”。

## 2. “比固定步长省”——只在特定 ray 分布下成立

省的是**平均 tap 数**（空 cell 跳跃是 $O(\log D)$ 量级，DDA 是 $O(D)$），但代价结构完全变了：

| 场景 | Hi-Z | 固定步长 / DDA |
|---|---|---|
| 垂直入射、短 ray、大片空区 | 大赢，2~4x | 每步都在做无用功 |
| **掠射 / 近似平行屏幕平面**（地板、水面反射的典型） | 对角落穿越 ~2000 个 cell，且沿射线方向几何密集时**没有空 cell 可跳**，还要额外付 mip descent | 一样 $O(D)$，但指令流规整 |
| divergence | 循环长度数据依赖，warp 内最慢 lane 决定吞吐 | 步数固定、可 unroll、texture cache 连贯 |
| HZB 构建 | 全屏 pass，1080p 约 0.1~0.3ms，**短 ray 场景里 build 可能比 trace 本体还贵** | 0 |

所以实测通常是 1.5~3x，但“rough + 长 ray + 高 divergence”时经常打平甚至输。它的优势要摊薄在 SSAO / contact shadow / Lumen 共享同一个 HZB 的前提上才明显。

## 3. “精度更好”——这里得纠一下

> Hi-Z 是“用更少的 tap 换**更均匀的 miss 分布**”，不是“用更少的 tap 得到**更准的 hit**”。

- **位置精度不来自层级遍历**：Hi-Z 递降到 mip0 后给你的仍然是一个 cell 级 bracket（≤1 pixel），后面照样要 binary / secant refine 2~4 taps。DDA 给的也是 1-pixel 精确的 bracket。refine 相同的情况下，两者命中位置精度同级。
- Hi-Z 真正赢的是**召回率**：等成本下不漏细几何。这是“有没有命中”的精度，不是“命中在哪”的精度。
- 而且它不是免费的，引入了新的错误模式：
  - 经典实现是**单点 / 边界点比较 + 深度单调性假设**，不是严格的区间相交测试。严格无 miss 的条件是
    $$[z_{enter},\,z_{exit}] \cap [z_{\min},\,z_{\max}] \neq \varnothing$$
    需要 min+max 双通道金字塔。只存 min 的版本会漏掉“侵入 cell 但不在比较点上”的几何。
  - 只存 min 还会造成 **false hit**：cell 里有近处遮挡物，整个 slab 都判“命中”，薄物体 / 近遮挡前产生漏光、halo、反射穿透。
  - 这些 miss/false-hit 被 TAA 抹开后是 **ghosting / popping**，比固定步长的 stair-step 难调多了——stair-step 至少是空间域、可复现的。

<details>
<summary>关于“启发式”那一步的具体含义（展开）</summary>

Uludag 的做法能成立，靠的是 view-space depth 沿 $t$ **线性**（不是 screen-space 线性，screen space 里线性的是 $1/z$）。所以每次下探 mip 时，可以只比较射线在 cell 入口/出口的深度和该 mip 存的 min depth，而不必把整个 cell 的 slab 都算一遍。省了这个 slab test，就换来了上面说的漏检。反过来说，如果你的 compare 点在 screen space 里插值 depth 而不是 $1/z$，误差在掠射角下会指数放大——这是很多自研 HZB trace 的第一个 bug。

</details>

## 4. 真正决定画面质量的其实不是 tracer

出屏 fallback（SSR 最大的洞，比 trace 精度重要一个数量级）、thickness 判定、backface 剔除、roughness 的 stochastic + denoiser、jitter/TAA 配合、contact hardening。在混合管线里，screen trace 已经退化成“cheap 的一层”，精确性让位于方差和稳定性。

---

一句话总结：Hi-Z 是**成本工程**上的成熟，不是**正确性**上的成熟。把它当“更聪明的跳过”没问题，当“更准的求交”就容易被 false hit 反噬。

你是在 UE 里碰这个还是自己写？具体哪种 artifact 让你起这个疑问的——反射穿透还是出屏的硬边？
