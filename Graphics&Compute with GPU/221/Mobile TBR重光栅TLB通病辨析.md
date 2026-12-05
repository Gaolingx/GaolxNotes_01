# Mobile TBR重光栅TLB通病辨析

## 🧑‍💻 User

mobile tbr架构下跑重光栅应用，tlb是通病吗

---
## 😀 默认助手 (7)

## 先说结论

**如果你说的 TLB 是 MMU 的 Translation Lookaside Buffer：不是通病，也不是 TBR 的必然结果。** TLB miss 由“工作集大小 × 访问局部性 × 页大小”决定，和“是不是 tile-based”没有因果关系。重光栅本身也不会天然造成 TLB 瓶颈——重光栅在移动端首先导致带宽或 tile 存储更紧张，而不是 TLB 更紧张。

**如果你说的 TLB 其实是 tile buffer（片上 tile 存储）/ tile list：那确实是 TBR 的经典问题**，而且在重光栅 + MSAA/BLEND/MRT 下几乎必然遇到。这两件事经常被混为一谈，但处理方式完全不同。

---

## 一、MMU TLB：不是硬伤，但 TBR 有两条间接放大效应

TBR/TBDR 确实会让 TLB 压力比 IMR 更大，不过只是“放大”，不是“病因”：

| 放大路径 | 机理 |
|---|---|
| 多 surface 并发 | 每个 tile 要同时访问 color / depth / stencil / MRT / MSAA 子采样，活跃页数 ≈ attachment 数 × 每 tile 跨的页数 |
| 访问顺序被打散 | 分箱（binning）后按 tile 乱序绘制，原本 streaming 的顺序访问变成跳着采，局部性变差 |

正因为如此，移动驱动才会做 **tile-interleaved / AFBC chunked 布局**——本质就是“让一个 tile 的数据尽量落在少数几个页里”，专门用来压低 TLB miss 和 row 切换。

所以，你看到 TLB miss 高时，真正该查的是**这个布局有没有生效**：

- 该 surface 是否是 linear（被 `lock`/`memcpy`/`GL_PIXEL_UNPACK` 之类的 CPU 访问强制回读）
- 格式是否不支持 AFBC / AFBC 是否被关掉
- 是否频繁创建销毁 RT、频繁切换 FBO，导致布局反复重建
- 是否走了跨进程/共享纹理的 non-tiled 路径

这几项命中任意一条，表现就会很像“通病”；但它本质上是**格式与布局问题，不是架构问题**。

---

## 二、真正的 TBR 通病：tile buffer 溢出与带宽剧增

重光栅应用在 TBR 上真正高频遇到的是这些（这才是“必然遇到的问题”）：

- **tile memory 溢出**：MSAA 4x + MRT + 32bit depth/stencil 很容易超出片上容量；一旦溢出，tile 数据 spill 到 system memory，带宽成倍增长，性能**呈台阶式下跌**而非缓慢下降
- **overdraw 无法被 HSR 消除**：blend、alpha test、`discard`、深度写反馈都会破坏 hidden surface removal，重光栅场景直接变成 fill-rate 硬扛
- **binning 阶段成为瓶颈**：primitive 数量爆炸 + 大量小三角形，tiler 吞吐先达到上限，此时 GPU 的 shader 单元反而空闲
- **resolve / writeback 开销**：MSAA resolve、频繁 readback、RT 复用未用 `loadOp=clear/dontcare`
- **负载不均**：图元在屏幕分布不均，某些 tile 内图元数远超平均，导致 wave 利用率低、尾块浪费

另外，实际的“重光栅”经常是**几何也重**。这时你会先在 binning 阶段遇到瓶颈，而不是在光栅阶段。

---

## 三、如何判定你遇到的是哪一种

<details>
<summary>展开：可执行的二分排查顺序</summary>

1. **先看瓶颈归类**：用 Snapdragon Profiler / Arm Streamline 看是 bandwidth-bound、compute-bound 还是 primitive/tiler-bound。TLB miss 只有在 page-table walk stall 真正阻塞流水时才值得追，否则多半只是伴随现象。
2. **分辨率缩放**：分辨率降到 1/4 后性能接近 4x 提升 → 纯 fill/带宽瓶颈；几乎无变化 → tiler 或几何瓶颈。
3. **关 MSAA**：性能跃升远超预期 → tile memory 溢出或 resolve 带宽。
4. **砍 MRT / 降 depth 精度**：同上，验证片上容量假设。
5. **强制 linear 对比 tiled**：如果 linear 反而更快，说明 tiled 布局或压缩没生效，直接指向“假 TLB 问题”。
6. **单 pass vs 多 pass**：多 pass 大量重复读写 RT，是重光栅最常见的架构性错误。

</details>

---

## 一句话总结

- **MMU TLB** —— 不是 TBR 通病。看到 miss 高，先查压缩/布局是否失效，别急着归因架构。
- **tile buffer 溢出 / 带宽** —— 这才是重光栅跑 TBR 的“通病”，而且可以靠 MSAA 策略、attachment 数量、load/store op、HSR 友好性来规避。

如果你能说一下具体平台（Adreno / Mali / PowerVR）和看到的指标名，我可以帮你判断到底落在哪一类。
