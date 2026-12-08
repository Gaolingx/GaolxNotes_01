# CUDA生态割裂难题

## 🧑‍💻 User

我发现cuda生态也挺割裂的
主要cuda从hopper开始也都是breaking change了
比如说没有fa4的话你在blackwell只能用fa2，那直接裂了
fa34不太有通用性 就是h特化和b特化
主要是 你不做特化性能拿不到
哪怕是普通的memory bound kernel也开始倒胃口了
随着老黄的芯片越来越奇怪
正经lab从框架到算子基本上都是自己写+改的 

---
## 😀 默认助手 (7)

你这个观察在细节上说得很准，但我想把一个地方说得更清楚一些：**真正的断裂出现在编程模型层面，而不只是工具链层面**。从 Volta 到 Ampere 到 Hopper，变化属于“加了一条指令”、你可以选择不用；从 Hopper 到 Blackwell 的变化属于“原来的路走不通了、你得重写”。

## 断在哪儿

| 代际 | 新增能力 | 是否 breaking |
|---|---|---|
| Ampere | `cp.async`、TF32 | 否，可以不用 |
| Hopper | `wgmma`、TMA、cluster/DSMEM | 半 breaking，`wgmma` 是异步的、累加器在寄存器、必须 warpgroup 协同 |
| Blackwell | `tcgen05.mma`、TMEM、2-SM MMA、`nvfp4`/block-scaled | 是，累加器搬到 TMEM、单线程发射、CTA pair 约束、`wgmma` 不再是那条路 |

再叠上工具链那一层：`sm_90a` 的 arch-specific 特性**不向前兼容**，`sm_90a` 的 cubin 不会在 `sm_100` 上跑，所以库要按架构分 bin，二进制膨胀、JIT 变慢。NVIDIA 后来才补了个 `sm_100f` 的 family target 来兜这个坑。这就是你说的“裂了”在工程上的具象化。

FA3 是 Hopper 特化（`wgmma` + TMA + warp specialization + ping-pong），FA4 是 Blackwell 特化（`tcgen05` + TMEM），两边代码几乎不共享。**而且注意 FA4 是用 CuTe DSL 写的 Python**，这件事本身就是信号：连 Tri Dao 那个组都不打算再手维护两套 CUDA 了。

## 但有两处我想替生态辩护一下

**一，“特化才拿得到性能”不完全对，准确说是“特化才拿得到最后 20%”。** 剩下 80% 的路径其实在变好：CUTLASS 3.x 的 CuTe 抽象、CuTe DSL、TileLang、Triton 的 Gluon dialect，方向都是“一份 mainloop/epilogue 描述，按架构 tag 出不同 codegen”。所以“自己写”的含义正在从“自己写 PTX/SASS”偏移到“自己写 CuTe 或 TileLang 层”。真正还在裸写 `tcgen05` 的，基本只有做 kernel 本身当产品的团队。

**二，memory-bound kernel 的“倒胃口”我觉得是另一个病。** 这类 kernel 写出来不难，难的是它在架构间的性能悬崖位置不一样：pipeline depth、TMA 在途请求数、occupancy 三者的耦合关系每代都变。B200 更狠，它是**两颗 reticle die 用 NV-HBI 拼的**，同一份 copy 代码的有效带宽取决于数据落在哪颗 die、跨 die 流量多少，而这个拓扑 NVIDIA 没完整暴露给你。所以你测出来的 8TB/s 是峰值，不是你的 kernel 能拿到的。这才是“老黄的芯片越来越奇怪”最疼的地方：不是要新指令，是要新心智模型。

## 真正的税可能不在写，在验证矩阵

我见过的团队，把 kernel 从零写到能上生产，成本结构大概是：

- 写第一版：$1\times$
- 调到最后 20%：$2\text{–}3\times$
- **新架构移植 + 重建正确性/性能回归矩阵**：$0.5\times$ 每代，而且 arch × dtype × shape × 并行策略 × 库版本 是乘起来的

所以“从框架到算子全自己写”这件事，只有在 frontier scale 上才 rational，因为你有 20+ 个 kernel 摊薄这条固定成本，而且你的模型结构本身就偏离 vendor 假设（MoE 路由、非标 attention mask、超长序列的 comm-compute overlap）。中小实验室全自研，通常是把自己拖进一个每 18 个月必须重组一次的 kernel 团队。

## 一个我觉得比较务实的中间态

- vendor 能覆盖的（GEMM、标准 attention 的某个子集、conv）就用 `cuBLASLt`/`CUTLASS`，别自己写
- 只自研真正 bound 住你的那 1–3 个：非标 attention、fused norm+rope、MoE dispatch、通信重叠
- 加一层很薄的 arch dispatch，kernel 当“带架构 tag 的产物”管理，配 golden reference 做正确性锚
- 共享层尽量往 CuTe DSL / TileLang 上压，把“每代重写”压成“每代改 tag + 补 epilogue”

说白了，生态割裂的解法不是“更统一的 CUDA”，是**承认它不会统一，然后把架构差异变成配置项而不是分支**。老黄的产品节奏不会等人，这块的摩擦成本只能自己内化。

你们现在是已经在维护多架构 kernel 了，还是在评估要不要开始自研那条路？这两种处境下我给的取舍会不太一样。
