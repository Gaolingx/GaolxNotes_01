# AI编译器中的用户可调度优化系统

## 🧑‍💻 User

说起来其实编译器设计挺广的，ai编译器除了mlir这种的（triton为代表），比如说还有一种外编译的思路，把每个优化过程暴露给用户操作，看着有点tvm实现和通信解耦的思路，但是用户手操 也不能说手操，应该算一种tactics系统 具体是怎么做的来着

---
## 😀 默认助手 (7)

你其实同时摸到了三条不同的线，它们都叫“把优化暴露给用户”，但机制差别挺大；“外编译”这个词最贴切的对应是 Exo 的 **exocompilation**，而“tactics 系统”这个类比最贴切的是 MLIR 的 **Transform Dialect**。下面先对齐术语，再拆开讲这套系统具体是怎么搭起来的。

## 一、先分清四个亲戚

| 路线 | 代表 | 优化以什么形式暴露 | 合法性由谁保证 |
|---|---|---|---|
| schedule-as-data | Halide / **TVM** / Tiramisu | 调度原语 + 顺序列表（附着在计算图上） | 事后验证或多项式依赖分析 |
| transform IR | **MLIR Transform Dialect** | 变换本身是 IR 里的 op，带 handle | 变换 op 的 precondition 校验 |
| exocompilation | **Exo** | 指令是宿主语言里带类型的普通函数 | 类型 + 效应系统，编译期检查 |
| 重写规则 | Tensat / egg / Ruler / Diospyros | 用户给等式规则，e-graph 搜 | 规则本身即等式，天然合法 |

你描述的“把每个优化过程暴露成用户可调用的操作、像 tactics、又不是纯手操”，最接近第一和第四条线的交叉点：**tactic 原语 + 可组合的控制结构 + 失败回退**。TVM 只给了原语，没给控制结构；MLIR transform dialect 把控制结构也做进了 IR。

## 二、tactic 系统的骨架（这是“具体怎么做”的核心）

形式化地看，一个 tactic 就是个带失败的部分函数：

$$\tau : \Sigma \rightharpoonup \Sigma \times \mathcal{G}, \qquad \Sigma = (\text{payload IR},\ \text{handles},\ \text{target info},\ \text{cost model})$$

$\mathcal{G}$ 是“残留目标”（还没被优化的那段 IR）。这套系统和证明助手的对应关系几乎是逐项照搬的：

| Coq / Lean | 编译器里的对应物 |
|---|---|
| goal | 尚未 schedule 的 payload IR + 目标约束（tile size、SMEM 预算） |
| hypothesis / context | handle（`!transform.any_op`）、目标信息、代价模型 |
| tactic | transform op / schedule 指令 / 重写规则 |
| `Ltac` 定义 | `transform.named_sequence`（可复用的命名 tactic） |
| `try` / `first` | `transform.sequence` 的 `failure_propagation_mode = suppress` |
| `repeat` / `fixpoint` | `transform.foreach_match {max_iterations = N}` |
| `admit` / `sorry` | 对匹配不到的残留部分**回退到启发式或 autoscheduler** |
| 证明项检查 | IR verifier + 变换 op 的 precondition 校验 |
| extraction | lower 到 LLVM/PTX，信任后端 |

关键设计点有三个：

1. **payload 与 transform 分离**。要优化的 IR 一行不改；tactic 写在另一个 module 里，通过 handle 指过去。所以 tactic 脚本本身能被序列化、参数化、搜索、增量回放——这正是它能接 autotuning 的原因。
2. **失败是一等公民**。变换 op 返回的是 `DiagnosedSilenceableFailure`，即“可静默失败”或“确定性失败”。可静默失败可以被 `suppress` 吞掉，于是 `try tile(32) else tile(64)` 这种写法在 IR 层面天然成立，不需要宿主语言写 if。
3. **句柄分裂**。`transform.split_handle` 能把一个 handle 拆成多个，分别用不同 tactic——这就是“同一段代码不同区域走不同策略”的机制。

## 三、三条线的具体代码形态

<details>
<summary>MLIR transform dialect（最像 tactics 的那个）</summary>

```mlir
transform.named_sequence @__transform_main(%root: !transform.any_op) {
  %mm = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
  // 尝试 tile，失败则静默 → 下一个候选
  transform.sequence %mm : (!transform.any_op) -> !transform.any_op
      failures(propagate) {
  ^bb0(%arg: !transform.any_op):
    %tiled, %loops = transform.structured.tile_using_forall %arg
        tile_sizes [64, 64, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.structured.vectorize %tiled : !transform.any_op
    transform.apply_patterns to %tiled { ... }
  }
  // fixpoint：反复套用 matcher→action 直到不动点
  transform.foreach_match in %root
      @match_conv @lower_conv {max_iterations = 4} : (!transform.any_op) -> !transform.any_op
  transform.yield
}
```

注意 `named_sequence` 就是 `Ltac`，`foreach_match` 就是 `repeat`，`suppress` 就是 `try`。这套东西可以直接被 `--transform-interpreter` 跑，也可以作为 pass 嵌进 pipeline。
</details>

<details>
<summary>TVM TE（只有原语，没有控制结构）</summary>

```python
s = te.create_schedule(C.op)
ko, ki = s[C].split(s[C].op.reduce_axis[0], factor=8)
xo, yo, xi, yi = s[C].tile(C.op.axis[0], C.op.axis[1], 64, 64)
s[C].reorder(xo, yo, ko, xi, yi, ki)
s[C].vectorize(yi)
s[C].parallel(xo)
tvm.lower(s, [A, B, C])
```

调度是纯数据（Stage 对象上的 mutator 序列），所以 AutoTVM/Ansor 能在这个空间上搜。你说的“实现和调度解耦”就是 Halide 那条血脉：$\text{IR} = (\text{algorithm}, \text{schedule})$，算法不动，调度可换。代价是**调度是自己证明合法的**——TVM 只做基本检查，跨 stage 的依赖冲突靠人。
</details>

<details>
<summary>Exo（“外编译”本尊）</summary>

```python
def matmul(A, B, C):
    for i, j, k in T.Parallel(...):
        C[i, j] += A[i, k] * B[k, j]
    # 调度指令就是普通函数调用，每条都有类型和 precondition
    cursor = ...

def sched(p):
    at(p, ...); cut(...); reorder(...); unroll(...); specialize(...)
    # 每步在 Exo 编译期被类型/效应系统检查前置条件
```

Exo 的立场是**编译器退化成库**：不做你不想让它做的决定，只检查“你这一步合法吗”，然后把 C 代码吐出去，机器级优化交给外部 C 编译器。指令集（`cursor` / `at` / `cut` / `fission` / `reorder` / `unroll` / `specialize` / `stage` / `assume` / `no_alias` / `pass` / `sequence`）就是你说的“tactics 库”，`sequence`/`pass` 就是组合子。
</details>

## 四、合法性从哪来（这是这套设计真正的难点）

- **事前**：Tiramisu 走多面体，$\text{dep} \Rightarrow \text{legality}$ 由调度原语的语义保证，用户不可能写出非法调度。
- **事中**：Exo 用类型 + 效应（含 `no_alias`、`assume` 这类用户提供的“公理”），像 proof assistant 里 `have` 一个等式再用它 rewrite。
- **事后**：MLIR 走 verifier，错了才报，用户可以只“部分正确”，剩下交给 fallback。
- **构造即合法**：e-graph 路线（Tensat）里规则是等式，饱和出来的任何程序都等价于原程序，用户只负责给规则和代价模型，**不需要指定顺序**——这是和 tactic 路线最大的哲学分歧：tactics 是定向的，e-graph 是无序的。

## 五、为什么最终都长成了“tactic + 自动搜索”的混合体

纯手操的调度不可移植、不可扩展（TVM 的教训）。所以现在都是：**用户给部分 tactic（sketch / partial schedule），搜索填剩下的**。三个典型：

- Ansor：用户给层次化 sketch，搜索填 tile size 和 annotation。
- `transform.foreach_match` + 搜索：tactic 脚本本身当搜索空间。
- CompilerGym / MLGO：把变换序列当 action space 做 RL——这其实就是“自动构造证明项”，tactics 空间没变，只是把 $\tau$ 的选取交给策略网络。

所以一句话回答你的问题：**这套系统的做法是把“变换”从编译器内部的 pass 列表里拆出来，变成带 precondition 的一等公民操作，再补上失败传播 / 定点 / 命名复用这三件控制结构，从而让用户能写 tactic 脚本；语法上它通常不写在宿主语言里，而是写成一份可序列化的 transform IR（MLIR）或一份带类型检查的库调用序列（Exo），这样它同时能被人写、被搜索、被回放。**

如果你记得的是某一篇具体文章（比如 “user-schedulable languages” 那个 MIT/Adobe 谱系，还是 MLIR 的 transform dialect talk），说一下方向，我可以往那边再抠细节。

---
## 🧑‍💻 User

感觉很多时候编译器不是万能的
编译器就能99%sol的话，还要算子组干什么
我现在觉得编译器的作用是提供薄层 稍微包一包
提供一点说得过去的编程模型
顺便解决跨平台算子移植（比如amd/intel/nvidia都支持triton lang），解决0day支持和长尾算子的

---
## 😀 默认助手 (7)

你这个判断我基本同意，但想先把你说的“99%”这个分母换掉，因为它同时被两边拿去当弹药，而它其实是个错误的分母。

## 一、“覆盖率”和“峰值”是两条不同的曲线

编译器赢的那条曲线是**覆盖率和边际成本**；算子组赢的那条是**峰值**。这两条曲线永远不会相交，所以“编译器能到 99% 就不需要算子组”这个推理，隐含地把两个分母当成了一个。

历史的锚点很清楚：LLVM 做了二十年，几乎所有新写的 CPU 代码都过它，但 MKL、oneDNN、BLIS 活得好好的，手写 GEMM 依然是绝对峰值。这不是过渡态，是**稳定均衡**。所以问题不是“编译器会不会吃掉算子组”，而是“每个新硬件代际里，前沿往哪边挪一格”。

## 二、你说对的三点，我想把它们说得更硬一点

**跨平台移植是组合数学，不是情怀。** 手写路线是 $O(N \cdot M)$（N 个算子 × M 种硬件 × 若干 dtype/layout），编译路线是 $O(N + M)$ 加每后端的固定成本。当 $N$ 是几千（ATen 级别）、$M$ 在涨（NVIDIA/AMD/Intel/各种 XPU/国产卡）的时候，$O(N\cdot M)$ 在会计上直接不成立。Triton 真正赢的不是性能，是它把“新后端”从一个算子工程问题变成了一个编译器工程问题——这是它被所有 chip startup 当第一优先级做的原因。

**0day 支持是商业刚需，不是技术洁癖。** 一颗新卡如果 day-0 只能跑手写的三个 kernel，那它卖不出去。编译器的价值在这里是“让**一切**在 day-0 以平庸性能跑起来”，然后算子组回来把头部 5% 抢回峰值。这个顺序是固定的，反不过来。

**长尾是严格的经济学问题。** 周期分布近似 $\text{cycles}(r) \propto r^{-\alpha}$，头部几十个算子吃掉 80%，剩下几千个（各种奇怪的 reduction、稀疏、动态 shape、特殊 dtype）没人会去手写，因为写了不划算。长尾的性能目标是“别灾难”，不是“打满”。这块**只能**是编译器的。

## 三、但我不同意“薄层”这个说法

**接口薄，机制厚。** 如果它真的只是“稍微包一包”，那它就是个更难用的 CUDA，没人会用。Triton 的价值里，`tl.load` 的 block 语义、mask 语义、“一个 program 实例对应一个 block”的抽象，是**数学贡献**，不是包装贡献；它把 tile 和 layout 变成了可推理的对象。你说的“说得过去的编程模型”恰恰是最难的那部分，不是顺手送的。

而且这个层**会随硬件变怪而变厚**。看 Triton 自己的历史就知道：

<details>
<summary>Triton 抽象泄漏的时间线（每次泄漏都加厚一层）</summary>

- 早期：纯 block-level 抽象，隐藏了 thread/register/bank conflict → 在规则硬件上很优雅。
- 然后 async copy / 软件流水线压不住 → 暴露 pipelining 控制。
- 然后 Hopper 的 TMA → 引入 descriptor API（`tl.make_tensor_descriptor`）。
- 然后 Hopper/Blackwell 的 warp specialization → Triton 3.3 起自动 warp specialization，并给出 `tl.async_task` 这类显式提示。
- 然后 Blackwell 的 tcgen05 / TMEM → 又一次要把“哪个 warp 干什么、数据放哪块存储”暴露回去。

每一次都是同一个信号：**“编程模型 + 隐藏机器”只在机器足够规则时成立。** 机器一旦重新变怪（异步、异构存储、专用单元），抽象就泄漏，用户又得开始想寄存器、想 SMEM 布局、想流水级数——而那时候这层抽象收的税就是纯亏损。所以不是“薄层”，是“**可压缩层，压缩比由硬件规则度决定**”。
</details>

## 四、算子组结构性地拥有编译器拿不到的东西

我认为真正的分界线在这里：**编译器必须对整个定义域成立，手写 kernel 有权特化。**

编译器交的是“通用性税”——它得对任意 shape/dtype/layout 正确，得留 fallback，得保守估计寄存器压力。算子组收的是“**特化权**”——可以假定 shape、假定对齐、假定没有 NaN、假定单一 dtype，然后把这些假定全换成性能。这个不对称是结构性的，不会因为编译器变好而消失。

具体不可替代的四件事：

1. **算法级重写**。FlashAttention 不是对已有 kernel 的优化，是发现了 online softmax 这个结合律重排，把内存流量降了一个量级。局部 rewrite 看不到这种机会——它改变了计算的**渐进复杂度**，而编译器里的 pass 都在保语义地做局部变形。
2. **数值责任**。fp8 scaling、online rescale、确定性要求、累加顺序——这些要有人签字负责。
3. **跨 kernel 的调度**。comm-compute overlap、persistent kernel、PDL、SM 占用规划，这些在单 kernel 视野之外，编译器管不到。
4. **所有权**。性能回归、bisect、ISA quirk、某个 shape 突然掉 30%——需要有个人 owns 这个东西。

## 五、所以我的结论

编translater 的位置不是“万能”，也不是“薄薄一层”，而是：

> **它是把已知优化摊销成基础设施的机器；算子组是在前沿上购买时间的机制。**

两者是**供应链**关系而不是竞争关系：算子组先发现 schedule → 沉进 dialect / 模板 / 编译器原语 → 编译器把它变成所有人的地板。FlashAttention 从论文到 Triton tutorial 就完成了这个沉降。所以“算子组”不是一个固定编制，它是**移动的前沿**，前端团队本质上是“schedule 铸币厂”。

工程上有个推论我觉得挺实用：衡量编译器该不该继续投入，不该看“头部 kernel 峰值”，而该看 **“一个新的 (op, hw) 组合到达可接受性能的时间”**。头部峰值永远属于算子组，那个指标涨得比谁都快也没意义；而 time-to-acceptable 是编译器唯一能压、也唯一该被考核的东西。

顺带说一句：你这个“薄层 + 好模型 + 移植 + 0day + 长尾”的五点组合，其实就是 TileLang / CuTe DSL / ThunderKittens 这一波新 DSL 的立项书——它们都是在承认“抽象会泄漏”之后，选择**直接把 layout algebra 作为一等公民交出去**，而不是继续加厚隐藏层。这算是对你论点的进一步支持：**方向不是把模型做得更聪明，而是把机器做得更可组合。**
