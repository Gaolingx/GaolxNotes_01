# Komorebi项目分析

## 🧑‍💻 User

请分析介绍一下该 under active dev 项目 https://github.com/KohakuBlueleaf/Komorebi

---
## 😀 默认助手 (7)

我会先获取这个 GitHub 仓库的信息，再进行分析。

直连抓取失败，我来试试浏览器工具。

# Komorebi：面向 Tenstorrent Blackhole 的裸机编程模型

> 我读了仓库 README、官方文档站（首页、教程第 1 篇、Tensix runtime 概念页、X280 threads 页、Measured 页、0.2.0 release notes）。GitHub 页面上的 star 数和 commit 时间线因网络受限未能取到，所以下面不引用星标类数据。

---

## 一句话定位

Komorebi（日语“木漏れ日”，意为树叶间漏下的阳光）由 **KohakuBlueleaf**（即 Kohaku-Lab / Kohaku-TT 的作者）开发，采用 Apache 2.0 许可，是一个**让开发者直接在 Tenstorrent Blackhole（P150A）加速卡的 Tensix 核心上跑自己的 C++、在 X280 核心上跑 C，并从 Python 侧驱动**的编程模型与框架。

它的核心宣言是：

> **Move the data, move the thread, or move the code.**
> （搬运数据、搬运线程，或者搬运代码本身。）

与 TT-Metal / TT-NN 那套“用算子搭图”的高层路线不同，Komorebi 走的是**逆向和裸机**路线：它把卡当作 120 台各自带内存、各自运行程序的小计算机组成的网络，由你来决定每个核做什么、何时做。

---

<details open>
<summary><b>1. 它解决什么问题：Blackhole 的硬件现实</b></summary>

一张 Blackhole 卡上有 **120 个 Tensix 核心**，每个核有自己的 L1 内存和自己的程序，**没有任何东西会自动帮你把工作切分到它们上面**。同时卡上还有一类完全不同的核：**X280 集群**（RISC-V，带缓存、可访问 DRAM bank），原本用于“控制面”。

TT-Metal 隐藏了这个结构；Komorebi 则把它暴露成**一等公民的编程抽象**：

| 角色 | 硬件 | 在 Komorebi 里是什么 |
|---|---|---|
| 计算面 | 120 个 Tensix 核 | 常驻 kernel（persistent kernel）+ 由命令触发的 handler |
| 控制面 | X280 cluster 0 | **dispatcher**：从主机 / 图 / 线程收取命令并下发 |
| 决策面 | X280 cluster 1–3 | **线程**：跑普通 C，做不规则决策、提交命令 |
| 主机 | Python（`komorebi` 包，CLI 为 `kmr`） | `Session` / `Run` / `submit` / `wait` |

</details>

<details open>
<summary><b>2. 四个核心抽象（框架的“骨架”）</b></summary>

### 2.1 Command（命令）— 最小调度单位
- 一条命令是**一个 64 字节的行**：序号、handler 编号、标志位、ring slot、group、**10 个 32 位参数字**。
- 一核上的 kernel **加载一次后常驻**，之后每条命令就是“调用一个 handler”；handler 编号 1–239 归程序所有，`EXIT` 结束 worker。
- 最多 **64 条命令同时在途**（0.2.0 从 16 提升而来），默认窗口深度为 4。

### 2.2 Group（核组）+ 完成语义
- group 是**连续的一段核**，每条命令自己指定分给谁；一个 group 大小不必对齐到网格的列。
- 完成是按 group 汇报的：核 → 行 leader → 首核 → 一次写回确认。所以**多个 group 可以真正并发**。
- 带 `KM_FLAG_RESULT` 的命令会附带一个 **32 位结果字**回来——这是让核“返回答案”的通道。

### 2.3 核间通信：静态 vs 动态断点
这是我觉得设计上最漂亮的一处区分：

| 类型 | 何时可知 | 机制 | 性能特征 |
|---|---|---|---|
| **静态断点** | 跑之前就知道谁发给谁、发多少 | `emit`/`arrive`（写固定 slot + port 计数）、`reduce`（按 owner 或按树）、`broadcast`（沿行/列多播，带 in-flight 窗口） | 无 header、无队列，最省 |
| **动态断点** | 依赖**数据**决定 | 每核在 DRAM 里一条队列，发送方用一次 atomic add 预约位置后直接写；接收方按序整包（≤32 条）读取；有 send quota 限流 | **满 inbox 不会死锁整个网格**（发送方从不等待接收方） |

命令用 `KM_FLAG_EXCLUSIVE` 保证重叠 group 的命令不会同时在飞。

### 2.4 X280 Threads — 把“不规则”部分搬上卡
线程是运行在 work cluster（每 cluster 4 个一致性 64 位核，共 3 个可用 cluster = 12 核）上的**普通 C**，不处理 tile：
- `kmx_submit` / `kmx_wait` / `kmx_poll`：通过 **command ring** 向 dispatcher 提交命令，往返约 **53 µs**（1000 MHz）。
- `kmx_parallel` / `kmx_spawn` / `kmx_join` / `kmx_parallel_all` / `kmx_push`：跨核、跨 cluster 并行。
- **Region 是唯一的会面点**：Tensix 核通过 NoC 写入 region，线程当作内存读写；但由于 cluster 走 cache 而 NoC 写绕过 cache，必须显式 `kmx_invalidate` / `kmx_flush`。
- `kmx_fetch` / `kmx_store`：让 Tensix 核替线程搬运其它 bank 或另一张卡的数据（64 MiB / 1.06 ms）。
- 硬约束很有意思：**无 libc、无 .bss、镜像 ≤ 126,976 字节、每个循环必须有界**（否则集群卡死，只能整卡 reset）。

</details>

<details open>
<summary><b>3. 0.2.0 的新增内容：Overlay 与 Islands</b></summary>

标题里的 “move the code” 就落在这里：

- **Overlay（代码按需搬移）**：不在初始 kernel 里的代码编译后放在 DRAM，核第一次需要时把它拉进自己 L1 的一个 slot 再调用。handler、message、leader 的 cast、甚至 X280 的答复都可以**指向一个 overlay**——代码跟着工作走。
  - 找到一个已驻留的 overlay 部分：**0.07 µs**；加载一个新部分：**0.88 µs**；整组换程序：**2.3–2.6 µs**（从 X280 线程发起 6.2 µs，从主机发起 134.9 µs）。
- **Islands（多卡即一个程序）**：每张卡是一个 island，有自己的网格和 dispatcher；`ranks` 跨 island 扁平编号，tensor 按 hint 放置；命令、页面、message、reduce、broadcast、collective 都能跨以太链路。**为单卡写的 kernel 在两张卡上不用改就能跑。**
- **Program 共享一次 run**：多个 program 可各占一组核，或在所有核上都装；group 可以在 run 存活期间换 program（`run.load` / `kmx_load`）。
- **主机通道提速**：tensor 读写走卡上 PCIe tile 的 host channel，20 MiB 帧读回 **7 ms**（旧设备 API 需 10 s）。
- **容错**：`run.inspect` 查看运行中核的状态与等待；超时命令被放弃；挂死的核可被单独 reset 并重载，其它核继续跑。

</details>

<details open>
<summary><b>4. 写在 Python 里的 kernel（main 分支的实验特性）</b></summary>

这个我认为是它最有想象力的方向——把 kernel 写成 Python 类，**在类创建时就编译成 C++ kernel**：

```python
class SwiGLU(km.Program):
    D = km.constant(32); H = km.constant(96)
    WIDTH = km.constant(8); CHUNK = km.constant(2)
    h: km.L1[km.fp32, 1, WIDTH, 32, 32]

    @km.tile_function(fidelity="HiFi2")
    def project(x, w):        # 矩阵单元
        return x @ w

    @km.handler
    def up(self, x, w1, w3, hidden):
        first = self.rank * self.WIDTH
        for xb, w1b, w3b in zip(km.Stream(...), km.Stream(...), km.Stream(...)):
            self.h += self.project(xb, w1b)
            self.g += self.project(xb, w3b)
        hidden.tiles[0:1, first:first+self.WIDTH].write(gate(self.h, self.g))

    @km.chain
    def forward(self, x, w1, w3, w2, hidden, y):
        self.up(x, w1, w3, hidden, cores=(0, 12))
```

`km.Stream` 变成数据搬运代码与环形缓冲，参数变成命令字，`@km.tile_function` 被 tile 编译器编译成矩阵/向量单元的指令，`@km.chain` 把多个 handler 串成**一条命令**，核内自己从一步走到下一步，没有主机介入。

**关键点：手写 C++ 的性能没有被牺牲。** 实测（32×4096×4096 线性层）：

| 场景 | Python 类 | 手写 C++ |
|---|---|---|
| gate，12 核 | 83.7 µs | 76.2 µs |
| 线性层 32×4096×4096 | 94.2 µs | 92.4 µs |
| 线性层 1024×4096×4096 | 358.6 µs | 382.4 µs（类版更快） |
| 光栅器 fill pass（小场景） | 88.3 µs | 118.9 µs |

</details>

<details open>
<summary><b>5. 实测性能与对比（P150A，1024×1024 整帧）</b></summary>

**神经网络（同卡对比 Kohaku-TT）**

| 程序 | Komorebi | Kohaku-TT | 倍率 |
|---|---|---|---|
| Qwen3-1.7B bf16 decode（单卡） | **128 tokens/s**（T=256），16/16 greedy token 与 torch 一致 | — | — |
| MatMul 128×896×128 | 6.0 µs | 28.7 µs | **4.75×** |
| MatMul 8192³ | 8.61 ms | 11.80 ms | 1.37× |
| SwiGLU 256×256×512 | 42.6 µs | 181.6 µs | **4.26×** |
| Attention 2×8×1024×128 | 149.9 µs | 261.8 µs | 1.75× |
| Attention 1×8×1024×64 causal | 58.1 µs | 53.7 µs | 0.92×（落后） |

decode 时每层 100.7 MB 权重每个 token 读一次，128.2 tok/s 对应 361 GB/s = **DRAM 上限的 73%**，说明已接近访存带宽上限。

**对比 V100（CUDA 参考实现）—— 图形是明显短板**

| 场景 | Komorebi | V100 | 相当于 V100 的 |
|---|---|---|---|
| 光栅器 10⁶ 三角形（settled） | 6.34 ms | 4.42 ms | **0.70×** |
| 光栅器 Bistro（settled） | 6.50 ms | 5.99 ms | 0.92× |
| 光追 Sponza close | 359.9 ms | 102.0 ms | **0.28×** |
| 光追 Bistro close | 597.0 ms | 211.4 ms | 0.35× |

值得注意的是光栅器的 **FILL 阶段反而超过 V100**（10⁶：2.1 vs 3.3 ms；Bistro：2.1 vs 5.6 ms），落后在于中间的排序/合并（X280 线程约 0.8 ms）与阶段交接。

**双卡（4 条以太链路）**

| 项目 | 结果 |
|---|---|
| 线性层 32×5120×17408（权重按 N 切分，卡内零跨界） | 223.1 µs vs 单卡 409.4 µs → **0.54×** |
| MatMul 8192³ / 16384³（权重两卡各一份） | **1.90× / 1.95×** |
| kernel 跨链路 put pages | 72.5 GB/s 单向 |
| 跨链路单条 message | 4.7 µs |
| all-gather / all-reduce 256 pages | 21.3 µs / 180.0 µs |

</details>

<details open>
<summary><b>6. 工程严谨度：这是我最欣赏的部分</b></summary>

这个项目在**文档与可复现性**上的水准远超一般“个人硬件玩具”：

- **52 课教程**，分 6 部分，每课只教一件事，只用前面解释过的词；**每个程序下面都贴着它在真卡上的实际输出**。
- **26–31 个 example**，每个都能独立运行、对 numpy 校验、打一行 `ok` 的 JSON。
- **独立的 `reference/` 目录**：CPU / C++ / CUDA 三份参考实现，用来验证卡上结果。光栅器与 numpy **逐位一致**；光追几千到几十万像素里只有 0–244 个像素不同，原因解释为 float32 同距离的三角形 tie-break。
- **`experiments/` 目录**记录设计取舍背后的实测。例如记录了一个真实硬件 bug：NoC 两核 L1 之间写数据，**源与目的地址低 4 位不一致时，4 字节写会静默写错内容**（写入的字节来自目标偏移在源 16 字节行内的位置），且 non-posted write 照常返回确认。框架因此把所有小写统一走 `km::small_write`，两端用 slot 号而非地址。
- 每条测量都标了**日期、AICLK、功耗、是首次帧还是稳定帧**，并诚实标注哪里受功耗墙限制、哪一行重测过。

</details>

<details open>
<summary><b>7. 现状、限制与 TODO</b></summary>

**成熟度**：0.2.0 已上 PyPI（`pip install "komorebi-tt[runtime]"` + `kmr setup` + `kmr doctor`），wheel 里内置打过补丁的 TT-Metal v0.81.1，不需要 `ttnn` 或 `torch`。作者自述为 **early development software**。

**支持环境很窄**：
- 只能 **Blackhole P150A**（1 张或 2 张用链路互联），**slow dispatch**
- Linux x86-64、glibc ≥ 2.38、**Python 3.13**（仅此一个版本）
- 单卡网格 ≤ 128 核、最多 2 个 multicast panel；双卡 236 ranks

**会付出代价的地方**：
- 一核 L1 要同时装 kernel、buffer、overlay slot，装不下会在 load 时被拒绝并给出预算表
- 部分失败**必须整卡 reset**：核卡在计算单元里、packer 越界写、X280 线程无界循环且不轮询、dispatcher 首核停摆、进程被 SIGKILL
- tt-metal 的 watcher 无法在 X280 runtime 打开时运行，所以作者把 runtime 设计成**不依赖 watcher 也能 Debug**：每个 wait 带超时、每核一个 “gave up” 字、`where` 码标记停在哪、逐命令逐核的 trace 时间戳

**TODO（作者自己列的）**：超过两张卡、messages 走全部链路、跨 island 的 bank 地址命名 tensor、卡上 Debug（寄存器/缓冲/程序变量）、加载 TT-NN 的 kernel、脱离 tt-metal 启动、支持 **Wormhole**、无 tt-x280-dispatch 目标的 clone 构建。

</details>

---

## 我的评价

**定位判断**：这不是一个想替代 TT-NN 的“推理框架”，而是一个**硬件能力探索平台与教学系统**。它的价值在于三件事：

1. **把 Blackhole 的控制面（X280）从“驱动内部件”提升为“可编程的决策层”**。让 C 线程在卡上做前缀和、代价切分、控制流，主机只在开始和结束出现——这是 TT-Metal 生态里很少有人正面处理的空白。光栅器每帧 0.82 ms 的 sort/merge 就是这个思想的直接产出。
2. **Overlay 机制把“代码放置”变成与数据放置同级的优化变量**。0.07 µs 命中 / 0.88 µs 加载的成本，让“多 program 共享一次 run、运行中换程序”在微秒级的 layer 粒度上真的可行。
3. **Python-as-kernel-language 的实验结果异常亮眼**——几乎零性能损失，个别场景还更快。如果这条线走通，会显著降低这台机器的入门门槛。

**风险与保留**：

- **硬件绑定极窄**，且绑定的是一个相对小众、供应受限的加速卡型号；一张 P150A 的门槛本身就筛掉了绝大多数人。Wormhole 还在 TODO 里。
- **性能对标要看清对象**：神经网络上的 4× 优势是对 **Kohaku-TT**（同作者自己的另一个项目）而非对 TT-NN，README teaser 里写的 “against TT-NN” 与正文表格中的 “Kohaku-TT” 口径不完全一致，读的时候要分辨。图形上对 V100 是**全面落后**（0.06–0.92×），作者也主动写明了 “far below half of a V100's speed today”。
- **单人项目的可持续性**：文档规模（52 课教程 + 26 个 example + 独立 reference 实现 + experiments）远超个人项目的常见投入，说明作者极其认真；但 bus factor 仍是 1，且 “early development” 意味着 API 与硬件行为都还可能变。

**适合谁**：
- 手上有 Blackhole 卡、想真正写裸 kernel 而不满足于 TT-NN 算子组合的研究者
- 对“多核网格 / 类 CGRA 架构”编程模型感兴趣、想读一份写得极好的真实案例的架构学习者（即使不跑代码，52 课教程 + concepts 页本身就是极佳读物）
- 用硬件做教学或体系结构实验的人

**不适合谁**：想“开箱即用地跑一个模型”的人——那应该用 TT-NN 或 vLLM 的 Tenstorrent 后端。

---

**建议的阅读路径**（如果你只是想理解它的思想而不打算跑）：
1. `docs/concepts/runtime.md` — 命令/group/断点/完成语义的全部精华，一页讲透
2. `docs/threads.md` — X280 线程与 region 交接模型，含“数据放哪比放多快更重要”这类实测结论
3. `docs/measured.md` — 全部性能表与归因
4. 教程第 1、24–34、43–52 课 — 从单核到双卡的完整弧线

**仓库**：https://github.com/KohakuBlueleaf/Komorebi
**文档**：https://kohakublueleaf.github.io/Komorebi/
**安装**：`pip install "komorebi-tt[runtime]"` → `kmr setup` → `kmr doctor`

---
## 😀 默认助手 (7)

我会先抓取该仓库的信息来分析。

# Komorebi：面向 Tenstorrent Blackhole 的“线程—数据—代码”三选一编程模型

> 仓库：[KohakuBlueleaf/Komorebi](https://github.com/KohakuBlueleaf/Komorebi) · PyPI 包名 `komorebi-tt`（0.2.0）· 命令行 `kmr` · Apache-2.0 · Python ≥3.13
> 状态：**活跃开发中（under active dev）**，主分支已越过 0.2.0，包含大量实验特性；仓库目前约 5 stars、0 fork，属于作者个人研究型项目。

一句概括：**它不是在 Tenstorrent 卡上做“框架封装”的项目，而是一个把“持续性内核（persistent kernel）+ 命令 + 代码放置（overlay）+ 岛间互联”当作一等公民的裸金属编程模型**，用 Python 做主机侧编排（host-first），C++ 写 Tensix 计算/搬运内核，C 写 X280 控制核。

---

## 一、项目定位与设计哲学

<details open>
<summary><b>核心口号与两种线程世界观</b></summary>

README 副标题只有一句：**“Move the data, move the thread, or move the code.”（搬数据，搬线程，或搬代码。）**

它把程序看作“线程”，线程遇到数据只有两条路：

| 路径 | 含义 | 对应机制 |
|---|---|---|
| **数据来找线程** | 处理器从共享内存读，或从别的处理器收 | `km.Stream`、DRAM→L1 搬运、广播/规约端口（ports）、`km::all_gather` |
| **线程去找数据** | 状态随消息迁移到“持有下一份数据”的处理器，且这个目标是**运行时根据数据选出来的** | 动态 handler、消息、`overlay` 按需加载 |

关键抽象还包括：
- **breakpoint**：线程必须与其他核交互的点；两个 breakpoint 之间就蹲在自己的核上跑。
- **command**：一条 64 字节的行 —— handler 编号 + 核组（连续 rank 区间，首核为 **leader**）+ 10 个 32 位参数字。
- **chain / record**：把固定顺序的多次调用写成 DRAM 里的“记录”，一条命令启动整串，核自己走到下一条记录，等的是前驱核的 **mark** 而不是主机往返。
- **overlay**：运行期才装进核 L1 槽位并调用的内核代码 —— **代码放哪儿本身是程序的一部分**。

作者明确表示这个模型**不绑定某一款芯片**，只要求“每个处理器有自己的内存 + 任意两点可达的网络”，所以多卡、乃至别的网格都套用同一套描述（目前实测的只有 Blackhole，以及双卡）。
</details>

---

## 二、技术栈与运行位置

<details open>
<summary><b>硬件、语言、依赖关系</b></summary>

- **目标硬件**：Tenstorrent **Blackhole P150A**（单卡，或两张卡通过 4 条以太网链路组成“岛”）。
  - **Tensix 核**：单芯片约 120 个“小电脑”，每个核有独立 L1、两个数据搬运 CPU（mover A/B）和一个 compute（向量/矩阵单元）。
  - **X280 核**：RISC-V 工作簇（4 个 cluster，默认 1,350 MHz），运行 **纯 C** 写的 dispatcher / 线程库 `kmx`。
- **语言分工**：
  - Python（主机侧）：`Program` / `Session` / `Run`、张量、布局、编译调度、`kmr` CLI。
  - C++（Tensix）：数据搬运 kernel、compute kernel、tile function 编译产物。
  - C（X280）：dispatcher、`kmx` 线程库、图引擎。
  - 另有 CUDA/C++/numpy **参考实现**，用于对拍验证（`reference/`）。
- **依赖极简**：运行时依赖只有 `numpy`；`import komorebi` **不需要** tt-metal 源码树、也不需要 `ttnn` / `torch`（有专门的“包边界”测试强制这一点）。可选的 `[runtime]` extra 会拉取固定版本的 `komorebi-runtime`（预编译 tt-metal）。
- **构建卫生**：ruff + black（88 列）、clang-format 22、自定义 `cxx_format` / `comment_lint` 工具、`mkdocs --strict` 文档构建；文档代码块从 `tutorial/` 真实程序 `--8<--` 包含，**保证文档里的代码与跑过的程序不可能不一致**。
- 项目形态：wheel 中把 C/C++ 头文件、内核源码、CMake 辅助、dispatcher 镜像作为 package-data 分发 —— 典型的“Python 壳 + 原生内核”发行方式。
</details>

---

## 三、代码层面的样子（三层写法）

<details open>
<summary><b>1）Python 类式内核（新，实验性）</b></summary>

在 `main` 上（0.2.0 之后）：把 handler 方法在“构造类时”编译成 C++ 内核，`km.Stream` 变成搬运代码和 buffer，参数变成命令字，算术写成 `tile_function`，由 tile 编译器落到矩阵/向量单元。

```python
import komorebi as km

@km.tile_function
def gate(h, g):
    return km.silu(h) * g          # 向量单元

class SwiGLU(km.Program):
    D, H, WIDTH, CHUNK = km.constant(32), km.constant(96), km.constant(8), km.constant(2)
    h: km.L1[km.fp32, 1, WIDTH, 32, 32]     # 本核负责的列，作为字段驻留 L1
    g: km.L1[km.fp32, 1, WIDTH, 32, 32]
    out: km.L1[km.fp32, 1, WIDTH, 32, 32]

    @km.tile_function(fidelity="HiFi2")
    def project(self, x, w):
        return x @ w                       # 矩阵单元

    @km.handler
    def up(self, x, w1, w3, hidden):
        first = self.rank * self.WIDTH
        for xb, w1b, w3b in zip(
            km.Stream(x.tiles[0:1, 0:self.D], block=self.CHUNK),
            km.Stream(w1.tiles[0:self.D, first:first + self.WIDTH], block=self.W_BLOCK),
            km.Stream(w3.tiles[0:self.D, first:first + self.WIDTH], block=self.W_BLOCK),
        ):
            self.h += self.project(xb, w1b)
            self.g += self.project(xb, w3b)
            hidden.tiles[0:1, first:first + self.WIDTH].write(gate(self.h, self.g))

    @km.chain
    def forward(self, x, w1, w3, w2, hidden, y):
        self.up(x, w1, w3, hidden, cores=(0, 12))
        self.down(hidden, w2, y, cores=(0, 4))
```

这层“Python 声明式”和手写 C++ 内核是**两条并行路径**，9 个 example 都提供 `as_class/` 版本，性能基本持平（详见下文对比表）。
</details>

<details>
<summary><b>2）手写 C++ 内核（成熟路径）</b></summary>

一个程序 = 一个 data-movement kernel + 一个 compute kernel。搬运核通过 `km::Pattern("AAAB")` 把每个 stream 的块按比例分给两个 mover；compute 核按块走 `cb_wait_front` / `tile_regs_*` / `cb_push_back` 的经典 Tensix 流水。

```python
program = km.Program(
    "gate", kernels="kernels/",
    buffers=[km.BufferPair(0, 1, "bfloat16", 2048, pages=32), ...
             km.BufferPair(16, 17, "bfloat16", 2048, pages=32)],
    compile_args={"movement": a.accessor_args()},
    handlers="kernels/gate.h",
)
run = session.load(program)
run.wait(run.submit("gate", (0, 120), words))   # 一次命令下发给 120 核组
```
</details>

<details>
<summary><b>3）X280 上的 C 决策代码</b></summary>

```c
const uint32_t spin_cores = split(cores, spin_units, spin_rate, tiles, scale_rate);
kmx_command(&spin, kProgramSpin, kProgramSpinHandlerSpin, 0, spin_cores);
kmx_command(&scale, kProgramScale, kProgramScaleHandlerScale, spin_cores, cores - spin_cores);
kmx_submit(&spin, &spin_handle);  kmx_submit(&scale, &scale_handle);
kmx_wait(spin_handle, deadline, &spin_event);
```
主机只发**一条**命令，之后每一轮“网格怎么在两个程序之间切”由卡上的线程自己决定。
</details>

---

## 四、运行时机制全景

<details open>
<summary><b>从“一条命令”到“双卡一个 session”</b></summary>

| 机制 | 说明 | 代表 example |
|---|---|---|
| **持久化内核 + 命令邮箱** | 内核常驻核上，每核 64 个 mailbox slot，reader/compute/writer 循环，每个 wait 都有超时 | `01_mapcollect` |
| **核组 + 多命令在飞** | 最多 64 条命令在飞（默认窗口 4），按组完成，可带 result word | `01_mapcollect` |
| **端口/消息** | `emit` / `arrive` / `take`，按 owner 或按树规约，广播沿行/列 | `02_merge_tree`, `03_broadcast` |
| **动态 handler** | 消息经 DRAM 中每核队列转发；dispatcher 判定“安静结束”；消息体最多 4 KiB；X280 核可作为 rank | `05_forward`, `23_message_body` |
| **overlay 代码放置** | 主机编译 → 核 `load` 进 L1 槽位 → `call`；可由 handler 名、消息、leader 广播、pull 答复决定装哪段 | `12_overlays`, `17_leader_overlay`, `18_thread_split`, `20_message_overlays` |
| **chain（记录链）** | 调用只写一次为 DRAM 记录，之后每次 submit 只是一条命令；每个输入等前驱核的 mark | `29_chain` |
| **dispatcher（X280 cluster 0）** | 主机环、slot、deadline、event；执行 uop stream 与 graph | `04_uop_stream`, `06_graph` |
| **图执行** | 命令节点 / CPU 任务节点 / join，图可保留并换绑定重跑 | `06_graph` |
| **岛（islands）** | 两卡为一个 session，rank 平坦连续，岛可为任意形状图；链路核四个原语：`km::write_l1` / `km::add_word` / page 写 / page 读；集合通信 `all_gather` / `all_reduce` / `reduce_to` / `broadcast_from` | `25`–`28`, `32_islands_l1` |
| **恢复** | `run.inspect` 看运行中的核，超时放弃单条命令，主机或 dispatcher 单核复位重载，dispatcher 自监视 | `01_mapcollect/give_up.py` |
| **CPU 侧仿真/CI** | `experiments/checks/runtime_harness` 把设备头文件对着 tt-metal 桩编译，在模拟网格上跑并**强制注入故障路径**（超时、丢命令块、mailbox 竞态） | 手工工具 |
</details>

---

## 五、性能数据（README 与 `docs/measured.md` 节选）

<details open>
<summary><b>真实测量的数字，含对照组</b></summary>

**1. LLM 推理 —— Qwen3-1.7B bf16，单卡，整 token 一条命令走 120 核**

| 缓存长度 T | 每层 µs | tokens/s | 权重+缓存 DRAM 上限占比 |
|---|---:|---:|---:|
| 4096 | 315.2 | 113.3 | 75% |
| 1024 | 287.1 | 124.4 | 74% |
| 256 | 278.6 | **128.2** | 74% |

贪心解码 16/16 与 torch 一致；按 128.2 tok/s 计 = 361 GB/s，为 DRAM 上限的 73%。**这基本是“内存带宽墙”级别的结果**，说明它的优化目标落在搬运与流水线衔接上。

**2. 与同卡的 Kohaku-TT（作者自己的另一套 TT 实现）对比，比值 >1 表示 Komorebi 更快**

| 程序 | 加速比范围 |
|---|---|
| 矩阵乘（7 种形状） | 0.86 – 4.75× |
| SwiGLU（4 种形状） | 2.49 – 4.26× |
| Attention（5 种形状） | 0.92 – 1.75× |

**3. 双卡（4 条以太链路）**

| 项目 | 数字 |
|---|---|
| 线性层 8192³ / 16384³ | 1.90× / 1.95× 单卡性能 |
| 32×5120×17408（decode 形状，权重沿 N 切分） | 409.4 µs → 223.1 µs（**799 GB/s**，跨两卡） |
| 跨链路双向 page put | 72.5 GB/s each way |
| 单条消息跨链路 | 4.7 µs |

**4. 图形学整帧（1024×1024）**

| 程序 | 卡上 | V100 CUDA | 结论 |
|---|---|---|---|
| 光栅化，10⁶ 三角形 | 6.34 ms/帧 | 4.42 ms | 0.64–0.70×，**与 numpy 逐位一致** |
| 光栅化，Bistro 概览 | 6.50 ms/帧 | 5.99 ms | 0.92× |
| 光线追踪，Sponza 特写 | 359.9 ms/帧 | 102.0 ms | 0.28×，比 C++ 96 线程还慢 |

有意思的是：**FILL 阶段已经超过 V100 的对应阶段**（10⁶: 2.1 vs 3.3 ms），拖后腿的是 SETUP 与命令间最慢核的等待 —— 这恰好印证了项目的关注点。

**5. “代码放置”本身的成本（这是项目最有辨识度的实验）**

| 动作 | 时延 |
|---|---|
| 核装载一段 overlay / 已持有 | 0.88 µs / 0.07 µs |
| 整组切换程序（`run.load`，1 核或 120 核） | 2.3 – 2.6 µs |
| 同上，从 X280 线程发起 vs 从主机发起 | 6.2 µs vs 134.9 µs |
| X280 线程动态切分网格（vs 最优固定切分 / vs 主机喂） | 974 µs vs 1,001 vs **7,378 µs** |
| 消息 handler 做成 overlay vs 编译进内核 | 10.76 ms vs 10.83 ms（**几乎无成本**） |

**6. chain 的收益**
- 29_chain：4 次调用，一条链 267 µs vs 四次命令逐个等待 704 µs（**省下的是三次主机往返**）。
- decode：每层 410 µs（一命令一步）→ 315 µs（整链），其中 245 µs 是硬件地板。
- nn 项目：一次调用 140.9 µs（主机 submit+wait）→ 23.0 µs（主机只追加到开放列表）→ 4.4 µs（重放已写列表）。
</details>

---

## 六、值得称道的工程态度

- **对拍文化**：每个程序都有 numpy / C++ / CUDA 参考实现，"exact / bit-exact" 是硬门槛，不一致的像素和 bf16 误差都逐条记录（连“有 1 个像素因为浮点并列而不同”都写出来）。
- **数字必须可复现**：`results/` 被 gitignore，“重要的数字进 README 或 docs 表格，并附复现命令”。
- **诚实的 Limits 与 TODO**：明确列出“会导致整卡重置的四种情况”（核卡在 compute 单元、dispatcher 首核停摆、X280 线程死循环且不轮询、SIGKILL）、明确写“光栅/光追只有 V100 的 26%–92% / 6%–35%”。
- **先实验后测试**：`experiments/` 先行，行为稳定后才补回归；每个新增 wait 必须附带一个能强制它超时的 harness 场景。
- **52 讲教程**：从“在一个核上加两个数”到“两个卡的岛”，MkDocs Material 站点，代码由真实程序注入。对裸金属编程来说这是罕见的高质量教学投入。

---

## 七、局限与风险（重要，决定你是否该用它）

| 维度 | 现状 |
|---|---|
| **硬件绑定** | 只支持 **Blackhole P150A**；Wormhole 在 TODO 里；无卡则基本无法真正运行 |
| **系统依赖** | Linux x86-64 + Python 3.13；从源码构建需 tt-metal 源码树（版本见 `packaging/tt-metal.pin`）、X280 runtime、`clang++-20`、`TT_METAL_HOME` |
| **构建脆弱点** | 作者自认：`kmr build host` / `pymodule` 的编译 flag **借用了 `tt-x280-dispatch` 项目在 tt-metal 里添加的 target**（`ttx_bench`、`_ttx280`），tt-metal 本身没有这些 target |
| **规模限制** | 一条命令 64 字节 / 10 个参数；最多 64 条在飞；每程序 handler 1–239 个；消息 64 字节 + 最多 4 KiB body，且**消息之间无序**；单卡最多 128 核 |
| **功能缺口** | 超过两卡 ❌、跨岛的 chain ❌、X280 作为 rank 跨链路 ❌、动态 run 只支持部分 rank ❌、卡上调试（寄存器/变量）❌、加载 TT-NN 内核 ❌ |
| **成熟度** | 单人研究项目，5 stars；API 仍在快速变动（0.2.0 与 `main` 已不同）；`manifest/` 目录还只是占位 |
| **运维能力** | 只用"light"级恢复；部分故障仍需整卡复位 |

---

## 八、它解决的是谁的问题？

**适合：**
1. 想在 Tenstorrent 上**跑自己的 C/C++ 内核**、需要控制"哪段代码在哪时刻在哪个核上"的研究者；
2. 研究 **持久化内核 + 代码迁移（overlay/thread migration）** 这一流派的体系结构/PL 方向；
3. 需要在 Blackhole 上做**非 GEMM 负载**（光栅化、光追、bucket sort、图算法）的人 —— 这正是它区别于 TT-NN/TT-Forge 的地方；
4. 想学 Tenstorrent 裸机编程的人 —— 52 讲教程质量远超其官方文档的可读性。

**不适合：**
- 只想跑现成模型、不想碰 C++ 的推理部署用户（该用 TT-Forge / tt-transformers）；
- 没有 P150A 卡的团队（CI 只能跑 CPU 侧框架测试）；
- 需要长期稳定 API 与多卡大规模扩展的生产环境。

---

## 九、一句话评价

<details open>
<summary><b>结论</b></summary>

Komorebi 是 KohakuBlueleaf（同样也是 Kohaku-TT / KohakuVault 等项目的作者）在写了两代 TT 算子库之后，转向的**"编程模型层"研究**。它的技术主张很清晰且被数据支撑：**在现代众核 AI 加速器上，主机往返和内核间交接的成本已经超过了很多计算本身**，所以应当把调度下沉到卡内（X280 线程、dispatcher、chain 记录），把代码变成可搬运的数据（overlay），把多卡抽象成岛图。

从数据看，这套主张在 **LLM decode（113–128 tok/s，抵住 DRAM 带宽）、SwiGLU（≈2.5–4× 于自家旧实现）、双卡线性层（0.54× 单卡耗时）** 上站得住；在 **光追** 上则明显暴露了"命令尾部 + 每核负载不均 + 最慢核等待"的软肋 —— 而作者自己把这份落后原样列在首页表格里。这种"把不利数字也摆在最显眼处"的做法，加上逐位对拍、可复现命令链、以及 52 讲教程，让我认为它作为**研究型参考实现与教学材料**的价值，远高于它作为**生产框架**的价值。

</details>
