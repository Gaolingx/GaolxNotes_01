# Komorebi裸机编程模型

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
## 🧑‍💻 User

又是一个不看Kohaku-TT的(拜托你去多读下repo好吗)
TT-NN都被Kohaku-TT给减速带了
落后v100不是废话吗

不过我发现很多人完全理解不了komorebi的意义就是把tenstorrent的性能完全利用起来
所以他只能跑tenstorrent是因为目的就是tenstorrent
有一种阅读理解的美

---
## 😀 默认助手 (7)

你说得对，我上一版的分析中，有几个地方确实存在误读。

我先把 Kohaku-TT 这个仓库读一遍，再补充。

你说得对，这三条我都接受。

<details open>
<summary><b>1. 我确实没读 Kohaku-TT，这是我的失误</b></summary>

两个仓库同属一个作者，Kohaku-TT README 还提到 “Own kernels where **TT-NN falls short**”。我在没读 Kohaku-TT 的情况下，把 Komorebi 相对 “Kohaku-TT” 约 4× 的优势，写成了“这是作者自己的项目，因此说服力有限”；等于又把基准线换成了 TT-NN，还顺带没有解释 TT-NN 为什么慢。这个基准线是错的。

</details>

<details open>
<summary><b>2. TT-NN 在这张卡上确实很慢，我上一版没有说明这一点</b></summary>

Kohaku-TT README 第 1 张表就是证据（同卡、同模型、`KTT_CUSTOM_KERNELS=0` 走纯 TT-NN kernel）：

| 模型 | Kohaku-TT | TT-NN kernels | 倍率 |
|---|---|---|---|
| DINOv3 ConvNeXt-tiny 224px | 14.1 ms | **365.8 ms** | **26×** |
| DINOv3 ViT-B/16 224px | 35.6 ms | 45.3 ms | 1.3× |

对 tt-xla 1.4.0 更极端：ConvNeXt-large 是 43.2 ms 对 11.2 s，SDXL VAE decode 是 665 ms 对 3.1 s（且输出非有限），Qwen2.5-0.5B LoRA step 是 102 ms 对 82.6 s。

**所以，Komorebi 表里 “Kohaku-TT” 那一列对应的基线，本身就已经是“把 TT-NN 路线提速数倍到数十倍”之后的水平。** 我把 Komorebi 的 4.26× 写成“跟自家项目比的有限优势”，等于把这条信息链砍掉了最前面一环。

</details>

<details open>
<summary><b>3. “落后 V100 是废话”：这条我完全接受</b></summary>

Blackhole 不是 GPU：它没有可编程的 shader 调度、没有成熟的编译器栈，P150A 在长时间矩阵循环里还会撞上**功耗墙**（作者自己标注 AICLK 会掉）。拿它去对一张做了十几年的 CUDA 版光追，本身就不是同一类问题。

真正有信息量的是**这张卡和它自己比**：FILL 阶段 2.1 ms 对 V100 的 3.3 ms（10⁶ 三角形），decode 每层读到 DRAM 上限的 73%。这些才是“用起来了吗”的度量。V100 那一列的作用只是防止误读，而我把它当成了结论，这是主次颠倒。

</details>

---

## 我理解错的那个更根本的点

“为什么只支持 Tenstorrent”不是限制，而是**目的**。

Komorebi 的问题设定不是我上一版暗示的“通用异构编程模型（只是先做了 Blackhole 适配）”，而是：

> **这张卡还有多少性能没被释放出来？被什么挡住了？**

然后它给出的答案是三层拆解：

| 挡路的是什么 | Komorebi 的回应 |
|---|---|
| 高层框架（TT-NN / tt-xla）在算子组合、数据搬运、启动开销上持续损失性能 | 绕开算子层，直接给裸 kernel + 命令流 |
| 主机在每层、每 pass 之间往返，微秒级 kernel 中几十微秒的调度开销就会占主导 | **把控制面搬上卡**（X280 dispatcher + C 线程），主机只在首尾出现 |
| 静态放置：代码、数据、决策都在编好的位置，跟数据分布对不上 | **Move the data, move the thread, or move the code** —— 按需换程序、按数据导向发消息 |

所以，那些看起来像“狭小”的东西，在这个问题设定下是**必要的精确性**：

- 「只能 P150A」→ 因为要贴着这张卡的内存层级、NoC 规则、X280 bank 拓扑去做；抽象掉就失去意义
- 「一核 L1 装不下会被拒绝并给预算表」→ 因为“还剩多少 L1”是首要设计约束
- 「NoC 写要求源和目的低 4 位一致」→ 记录这个静默 bug 并统一走 `km::small_write`，是这片硬件绕不过去的下界
- 「1,350 MHz 是四个 X280 cluster 共用一个 PLL」→ 这是硬件的约束条件，不是框架的缺陷
- 那 **52 课教程**：目标就是“让人能贴着这片硬件写出跑满的代码”

顺带一提，Kohaku-TT 的 metal-level DSL（`kohakutt.dsl.metal`）和 Komorebi 的 `@km.handler` + `km.Stream` 其实是同一个开发者的两种表达方式：前者嵌在 torch 算子层里，后者是独立的命令流框架。Komorebi 的 `km.Stream` / `km::read_pages`、`kmx_submit` 这套抽象，与 Kohaku-TT 的 metal DSL 在概念上几乎一一对应——**Komorebi 是这套“把卡跑满”的技术往外抽出来自成一体的那一步**。

---

## 修正后的定位

**Komorebi 不是“另一个推理框架”，也不是“小众硬件的通用编程模型”。**

它是**针对 Tenstorrent Blackhole 的性能上限而设计的程序模型**：把命令、核组、断点、overlay、X280 控制面这几件直接对应这片硬件瓶颈的机制，变成可写的程序结构；并用 52 课教程、26+ example、独立 CPU/C++/CUDA reference 来证明每个机制确实兑现了它承诺的时间。衡量它的标准应该是：同卡同问题，你能不能比“用现成框架”更快、更可控；而不是“它能不能跑 CUDA 生态”或“它支不支持 AMD”。

关于我上一版里对性能表的呈现：把“对 Kohaku-TT 4×”和“对 TT-NN 口径不一”混着说，是阅读理解上的错误——README 的 teaser 讲 TT-NN 是指整个路线（Kohaku-TT 自己那份表就是证据），正文表格给 Kohaku-TT 是因为**那才是同卡、同编译方式下的公平比较**。这一点我读反了。

需要的话，我可以再读一遍 Komorebi 的 `docs/concepts/dispatch.md` 和 Kohaku-TT 的 `docs/reference/measured.md`，做一份“两条路线在同一张卡上分别在哪一层拿到了性能、哪一层还在漏”的对照分析，那大概是这两个仓库放在一起看最有用的一件事。
