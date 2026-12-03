# Lean信任链构建与内核可信性科普

## 🧑‍💻 User

科普一下整个lean的信任链的构建方式

---
## 😀 默认助手 (7)

# Lean 信任链科普：为什么“只有内核可信”

## 一句话总纲

Lean 信任一个很小、很“笨”的程序：**内核 (kernel)**。它只做一件事：给定一个声明（类型 $T$ 和项 $t$），检查 $t : T$ 成立。所有让写代码更舒服的东西，包括语法糖、宏、类型推断、隐式参数、`simp`、`omega`、`grind`、`aesop`、编译器，都被当作**不可信的搜索器**：它们只负责猜测一个证明项，猜错就被内核拒绝。

这就是 **de Bruijn 判据**：证明对象能被一个足够小、可独立实现的程序完整检查。LCF/Isabelle、HOL Light、Coq/Rocq 都走这条路，Lean 是这条路线在类型论上的当代工程化实现。

---

## 一、全景：从 `.lean` 文件到一条定理

```text
你的源码  theorem foo : P := by simp [...]
   │
   │ ①  词法 / 语法分析          → Syntax 树（带 source info）
   │ ②  宏展开 / notation / elab │
   │ ③  elaborator:             │  名字解析、隐式参数、instance 合成、
   │    coercion、方程编译器、tactic 脚本、do 记法、deriving
   ▼
Expr（de Bruijn 索引的核心项，纯 λ 演算 + 常量）
   │
   │ ④  内核检查（TRUSTED）: 类型检查 + 宇宙检查 + 严格正性 + 归纳消除限制
   ▼
Environment 中新增一条 Declaration（thmInfo / defnInfo / axiomInfo / …）
   │ ⑤  序列化为 .olean
   ▼
下游 import / #eval / native_decide（走编译器）
```

关键点：**①–③ 全部是可替换的实现细节**。Lean 4 的 elaborator、tactic 框架、宏系统、甚至 `Lean.Meta` 里的合一算法，都是用 Lean 自己写的普通代码。它们可以随意重写、出 bug，甚至恶意，只要在内核检查关口被拦下，系统就还是可靠的。

一个反直觉的推论：**如果 `simp` 有 bug，你得到的不是错误定理，而是编译报错**。

---

## 二、逐环的信任状态

| 环节 | 在 TCB 内？ | 出错/被攻破的后果 |
|---|---|---|
| 词法/语法分析 | ❌ | 解析失败或报错；能改变**“你在证什么”**（见第四节） |
| 宏、`notation`、`macro_rules` | ❌ | 同上；可把 `theorem` 展开成 `axiom` |
| elaborator（类型推断、实例合成） | ❌ | 报错，或选错 instance（但 proof term 仍会被检查） |
| 方程编译器、`termination_by` | ❌ | 生成的是 `WellFounded.fix` 项，递归的终止性义务必须作为定理被内核接受 |
| tactic（`simp` / `omega` / `grind` / `bv_decide`…） | ❌ | 只操作 metavariable，产物带证明项 |
| **内核（C++ 实现）** | ✅ | **可能接受假定理** |
| 编译器（Lean → C → 可执行文件） | ⚠️ 仅 `native_decide` | 可使 `native_decide` 证明假命题 |
| FFI / `@[extern]` / IO | ⚠️ 仅影响运行时 | 不影响定理，除非与 `native_decide` 组合 |
| `.olean` 文件 | ⚠️ 完整性 | 伪造/篡改的 olean 能注入未检查的声明 |

`bv_decide` 是信任链的漂亮范例：SAT 求解器是极不可信的复杂程序，但它输出 LRAT 证明证书，由 Lean 中**已被内核检查过**的检查器验证。搜索不可信，检查可信。

---

## 三、真正的信任基 (TCB) 清单

<details>
<summary><b>1. 内核实现</b>（约几千行 C++）</summary>

`src/kernel/type_checker.cpp`、`declaration.cpp`、`environment.cpp`。它负责：

- **类型检查**：`⊢ t : T`，含 universe 约束求解与 `defeq` 判定；
- **宇宙一致性**：`Type u : Type (u+1)`，禁止 `Type : Type`（这是防止 Girard 悖论的关键）；
- **归纳类型的严格正性**：拒绝非正归纳（否则能直接构造 `False`）；
- **大消除限制**：不能从 `Prop` 消去到 `Type`（`False`/`Eq`/`Acc`/`Quot` 等例外），这保护了 proof irrelevance 的一致性；
- **`Quot` 是内核原语**（`quotInfo`），`Quot.lift` 的 β 行为由内核特判。

它是内存不安全的 C++，攻击面和 Metamath 那种几十行验证器完全不是一个量级；这是 Lean 信任链上最“实际”的风险点。
</details>

<details>
<summary><b>2. 逻辑地基：三条经典公理</b></summary>

Lean 的底层是 CIC（归纳构造演算）加下列公理：

| 公理 | 作用 |
|---|---|
| `propext` | 命题外延：$(\leftrightarrow) \Rightarrow (=)$ |
| `Classical.choice` | 选择公理（使 `noncomputable` 有意义） |
| `Quot.sound` | 商类型的等价类相等 |

从中导出的：`funext`、`Classical.em`（排中律）、`proof_irrel_heq`（证明无关）、`Classical.byContradiction`。这些都是**定理**，被内核检查过，不是公理。

Lean 没有 UIP/K 公理；proof irrelevance 只对 `Prop` 成立。一致性是相对的（相对 ZFC 加宇宙层级这类更强的集合论），并且 By Gödel, Lean 不能证明自身一致。**信任链的底部永远是一层数学信念**。
</details>

<details>
<summary><b>3. 逃逸口：四个能“合法地”产生未证明声明的地方</b></summary>

1. `sorry` → 展开为 `sorryAx : (α : Sort u) → Bool → α`（带 `synthetic` 标记以区分 `admit`）；
2. `axiom` / `constant` → `axiomInfo`，最常见的“作弊点”；
3. `native_decide` → 引入 `Lean.ofReduceBool` 系列公理（见第五节）；
4. `unsafe` / `partial` / `@[extern]` → 这些**不能**用来证定理（safe 定义不得依赖 unsafe 声明），但配合 `native_decide` 或 `#eval` 就进入运行时信任区。

此外还有一个内部开关 `debug.skipKernelTC`，仅在自举构建时使用；用户代码中一旦出现就是危险信号。
</details>

<details>
<summary><b>4. `.olean` 与构建系统</b></summary>

内核检查发生在**编译期一次**。之后的定理以“已检查”的二进制形式躺在 `.olean` 里，proof term 在运行时被擦除。所以 `.olean` 的完整性本身是信任链的一环：一个被篡改的 olean 可以携带未经检查的假定理，而下游 import 时不会重检。

这正是 `lean4checker` 存在的理由：它重放内核，把 olean 里每条声明再过一遍。
</details>

---

## 四、为什么“不可信”其实是安全的——以及它真正的危险在哪

内核保证的只是这一句话：

$$\text{term } t \text{ 的类型确实是 } T$$

它**不保证** $T$ 是你想表达的那个命题。所以不可信代码对你有两种可能的破坏方式：

| 方式 | 是否被内核挡住 |
|---|---|
| 伪造一个假的证明项 | ✅ 挡住（类型检查失败） |
| 悄悄改掉你的定理**陈述** | ❌ 不挡 |
| 在背后 `addDecl` 一条 `axiom` | ❌ 不挡（但 `#print axioms` 会暴露） |
| 用错误具误导性的 `notation` / `open` 遮蔽名字 | ❌ 不挡 |

极端例子：一个恶意（或只是有 bug）的 `macro`，可以把 `theorem` 关键字展开成 `axiom`——它完全合法地通过内核，因为内核本来就应该接受 axiom。用户唯一的防线是审计。

这引出科普里最容易被忽略的一点：**形式化的风险大头是“陈述忠实性” (statement faithfulness)，不是证明正确性**。信任链保护后者，前者靠人读代码、靠 code review、靠 `#print` 展开对比。

---

## 五、`native_decide`：唯一会把编译器拉进 TCB 的日常操作

`decide` 是干净的：它用 `of_decide_eq_true : (decide p = true) → p`，内核必须真的把 `decide p` 归约到 `true`——慢，但完全可信。

`native_decide` 为了效率，把 `decide p` 交给**编译后的机器码**求值，然后靠一条公理把“编译器算出来是 true”升格为“内核意义上的 `decide p = true`”。于是：

$$\text{信任 } \texttt{native\_decide} \;\Longrightarrow\; \text{信任整个 Lean→C→机器码 链路}$$

具体后果：

- `#print axioms` 里会出现 `Lean.ofReduceBool`，这就是“我信任了编译器”的收据；
- 如果某个 `Decidable` 实例带 `@[implemented_by]`，其**编译版行为**与内核归约版**不一致**，`native_decide` 可以证明假命题；
- `String`、`UInt`、FFI、以及编译器本身的 bug 都会成为潜在的不一致性来源。

实践共识：`native_decide` 适合大数值计算类引理（如 `Nat.fib 1000 < ...`），不适合承载核心定理；mathlib 对它的使用是逐个 review 的。

---

## 六、怎么自己审计

```lean
import Mathlib

theorem myThm : ... := by ...

-- 最核心的一条命令：列出该定理传递依赖的所有公理
#print axioms myThm
-- 理想输出：[]（纯定义）或 [propext, Classical.choice, Quot.sound]
-- 危险输出：出现 sorryAx / Lean.ofReduceBool / 你自己的 axiom

-- 看内核里真正存着什么（关掉所有美化）
set_option pp.all true in
#print myThm

-- 检查一个常量是否真的由内核接受过（会重新走 kernel）
#check myThm
```

实现细节：`#print axioms` 走 `Lean.collectAxioms`，递归遍历声明的**类型和值**，把遇到的 `axiomInfo` 全部收集起来（`defnInfo`、`thmInfo`、`opaqueInfo` 继续深入，inductive 递归到构造子）。所以它给出的是准确的传递闭包，无法被“间接依赖”绕过。

CI 级的做法：把 `#print axioms` 纳入自动化检查；`grep` 掉 `sorry` / `native_decide` / `axiom`；固定 `lean-toolchain` 和 `lake-manifest.json`。

---

## 七、外部二次验证：不信任 Lean 自己

<details>
<summary><b>lean4checker 与 lean4lean</b></summary>

- **`lean4checker`**（Lean FRO）：读入 olean，对其中的每条声明重放内核类型检查。防的是“elaborator 绕过检查”“olean 被篡改”“构建产物不可信”。它仍使用同一个 C++ 内核，所以防不了内核自身的实现 bug。
- **`lean4lean`**（Mario Carneiro）：用 Lean 重写一遍 Lean 4 内核，独立实现对 mathlib 的完整检查。它提供的是“第二套实现也接受”的证据，是朝“内核正确性被形式证明”走的一步。
- Lean 3 时代的对应物是 `trepplein` 和 `nanoda`；Rocq 有 `coqchk`，Isabelle 有 LCF 小内核传统。行业共识：**内核小到可以被重写两遍并互相对照**，才算可信。

</details>

---

## 八、一页速查：降低信任成本的做法

1. 定理的 `#print axioms` 应只含 `propext` / `Classical.choice` / `Quot.sound`（或为空）；
2. 不用 `axiom`、不用 `sorry`、慎用 `native_decide`；
3. 警惕 `@[implemented_by]`、`@[extern]`、`unsafe`、`partial` 出现在被 `native_decide` 触及的类型里；
4. 用 `set_option pp.all true` 和 `#print` 检查别人给的“显然”的定理陈述；
5. 对高价值结果跑一次 `lean4checker`；
6. 记住内核只保证 $\text{term} : T$，不保证 $T$ 是你心里的那句话——**陈述的忠实性永远要人来担保**。

---

一句话收尾：Lean 的信任链之所以成立，不是因为它的 elaborator 或 tactic 特别可靠，而是因为**它的设计允许这些部分不可靠**。整个系统的正确性被压缩到一个能被人类读完、能被第二套实现重写、能被外部工具复检的小内核上。这是 de Bruijn 判据七十年来最朴素也最顽强的工程胜利。
