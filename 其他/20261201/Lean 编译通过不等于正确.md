# Lean 编译通过不等于正确

## 🧑‍💻 User

如果一个 lean 包编译过了是不是可以宣布基本没问题了，剩下只需要核对 lean 和待证命题一致

---
## 😀 默认助手 (7)

## 简短回答：不能。“编译通过”只是一个必要条件，远不是充分条件。

编译通过只能说明一件事：**在你所引入的公理体系下，文件的每一条声明都能通过 kernel 的类型检查**。它并不能说明：① 你证的东西就是你想要的东西；② 你的证明没有通过 `sorry` 等捷径；③ 你的文件真的被构建进了目标库。

更准确地说，剩下的工作量分布大致是这样：

| 剩余风险 | 占比（经验判断） | 检查成本 |
|---|---|---|
| 待证命题的语义表述是否一致 | 高（大头） | 高，需要逐条对照记法、量词、边界情况 |
| 定义漂移（陈述引用的定义本身是空的或错的） | 高 | 中 |
| `sorry`、`axiom`、`native_decide`、`implemented_by` 等隐含信任假设 | 中 | **低（10 分钟）** |
| 假设过强或循环论证（把结论当作假设） | 中 | 中 |
| 声明根本不在构建图里（Lake 没有编译它） | 中 | **低** |
| `debug.skipKernelTC` 之类关掉检查的选项 | 低但致命 | **低** |

后面三项的检查成本极低、后果极严重，所以“剩下只要核对命题一致”这个判断会让你漏掉最容易发现、也最致命的一类问题。

---

## 一、编译通过到底保证了什么

Lean 的信任链是：

```
你写的 term → elaborator（元程序，不可信）→ kernel（可信，小）→ 检查通过
                                              ↑
                                    公理：propext / Classical.choice / Quot.sound
                                          + 任何你或依赖引入的 axiom
```

elaborator 是复杂的元程序，历史上出过 bug；真正的信任基础是那个很小的 kernel。因此“编译通过”的可信度 **上界是 kernel 加你所依赖的全部公理**，而不是“数学上正确”。

一个关键推论是：**`sorry` 编译得过。** `sorry` 会被 elaborate 成 `sorryAx`，只产生 warning（`declaration uses 'sorry'`），`lake build` 的退出码仍然是 0。在一个几百条声明的大构建里，这条 warning 会被彻底淹没。

---

## 二、编译通过**不**保证的六类问题

### 1. 隐含的信任假设：必须查，且成本极低

```lean
-- 全部编译通过，且都能"证明"任意命题
axiom my_hard_lemma : ∀ n, P n        -- 直接引入公理
theorem foo : P 42 := by
  native_decide                        -- 引入 Lean.ofReduceBool + Lean.trustCompiler
                                       -- 信任编译器和 VM，超出 kernel
@[implemented_by fastVersion]
def slowVersion := ...                 -- 可信实现被替换，只保证 Prop 层面
set_option debug.skipKernelTC true     -- 直接跳过 kernel 检查！
```

排查命令：

```bash
grep -rn -E '\bsorry\b|\badmit\b|native_decide|^\s*axiom\b|implemented_by|@\[extern|skipKernelTC|\bunsafe\b|\bpartial\b' --include=*.lean .
```

以及最有力的一招——直接问 Lean 这条定理依赖了哪些公理：

```lean
import MyLib
#print axioms MyMainTheorem
-- 期望输出恰好是：[propext, Classical.choice, Quot.sound]
-- 若出现 sorryAx / Lean.ofReduceBool / 你自己的 axiom 名 → 有问题
```

> 注意：`decide` 是安全的，因为它构造的证明项会经过 kernel 检查；`native_decide` 则把正确性交给编译器，二者的信任级别不同。

### 2. 声明可能根本没有被编译

Lake 的 `lean_lib` 是按 glob 收集模块的。如果你的文件不在 glob 范围内，或者你只 `lake build` 了别的 target，那么源文件里的证明 **完全没有被检查**，但仓库看起来一切正常。

- 显式构建目标模块：`lake build MyLib.MyMainTheorem`
- 确认产物存在、且比源文件新（防止读取到 stale `.olean`）
- 需要时用 `lake clean` 后重新构建，再跑一次 `#print axioms`

### 3. 空真或假设过强

```lean
theorem foo (h : False) : RiemannHypothesis := h.elim      -- 真，但无用
theorem bar : ∀ x : Fin 0, P x := fun x => x.elim0         -- 真，但没有信息
theorem baz (h : RiemannHypothesis) : RiemannHypothesis := h  -- 循环！
```

检查方法：
- 逐条列出所有假设，问“这些假设是否**同时可满足**”，最好给出一个具体实例见证（non-vacuity witness）；
- **假设中绝不能出现与结论等价或更强的命题**；
- 做“锐度测试”：去掉某个假设后，构造反例（反例可以手工构造，也可以用 brute-force 搜索小参数）。

### 4. 定义漂移：比命题不一致更隐蔽

```lean
def IsPrime (n : ℕ) : Prop := True
theorem my_theorem : ∀ n > 1, IsPrime n := fun _ _ => trivial
```

顶层的命题陈述看起来一字不差，但 `IsPrime` 内部是空的。**所以不仅要核对定理陈述，还要核对陈述里出现的每一个自定义定义，以及这些定义所依赖的定义**（递归地核对下去）。这是最容易出事、也最容易被“只核对命题”这个计划漏掉的一层。

### 5. 记法、实例、隐式参数导致的语义漂移

Lean 的陈述往往“看起来”就是纸上的公式，但展开后并不是：

- 隐式变量被自动绑定（拼写错误变成一个自由的隐式变量，命题被悄悄泛化）；
- 局部 `instance`、`open scoped` 把 `≤`、`+`、`↑` 解析成别的实例或强制转换；
- `ℕ` 上的减法**截断**（`0 - 1 = 0`）、`Int` 除法的取整方向、`Finset.sum` 在空集上的约定；
- 名字解析命中另一个 namespace 里的同名声明。

对策：

```lean
set_option autoImplicit false in
set_option relaxedAutoImplicit false in
set_option pp.all true in
#print MyMainTheorem    -- 或用 #check 看完全展开的显式形式
```

建议在整个项目的 `lakefile` 或每个文件头全局打开 `autoImplicit false`。

### 6. `Prop` 与可执行程序之间的区别

如果你的目标是“验证的算法”，那么一个 `Prop` 值的定理 **不会产生任何可运行代码**（proof irrelevance + 不可计算性）。你需要的是 `def f : ...` 再加一个 `theorem f_correct : ...`，而且 `f` 不能被 `@[implemented_by]` 偷偷换掉。

---

## 三、“核对命题一致”为什么比听起来难得多

这是真正的难点，而且它**无法自动化**。这条检查必须覆盖以下各项，每一项都可能单独使整个结论失效：

1. **量词顺序**：$\forall \varepsilon\, \exists N\, \forall n$ 与 $\exists N\, \forall \varepsilon\, \forall n$ 在天差地别的强度上都是“同一个句子”。
2. **边界条件**：$n = 0$、空集、单点、退化情形。非形式证明里通常隐含 $n \ge 1$，而 Lean 陈述里没有加。
3. **数学对象的选择**：用 `ℝ` 还是 `ℚ`，用 `Nat` 还是 `Int`，用 `Finset` 还是 `Set`（有限性是否被额外假设了？）。
4. **定义的忠实度**：上述定义漂移问题。
5. **假设的锐度**：非形式定理的假设列表是否被悄悄加强了。
6. **结论的强度**：是否证了一个弱化版本（比如只证了 $n$ 为素数的情况）。

实践中可信的做法：

- **独立重写陈述**：让没写过证明的人（或另一个模型），只读论文或原始命题，独立写出 `theorem paper_statement : ...`，然后证 `paper_statement ↔ my_theorem`。两边独立写出来的东西一致，才算对齐。
- **小参数暴力验证**：对 $n \le 10^4$ 用 Python 独立实现一遍，和 Lean 里的定义做数值比对——这能同时抓出“定义漂移”和“命题写错”。
- **陈述评审**（statement review）：把**定理陈述的 diff** 单独送审，而不是把整个证明送审。

---

## 四、一份可以直接执行的清单

```bash
# 1) 隐含信任假设
grep -rn -E '\bsorry\b|\badmit\b|native_decide|^\s*axiom\b|implemented_by|@\[extern|skipKernelTC' --include=*.lean .
```

```lean
-- 2) 公理报告（对每一条主定理都要跑）
#print axioms MyMainTheorem
#print axioms MyMainTheorem2
```

```bash
# 3) 干净重建，确认目标模块真的被构建
lake clean && lake build MyLib.MyMainTheorem
ls -la .lake/build/lib/lean/MyLib/MyMainTheorem.olean
```

```lean
-- 4) 严格模式：禁止隐式变量，展开全部细节
set_option autoImplicit false
set_option relaxedAutoImplicit false
set_option pp.all true in #print MyMainTheorem
```

```lean
-- 5) 非空真见证：给出满足全部假设的具体实例
example : ∃ x, hyp1 x ∧ hyp2 x ∧ ... := ⟨具体值, by decide / norm_num⟩
```

```lean
-- 6) 锐度测试：去掉关键假设应当可反驳
example : ¬ (theorem_without_hyp) := by ...   -- 若证不出来，说明该假设可能多余或陈述过强
```

---

## 五、结论

**可以宣布的**：在 kernel 与 `{propext, Classical.choice, Quot.sound}` 这组公理下，`MyMainTheorem` 这条陈述是真的，并且它出现在某个已成功构建的产物里。

**不能宣布的**：这个陈述就是你想证的那个命题；它不是一个空真的命题；你的依赖里没有人偷偷 `sorry` 过。

<details>
<summary>关于“高价值场景”的额外建议（展开）</summary>

如果这个形式化会被用于评审、发表、或者作为后续工作的基础，下面的做法能把风险再降一个量级：

- **双形式化交叉验证**：用两个独立的陈述与证明路径（不同人、不同工具、甚至 Lean + Coq/Isabelle），只在最后比对结论。
- **公理白名单**：在 CI 中强制 `#print axioms` 的输出 ⊆ `{propext, Classical.choice, Quot.sound}`，一旦违反就 fail。这可以写成一个小脚本，成本很低，收益很高。
- **锁定依赖版本**：`lake-manifest.json` 进版本控制；依赖库的新版本可能引入新的公理使用。
- **区分 `Prop` 与 `Type`**：如果对外宣称“验证过的程序”，必须有 `Type` 层面的 `def`，并证明其与 `Prop` 规格一致。
- **警惕 `relaxedAutoImplicit` 默认开启**：Lean 默认允许大写开头的标识符被自动绑定为隐式变量，这会让拼写错误变成一条更一般的定理——它仍然为真，但不再是你想问的那条。
- **留意 `opaque` 与 `abbrev` 的透明度差异**：`opaque` 定义无法展开，能通过检查，但你也无法核对它的内容是否与你的意图一致。

</details>

一句话总结：**编译通过要当成“起点”，不要当成“终点”；`sorry`、`axiom` 和“是不是真的构建了”这三项检查，十分钟就能完成，绝不应当跳过。**
