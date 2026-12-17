# DXIL浮点比较指令fcmp ogt解析

## 🧑‍💻 User

dxil %6045 = fcmp fast ogt float %5956, %6044
是什么指令

---
## 😀 默认助手 (7)

## 一句话结论

这是 **LLVM IR / DXIL 中的浮点比较指令 `fcmp`**，语义是“**有序大于**”（ordered greater than）：当 `%5956` 与 `%6044` 都不是 NaN，且 `%5956 > %6044` 时结果为 `true`，否则为 `false`。

它基本上就是 HLSL 里的 `a > b`（用 `float` 比较，比较结果是一个布尔值）。

---

## 逐段拆解

```llvm
%6045 = fcmp fast ogt float %5956, %6044
 ^       ^    ^    ^    ^     ^        ^
 |       |    |    |    |     |        └─ 右操作数
 |       |    |    |    |     └─ 操作数类型：float（32 位）
 |       |    |    |    └─ 比较谓词：ogt
 |       |    |    └─ 快速数学标记 fast
 |       |    └─ 指令名 float compare
 |       └─ 结果 SSA 值，类型是 i1（布尔）
 └─ SSA 值编号，只是名字，无实际语义
```

| 部分 | 含义 |
|---|---|
| `fcmp` | 浮点比较指令（float compare），结果为 `i1` |
| `fast` | 快速数学标记，等价于同时开 `nnan ninf nsz arcp contract afn reassoc` |
| `ogt` | ordered + greater than：两个操作数都非 NaN 且左 > 右 |
| `%6045` | 布尔结果，后续一般给 `select` 或 `br` 用 |
| `%5956`、`%6044` | 大编号只是内联/展开后 SSA 计数很高，不代表特殊含义 |

---

## `ogt` 到底怎么算

$$ r = (a > b)\ \land\ \neg\mathrm{isnan}(a)\ \land\ \neg\mathrm{isnan}(b) $$

“有序 / 无序”（ordered / unordered）的差别只在 **NaN 输入**时才体现：

| 情况 | `ogt`（有序 >） | `ugt`（无序 >） |
|---|---|---|
| `a > b`，均非 NaN | `true` | `true` |
| `a <= b`，均非 NaN | `false` | `false` |
| 任一为 NaN | **`false`** | **`true`** |

所以在 GPU 硬件里，`ogt` 通常被编译成带 **GT** 谓词的比较（NaN 结果按“假”处理），例如 PTX 的 `setp.gt.f32`、AMD 的 `v_cmp_gt_f32`、NVIDIA 的 `ISETP.GT`。

> 注意：`fast` 里包含了 `nnan`，即“假定不会出现 NaN”。因此优化器可以合法地把 `fcmp fast ogt` 简化成 `fcmp fast ugt` —— 两者在无 NaN 的前提下完全等价。

---

<details>
<summary><b>进阶：在 DXIL 环境下的几个要点（点击展开）</b></summary>

1. **`i1` 是 DXIL 里少数的合法布尔类型**
   DXIL 只允许 `i1` 出现在两类位置：比较/逻辑运算的结果，以及 `select` / `br` / `phi` 的条件。若想把 `%6045` 当数值用（如乘 1.0、存到内存），必须先 `zext i1 to i32`（DXIL 里常见 `%x = zext i1 %6045 to i32`）。

2. **比较操作的精确谓词由 DXC 生成**
   DXC 编译 HLSL 的 `a > b` 时默认发射有序比较；HLSL 里不存在显式的 unordered 写法，除非你自己写 `isnan()` 判断，或使用 `/Gis` 之类的浮点严格模式。

3. **`fast` 标记的来源**
   DXC 默认会按 HLSL 的宽松浮点语义给浮点运算打 `fast` 标记（可通过编译选项关闭严格的 IEEE 行为）。看到 `fadd fast` / `fmul fast` / `fcmp fast` 属于正常现象，不是错误。

4. **典型前后文形态**
   ```llvm
   %6045 = fcmp fast ogt float %5956, %6044
   %6046 = select i1 %6045, float 1.000000e+00, float 0.000000e+00
   ```
   这几乎肯定是源码里的 `step(b, a)`、`(a > b) ? 1 : 0`、或 `if (a > b)` 的分支条件被内联后的结果。如果后面跟着 `br i1 %6045, label %.., label %..`，那就是 `if` 语句。

5. **如何自己查看**
   - `dxc -Fc out.ll shader.hlsl` 输出 DXIL（LLVM IR 文本，可直接读）
   - `dxc -dumpbin out.dxil` 或 `dxil-dis` 反汇编
   - `dxv.exe`（dxil.dll 自带 validator）校验合法性
   - `llvm-dis` 处理 `.bc`（注意 DXIL 是基于 LLVM 3.7 的分支，新版本 `llvm-dis` 可能不兼容）

</details>

---

<details>
<summary><b>补充：常见 fcmp 谓词速查</b></summary>

| 谓词 | 含义 | NaN 时 |
|---|---|---|
| `oeq` | 有序等于 | false |
| `one` | 有序不等于 | false |
| `olt` / `ole` / `ogt` / `oge` | 有序 < / <= / > / >= | false |
| `ord` | 两个都不是 NaN | false |
| `ueq` / `une` | 无序 == / != | true |
| `ult` / `ule` / `ugt` / `uge` | 无序 < / <= / > / >= | true |
| `uno` | 至少一个是 NaN | true |
| `true` / `false` | 恒真 / 恒假 | — |

</details>

如果你把这段指令**前后的几行**（尤其是用到 `%6045` 的地方）贴出来，我可以帮你还原它对应的原始 HLSL 表达式。
