# Shader变体组合爆炸与裁剪

## 🧑‍💻 User

关于shader变体 
相当于2个开关就能编译4种变体（tf ft tt ff）
3个那就（ttt fff ttf tff ftt fft...
如果是enum那就更离谱了
排列组合爆炸

---
## 😀 默认助手 (7)

你的直觉是对的，但有一个小修正值得先说明：**enum 本身其实比布尔“便宜”**。

## 1. 真实公式

变体数等于所有维度取值数的乘积，而不是简单的 $2^n$：

$$N = \prod_{i=1}^{k} v_i$$

其中每个 `multi_compile` / `shader_feature` 声明贡献一个 $v_i$：

| 声明写法 | $v_i$ |
|---|---|
| `#pragma multi_compile _ FOO` | 2 |
| `#pragma multi_compile _ A B C` | 4（不是 3，因为 `_` 也是值） |
| `#pragma multi_compile A B C`（enum 写法） | 3 |
| `#pragma multi_compile_instancing` | 2 |
| `#pragma multi_compile_fog` | 3~4 |

所以 3 个互斥状态用 enum 写是 3 个变体，用 2 个布尔写是 4 个；**enum 反而省**。真正导致组合数量急剧增长的是**维度数相乘**，而不是单维度的取值多少。10 个布尔值是 $2^{10}=1024$，10 个三值 enum 是 $3^{10}=59049$。

## 2. 绝对数量带来的直观感受

| 布尔维度数 | 变体数 | 粗略感受 |
|---|---|---|
| 4 | 16 | 无感 |
| 8 | 256 | 单 shader 编译要几十秒 |
| 12 | 4,096 | CI 开始超时 |
| 16 | 65,536 | 包体和 PSO 都过不去 |
| 20 | 1,048,576 | 项目级事故 |

再加上 `multi_compile_fog`、`instancing`、阴影级联数、URP 的 `_MAIN_LIGHT_SHADOWS` 这类“看起来免费”的模块，uber shader 到 $10^4\sim10^5$ 级别非常容易。

## 3. 比数量更关键的成本

- **编译时间**是超线性的，本地改一行 shader 要等半小时
- **PSO 数量**会直接导致运行时卡顿，这也是 Vulkan/DX12 最关键的代价
- **包体与内存**（变体打到包里、常驻内存）
- **keyword 上限**：历史上全局 keyword 上限 256、per-shader local 上限 64（近版本已大幅放宽，具体查你用的版本文档），但更关键是 global keyword 是**全局污染**的，`SetGlobalKeyword` 会影响所有材质

## 4. 裁剪：真正有效的关键手段

<details>
<summary><b>展开：四类裁剪手段</b></summary>

**① 规则裁剪（收益最大）**
绝大多数组合**根本非法**：阴影关了就不可能有软阴影质量、URP 下不可能有 HDRP 的 feature。在 Unity 里用 `IPreprocessShaders` 写出规则，一次性砍掉 50–90% 是常态。UE 对应的是 `ShouldCompilePermutation`。这一步不做，后面全白搭。

**② `shader_feature` 而非 `multi_compile`**
只编译“构建时有材质真正用到”的组合。**陷阱**：运行时 `EnableKeyword` 一个没人用过的 keyword，会拿到缺失变体（粉色或静默回退）。所以“运行时会动态切换的”必须 `multi_compile`，其余才 `shader_feature`。

**③ 把 static branch 换成 uniform branch**
低频、整 draw call 一致的开关，用 uniform 变量 + `if` 反而更好：uniform branch 在整个 wave 走同一条路，几乎零成本，而且只占 1 个变体。反过来，per-pixel 或 per-vertex 变化的才值得 static 化。很多人把这条搞反了。

**④ 降维：把维度压到数据里**
用 texture、vertex attribute、constant buffer 传递“模式”信息，把编译期常量变成运行期参数。或者干脆拆成独立 shader/pass，让“少 shader 多变体”变成“多 shader 少变体”。

</details>

## 5. 架构层面的取舍

这里没有免费的方案，只有选择把成本放在哪里：

- **Uber shader**：材质管理简单，但变体数量爆炸 + 编译期极慢
- **多 shader**：变体可控，但要维护大量重复代码和 include 关系

实践上偏向后者，配合 shader library + `#include` 复用；再叠加 `shader_feature`，把变体管理变成资源管理问题。

## 6. 必须有的监控

CI 里跑三个数字并设置告警：**单 shader 变体数**、**全项目变体总数**、**PSO 数量**。再加一条“变体数增量”的 review 检查，因为变体数量增长永远由大量单点小改动逐渐积累而来。每个 PR 加一个 `multi_compile` 看起来无害，一年后就是 $2^{15}$。

---

一句话总结：**爆炸的根源是维度相乘，治理手段是按规则裁剪、正交化维度、并在该用分支时改用分支**。你观察到的现象是对的，只是 enum 恰好是这三个方向里最省钱的那个写法。
