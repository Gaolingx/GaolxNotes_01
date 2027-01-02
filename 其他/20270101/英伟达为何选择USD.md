# 英伟达为何选择USD

## 🧑‍💻 User

为什么nvidia Omniverse选择了usd作为场景交换格式

---
## 😀 默认助手 (7)

## 一句话结论

因为 Omniverse 的定位是连接各种 3D/DCC 工具的**实时协作与场景交换中心**，并非“渲染器”或“单一导出格式”；而 USD 是当时唯一把**“描述、组合、分层、扩展”**做成一等公民、又已经过电影工业大规模验证的开放场景描述格式。NVIDIA 需要的正是“场景描述标准”，并非“文件格式”。

---

## 核心原因（按重要性）

### 1. Omniverse 要做“场景总线”，必须“无损聚合”，不能靠“导入导出”

Omniverse 的野心是让 Maya、3ds Max、Blender、Houdini、Revit、Unreal 等工具的人**同时**在同一个场景里干活。传统 FBX 式“导出、导入、再导出”的做法有三个关键问题：丢失信息、产生分叉版本、冲突无法合并。

USD 的分层与**组合弧（composition arcs）**模型可以把“谁改了什么”表达成**独立的层**，并叠加成同一个场景视图（LIVRPS：subLayer / inherits / variant / reference / payload / specialize）；单个文件或导出不算 USD 的核心。这正是实时协作的基础：每位艺术家或工具只写自己的“意见层”，不破坏别人的数据。

### 2. 稀疏编辑与非破坏覆盖，天然适合“Live Sync”与多用户协作

USD 支持**只写被修改的那几个属性**（`over` 覆盖层、稀疏 authoring），不复制整个资产。因此：

- 连接器可以把“本次改动的具体变化”实时同步到 Nucleus，而不是重传整个场景；
- 多个部门可以分别写不同的层（建模、Look-Dev、Layout、灯光各自一层），这恰好对应 Omniverse 的多用户实时会话；
- 修改可回溯、可合并，模拟了“版本控制 + Git 分层”的工作流。

### 3. Hydra：场景描述与渲染解耦，NVIDIA 可以把 RTX 做成“可插拔”渲染代理

USD 自带 **Hydra** 渲染代理框架（scene delegate / render delegate 抽象）。这意味着**同一份 USD 可以被 Storm 实时光栅化，也可以被 RTX 路径追踪渲染，还能被 Arnold、RenderMan、Cycles 等第三方代理渲染**。

对 NVIDIA 来说，价值在于：内容格式不绑定到渲染器，Omniverse 的 RTX 可以作为一个 Hydra render delegate 接入生态，从而让 Omniverse 能**融入**已有的 USD 生态，不必取代它。NVIDIA 还深度参与了 Hydra 的演进（GPU 加速、多代理协作）。

### 4. schema 可扩展：NVIDIA 可以“往上长”，不破坏基线

USD 是**可扩展的 schema 系统**（`UsdGeom`、`UsdShade`、`UsdLux`、`UsdSkel`、`UsdRender`… 加上 applied API schema 和自定义扩展）。这解决了 NVIDIA 的一个核心难题：

- Omniverse 需要的物理、体积、MDL 材质、传感器、语义标签、OmniGraph 等功能，**都可以作为 schema 或 API schema 扩展**；
- 时间推进后，NVIDIA 把一部分通用能力**回馈进 OpenUSD 核心**：物理 schema（`UsdPhysics`）、体积 schema（`UsdVol` / OpenVDB）等，推动核心 USD 获得这些能力，而不只存在于 Omniverse 私有插件；
- 其余厂商（Apple、Autodesk、Adobe 等）也能在之上定义自己的扩展，USD 因此可以共享，不会被一家独占。

这在 Isaac Sim / Drive 上尤其明显：**渲染（RTX）与物理仿真（PhysX）共享同一份 USD 场景描述**，靠的就是 `UsdPhysics` 这类 schema。

### 5. 为“超大规模场景”做的工程化设计

工业数字孪生、工厂、城市、影视大场景要求处理百万到亿级 prim 量级：

- **Payload 懒加载**：巨型场景可以分块按需加载；
- **实例化**：native instancing 与 `PointInstancer`，让重复件只存一份；
- **Crate 二进制格式（`.usdc`）**：面向随机访问、延迟读取与结构共享设计；
- **组合而非展平**：不把整个场景压成一个巨型 mesh 文件。

这些正是 Omniverse 这类“实时 + 协作 + 巨大场景”的产品最看重的。

### 6. 开放、中立、有生态：降低客户“被锁定”的顾虑

USD 由 Pixar 于 2016 年开源（`v0.7.0`，2016-08-01，修改版 Apache 2.0 协议），**不属于 NVIDIA**。这带来两个直接好处：

- 客户相信这不是“NVIDIA 私有格式”，用户已有的 USD 资产可以接入，已有任何 DCC 的支持都能复用；
- NVIDIA 2023 年 8 月与 Pixar、Adobe、Apple、Autodesk 共同发起 **Alliance for OpenUSD（AOUSD）**，2024 年 7 月把项目交给 **Linux Foundation**，进一步把 USD 推向中立标准化——NVIDIA 在其中是**最大贡献者之一**，同时也把话语权锁定在一个“自己深度参与但谁也拿不走”的标准上。

NVIDIA 官方常把 USD 比作**“元宇宙的 HTML”**：HTML 让网页跨浏览器，USD 让 3D 场景跨工具与跨渲染器。

---

<details>
<summary><b>为什么不是 FBX、glTF、Alembic，或者自研一个？（对比表）</b></summary>

| 格式 | 原始定位 | 分层/组合 | 变体 | 材质/外观 | 物理/仿真 | 开放与治理 | 大规模场景组装 |
|---|---|---|---|---|---|---|---|
| **FBX** | 单文件“导出/交换” | 无 | 无 | 基础 | 有限 | Autodesk 私有、闭源 | 弱（整场景一团，易丢信息） |
| **glTF** | **运行时交付**（Web/AR/引擎加载） | 无组合弧，仅子节点层级 | 仅靠扩展（如 `KHR_materials_variants`） | PBR 标准、很强 | 有物理扩展 | Khronos 开放，已 ISO 标准化 | 面向“单个资产”，不适合组装 |
| **Alembic** | 烘焙后的**几何缓存** | 无 | 无 | 很弱（不承载 look-dev） | 无 | 开源（Sony/ILM） | 几何缓存尚可，但不承载场景逻辑 |
| **USD** | **场景描述与组装** | 强（LIVRPS 组合弧） | 原生 `variantSet` | `UsdShade` + MaterialX/MDL | `UsdPhysics` | Pixar 开源 → AOUSD/Linux Foundation | 强（payload / 实例化 / crate） |
| **自研格式** | — | 可以自己设计 | — | — | — | 只有自己用，生态几乎为零，客户反锁定 | 取决于投入 |

关键在于：**glTF 与 USD 是互补的，并非互相替代**——glTF 负责“做好的资产在运行时被加载”，USD 负责“还没做好的场景在工具之间被协作组装、被反复覆盖和变体化”。Omniverse 同时支持两者，但把 USD 放在**项目与协作层**。

</details>

<details>
<summary><b>时间线：NVIDIA 是怎么一步步绑定 USD 的</b></summary>

- **2012 前后**：Pixar 内部开始研发 USD，用于解决电影管线中“场景复杂度 + 部门分层”问题。
- **2016-08**：USD 以 `v0.7.0` 首次开源（PixarAnimationStudios/OpenUSD）。
- **2020–2021**：Omniverse 从公测走向企业版，明确以 USD 为核心场景格式；RTX 作为 Hydra 渲染代理接入。
- **2021-08（USD 21.08）**：NVIDIA 贡献的物理、体积等 schema 进入核心（`UsdPhysics`、`UsdVol`）。
- **2023-08**：Pixar、Adobe、Apple、Autodesk、NVIDIA 共同发起 **AOUSD**。
- **2024-07**：AOUSD 成为 **Linux Foundation** 项目，推动 OpenUSD 的规范化与治理中立化。

</details>

<details>
<summary><b>USD 并不完美：NVIDIA 为此额外补了什么（以及代价）</b></summary>

USD 是**场景描述**，并非**运行时场景图**。所以 NVIDIA 不是“拿来即用”，而是围绕 USD 搭了一整套东西：

- **运行时**：`Fabric`（GPU 加速的运行时数据存储）、RTX 渲染器、PhysX 仿真——USD 进、运行时出，中间做转换与增量同步；
- **协作层**：`Nucleus`（USD 层的版本管理、Live Session、多用户增量同步）；
- **应用层**：`Omniverse Kit` + 各类 Connector，把 DCC 的编辑实时映射成 USD 层的稀疏写入；
- **外观与材质**：MDL（NVIDIA 的着色描述）+ MaterialX（跨厂商材质网络）与 `UsdShade` 对接；
- **业务扩展**：语义标签、传感器、OmniGraph 等 Omniverse 自定义 schema。

代价同样明显：USD 概念多、学习曲线陡（组合弧、schema、layer stack 对新手不友好）；复杂场景下性能和“flatten 与否”的取舍需要工程经验；不同 DCC 对 USD 的支持成熟度参差不齐，需要 NVIDIA 长期投入维护连接器和 OpenUSD 核心（NVIDIA 如今是 OpenUSD 最大的工程贡献方之一）。**“选 USD”本质上是选择“用复杂性换取生态与中立”**。

</details>

---

## 用一段 USD 说明它“为什么适合协作”

```usda
# shot_010.usda —— 场景层只写"意见"，不复制任何资产数据
(
    subLayers = [@./_base_layout.usda@]        # 基础布局作为子层叠加
)
over "World" (
    variants = { string look = "winter" }      # 变体：一键切换外观/配置/LOD
    prepend variantSets = ["look"]
)
{
    def "HeroCar" (
        references = @./assets/hero_car.usda@</World>   # 引用共享资产，不拷贝
    )
    {
        float xformOp:rotateY = 15              # 只覆盖改过的那一个属性（稀疏编辑）
    }

    variantSet "look" = {
        "summer" { over "HeroCar" { rel material:binding = </Looks/Car_Summer> } }
        "winter" { over "HeroCar" { rel material:binding = </Looks/Car_Winter> } }
    }
}
```

**“subLayer 叠加 + reference 复用 + 稀疏 over 覆盖 + variant 切换”**，这四件事正好对应 Omniverse 的四大需求：多人同时编辑、资产复用、增量同步、配置与 LOD 管理。这也是 NVIDIA 选 USD 而不是任何“更简单的格式”的根本原因。
