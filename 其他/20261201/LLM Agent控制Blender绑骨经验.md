# LLM Agent控制Blender绑骨经验

## 🧑‍💻 User

关于llm agent控制blender调整模型绑骨，有什么经验吗，要最近的

---
## 😀 默认助手 (7)

下面这份内容是我刚刚（2026-11 底）抓取并核对过的资料，主要参考 2026 年的开源工具和今年的几篇相关论文，并非泛泛而谈。

## 先给结论

用 LLM Agent 做“调整模型绑骨”这件事，**真正困难的地方在于“可验证性”，并不在于“能力”**：骨架拓扑、权重数值、rest pose 约定这些东西，其实都是**可以用程序判定的状态**。凡是能把“绑骨”变成可校验状态机的 agent，就能跑通；凡是依靠 agent 直接生成 200 行 bpy 代码然后肉眼判断的，基本都会失败。

三个已成为共识的做法（2026 年几个主流项目与论文都指向同一点）：

1. **让 agent 输出参数，而不是代码**：agent 产出骨架 JSON 与绑定参数，执行器负责确定性地执行、校验和回滚。
2. **闭环里必须有“看”和“量”**：多视角、线框、X-ray 截图，加上边拉伸统计、权重归一化等数值检查；缺任何一环，agent 都会自信地交出有问题的骨架。
3. **别让 agent 从零解算权重**：把自动绑骨模型的结果当作初版，agent 只做模板套用、对齐、重命名、retarget、局部修正。

---

## 1. 2026 年的工具面（四种路线，差异很大）

| 项目 | 形态 | 绑骨相关能力 | 适合 |
|---|---|---|---|
| **`mcp-for-blender`**（原 `blender-mcp`，ahujasid） | 插件 socket + 独立 MCP 进程 | 官方说法是“AI 自己写 bpy”，工具只有 9 个：`execute_blender_code`、`look`（多视角、线框、X-ray、动画条）、`get_scene_info`（可带 weights 字段） | 探索、单机快速试 |
| **`dcc-mcp-blender`** | MCP server 常驻 Blender 进程内，200+ typed tools | 有独立的 `blender-rigging` skill：`create_armature`、`create_bone`、`mirror_bones`、`inspect_armature`、`set_pose_bone_transforms`、`bind_mesh_to_armature`、`add_constraint`、`retarget_animation`、`add_shape_key`、`set_driver`，配套 `validate_animation` 和 `validate_export_readiness` | 产线、CI、headless |
| **`@pobruno/blender-agent`** | 216 个 typed tools，`{ok,data,refs,nextSteps}` | 一次复合修改对应一次 undo push，参数先行校验、结果结构化 | 想要“同输入同结果” |
| **Blender Agent**（projects.blender.org 上的自托管 agent） | 浏览器 UI + OpenAI 兼容 API + 自带 MCP | 自己读场景、写 bpy、绑骨动画、渲染自检 | 想本地全托管 |

这几种工具的设计里，有几条**经过实际验证的经验**，直接参考就行：

- `mcp-for-blender` 把“验证”做成了工具，而不只依赖 prompt：`look` 支持 `angles`（自动构图的**多视角图集**）、`wireframe`、`xray`、`frames`（动画条）。绑骨最需要的恰恰是 X-ray 下的骨骼加线框网格，因为权重烂掉在这种视角下最明显。
- `dcc-mcp-blender` 的 `blender-rigging` skill 说明中写明：`set_pose_bone_transforms` 改完会**回读 32 位浮点值做校验**；被驱动通道冲突会**明确失败**；失败会**回滚并报告 `rolled_back`**；`inspect_armature` 的 skin summary 只覆盖 deform 骨骼的顶点组，并且**明确声明“不构成动画质量证明”**。这种“工具自己承认边界”的设计很值得学。
- `@pobruno/blender-agent` 的 README 里有一句话很关键：**“问题不在 AI”**：多数 MCP 只是把 Python 脚本委托给 Blender，每次运行生成的代码都不同、没有成组的 undo、也没有输出 schema，失败了你分不清是模型的问题、脚本的问题还是场景状态的问题。

> 顺便提一句：搜索结果里既有“Blender 官网 `lab/mcp-server` 页面（带安全警告）”的条目，也有 `dcc-mcp` README 声明“不存在 Blender 官方 MCP server（2026-09-23 核验）”。我抓 `blender.org` 那个页面时被 403 拦下，未能核实；使用前请自己打开确认。

---

## 2. 架构：三层分工（详细经验）

**第一层：让 agent 产出“绑骨参数化程序”**

2026-11 的 *3AGameFactory-Motion*（arXiv 2611.30013）对比了三种范式：专用动作生成、视频生成后做运动恢复、**agent 直接驱动**，结论是让人（agent）写**紧凑的参数化骨架 + 动作程序**，再由**确定性执行器**做 rigging、IK 求解、几何修正，并明确指出这能显著提高 **rigging 可靠性**。这是目前最靠谱的做法。

```json
{
  "template": "mixamo",
  "bone_spec": [
    {"name": "Hips",      "parent": null,   "head": [0,0,0.95], "tail": [0,0,1.05], "deform": true},
    {"name": "LeftUpLeg", "parent": "Hips", "head": [0.09,0,0.93], "tail": [0.09,0,0.52], "deform": true}
  ],
  "pre_cleanup": ["merge_by_distance:1e-4", "recalc_normals", "delete_loose"],
  "bind": {"mode": "auto_weights", "max_influences": 4, "normalize": true,
           "fallback": ["voxel_heat", "nearest_bone"]},
  "checks": ["symmetry", "weights", "stretch", "naming", "export_readiness"]
}
```

执行器要做的事固定不变：**校验参数 → 快照 .blend → 执行 → 回读 → 跑 checks → 失败回滚**。agent 只在这套闭环里“改数字”。

**第二层：观测必须结构化，且省 token**

60 根以上骨骼，如果直接把 JSON 全量 dump 给模型，上下文马上就会被撑爆。`dcc-mcp` 的做法值得照搬：`max_bones` 截断、`bone_names` 只取子集、权重抽样前缀 + `scan_complete` 标记、约束摘要做上限。同时只返回**变形骨（`use_deform=True`）**，非 deform 的控制器骨不要放进上下文。

**第三层：验证闭环（下面第 4 节有可直接跑的脚本）**

---

## 3. 绑骨专属的问题清单（这些问题我都见过，agent 基本必踩）

- **Bone Heat Weighting 求解失败**：`ARMATURE_AUTO` 在 AI 生成的网格上极容易报 *“failed to find solution for one or more bones”*。原因通常是存在重复顶点、非流形、自交或内部碎片。跟 agent 的 prompt 里要写死：**先 `merge_by_distance` + `recalc_normals` + `delete_loose`，再自动权重**；失败就降级到 voxel 或 geodesic，最后再降级到最近骨刚性绑定；绝不接受“跳过”。
- **对称性**：`.L` 与 `.R` 必须存在、静止位置 X 镜像、roll 取反。别指望 agent 手工算 roll，用 `mirror_bones` 或 `bpy.ops.armature.calculate_roll`，然后**脚本判定**。
- **命名/朝向约定是 retarget 的硬前提**：Mixamo、UE5 Mannequin、Unity Humanoid、Rigify 各有一套骨骼名和轴约定。agent 应该被强制落进一个 `template` 枚举，而不是自由发挥。2026 年的 *Rigel3D* / *AniGen* 都在做**关节名开放词表映射到 VLM 空间**以便对齐任意 retarget 模板，这一思路对工程实现很有启发：**让模型或一个小的映射表负责“这个关节叫什么”，别让 agent 猜**。
- **权重收尾**：游戏或引擎管线要求 ≤4 影响、归一化到 1、清掉 <0.01 的碎权重。这三条要作为 check 的硬性门槛，而不是“建议”。
- **rest pose 与 apply**：`apply transform`、修改 rest 位置、Armature modifier 与父子关系的顺序，都会静默改变结果。改 rest 之后必须重新检查所有依赖它的 pose、驱动和约束。
- **约束求值 ≠ 局部通道**：`dcc-mcp` 那条踩坑记录说得非常准确：有约束时，**evaluated pose 会偏离你设置的 local channel**；如果某个通道被驱动占用，写入会直接失败。所以验收要看 **evaluated matrix**，不能只看你写进去的 euler。
- **形状键与修改器的求值顺序**：形变键先算，修改器后算；顺序搞反，脸部、表情或肌肉类的绑骨就会莫名崩掉。
- **headless 与 GUI 的语义差异**：CI 里用 `blender -b` 能跑；但 `dcc-mcp` 自己说明“后台测试不能证明 GUI/GPU 可用”。所以产线必须保留一条在 GUI 中运行人工冒烟测试的路径。

---

## 4. 可直接用的绑骨 QA 脚本（给 agent 当工具调用）

把它做成一个 `rig_qa.py` 工具，并把 JSON 报告返回给模型，这比让它自己写检查代码可靠一百倍。

```python
# blender -b model.blend --python rig_qa.py -- --out qa.json
import bpy, json, math, sys
from mathutils import Vector

def armature_of(mesh_obj):
    for m in mesh_obj.modifiers:
        if m.type == 'ARMATURE' and m.object:
            return m.object
    return None

def bone_report(arm):
    return [{
        "name": b.name,
        "parent": b.parent.name if b.parent else None,
        "deform": b.use_deform,
        "head": [round(v, 4) for v in b.head_local],
        "tail": [round(v, 4) for v in b.tail_local],
    } for b in arm.data.bones]

def symmetry_issues(arm, tol=1e-3):
    names = {b.name for b in arm.data.bones}
    bad = []
    for b in arm.data.bones:
        if not b.name.endswith(".L"):
            continue
        r = b.name[:-2] + ".R"
        if r not in names:
            bad.append(f"{b.name} has no {r}")
            continue
        h, hr = b.head_local, arm.data.bones[r].head_local
        if abs(h.x + hr.x) > tol or abs(h.y - hr.y) > tol or abs(h.z - hr.z) > tol:
            bad.append(f"{b.name}/{r} rest position not mirrored")
    return bad

def weight_issues(mesh_obj, arm, max_inf=4):
    deform = {b.name for b in arm.data.bones if b.use_deform}
    gi2name = {g.index: g.name for g in mesh_obj.vertex_groups}
    no_w, over, unnorm = [], [], []
    for v in mesh_obj.data.vertices:
        ws = [(gi2name[g.group], g.weight) for g in v.groups
              if gi2name.get(g.group) in deform and g.weight > 0.0]
        if not ws:
            no_w.append(v.index)
            continue
        if len(ws) > max_inf:
            over.append(v.index)
        s = sum(w for _, w in ws)
        if abs(s - 1.0) > 1e-2:
            unnorm.append(round(s, 3))
    return {"n_unweighted": len(no_w), "sample_unweighted": no_w[:20],
            "n_over_influence": len(over), "sample_over": over[:20],
            "n_unnormalized": len(unnorm), "sample_sums": unnorm[:20]}

def _edge_lengths(me):
    return [(me.vertices[e.vertices[0]].co - me.vertices[e.vertices[1]].co).length
            for e in me.edges]

def stretch_stats(mesh_obj, arm, test_pose, collapse=0.25, tear=3.0):
    """在极端测试姿态下统计边长变化率 —— 权重塌陷/撕裂最便宜的量化指标"""
    rest = _edge_lengths(mesh_obj.data)
    saved = {}
    for name, eul in test_pose.items():
        pb = arm.pose.bones.get(name)
        if not pb:
            continue
        pb.rotation_mode = 'XYZ'
        saved[name] = tuple(pb.rotation_euler)
        pb.rotation_euler = eul
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh_obj.evaluated_get(dg)
    me = ev.to_mesh()
    cur = _edge_lengths(me)
    ev.to_mesh_clear()
    for name, eul in saved.items():          # 恢复
        arm.pose.bones[name].rotation_euler = eul
    bpy.context.view_layer.update()

    ratios = sorted(c / r for c, r in zip(cur, rest) if r > 1e-6)
    n = len(ratios) or 1
    return {"p50": round(ratios[n // 2], 3),
            "p99": round(ratios[int(n * 0.99)], 3),
            "max": round(ratios[-1], 3),
            "collapsed_edges": sum(1 for x in ratios if x < collapse),
            "torn_edges": sum(1 for x in ratios if x > tear)}

def main():
    mesh_obj = next(o for o in bpy.data.objects if o.type == 'MESH')
    arm = armature_of(mesh_obj)
    assert arm, "no armature modifier bound to mesh"
    report = {
        "mesh": mesh_obj.name, "armature": arm.name,
        "bones": bone_report(arm),
        "symmetry_issues": symmetry_issues(arm),
        "weights": weight_issues(mesh_obj, arm),
        "stretch": stretch_stats(mesh_obj, arm, {
            "LeftArm": (0.0, 0.0, -1.4),      # 抬臂 80°
            "LeftUpLeg": (1.2, 0.0, 0.0),     # 抬腿
            "Spine": (0.0, 0.0, 0.9),         # 转体
        }),
    }
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "//qa.json"
    bpy.path.abspath(out)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: report[k] for k in ("symmetry_issues", "weights", "stretch")},
                     ensure_ascii=False))

main()
```

判定门槛建议写死成规则，而不是让模型自由心证：

$$
\text{pass} \iff (\#\text{unweighted}=0)\ \wedge\ (\#\text{over\_influence}=0)\ \wedge\ (\#\text{unnormalized}=0)\ \wedge\ (\text{stretch.p99} < 1.6)\ \wedge\ (\text{collapsed\_edges}=0)
$$

---

## 5. 别让 agent 解权重：用 2026 年的自动绑骨做“先验”

这是我最想强调的一条。权重解算本质是几何优化问题，LLM 在这上面没有任何优势；而 2025–2026 这一波自动绑骨已经相当能打：

| 方法 | 时间 | 一句话 |
|---|---|---|
| **TailorRig**（腾讯，SIGGRAPH Asia 2026） | 2026-11 | 衣服感知：用户给身体模板 + 语义标签，自回归生成辅助骨链；**先关联到运动链再在链内细化权重**，专治权重渗漏（weight bleeding）。带 Human-Mix 38k 数据集 |
| **FlowRig** | 2026-11 | flow matching，一次前向出整段序列骨架，**可控骨骼数**、带不确定性（可用于选候选） |
| **UniMate** | 2026-09 | 给任意骨架 + 文本生成动作，图感知注意力 + 谱 RoPE，零样本跨拓扑 |
| **Rigel3D** / **AniGen** | 2026-05 / 04 | 直接生成“带 rig 的资产”，并把关节嵌入视觉语言空间做开放词表标注 |
| 上一代：UniRig、MagicArticulate、Anymate、Puppeteer、Auto-Connect、HumanRig、Make-It-Animatable | 2024–2025 | 都可以拿来出初版骨架 + 权重 |

工程上的正确姿势：**自动模型出骨架+权重 → 导入 Blender → agent 做模板套用、命名统一、对称修正、局部重刷、IK 与约束搭建、retarget 与导出校验**。agent 负责的是“约定与流程”，不是“数值”。

---

## 6. 2026 年几篇论文里，最值得直接抄进 workflow 的结论

<details>
<summary><b>展开：这些结论基本就是“agent 在 Blender 里为什么会翻车”的实验答案</b></summary>

- **GoldiBench**（2026-11，500 个编辑任务，含 Blender）：agent **“会用工具”接近满分（99–100%，给了参数值时）**，但一旦要它自己判断**“用多少”**，最好的模型也只有 19%（写程序）/33%（走 GUI）通过；**手册几乎没用**；而把 TARGET−START 的**数值差异**给它，通过率翻倍（同样的差异给成图片，对开源模型无效）；只允许四次渲染时**几乎所有 agent 渲一次就停**，强制对比后强模型通过率翻倍。
  → 移植到绑骨：**把“差多少毫米/多少度/哪个顶点没权重”作为数值反馈喂回去，比给图有效；并且强制“每次修改后必须复核”，不要让它一次就收工。**
- **VibePrevisBench**（2026-11，Blender 4D 场景）：三条结论里最扎的一条是：**agent 会检查自己的渲染，但不会据此纠错**；需要针对高难度请求写**显式 check**，并按 brief 逐条验证渲染。
  → 所以 check 必须是外置脚本，而不是 prompt 里的“请仔细检查”。
- **3DCodeEdit**（2026-10，108 个 Blender 程序、2592 个编辑任务）：平均成功率 37%，强模型结构性编辑不到 60%；失败模式从“代码跑不起来”迁移到**“代码跑得通但造出来的形状是错的”（geometric foresight 缺失）**。而**一个独立的 reviewer 模型描述“渲染与需求的差异”带来的提升最大**，超过拉满 reasoning effort、也超过换 agent harness。
  → 双模型分工：actor 改，critic 只描述视觉差异，别让同一个模型自评。
- **MAVE**（2026-11）：agentic modeling + **evidence-based verification**，用程序化检查把不一致反馈回去，用 DeepSeek-1017 每镜头 $0.054、时长降 53%。
  → 便宜且稳的组合是“agent + 程序化 checker”，不是“更强模型”。
- **BlenderFORGE**（NeurIPS 2026）：把“沙箱 + 结构化状态导出 + 闭环 reward”做成训练环境，用 bpy 编辑的四类**状态可验证任务**做 SFT+AgentLoop-RL。
  → 你要长期做这件事，就把每条绑骨操作定义成“状态可验证”的，能积累成你自己的 eval 集。

</details>

---

## 7. 我会怎么从零搭（最小可行路线）

1. **先立约定**：选一个骨架模板（Mixamo 或 UE5 或 Rigify），把命名、层级、roll、轴约定写成一张表；这张表进系统提示，agent 无权发明新骨名。
2. **建 typed 工具**：`inspect_armature` / `build_skeleton(spec_json)` / `bind(mode, params)` / `set_pose_batch` / `qa_report` / `snapshot` / `rollback`。宁可写 8 个笨工具，不要 1 个 `execute_python`。
3. **每次修改强制三段式**：`快照 → 修改 → qa_report + look(angles, xray, wireframe)`。
4. **把 QA 报告当唯一验收依据**（第 4 节脚本），失败就带报告回滚重试，最多 3 次，然后交给人。
5. **在 CI 里跑 headless 回归**：`blender -b` 跑一批资产，记录 unweighted、p99 拉伸、对称性问题；`dcc-mcp` 那种“后台测试不证明 GUI 可用”的话要记住，所以留一条 GUI 冒烟线。
6. **安全**：socket MCP 无认证无加密、`execute_python` 等于在 Blender 里任意执行；用容器或虚拟机、`BLENDER_MCP_SAFE_MODE=1` 或 `DCC_MCP_BLENDER_DISABLE_ARBITRARY_SCRIPT=1`、`.blend` 进版本控制。

---

**一句话总结**：2026 年的经验是，**让 LLM 当“绑骨规格的撰写者 + 差异的描述者”，把执行和判定交给确定性代码**。*3AGameFactory-Motion* 的“参数化程序 + 确定性执行器”和 *GoldiBench* 的“数值差异 > 图片差异”这两条，基本可以作为你搭系统的设计基准。

需要的话，我可以接着把第 4 节的脚本扩成一套完整工具，包括 `build_skeleton` 执行器、roll 与对称自动修正、retarget 到 UE5 骨架以及导出时的 pre-check。你告诉我目标引擎和骨架模板就行。

