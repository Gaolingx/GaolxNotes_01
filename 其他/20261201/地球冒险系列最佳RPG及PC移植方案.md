# 地球冒险系列最佳RPG及PC移植方案

## 🧑‍💻 User

为什么说地球冒险系列是最佳rpg，以及有没有在pc移植/简化老式反人类操作的port

---
## 😀 默认助手 (7)

下面分两部分回答：**“为什么被叫作最佳 RPG”其实是一个有具体理由、也有明确反方的说法**；**“PC 上怎么玩得舒服”则有一个相当新的答案（2026 年的原生移植社区）**。

---

# 一、“最佳 RPG”这个说法从哪来

先声明：这不是可量化的事实，而是玩家社群几十年沉淀下来的**情感判断**。它的论证其实很强，但主要强在“作者性”而非“系统深度”。

## 1. 它把 RPG 从剑与魔法搬到了现代日常

糸井重里（广告文案出身、作家）做的最根本的一件事：把舞台换成美国郊区/日本小镇，把武器换成棒球棒、溜溜球、平底锅，把敌人换成流浪狗、消防栓、出租车、邪教信徒、自己的内心。RPG 的“史诗感”不再来自龙王与公主，而来自**把平凡生活抬高到神话的高度**。

这套语法后来被整代独立 RPG 继承——*Undertale*、*OMORI*、*LISA*、*Jimmy and the Pulsating Mass* 基本都在这条线上。Toby Fox 公开说过 EarthBound 是他做 Undertale 的直接原因之一。

## 2. 它用“系统”而不是“过场动画”讲故事

这是它真正被低估的地方：

- **滚动血条（Rolling HP）**：受伤后 HP 不是立刻扣，而是像老虎机一样往下滚。你可以在归零前抢先治疗——一个纯数值机制，却造出了“命悬一线”的戏剧张力，且完全由玩家操作决定。
- **可见敌人 + 等级碾压秒杀**：地图上敌人可见、可绕开；实力差距过大时接触即秒杀、不进战斗。这是 1994 年的“反刷怪”设计，比大多数现代 RPG 都体贴。
- **电话、ATM、爸爸存档、Escargo Express 快递、照相师**：用“日常系统”承担 UI 功能，同时塑造“这是一个真实世界”的幻觉。
- **Sound Stone 的八段旋律**：把主线收集品做成“音乐记忆”，最后拼成一首曲子。

## 3. 幽默与真诚共存，且不装

无厘头美式冷幽默（“No problem here.”）和突然非常认真的段落并存。Giygas 最终战那段——画面扭曲、对话崩坏、只能靠“祈祷”通关——是游戏史上罕见的、把**媒介本身**用来表达“无法理解的存在”的桥段。Mother 3 的结局同理，是用游戏机制完成的情感重击。

## 4. 三部曲是一个完整的成长寓言

| 作品 | 主题 |
|---|---|
| Mother 1 | 童年、离家、八段旋律 |
| Mother 2 / EarthBound | 少年、友谊、成长 |
| Mother 3 | 家庭、失去、现代化对小镇的侵蚀、和解 |

三作横跨 1989–2006，主题随作者年龄一起推进，这种“作者三部曲”在游戏界几乎独一份。音乐（铃木庆一、田中宏和）也是同代顶级：《Eight Melodies》《Smiles and Tears》《Love Theme》。

<details>
<summary><b>反方意见：为什么“最佳”站不住（建议读，能让你的判断更可信）</b></summary>

- **战斗系统很浅**：没有职业、技能树、build，属性成长近乎线性，平衡性一般，深度远不如同期 DQ/FF 或后来的 SMT。
- **Mother 1 极其反人类**：遇敌率离谱、必须硬刷级、存档点稀疏，现代玩家裸玩体验很差。
- **Mother 3 从未官方出日版以外**，靠民间英化才被世界玩到。
- **EarthBound 的“慢”和“没跑步键”**是真实的手感障碍（下面解决）。
- 它的伟大更多是**氛围、文本、作者性**的伟大，而不是“最好玩的 RPG”。

所以更准确的说法是：**它是“最有作者灵魂的 RPG 系列”**，而不是“系统最好的 RPG”。这个定位反而更站得住。
</details>

---

# 二、PC 上怎么玩：官方没有，但 2026 年有原生移植了

先给结论：

| 作品 | 官方 PC 版 | 现状（2026 年底） |
|---|---|---|
| Mother 1 / EarthBound Beginnings | ❌ | 无原生移植，靠模拟器 + Easy 补丁 |
| Mother 2 / EarthBound | ❌ | ✅ 有原生 Windows 移植（社区，需自备 ROM） |
| Mother 3 | ❌ | ✅ 有原生重编译版，Win / Linux / Steam Deck / Android |

**官方途径**只有：Switch Online（SNES 版 EarthBound、NES 版 EarthBound Beginnings）、SNES Classic 迷你主机、Wii U / New 3DS 虚拟主机。Mother 3 至今只有日版（GBA，及日本 Wii U VC）。

## 1. EarthBound（Mother 2）——最推荐的一条路

### `EarthBound Companion`（原生 PC 移植 + 一站式 QoL）

由社区静态重编译引擎（源头是 Herringway 的 `ebsrc` 反编译 → `BrianPugh/earthbound` → 后续 recomp 分支）打包而成：

- **Windows x64 正式版**；Linux / macOS / Android 为社区预览版
- 内置两种模式：**原版 EarthBound** 和 **MaternalBound Redux 原生适配版**
- 720p–4K、16:9 / 21:9 宽屏（真扩视野，不是拉伸）
- MSU-1 高清音乐（164 轨，可从 Internet Archive 下载）
- 键盘/手柄重映射、模拟摇杆移动

**关键：它几乎把你说的“老式反人类操作”逐条修掉了。**

| 原版痛点 | Companion / Redux 的解法 |
|---|---|
| 走路巨慢、没有跑步键 | **Sprint**：关 / 1.5× / 2×（Redux 还带体力与恢复机制） |
| 只能打电话给爸爸存档 | **F6/F7 五个快速存档位** + 自动会话备份 + 崩溃恢复 |
| 14 格共享背包，钥匙占格子 | 钥匙独立存放、Jeff 工具独立菜单 |
| 爸爸随机来电打断你 | 可**关闭** |
| Ness 思乡掉状态 | 可**关闭** |
| 练级/赚钱枯燥 | **EXP 与金钱 1×–16× 独立倍率** |
| 对话打字慢 | 快速对话开关 |
| 操作反直觉（A 说话、没地图键） | **New Controls**：A/L 对话检查、X 开菜单、B 开 HP/PP 窗、**Y 按住跑步**、Start 地图 |
| 4:3 小画面 | 宽屏 + CRT/扫描线/整数缩放等滤镜 |
| 无重玩价值 | **Story Shuffle v4** 随机化（礼物、商店、敌人属性/掉落、野外阵容） |
| 无成就 | RetroAchievements 官方 EarthBound 成就集 |

要求：**自备干净的日版/美版 ROM（美版 `EarthBound (USA).sfc`）**，程序不含任何游戏数据。

⚠️ 注意：项目自称 experimental，作者也承认“完整通关未被认证”，且体量很小（几十 star）。**先备份存档、别拿去打速通。**

### 其他 EarthBound 路线

- **`MaternalBound Redux`（ROM hack）**：如果你只想在模拟器/真机上玩，这是最佳选择。基于 Herringway 的 New Controls 重制，含按键重映射（Y 跑）、海量 bug 修复（Brain Stone、Teleport 死锁、Rock Candy……）、按《Legends of Localization》重写剧本、每个敌人独立地图精灵、M3 风格战斗立绘、防闪光调整。直接打进干净 ROM 即可。
- **`EarthBoundRecomp`**：同一套 `snesrecomp` 框架的静态重编译，目前**只到标题画面/存档选择**（早期 bring-up），暂时不能玩。
- **模拟器基线**：Snes9x / Mesen / Ares + 快进 + 即时存档 + RetroArch 回退。最稳、最不折腾。

## 2. Mother 3——原生重编译版已经能玩了

### `Mother3Recomp`（v1.0.8，基于 `gbarecomp` 框架）

- **Windows x64 / Linux(含 Steam Deck) / Android(ARM64 & x86_64)** 全平台
- 支持**任意刷新率**（144/165/240Hz）平滑运动
- **从其他模拟器导入存档**
- 16:9 宽屏（战场、战斗、过场都扩）
- 游戏内菜单、按键提示随手柄（Xbox/PS/任天堂）自动切换
- **mods 目录直接丢 `.ips` / `.bps` / `.ups` 补丁**并勾选启用
- 内置高质量音频混音

要求：**自备日版 ROM + GBA BIOS**；英文需自行加载 starmen.net 的民间英化补丁（该项目明确支持）。

顺带一提，Mother 3 本身已经是三代里最“现代”的：有跑步键（B）、有节奏战斗连击、存档点合理，所以 QoL 需求远小于前两作。

## 3. Mother 1 / EarthBound Beginnings——最难受的一作

没有原生移植（我查了，目前没有任何可用的 recomp/decomp 移植，只有 `Earthbound-Zero-Decomp` 这种“纯反编译、不含版权物”的研究项目）。现实方案：

1. **模拟器 + Easy 补丁**：社区有降低遇敌率、上调经验/金钱的补丁，这是最省事的解法。
2. **GBA《Mother 1+2》+ 英化补丁**：掌机合集的平衡做过调整，且有完整英化。
3. **Switch Online 官方 NES 版**：自带**回退（rewind）**，能大幅缓解“一步一遇敌”的痛苦。
4. 模拟器金手指直接改遇敌率 / 经验倍率——老实说，对 M1 这是正当防卫。

---

# 三、给你的实操建议

```text
想最省事、最像现代游戏：
  EarthBound Companion（Windows）→ 选 Redux 模式 → 开 Sprint 2× + 快速存档 + EXP 2×
  这是目前"把 1994 年游戏现代化"最彻底的一键方案

想尊重原版、只修操作：
  模拟器 + MaternalBound Redux 补丁（New Controls：Y 跑步、X 菜单）

想玩 Mother 3：
  Mother3Recomp + 日版 ROM + 英化补丁，Steam Deck 上体验极佳

只想稳、不想折腾：
  SNES9x / RetroArch + 快进 + 即时存档，先通一遍再说
```

**三点提醒：**

1. **合法性与风险**：所有原生移植/补丁都要求你自己 dump 的 ROM，属灰色地带；任天堂历史上对这类项目发过 DMCA。别下载“打包好 ROM 的整合 exe”，来源不明的可执行文件有安全风险。
2. **成熟度**：`Companion` 和 `Mother3Recomp` 都是 2026 年才活跃起来的小项目（几十到一百多 star），作者自己都标注“未完成全流程认证”。**勤备份存档。**
3. **顺序建议**：直接从 **EarthBound（Mother 2）** 开始。它是三部曲里唯一“现代玩家不用忍耐就能玩”的一作；M1 更像历史文献，M3 情感最重但需要前作铺垫。

<details>
<summary><b>一句话总结</b></summary>

它被叫作“最佳 RPG”，不是因为系统最好，而是因为它是**唯一一个用整部三部曲、以作家视角写完“童年—少年—成年”的 RPG**；而它那些真正反人类的地方（没跑步、不能随地存档、刷级、随机来电），在 2026 年已经被社区原生移植和 QoL 补丁解决得差不多了——你现在完全可以只保留它的灵魂，扔掉它的年代感。
</details>

> 说明：以上移植/补丁信息来自我实际抓取的各项目 README（`ShadowOne333/MaternalBound-Redux`、`rages4calm/earthbound-companion`、`josiahg2502-glitch/Mother3Recomp`、`nickclyde/EarthBoundRecomp`）与 GitHub 仓库检索结果；我本人没有实际运行这些构建，因此兼容性描述以项目自述为准，请以最新 release 说明为最终依据。
