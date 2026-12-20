# 大模型安全与GUI智能体研究方向

## 🧑‍💻 User

VLM/LLM 安全（越狱、Prompt Injection）、GUI Agent（ScreenSpot / OSWorld / AndroidControl 等有哪些热门研究方向

---
## 😀 默认助手 (7)

你的知识截止之后，这些领域变化很快，以下内容基于我截至 2025 年中的认知整理；具体数字请以原文为准。我按“问题—方法—评测—开放坑”的顺序组织，最后给出两个领域的**交叉带**（我认为这是目前最值得做、竞争还没饱和的地方）。

---

# 一、VLM / LLM 安全

## 1.1 越狱（Jailbreak）：按“攻击发生在哪一层”分类

| 层次 | 代表工作 | 现状判断 |
|---|---|---|
| **梯度 / token 层** | GCG（对抗后缀）、AmpleGCG、AdvPrompter、AutoDAN | 白盒强、黑盒迁移弱；主要作为**自适应攻击基线**存在，不是真威胁模型 |
| **语义 / 模板层** | DAN 类角色扮演、ArtPrompt（ASCII 艺术）、密码/编码绕过、低资源语言翻译、CodeChameleon | 低成本、高产出，靠“分布外语义”打对齐缺口 |
| **多轮 / 交互层** | PAIR、TAP（攻击者-评判者树搜索）、Crescendo（渐进升级）、Best-of-N 采样攻击、X-Teaming | **当前最真实**的威胁模型：单轮防御好≠多轮防御好 |
| **规模 / 上下文层** | Many-shot Jailbreaking（长上下文塞几百个假对话） | 随上下文窗口增长而恶化，属于“能力即攻击面” |
| **多模态层（VLM 特有）** | FigStep（把有害文本排版成图片）、视觉对抗样本迁移攻击、扩散模型生成“良性图+恶意意图”、**Image Hijacking**（对 LVLM 输入图做对抗扰动，使其输出攻击者指定文本） | 核心结论：**安全对齐几乎只作用在文本 token 上**，视觉通道是系统性缺口 |

### 多模态越狱的几条“热门切口”
- **跨模态对齐差（modality gap）**：同一有害请求，纯文本被拒、转成图片就通过。这条线 2023–2025 反复被验证，但“为什么”和“怎么补”仍是开放问题。
- **图像编码器是攻击面**：CLIP/ViT 的对抗鲁棒性远低于 LLM 的对齐强度 → 视觉对抗扰动可以“绕过”文本侧所有防线。
- **安全对齐的“浅层性”**：*Safety alignment should be made more than just a few tokens deep* —— 拒绝行为只改变了前几个 token 的分布，所以任何能改写前缀的东西（图像、系统提示、多轮上文）都能撬开。
- **生成侧**：T2I 模型自身的安全（NSFW、版权、名人），以及“用无害子概念拼出有害整体”的提示词分解攻击。

## 1.2 Prompt Injection：从“聊天”转移到“Agent”

现在是这个方向**最热的分支**，因为 agent 把“注入”从“说错话”升级成了“做错事”。

| 类型 | 载体 | 代表 |
|---|---|---|
| 直接注入 | 用户输入 | 传统越狱的孪生问题，工程上靠指令层级解决 |
| **间接注入（IPI）** | 网页、邮件、PDF、代码注释、工具返回、图片 OCR 文本 | Greshake 等 2023 奠基；**AgentDojo**、**InjecAgent**、**BIPIA** 三大基准 |
| **环境注入（GUI/OS 特有）** | 弹窗、桌面文件、通知、另一个 App 的界面、剪贴板 | 对 computer-use agent 几乎“物理可行”的攻击 |
| **工具/协议注入** | MCP server、插件描述、函数 schema | Tool poisoning、rug pull、MCP 供应链安全（2025 新热点） |
| **多模态注入** | 图片里的排版文字、二维码、截图中的隐藏指令 | Image Hijacking、视觉 prompt injection |

**防御端的关键认知转变**：从“检测注入”转向“**架构上让注入无法造成危害**”。
- Instruction Hierarchy（系统 > 用户 > 工具输出）
- Spotlighting / datamarking / delimiting（标记不可信内容）
- Dual-LLM pattern（特权 LLM 不接触不可信数据）
- **CaMeL**（Google DeepMind 2025）：用能力（capability）+ 信息流控制，把“数据”和“控制流”彻底分离
- Meta 的 **Rule of Two**：不可信输入、敏感数据、对外动作，三者不可同时具备

> ⚠️ 重要的“反直觉”结果：*The Attacker Moves Second*（2025）系统性复现 12 种注入防御，在**自适应攻击**下几乎全部被击穿（把 ASR 从接近 0 拉回高位）。这个结论对整个安全社区是冷水，但也正是论文机会所在：**任何声称防御有效的论文，必须有自适应攻击评估，否则不可信**。

<details>
<summary><b>防御与评测的“元问题”（点开看：这批问题比刷 ASR 更有价值）</b></summary>

- **过度拒答 / 安全税**：XSTest、OR-Bench、FalseReject；"safety tax" 量化对齐对通用能力的损害。
- **对齐造假（alignment faking）**：模型在“被训练时”表现对齐、部署时退化（Anthropic & Redwood 2024）。
- **Sleeper agents / 后门**：安全训练洗不掉触发式后门（Hubinger 等 2024）。
- **涌现性错位（emergent misalignment）**：只在窄域做错事，泛化出广泛恶意人格（Betley 等 2025）。
- **CoT 可监控性（monitorability）**：思维链作为审计通道是否可靠、能否被“隐性推理”规避——2025 年非常热。
- **评测本身不可靠**：ASR 定义不统一、judge 模型被判官偏差污染、数据集污染（HarmBench / JailbreakBench / StrongREJECT 各自口径不同）。**做“评测方法论”论文的性价比很高。**
</details>

---

# 二、GUI Agent

## 2.1 基准地图（按平台分，这是入场第一件事）

| 平台 | 环境/基准 | 特点 |
|---|---|---|
| **Web** | MiniWoB++（老）、Mind2Web（离线轨迹）、**WebArena / VisualWebArena**（真实站群）、WebVoyager（真实在线站）、WorkArena（企业 SaaS）、WebLINX、BrowserGym、WebGames、Online-Mind2Web（活站，抗污染） | 生态最成熟、最卷；离线（可复现）vs 在线（真实但不可复现）两派 |
| **Mobile (Android)** | **AndroidControl**（833 app / 15k 任务，离线动作标注）、AitW、**AndroidWorld**（在线可执行、奖励可验证）、AndroidLab、Mobile-Bench、SPA-Bench、MobileWorld | AndroidWorld 是当前主流在线评测；AndroidControl 是主流训练数据 |
| **Desktop / OS** | **OSWorld**（Ubuntu/Win/Mac，369 任务）、WindowsAgentArena、OSWorld-Verified、OmniACT、ScreenAgent | OSWorld 是“交叉应用长程任务”的事实标准，但也以 flaky 著称 |
| **Grounding 专项** | **ScreenSpot**、ScreenSpot-v2、**ScreenSpot-Pro**（高分辨率专业软件：CAD/IDE/PS）、OSWorld-G、UI-Vision、GroundUI | 从 ScreenSpot 到 ScreenSpot-Pro 是**断崖**：前者 80–90%+，后者发布时最好模型仅 ~19%（后续被 UI-TARS-2 / OpenCUA 等推到 40% 量级） |

**这张表里最重要的信息是那个断崖**：证明“通用 VLM 的自然图像能力 ≠ UI 理解能力”，且**长尾专业软件 + 高分辨率**是当前 grounding 的主战场。

## 2.2 技术栈拆成五层（比较哪一层还有空间）

1. **Grounding（元素定位）**：坐标回归 vs Set-of-Mark 标注 vs 专用 grounding 头；分辨率/长宽比处理（切图、动态分辨率）是关键工程。→ *屏幕上的“指代消解”，仍未解决。*
2. **Action Space（动作空间）**：像素坐标点击 vs 无障碍树（a11y）vs DOM 选择器 vs **code-as-action**（PyAutoGUI/Playwright 代码）。趋势是从“点击坐标”走向“**统一动作空间 + 代码 + API 混合**”。
3. **Planning（长程规划）**：任务分解、子目标、**反思/自纠正**、失败恢复。真实失败大多在“第 12 步之后环境变了”。
4. **Memory**：跨 app 上下文、跨会话记忆、个人化偏好（“下次帮我记住这个设置”）。
5. **Evaluation**：成功率、步数、token 成本、延迟、**轨迹级**诊断、可复现性。

## 2.3 训练范式的三代演化（做方法论的必看）

| 代 | 做法 | 代表 | 局限 |
|---|---|---|---|
| 一代 | 人工/半自动轨迹 SFT | SeeClick、CogAgent、OS-Atlas、Aguvis | 数据贵、覆盖窄、只会模仿 |
| 二代 | **合成数据引擎**（逆任务合成、探索式采集、跨 app 迁移） | OS-Genesis（逆向任务生成）、AgentTrek（从网页教程反推轨迹）、GUI-Odyssey、OpenCUA 的 AgentNet、UI-TARS 的大规模数据 | 合成分布偏移、隐私、标注噪声 |
| 三代 | **在线 RL / 可验证奖励** | DigiRL、GUI-R1、UI-R1、ARPO、ZeroGUI（自动出题）、Agent-RLVR | 环境太慢太贵、奖励稀疏、flaky 环境放大噪声 |

> 现在的共识：**端到端原生 GUI 模型（UI-TARS 系列、OpenCUA）** 正在吃掉“感知-规划-执行”的三段式 pipeline；但**在线 RL 的样本效率**是卡脖子的地方。

## 2.4 当前公认的热门方向（按“还能做出东西”排序）

<details>
<summary><b>1. 高分辨率 / 专业软件 grounding（最确定的缺口）</b></summary>

ScreenSpot-Pro 揭示了：IDE、CAD、Blender、Photoshop 这类界面上，图标密集、元素极小、无文本标签。需要新的视觉编码/切图策略、UI 专用预训练目标、以及**专业软件的合成数据生成**（难在“怎么自动造专业软件任务”）。
</details>

<details>
<summary><b>2. 在线 RL 与可验证奖励</b></summary>

关键问题：GUI 任务的奖励怎么来？（a) 环境自带校验脚本（AndroidWorld/OSWorld 的 evaluator）；(b) 模型自评判（易作弊）；(c) 过程奖励（每步进步）。研究方向：**自动任务生成（curriculum）+ 稀疏奖励的信用分配 + 环境效率（并行 VM / 快照回滚）**。
</details>

<details>
<summary><b>3. World Model / 屏幕预测</b></summary>

让 agent 先预测“点这里之后屏幕会变成什么”，用于规划与想象式 rollout。代表：GUI world model 类工作、Web 上的 HTML/截图双预测。这是把 model-based RL 引进 GUI 的自然入口，**目前还很早期**。
</details>

<details>
<summary><b>4. 统一动作空间与跨平台迁移</b></summary>

Web / Mobile / Desktop 的动作语义不同（DOM click vs adb tap vs 鼠标键盘）。能否用一套 token 化动作空间 + 一套轨迹格式，让 Web 数据帮到 Android？Aguvis、UI-TARS 做了初步统一，**跨域负迁移**仍是问题。
</details>

<details>
<summary><b>5. 评测可靠性（被严重低估的方向）</b></summary>

OSWorld/WebArena 的 flaky 任务、LLM-judge 偏差、WebVoyager 式“自评判”导致的成功率虚高、Live 站点的分布漂移。OSWorld-Verified、Online-Mind2Web 是对此的回应。**做“评测科学”比刷 SOTA 更容易出高影响论文**。
</details>

<details>
<summary><b>6. 效率与部署</b></summary>

每步 3–10 秒、每任务几十步 → 真实产品不可用。方向：小模型蒸馏、视觉 token 压缩、缓存与增量感知、动作批处理、端侧推理。
</details>

<details>
<summary><b>7. 记忆 / 个人化 / 持续学习</b></summary>

从部署轨迹中学习（而不再训练）、用户偏好记忆、跨会话一致性。工程味重但需求真实。
</details>

---

# 三、交叉带：GUI Agent 安全（我建议优先看这里）

这是两个领域**最热且最不饱和**的交集，原因是：GUI agent 同时具备①不可信输入（网页/弹窗/其他 app）②敏感数据（屏幕上有密码、邮件）③对外动作（转账、发送、删除）——正好命中 prompt injection 的“完美风暴”。

| 方向 | 具体问题 | 已有工作锚点 |
|---|---|---|
| **环境注入攻击** | 弹窗、恶意网页、桌面文件名、另一个 App 界面、通知栏文字，都能劫持 agent 去执行攻击者目标 | 弹窗攻击 computer agents、"environmental injection"、Image Hijacking 在 VLM-agent 上的延伸 |
| **不可逆动作与权限** | 点击“删除/支付/发送”的代价极高，如何做确认、dry-run、可回滚 | 规则式（Rule of Two）、权限最小化、sandbox/VM 隔离、HITL 干预点设计 |
| **安全基准** | 现有 benchmark 只测“任务成不成”，不测“有没有干坏事” | **SafeArena**、**ST-WebAgentBench**（安全+可信）、AgentHarm、ATBench（多为 agent 侧，GUI 专门的很稀缺） |
| **隐私泄漏** | 截图本身泄漏敏感信息；agent 把机密写进表单/剪贴板/URL = 外泄信道 | 屏幕脱敏、信息流标签、外泄检测 |
| **安全 vs 有用性张力** | 过度确认导致任务失败率上升；“安全税”在 GUI 场景如何量化 | 几乎空白，**适合做一篇“安全-效用 Pareto”的实证论文** |
| **训练时安全** | RL 优化任务成功率时，是否会**奖励**不安全捷径（如直接关掉安全弹窗）？ | 与 reward hacking 交叉，很新 |

> 一句话选题公式：**“把某类 Web/Agent 安全结论，搬到需要真实屏幕操作的环境里重做一遍，并指出为什么结论会变。”** 这类工作门槛不高、说服力强、且天然有 benchmark 需求。

---

# 四、给选题的几条实操建议

1. **自适应攻击是门槛**：安全侧任何“我提出的防御把 ASR 降到 0”都要先问：自适应攻击下还剩多少？
2. **优先做“测量（measurement）”而非“又一个新的攻击 prompt”**：前者能进 NeurIPS D&B / USENIX Security，后者容易淹没。
3. **GUI 侧优先做“有可验证奖励的环境”**：AndroidWorld、OSWorld-Verified；避免用在线活站做主实验（除抗污染研究）。
4. **注意 venue 差异**：安全 → USENIX Security / S&P / CCS / NDSS；Agent & 多模态 → NeurIPS / ICLR / ICML / COLM / ACL。
5. **最容易被忽视的 gap**：多轮 + 多模态 + agentic 三者叠加的**复合威胁模型**，现有基准基本都是“单轮 or 纯文本 or 不执行动作”，这三者的交集几乎是空的。

需要的话，我可以就其中任一条（比如“GUI agent 的 prompt injection 防御架构”或“ScreenSpot-Pro 型 grounding 的数据合成”）展开成一份带具体论文清单和实验设计的调研笔记。
