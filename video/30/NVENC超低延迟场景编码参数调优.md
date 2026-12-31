# NVENC超低延迟场景编码参数调优

## 🧑‍💻 User

说到nvenc，在ultralowlatency场景下（cloudgame/remotedesktop），既不能使用lookahead提前分配qp，也不能自适应插入i frame（必须客户端请求，实际gop就是ippppp...这种，即inf gop mode），更不能开bframe（需要lookahead多帧），导致很多预测算法要么降级要么notavailable，也就是我们只有当前帧和历史帧的资讯，这种情况怎么去凹编码器参数

---
## 😀 默认助手 (7)

# 结论先行

在 inf-GOP + no-B + no-lookahead 的 IPPP 单链里，NVENC 丢掉的主要是**开环前视能力**，而不是像素信息，因此调参思路要换：**要把前视能力换成闭环控制加同帧预分析**。三条主线：

1. **用“当前帧的低成本预分析”替代未来的帧**：帧像素在编码前完全可见；用 1/4 分辨率的 SAD/直方图/廉价块匹配算出 qpDeltaMap 和 ME hints。
2. **用“上一帧的真实编码代价”替代未来的帧**：`NV_ENC_STAT.frameSatd / frameSize / frameAvgQP` 是预测下一帧复杂度最好的代理量；自研 leaky-bucket 控制器再通过 `nvEncReconfigureEncoder` 逐帧写入参数。
3. **不要在 CBR+小 VBV 上按固定值调参**：场景切换时无前视一定会超码率；应允许透支，然后在后续 k 帧中逐渐补回，这比为了让曲线保持工整而把 QP 限制到 51 要好得多。

下面是逐项拆解。

---

## 一、先明确：无 lookahead 具体丢了哪三样东西

| 前视提供的 | 在你场景下丢失后 | 能用什么替代 |
|---|---|---|
| 场景切换**之前**省码率、**之后**给码率 | 切换帧必定 VBV 溢出或 QP 失控 | **事务式 RC**：切换帧允许透支，后续 8~15 帧通过 qpDeltaMap 正偏移慢慢补回 |
| 帧间传播权重 → **temporal AQ** | `enableTemporalAQ` 基本失效（依赖 lookahead 缓冲） | 自算“与 N-1 的残差能量”映射成全局 QP 偏移（滞后 1 帧，但你本来就有 1 帧 pipeline） |
| 未来帧做**双向预测/更好的 ME** | 无 B 帧，ME 只能靠单向 | **外部 ME hints**（引擎相机 MV / 1/4 分辨率块匹配）+ **加深参考帧历史**（`maxNumRefFrames`） |

关键认知：**你不是“没有未来信息所以无解”，你是“有全部历史和全部当前帧”**。人类编码器（x264）在 ULL 下也是这么活的。

---

## 二、把前视换成“同帧预分析 + 闭环”——这是最大的一块空间

### 2.1 同帧预分析（编码前 0.5~1.5ms，通常能换回可观的 BD-rate）

因为**当前帧 N 在送编码器前是完全可用的**，你可以在 GPU 上跑一个极便宜的 pass：

- **1/8 或 1/16 分辨率 Y 平面**：帧差 MAD、亮度直方图距离 → 判定 *static / cut / fade / high-motion*
- **1/4 分辨率块匹配（±16 或 ±32，菱形搜索）** → 得到粗略 MV 场
- 把上面两个结果合成一张 `int8` 的 **QP delta map**（H.264 是 per-16×16 MB，HEVC 是 per-CTB）

然后走 `NV_ENC_PIC_PARAMS::qpDeltaMap` + `qpDeltaMapSize`（初始化侧要开对应开关，字段名以本地 `nvEncodeAPI.h` 为准）：
- 静态 UI / 文字区域 → 负 delta，稳住不漏字
- 高运动/纹理区 → 正 delta，省码率
- 检测到 cut/fade → 全局负 delta

这是**没有 lookahead 的 temporal AQ + ROI**，也是目前云游戏里最有效的一招。

### 2.2 外部 ME hints

`NV_ENC_INITIALIZE_PARAMS::enableExternalMEHints = 1` + `NV_ENC_PIC_PARAMS::meExternalHints`。
最有价值的来源是**游戏引擎自己的相机运动**：你有 view/proj 矩阵和上一帧的 depth，能算出每块的屏幕空间位移。这对“镜头平移/旋转”这类云游戏最常见的运动模式几乎是完美预测，编码器 ME 直接从这个起点开始，省下的比特非常实在。拿不到引擎数据就退而用 2.1 的廉价块匹配场。

> 副作用：hints 错了会拖累。实践上做混合，只对低置信度块留空，让编码器自己搜。

### 2.3 闭环 RC（真正的“前视替代”）

把码率控制从编码器手里**部分**接管：

```
每帧读回:  NV_ENC_STAT { frameSatd, frameSize, frameAvgQP }
        +  transport 反馈 { 排队时延, 丢包, 估计带宽 }
        ↓
      自研 leaky bucket / PI 控制器
        ↓
  nvEncReconfigureEncoder(rcParams.averageBitRate / maxBitRate / minQP / maxQP / aqStrength)
  + 全局 qpDeltaMap 偏移
```

`NV_ENC_RECONFIGURE_PARAMS` 改 RC 参数**不会强制 IDR**（分辨率/profile 不变时），可以逐帧调用。这把“未知的未来内容”问题，换成了“已知的过去代价 + 实时的网络状况”，在 ULL 下其实比内容前视更值钱。

**极端做法**：直接 `NV_ENC_PARAMS_RC_CONSTQP`，QP 完全由你自己算。好处是没有 VBV 意外、没有 RC 振荡、跟网络节奏完全同步；坏处是你得自己写一个像样的控制器。云游戏里不少团队最终都收敛到这个方案。

---

## 三、参数面：哪些还能用、哪些是噪声

<details>
<summary><b>完整参数清单（点开）</b></summary>

### 一定开
| 参数 | 值 | 理由 |
|---|---|---|
| `tuningInfo` | `NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY` | 关 B、关 lookahead、短 RC 时间常数 |
| `frameIntervalP` | `1` | IPPP 单链 |
| `gopLength` | `NVENC_INFINITE_GOPLENGTH` | inf GOP，别用 0 |
| `idrPeriod` | `0xFFFFFFFF` | 与 gop 解耦 |
| `disableIadapt` | `1` | **禁止内部自插 I**，只在客户端请求时用 `NV_ENC_PIC_FLAG_FORCEIDR` |
| `zeroReorderDelay` | `1` | 无重排 |
| `enableEncodeAsync` | `1` | 编码/上传流水线化 |
| `enableSubFrameWrite` | `1` + `reportSliceOffsets` | slice 编完就能发，砍掉“整帧熵编码”这段串行延迟 |
| `sliceMode` / `sliceModeData` | 按字节（≈1200B，对齐 MTU）或 4~8 片 | 多 slice 让熵编码并行，同时对齐包大小 |
| `repeatSPSPPS` | `1` | 迟到客户端不用等 IDR |
| `outputAUD` | `1` | 便于分包 |
| `maxNumRefFrames` | H.264 4~8 / HEVC 4 | **加深历史**是替代未来的唯一手段，往复运动/窗口开合场景收益明显 |
| `enableQPDeltaMap` 相关 | 开 | 见 2.1 |

### 一定关 / 别指望
| 参数 | 说明 |
|---|---|
| `enableLookahead` / `lookaheadDepth` | 必须 0（ULL tuning 下也设不进去） |
| `enableTemporalAQ` | 依赖 lookahead，**ULL 下基本无效**，实测确认 |
| B 帧相关（`frameIntervalP>1`, `disableBadapt`） | 全关 |
| `enableNonRefP` | 除非你要做“周期性断链抗丢包”，否则别开 |

### 值得试 / 看场景
| 参数 | 场景 | 说明 |
|---|---|---|
| `rateControlMode` | 全场景 | `CBR_LOWDELAY_HQ`（RC 时间常数最短，最贴 VBV）vs `CBR` vs `CBR_HQ`。**不要按老经验选，实测**：`LOWDELAY_HQ` 稳但质量略差，`CBR_HQ` 质量好但码率抖动大 |
| `targetQuality` | remote desktop | 恒质量 + `maxBitRate` 封顶，比死 CBR 更适合“大部分时间静态”的桌面 |
| `multiPass` | remote desktop / 有余量时 | `NV_ENC_MULTI_PASS_QUARTER` 是**帧内**多 pass，不依赖未来帧，通常只多 ~0.5-1ms，BD-rate 有实测收益；云游戏看延迟预算 |
| `enableAQ` + `aqStrength` | 全场景 | spatial AQ，4~8/15。对渐变天空、暗部色带很有效 |
| `vbvBufferSize` | 全场景 | **1.5~3 帧**。太大 = 排队时延，太小 = QP 剧烈振荡。`vbvInitialDelay = vbvBufferSize/2` |
| `minQP` / `maxQP` | 全场景 | **务必设 maxQP≈40~44**。不设的话切换帧会飙到 51，换来 1~2 帧不可接受的画面 |
| `useConstrainedIntraPred` | 有丢包 | 抗错的廉价保险（~2-5% BD-rate），配合 intra refresh 才有意义 |
| `enableIntraRefresh` + `intraRefreshPeriod/Cnt` | 有丢包 | **不替代 IDR**（新客户端仍然进不来），但能把“丢包→立刻要 IDR→码率尖峰”的循环打断，限制损伤在 1 个 refresh 周期内 |
| `entropyCodingMode` | H.264 | CABAC + 多 slice。别为了“降解码延迟”退 CAVLC，modern decoder + 多 slice 的 CABAC 更快 |
| `disableDeblockingFilterIDC` | remote desktop | 文本场景保留（糊字），高码率可关；取值 0/1/2 注意语义 |
| 10-bit (`P010` / HEVC Main10 / AV1) | 云游戏 | 低码率下色带改善非常明显 |
| 4:4:4（HEVC/AV1） | remote desktop | 如果客户端能解，**比 H.264 4:2:0 拉高码率划算得多** |
| AV1（Ada+） | 都可试 | RD 比 H.264 好 20%+，静态/屏幕内容尤其明显；ULL tuning 支持情况实测 |

</details>

---

## 四、一个容易忽略的重心：**分辨率自适应 > QP 自适应**

极低码率下，1080p@好高 QP 不如 900p@中等 QP。但改分辨率要 re-init → 强制 IDR → 尖峰。所以要做成**低频、滞后触发**的：`frameAvgQP` 连续 N 帧超过阈值才降档，且降档点选在客户端请求 IDR 的时候一起做，一次付两份钱。

---

## 五、延迟其实主要不在编码器里

你既然卡在 16ms 级预算，这几项比参数更值钱：

- **零拷贝**：`NV_ENC_REGISTER_RESOURCE` 直接注册 D3D/Vulkan 的 render target，别走 host 中转
- **`enableSubFrameWrite` + 多 slice**：把“等整帧编完”变成“第一片编完就能进 RTP”，这是 glass-to-glass 里最容易被低估的一段
- **pacing 与 send buffer**：编码器输出的码率波动必须被 transport 吸收，send buffer 超过 ~1 帧量就开始丢/降码率，否则队列时延会把编码器省下的全吃掉
- **`frameRateNum/Den` 精确**：RC 的时间常数直接由它决定，写错会让 VBV 行为完全不对
- **异步 submit + 多帧 in-flight**：`enableEncodeAsync` 下至少 2~3 帧在流水线里，否则 GPU 空转

---

## 六、调参方法学（别用肉眼调）

1. 固定一段有代表性的 replay：**快速平移镜头 / 硬切 / fade / 静态 UI 切换 / 高纹理爆炸**各 5s
2. 采集：`frameSize`、`frameAvgQP`、`frameSatd`、编码耗时、到达时延（P99 比均值重要）
3. 目标函数别用 PSNR，用 **VMAF 的 1% low + 帧时延 P99**。ULL 场景下“最差那一帧”决定体验
4. 每次只动一个轴（先 RC 模式 → 再 VBV → 再 AQ/QP clamp → 再 slice → 再多参考帧 → 最后才 pre-analysis）
5. **务必测“最坏情况”**：硬切瞬间的码率尖峰是否被 transport 吸收

---

## 七、常见问题

<details>
<summary><b>点开</b></summary>

- **`FORCEIDR` vs `FORCEINTRA`**：前者重置 POC/参考链，新客户端可安全起解；后者只是当前帧 intra，不重置。**新客户端加入用 IDR，老客户端丢包修复优先用 intra refresh**，别一丢包就 IDR。
- **`gopLength=0` 的语义在不同驱动/版本上不统一**，用 `NVENC_INFINITE_GOPLENGTH` 宏。
- **改 `rcParams` 时传 `resetEncoder=0`**，否则等于重初始化。
- **qpDeltaMap 粒度**：H.264 = 16×16 MB；HEVC 默认 64×64 CTB。尺寸算错会被驱动静默忽略或报错。
- **ULL tuning 会覆盖你设的一些值**：设完先用 `nvEncGetEncodePresetConfigEx` 读回实际生效的 config 核对，别假设你设的都进去了。
- **inf GOP + intra refresh 同时开**要测 POC 行为，个别驱动组合下会异常。
- **多客户端共享一条流**时，IDR 会重置所有人；要么每客户端独立会话，要么用 intra refresh 做公共修复。
- **temporal AQ / lookahead 相关的“降级”不会报错**，只是静默不生效——这是最坑的一点，所以每个 feature 都要靠 output 对比验证。

</details>

---

## 一句话总结

无前视的 ULL 编码，胜负手不在“把 NVENC 的某个开关拧到极限”，而在**把 NVENC 从“自主决策的编码器”降级成“执行器”**：你负责同帧预分析、历史代价反馈、网络反馈，它只负责把 QP map 和参数照着执行。这样你虽然丢掉了未来，但把“过去 + 现在 + 网络”这三样信息全部用满了——而这三样恰好是云游戏里真正重要的。

> 上面所有 enum / 字段名以你本地 `nvEncodeAPI.h` 为准，不同 SDK 版本（尤其 10.x / 11.x / 12.x 之间）有重命名和语义微调，配置完读回核对一遍。
