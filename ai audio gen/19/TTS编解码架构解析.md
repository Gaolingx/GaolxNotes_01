# TTS编解码架构解析

## 🧑‍💻 User

fishaudio s2pro、qwen3tts为什么可以做到不碰mel，直接像token一样生成音频，它的codec有什么很独特的设计吗，压缩率怎么样

---
## 😀 默认助手 (7)

下面按“为什么能不碰 mel → 两家的 codec 具体长什么样 → 压缩率算账 → 真正的设计要点 → 代价”来拆。

---

## 一句话结论

“不碰 mel”不是玄学：**mel 被下放成了“训练时的损失函数”，而不是推理时的中间表示**。模型生成的是离散 codec token（固定词表、12.5–21.5 Hz），再由 codec 的解码器**一步把 token 映射回波形**。原本 mel+vocoder 两段式里“从低维表示补出高频细节”的生成压力，被整体搬进了 codec 解码器（对抗训练 + 多尺度频谱/梅尔损失）+ LLM（大规模预训练 + RL）。所以链路变成：

$$
\text{text} \xrightarrow{\text{LM}} \text{codes} \xrightarrow{\text{codec decoder}} \text{waveform}
$$

而不是 $\text{text}\to\text{mel}\to\text{waveform}$。

---

## 一、为什么可以直接生成 token

关键在三个“可交换”的性质：

| 传统 mel 链路 | codec token 链路 | 为什么后者对 LLM 更友好 |
|---|---|---|
| 50 Hz × 80 维连续值 | 12.5–21.5 Hz × 10–16 个离散码本 | 序列短 3–4 倍，且是**固定词表** → 可直接用 cross-entropy、KV cache、paged attention、continuous batching |
| 需要单独 vocoder 补相位/高频 | 解码器端到端训练，mel 只在 loss 里 | 无两段式误差累积，天然可流式 |
| 无“语义”层级 | 第 0 码本被蒸馏成语义 token（WavLM / w2v-BERT 2.0） | 时间轴上等价于“准语言 token”，长文本/长音频不易崩 |
| 无法做 RL 对齐 | token 级 logprob 可算 | GRPO/DPO 直接可用（S2 的多奖励 RL 就建立在此） |

**最容易被忽略的一点**：因为码率压到 ~2.2 kbps、帧率只有 ~12–21 Hz，**每个 token 要还原 1920–2048 个采样点**（$24000/12.5=1920$，$44100/2048\approx21.5$ Hz）。这意味着解码器本质上就是“融合进 codec 的 vocoder”，它必须靠 2048× 的上采样堆叠 + 对抗损失才撑得住——mel 的作用（保证时频结构合理）被**写进了训练目标**，于是推理时就不再需要它。

---

## 二、两家的 codec 分别是什么

<details>
<summary><b>Qwen3-TTS 的两个 tokenizer（其中 25 Hz 那个其实走 mel，注意别混淆）</b></summary>

**Qwen-TTS-Tokenizer-25Hz**（单码本，32768）
- 基于 Qwen2-Audio 编码器，中间插 VQ；两阶段训练：先 ASR 继续预训练，再用**卷积 mel 解码器**重建 mel 来注入声学信息。
- 解码：**DiT + Flow Matching 生成 mel → 改进版 BigVGAN**。→ 这条链路是**碰 mel** 的，也是它首包要等 look-ahead 的原因（chunk=8，320 ms/包）。

**Qwen-TTS-Tokenizer-12Hz**（真正的主角，12.5 Hz / 16 码本）
- Mimi 式的“语义-声学解耦”：第 0 码本 = 语义码本（4096，WavLM 作 teacher 蒸馏），后 15 层 = RVQ 声学码本（2048）。
- 训练：GAN + **多尺度 mel 重建损失**（这里 mel 只是 loss）。
- **编码器、解码器全因果**（无 look-ahead），解码器是轻量 causal ConvNet（SeANet 式卷积 + 少量滑窗因果 Transformer 块），**不需要说话人向量、不需要 diffusion**。
- 你从 `config.json` 能看到：`encode_downsample_rate: 1920`（24 kHz → 12.5 Hz）、`num_quantizers: 16 / num_semantic_quantizers: 1 / semantic_codebook_size: 4096`。

</details>

<details>
<summary><b>Fish Audio S2 Pro 的 tokenizer（DAC 血统 + 44.1 kHz）</b></summary>

- **DAC 架构改造**，44.1 kHz 全带；10 个 RVQ 码本，**第 0 个是语义码本（4096，蒸馏 w2v-BERT 2.0 第 16 层）**，其余 9 个是 1024 的声学码本。
- 三个关键改造：① 全**因果卷积**（可流式）；② RVQ 前后各加**因果滑窗 Transformer**（Mimi 的做法，约束显存）；③ 编码器在 DAC 的 512× 基础上再加 **ConvNeXt V2 4×**，总降采样 2048 → **~21.5 Hz**。
- 量化器是 `DownsampleResidualVectorQuantize`（`downsample_factor: [2,2]`，`quantizer_dropout: 0.5`）：即**在 86 Hz 特征上再 4× 下采样后才量化**——保住编码器分辨率、同时把 token 数砍 4 倍。
- 解码器换掉 DAC 原生解码器，用 **EVA-GAN generator**：参数效率更高、44.1 kHz 下细节更好。
- 训练：446M 参数、~1M steps，三判别器（MPD + 多分辨率 + 多尺度 STFT）。mel 同样只是 loss/判别器输入。

</details>

---

## 三、压缩率（直接算）

每帧比特数 $=\sum_k \log_2 |\mathcal{V}_k|$，码率 $= \text{fps}\times$ 每帧比特。

| | 帧率 | 码本 | 每帧比特 | **码率** | 每秒 token 数 |
|---|---|---|---|---|---|
| **Qwen3-TTS-12Hz** | 12.5 Hz | 1×4096 + 15×2048 | $12+15\times11=177$ | $\mathbf{2.21\ kbps}$ | 200 |
| **Fish S2 Pro** | 21.5 Hz | 1×4096 + 9×1024 | $12+9\times10=102$ | $\mathbf{2.19\ kbps}$ | 215 |
| Mimi（参照） | 12.5 Hz | 16×2048 | 176 | 2.20 kbps | 200 |
| EnCodec 24k（参照） | 75 Hz | 多码本 | — | 6 kbps | — |
| **80 维 mel**（等价对照） | 50 Hz | 80×float32 | 2560 | $\approx 128\ kbps$ | 50 帧/s |
| 16-bit PCM | — | — | — | 384 / 705.6 kbps | — |

换算倍数：

- 相对 mel（float32）：$128/2.2 \approx \mathbf{58\times}$
- 相对 24 kHz PCM：$384/2.21 \approx \mathbf{174\times}$（Qwen）
- 相对 44.1 kHz PCM：$705.6/2.19 \approx \mathbf{322\times}$（Fish）

**两家都落在 ~2.2 kbps、每帧 ~200 token/s**，这不是巧合：这是“LLM 序列长度可接受 + 音质可接受”的甜点区。有意思的是 Fish 用“高帧率少码本（21.5×10）”，Qwen 用“低帧率多码本（12.5×16）”，码率几乎相同，说明**帧率和码本深度之间存在等价的权衡**，而取舍标准是延迟（Qwen 要 12.5 Hz 才能 97 ms 首包）和长上下文（Fish 要夸口 4 层 Fast-AR 吞吐 3000+ token/s）。

---

## 四、真正“独特”的设计点（按重要性）

1. **第 0 码本必须被蒸馏成语义码本**。这是整条路线的命门：时间轴上的那一流（Slow AR / 主 backbone）如果 token 太“声学”，长程会飘、对齐会崩；太“语义”又表达力不足。Qwen 的论文原话很直白——纯语义 token 缺乏表现力、纯声学 token 会注入过多底层细节导致长程误差累积。所以两家都用 SSL teacher 蒸馏第 0 层，剩下码本只负责“从粗到细的残差”。
2. **量化发生在一个“二次降采样”的低帧率潜空间上**。Fish 在 86 Hz 特征上再降 4×，Qwen 在 25 Hz 上再压 2×。降采样比高达 **1920–2048×**，远高于 EnCodec/DAC 常规的 320–512×。这是把 LM 序列真正压到“文本量级”的根本手段——代价是解码器必须承担 ~2000× 的上采样。
3. **全因果 + 分块解码，且解码器极轻**。Qwen 12 Hz 解码 **4 ms/包**、首包 97 ms；对比自家的 mel 路线（DiT+BigVGAN）是 25 ms/包，还要 look-ahead 320 ms。这就是“绕开 mel”带来的直接收益：省掉一个扩散模型 + 一个 vocoder，延迟和并发成本全降。
4. **码本深度不是用“扁平化”解决，而是用层次化并行解决**。16 个码本若按时间轴展开是 10–16 倍序列长度，没人扛得住。Qwen 用 **MTP（Multi-Token Prediction）** 从一个 hidden state 一次吐出 15 个残余码本，实现“单帧瞬时生成”；Fish 用 **Dual-AR（4B Slow + 4 层/400M Fast）**，Fast-AR 内所有码本共享一张 embedding、靠 RoPE 区分码本身份。这直接决定了首包延迟。
5. **不用说话人向量、不用扩散**。Qwen 明确写了这点：16 码本的容量足以让**轻量因果 ConvNet** 直接还原波形，音色/环境/副语言信息全在 acoustic 码本里。Fish 则选了另一条：44.1 kHz 全带 + EVA-GAN 解码器，用生成器结构效率换音质。
6. **结构同构于 LLM**。Fish 直接把 Qwen3-4B 当 Slow AR，所以 SGLang 的 continuous batching / paged KV / RadixAttention 前缀缓存全部白嫖——这是“token 化”最大的工程红利，也是为什么两家都在强调 token 设计而不是声学建模。

---

## 五、代价与容易误解的点

- **2.2 kbps 是“重解码器换来的”**。可懂度指标不差（Qwen 12 Hz 在 LibriSpeech test-clean 上 PESQ-WB 3.21 / STOI 0.96 / UTMOS 4.16 / SIM 0.95，明显超过同码率的 Mimi 2.88/0.94/3.87/0.87），但**它仍然是 lossy，且这个损失是模型的“天花板”**：LLM 再强也超不过 codec 的重建上限。混响尾巴、齿音、高频空气感是最先丢的。
- **“不碰 mel”只对特定变体成立**。Qwen3-TTS 的 25 Hz 系列**确实**是 codes → DiT → mel → BigVGAN，只有 12 Hz 系列是 codes → 波形。把两者混为一谈是常见错误。
- **token 率仍是长音频的瓶颈**。12.5 Hz ≈ 文本 token 率的 3–5 倍：1 小时音频 = 45 万 token，所以 Qwen 要把上下文从 8192 拉到 32768（≈43 分钟），Fish 要 16384。真要 10 分钟以上稳定输出，仍然靠 RL/SFT 压幻觉，而不是靠架构。
- **和“统一多模态 token”是同一套思路**：Qwen 25 Hz 那条链路刻意用 Qwen2-Audio 编码器，就是为了让 speech token 和 Qwen-Audio 共享空间；12 Hz 那条则是为了极致延迟单独设计的。同一家做两套，本身就是“语义可对齐性 vs 音质/延迟”的取舍证据。

---

**参考**：Qwen3-TTS Technical Report（arXiv:2601.15621，含 12 Hz/25 Hz 两套 tokenizer 的完整对比与重建评测，`Qwen/Qwen3-TTS-Tokenizer-12Hz` 的 `config.json` 给出量化与因果结构）；Fish Audio S2 Technical Report（arXiv:2603.08823，`fishaudio/s2-pro`；码本细节另见 fish-speech 仓库的 `modded_dac_vq.yaml`）。数字（帧率/码本/延迟）均取自这两份报告，码率是按码本大小现算的。

---
## 🧑‍💻 User

为什么这类新一代tts比gptsovits的zeroshot能力强很多 可以做到免训练靠参考音频泛化出音色

---
## 😀 默认助手 (7)

## 先把“zero-shot 能力”拆成三件事

音色相似度（SIM）、**副语言迁移能力**（情绪、语速、口音、麦克风和环境）、**长句稳定性**。GPT-SoVITS 在第一项上勉强能用，后两项几乎为零；新一代三家都能做到。差异来自**条件化方式的代际差**，并非只是“模型更大”。

---

## 核心差异：零样本从“参数适配问题”变成“上下文复制问题”

| | GPT-SoVITS | Qwen3-TTS-12Hz / Fish S2 |
|---|---|---|
| 参考音频以什么形式进入模型 | ① SSL 语义 token（**主要承载内容**）作为 AR 的 prompt ② 一个**说话人向量**，送给 VITS 解码器 | 参考音频**整段 codec token** 放进 context（system prompt / prefix），loss 屏蔽 |
| 音色走哪条路径 | **向量瓶颈**（speaker embedding） | **token 序列**，和文本在同一自回归流里 |
| 对齐方式 | VITS 式单调对齐（MAS）+ 隐式时长模型 | 无显式对齐/时长模型，纯 token-to-token 映射，靠数据 + 模态交错训练学 |
| 推理范式 | “给定音色向量，合成这段文本” | “**接着这段对话继续说**”——本质是序列延续 |
| 想提升相似度时的操作 | 收集 1 分钟数据 → **微调** | 换一段参考音频（**不动参数**） |
| 训练数据 | 公开语料量级，$10^3$–$10^4$ 小时 | $5\times10^6$（Qwen，10 语种）/ $10^7$+（Fish，80+ 语种）小时 |

---

## 为什么换成 token 条件就“免训练”了

### ① 声学 token 本身没有丢弃音色，而语义 token 有意丢弃了音色

GPT-SoVITS 的第一级是 SSL 特征（cn-hubert）聚类出的**语义 token**，训练目标是让内容可辨、说话人无关——所以那段 prompt **在信息论上就不含音色**。音色只能靠第二条窄通道补回来。

新一代的 RVQ 第 1–15 / 1–9 层是**声学码本，音色、信道、口音、情绪原封不动留在里面**。于是“复制音色”在模型看来就是**复制一段 token 的统计特征**——这是 Transformer 在大规模训练下最擅长的操作（induction head / prefix matching）。**模型不需要学会“理解音色”，它只需要学会“抄”。**

### ② 瓶颈不是“维度不够”，是“信息被设计成丢弃了”

很多人以为 GPT-SoVITS 差在向量维度。其实一个 2048 维 fp32 向量有 8 KB，而 10 秒参考音频在 2.2 kbps 下只有约 2.7 KB——**码率反而更低**。差别在于：说话人向量是用 speaker-ID 目标训练的，**被显式优化成对内容、情绪、语速、信道不变**。所以无论把它做多大，它都传不了“她刚才那句话说得很轻、带鼻音、在空房间里”。

> 这一条是所有差异的根：**条件化的信息类型错了，加大模型也救不回来。**

### ③ 每个训练样本本身就是一个 zero-shot 任务

两家都在做同一件事：把**同一说话人的另一段语音**当参考放在前面，屏蔽其 loss，让模型预测目标语音的 token。也就是说 “zero-shot 克隆” 不是推理时的外推，**它就是训练分布本身**，出现了 $10^6$ 小时的同分布样本。

GPT-SoVITS 也有配对，但它的音色路径是**带说话人分类监督**的——分类头天生对未见说话人有偏置。这是“参数适配”路线的结构性弱点。

### ④ backbone 的 in-context 能力只能靠大规模预训练产生

Fish 直接把 **Qwen3-4B** 当 Slow-AR（文本侧 30% 纯文本语料混训，防止遗忘）；Qwen 用自家 Qwen3 LM，上下文从 8192 扩到 32768。**“从上下文里抄风格”这个能力，本身就是大模型预训练的副产品**，不是从零训一个小 Transformer 能得到的。GPT-SoVITS 的 AR 是从零训的，参考 prompt 只能做到“语义提示”，做不到“风格提示”。

### ⑤ 后训练直接以相似度、音质、可懂度为 reward

Fish 的 S2 用 Dr.GRPO 做多奖励 RL：**可懂度（用 ASR 回译）+ 声学质量（w2v-BERT 质量模型）+ 说话人相似度**。Qwen 做 DPO + GSPO。这等于**直接对“像不像、稳不稳”做优化**。

这点很关键：zero-shot 的失败模式（音色漂移、漏字、幻觉、长音频崩）**恰好都是可奖励的指标**，而它们在有 RL 之前只能靠架构修补。GPT-SoVITS 只有重建/GAN 目标，没有任何一项直接针对“未见说话人的相似度”。

### ⑥ 参考音频可以“很长”，而且不用音素化

- 参考音频在 context 里可以是整段对话（Fish 支持多说话人、多轮），甚至**参考音频本身不带文本**也能传音色——因为走的是 token 通道，不依赖文本对齐。
- 不需要 G2P/音素化，80+ 语言、方言、代码混杂文本直接吃。GPT-SoVITS 的跨语种能力受音素器和训练语种强约束。

<details>
<summary><b>一个反证：Qwen 自己承认向量条件只是“低延迟档”</b></summary>

Qwen3-TTS 论文明确写了两条克隆路径：走 **speaker embedding → 实时克隆**，走 **文本-语音对 in-context → “better preserves prosody”**。

也就是说：**做 zero-shot 最强的团队，在同一代模型里同时保留了向量路径和 token 路径，并把向量路径定位成“低延迟降级档”**。这基本等于用工程实践承认了上文的结论：向量条件省算力，但传不了风格。

</details>

---

## 但要说公平：GPT-SoVITS 那条路并没有被“打败”

它赌的是另一件事：**用 1 分钟数据微调，把音色写进参数**。只要愿意微调，它能绕过向量瓶颈，在单一音色的**稳定性**、**长文本可控性**上依然能打，而且：

- 模型小、能跑 CPU/低端卡，生态和 GUI 极其成熟；
- 音色“资产化”明确（一个音色 = 一份权重），对配音工作室其实是优点；
- 完全本地、无 API、无内容审核依赖。

新一代的代价也很实在：**离线批量、需要 H200/A100 级推理资源**；2.2 kbps 是**不可逾越的音质天花板**（PESQ 3.2 已经是这套表示的上限）；RL 依赖大 reward model；以及“in-context 太强”带来的新问题——**参考音频的底噪/口音/口癖会被忠实地抄过来**，有时比 GPT-SoVITS 还难控制（这本质上是同一个机制的另一面）。

---

## 一句话总结

> GPT-SoVITS 把“音色”压缩成一个**被训练成对风格不变的身份向量**，所以想换音色只能改参数；新一代把音色留在**离散声学 token 序列**里，让 LLM 用 in-context learning 去**抄**。前者是“适配”，后者是“检索+延续”——**免训练泛化不是模型变聪明了，是条件化的带宽和信息类型终于对上了。**
