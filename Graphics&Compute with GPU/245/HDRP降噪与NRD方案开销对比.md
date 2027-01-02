# HDRP降噪与NRD方案开销对比

## 🧑‍💻 User

说起来hdrp的builtin denoiser还是阉割过的（svgf简化版），如果是nrd的reblur或者relax是不是压力更大了

---
## 😀 默认助手 (7)

## 先把“便宜”这件事说清楚

HDRP 的 builtin 降噪器是在 SVGF 基础上裁剪出来的，它的节省并不只是一种：SVGF 中开销最大的几项被它去掉了，因此降噪本身很便宜：

- **没有 hit distance 输入**：模糊半径无法随命中距离自适应，也缺少按 $\text{hitT}$ 重建接触处细节的能力，因此只有 depth 和 normal 能做边缘停止；
- **方差是简化后固定的**：权重取 $w_l=\exp(-|L_p-L_q|/(\sigma\sqrt{g}+\epsilon))$，但 $g$ 不随像素协方差更新，$\sigma$ 也基本是常量，所以抗噪和保边只能取一头；
- **没有 anti-lag / responsive 项**：历史项要么 clamp 得很死（闪烁），要么放任不管（拖影）；
- **没有 firefly clamp，也没有 temporal gradient 处理**：高动态场景容易产生亮斑噪点；
- **空间滤波迭代极少**：通常只有 1 次 5×5 或 1–2 轮 à-trous，而非 SVGF 的多轮 wavelet iterate；
- **没有 material ID，也不感知粗糙度**：反射要么被抹花，要么漏光；
- **单信号、逐效果处理**：diffuse 和 specular 各跑一遍，无法共享降噪，也无法共用 $N\cdot R$ 编码。

这些省掉的部分正好就是 NRD 多出来的计算量来源。

## NRD 的额外开销账

| 维度 | HDRP builtin | REBLUR (双信号) | RELAX |
|---|---|---|---|
| dispatch 数 | ~2–3 | ~5–9 | ~7–10+ |
| 额外输入 | 无 | MV、$N\cdot R$、viewZ、hitT | 同上，另有 shadow/N·R 去噪等多信号 |
| 全分辨率 buffer | 4–6 张 | ~10–15 张 | 更多 |
| 1440p 显存估算 | ~100–150 MB | ~300–500 MB | ~500 MB+ |
| 1080p 耗时数量级 | $0.2\text{–}0.5\ \text{ms}$ | $0.5\text{–}1.2\ \text{ms}$ | $1.5\text{–}3\ \text{ms}$ |

（上表的耗时和显存是经验数量级，会随 NRD 版本、信号拆分、是否半分辨率而明显浮动；$4\text{K}$ 的量级基本就是 $\times 4$。）

<details>
<summary>显存是怎么算出来的（展开看）</summary>

一张全分辨率 RGBA16F 的字节数：

$$P \times 8\ \text{B},\quad 1080p \approx 16.6\ \text{MB},\ 1440p \approx 29.5\ \text{MB},\ 4\text{K} \approx 66\ \text{MB}$$

ReBLUR 双信号除了输入外，还要给 diffuse 和 specular 各自准备 history 的 ping-pong、hitdist 历史、à-trous 的中间结果，以及单独去噪后的 $N\cdot R$。如果按 14 张来估算，那么 $1440p \approx 14\times29.5 \approx 410\ \text{MB}$，$4\text{K} \approx 930\ \text{MB}$。如果拆成单信号的 `REBLUR_DIFFUSE` 加 `REBLUR_SPECULAR`，每套各占一小半，总量差不多，但峰值的安排和 pass 复用方式会变。
</details>

### HDRP 特有的几个隐藏开销

1. **转接层（胶水层）**：把 HDRP 的 G-buffer 和 RT 输出重新打包成 NRD 需要的格式，包括 MV 转换到 UV 空间、$N\cdot R$ 打包成 NRD 编码、viewZ 线性化、$\text{hitT}$ 归一化，然后还要把 diffuse 和 specular 合回输出。这些在 builtin 里是零成本。而且为了提供 hitT 需要多写一个 MRT，这笔带宽 NRD 版本无法避免。
2. **逐效果分辨率不一致**：HDRP 里 RTGI、RTAO 和反射往往是独立的分辨率和独立的历史记录（反射常用半分辨率）。NRD 的一个 instance 绑定一套信号和历史记录，所以反射半分辨率就要么先上采样，要么单独开 instance，导致显存再上升。
3. **平台与编译**：NRD 是外部 shader 库，HLSL 需要离线或运行时编译成 DXBC/SPIR-V，主机和跨平台上得单独处理 shader 编译和变体，这也是工程压力。
4. **调优偏向 NV**：NRD 的 shader 重 compute、重 groupshared 和带宽，在 AMD 或主机上，相对收益往往不如 NV 上好看（这里不杠——只是提醒你按目标平台实测）。

## 但“整体压力是否变大”要分层看

**只看降噪这一步**：是的。ReBLUR 大概是 builtin 的 $1.5\text{–}2.5\times$，RELAX 再乘 $1.5\text{–}2\times$，显存是 $2\text{–}3\times$（RELAX 更多）。如果你本来就对 spp 满意、只是想换得更干净，那么这次改动带来的就是纯增本。

**把采样数一起算**：ReBLUR 是为 $0.25\text{–}1\ \text{spp}$ 设计的，它能做到 1 spp 的质量，往往相当于你 builtin 需要 2–4 spp 才有的水平。而省下来的每像素 1 条光线的求交与着色，在场景复杂时通常比多出来的 $0.5\ \text{ms}$ 降噪贵得多。所以在“我想砍 spp”的目标下，**ReBLUR 常常是净赚**。

**RELAX 是另一档**：它面向多信号、含阴影和 PT 级别去噪（连 $N\cdot R$ 都一起做去噪），RTGI 和 RTAO 这种单信号场景用它基本是浪费。**真要讲“压力明显更大”，说的是 RELAX，而不是 ReBLUR**。

一句话：builtin 是“便宜、能看”；ReBLUR 是“SVGF 的正经实现、同量级稍贵”；RELAX 是“另一个档位”。

## 想上 NRD 又怕太重，可以调整的参数

<details>
<summary>折中手段清单</summary>

1. **别默认使用双信号组合**：RTGI 只开 `REBLUR_DIFFUSE`，反射只开 `REBLUR_SPECULAR`（或反射干脆用半分辨率）；只有确实需要共享 pass 时才用 `DIFFUSE_SPECULAR`。
2. **调整参数**：`blurIterationsNum` 降到 2–3、`maxBlurRadius` 收紧、`historyFixFrameNum` 与收敛时间调保守，开启 anti-lag 通常比多迭代更划算。
3. **混合使用**：HDRP 是按效果开关的——反射或 AO 用 builtin、GI 用 ReBLUR，或者反过来。
4. **半分辨率运行 NRD 再做上采样**：反射最常见，显存和带宽大概降到 $1/4$。
5. **只在路径追踪或多信号场景才使用 RELAX**；RTGI、RTAO 不要使用。
6. **如果帧预算紧，先修 builtin 的便宜短板**（firefly clamp、收紧 history clamp、多一轮 à-trous）——这能拿到一半的画质提升，却不需要付出显存和平台兼容的代价。
</details>

## 决策顺序

1. 先定位瓶颈：如果 RT ALU 或带宽是瓶颈，那就上 ReBLUR 并砍 spp，值得；如果 post 和显存紧张（尤其 4K 加上半分辨率反射）、平台又不确定，那就谨慎；
2. 默认选择 ReBLUR，而且按信号分开开启；
3. RELAX 只在路径追踪或者你要一起降 shadow 时才开启；
4. 上之前先量三样东西：NRD 的 dispatch 耗时、多出来的 buffer 峰值显存、以及你靠降噪能砍掉多少 spp——第三项才决定盈亏。

要不要我按你的具体配置（目标分辨率、目标平台、现在 RTGI 和反射的 spp 与分辨率、帧预算）粗算一版开销对比表？
