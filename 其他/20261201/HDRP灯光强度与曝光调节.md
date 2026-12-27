# HDRP灯光强度与曝光调节

## 🧑‍💻 User

hdrp灯光强度怎么设置 曝光怎么调

---
## 😀 默认助手 (7)

HDRP 的亮度由 **物理光照强度 → 相机曝光 → Tone Mapping** 三步决定。调亮度前必须先搞清楚自己改的是哪一环，否则会陷入“调灯没用、调曝光全场景都变”的死循环。

---

## 一、一句话原理

最终画面亮度大致与

$$\text{像素} \propto \text{灯光强度} \times \text{曝光补偿} \times 2^{-\text{EV}_{100}}$$

成正比。**EV100 每 +1，画面暗一半；每 −1，亮一倍。** 调曝光会同时影响场景里所有物体（包括自发光、雾、反射），所以正确顺序是：**先按真实物理值设好灯光，再用曝光把整体亮度对到“正确”，最后用 Tone Mapping 处理高光和色感。**

> ⚠️ 最常见的坑：新建 HDRP 项目默认开启**自动曝光（Automatic）**，所以你改灯光强度时画面几乎不变（相机会自动补偿掉）。**调灯之前先把 Exposure 切成 Fixed。**

---

## 二、灯光强度怎么设置

### 1. 先确认单位（最关键的一步）

HDRP 用**物理光照单位**，不同类型灯只能选特定单位，数值差好几个数量级，混用就会一片黑或全白：

| 灯光类型 | 可选单位 | 默认 | 说明 |
|---|---|---|---|
| Directional（平行光/太阳） | **Lux**、EV | Lux | 环境光量，用“勒克斯” |
| Point（点光） | **Lumen**、Candela、EV | Lumen | 灯泡用“流明”最直观 |
| Spot（聚光） | Lumen、**Candela**、Lux、EV | Lumen | 射灯/手电建议用 Candela 或 Lux |
| Area（面光 Rectangle/Disc/Tube） | **Lumen**、Nits、EV | Lumen | 灯箱/软光用 Nits 更自然 |
| Emissive（自发光材质） | Nits (cd/m²) | — | 材质里 Emission 的强度值 |

在 Light 组件里点 **Unit** 下拉框切换，切换时 Unity 会自动按物理公式换算数值。

### 2. 常用真实参考值

**平行光（Sun，单位 Lux）**

| 场景 | 强度 |
|---|---|
| 晴天正午阳光 | 100 000 |
| 薄云/柔和晴天 | 20 000 – 50 000 |
| 阴天 | 5 000 – 10 000 |
| 日出/日落 | 400 – 1 000 |
| 满月月光 | 0.25 |
| 室内“假装有太阳”的棚拍 | 1 000 – 3 000 |

**点光/聚光（单位 Lumen）**

| 场景 | 流明 |
|---|---|
| LED 台灯 | 400 – 600 |
| 家用灯泡（8–10W LED） | 800 – 1 000 |
| 60W 白炽灯 | ~800 |
| 筒灯/射灯 | 300 – 800 |
| 路灯 | 5 000 – 20 000 |
| 汽车大灯 | 1 000 – 1 500 |

### 3. 单位换算（需要手算时）

点光源（各向同性）：

$$1\ \text{cd} = 4\pi\ \text{lm} \approx 12.57\ \text{lm}$$

聚光灯（半角 $\theta$，即 Cone Angle 的一半）：

$$\Phi_{\text{lm}} = I_{\text{cd}} \times 2\pi\left(1 - \cos\theta\right)$$

照度衰减（距离平方反比，算墙面亮度用）：

$$E_{\text{lux}} = \frac{I_{\text{cd}}}{d^2}$$

**结论**：把 1000 lm 的灯泡改成 1000 cd，亮度会暴涨约 $4\pi \approx 12.6$ 倍。这就是“切换单位后画面爆掉”的原因。

### 4. 各类型实操建议

- **Directional**：主光用 Lux，先给 100 000（正午）或 10 000（阴天）。别忘了 Volume 里的 **Sky（HDRI/Physically Based Sky）** 也要给对应强度，否则阴影里会死黑。
- **Point/Spot**：用 Lumen，按上表填。**Range 要合理**（Point 默认 10m），Range 越大单位面积能量越低。
- **Area**：室内打光首选。Rectangle 用 Lumen，配合 **IES Profile** 做真实灯型分布。
- **自发光**：Emission 强度用 Nits，普通屏幕 ~100–300 nits，灯管 ~5 000–20 000 nits。**Emission 本身不产生 GI**，需要开启 **Ray Tracing / SSGI** 才有间接光。

```csharp
// 脚本设置灯光强度（需要 HDAdditionalLightData）
using UnityEngine;
using UnityEngine.Rendering.HighDefinition;

var hd = light.GetComponent<HDAdditionalLightData>();
hd.SetIntensity(100000f, LightUnit.Lux);       // 太阳正午
// hd.SetIntensity(800f, LightUnit.Lumen);     // 家用灯泡
```

---

## 三、曝光怎么调

暴露（Exposure）是 **Volume Override**，不是相机组件。

**添加方式**：`Global Volume` → `Add Override` → `Post-processing` → `Exposure`

### Mode 三种模式

#### ① Fixed（固定曝光）— 强烈推荐

绝大多数项目（尤其是美术可控的产品项目）都应该用这个。

| 参数 | 作用 |
|---|---|
| `Fixed Exposure` | EV100 值。**越大越暗**，要亮就调小 |
| `Compensation` | 曝光补偿，单位 EV。+1 亮一倍，用于微调 |

**EV100 速查表**（对应“正确曝光”的大致值）：

| 场景 | EV100 |
|---|---|
| 夜晚街灯 | 2 – 4 |
| 昏暗餐厅/酒吧 | 4 – 5 |
| 室内家居、夜晚客厅 | 5 – 6 |
| 办公室/教室 | 7 – 8 |
| 阴天室外 | 11 – 12 |
| 晴天室外 | **14 – 15** |
| 雪地/沙滩正午 | 16 – 17 |

> 记忆法：晴天正午“f/16、1/100s”就是 EV100 ≈ 15，这也是 HDRP 室外场景最常用的起点。

#### ② Automatic（自动曝光，即人眼“瞳孔适应”）

想做出 HDR 感、室内外过渡时用。参数：

| 参数 | 说明 |
|---|---|
| `Metering Mode` | 测光方式：Average / Spot / Center Weighted / Mask Weighted |
| `Luminance Source` | 取样来源（颜色缓冲 / 光照缓冲等） |
| `Limit Min / Limit Max` | EV100 的上下限，**必须 clamp**，否则会全黑或全白 |
| `Speed Up / Speed Down` | 变亮/变暗的适应速度（0 = 立即，越大越慢） |
| `Compensation` | 中心偏移 |
| `Histogram Percentile`(低/高) | 忽略最暗/最亮的百分位，抗强光干扰 |

⚠️ 自动曝光的代价：GPU 直方图读回有开销（移动端明显）、画面会“呼吸”、玩家看暗处时亮处会糊成白色。**并且它会让“调灯光”这件事失去反馈**。

#### ③ Curve Mapping

用一条曲线（EV100 随时间/参数）驱动曝光，用于过场动画、昼夜循环。

### 实操调法

1. Global Volume → Exposure → `Mode = Fixed`
2. 先设 `Fixed Exposure = 15`（室外）或 `8`（室内）
3. 把太阳设成 100 000 lux、天空贴图设好
4. 此时画面如果偏亮/偏暗，**优先微调 Compensation（±1~2 EV）**，不要动物理光照值——物理值保持真实，画面观感交给曝光和 Tone Mapping
5. 最后在 Volume 里加 `Tonemapping`，选 **ACES** 或 **Neutral**，用 `Look` 与 `White Balance` 校正色感

```csharp
// 脚本改曝光
var profile = volume.profile;
if (profile.TryGet(out Exposure exposure))
{
    exposure.mode.value            = ExposureMode.Fixed;
    exposure.fixedExposure.value   = 15f;   // EV100
    exposure.compensation.value    = 0f;    // EV
}
// 注：属性名随 HDRP 版本略有差异，以 IDE 提示为准
```

### 局部曝光（不同区域不同亮度）

HDRP 的曝光是**按相机计算的全局值**。要让浴室比客厅亮，两种做法：

- **推荐**：保持 Global 曝光不变，改局部灯光强度 / 用 Local Volume 只覆盖 `Exposure.Compensation`，并把 Volume 的 `Blend Distance` 设好（否则进出房间会闪）。
- **不推荐**：多个 Volume 各自覆盖不同 EV100，容易在交界处出现亮度跳变。

---

## 四、推荐工作流（5 步）

1. **关自动曝光**：Global Volume → Exposure → `Mode = Fixed`
2. **定基准曝光**：室外场景 `EV100 = 14~15`，室内 `7~8`
3. **按物理真实值填灯光**：太阳 100 000 lux、灯泡 800 lm、HDRI 强度 1
4. **检查间接光**：Volume → `Indirect Lighting Controller` 的 `Indirect Diffuse/Specular Multiplier`（默认 1，别乱调），必要时开 SSGI / Ray Tracing
5. **上 Tone Mapping**：ACES + 曝光补偿微调（±2 EV 之内）

---

## 五、常见问题排查

| 现象 | 大概率原因 |
|---|---|
| 改灯光强度画面没反应 | 自动曝光开着，把它切成 Fixed |
| 一切换单位画面就爆白/全黑 | 单位混用（Lumen ↔ Candela ↔ Lux 差 $4\pi$ 甚至 $d^2$ 倍） |
| 整体灰暗、对比低 | 曝光 EV100 太高，或 Sky 强度太低 |
| 高光全糊成白色 | 曝光过高 + 没用 Tone Mapping；先降 EV 再检查 Tonemapping |
| 阴影里死黑一片 | 缺 Sky/GI，只有直接光；开启 SSGI 或加补光 |
| 自发光不亮 | Emission 单位是 Nits，且需要考虑 Bloom 才有“发光感” |
| 移动端帧率掉 | 自动曝光直方图开销，改 Fixed |

> **调试神器**：`Window > Analysis > Rendering Debugger` → `Lighting` → `Exposure` / `Luminance`，可以直接看到当前 EV100 和亮度直方图，比肉眼猜准得多。

---

<details>
<summary>进阶：一张对照表搞定「物理值 → 观感」</summary>

如果你不想算物理值，也可以反过来操作：**固定曝光 EV100 = 15**，然后把灯光强度当成“纯美术参数”调，只要整场统一就行。这种做法（Fixed 曝光 + 非物理光照）在广告/影视类项目里很常见，优点是结果可预测、跨场景一致。

缺点是：换曝光值时所有东西一起变，无法模拟“从室外走进室内”的人眼适应感。要那种效果就必须回退到 Automatic，并把 `Speed Down` 设得比 `Speed Up` 慢（人眼从亮处到暗处适应约 1–3 秒，反过来更快）。

</details>
