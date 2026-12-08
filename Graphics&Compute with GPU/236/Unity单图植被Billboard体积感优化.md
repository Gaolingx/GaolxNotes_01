# Unity单图植被Billboard体积感优化

## 🧑‍💻 User

在unity中只使用一张贴图的 花草 植被 的billboard 要怎么优化体积感呢？

---
## 😀 默认助手 (7)

## 先定位“扁平”的根源

单张图做 billboard 之所以看起来像一张贴纸，根本不是贴图的绘制问题，问题出在下面三件事上：

1. **几何**：面片是平面，从侧面看没有轮廓。
2. **法线**：整片草共用一个面向相机的法线，光照结果处处相同，没有曲面明暗。
3. **遮蔽**：缺少合理的“根部变暗、内部遮蔽”和空间层次。

因此优化时，应优先处理 #2 和 #1，这两项收益大、开销低；贴图本身是最后才需要考虑的。

---

## 一、几何：不要用单张平面朝相机的面片

<details>
<summary><b>① 只绕 Y 轴旋转，不要做全屏对齐 billboard（必做，零成本）</b></summary>

让面片只绕竖直轴转，底边固定在地面并向上延伸。这样草有“根”，在地面投影时也有方向性。纯 screen-aligned billboard 在俯视角下会明显显得扁平。

```hlsl
// 顶点阶段：Y-billboard，pivot 在底部中心
float3 pivotWS = GetAbsolutePositionWS(mul(unity_ObjectToWorld, float4(0,0,0,1)).xyz);
float3 toCam = _WorldSpaceCameraPos - pivotWS;
toCam.y = 0;                 // 关键：抹掉俯仰
float3 fwd   = normalize(toCam);
float3 up    = float3(0,1,0);
float3 right = normalize(cross(up, fwd));

float3 posWS = pivotWS
             + right * (posOS.x * _Width)
             + up    * (posOS.y * _Height);
```

进一步的“柔性朝向”（soft billboard）：只在相机接近侧视时才逐渐转向相机，正对时保持固定朝向，避免草“追着镜头转”产生的悬浮感：

$$
w = \text{saturate}\left(\frac{\text{dot}(\mathbf{f}_{cam}, \mathbf{f}_{fixed}) - t_{0}}{t_{1} - t_{0}}\right)
$$

然后用 $w$ 在固定朝向基和相机朝向基之间插值。
</details>

<details>
<summary><b>② 把面片弯成弧面（性价比最高的一步）</b></summary>

在顶点阶段把面片沿横向弯成圆柱面，从侧面看就有真实的弧形轮廓和厚度：

$$
z_{local} = k \cdot x^{2}, \qquad x \in [-1, 1]
$$

```hlsl
posOS.z += _Curve * posOS.x * posOS.x;   // 或者按草叶簇整体弯曲
```

配合 Y-billboard 后，草叶朝向相机的一侧凸起、边缘向后收，视觉上就是一个“包裹体”而不是一张平板。**贴图完全不用变。**

更极端的做法是“碗形/半球形卡片”（bent card），把一张方形面片弯成 1/4 球面，专门用于低矮的花丛、蕨类，一张贴图能覆盖 180° 视角。
</details>

<details>
<summary><b>③ 十字交叉 / 多卡片簇（还是单张图）</b></summary>

- **X-quad**：两张面片交叉 90°，最便宜的体积感来源，只需要一张贴图，shader 里完全一样。
- **卡片簇**：一丛草由 3~5 张大小、朝向、高度不同的卡片组成，用实例化绘制。**“一丛草”是一个整体单位，不是一根草**，这个观念上的转变比任何 shader 技巧都有效。
- 交错时卡片之间不要共面，否则 alpha 排序会闪烁；用 alpha-to-coverage 或 clip 而不是 blend。

</details>

---

## 二、法线：从“平面法线”换成“半球弯曲法线”

这是让单张面片出现立体光照的核心。原理：把面片当作一个半球的一部分，让每个片元的法线从面片中心向外凸出。

$$
\mathbf{n}_{bent} = \text{normalize}\left(\mathbf{r}\cdot k_{xz}\frac{x}{w} \;+\; \mathbf{u}\cdot\left(k_{y}\frac{y}{h} + k_{base}\right) \;+\; \mathbf{f}\cdot k_{front}\right)
$$

其中 $\mathbf{r},\mathbf{u},\mathbf{f}$ 分别是 billboard 的右、上、朝向相机方向。

```hlsl
// 顶点阶段算好，作为 varying 传出（在面片上是常量/线性，几乎零开销）
struct Varyings {
    float4 posCS   : SV_POSITION;
    float2 uv      : TEXCOORD0;
    float3 posWS   : TEXCOORD1;
    float3 nFace   : TEXCOORD2;   // 平面法线（= fwd）
    float3 nBent   : TEXCOORD3;   // 半球法线
    ...
};

// vertex
float3 nBent = normalize(
      right * (posOS.x * _BendSide)
    + up    * (posOS.y * _BendUp + _BendBase)
    + fwd   * _BendFront
);
o.nFace = fwd;
o.nBent = nBent;

// fragment
float3 N = normalize(lerp(i.nFace, i.nBent, _NormalBend));
// 双面：背面翻转
N *= (frontFace > 0) ? 1.0 : -1.0;   // 或用 VFACE
```

调参直觉：

| 参数 | 作用 | 典型值 |
|---|---|---|
| `_BendFront` | 凸出程度，越大越“鼓” | 0.5 ~ 1.0 |
| `_BendSide` | 边缘转侧向的程度，制造侧边暗部 | 0.3 ~ 0.8 |
| `_BendUp` | 上部朝上，模拟草叶受天光 | 0.2 ~ 0.6 |
| `_NormalBend` | 整体混合权重 | 0.6 ~ 0.9 |

**副作用要处理**：半球法线会让背光侧变暗到不自然，所以光照模型必须换成 wrap / half-lambert：

$$
L_{diffuse} = \text{saturate}\left(\frac{\text{dot}(\mathbf{n},\mathbf{l}) + w}{1 + w}\right), \quad w \approx 0.4 \sim 0.8
$$

再补一个透光项（薄叶片透光，是“植被感”的关键）：

$$
L_{trans} = \text{saturate}\left(-\text{dot}(\mathbf{n},\mathbf{l})\right)^{\,p}\cdot c_{trans}\cdot \mathbf{a}
$$

---

## 三、把“一张贴图”的信息榨干

<details>
<summary><b>通道打包与 UV 图集</b></summary>

一张 RGBA 贴图可以拆成：

- **RGB** = albedo（绘图时就画上左暗右亮、上亮下暗的假明暗）
- **A** = alpha 裁切 + **同时**当作高度/遮蔽值用

如果允许 8bit 精度损失，一张图里可以塞 **4~8 个变体** 的草/花（不同朝向、不同高度、开花/不开花），在 shader 里按实例随机选 UV 区域：

```hlsl
// 按 instanceID 随机挑图集格子 + 随机镜像
float2 atlasUV = i.uv * _AtlasScale + _AtlasOffsetFromInstance;
atlasUV.x = _Mirror ? (1.0 - atlasUV.x) : atlasUV.x;
```

这一步的收益：**打破重复感**。重复感一消失，大脑就会把一片草读成“许多株草”，体积感自然出现。

</details>

<details>
<summary><b>用 UV 的 V 方向做程序化 AO（一行代码的遮蔽）</b></summary>

草丛内部是暗的，根部是暗的。用 $v$（纵向 UV）或世界高度直接算出遮蔽因子：

```hlsl
float ao = lerp(_AOStrength, 1.0, saturate(i.uv.y * _AOFalloff));
// 再叠一点横向的暗边，模拟叶片重叠
float edgeAO = 1.0 - _EdgeDarken * pow(abs(i.uv.x * 2.0 - 1.0), 2.0);
col.rgb *= ao * edgeAO;
```

**这一条对“体积感”的提升经常比修改法线还明显**，因为人眼判断体积很大程度靠明暗层次而非精确着色。

</details>

<details>
<summary><b>实例级色彩变化</b></summary>

```hlsl
float3 tint = lerp(_TintA, _TintB, hash(instanceID));
tint *= lerp(0.85, 1.15, hash2(instanceID));   // 明度抖动
col.rgb *= tint;
```

再配合 `Light Probe` / LPPV 或每实例 SH，让每丛草接到的间接光略有不同，整片草就不会“一张图贴满地面”的感觉了。

</details>

---

## 四、视差与厚度（进阶，按需开）

<details>
<summary><b>单层视差：伪造“花瓣/叶片之间的深度”</b></summary>

对花朵、蕨类这种有明显前后层次的植被，可以用 alpha 或打包的通道当高度图，做一次 UV 偏移：

$$
\Delta uv = \frac{\mathbf{v}_{ts.xy}}{\mathbf{v}_{ts.z}} \cdot h \cdot s
$$

```hlsl
float h = tex2D(_MainTex, i.uv).a;                 // 用 alpha 当高度
float3 Vts = float3(dot(V, right), dot(V, up), dot(V, fwd));
float2 offset = (Vts.xy / max(Vts.z, 0.1)) * _Parallax * h;
float4 col = tex2D(_MainTex, i.uv + offset);
```

只做**一层**效果就已足够，多步 POM 在卡片上收益不大且容易破边。建议只给花、灌木开，草不要开。

</details>

<details>
<summary><b>Pixel Depth Offset / 深度写入（谨慎）</b></summary>

让多张卡片在深度上互相穿插，而不是靠排序硬碰硬。HDRP 有 `PixelDepthOffset`；URP 需要写 `SV_Depth`，会关闭 early-Z，**只建议在近景少量植被上用**。更实用的替代方案是 **alpha-to-coverage**：

```hlsl
// URP ShaderLab
AlphaToMask On
```

配合 MSAA 4x，边缘会呈现“半透的厚度”而不是硬切，极大削弱贴纸感，同时解决排序问题。

</details>

---

## 五、让风“吹出”体积

单张面片的体积感，很大一部分来自**运动**。让风的影响按高度加权，并且**带动法线一起动**：

$$
\mathbf{p}' = \mathbf{p} + \mathbf{A}\cdot \underbrace{\left(\frac{y}{h}\right)^{2}}_{\text{底部固定}} \cdot \sin\left(\omega t + \phi(x,z)\right)
$$

```hlsl
float sway = pow(saturate(posOS.y), 2.0);
float phase = dot(pivotWS.xz, float2(0.7, 0.3)) + _Time.y * _Speed;
float3 windOffset = _WindDir * (sin(phase) * _Amp * sway
                              + sin(phase * 2.3) * _Amp * 0.3 * sway);
posWS += windOffset;

// 关键：法线跟着偏，否则风一动就暴露平面
nBent = normalize(nBent + _WindDir * cos(phase) * _NormalSway * sway);
```

再给每丛草一个**相位差**（用实例 ID 或世界坐标），整片草就会“成波地动”，人眼立刻读出空间深度。这一条几乎没有成本，收益却极高。

---

## 六、阴影与 LOD

- **让草投影**：ShadowCaster pass 里做 alpha clip，投出的草影本身就在地面写入了植被的体积信息。用 dither/alpha-to-coverage 让影子边缘虚一点。
- **近实远虚**：近景用卡片簇（多张），中景切单张 Y-billboard，远景直接退化成地面贴图或超大 billboard。用 `LOD` 或距离淡入平滑切换。
- **密度换体积**：远处不要加数量，加尺寸 + 加深色调，保持覆盖率。

---

## 推荐组合（按算力分档）

| 档位 | 做法 | 额外成本 |
|---|---|---|
| **最低（移动端/大场景）** | Y-billboard + 弧面弯曲 + UV 底部 AO + 实例 tint | ≈0 |
| **标准（PC/主机）** | 上式 + **半球法线** + wrap 光照 + 透光项 + 风动带法线 + alpha-to-coverage | 极低 |
| **近景特写（花/灌木）** | 上式 + 卡片簇(3~5张) + 单层视差 + 自投影 | 中等 |
| **不推荐** | 纯 screen-aligned 单面片 + 平面法线 + 平面光照 | — |

---

## 一句话总结

> **体积感主要来自“法线的弯曲 + 底部的遮蔽 + 风的相位差”，而不来自多边形数量。** 单张贴图完全够用：几何上把面片弯成弧面并交叉成簇，着色上把面片法线换成半球弯曲法线、配 wrap 光照与透光，再叠上 UV 驱动的 AO 与实例级扰动，一张图也能做出能看的植被。

如果你告诉我目标平台（移动/PC）和渲染管线（URP/HDRP/Built-in），我可以直接给你一份完整可编译的 URP Shader（含 ShadowCaster/Caster pass）。
