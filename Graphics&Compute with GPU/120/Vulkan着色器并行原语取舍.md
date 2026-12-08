# Vulkan着色器并行原语取舍

## 🧑‍💻 User

写vk cs的算子 可以有意的注意下合理运用groupshared/subgroup/waveop啥的，为什么

---
## 😀 默认助手 (7)

# Vulkan Compute 算子：`shared` / `subgroup` / wave 级原语的用法与取舍

先给结论，再上代码。

| 数据作用域 | 手段 | 典型延迟 | 需不需要 `barrier()` |
|---|---|---|---|
| 同一个 lane | 寄存器 | 0 | 否 |
| 同一个 subgroup 内跨 lane | `subgroupAdd` / `subgroupShuffle` / `subgroupBallot` | 与 ALU 同级（几 cycle） | **否**（隐式同步） |
| 跨 subgroup、同一 workgroup | `shared` + `barrier()` | 约 20–30 cycle + barrier 开销 | **是** |
| 跨 workgroup | L2 / global + 多 pass 或 cooperative | 数百 cycle | 否（但需要多次 dispatch） |

核心取舍只有一句话：**能用寄存器就不用 subgroup，能用 subgroup 就不用 `shared`；`shared` 用来做“复用/换位”，不用来当“中转站”。**

---

## 0. 前置：三件事必须先确认

```glsl
#version 460
// Vulkan 1.1（SPIR-V 1.3）里 subgroup 已是 core；target-env 是 vulkan1.0 时才需要下面这些
#extension GL_KHR_shader_subgroup_basic      : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot     : require
#extension GL_KHR_shader_subgroup_shuffle    : require
```

1. **不要硬编码 32。** NVIDIA 是 32；AMD RDNA 可能报 32 或 64；Intel Xe 8/16/32；Mali Valhall 16；Adreno 64/128。全部用 `gl_SubgroupSize`、`gl_SubgroupInvocationID`、`gl_SubgroupID`、`gl_NumSubgroups`，或者用 `VK_EXT_subgroup_size_control` 在 pipeline 创建时**强制**一个尺寸（`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`），这样 `subgroupAdd` 的代价才可预测。
2. **`gl_SubgroupSize` 不是常量表达式**，不能拿来当 `shared` 数组长度。数组按 `gl_WorkGroupSize` 或最大值（如 32/64）开。
3. **`local_size_x` 尽量取 64 的倍数**，这样 wave32 / wave64 都不会出现半个 subgroup，`gl_NumSubgroups` 的语义也一致。

---

## 1. 元素级算子（ReLU / GELU / 量化）：**故意什么都不用**

```glsl
#version 460
layout(local_size_x = 256) in;

layout(set = 0, binding = 0, std430) readonly buffer In  { vec4 x[]; };
layout(set = 0, binding = 1, std430)          buffer Out { vec4 y[]; };
layout(push_constant) uniform PC { uint vecCount; } pc;   // n 已按 4 对齐，尾部单独一个 kernel

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < pc.vecCount) {
        vec4 v = x[i];                       // 一条 128-bit load，而不是四条 32-bit
        y[i] = vec4(max(v.x, 0.0f), max(v.y, 0.0f),
                    max(v.z, 0.0f), max(v.w, 0.0f));
    }
}
```

**为什么这里必须什么都不用：**

- 数据**只读一次**。走 `shared` 的话代价变成：global load → shared store → `barrier()` → shared load，一次访问变成四次 + 一次全 workgroup 同步。这是纯粹的负优化。
- 没有跨 lane 通信需求，`subgroupAdd` 之类没有语义。
- 唯一的“优化点”是**访存宽度和合并访问**：用 `vec4`（或 `uvec4`/`float4` 打包 fp16/量化值）、让相邻 lane 读相邻地址、让 dispatch 的 $x$ 维连续。这才是元素级算子的性能来源。
- 如果算子能融合（比如 `bias + GELU + quantize`），**融合比任何并行原语都值钱**：省掉一次 global round-trip 就是省掉上百 cycle。

> 反模式警告：我见过很多“为了用上 groupshared 而用 groupshared”的写法——先把输入搬进 `shared`，再原地算，再搬出去。除了增加代码和 barrier，什么都没变。

---

## 2. 归约（sum/max）：subgroup 打第一级，`shared` 只打第二级

```glsl
#version 460
layout(local_size_x = 256) in;

layout(set = 0, binding = 0, std430) readonly buffer Src { float v[];   };
layout(set = 0, binding = 1, std430)          buffer Dst { float outv[]; };
layout(push_constant) uniform PC { uint n; uint outIndex; } pc;

shared float sWarp[gl_WorkGroupSize.x];   // 只有前 gl_NumSubgroups 个被用到

void main() {
    const uint tid  = gl_LocalInvocationID.x;
    const uint lane = gl_SubgroupInvocationID;
    const uint wid  = gl_SubgroupID;

    // ① 寄存器级：grid-stride 累加，把全局访存压到"每线程一次"
    float acc = 0.0f;
    for (uint i = gl_GlobalInvocationID.x; i < pc.n;
         i += gl_NumWorkGroups.x * gl_WorkGroupSize.x)
        acc += v[i];

    // ② 第一级：warp 内 shuffle 归约，零 barrier、零 shared
    acc = subgroupAdd(acc);

    // ③ 第二级：每个 subgroup 的 leader 写一格 shared，一次 barrier
    if (lane == 0u) sWarp[wid] = acc;
    barrier();
    if (wid == 0u) {
        float w = (lane < gl_NumSubgroups) ? sWarp[lane] : 0.0f;
        w = subgroupAdd(w);
        if (lane == 0u) outv[pc.outIndex] = w;   // 或 atomicAdd 做单 pass 归约
    }
}
```

**为什么这么切分（这是最值得记住的一点）：**

- 纯 `shared` 归约，$N=256$ 需要 $\log_2 256 = 8$ 轮 `barrier()`。每轮 barrier 意味着整个 workgroup 串行对齐、编译器必须把 live value 刷出寄存器。8 轮 barrier 的代价远大于归约本身。
- 改成“subgroup 先归约”后，barrier 数量从 8 变成 **1**，剩下的 $\log_2(\text{wave})$ 步走 shuffle，在 NVIDIA 上就是几条 `SHFL` 指令，延迟接近 ALU。
- `shared` 在这里并没有被取消，而是退化成**跨 subgroup 的唯一通道**——这是它唯一不可替代的职能。

> 注意 `barrier()` 覆盖 `shared` 的可见性；但对 SSBO/global 它只等价于 group 作用域，跨 workgroup 的可见性得靠多 dispatch 或其他同步手段。

---

## 3. Softmax（按行）：**一个 subgroup 一行**是最优默认解

```glsl
#version 460
layout(local_size_x = 256) in;

layout(set = 0, binding = 0, std430) readonly buffer Src { float x[]; };
layout(set = 0, binding = 1, std430)          buffer Dst { float y[]; };
layout(push_constant) uniform PC { uint rows; uint cols; } pc;

void main() {
    const uint lane = gl_SubgroupInvocationID;
    const uint sgsz = gl_SubgroupSize;
    const uint row  = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;

    // ★ 关键：row 由 subgroup 决定 ⇒ 这个分支是 subgroup-uniform 的，安全
    if (row >= pc.rows) return;

    const uint base = row * pc.cols;

    // pass 1: 行最大值
    float m = -INFINITY;
    for (uint c = lane; c < pc.cols; c += sgsz) m = max(m, x[base + c]);
    m = subgroupMax(m);

    // pass 2: 分母
    float s = 0.0f;
    for (uint c = lane; c < pc.cols; c += sgsz) s += exp(x[base + c] - m);
    s = subgroupAdd(s);

    // pass 3: 归一化写出
    const float inv = 1.0f / s;
    for (uint c = lane; c < pc.cols; c += sgsz)
        y[base + c] = exp(x[base + c] - m) * inv;
}
```

**为什么是 subgroup-per-row 而不是 workgroup-per-row：**

- 行内归约是**纯 warp 内通信**，正好命中 subgroup 的甜点：一次 `subgroupMax` + 一次 `subgroupAdd`，**一次 barrier 都不需要**，也没有 `shared` 容量压力。
- 若一个 workgroup 处理一行（比如 256 线程扫一行），你就要两次 `shared` 归约 + 两次 barrier，且 GPU 上大量 workgroup 只有 256 元素可做，占用率被浪费。
- 一个 subgroup 一行还能天然把 `shared` 省下来给别的东西用。

**进阶写法（按行长度选）：**

| 行长度 `cols` | 推荐 |
|---|---|
| $\le$ subgroup 大小 | `subgroupClusteredMax/Add(v, 16)` 把 subgroup 切成多段，一个 subgroup 处理多行，减少 dispatch 浪费 |
| 约等于 subgroup 大小 × 4~16 | 上面的循环 + 寄存器缓存（把 `x[base+c]` 存进局部数组，避免三次 global 读，只留 L2/寄存器） |
| 远大于 subgroup 大小 | 上述循环 + **online softmax**（$m,s$ 递推合并，只读一遍输入）：先每 lane 维护 $m_i, s_i$，最后 $M=\text{subgroupMax}(m_i)$、$S=\text{subgroupAdd}(s_i e^{m_i-M})$ |
| 需要比一个 subgroup 更多并行度 | 退回 workgroup-per-row + 第 2 节的两级归约 |

---

## 4. LayerNorm / RMSNorm：把 `subgroupBroadcastFirst` 用在“单点计算”上

```glsl
void main() {
    const uint lane = gl_SubgroupInvocationID, sgsz = gl_SubgroupSize;
    const uint row  = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
    if (row >= pc.rows) return;
    const uint base = row * pc.cols;

    float ss = 0.0f;
    for (uint c = lane; c < pc.cols; c += sgsz) { float t = x[base + c]; ss += t * t; }
    float mean = subgroupAdd(ss) / float(pc.cols);
    float rstd = inversesqrt(mean + pc.eps);

    for (uint c = lane; c < pc.cols; c += sgsz)
        y[base + c] = (x[base + c] - mean) * rstd * w[c] + b[c];   // w/b 走常量或 __constant
}
```

- `subgroupAdd` 的返回值**在所有 lane 上都有效**，所以 `mean / rstd` 天然广播，**不需要** `subgroupBroadcastFirst`、也不需要 `shared`。
- `subgroupBroadcastFirst` 真正该用的场景是：**只有 lane 0 做了计算**（例如从 push constant 推一个循环边界、或者单人 `subgroupElect()` 里算了 scale 系数），这时用 `subgroupBroadcastFirst(v)` 广播比“写 `shared` + barrier + 读”便宜一个数量级。
- 上面这种“每 lane 只读 1/chunk 列”的形式，权重 `w[c]` 会重复读，若 `w` 小就放 `shared` 一次（因为它是**多次复用**的，这是 `shared` 的正当用法），若大就走 `__constant`/L2。

---

## 5. GEMM：`shared` 的主场，但要注意它到底在买什么

```glsl
#version 460
layout(local_size_x = 16, local_size_y = 16) in;   // 一个 workgroup 一个 16×16 输出 tile

layout(set=0, binding=0, std430) readonly buffer A { float a[]; };
layout(set=0, binding=1, std430) readonly buffer B { float b[]; };
layout(set=0, binding=2, std430)          buffer C { float c[]; };
layout(push_constant) uniform PC { uint M, N, K; } pc;

shared float As[16][17];    // ★ +1 列填充：避免 (16k) stride 造成的 bank conflict
shared float Bs[16][17];

void main() {
    const uint tx = gl_LocalInvocationID.x, ty = gl_LocalInvocationID.y;
    const uint row = gl_WorkGroupID.y * 16u + ty;
    const uint col = gl_WorkGroupID.x * 16u + tx;

    float acc = 0.0f;
    for (uint k0 = 0; k0 < pc.K; k0 += 16u) {
        As[ty][tx] = (row < pc.M && k0 + tx < pc.K) ? a[row * pc.K + k0 + tx] : 0.0f;
        Bs[ty][tx] = (k0 + ty < pc.K && col < pc.N) ? b[(k0 + ty) * pc.N + col] : 0.0f;
        barrier();
        for (uint k = 0; k < 16u; ++k) acc = fma(As[ty][k], Bs[k][tx], acc);
        barrier();            // ★ 必须有：防止下一轮 store 覆盖本轮还在被读的数据
    }
    if (row < pc.M && col < pc.N) c[row * pc.N + col] = acc;
}
```

**为什么 GEMM 必须要 `shared`（而元素级算子不需要）：**

- 全局访存量从 $O(MNK)$ 降到 $O(MNK/T)$（$T$ 是 tile 边长）。算术密度从 $O(1)$ 升到 $O(T)$，这是把 kernel 从 memory-bound 拉成 compute-bound 的唯一手段。
- 它还顺手解决了**合并访问 / 转置**问题：`As[ty][tx]` 这种“按行写、按列读”，以及 transpose kernel 的 32×32 tile + `shared` 换位，都是 `shared` 的正确用途。
- 两个 barrier 是**结构性必需**，不是浪费。这也是为什么 tile 越大越好——barrier 数按 $K/T$ 走，$T$ 翻倍则 barrier 减半。

**为什么这里不该手写 `subgroupShuffleXor` 做外积：** 手写 warp 级 MMA 在 Vulkan 上性价比很低。现代做法是 cooperative matrix：

```glsl
#extension GL_KHR_cooperative_matrix : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>         tA;
coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>         tB;
coopmat<float,     gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> tC;

coopMatLoad(tA, &As[0][0], 17, gl_CooperativeMatrixLayoutRowMajor);
coopMatLoad(tB, &Bs[0][0], 17, gl_CooperativeMatrixLayoutRowMajor);
coopMatMulAdd(tA, tB, tC);     // 旧名 coopMatMMA，KHR 定稿为 coopMatMulAdd
```

这时 `shared` 依然在（喂 tile 用），但真正的计算被下沉到 tensor core / XMX / Matrix Core，**subgroup 语义由实现来解释**，你不要自己 shuffle。这才是 wave 级原语在 matmul 上的“正确形态”。

---

## 6. Scan / prefix sum：`subgroupInclusiveAdd` 把链式依赖砍掉

```glsl
shared float sTotal[64];   // 每 subgroup 一个
shared float sBase[64];    // 每 subgroup 的 exclusive 偏移

void main() {
    const uint lane = gl_SubgroupInvocationID, wid = gl_SubgroupID;

    float x = load(gl_GlobalInvocationID.x);        // 无元素时取 0

    float inc = subgroupInclusiveAdd(x);            // ★ 一条指令完成 warp 内 scan
    if (lane == gl_SubgroupSize - 1u) sTotal[wid] = inc;
    barrier();

    if (wid == 0u) {                                // 只让 subgroup 0 扫 subgroup 总数
        float t = (lane < gl_NumSubgroups) ? sTotal[lane] : 0.0f;
        float p = subgroupInclusiveAdd(t);
        if (lane < gl_NumSubgroups) sBase[lane] = p - t;   // exclusive
    }
    barrier();

    store(gl_GlobalInvocationID.x, inc - x + sBase[wid]);
}
```

**为什么值得：** 传统 shared 版 scan 是 $\log_2 N$ 轮 barrier，且每轮有真数据依赖；`subgroupInclusiveAdd` 把 warp 内的 $\log_2 32$ 轮压缩成一条硬件原语（AMD 上是 DPP/`v_add`），把 barrier 压到 **2 轮**，而且这两轮是**块内**的、没有串行依赖链。

**跨 workgroup 的 scan**（decoupled lookback）是另一个话题：那里靠的是 global flag + `atomic` + subgroup 内的 peek/aggregate 循环，`shared` 只用来缓存本 group 的 aggregate。

---

## 7. 流压缩 / TopK / 直方图：`ballot` 把“每元素一次原子”变成“每 subgroup 一次”

```glsl
void main() {
    const uint lane = gl_SubgroupInvocationID, wid = gl_SubgroupID;
    const uint i = gl_GlobalInvocationID.x;

    bool keep = (i < pc.n) && predicate(i);
    float v   = keep ? src[i] : 0.0f;

    uvec4 ballot = subgroupBallot(keep);            // 一个 64-bit mask（≤64 lane）
    uint  rank   = subgroupBallotExclusiveBitCount(ballot);   // 本 lane 之前保留了几个
    uint  cnt    = subgroupBallotBitCount(ballot);            // 本 subgroup 共保留几个

    if (lane == gl_SubgroupSize - 1u) sTotal[wid] = cnt;
    barrier();
    if (wid == 0u) {                                // 块内 subgroup 计数做一次小 scan
        uint t = (lane < gl_NumSubgroups) ? sTotal[lane] : 0u;
        uint p = subgroupInclusiveAdd(t);
        sBase[lane] = p - t;
    }
    barrier();

    if (keep) out[pc.globalBase + sBase[wid] + rank] = v;
}
```

**为什么：** 朴素写法是每个元素 `atomicAdd(counter, 1)`，在几百万元素上原子单元直接被打爆。`ballot` 版本让**每个 subgroup 只有一次全局原子**（甚至可以用 decoupled lookback 完全去掉），并且 `popc`/`ffs` 是单周期指令，`subgroupBallotFindLSB` 迭代 mask 也是 TopK/稀疏的常用手法。

同类技巧：`subgroupElect()` 选一个 lane 做单点副作用（写 barrier flag、发起 prefetch），比 `if (lane == 0)` 更能保证编译器知道这是 uniform 的 leader 选择。

---

<details>
<summary><b>踩坑清单（点开）：非一致控制流、bank conflict、确定性、占用率</b></summary>

### A. 非一致控制流是最大的坑

Spec 要求 subgroup 原语在 **subgroup-uniform** 的执行点调用；如果在 divergent 分支里调用，结果未定义（不是“对活跃 lane 生效”这么友好）。

```glsl
// ✗ 错：不同 lane 走不同路径
if (v[i] > 0.0) { s = subgroupAdd(s); }

// ✓ 对：先把 inactive lane 的值置单位元，再统一归约
float c = (v[i] > 0.0) ? v[i] : 0.0;
s = subgroupAdd(c);
```

`barrier()` 同理，**必须在 workgroup-uniform 控制流里**。`if (tid < 128) { ... barrier(); }` 是非法写法。这正是“`shared` 不如 subgroup”的另一面：subgroup 只要 subgroup-uniform 就够了，约束更松。

### B. `shared` bank conflict

- 32 个 bank × 4B。二维数组按 `[TILE][TILE+1]` 填充是最便宜的解法。
- `vec4` 访问是 128-bit，横跨 4 个 bank，stride 不是 4 的倍数时会冲突。
- `shared` 里的 `vec4` 要 16B 对齐；声明成 `shared float s[4*N]` 再 `vec4` 重解释是 UB 风险来源，用 `shared vec4 sv[N]`。

### C. 占用率 / 容量

`shared` 是按 workgroup 分配的，`maxComputeSharedMemorySize` 常见 32KB（AMD）或 48KB（NVIDIA）。GEMM tile 32×33×2×4B ≈ 8.4KB，就只剩 3–4 个 workgroup 驻留。**`shared` 用多少，直接决定 occupancy 上限**，所以元素级算子用 `shared` 往往是“用占用率换不存在的好处”。

### D. 数值确定性

`subgroupAdd` 是**树形归约**，顺序与硬件 wave 大小相关。所以：同硬件同 shape 结果稳定，但**跨厂商/跨 wave 大小不保证 bit-exact**，也和你 CPU 上的顺序求和不一样。如果测试要求 bit-exact，要么固定 `subgroupSize`（`VK_EXT_subgroup_size_control`）+ 固定 workgroup，要么放弃 subgroup 用固定顺序的 `shared` 树。

### E. 其他

- fp16 / bf16 走 `GL_EXT_shader_explicit_arithmetic_types_float16` + `VK_KHR_shader_subgroup_extended_types`；int8 GEMM 优先 `GL_EXT_shader_integer_dot_product`（`dotPacked4x8AccSatEXT`）而不是手写 shuffle。
- `restrict` / `readonly` / `writeonly` / `const` 修饰 SSBO 能显著改善 codegen（尤其 `restrict` 让编译器敢重排 load）。
- 每个 subgroup 只有一次 `shared` 写时（leader-only），别忘了 `barrier()` 前不要提前 `return`。
- 用 `glslangValidator -V --target-env vulkan1.3` + `spirv-val` + validation layer 过一遍；subgroup 相关的 UB 大多 validation 抓不到，得靠 `--target-env` 和实际硬件多跑几家。

</details>

---

## 8. 决策流程（写新算子时照这个走）

```text
1. 这个算子需要跨 lane 通信吗？
   └─ 不需要 → 只优化访存宽度/合并访问。别碰 shared，别碰 subgroup。
2. 通信只在 32/64 lane 内吗（行归约、scan、压缩、选主）？
   └─ 是 → subgroup 原语，零 barrier。行长度不够就 subgroupClustered*。
3. 需要跨 subgroup 但仍在 workgroup 内吗（大 tile、两级归约）？
   └─ 是 → shared + 最少 barrier；典型配方 = "subgroup 归约 → leader 写一格 shared → 1 次 barrier → subgroup 0 收尾"。
4. 数据要被复用 ≥2 次，或者需要换位/转置/转置式访问吗？
   └─ 是 → 这才是 shared 的正当理由（GEMM、transpose、卷积 im2col）；注意 padding 和 occupancy。
5. GEMM 类密集矩阵乘？
   └─ 直接上 KHR_cooperative_matrix，别手写 shuffle。
6. 需要跨 workgroup 通信吗？
   └─ 拆成多 dispatch / decoupled lookback / cooperative matrix 之外的 persistent kernel。
```

一句话总结取舍逻辑：**`shared` 买的是“复用”和“跨 subgroup 通道”，代价是容量 + barrier；subgroup 原语买的是“零 barrier 的寄存器级通信”，代价是作用域只有 32/64 lane 且必须 subgroup-uniform。** 每次想写 `shared` 之前先问一句“这个数据我读几次？”，答案是一次就说明你不需要它。
