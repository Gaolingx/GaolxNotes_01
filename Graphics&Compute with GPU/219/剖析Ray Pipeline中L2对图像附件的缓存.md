# 剖析Ray Pipeline中L2对图像附件的缓存

## 🧑‍💻 User

做ray pipeline时候，image和attachment这类在gmem和tex cache里的，我不清楚l2能不能cache住
怎么profile？

---
## 😀 默认助手 (7)

# 先把问题拆成三个，别混在一起

你这句话里其实混了三个能独立回答的问题：

| 问题 | 判据 |
|---|---|
| A. L2 **现在**有没有缓存住 | 命中率 + DRAM 字节数 |
| B. L2 **有没有能力**装下（容量/冲突/相干性） | 容量扫描 / 布局扰动实验 |
| C. 缓存住**值不值得** | DRAM 吞吐是否已接近峰值 |

很多人只测 A，然后拿 A 去推断 B，这是最常见的错误。A=0% 可能是容量不够，也可能只是被 BVH 遍历冲刷了，也可能你根本没到那个边界。

---

# 0. 先确认几件事

- **API 是什么？** CUDA/OptiX 走 `ncu`；D3D12/Vulkan 走 Nsight Graphics（NVIDIA）、RGP（AMD）或 PIX（DX12）。后两者的 counter 名字完全不同，但方法论一样。
- **L2 到底多大**：不要背数字，直接读。
  ```bash
  nvidia-smi --query-gpu=name --format=csv
  # 或写 10 行 CUDA: cudaGetDeviceProperties
  #   prop.l2CacheSize
  #   prop.persistingL2CacheMaxSize
  #   prop.accessPolicyMaxWindowSize
  ```
- **各代差异巨大**：A100 40MB / H100 50MB / RTX 4090(AD102) 72MB / RTX 3090(GA102) 只有 **6MB**。同一个 G-buffer 在 4090 上能装下，在 3090/2080 上完全装不下。先确认你的目标卡。

---

# 1. 快速分诊：三行指标定性

```bash
# 先看你的架构上这些 counter 叫什么
ncu --query-metrics | grep -E '^lts__t_sectors_srcunit|^lts__t_sector.*hit_rate'

ncu --kernel-name regex:ray --launch-skip 20 --launch-count 1 \
  --metrics \
lts__t_sectors_srcunit_tex_op_read.sum,\
lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum,\
lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum,\
lts__t_sectors_op_read.sum,lts__t_sectors_op_read_lookup_hit.sum,\
dram__bytes_read.sum,dram__bytes_write.sum,\
lts__throughput.avg.pct_of_peak_sustained_elapsed,\
dram__throughput.avg.pct_of_peak_sustained_elapsed \
  ./your_app
```

或者直接看图表分区，更省事：

```bash
ncu --set detailed --section MemoryWorkloadAnalysis_Tables ./your_app
```

它会把 hit rate **按 request source 拆开**（L1TEX read / write、其他 SM 单元等）——这正是你要的“image/attachment 走 tex 路径的那部分到底有没有命中”。

**读法：**

| 现象 | 结论 |
|---|---|
| `srcunit_tex` 命中率低，但 `dram__throughput` 已 80%+ | L2 装不下也无所谓，你已经是带宽墙。别优化缓存，降字节数（压缩格式、half、tile 重用） |
| 命中率低，DRAM 吞吐只有 30% | 真问题：延迟或冲刷。看下面第 3、4 节 |
| 命中率高，但 `lts__throughput` 接近 100% | 瓶颈是 L2 带宽本身，不是容量。加 L1/共享内存复用，或减少 sector 数 |

**注意用 `dram__bytes_read.sum` 交叉验证**，不要只信 hit rate。用“申请字节数 vs DRAM 实际字节数”的比值，比 hit rate 更能说明问题，也不受 sector 粒度统计口径影响。

---

# 2. 关键陷阱：`ncu` 默认会 flush cache

这是测 L2 最常导致误判的地方。

- 默认 `--cache-control all`：**每次 replay pass 前清空所有 cache**。所以你测到的是“冷缓存”，一个跨帧稳定存在的 G-buffer 会被测成 0 命中。
- 改成 `--cache-control none` 才是稳态，但多个 pass 之间会互相污染，指标要少取（≤4 个 metric，最好单 pass 跑完）。
- 想要帧级真实行为：`--replay-mode application`（慢很多，但序列正确），或者干脆降低负担——先 `nsys` 确认该 kernel 是不是瓶颈，再决定要不要上 `ncu`。

<!-- 用一句话记住：默认 ncu 回答的是"从冷缓存开始"，你的问题是"稳态下能不能留住"。 -->

---

# 3. 判断“装不装得下”：容量扫描 + 布局扰动

**实验 1 — 容量扫描（最直接的证据）**

固定 ray 数、固定访问模式，只把 G-buffer 的分辨率从很小扫到很大，每档记一组：

$$\text{working set} = W \times H \times 4\text{B} \times N_{\text{attachments}}$$

画 `hit_rate` 和 `DRAM bytes` 对 working set 的曲线。**曲线拐点 ≈ 你的有效容量**。如果拐点远小于 `l2CacheSize`，那就不是容量问题，是下面两条。

**实验 2 — 冲突 miss（很多人漏掉）**

L2 是组相联 + 哈希，不是全相联。把 image 的 stride 加个 `+1` 个像素（或 pad 到非 2 的幂），命中率若跳变 → 就是 set conflict。ray pipeline 里 attachment 常用 2 的幂宽高，这个坑很常见。

**实验 3 — 是谁在冲掉谁**

你的 BVH 遍历同样在吃 L2。用 A/B 隔离：

- 把 G-buffer 读取全部改成常量/程序化（保留遍历）→ 看 traversal 独占总 L2 sector 的比例
- 或者临时给 BVH 加 `.L2::evict_first` hint，看 image 命中率是否回升

如果 BVH 是元凶，结论不是“L2 装不下图片”，而是“L2 被别的流量挤掉了”——解法完全不同（预排序 ray、clusters、或者给 BVH 加 evict_first）。

---

# 4. 判断“留住有没有用”：干预实验

这比单纯测命中率更能定因果。四个梯度干预，从弱到强：

```cuda
// (a) 读：走非相干纹理路径，吃 L1/tex + L2
__ldg(&img[i]);
// PTX: ld.global.nc.b32

// (b) 流式：标记为"用完就丢"，减少对 L2 的污染
__ldcs(&img[i]);          // ld.global.cs
// 写 attachment 时尤其值得试：
__stcs(&att[i], v);       // st.global.cs

// (c) 显式 L2 驻留策略（sm_80+，PTX 7.4+）
//   ld.global.L2::evict_last / .L2::evict_first
//   createpolicy + applypolicy

// (d) 硬留驻：CUDA access policy window，把 G-buffer 钉在 L2
cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, bytes);
cudaStreamAttrValue attr;
attr.accessPolicyWindow.base_ptr  = gbuf;
attr.accessPolicyWindow.num_bytes = bytes;   // ≤ accessPolicyMaxWindowSize
attr.accessPolicyWindow.hitRatio  = 1.0f;
attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
```

**判据矩阵：**

| `evict_first` 给写 / `persisting` 给读 之后 | 结论 |
|---|---|
| DRAM bytes 明显降、命中率明显升 | 是容量问题，且能解 → 上驻留/流式标记，或减 working set |
| 基本没变，DRAM 吞吐仍高 | 你在 DRAM 带宽墙上，L2 优化到顶了 |
| 命中率升了但 kernel 没变快 | 说明延迟不是瓶颈，别追了；回到 B（装得下≠有意义） |

**还有一个零成本实验**：把 kernel 连跑两遍（同一帧数据、第二遍 launch 规模极小），只看第二遍的 `dram__bytes_read`。掉到近零 = 完整装进 L2 了。这是“能不能装下”最干净的答案，不受 replay/cache-control 干扰。

---

# 5. Ray pipeline 特有的两个坑

1. **“texture cache” 是每 SM 私有的，聚合容量不等于可用容量。**
   现代 NVIDIA 上它和 L1 是同一块（约 128–256KB/SM，可 carveout 配置）。100 个 SM × 128KB 看着有 12MB，但**不相干 ray 没有跨 SM 复用**，实际有效容量只有单 SM 那 128KB。所以 incoherent ray 的“texture cache 命中率”低是结构性的，不是你写错了。→ 想改善只能提高**warp 内空间相干性**（ray sorting / packetization / tile 化），指标看 `l1tex__t_sectors_per_request`（sector 数 / request 数，越高越发散）。
2. **写 attachment 的副作用被严重低估。**
   全屏 G-buffer 写会**主动驱逐**你刚读进来的颜色/纹理。先量 `lts__t_sectors_op_write` 占总 sector 的比例。如果写占比很高，先给写加 `.cs` / evict_first，往往比重排读路径收益大得多。

---

# 6. 三个常见误读

<details>
<summary>展开看看你中了哪个</summary>

- **“命中率 30% 就是坏事”** —— 不一定。如果那是 3 遍复用中的第 1 遍，理论最高就是 66%。先算**可能的上限**（复用次数），再判断实际值好不好。
- **“L2 大就能提升”** —— 大 L2 只对**有复用**的数据有效。一次性流式读的 attachment，L2 再大也只增加污染。
- **“sector 粒度不重要”** —— L2 是 32B sector / 128B line。4×4 像素的 tile 读法如果每行只用到 1 个 sector，你的有效容量直接除以 4。用 `l1tex__t_sectors` 系列确认每次请求实际拉了多少 sector，再谈容量。

</details>

---

**一句话建议**：先跑第 1 节的三行 `ncu`，用 `dram__bytes_read` vs 申请字节数定性；只有确认“命中率低 **且** DRAM 吞吐不满”时，才值得进第 3、4 节的容量/干预实验。如果 `dram__throughput` 已经 80%+，那这个问题对你当前性能没有价值。

如果你告诉我具体 API（CUDA 裸写 / OptiX / D3D12 / Vulkan）、卡型号、以及 attachment 的尺寸和格式，我可以把指标列表和实验脚本写得更具体。
