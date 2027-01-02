# diffusers.js的WebGPU加速机制

## 🧑‍💻 User

diffusers.js怎么通过wgpu用到ai加速硬件？还是用不了只能用向量硬算

---
## 😀 默认助手 (7)

先说结论：**`diffusers.js` 本身完全不碰 wgpu/WebGPU API**。它把推理甩给一个改版 ONNX Runtime Web（`@aislamov/onnxruntime-web64`，ORT 1.16.0 的 fork），在浏览器里只传一句 `executionProviders: ['webgpu']`。因此：

- 能走到的"AI 加速硬件"**只有 GPU**（经 D3D12 / Metal / Vulkan 的普通 shader core），不是 NPU，也基本没用上 tensor core 那类专用算力；
- 确实会**按算子节点回退到 WASM CPU**，而且 CFG、scheduler 那套数学是在 JS 里 CPU 硬算的；
- 没有 WebGPU 时**不会静默降级**，创建 session 时直接抛错；Node 端默认就是 `['cpu']`，纯 CPU。

<details>
<summary><b>展开：调用链与源码证据（diffusers.js → ORT 1.16 → WebGPU）</b></summary>

**1. 后端选择**（`dakenf/diffusers.js` 的 `src/backends/index.ts`）：

```ts
const onnxSessionOptions = isNode
  ? { executionProviders: ['cpu'], executionMode: 'parallel' }
  : { executionProviders: ['webgpu'] }
```

`StableDiffusionPipeline.fromPretrained()` 用 `loadModel()` 依次创建 unet / text_encoder / vae_encoder / vae_decoder 四个 session，`Session.create(model, weights, weightsName, config)` **不传自定义 options**，所以就是上面这套默认值，没有 graph capture、没有 IO binding。

**2. ORT 1.16 里 `'webgpu'` 是什么**：在这个版本 `session-options.ts` 里映射为 `epName = 'JS'`，即 JSEP（TypeScript 写执行提供者、**运行时生成 WGSL compute shader**）。其 `WebGpuBackend.initialize()`（v1.16.0 源码）：

```ts
if (!navigator.gpu) throw new Error('WebGpuBackend: WebGPU is not available.');
const adapter = await navigator.gpu.requestAdapter();          // 不传 powerPreference，由浏览器自己挑
if (!adapter) throw new Error('WebGpuBackend: Failed to get GPU adapter.');
const deviceDescriptor = { requiredLimits: { /* 取 adapter.limits 的最大值 */ } };
if (adapter.features.has('timestamp-query-inside-passes')) { /* 只额外请求这一项 */ }
this.device = await adapter.requestDevice(deviceDescriptor);
```

注意它**没请求 `shader-f16`**，也没有 `subgroups`/`subgroupMatrix`——f32 普通 WGSL 核，和 "Tensor Core 加速" 无关。每个支持的 ONNX 算子编译/缓存成一条 compute pipeline，buffer 留在 GPU 上，`session.run()` 输入上传、输出下载回 CPU。

**3. "wgpu" 在哪一层**：`navigator.gpu` 往下由浏览器实现翻译成原生图形 API——Chrome/Edge 是 Dawn → D3D12（Win）/ Metal（macOS）/ Vulkan（Linux、Android）；**Firefox 和 Deno 才是用 Rust 的 wgpu**；Safari 是 WebKit 自己的实现 → Metal。所以"wgpu"字面上只对 Firefox/Deno 成立，JS 库这边只认 `navigator.gpu`。

**4. fork 的由来**（作者对 microsoft/onnxruntime 的 PR）：
- [#16749 `[js/web] wasm64 build support with >4gb memory`](https://github.com/microsoft/onnxruntime/pull/16749)：包名里的 "web64" 指 **wasm64 内存 >4GB**，用来装 fp32 SD 的权重（HF 模型 main 分支：UNet 1.75 GB、text encoder 682 MB、VAE 约 230 MB，共 ~2.6 GB），跟 GPU 加速无关；
- 顺手补了他跑 SD 需要的 WebGPU 算子核并修 bug：[LayerNorm/InstanceNormalization + 把 `maxBufferSize` 提到 adapter 上限（WebGPU 默认才 256MB，会分配失败）](https://github.com/microsoft/onnxruntime/pull/16830)、[Gather](https://github.com/microsoft/onnxruntime/pull/16855)、[ConvTranspose typo](https://github.com/microsoft/onnxruntime/pull/16884)、[Gemm opset 13](https://github.com/microsoft/onnxruntime/pull/16936)、[Expand](https://github.com/microsoft/onnxruntime/pull/16829)。

其中 #16936 的描述直接印证了下面的"按节点回退"行为：*"It was falling back to CPU provider as CPU has it for 13"*。

</details>

<details>
<summary><b>展开：哪些是 GPU、哪些其实是 CPU"向量硬算"</b></summary>

**会回退到 CPU 的部分：**
- WebGPU EP 没有对应 kernel 的算子节点 → 由同一个 session 里的 WASM CPU EP 跑（ORT 的图切分机制），作者上述 PR 就是在补 SD 会用到的那些回退到 CPU 的节点；
- 每步 `unet.run()` 之后：CFG 合并 `uncond + (text - uncond) * guidance`、`scheduler.step()`（PNDM/DDIM 的 latent 加减乘）、`randomNormalTensor`、tokenizer —— 全是 `@xenova/transformers` 的 Tensor 在 **JS / CPU 浮点数组**上做的（`src/pipelines/StableDiffusionPipeline.ts`、`PipelineBase.ts`）；
- 每步的 latent 要 CPU→GPU 上传（CFG 时翻倍为 2 份）、结果再 GPU→CPU 下载，diffusers.js 没用 `preferredOutputLocation: 'gpu-buffer'` 把它留在 GPU（ORT WebGPU 的 IO binding 能力是后来版本才有的）。

**没有 WebGPU 时：** 不会自动退回 CPU，直接在创建 session 时抛 `WebGpuBackend: WebGPU is not available.` / `Failed to get GPU adapter.`（新版 ORT 文案是 `WebGPU is not supported in current environment`）。README 也写明 GPU 版模型缺 CUDA/DML/WebGPU 会加载失败，无 GPU 要用 `{ revision: 'cpu' }`（这改变的是下载哪套模型文件，浏览器里执行后端仍是 webgpu）。

**Node / Electron：**
- Node 下 `Session.create` 走 `onnxruntime-node` 的原生 CPU EP（`executionMode: 'parallel'`，MLAS SIMD/多线程）——纯 CPU 向量硬算，但比 JS 算快得多；1.16 时代的 `onnxruntime-node` 还没有 CUDA/DML 预编译包（README 里作者也在等），**新版 onnxruntime-node 才带 DirectML（Windows）/ CUDA（Linux）预编译包**；
- 坑：`isNode` 判断是 `process?.release?.name === 'node'`，在 **打开 nodeIntegration 的 Electron 渲染进程里也为 true**，于是明明 Chromium 有 WebGPU，也被分到 `['cpu']` 分支。

</details>

### 各场景实际跑在哪

| 场景 | 实际执行 |
| --- | --- |
| 浏览器 + 有 WebGPU（https/localhost） | CLIP / UNet / VAE 主要算子在 GPU（f32 WGSL）；不支持的算子节点回退 WASM CPU；CFG/scheduler 在 JS CPU |
| 浏览器 + 没有 WebGPU | 创建 session 直接抛错，不存在自动 CPU 模式 |
| Node（默认） | 原生 ORT CPU EP，多线程 CPU |
| Node 想要真加速 | 换新版 `onnxruntime-node` 并传 `['dml']` / `['cuda']`（需自己改 `src/backends/index.ts` 或另写调用） |
| Electron 渲染进程 | 若 `process` 存在 → 被当 Node → CPU |

### 所以"用不了 AI 加速"吗？

- **能用 GPU**：只要浏览器有 WebGPU，模型主体确实在 GPU 上跑；但这个 2023 年的 1.16 JSEP fork 只有 f32、无 f16 / subgroup matrix / graph capture / IO binding，性能远达不到原生 CUDA/DirectML/CoreML 级别，属于"能用，但别指望 AI 加速器级吞吐"。
- **用不了 NPU**：WebGPU 拿不到 NPU/ANE；要 NPU 得走 WebNN（`navigator.ml`，ORT 有 `webnn` EP），但 diffusers.js 没用。
- 想要今天真正可用的加速：浏览器换用当前版本 `onnxruntime-web/webgpu`（或 `@huggingface/transformers` v3，支持 fp16、subgroup matrix、graph capture）配 fp16/LCM/SD-turbo 模型；Node/Electron 主进程换新版 `onnxruntime-node` 上 DirectML/CUDA（或 OpenVINO/CoreML 原生）。`diffusers.js` 本身自 2023-11 起基本停更，且强依赖 fork 的 wasm64 与 `externalWeights` 私有接口，想保留它而换新 ORT 并不只是改一行依赖的事。
