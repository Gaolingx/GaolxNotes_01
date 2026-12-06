# flash attn2编译失败排查

## 🧑‍💻 User

flashattn2 编译安装 pip提示hint: Build failures usually indicate a problem with the package or the build environmen
环境：sm110（b300）

---
## 😀 默认助手 (7)

## 结论先行

你贴的这句 `hint: Build failures usually indicate a problem with the package or the build environment.` 是 **pip 的通用结尾提示，没有任何信息量**。真正的错误在它上面几十行（`error:` / `nvcc fatal` / `RuntimeError` / `Killed`）。

对 **B300 + flash-attn2** 这个组合，90% 是下面三种情况之一：

1. **torch 是 cu13 版本 → 拼出来的 wheel 名在 GitHub 上不存在 → 静默回退到源码编译 → 编译失败**（最常见，尤其在 B300 配套的 CUDA 13 环境里）
2. **nvcc 版本太老**，不认识 sm_100f / sm_110，`NONE of the requested CUDA architectures are supported`
3. **ninja 并行把内存吃爆**，进程被 OOM kill（exit code 137，日志里只有一行 `Killed`）

而且更根本的一点：**FlashAttention-2 官方只声明支持 Ampere / Ada / Hopper**（见 README），Blackwell 想跑好应该用 **FA4（`flash-attn-4`，CuTeDSL，明确写了支持 Hopper + Blackwell）**。FA2 在 B300 上"能编过"是附带能力，不是主路径。

---

## 一、先花 10 秒确认你的环境（这步不能跳）

```bash
python -c "import torch;print(torch.__version__, torch.version.cuda);print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0));print('cxx11abi=', torch._C._GLIBCXX_USE_CXX11_ABI)"
nvcc -V | tail -2
python -c "import ninja;print(ninja.__version__)"    # 没有就先 pip install ninja
gcc --version | head -1
```

关于你说的 "sm110"：需要区分一下 —

| 你看到的 | 含义 | 对应设置 |
|---|---|---|
| capability `(10, 0)` / `(10, 3)` | Blackwell / Blackwell Ultra（B300 属于 10.x 家族） | arch `100`（新 nvcc 会自动用 family 版 `compute_100f`，一个 cubin 覆盖 100/103） |
| capability `(11, 0)` | 上游 `setup.py` 里明确写着：110 是 **Thor**（CUDA 12.9 叫 sm_101，CUDA 13.0 起改名 sm_110） | arch `110`，**必须 CUDA ≥ 13.0** |

上游 `flash-attention/setup.py` 里这段逻辑是硬编码的：

```python
def cuda_archs() -> str:
    return os.getenv("FLASH_ATTN_CUDA_ARCHS", "80;90;100;110;120").split(";")
# ...
# Thor rename: 12.9 uses sm_101; 13.0+ uses sm_110
if "110" in archs:
    if bare_metal_version >= Version("13.0"):
        cc_flag += ["-gencode", "arch=compute_110f,code=sm_110"]
    else:
        cc_flag += ["-gencode", "arch=compute_101,code=sm_101"]
```

**两个关键坑：**

- 控制 arch 的是 **`FLASH_ATTN_CUDA_ARCHS`**，不是 `TORCH_CUDA_ARCH_LIST`！很多人 `export TORCH_CUDA_ARCH_LIST=10.0` 完全没用，因为 setup.py 是显式传 `-gencode` 的。
- 如果 nvcc 太老，一个 arch 都匹配不上，会直接抛 `RuntimeError: None of the requested CUDA architectures [...] are supported by CUDA x.y`。

---

## 二、方案 A（首选）：装官方预编译 wheel，彻底不编译

FA2 v2.8.3.post2 的 release 资产我查了，**只有 cu12 的 wheel**（`torch2.4` ~ `torch2.8`，`cp39`~`cp313`，`cxx11abi` TRUE/FALSE）。`pip install` 时的自动下载逻辑是：

```python
# torch.version.cuda 决定 cu 版本号：11→11.8, 12→12.3, 其它(cu13)→13.0
wheel_filename = f"flash_attn-{ver}+cu{cuda_version}torch{torch_version}cxx11abi{cxx11_abi}-{py}-{py}-{platform}.whl"
```

所以 **torch 是 cu13 或 torch 版本不在 2.4~2.8 之间时，URL 一定 404**，日志里会出现：

```
Guessing wheel URL: https://github.com/.../flash_attn-2.8.3.post2+cu13torch2.9...
Precompiled wheel not found. Building from source...
```

看到这句就是它了。**先确认你的 torch 是 cu12 还是 cu13 版本**（`torch.version.cuda`）；如果是 cu13，要么换 cu12 的 torch，要么走方案 B/C。

### 手动拿 wheel（推荐，稳）

先算出你该用的文件名：

```bash
python - <<'PY'
import re, sys, torch
maj = int(torch.version.cuda.split('.')[0])
cu = {11: '11', 12: '12'}.get(maj, '13')
tv = re.match(r'\d+\.\d+', torch.__version__).group(0)
abi = str(torch._C._GLIBCXX_USE_CXX11_ABI).upper()
py = f"cp{sys.version_info.major}{sys.version_info.minor}"
ver = "2.8.3.post2"
print(f"flash_attn-{ver}+cu{cu}torch{tv}cxx11abi{abi}-{py}-{py}-linux_x86_64.whl")
PY
```

然后自己去 release 页面对一下名字（`https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3.post2`），用浏览器/`wget -c`（国内建议挂代理或镜像）下好，再本地安装——**不要用 pip 的 build 流程去猜 URL**：

```bash
pip uninstall -y flash-attn
pip install --no-deps ./flash_attn-2.8.3.post2+cu12torch2.8cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
python -c "import flash_attn, torch;q=torch.randn(2,128,8,64,device='cuda',dtype=torch.bfloat16);print(flash_attn.flash_attn_func(q,q,q).shape)"
```

> cxx11abi 必须和 torch 一致（`TRUE`/`FALSE`），否则 import 时报 `undefined symbol: _ZN2at...`。

---

<details>
<summary>三、方案 B：确实要源码编译（正确姿势，含 OOM 与 gcc 问题）</summary>

```bash
# 1) 工具链对齐
export CUDA_HOME=/usr/local/cuda-13.0        # 必须是带 nvcc 的 toolkit，不是只有 runtime
export PATH=$CUDA_HOME/bin:$PATH
export CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13   # CUDA 12.x 建议 gcc 11~13；torch≥2.13 要 C++20
nvcc -V

# 2) arch 只编你要的，省一半以上时间（变量名是 FLASH_ATTN_CUDA_ARCHS！）
export FLASH_ATTN_CUDA_ARCHS="100"      # B300(10.x)；capability 报 11.0 才写 110，且需 CUDA>=13.0

# 3) 控制并行，防 OOM（每线程峰值约 5GB）
export MAX_JOBS=8
export NVCC_THREADS=4

# 4) 关掉 build isolation（官方要求），保留日志
pip install flash-attn==2.8.3.post2 --no-build-isolation --no-cache-dir -v 2>&1 | tee fa2_build.log
```

几个必须知道的点：

- **必须 `--no-build-isolation`**，否则 pip 会在隔离环境里装一个干净的 torch（甚至 CPU 版）。
- FA2 的 wheel 猜测逻辑**只在 `bdist_wheel` 阶段生效**；`FLASH_ATTENTION_FORCE_BUILD=TRUE` 是强制源码编译，别误设。
- 2.8.x 的 `NinjaBuildExtension` 已经会按「CPU 核数 / 2」和「可用内存 / (5GB × NVCC_THREADS)」自动算 `MAX_JOBS`；**老版本没有这个逻辑，这是老版本 B300 机器上炸 build 的主因**。所以你显式设 `MAX_JOBS` 更保险。
- 判断是不是被 OOM 杀了：`echo $?` 是 `137`，或日志里出现 `Killed signal terminated program cc1plus` / `ninja: build stopped`。
- 完整编译 FA2 大概要 **3GB~8GB 磁盘 + 数十 GB 峰值内存**，A100 时代 64 核跑 3~5 分钟，B300 上因为新 arch 一般更久。
- 编译成功后**用 `FLASH_ATTN_CUDA_ARCHS` 里的 PTX 兜底**：setup.py 会给最新 arch 额外加 `arch=compute_XXX,code=compute_XXX`，所以以后换同家族卡不至于「no kernel image is available」。

</details>

---

## 四、方案 C（B300 上真正该走的路）：FA4 / FA3

README 现在的官方说法：

> **FlashAttention-4 (CuTeDSL)** — optimized for **Hopper and Blackwell GPUs (e.g. H100, B200)**

```bash
pip install flash-attn-4                 # CUDA 12.9 / 13.x 环境
pip install "flash-attn-4[cu13]"         # CUDA 13 上推荐，性能最好
```

```python
from flash_attn.cute import flash_attn_func
out = flash_attn_func(q, k, v, causal=True)
```

- FA4 是 CuTeDSL 实现，**运行时 JIT 生成 sm100/sm103 的 kernel**，不依赖 nvcc 提前编 sm110 这种"未来 arch"，这正好绕开你现在的痛点。
- **FA3（`hopper/`）只支持 sm90（H100/H800），B300 上不要装**，装了也是编不过或跑不起来。
- 如果下游框架（vLLM / sglang / transformers / Liger 等）硬依赖 `flash_attn` 这个 import 名，那就只能留在 FA2；此时优先用 NGC 的 `nvcr.io/nvidia/pytorch:2x.xx-py3` 容器（B300 配套镜像里通常已带适配好的 flash-attn），不要在裸机上死磕编译。

---

<details>
<summary>五、报错 → 原因速查表</summary>

| 日志关键字 | 真实原因 | 处理 |
|---|---|---|
| `Guessing wheel URL ...` + `Precompiled wheel not found. Building from source...` | torch 的 cu/版本组合没有对应 wheel（cu13 必现） | 换 cu12 torch，或手动下 wheel（方案 A） |
| `RuntimeError: None of the requested CUDA architectures [...] are supported by CUDA x.y` | nvcc 太老，或 `FLASH_ATTN_CUDA_ARCHS` 里写了 nvcc 不认识的 arch | 升 toolkit；B300 要 CUDA ≥ 12.8（用 `100f` 建议 ≥ 12.9） |
| `nvcc fatal : Unsupported gpu architecture 'compute_110'` | 想编 110 但 CUDA < 13.0 | 升 CUDA 13，或确认卡其实是 10.x 改用 `100` |
| `Killed` / exit code `137` / `cc1plus: fatal error` | 内存不够，ninja 并行太多 | `MAX_JOBS=4 NVCC_THREADS=2` |
| `cuda_runtime.h: No such file` / `nvcc not found` | 装的是 runtime 不是 toolkit，或 `CUDA_HOME` 指错 | 装 `cuda-toolkit`（devel），对齐 torch 的 CUDA 版本 |
| `ModuleNotFoundError: No module named 'torch'` | build isolation 拉了个干净环境 | 加 `--no-build-isolation` |
| `undefined symbol: _ZN2at...` / `_ZN3c10...` | cxx11abi 不匹配 / torch 版本不匹配 | 换对应 `cxx11abiTRUE/FALSE` 的 wheel |
| 安装成功但 `RuntimeError: FlashAttention only supports Ampere GPUs or newer` 或 `no kernel image is available` | wheel/cubin 里没有你卡的 SASS，且没 PTX 可 JIT | 用含 100f 的新 wheel，或源码编译时带 PTX |
| `cute/...` `C++20` `bit-field default initializer` 一类编译错误 | gcc 太老 / C++ 标准不对（torch≥2.13 强制 C++20） | 换 gcc 13/14，重装 |

</details>

<details>
<summary>六、把真正的错误抓出来（贴给我也行）</summary>

```bash
pip install flash-attn --no-build-isolation -v 2>&1 | tee fa2_build.log

grep -nE "Guessing wheel URL|Precompiled wheel|nvcc fatal|error:|Error |fatal:|Killed|RuntimeError|Unsupported" fa2_build.log | head -60
```

如果日志里出现 `subprocess-exited-with-error` 之后紧跟一行 `exit code: 1`，**往上找第一个 `error:`（不是最后一个）**，那才是根因。把这 30~60 行贴出来，我可以直接判断是 arch / 工具链 / 内存 哪一类。

</details>

**一句话建议**：B300 上不要跟 FA2 的源码编译较劲 —— 先确认 `torch.version.cuda` 是不是 cu13（如果是，这就是你失败的根因），然后要么手动下 cu12 wheel，要么直接 `pip install flash-attn-4`（Blackwell 原生支持）。
