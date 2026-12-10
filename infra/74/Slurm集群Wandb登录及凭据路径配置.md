# Slurm集群Wandb登录及凭据路径配置

## 🧑‍💻 User

slurm集群作业节点上怎么登录wandb，如何指定凭据存储路径

---
## 😀 默认助手 (7)

## 结论速览

在 Slurm 计算节点上，**不要依赖 `wandb login` 的交互式输入**；因为批量作业里没有人敲键盘，而且计算节点常常无法访问外网，命令会卡住，直到发生超时或 `EOFError`。应采用下面两种方式之一：

| 场景 | 做法 |
|---|---|
| 计算节点能访问外网 | 在**登录节点**执行一次 `wandb login`，凭据会写入 `~/.netrc`，计算节点复用（共享 home）；或在 sbatch 里 `export WANDB_API_KEY=...` |
| 计算节点不能访问外网 | `WANDB_MODE=offline` 跑完，再在登录节点用 `wandb sync` 上传 |

凭据存储路径（来自 wandb 源码 `wandb/sdk/lib/wbauth/wbnetrc.py` 的 `_get_netrc_file_path()`）：

- API Key 文件：默认为 `~/.netrc`（Windows 为 `~/_netrc`），**由环境变量 `NETRC` 覆盖**（新版 wandb）；老版本用 `WANDB_NETRC`。
- 全局 settings 文件：`~/.config/wandb/settings`，**由环境变量 `WANDB_CONFIG_DIR` 决定目录**。
- run 本地文件目录：`WANDB_DIR`；缓存：`WANDB_CACHE_DIR`。

---

## 一、三种登录方式（按集群情况选）

<details>
<summary><b>方式 A：在登录节点登录一次，计算节点复用（最省事）</b></summary>

```bash
# 在 login node（有外网）
wandb login                     # 粘贴 API Key
chmod 600 ~/.netrc              # 必须！权限过宽 python netrc 会拒绝读
wandb login --verify            # 验证 key 有效
```

之后计算节点只要 `$HOME` 是共享的（Slurm 默认 NFS/Lustre），`wandb` 会自动读同一个 `~/.netrc`。

验证计算节点能否连通（比直接 sbatch 排错快）：

```bash
srun -p <partition> -N1 --cpus-per-task=2 --pty bash -l
python -c "import wandb; print(wandb.login(verify=True))"
```
</details>

<details>
<summary><b>方式 B：用环境变量传 Key（适合 home 只读、多用户共享节点）</b></summary>

把 key 放在只有自己可读的文件里，在脚本中加载，**不要**把 key 明文写进 sbatch 提交给所有人看：

```bash
# ~/.wandb_env   (chmod 600)
export WANDB_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

```bash
# sbatch 脚本里
set -a; source "$HOME/.wandb_env"; set +a
# 或者用密钥管理系统：WANDB_API_KEY=$(vault kv get -field=key secret/wandb)
```

注意：`WANDB_API_KEY` 只在**进程内**生效，不会写入 `~/.netrc`。也可以 `wandb login --force "$WANDB_API_KEY"`（非交互，会写 netrc）。
</details>

<details>
<summary><b>方式 C：完全离线 + 事后同步（无外网分区必用）</b></summary>

```bash
# 计算节点：只写本地文件
export WANDB_MODE=offline
export WANDB_DIR="$PWD"          # wandb/offline-run-xxxx 落在这里
python train.py
```

```bash
# 登录节点：批量上传
wandb sync wandb/offline-run-20240101_120000-abc123
wandb sync --sync-all            # 或把 wandb/ 下所有 offline run 都推上去
```
</details>

---

## 二、指定凭据 / 配置存储路径

### 1. API Key 文件（`.netrc`）

```bash
# 新版 wandb（≥0.17/0.18 左右）：读 NETRC
export NETRC=/path/to/your/scratch/wandb/.netrc

# 老版本 wandb：读 WANDB_NETRC —— 建议两个都设，兼容不同环境
export WANDB_NETRC=/path/to/your/scratch/wandb/.netrc
```

`~/.netrc` 内容格式（`wandb login` 自动生成的就是这样，`machine` 是 host 的 netloc）：

```
machine api.wandb.ai
  login user
  password <你的API_KEY>

```

如果用自建/私有 W&B Server，`machine` 换成你的域名，例如 `machine wandb.mycorp.com`；同时设 `WANDB_BASE_URL=https://wandb.mycorp.com`。

> 手动创建时务必 `chmod 600`。Python 的 `netrc` 在 POSIX 上会对 group/other 可读的文件抛 `NetrcParseError`，wandb 只会打印一条 `Failed to read netrc file ...` 然后当作"未登录"。

### 2. 全局配置目录（`settings` 文件：base_url / entity / mode）

```bash
export WANDB_CONFIG_DIR=/path/to/your/scratch/wandb-config
# 对应文件：$WANDB_CONFIG_DIR/settings
```

```ini
[default]
base_url = https://wandb.mycorp.com
entity = my-team
project = my-proj
mode = online
```

注意：该目录如果**不可写**，`wandb login` / `wandb online|offline` 会报 `SaveSettingsError: Error updating settings at ...`；此时用 `WANDB_MODE` 等**环境变量**代替，环境变量优先级更高。

### 3. 运行文件与缓存（避免占满 home 配额）

```bash
export WANDB_DIR=$PWD              # wandb/ 目录位置（run 文件、offline 队列）
export WANDB_CACHE_DIR=/scratch/$USER/.cache/wandb
export WANDB_DATA_DIR=/scratch/$USER/.cache/wandb/data
```

`WANDB_DIR` 指到节点本地盘（如 `$TMPDIR`）会更快，但**作业结束前必须 sync**，否则数据随节点释放而丢失。

---

## 三、完整 sbatch 模板

```bash
#!/bin/bash
#SBATCH --job-name=wandb-test
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

# ---- 凭据：优先共享 home 的 .netrc；不可用时用专用文件 ----
export NETRC="$HOME/.netrc"
export WANDB_NETRC="$HOME/.netrc"          # 兼容老版本
export WANDB_CONFIG_DIR="$HOME/.config/wandb"

# ---- 若计算节点无外网，改这两行 ----
export WANDB_MODE=online                   # 或 offline
# export HTTPS_PROXY=http://proxy.mycorp.com:3128
# export NO_PROXY=localhost,127.0.0.1,.mycorp.com

# ---- run 文件位置 + 唯一命名（数组作业/多任务必备）----
export WANDB_DIR="$PWD"
export WANDB_NAME="exp-${SLURM_JOB_ID}"
export WANDB_RUN_ID="${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID:-0}"
export WANDB_RESUME=allow
export WANDB_GROUP="sweep-$(date +%Y%m%d)"
export WANDB_SILENT=false

# 非交互式兜底（防止任何 prompt 挂死节点）
export WANDB__SERVICE_WAIT=300

srun python train.py
```

如果使用离线模式，在脚本末尾（或下一个登录节点作业里）：

```bash
wandb sync --sync-all
```

---

## 四、常见问题对照表

| 现象 | 原因 / 处理 |
|---|---|
| `wandb: ERROR Unable to find API key` / 卡在 `wandb: (1) Create an account` | 在 sbatch 里调用了 `login` 交互流程。改用 `WANDB_API_KEY` 或预置 `.netrc` |
| `Failed to read netrc file ... access too open` | `chmod 600 ~/.netrc` |
| `Permission denied: ~/.config/wandb/settings` / home 只读 | 设 `WANDB_CONFIG_DIR=/scratch/$USER/wandb-cfg`，或用纯环境变量（`WANDB_MODE`、`WANDB_BASE_URL`、`WANDB_ENTITY`） |
| 作业开始后长时间 `wandb: Network error (ConnectionError), retrying...` | 计算节点无出网/无 DNS/缺代理。检查 `curl -I https://api.wandb.ai`，或改 `WANDB_MODE=offline` |
| 数组作业 run 互相覆盖 | 用 `$SLURM_ARRAY_TASK_ID` 拼 `WANDB_NAME`/`WANDB_RUN_ID`，配 `WANDB_RESUME=allow` |
| 多个进程/`torchrun` 每个 rank 都 init | 只在 `rank==0` 初始化，或 `wandb.init(..., group=..., job_type=...)` 分主从 |
| 想彻底关闭 wandb | `export WANDB_MODE=disabled` |

---

## 五、最小可用检查清单

```bash
# 计算节点内一次性自检
srun --pty bash -l -c '
  echo "NETRC=$NETRC  cfg=$WANDB_CONFIG_DIR  mode=$WANDB_MODE"
  ls -l ~/.netrc 2>/dev/null
  curl -sS -o /dev/null -w "wandb api: %{http_code}\n" https://api.wandb.ai
  python -c "import wandb; print(wandb.login(verify=True))"
'
```

四项都通过，sbatch 里基本不会再因凭据问题失败。

> 版本提示：`NETRC` 与 `WANDB_NETRC` 的差异取决于 wandb 版本（新版走 `NETRC`，旧版走 `WANDB_NETRC`，最新源码见 `wandb/sdk/lib/wbauth/wbnetrc.py`）。同时设置两者最稳妥；`WANDB_CONFIG_DIR`、`WANDB_DIR`、`WANDB_CACHE_DIR` 的语义在各版本一致。

---
## 🧑‍💻 User

slurm遇到要现场编译flashattention2的情况怎么办

---
## 😀 默认助手 (7)

## 核心原则：把「编译」和「使用」拆开

FlashAttention-2（下称 FA2）是**带 CUDA 扩展的源码包**，`pip install flash-attn` 在无预编译 wheel 时会现场执行 nvcc 编译，整个过程需要 **20–60 分钟、10–60 GB 内存、数 GB 磁盘**。如果放进每个 GPU 作业里重复执行，就会出现以下问题：

- 占用 GPU 时间等待编译（GPU 全程空转）；
- 计算节点无外网，导致访问 GitHub 或 PyPI 超时；
- 多个 array task 同时开始编译，共享 NFS 上的文件竞争严重，I/O 直接卡住；
- 作业 timeout 被编译耗完，`--time` 不够。

**因此正确做法是：在相同工具链的环境里编译一次，把 wheel 或编译缓存放到共享存储上，之后所有作业只做「安装」甚至只做「加载」。**

---

## 一、方案选择（按推荐度排序）

| 方案 | 适用 | 优点 | 代价 |
|---|---|---|---|
| **A. 离线预编译 wheel，放进共享 wheelhouse** | 绝大多数情况 | 作业启动 0 编译、可复现、可版本固化 | 需要一次性 build job |
| **B. 独立 CPU build job（产出 wheel）** | 方案 A 的具体实施 | 不占 GPU，可重跑 | 一次 ~30–60 min |
| **C. 交互式 `srun --pty` 手工 build** | 调试、试参数 | 即时排错 | 人工介入 |
| **D. Apptainer/Singularity 镜像内已装好** | 集群支持容器 | 彻底摆脱环境漂移 | 镜像体积大 |
| **E. 作业内编译 + 幂等 + 锁 + 缓存** | 实在没办法 | 无额外流程 | 慢，且容易踩坑 |
| **F. 不编译：改用 SDPA / xformers / 官方 release wheel** | 只需要“快一点的 attention” | 零编译 | 功能/精度上有差异 |

> 先问一句：**真的需要 FA2 吗？** PyTorch ≥2.1 的 `F.scaled_dot_product_attention`（SDPA）在 A100/H100 上会自动选用 Flash/mem-efficient kernel，transformers 里写 `attn_implementation="sdpa"` 就够用，性能与 FA2 差距通常 <10%。这一步能省掉整个编译流程。

---

## 二、方案 B：独立 build job 产出可复用 wheel（推荐）

<details>
<summary><b>编译作业脚本（关键注释全部标出）</b></summary>

```bash
#!/bin/bash
#SBATCH --job-name=build-fa2
#SBATCH --partition=cpu              # 纯 CPU 分区即可，编译不需要 GPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G                    # 小内存是 OOM 首因，别省
#SBATCH --time=02:00:00
#SBATCH --output=build-fa2-%j.log

set -euo pipefail

# ---------- 1. 工具链必须与运行时完全一致 ----------
module purge
module load cuda/12.4 gcc/12 python/3.10    # 换成你集群的 module 名
source /scratch/$USER/venvs/fa2/bin/activate # 环境里必须已装好对应 torch
python - <<'PY'
import torch; print("torch", torch.__version__, "cuda", torch.version.cuda)
PY

# ---------- 2. 所有易写目录都指向共享 scratch，避免 home 配额 ----------
export SCRATCH=/scratch/$USER
export TMPDIR=$SCRATCH/tmp;                 mkdir -p "$TMPDIR"
export TORCH_EXTENSIONS_DIR=$SCRATCH/torch_ext/fa2-cu124-torch240
export CCACHE_DIR=$SCRATCH/ccache;          mkdir -p "$CCACHE_DIR"
export CCACHE_MAXSIZE=20G
export WHEELHOUSE=$SCRATCH/wheels;          mkdir -p "$WHEELHOUSE"
export PATH="$(dirname "$(which nvcc)"):$PATH"

# ---------- 3. 编译参数 ----------
export CUDA_HOME=$(dirname "$(dirname "$(which nvcc)")")
export MAX_JOBS=${SLURM_CPUS_PER_TASK}   # 绝对不能超过 --cpus-per-task，否则被 cgroup 限流后极慢
export NVCC_THREADS=2                    # 每个 nvcc 内部并行编译多架构
export FLASH_ATTENTION_FORCE_BUILD=TRUE  # 关键！禁止去 GitHub 下预编译 wheel（离线必设）
export FLASH_ATTN_CUDA_ARCHS="80;90"     # A100(sm80)+H100(sm90)；只跑一种就写一种，能省一半时间
# export NVCC_PREPEND_FLAGS="-ccbin $(which g++) -allow-unsupported-compiler"  # 遇到 nvcc 版本报错时用

# ---------- 4. 幂等：已有 wheel 直接退出 ----------
FA_VER=2.6.3
if ls "$WHEELHOUSE"/flash_attn-"$FA_VER"*.whl >/dev/null 2>&1; then
    echo "[skip] wheel already exists"; exit 0
fi

# ---------- 5. 只编译，不安装 ----------
#   --no-build-isolation : 关键！否则 pip 会新建隔离环境并试图联网下 torch
#   --no-deps            : 别把 torch 一起拉进来
python -m pip wheel "flash-attn==$FA_VER" \
      --no-build-isolation --no-deps --no-cache-dir \
      -w "$WHEELHOUSE"

ls -lh "$WHEELHOUSE"/flash_attn-*.whl
```
</details>

<details>
<summary><b>业务作业里只是“装 wheel”，秒级完成</b></summary>

```bash
#SBATCH --dependency=afterok:<build_job_id>   # 用依赖串起来，别让作业抢跑

export WHEELHOUSE=/scratch/$USER/wheels
python -m pip install --no-deps --no-index \
       --find-links="$WHEELHOUSE" "flash-attn==2.6.3"

python -c "import flash_attn, torch; print(flash_attn.__version__)"
```

或者更干净：**装一次到共享 venv，所有作业只 `source activate`**，连 pip 都不跑。
</details>

---

## 三、关键环境变量（凭记忆列全，按需求设）

| 变量 | 作用 | 建议值 |
|---|---|---|
| `MAX_JOBS` | ninja 并行编译进程数 | `= $SLURM_CPUS_PER_TASK`（别超） |
| `NVCC_THREADS` | 单个 nvcc 内部多架构并行 | `2` |
| `FLASH_ATTN_CUDA_ARCHS` | FA2 专用，指定目标架构 | 如 `"80;90"` 或 `"89"` |
| `TORCH_CUDA_ARCH_LIST` | 通用 PyTorch 扩展架构 | 与上面保持一致 |
| `FLASH_ATTENTION_FORCE_BUILD` | 强制本地编译，跳过下载预编译 wheel | `TRUE`（离线必设） |
| `CUDA_HOME` | nvcc 根目录 | `$(dirname $(dirname $(which nvcc)))` |
| `--no-build-isolation` | 复用现有 torch，不联网 | 必加 |
| `TORCH_EXTENSIONS_DIR` | 编译中间产物目录，可增量复用 | 指向 scratch |
| `CCACHE_DIR` + PATH 中有 `ccache` | 二次编译加速（5–10×） | `$SCRATCH/ccache` |
| `NVCC_PREPEND_FLAGS` | 追加 nvcc 参数 | `-ccbin ...`、`-allow-unsupported-compiler` |
| `TMPDIR` | 临时文件位置 | 节点本地盘或 scratch |

**架构对照**：A100=`80`，A10/A40=`86`，L40S/4090/L4=`89`，H100=`90`，V100=`70`（**FA2 不支持 sm70/75**，V100 只能用 FA1 或 SDPA）。

---

## 四、方案 E：万不得已必须“作业内现场编译”，加三道保险

<details>
<summary><b>幂等 + 文件锁 + wheel 缓存（array job 必读）</b></summary>

```bash
build_fa2_if_needed () {
  local VER=2.6.3
  local WH=/scratch/$USER/wheels
  local LOCK=/scratch/$USER/wheels/.fa2-build.lock
  mkdir -p "$WH"

  # 快路径：已装就返回
  python -c "import flash_attn, sys; sys.exit(0 if flash_attn.__version__=='$VER' else 1)" 2>/dev/null && return 0

  # 慢路径：抢锁，只有一个 task 真正编译，其余等待
  exec 9>"$LOCK"
  flock 9
  python -c "import flash_attn" 2>/dev/null || {
      if ls "$WH"/flash_attn-"$VER"*.whl >/dev/null 2>&1; then
          python -m pip install --no-deps --no-index --find-links="$WH" "flash-attn==$VER"
      else
          export MAX_JOBS=$SLURM_CPUS_PER_TASK NVCC_THREADS=2
          export FLASH_ATTENTION_FORCE_BUILD=TRUE
          export FLASH_ATTN_CUDA_ARCHS=$($SCRATCH/scripts/gpu_archs.sh)   # 从 scontrol/partition 推断
          export TMPDIR=${SLURM_TMPDIR:-/tmp} TORCH_EXTENSIONS_DIR=$WH/.ext
          python -m pip wheel "flash-attn==$VER" --no-build-isolation --no-deps -w "$WH"
          python -m pip install --no-deps --no-index --find-links="$WH" "flash-attn==$VER"
      fi
  }
  flock -u 9
}
build_fa2_if_needed
```

注意 `flock` 要放在**共享文件系统**上（`/scratch`），NFS 上 `flock` 多数可用；如果集群 NFS 不支持，改用「目录 mkdir 原子创建」做锁。
</details>

<details>
<summary><b>异构 GPU 分区（同队列混 A100/H100）怎么一次编好</b></summary>

```bash
export FLASH_ATTN_CUDA_ARCHS="80;90"
# 或按队列查询后动态生成：
scontrol show node $(squeue -h -o %N -j $SLURM_JOB_ID) | grep -o 'Gres=gpu:[a-z0-9]*' | sort -u
```
代价是编译时间翻倍；若集群按 GPU 型号分了队列，**按队列分别编一份 wheel**（`flash_attn-...-sm80.whl`）更划算。
</details>

---

## 五、容器方案（集群有 Apptainer 时最省心）

```bash
# 登录节点一次性拉取（有网）
apptainer pull /scratch/$USER/images/fa2.sif docker://nvcr.io/nvidia/pytorch:24.07-py3
apptainer exec --nv /scratch/$USER/images/fa2.sif python -c "import flash_attn"

# 作业里
srun apptainer exec --nv --bind /scratch:/scratch /scratch/$USER/images/fa2.sif python train.py
```
好处是**镜像一旦构建完成，所有节点行为一致**，不再受 module 版本、`nvcc` 是否在 PATH 影响。缺点：镜像要与集群驱动版本兼容（`nvidia-smi` 的 CUDA 版本 ≥ 镜像 CUDA 版本）。

---

## 六、常见报错 → 处置对照

| 报错 / 现象 | 原因 | 处置 |
|---|---|---|
| 卡在 `Downloading ...whl` 然后 timeout | setup.py 尝试拉 GitHub 预编译 wheel | `FLASH_ATTENTION_FORCE_BUILD=TRUE` |
| `No module named torch`（build 阶段） | pip build isolation 新环境 | `--no-build-isolation` |
| `nvcc: command not found` | batch 里没加载 module | 在脚本开头显式 `module load cuda/...`，并 `export CUDA_HOME=...` |
| `nvcc fatal: unsupported GNU version` | 宿主 gcc 太新（如 gcc13 + CUDA11.8） | `module load gcc/11` 或 `NVCC_PREPEND_FLAGS="-allow-unsupported-compiler"` |
| `Killed` / `c++: fatal error: Killed` | 并行 nvcc 吃爆内存 | 降 `MAX_JOBS`（≤8），加 `--mem=64G` |
| 编译 3 小时还没完 | `MAX_JOBS` 超了 cgroup 限制被反复限流 | `MAX_JOBS=$SLURM_CPUS_PER_TASK` |
| `No space left on device` | home 配额；`/tmp` 小 | `TMPDIR`、`TORCH_EXTENSIONS_DIR` 指 scratch |
| `undefined symbol` / import 崩溃 | wheel 与运行时 torch/CUDA 不匹配 | 严格记录 `torch.__version__`、`torch.version.cuda`、`python -V`，按这三元组归档 wheel |
| `RuntimeError: no kernel image is available` | 只编了 sm80 却在 H100 上跑 | 加架构 `FLASH_ATTN_CUDA_ARCHS="80;90"` |
| array job 集体超时 | N 个 task 同时编译 | `flock` + wheelhouse，或拆成独立 build job + `--dependency` |

---

## 七、落地建议（一句话版）

1. **优先不编译**：先试 `attn_implementation="sdpa"`；
2. 必须 FA2 → **提交一个 CPU build job，`FLASH_ATTENTION_FORCE_BUILD=TRUE` + `--no-build-isolation` + 按队列设 `FLASH_ATTN_CUDA_ARCHS`，产出 wheel 到 `/scratch/.../wheels`**；
3. 业务作业 `--dependency=afterok` + `pip install --no-index --find-links=...`，或直接共享 venv；
4. 把 `torch版本 / CUDA版本 / python版本 / 架构` 写进 wheel 文件名，避免“换了 module 又踩一次”。
