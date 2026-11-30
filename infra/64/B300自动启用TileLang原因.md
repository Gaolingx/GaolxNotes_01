# B300自动启用TileLang原因

## 🧑‍💻 User

flash linear attention 为什么b300会自动启动tilelang？
在4090上还是triton backend

---
## 😀 默认助手 (7)

我会先查看 FLA 仓库中真正负责选择后端的代码，让回答基于实际实现，而非推测。

`fla/backends.py` 正是选择后端的逻辑所在，我先把它读进来。

递归树内容太大，只能整行返回，不便分页阅读；我改为直接枚举相关目录。

我把 FLA 的派发源码（`fla/backends.py` 及各 op 的 `backends/`）逐个读了，结论比较明确：**FLA 里根本没有"B300 → 自动开 tilelang"这条硬件白名单**，你在 B300 上看到的 tilelang 几乎可以肯定是走了 **FlashQLA**——一个用 TileLang 写成的第三方 GDN 后端，而它在 4090 上会被显式的架构校验挡掉。

## 一、结论先行

| 你在 B300 上看到的 | 实际是什么 | 4090 为什么没有 |
|---|---|---|
| 日志 `[FLA Backend] chunk_gated_delta_rule -> flash_qla`，trace 里全是 TileLang kernel | `FlashQLABackend`（QwenLM 出品，**内核用 TileLang 写**） | 校验器直接拒绝："FlashQLA requires NVIDIA SM90, SM100/SM103 or SM120"，SM89 不在白名单 |
| 日志 `-> tilelang`（很少见，主要 KDA 反向） | FLA 自带的 `TileLangBackend` | 取决于 `tilelang` 是否装好 + 是否有可用 `nvcc` |

就是说：**tilelang 只是被 FlashQLA 当编译器用**，不是 FLA 把它打开了。

## 二、派发机制（`fla/backends.py`）

每个 op 有一个 `BackendRegistry`，按 `priority` 升序逐个尝试（数值越小越优先），三个条件全过才用：

```python
# 1) available：能 import + 有可用 nvcc
def is_available(cls): ...          # find_spec(package_name)
# 2) enabled：环境变量 / default_enable
def is_enabled(self): return os.environ.get(self.env_var, "1" if self.default_enable else "0") != "0"
# 3) verify：这个 shape/dtype/卡型能不能跑
```

`chunk_gated_delta_rule` 的注册表长这样：

<details>
<summary>优先级与默认状态（`fla/ops/gated_delta_rule/backends/flash_qla.py`）</summary>

```python
@register(chunk_gated_delta_rule)
class FlashQLABackend(BaseBackend):
    backend_type = "flash_qla"
    package_name = "flash_qla"
    env_var      = "FLA_FLASH_QLA"
    default_enable = True
    priority     = 3          # ← 比 tilelang(5) 还优先
    ...
def chunk_gated_delta_rule_verifier(self, ...):
    if not (IS_NVIDIA_HOPPER or IS_NVIDIA_SM100 or IS_NVIDIA_SM120):
        return False, "FlashQLA requires NVIDIA SM90, SM100/SM103 or SM120"
```
</details>

`flash_qla → tilelang(5) → Triton（装饰器包住的原始实现）`。Triton 永远是最后的兜底，所以"没命中就走 Triton"是设计如此，不是降级。

## 三、为什么 B300 命中、4090 不命中（关键一行代码）

`fla/utils/hardware.py`：

```python
IS_NVIDIA_SM100 = (IS_NVIDIA and torch.cuda.get_device_capability()[0] == 10)
IS_NVIDIA_SM120 = (IS_NVIDIA and torch.cuda.get_device_capability() == (12, 0))
```

- **B300 = SM103**，`capability[0] == 10` → 被算进 `IS_NVIDIA_SM100` 家族。FlashQLA 官方明确支持 SM90 / **SM100 / SM103** / SM120 / SM121。
- **4090 = SM89**，三个标志全 False → verifier 返回 False，日志打一行 `rejected: FlashQLA requires ...` 然后落回 Triton。

顺带一个反直觉的点：`IS_NVIDIA_HOPPER` 只匹配 `major == 9` 或名字含 `"NVIDIA H"`，**B300 是 False**。而 FLA 自带的 tilelang 注册（`parallel_attn_fwd/bwd`、`chunk_bwd_dqkwg`）恰恰写的是：

```python
default_enable=IS_NVIDIA_HOPPER and TRITON_ABOVE_3_4_0   # Hopper 上 Triton 3.4+ 回归的 workaround,见 #640
```

所以在 B300 和 4090 上，**这两个 op 默认都不用 tilelang**，想用必须 `FLA_TILELANG=1`。唯一"默认开启"的是 KDA 的 `chunk_kda_bwd_wy_dqkg_fused`（没写 `default_enable` → 继承 `True`），它才跟卡型无关、只看 tilelang+nvcc 是否可用。

## 四、B300 上有时又变回 Triton，也是正常的

FlashQLA 的条件很硬（同一文件）：`K == V == 128`、`fp16/bf16`、`q/k/v` 同 dtype、不支持 `cp_context`（卡间 CP）、`return_intermediate_states`、`use_beta_sigmoid_in_kernel` 等；KDA 的 tilelang 还要 `HV == H`（不支持 GQA）、`use_graph=False`。任何一条不满足就 `rejected: ...` 回 Triton——**这属于预期行为，不是 bug**。

## 五、怎么确认你遇到的是哪一条路

```python
import logging; logging.basicConfig(level=logging.INFO)   # 默认 WARNING 级，所以很多人看不到
import torch, importlib.util
from fla.utils import IS_NVIDIA_SM100, IS_NVIDIA_HOPPER
from fla.backends import TileLangBackend

print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
print("SM100family:", IS_NVIDIA_SM100, "| hopper:", IS_NVIDIA_HOPPER)
print("flash_qla installed:", importlib.util.find_spec("flash_qla") is not None)
print("tilelang available:", TileLangBackend.is_available(),
      "| enabled:", TileLangBackend().is_enabled())
```

- 日志出现 `-> flash_qla` → 就是本答案说的 FlashQLA/TileLang；`pip show flash-qla` 可确认（它**不在** FLA 的 extras 里，必须手动 `pip install flash-qla`，这也解释了为什么 4090 机器上通常没有）。
- 日志出现 `-> tilelang` → 是 FLA 自带后端，看 `has_usable_nvcc()`：`nvidia-cuda-nvcc-cu12` 只带 `ptxas` 不带 `nvcc`，会直接判定不可用并打一条 INFO 提示（这是 #1026 专门修的坑）。

## 六、开关

| 环境变量 | 作用 |
|---|---|
| `FLA_FLASH_QLA=0` | 关掉 FlashQLA（GDN 回 Triton） |
| `FLA_TILELANG=0` / `=1` | 关 / 强开 FLA 自带 TileLang 后端 |
| `FLA_DISABLE_BACKEND_DISPATCH=1` | 整套派发旁路，纯 Triton |
| `FLA_<BACKEND_TYPE>` | 该类型后端的总开关（覆盖单个 `0`） |

> 版本提醒：这套 `fla/backends.py` 派发是 v0.5 之后才有的，我读的是当前 `main`（`__version__ = "0.6.0"`）。如果你在 v0.4.x，行为完全不同（没有 tilelang 自动派发）。另外 `SM120` 判定是精确的 `(12, 0)`，GB10 的 `(12, 1)` 会走另一条路，这点代码里专门注释了。

**一句话**：B300 上是 FlashQLA（TileLang 内核）命中了 SM103 白名单，4090 上被 `SM90/SM100/SM120` 卡型校验挡回 Triton；FLA 自身没有任何"是 B300 就开 tilelang"的逻辑。
