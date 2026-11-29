# CMake指定CUDA的SM架构

## 🧑‍💻 User

cmake编译cuda时候如何指定sm？

---
## 😀 默认助手 (7)

## 一句话结论

使用 CMake 3.18+ 时，推荐直接用 `CMAKE_CUDA_ARCHITECTURES`（全局变量）或 `CUDA_ARCHITECTURES`（目标属性）来指定 `sm`，**不要**再手工往 `nvcc` 传 `-gencode`。

```cmake
cmake_minimum_required(VERSION 3.24)

set(CMAKE_CUDA_ARCHITECTURES 86)      # 建议写在 project() 之前
project(demo LANGUAGES CXX CUDA)

add_executable(app main.cu)
```

等价于 CMake 自动为 `nvcc` 加上 `--generate-code=arch=compute_86,code=[sm_86,compute_86]`（即同时产出 SASS 和 PTX）。

命令行覆盖：

```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES="80;86;89"
```

> 注意用引号把分号包起来，否则 shell 会把列表拆开。

---

## 三种写法对照

| 场景 | 写法 | 说明 |
|---|---|---|
| 整个工程统一架构 | `set(CMAKE_CUDA_ARCHITECTURES 86)` | 初始化之后创建的所有目标的属性 |
| 只针对某个 target | `set_target_properties(app PROPERTIES CUDA_ARCHITECTURES 86)` | 属性优先级高于全局变量 |
| 完全接管 flag | `CUDA_ARCHITECTURES OFF` + 手写 `-gencode` | 见下文“老写法/特殊架构” |

### 架构号与显卡对应

| SM | 架构 | 典型卡 |
|---|---|---|
| 50 | Maxwell | GTX 750Ti |
| 60、61 | Pascal | P100、1080Ti、Titan Xp |
| 70 | Volta | V100 |
| 75 | Turing | T4、2080Ti |
| 80、86 | Ampere | A100、A10/A30、3090 |
| 89 | Ada | 4090、L40 |
| 90 | Hopper | H100、H800 |
| 100、120 | Blackwell | B200、RTX 50 系 |

---

<details>
<summary><b>进阶：real / virtual / all / native 等后缀（点击展开）</b></summary>

**只保留 SASS（不带 PTX，减小体积）** — CMake ≥ 3.21：

```cmake
set(CMAKE_CUDA_ARCHITECTURES 86-real)
```

**只保留 PTX（前向兼容，运行时 JIT）**：

```cmake
set(CMAKE_CUDA_ARCHITECTURES 90-virtual)
```

**混合：本地卡用 SASS、更高端卡靠 PTX 兜底**（发布二进制常见做法）：

```cmake
set(CMAKE_CUDA_ARCHITECTURES "86-real;90-virtual")
```

**CMake ≥ 3.23 的快捷值**：

```cmake
set(CMAKE_CUDA_ARCHITECTURES all)        # 编译所有已知架构，极慢、体积巨大
set(CMAKE_CUDA_ARCHITECTURES all-major)  # 每个大版本选一个代表架构
set(CMAKE_CUDA_ARCHITECTURES native)     # 探测本机 GPU（docker/CI 无 GPU 会失败，慎用）
```

**带 `a` 后缀的架构（`sm_90a` 这类 Hopper 专属特性）**：较新的 CMake 可直接写 `90a`；若你的 CMake 版本不认识会报 `Invalid CUDA architecture`，此时退回下面的手工方式：

```cmake
set_target_properties(app PROPERTIES CUDA_ARCHITECTURES OFF)
target_compile_options(app PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--generate-code=arch=compute_90a,code=sm_90a>)
```

</details>

<details>
<summary><b>老写法：手工 -gencode（CMake 3.18 之前 / 特殊架构 / 精细控制）</b></summary>

```cmake
# 先关掉 CMake 的自动架构 flag，避免重复生成
set_target_properties(app PROPERTIES CUDA_ARCHITECTURES OFF)

target_compile_options(app PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:
    --generate-code=arch=compute_86,code=sm_86;
    --generate-code=arch=compute_86,code=compute_86>
)
```

或更简单粗暴：

```cmake
target_compile_options(app PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-arch=sm_86>)
```

几个坑：

- **不要**用 `set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -arch=sm_80")` 反复拼接——它是字符串而非列表，多次 append 容易出乱，且和自动生成 flag 叠加会冲突。
- 用 `-gencode` 时如果 `CUDA_ARCHITECTURES` 还是默认值，CMake 也会塞一份自己的 `-gencode`，**必须设成 `OFF`**，否则编译出双份 cubin。
- 老式 `find_package(CUDA)` + `CUDA_NVCC_FLAGS` 已废弃，别再用于新工程。

</details>

<details>
<summary><b>常见报错与排查</b></summary>

| 现象 | 原因 / 解法 |
|---|---|
| `nvcc fatal: Unsupported gpu architecture 'compute_90'` | CUDA Toolkit 版本落后于显卡。查 `nvcc --version`，或 `nvcc --list-gpu-arch` 看支持范围 |
| `CMAKE_CUDA_ARCHITECTURES must be non-empty if set` | `CMP0104` 为 NEW 时该变量不能为空。显式赋值，或 `cmake_policy(SET CMP0104 OLD)`（不推荐） |
| 运行报 `no kernel image is available for execution on the device` | 编译的 SM 与实际 GPU 不符，且没留 PTX。检查是否漏了你那张卡的架构 |
| 设了变量但不生效 | 变量是在 target 创建时初始化属性的，**必须在 `add_executable`/`add_library` 之前**设置；已经创建的目标需要改用 `set_target_properties` |
| 想确认到底传了什么 | `cmake --build build --verbose` 看 nvcc 命令行；或 `cuobjdump --list-elf app`、`cuobjdump -ptx app` 看产物 |

</details>

---

## 验证一下

```bash
# 看实际 nvcc 调用
cmake --build build --verbose 2>&1 | grep generate-code

# 看可执行文件里包含哪些 SASS / PTX
cuobjdump --list-elf build/app
cuobjdump -ptx build/app
```

如果你想针对某个具体工程（比如 PyTorch 扩展、`find_package(CUDAToolkit)` 项目，或者多目标各自不同架构）给出可直接套用的 CMakeLists，把目录结构贴过来，我按你的实际情况写。
