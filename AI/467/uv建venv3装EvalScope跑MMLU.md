# uv建venv3装EvalScope跑MMLU

## 🧑‍💻 User

如何用uv在linux用户根目录新建venv3，安装https://evalscope.readthedocs.io/zh-cn
模型性能评估套件并给出评估mmlu的运行命令

---
## 😀 默认助手 (7)

# 用 uv 在 Linux 家目录创建 `venv3` 并安装 EvalScope（含 MMLU 评测命令）

> 关键前提：EvalScope 要求 **Python ≥ 3.11**。`uv venv --python 3.11` 会自动下载并管理该版本的 Python，所以本机没装 3.11 也能直接运行。

## 一、完整操作流程

### 1. 确认已安装 uv

```bash
uv --version
# 若未安装：
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env   # 让当前 shell 立即识别 uv
```

### 2. 在家目录创建 `venv3`（交互式或非交互式）

```bash
# ~ 即 /home/<你的用户名>，等价于 /root（root 用户）
uv venv ~/venv3 --python 3.11 --seed
```

参数说明：

| 参数 | 作用 |
| --- | --- |
| `~/venv3` | 虚拟环境目录名，即“用户根目录下的 venv3” |
| `--python 3.11` | 指定解释器版本；uv 会自动下载 CPython 3.11（也可写 `3.12`） |
| `--seed` | 额外装入 `pip`/`setuptools`，便于之后用 `pip` 或 `python -m pip`（可选） |

### 3. 激活环境

```bash
source ~/venv3/bin/activate
python -V      # 应输出 Python 3.11.x
```

### 4. 安装 EvalScope

```bash
uv pip install evalscope
```

> 不激活也可以直接用目标解释器安装：
> ```bash
> uv pip install --python ~/venv3/bin/python evalscope
> ```

### 5. 验证安装

```bash
evalscope --version
```

国内网络加速（可选）：

```bash
uv pip install evalscope --default-index https://mirrors.aliyun.com/pypi/simple
```

## 二、评估 MMLU 的运行命令

### 最常用：本地/ModelScope 模型，快速验证

```bash
evalscope eval \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --datasets mmlu \
  --limit 10
```

`--limit 10` 表示每个子集只跑 10 条，用于快速验证流程；确认正常后**删掉它**即为全量评测（MMLU 全量 14,042 条，57 个学科子集，默认 5-shot，指标 `accuracy`）：

```bash
evalscope eval --model Qwen/Qwen2.5-0.5B-Instruct --datasets mmlu
```

### 评估 OpenAI 兼容 API 服务（vLLM / DashScope / 任意网关）

```bash
evalscope eval \
  --model qwen2.5 \
  --api-url http://127.0.0.1:8801/v1 \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets mmlu \
  --limit 10
```

### 只评测部分学科子集

```bash
evalscope eval \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --datasets mmlu \
  --dataset-args '{"mmlu": {"subset_list": ["abstract_algebra", "anatomy", "astronomy"]}}' \
  --limit 10
```

### 调参示例（生成参数 + 少样本数）

```bash
evalscope eval \
  --model Qwen/Qwen3-0.6B \
  --model-args '{"precision": "torch.float16", "device_map": "auto"}' \
  --generation-config '{"do_sample": false, "max_tokens": 1024}' \
  --dataset-args '{"mmlu": {"few_shot_num": 5}}' \
  --datasets mmlu \
  --limit 10
```

### 结果查看

- 终端会打印 `Model / Dataset / Metric / Subset / Num / Score` 表格，按学科与四大类别（STEM、Humanities、Social Sciences、Other）聚合。
- 明细与报告落在当前目录的 `outputs/<时间戳>/`（`predictions/`、`reviews/`、`reports/`、`configs/`）。
- 可视化：

```bash
uv pip install 'evalscope[service]'
evalscope service        # 浏览器打开 http://127.0.0.1:9000
```

<details>
<summary>常见坑与补充说明（点开查看）</summary>

| 问题 | 说明 |
| --- | --- |
| `evalscope: command not found` | 未激活环境，或 `~/.local/bin` 不在 `PATH`；用 `source ~/venv3/bin/activate` 或绝对路径 `~/venv3/bin/evalscope` |
| Python 版本报错 | 确认 `python -V` ≥ 3.11；必要时 `uv venv ~/venv3 --python 3.12 --force` 重建 |
| 数据集下载慢/失败 | 数据集默认从 ModelScope 拉取；可先 `modelscope download --dataset cais/mmlu --local_dir ./data/mmlu`，再 `--dataset-args '{"mmlu": {"local_path": "./data/mmlu"}}'` |
| 想用 Hugging Face 数据集 | 加 `--dataset-hub huggingface`，必要时用 `dataset_args` 覆盖 `dataset_id` |
| 评测中断续跑 | 重新执行原命令并加 `--use-cache outputs/<时间戳目录>` |
| 个别样本报错中断 | 加 `--ignore-errors` 跳过出错样本 |
| 需要压测/全功能 | `uv pip install 'evalscope[perf]'` 或 `evalscope[all]` |
| 无 GPU | 用 `--eval-type openai_api` 指向远程服务，或选 `Qwen2.5-0.5B-Instruct` 这类小模型 |

</details>

**一句话版本：**

```bash
uv venv ~/venv3 --python 3.11 --seed && source ~/venv3/bin/activate \
  && uv pip install evalscope && evalscope --version \
  && evalscope eval --model Qwen/Qwen2.5-0.5B-Instruct --datasets mmlu --limit 10
```

---
## 🧑‍💻 User

测完怎么知道跑分结果

---
## 😀 默认助手 (7)

# 跑完怎么拿到分数：3 个入口

评测结束（终端出现类似 `Evaluation completed` 的日志后），结果会同时出现在 **终端表格** 和 **`outputs/` 目录** 里，还可以用 **可视化界面** 查看。

## 一、终端表格（最直接：运行时已经打印出来）

```text
┌───────────────────────┬──────────┬────────────┬───────────────────┬──────┬───────┐
│ Model                 │ Dataset  │ Metric     │ Subset            │  Num │ Score │
├───────────────────────┼──────────┼────────────┼───────────────────┼──────┼───────┤
│ Qwen2.5-0.5B-Instruct │ mmlu     │ Accuracy ↑ │ abstract_algebra  │   10 │ 30%   │
│ Qwen2.5-0.5B-Instruct │ mmlu     │ Accuracy ↑ │ anatomy           │   10 │ 50%   │
│ ...                   │ ...      │ ...        │ ...               │  ... │ ...   │
└───────────────────────┴──────────┴────────────┴───────────────────┴──────┴───────┘
```

| 列 | 含义 |
| --- | --- |
| `Dataset` | 数据集标识，`mmlu` |
| `Metric` | `Accuracy ↑`，`↑` 表示越大越好 |
| `Subset` | MMLU 的学科子集（共 57 个：`abstract_algebra`、`anatomy`、…） |
| `Num` | 实际参与打分的样本数。用了 `--limit 10` 就是 10；**如果小于你预期的条数，说明有样本被跳过或出错** |
| `Score` | 该子集的准确率 |

> 如果当时没保存终端输出，重跑时加 `| tee mmlu.log` 就能留档：
> ```bash
> evalscope eval --model Qwen/Qwen2.5-0.5B-Instruct --datasets mmlu --limit 10 2>&1 | tee mmlu.log
> ```

## 二、`outputs/` 目录里的报告文件（可归档、可 jq 分析）

默认在**你执行命令时的当前目录**下生成 `outputs/<时间戳>/`：

```bash
ls -lt outputs | head          # 找最近一次运行
cd outputs/20260101_120000
find . -maxdepth 3 -type f | sort
```

典型结构：

```text
outputs/20260101_120000/
├── configs/      # 本次任务的完整配置（复现依据）
├── predictions/  # 每个样本的原始输出（模型生成了什么）
├── reviews/      # 每个样本的判分结果（提取答案、标准答案、得分）
└── reports/      # 汇总报告（分数在这里，含 HTML 版本）
```

常用查看命令：

```bash
# 列出所有报告文件
find outputs -path '*/reports/*' -type f | sort

# 看报告 JSON 的顶层字段（不同版本字段名略有差异，先看结构）
jq 'keys' $(find outputs -path '*/reports/*' -name '*.json' | head -1)

# 想直接看某题为什么错：翻 predictions / reviews
jq -c '. | {subset, target, prediction, score}' \
   $(find outputs -path '*/reviews/*' -name '*.json' | head -1) 2>/dev/null | head
```

`reports/` 里的 HTML 文件可以直接用浏览器打开；也可以用 `evalscope service` 加载（见下）。

> 这个目录也是**断点续跑**的凭据：中断后重跑原命令并加 `--use-cache outputs/20260101_120000` 即可续上。

## 三、可视化界面（最好用：分学科表 + 逐样本对错）

```bash
uv pip install 'evalscope[service]' -U    # 已装可跳过
evalscope service                          # 默认读 ./outputs
# 报告在别处就指定：evalscope service --outputs /path/to/outputs --port 9000
```

浏览器打开 `http://127.0.0.1:9000`，然后：

| 页面/标签 | 你能看到 |
| --- | --- |
| 仪表盘 | 模型综合得分、各数据集得分标签、评测次数 |
| 报告详情 → **概览** | 平均分、最好/最差数据集、数据集得分表、雷达图、本次任务配置 |
| 报告详情 → **详情** | 选中 `mmlu` 后，**57 个学科逐一得分表** + 综合得分 + 性能指标（延迟/TTFT/Token） |
| 报告详情 → **预测** | 逐题对话视图：模型输出、提取的答案、标准答案、得分、Pass/Fail 过滤（默认阈值 0.99） |
| 报告列表 → 对比 | 选 2–3 份报告做模型间横向对比（雷达图 + 得分矩阵） |

<details>
<summary>怎么判断这个分数靠不靠谱（点开）</summary>

| 现象 | 原因 / 处理 |
| --- | --- |
| 分数特别低（接近 25%） | 基本是**答案格式没对上**：MMLU 要求最后一行是 `ANSWER: [LETTER]`。检查 `--generation-config` 里 `max_tokens` 是否太小把输出截断了（建议 ≥ 512），以及模型的 chat template 是否正常 |
| `Num` 小于预期 | 有样本推理失败被跳过（加了 `--ignore-errors` 时会静默减少），去 `predictions/` 或日志里找报错 |
| 用了 `--limit 10` 的分数 | 只代表十几个样本，**不能当 MMLU 成绩**。正式评测请去掉 `--limit` 跑全量 14,042 条（默认 5-shot） |
| 分数和论文/榜单差很多 | 对齐四件事：few-shot 数（默认 5）、prompt 模板、是否 CoT、是否全量子集；并用同一 `--dataset-hub` 保证数据一致 |
| 想按大类看（STEM/Humanities/Social Sciences/Other） | 终端只按学科打印，大类聚合在可视化「详情」页，或自行对 `reports/` 里的学科分数求平均 |
| 想复现/写报告 | 直接引用 `configs/` 下的任务配置和 `reports/` 的 JSON/HTML，比截图终端表格更可靠 |

</details>

**一句话总结：** 终端表格看概览 → `outputs/<时间戳>/reports/` 拿归档报告 → `evalscope service` 打开界面看 57 学科明细和逐题对错。想要真正的 MMLU 成绩，记得去掉 `--limit` 跑全量。
