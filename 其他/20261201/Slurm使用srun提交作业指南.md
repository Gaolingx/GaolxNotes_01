# Slurm使用srun提交作业指南

## 🧑‍💻 User

slurm如何用srun提交作业

---
## 😀 默认助手 (7)

# `srun` 提交作业指南

## 一、三者区别（先理清概念）

| 命令 | 作用 | 是否阻塞 | 典型用途 |
|---|---|---|---|
| `srun` | 申请资源 **并立即在前台运行** 命令（生成一个 job step） | 阻塞，直到命令结束 | 交互式运行、短任务、脚本里的并行步 |
| `sbatch` | 提交批处理脚本到队列，**立即返回** job ID | 不阻塞 | 长时间作业、离线跑 |
| `salloc` | 只申请资源，得到分配后进入 shell | 阻塞占据资源 | 反复调试、手动开交互环境 |

关键点：**`srun` 在登录节点直接执行也会自动申请资源**，它会先向调度器要资源，再在上面跑你的命令；如果资源不足，它也会排队等待。

---

## 二、基本语法

```bash
srun [选项] 可执行程序 [参数...]
```

最小示例：

```bash
# 1 个任务，输出主机名
srun -n 1 hostname

# 2 个节点、共 8 个任务，运行 10 分钟
srun -N 2 -n 8 -t 10:00 ./a.out
```

---

## 三、常用选项速查

| 选项 | 含义 |
|---|---|
| `-p, --partition=名称` | 指定分区/队列 |
| `-N, --nodes=2` | 节点数 |
| `-n, --ntasks=64` | 总任务数（进程数） |
| `--ntasks-per-node=32` | 每节点任务数 |
| `-c, --cpus-per-task=4` | 每个任务占几个 CPU 核（多线程用） |
| `--mem=16G` | **每节点**内存（也可 `--mem-per-cpu=4G`） |
| `-t, --time=01:30:00` | 时限，格式 `分:秒`、`时:分:秒`、`天-时:分:秒` |
| `-J, --job-name=名字` | 作业名 |
| `-o out.log -e err.log` | 重定向标准输出/错误 |
| `-A, --account=项目` | 计费账户 |
| `--gres=gpu:1` | 每节点 GPU 数 |
| `--gpus-per-task=1` | 每任务 GPU 数 |
| `-w, --nodelist=node[01-04]` | 指定节点 |
| `--exclusive` | 独占节点 |
| `-D, --chdir=目录` | 切换工作目录 |
| `--pty` | 分配伪终端（交互式 shell 必用） |
| `--mpi=pmi2 / pmix` | MPI 启动方式（视集群配置） |
| `--exact` | 精确按指定资源分配，不超额占用（并行多步时有用） |

---

## 四、三种典型用法

### 1. 一行命令直接跑（最简单）

```bash
srun -p gpu -n 1 -c 8 --gres=gpu:1 --mem=32G -t 02:00:00 python train.py
```

### 2. 交互式 shell（调试首选）

```bash
srun --pty -p cpu -n 1 -c 4 --mem=16G -t 02:00:00 bash
# 进入分配后，随便跑命令，exit 释放资源
```

### 3. 在 `sbatch` 脚本里用 `srun` 启动并行任务步

```bash
#!/bin/bash
#SBATCH -J test
#SBATCH -p cpu
#SBATCH -N 2
#SBATCH -n 64
#SBATCH -c 2
#SBATCH -t 00:30:00
#SBATCH -o %j.out

module load openmpi/4.1
srun ./mpi_app            # 继承脚本里的资源分配，无需再写 -n
```

> 脚本里可多次调用 `srun` 跑不同阶段（前处理 → 计算 → 后处理），这是 Slurm 推荐的写法。

---

<details>
<summary><b>五、MPI 程序：srun 还是 mpirun？（点击展开）</b></summary>

推荐直接用 `srun`，它本身就是 Slurm 的并行任务启动器：

```bash
srun -n 64 ./mpi_app          # 首选
```

如果直接 `mpirun -np 64 ./mpi_app` 也能跑，但最好在 `srun` 里启动，否则资源绑定和进程分布不受 Slurm 控制。

若 MPI 库需要特定 PMI 接口，加：

```bash
srun --mpi=pmix -n 64 ./mpi_app   # OpenMPI 4.x 常见
srun --mpi=pmi2 -n 64 ./mpi_app   # MPICH / Intel MPI 常见
```

进程分布控制（可选）：

```bash
srun -n 64 --ntasks-per-node=32 --distribution=block:block --cpu-bind=cores ./mpi_app
```

</details>

<details>
<summary><b>六、容易踩的坑（点击展开）</b></summary>

1. **`--mem` 是每节点内存**，不是每个任务。用 `--mem-per-cpu` 更不容易算错。
2. **并行跑多个 `srun`**：默认每个 step 会尝试占用整块分配的剩余资源。要同时跑两步，需分别限制资源并加 `--exact`，或 `--overlap` 允许共享：
   ```bash
   srun -n 16 --exact ./a & srun -n 16 --exact ./b & wait
   ```
3. **`--pty` 只能在交互终端用**，写进 `sbatch` 脚本会报错。
4. **别在登录节点直接跑计算程序**，一定要 `srun` / `sbatch`，否则会被管理员清理。
5. **多进程输出会交错**，建议每个任务写独立文件：`-o out_%t.log`（`%t` 为任务号）。
6. **想在后台长期跑**：`srun` 没有“脱离终端”选项，请改用 `sbatch --wrap`：
   ```bash
   sbatch --wrap="./a.out" -n 4 -t 02:00:00 -J myjob
   ```
7. **查看/取消**：`squeue -u $USER`、`scontrol show job <id>`、`scancel <id>`。
8. **向已运行的分配里插任务**：`srun --jobid=<jobid> -n 4 hostname`。

</details>

---

## 七、一句话总结

> 试跑或短任务用 `srun`；正式长作业写 `#SBATCH` 脚本用 `sbatch`（脚本内部再用 `srun` 起并行步）；要反复调试就 `salloc` 拿资源后手动 `srun`。

需要针对你的集群（分区名、GPU 型号、MPI 版本）给出具体命令，可以把 `sinfo` 的输出贴给我。
