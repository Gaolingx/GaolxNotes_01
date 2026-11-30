# ssh断联保持时间

## 🧑‍💻 User

vscode tunnels第二次连接服务器是全新的terminal，无法连接到上次断开的session如何解决？

---
## 😀 默认助手 (7)

# 结论先行

**根本原因：VS Code 的“持久化终端”从来不是 `tmux attach` 那种“重新连回一个已存在的进程”**，而只是下面两种弱化版本（[官方文档](https://code.visualstudio.com/docs/terminal/advanced#_persistent-sessions)）：

| 模式 | 触发场景 | 实际行为 |
|---|---|---|
| **Process reconnection**（进程重连） | 同一窗口 **reload**（比如装扩展后重载） | 真正接回原来的 shell 进程，ptyHost 没死才行 |
| **Process revive**（进程复活） | VS Code 重启 / server 重启 | **重新拉起一个全新 shell**，只还原滚动缓冲 + 重放启动命令 |

Remote Tunnels 断线重连时，远端的 `vscode-server` 往往已经被回收或重建 → ptyHost 换了新实例 → 只能走 **revive** → 你看到的就是“一个全新的 terminal”。这个行为无法靠改设置变成“attach”，因为底层 pty 已经不存在了。

> 顺带一提：tunnels 文档也明确写了「an instance of the server is designed to be accessed by one user or client at a time」，旧 client 没彻底断开时，新连接很可能拿到一个新实例，terminal 必然全丢。

---

# 方案 A（推荐，真正解决）：用 tmux / zellij 承载会话

tmux server 是**远端的独立守护进程**，跟 vscode-server 生命周期完全解耦。VS Code 崩了、tunnel 断了、机器重启（配合 `tmux` 的 resurrect 插件）都不影响，重连后 `tmux attach` 就回来了。

### 1. 安装

```bash
# Debian/Ubuntu
sudo apt install -y tmux
# RHEL/CentOS
sudo dnf install -y tmux
```

### 2. 让 VS Code 新终端自动 attach（关键配置）

在**连接着 tunnel 的窗口**里执行 `Preferences: Open Remote Settings (JSON)`，写入：

```jsonc
{
  "terminal.integrated.profiles.linux": {
    "tmux (persistent)": {
      "path": "tmux",
      "args": ["new-session", "-A", "-s", "main"],
      "icon": "terminal-tmux"
    }
  },
  "terminal.integrated.defaultProfile.linux": "tmux (persistent)"
}
```

`tmux new-session -A -s main` 的语义是：**存在就 attach，不存在就创建**。这样你每次重连后开终端，等于自动 `attach` 回上次那个 shell，历史输出、正在跑的任务、工作目录全在。

> ⚠️ 注意：因为会话名固定是 `main`，开**多个终端标签会镜像同一个会话**（窗口大小还会互相打架）。如果要多个独立持久终端，就让第一个标签用默认 profile，其余标签手动 `tmux new -s build` / `tmux attach -t build`。

### 3. 推荐 `~/.tmux.conf`

```tmux
set -g mouse on
set -g history-limit 50000
set -g base-index 1
setw -g pane-base-index 1
set -g renumber-windows on
set -g aggressive-resize on
set -g default-terminal "tmux-256color"
set -ga terminal-overrides ",*256col*:Tc"
set -g focus-events on
```

小技巧：开了 `mouse on` 后想用 VS Code 原生复制，**按住 Shift 拖选**即可绕过 tmux。

### 4. 日常用法

```bash
tmux ls                    # 看有哪些会话
tmux attach -t main        # 接回
tmux detach                # Ctrl-b d 脱离，进程继续跑
tmux kill-session -t main  # 真删掉
```

---

# 方案 B（辅助）：把 VS Code 自带的持久化拉到最大 + 让 tunnel 常驻

这不能让“死掉的进程”复活，但能覆盖 reload、短暂断连、窗口关闭这些场景，配合方案 A 更稳。

```jsonc
{
  "terminal.integrated.enablePersistentSessions": true,
  "terminal.integrated.persistentSessionReviveProcess": "onExitAndWindowClose",
  "terminal.integrated.persistentSessionScrollback": 2000,
  "terminal.integrated.hideOnStartup": "never"
}
```

- `persistentSessionReviveProcess` 默认是 `onExit`，改成 `onExitAndWindowClose` 才能在窗口关闭时也复活进程。
- `hideOnStartup: "never"` 很重要 —— 默认 `never`，但如果之前被设成 `whenEmpty`，**恢复失败时会直接把终端面板藏起来**，看起来就像“啥都没有”。

### 让 tunnel 常驻（避免 server 被回收）

```bash
# 装成系统服务，开机自启、掉线自动重启
code tunnel service install --accept-server-license-terms

# 或者前台跑但不让机器睡眠
code tunnel --accept-server-license-terms --no-sleep

code tunnel status
code tunnel service uninstall   # 卸载
```

> 如果你是通过 VS Code 界面里的 **Turn on Remote Tunnel Access** 开的隧道，**关掉远端 VS Code 后隧道就没了**，下次必然是全新 server、全新终端。用 CLI 的 `service install` 才可靠。

---

<details>
<summary><b>方案 C：其他会话保持工具（点开）</b></summary>

| 工具 | 特点 | 用法 |
|---|---|---|
| **zellij** | 现代 UI，`attach -c` = 有则接、无则建 | `zellij attach -c main` |
| **screen** | 老牌，几乎都预装 | `screen -dR main` |
| **dtach** | 极轻量，只做 detach/attach，无窗口管理 | `dtach -A /tmp/d.sock bash` |
| **abduco** | 同 dtach 思路 | `abduco -A main bash` |

zellij 的 profile 配置：

```jsonc
"terminal.integrated.profiles.linux": {
  "zellij": { "path": "zellij", "args": ["attach", "-c", "main"] }
}
```

</details>

<details>
<summary><b>方案 D：干脆不依赖终端会话（点开）</b></summary>

如果目标只是“长任务别被断线杀掉”，可以绕开终端：

```bash
# 1. nohup / setsid
nohup ./train.sh > train.log 2>&1 &

# 2. systemd 用户级 transient unit（推荐，可查状态）
systemd-run --user --unit=mytask --collect ./train.sh

# 3. 用 VS Code 的 Tasks + 后台运行，或 Jupyter / RStudio Server 网页端

# 4. 容器里跑
docker exec -it <container> bash   # 容器进程本身不受 VS Code 影响
```

</details>

---

<details>
<summary><b>排查清单（按顺序验证）（点开）</b></summary>

1. **确认到底是 revive 还是新终端**
   重连后看终端标签是否有“已重连/已恢复”标识，以及 `history` 里有没有上次的命令。

2. **确认 ptyHost 是否存活**
   ```bash
   ps aux | grep -E 'vscode-server|ptyHost'
   ls ~/.vscode-server/            # 或 ~/.vscode-cli/
   ```
   如果 server 进程 PID 变了 → 必然是全新终端，别再纠结设置。

3. **确认 server 是被谁杀的**
   ```bash
   journalctl --user -u code-tunnel -n 200 --no-pager
   dmesg -T | grep -i 'killed process'   # OOM？
   ```
   常见元凶：内存不足 OOM、机器休眠、`systemd` 的 `KillUserProcesses=yes`、容器/VM 被回收。

4. **确认 tunnel 是以服务方式运行**
   ```bash
   code tunnel status
   systemctl --user status code-tunnel 2>/dev/null
   ```

5. **验证 tmux 是否真的独立于 VS Code**
   断开 tunnel → 重新连上 → 执行 `tmux ls`，会话还在就说明方案生效了。

</details>

---

**一句话总结**：VS Code 的终端持久化只能做到“重新拉一个 shell 并重放命令”，做不到“接回原进程”；跨 tunnel 断线重连想保住现场，只能把会话托管给 `tmux`/`zellij` 这类远端独立的 multiplexer，再用 `tmux new-session -A -s main` 做成默认 profile 自动 attach。

---
## 🧑‍💻 User

问题是后台进程没有被杀死还在运行怎么办，不能重新连上去了吗

---
## 😀 默认助手 (7)

# 直接回答：不能“重新连上去”

因为 **进程还活着 ≠ 终端还活着**。终端不是一个你可以从外面“接回去”的东西，它是内核里的一对 pty：

```
    你的后台进程
      │  fd 0,1,2 指向 slave
      ▼
   /dev/pts/3  ════ 内核 pty 对 ════  master 端（fd 只存在于 ptyHost 进程里）
                                            │
                                            ▼
                                     VS Code 的 xterm.js
```

关键在于：**master 端只是一个 fd，握在当初创建它的那个 `ptyHost` 进程手里**。`/dev/ptmx` 每次打开都是**新建一对 pty**，Unix 没有任何 API 能“重新打开”已经存在的那一对。所以：

- ptyHost 死了 → master fd 被关闭 → 这根管子从世界线上消失了。
- 你的进程还活着，只是它往 fd 1 写的数据**被丢进黑洞**（`write()` 返回 EIO，很多程序直接无视）。
- 此时任何工具都无法“attach 回去”，因为没有可 attach 的东西了。

这不是 VS Code 的锅，SSH 断线、`screen` 崩了也是同样结局。**唯一能救的是“把进程搬到一根新管子上”**。

---

# 第一步：先别急，确认管子是不是真的断了

三种情况结局完全不同：

```bash
# 1) 找到目标进程（注意 TTY 列）
ps -eo pid,ppid,sid,stat,tty,etime,cmd | grep -i <你的关键字>

# 2) 它的三个标准 fd 现在指向谁
sudo ls -l /proc/<PID>/fd/0 /proc/<PID>/fd/1 /proc/<PID>/fd/2

# 3) 那个 pts 的 master 端现在被谁持有
sudo lsof /dev/pts/N      # 或 sudo fuser -v /dev/pts/N
```

判读表：

| 结果 | 含义 | 还有救吗 |
|---|---|---|
| `fd/1 -> /dev/pts/3`，且 `lsof` 显示 **ptyHost / node 仍在持有 master** | 服务端没死，只是 UI 没重连 | ✅ 有救，见下方“情况 A” |
| `fd/1 -> /dev/pts/3`，但 **没有任何进程持有 master** | 管子断了，输出已丢失 | ⚠️ 进程能搬，**历史输出救不回** → `reptyr` |
| `fd/1 -> /var/log/xxx.log` 或 `/dev/null` | 早就脱离终端了 | ✅ 直接 `tail -f`，不需要 attach |
| `TTY` 列显示 `?` | 没有控制终端（nohup/setsid/systemd/docker） | ❌ 本来就没有“终端会话”可连 |

### 情况 A：ptyHost 还活着（少数幸运情况）

这时是你的 VS Code 侧没接上，而不是管子没了。可以试：

1. 确认是**同一个 workspace** 重新打开的（reconnection 只对同 workspace 生效）。
2. 检查远端设置：`terminal.integrated.enablePersistentSessions` 必须为 `true`。
3. 命令面板执行 `Terminal: Attach to Session`（配合 `Terminal: Detach Session` 就是干这个的）。
4. 实在不行，可以**盲操作**把 shell 救出来——因为 master 还在：

   ```bash
   # 往 slave 写 = 给那个 shell 当键盘输入
   echo 'tmux new -d -s rescue; echo done > /tmp/ok' > /dev/pts/N
   cat /tmp/ok
   ```

   > ⚠️ 高风险：输出端没人读，pty 内核缓冲（约 4KB）写满后**进程会阻塞在 write() 上**。只适合发一两条极短的命令，且发完立刻用 reptyr 搬走。

---

# 情况 B：管子断了 —— 用 `reptyr` 把进程搬到新终端

这是唯一的正解。`reptyr` 用 ptrace 注入，把目标进程的 fd 0/1/2 全部 `dup2` 到一根**新** pty 上，并修正它的控制终端。

### 操作步骤

```bash
# 0) 先开一个 tmux，把“新管子”建在持久会话里（关键！）
tmux new -s rescue

# 1) 安装
sudo apt install -y reptyr        # Debian/Ubuntu
sudo dnf install -y reptyr        # RHEL/Fedora

# 2) Ubuntu/Maverick+ 默认禁止 ptrace attach 非子进程，需要放开
sudo sysctl -w kernel.yama.ptrace_scope=0
# 永久生效：echo 'kernel.yama.ptrace_scope = 0' | sudo tee /etc/sysctl.d/10-ptrace.conf

# 3) 搬家（在 tmux 窗口里执行）
sudo reptyr <PID>

# 4) 全屏程序画面可能乱，按 Ctrl-L 重绘
# 5) 成功后就安全了：Ctrl-b d 脱离，任何时候 tmux attach -t rescue 都能回来
```

### ⚠️ reptyr 的坑（务必先读）

| 限制 | 说明 |
|---|---|
| **只搬一个进程** | 子进程不跟着走。较新版本支持 `reptyr -T <PID>` 连同整棵进程树一起搬（要求 PID 是树根，FreeBSD 不支持） |
| **Go / Java 程序经常失败** | 运行时自己搞定了 `setsid`/线程模型，注入后易崩或直接报错 |
| **必须是同 PID namespace** | 容器里的进程要在容器内搬，宿主机上搬不了 |
| **`D` 状态 / 僵尸进程** | 搬不动，直接失败 |
| **短暂 freeze** | 操作瞬间目标进程会停住，别对正在做关键 I/O 的进程用 |
| **已经 `disown` 的作业** | 搬过来后 `^C`/`^Z` 可能不正常，需要在新终端里重新 `stty sane` |
| **多线程** | 一般能处理，但线程各自阻塞在不同 fd 上时行为不可控 |

如果 reptyr 失败，还有最后手段（本质是手写版 reptyr，风险更高）：

```bash
# 先在新终端里拿到自己的 pts
tty                      # 假设输出 /dev/pts/9

gdb -p <PID>
(gdb) call (int)open("/dev/pts/9", 2)   # 2 = O_RDWR，返回新 fd 号，假设 5
(gdb) call (int)dup2(5, 0)
(gdb) call (int)dup2(5, 1)
(gdb) call (int)dup2(5, 2)
(gdb) detach
(gdb) quit
```

---

<details>
<summary><b>如果连 reptyr 也救不了：还能抢救什么（点开）</b></summary>

进程救不回来时，至少把“现场”挖出来，方便重跑：

```bash
# 工作目录（最有用，很多脚本靠 cwd 找相对路径）
sudo ls -l /proc/<PID>/cwd

# 完整命令行
tr '\0' ' ' < /proc/<PID>/cmdline; echo

# 环境变量（含 PATH、CUDA_VISIBLE_DEVICES、各种 KEY）
sudo tr '\0' '\n' < /proc/<PID>/environ

# 它打开了哪些文件 / 输出写在哪个日志里
sudo ls -l /proc/<PID>/fd/

# 内存、已加载的库、网络连接
cat /proc/<PID>/status
sudo lsof -p <PID>
```

**输出能不能捞回来？**

- `fd/1` 指向**普通文件**：`tail -f` 就行，进程还在继续写。
- `fd/1` 指向**死掉的 pts**：数据在 write 时就丢了，没有 buffer 可回放，**捞不回来**。
- 想确认它现在还在不在写：`sudo strace -p <PID> -e trace=write`（能看到 EIO 就是都丢了）。

**让它优雅收尾**（如果任务已接近完成）：

```bash
sudo kill -TERM <PID>     # 或 -INT，让程序走自己的保存逻辑
```

</details>

<details>
<summary><b>为什么“进程没被杀，终端却没了”？（点开）</b></summary>

ptyHost 死掉时，内核会给该 pty 的**前台进程组**发 `SIGHUP`。你的进程活下来，通常是因为：

1. 它被 `nohup` / `setsid` / `disown` / `systemd-run` 脱离过 → 早就不受这个 pty 管了。
2. 它自己 `signal(SIGHUP, SIG_IGN)`（不少服务型程序会）。
3. 它当前**阻塞在一个系统调用上**（比如跑计算、等网络 IO），信号递送延迟，等它醒来时 SIGHUP 已经处理完或默认忽略。
4. 它压根不写 stdout（很多训练脚本只在结束时打印），所以根本感知不到管子断了 —— 这也是最典型的“还活着但看不见”的场景。

这正是为什么**必须在 tmux 里启动任务，而不是事后补救**。

</details>

---

# 下次的硬规则

> **在 VS Code 终端里，第一条命令永远是 `tmux new -s work`，任务在里面跑。**

只要做到这一点，“断线重连”就变成一个不值一提的问题：tmux server 是远端独立的守护进程，`vscode-server` 重启、tunnel 重连、甚至重启 VS Code 都跟它无关。

配套的自动 attach 配置（上次给过，再加一条 tmux 自身保活）：

```jsonc
// 远端 Settings JSON
{
  "terminal.integrated.profiles.linux": {
    "tmux (persistent)": {
      "path": "tmux",
      "args": ["new-session", "-A", "-s", "work"]
    }
  },
  "terminal.integrated.defaultProfile.linux": "tmux (persistent)"
}
```

```tmux
# ~/.tmux.conf
set -g mouse on
set -g history-limit 50000
set -g aggressive-resize on
set -g default-terminal "tmux-256color"
set -ga terminal-overrides ",*256col*:Tc"
```

---

**一句话总结**：pty 的 master 端只活在已经死掉的 ptyHost 进程里，外部无法重新打开，所以“重连”在原理上就不可能；但进程本身可以用 `reptyr` 搬到一根新管子上（先开 tmux 再搬），历史输出如果管子已断则永久丢失。

---
## 🧑‍💻 User

如何增加ssh server断联保持时间？

---
## 😀 默认助手 (7)

# 先分清：到底是谁在掐断连接

绝大多数人改了 `ClientAliveInterval` 却没用，是因为**掐断连接的根本不是 sshd**。有 5 个独立的“超时”，改错地方无效：

| 层级 | 参数 | 位置 | 典型默认值 | 症状 |
|---|---|---|---|---|
| **sshd 空闲探测** | `ClientAliveInterval` / `ClientAliveCountMax` | 服务端 `sshd_config` | `0` / `3` | 服务端主动踢人 |
| **ssh 客户端探测** | `ServerAliveInterval` / `ServerAliveCountMax` | 客户端 `~/.ssh/config` | `0` / `3` | 客户端自己退出 |
| **TCP 层保活** | `TCPKeepAlive` | 两侧都有 | `yes` | 对 NAT 基本无效 |
| **中间设备 idle timeout** | — | 路由器 / 云 NAT / 负载均衡 / 防火墙 | 60s ~ 350s | 最常见的元凶 |
| **systemd 杀用户进程** | `KillUserProcesses` | `/etc/systemd/logind.conf` | 因发行版而异 | 断线后进程全没了 |

$$\text{服务端容忍空闲时长} = \text{ClientAliveInterval} \times \text{ClientAliveCountMax}$$

> ⚠️ **先说一句**：如果你现在用的是 **Remote Tunnels**（`code tunnel`），客户端和远端之间走的是 dev tunnels 服务 + 隧道内部自建的 SSH，**根本不经过你机器上的 `sshd`**，改 `/etc/ssh/sshd_config` 完全无效。这种情况只能靠 `code tunnel service install` + `--no-sleep` + `tmux`。下面的内容适用于 **Remote-SSH / 普通 ssh 登录**。

---

# 一、服务端：让 sshd 不要踢人

编辑 `/etc/ssh/sshd_config`（Windows OpenSSH Server 在 `C:\ProgramData\ssh\sshd_config`）：

```sshconfig
# 每 60s 向客户端发一个加密保活包，同时把 NAT 洞打热
ClientAliveInterval 60
# 连续 720 次没响应才断开 → 60 × 720 = 43200s ≈ 12 小时
ClientAliveCountMax 720
# 保留 TCP 层保活（双保险，但指望不上它穿 NAT）
TCPKeepAlive yes
```

### 三个必须知道的坑

**① sshd 是「首次匹配生效」**，不是后面的覆盖前面的。所以：

```bash
# 检查是否被更早的配置抢先（Ubuntu 的 Include 在最顶部，优先级更高！）
sudo sshd -T | grep -iE 'clientalive|tcpkeepalive'
```

如果输出不是你刚改的值，说明被 `/etc/ssh/sshd_config.d/*.conf` 抢先了。解决办法是**把你的配置写进 `sshd_config.d/` 里的一个更靠前文件**，例如：

```bash
sudo tee /etc/ssh/sshd_config.d/00-keepalive.conf > /dev/null <<'EOF'
ClientAliveInterval 60
ClientAliveCountMax 720
TCPKeepAlive yes
EOF
```

`00-` 前缀保证它排在 `50-cloud-init.conf` 之类之前。

**② 有语法错误会导致 sshd 启不来，你会被锁在外面**

```bash
sudo sshd -t && echo "配置 OK"
```

必须先过这一步再 reload。

**③ reload 只影响新连接，不影响已建立的会话**

```bash
sudo systemctl reload ssh      # Debian/Ubuntu
sudo systemctl reload sshd     # RHEL/CentOS/Fedora
# 等价于 sudo kill -HUP "$(cat /run/sshd.pid)"
```

老会话要断开重连才会用上新参数。

---

# 二、客户端：这一侧反而应该「短」

在**客户端**（你自己电脑）的 `~/.ssh/config`：

```sshconfig
Host *
    # 每 30s 探测一次，连续 3 次没回应就放弃 → 90s 内判定死亡
    ServerAliveInterval 30
    ServerAliveCountMax 3
    TCPKeepAlive yes
    # 复用连接，VS Code / 多终端共用一个 SSH 通道
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h:%p
    ControlPersist 10m
```

### 为什么客户端要设「短」而服务端设「长」？

这是很多人搞反的地方：

- **服务端**要**极其宽容** → 网络抖一下、笔记本合盖 5 分钟，回来还能接上。
- **客户端**要**及时判死** → 否则死连接会一直挂着，VS Code 的自动重连机制永远不触发，你就卡在“正在连接”转圈。

所以：**服务端 `720` 次，客户端 `3` 次**。这个不对称是故意的。

---

# 三、最常被忽略的第 4 层：中间设备

即使两端都设好了，NAT/防火墙/云负载均衡仍然会按 **自己的** idle timeout 掐断 TCP 映射，跟 SSH 层完全无关：

| 设备 | 默认 idle timeout |
|---|---|
| 家用路由器 / 企业防火墙 | 30s ~ 60min，各家不同 |
| AWS ALB | 60s |
| AWS NLB | 350s |
| Azure Load Balancer | 4min（可调至 30min） |
| 各种云 NAT 网关 | 通常 300s |

**对策就是 `ClientAliveInterval` 必须小于这些值**。设 `60` 是通用安全值；如果你的防火墙更激进（比如 30s），改 `20`。

想确认是不是中间设备在搞事，抓个包即可：

```bash
# 客户端侧看：连接是被 RST 掉的（中间设备），还是正常 FIN（两端之一主动关）
sudo tcpdump -i any -n 'tcp port 22' -w ssh.pcap
```

RST → 中间设备；FIN → 你自己某一端。

---

<details>
<summary><b>第 5 层：systemd 把用户进程全杀了（点开）</b></summary>

这个坑在 VS Code Remote-SSH 上极其常见，症状是：**SSH 断了，不仅终端没了，连 `vscode-server` 都被回收**。

```bash
grep -i KillUserProcesses /etc/systemd/logind.conf
```

如果被改成 `yes`，最后一个会话结束时 systemd 会清空该用户所有进程。修复：

```bash
# 方案 1（推荐）：为该用户开启 linger，登录态永不注销
sudo loginctl enable-linger "$USER"
loginctl show-user "$USER" | grep Linger

# 方案 2：全局关闭（需要改 logind.conf + 重启 systemd-logind）
sudo sed -i 's/^#\?KillUserProcesses=.*/KillUserProcesses=no/' /etc/systemd/logind.conf
sudo systemctl restart systemd-logind   # 注意：会杀掉当前所有用户会话
```

</details>

<details>
<summary><b>顺带排查：TMOUT / 云厂商策略 / 会话数限制（点开）</b></summary>

```bash
# TMOUT 会让空闲 shell 自己退出（不是断 SSH，但表现很像）
grep -rn TMOUT /etc/profile /etc/profile.d/ ~/.bashrc ~/.profile 2>/dev/null

# sshd 有没有限制会话数 / 并发
sudo sshd -T | grep -iE 'maxsessions|maxstartups|logingracetime'
```

`MaxSessions`（默认 10）会在 VS Code 开一堆终端时返回 "No more sessions"，看起来像掉线。

</details>

<details>
<summary><b>VS Code Remote-SSH 专属设置（点开）</b></summary>

```jsonc
{
  // 首次连接握手超时，默认 15s，弱网/跨国链路建议加大
  "remote.SSH.connectTimeout": 60,
  // 服务端组件安装超时
  "remote.SSH.serverInstallTimeout": 120,
  // 复用本地 SSH 进程（配合上面的 ControlMaster 效果更好）
  "remote.SSH.useLocalServer": true,
  // 断线后自动重连的等待策略
  "remote.SSH.experimental.channelTuning": true
}
```

另外确认 VS Code 读的是**你用户目录下的 `~/.ssh/config`**（Windows 上是 `C:\Users\<你>\.ssh\config`），并且 `Host` 匹配规则对得上 —— 写了 `Host *` 就一定命中。

</details>

<details>
<summary><b>不想再折腾超时了：mosh / autossh（点开）</b></summary>

**mosh**（UDP，天生支持漫游和断线重连，笔记本换 WiFi、合盖、IP 变了都能自动恢复）：

```bash
sudo apt install -y mosh          # 服务端 + 客户端都装
mosh user@host -- tmux new -A -s work
```

> 注意 mosh 有自己的 UDP 端口范围（60000:61000），防火墙要放行。

**autossh**（断了自动重连，适合反向隧道/端口转发）：

```bash
autossh -M 0 -N -T \
  -o "ServerAliveInterval 30" -o "ServerAliveCountMax 3" \
  -R 2222:localhost:22 user@jump-host
```

</details>

---

# 四、改完怎么验收

```bash
# 1) 服务端生效值（这一步能暴露 Include / first-match 的坑）
sudo sshd -T | grep -iE 'clientalive|tcpkeepalive'

# 2) 客户端带上你 config 的生效值
ssh -G user@host | grep -iE 'serveralive|tcpkeepalive'

# 3) 实测：开一个连接，让它空闲 2 小时，看还活着没
ssh user@host 'echo connected; sleep 7200; echo still alive'
# 期间在另一台机器上观察：
ss -tnp | grep :22
```

---

# 一句话总结

服务端 `ClientAliveInterval 60` + `ClientAliveCountMax 720`（约 12 小时），客户端 `ServerAliveInterval 30` + `ServerAliveCountMax 3`（90 秒判死以便重连）；改完必须用 `sshd -T` 验证没被 `sshd_config.d` 里的文件抢先。但如果你用的是 **Tunnels**，这套全部无关 —— 该做的是 `code tunnel service install --accept-server-license-terms --no-sleep` 加上 `tmux`。
