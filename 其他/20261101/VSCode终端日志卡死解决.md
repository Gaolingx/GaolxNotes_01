# VSCode终端日志卡死解决

## 🧑‍💻 User

vscode ssh terminal日志滚动卡死如何解决？

---
## 😀 默认助手 (7)

## 先定位：卡在哪一层

VS Code 的终端里跑远程命令，数据要经过 **远端 pty → ssh → 本地 ptyHost → extension host → renderer（xterm.js 渲染）**。大多数“日志一刷就卡死”其实卡在**最后一环的渲染/回滚缓冲**，而不是 SSH 带宽。

| 现象 | 大概率原因 | 对应处理 |
|---|---|---|
| `tail -f` / 编译日志狂刷时整窗卡住，进程还在跑 | xterm.js 渲染洪泛 + 回滚缓冲太大 | 降 `scrollback`、关 GPU 加速、限速输出 |
| 只卡**终端面板**，编辑器还能动 | renderer 进程 CPU 打满（重排） | 同上，优先改渲染器 |
| 整个窗口无响应、菜单都点不动 | renderer 阻塞 + 扩展在 output 上挂钩子 | 关终端相关扩展、看 Process Explorer |
| 断线重连后瞬间卡死 | 持久化会话在**重放**整段 scrollback | 关 `enablePersistentSessions` |
| 裸 `ssh` 里跑同样命令也卡 | 远端 pty 写阻塞 / 磁盘 / 网络 | 与 VS Code 无关，走限速或写文件 |

**快速自检**：`Ctrl+Shift+P` → `Developer: Open Process Explorer`，看是 `renderer`、`extensionHost` 还是 `ptyHost` 吃 CPU。再在本地裸 `ssh` 跑同一命令做对照。

<details>
<summary><b>立刻能缓解的 5 个动作（不用改配置）</b></summary>

1. `Ctrl+C` 停掉洪泛，别等它刷完。
2. 用 `less +F app.log` 代替 `tail -f`（分页缓冲，几乎不吃渲染资源）。
3. 重定向到文件，再用编辑器打开：`./run.sh > /tmp/out.log 2>&1 &`，然后 `code /tmp/out.log`（编辑器有虚拟滚动，比终端回滚流畅得多）。
4. 限速管道：`tail -f app.log | pv -q -L 10k`，或 `awk 'NR%50==0'` 抽稀。
5. 远端开 `tmux`，断开时不会持续往终端刷。

</details>

## 改设置：最有效的几项

```jsonc
{
  // 1) 回滚缓冲是主要开销来源，默认 1000 就够，别开几万
  "terminal.integrated.scrollback": 1000,
  "terminal.integrated.persistentSessionScrollback": 50,

  // 2) 渲染器：WebGL 在部分显卡/驱动上会卡死，退回 canvas 或 DOM
  "terminal.integrated.gpuAcceleration": "canvas",   // 仍卡就试 "off"(DOM)

  // 3) 关掉平滑滚动（每帧都要重排）
  "terminal.integrated.smoothScrolling": false,

  // 4) 断线重连时不要重放历史缓冲
  "terminal.integrated.enablePersistentSessions": false,

  // 5) Shell Integration 的装饰/命令检测是逐行处理，洪泛时叠加成本
  "terminal.integrated.shellIntegration.enabled": false,
  "terminal.integrated.shellIntegration.decorationsEnabled": "never"
}
```

> 版本相关：`terminal.integrated.rendererType` 已在较新版本移除，统一由 `gpuAcceleration` 控制；`decorationsEnabled` 也只在较新版本存在，旧版忽略即可。

如果卡顿发生在**滚动历史**而不是**输出时**，基本就是 `scrollback` 太大 + 平滑滚动，只改前两项就能解决。

## Remote-SSH 侧的检查

- `~/.ssh/config` 里给目标主机加 `Compression yes`（高延迟链路有帮助，局域网可能反而变慢，可对比测）。
- 试 `"remote.SSH.useLocalServer": false` / `"remote.SSH.useExecServer": false`（部分版本上能绕开连接层卡顿）。
- 看 `Remote - SSH` 和 `Remote - SSH: Editing Configuration Files` 的 Output 通道，确认不是因为反复重连导致终端反复重建。
- 排查是否有扩展在终端输出上挂钩子（`Output Colorizer`、各类 log 高亮、terminal 增强插件），先 `--disable-extensions` 跑一次对照。

<details>
<summary><b>结构性方案：别让终端承接大流量日志</b></summary>

| 场景 | 推荐做法 |
|---|---|
| 跟踪应用日志 | `less +F`、`journalctl -f -u app --output=short`、`docker logs -f --tail 100` |
| CI/构建日志 | 输出重定向到文件，用编辑器或 `Log Viewer` 类扩展看 |
| 调试时想看全量输出 | `tmux` 里跑，需要时 `capture-pane -S -3000` 取一段 |
| 必须实时看但量极大 | 远端先 `| grep --line-buffered 关键字` 过滤，或 `pv -L` 限速 |

本质上：终端是**交互式**界面，不是日志聚合器。把洪泛降下来，比调参更根治。

</details>

## 仍然卡的话

1. `code --status` 看窗口/进程状态，`Help > Toggle Developer Tools > Console` 看有无 xterm 报错。
2. 升级 VS Code 与 Remote-SSH 扩展（终端渲染的性能问题在多个版本里修过，也有过 WebGL 内存泄漏的回归）。
3. 本地试 `code --disable-gpu` 启动排除 GPU 合成问题。
4. 若只在特定超大日志（数百 MB 以上）复现，那属于任何终端都会崩的量级，只能走“写文件 + 专用查看器”。

需要我针对你的具体场景（比如 `tail -f` 某个服务、还是构建输出、还是 `docker logs`）给一份可直接套用的配置和命令组合，告诉我客户端系统（Windows/macOS）和远端 shell 即可。
