# 无adb下用终端获取logcat日志

## 🧑‍💻 User

没有adb情况下怎么用terminal把logcat输出？

---
## 😀 默认助手 (7)

## 先说清根本原因

`logcat` 读取的是 `logd` 的 socket，权限由 uid 和所属组决定：

- 放行：`root`(0)、`system`(1000)、属于 `log` 组(AID_LOG)的进程
- `adb shell` 之所以能读，是因为它跑在 `shell`(2000) 用户下，而 `shell` 属于 `log` 组
- Termux 或普通 App 的 uid 是 10xxx，**不在 `log` 组**，所以直接执行 `logcat` 会得到 `Failed to connect to logd: Permission denied`
- 另一条路是 `android.permission.READ_LOGS`，但它是 `signature|privileged|development` 级别，普通 App 申请不到，只能靠 `pm grant` 授予（而 `pm grant` 又需要 shell 权限）

所以“不用 adb”本质只有三类解法：**root**、**在设备本地获得 shell 权限**、**使用系统自带的抓日志入口**。

```
你有 root 吗？
├─ 有 ────────────→ Termux + su，一步到位
├─ 没有，能装 Shizuku？ → Shizuku + rish（本地 adb shell，不需要 PC）
└─ 都不能 ────────→ 系统"生成错误报告" / 厂商暗码，事后拿文件
```

---

## 场景 A：就在手机上用 Termux（没有 PC）

<details>
<summary><b>A1. 已 root：最干净</b></summary>

```bash
pkg install termux-am   # 可选
su -c 'logcat -d -v threadtime > /sdcard/log.txt'
# 实时看
su -c 'logcat -v threadtime'
# 实时筛选
su -c 'logcat -v threadtime | grep -i "你的包名\|FATAL"'
```

注意：`su -c` 里不要写成 `su -c logcat > file`，因为重定向由 Termux 自己执行，会因没有权限而失败；重定向必须写在引号内。

</details>

<details>
<summary><b>A2. 未 root：Shizuku + <code>rish</code>（等价于本地 adb shell）</b></summary>

这条路不需要电脑。Android 11+ 可以直接在手机上完成无线调试配对：

1. 打开「开发者选项 → 无线调试」，进入「使用配对码配对设备」，记下 6 位码
2. 安装 Shizuku，选「通过无线调试启动」，输入配对码
3. Shizuku 里点「在终端应用中使用 Shizuku」，按提示把 `rish` 放到 Termux
4. 在 Termux 里：

```bash
chmod +x ~/rish
./rish            # 进入 uid=2000 的 shell，此时 logcat 可用
logcat -d -v threadtime > /sdcard/log.txt
```

顺带还能给 GUI 日志 App 开权限：

```bash
./rish
pm grant com.dp.logcatapp android.permission.READ_LOGS
```

之后 Logcat Reader 这类 App 就不需要 root 了。（前提是该 App 的 manifest 里声明了 `READ_LOGS`）

</details>

<details>
<summary><b>A3. 什么都没有：让系统帮你抓</b></summary>

**通用（Android 7+）**：`设置 → 关于手机 → 连点版本号` 开启开发者选项 → `开发者选项 → 生成错误报告 / Take bug report` → 选「完整报告」→ 通知栏分享出来。
压缩包里的 `bugreport-*.txt` 含完整的 `logcat -v threadtime -d` 段落，`FS/data/log/` 下也有原始 buffer。

**三星**：拨号盘输入 `*#9900#` → `Run dumpstate/logcat` → 跑完回菜单点 `Copy to sdcard(include CP RAMDUMP)` → 日志落在 `/sdcard/log/`。部分 One UI 版本或运营商定制机可能屏蔽。

**小米/华为/OPPO**：设置里的「用户反馈 / 问题反馈」提交时勾选「上传日志」，日志会打包在反馈记录里。

</details>

---

## 场景 B：在电脑终端里，但不想装 adb

<details>
<summary><b>B1. 用 Python 直接讲 adb 协议（不需要 adb 二进制）</b></summary>

`pip install adb-shell`，它自己实现 adb 协议，可走 USB(libusb) 或 TCP，不依赖 `adb` 可执行文件：

```python
from adb_shell.adb_device import AdbDeviceTcp
d = AdbDeviceTcp('192.168.1.50', 5555)
d.connect()
print(d.shell('logcat -d -v threadtime -t 500'))
```

注意：传统 `adb tcpip 5555` 本身要 adb；Android 11+ 得用无线调试的配对码（较新版本 `adb-shell` 才有 pair 支持，装前先确认版本）。更省事的是 USB 传输 + libusb，连 5555 都不用开。

同类还有 Rust 的 `adb_client`、Go 的 `goadb`，但多数仍要一个 adb server。**如果你只是没装 platform-tools，直接下载 platform-tools 反而最快**——scrcpy 也自带一份 adb。

</details>

<details>
<summary><b>B2. 手机端落盘 → 传出来（最稳，零协议）</b></summary>

```bash
# 手机 Termux（root）
su -c 'logcat -d -v threadtime > /sdcard/log.txt'
```

然后用 MTP、`python -m http.server`（跑在 Termux 里，电脑浏览器下载）或 Termux 的 `sshd` 把文件拿走。

**实时推流**（root + 同一局域网）：

```bash
# 手机
su -c 'logcat -v threadtime' | nc 192.168.1.10 9999
# 电脑
nc -l 9999 > log.txt
```

</details>

---

## logcat 参数备忘

| 用途 | 命令 |
|---|---|
| 全 buffer 一次性 dump | `logcat -b all -d -v threadtime` |
| 只看最近 300 行 | `logcat -d -t 300` |
| 只跟某个进程 | `logcat --pid=$(pidof com.example.app)` |
| 按 tag 筛 | `logcat -s ActivityManager:V MyTag:D` |
| 只抓崩溃 | `logcat -b crash -d` |
| 清空后重新抓 | `logcat -c && logcat -v threadtime` |
| 写文件并限制大小 | `logcat -f /sdcard/log.txt -r 4096 -n 4` |

---

如果你的情况是「手机有 root」「能装 Shizuku」还是「只是电脑上 adb 命令找不到」中的某一种，说一声，我可以把对应那条的完整步骤写得细一点。

---
## 🧑‍💻 User

Shizuku + rish +Termux 如何只抓取特定app的log？

---
## 😀 默认助手 (7)

## 核心思路：按 **uid** 过滤，不要按 pid

`pid` 会随 App 重启、崩溃、后台回收而变；`uid` 在 App 安装后就固定了。所以长期抓日志要用 `--uid`。

```
pid  → 只适合"现在抓这 10 分钟"
uid  → 适合持续跟、适合重启后继续、适合多进程 App
```

---

## 第 1 步：拿到目标 App 的 uid

在 Termux 里（`rish` 进入 uid=2000 的 shell 后执行，或用 `rish -c "..."` 包一层）：

```bash
./rish -c 'pm list packages -U com.example.app'
# 输出：package:com.example.app uid:10123

# 或者
./rish -c 'dumpsys package com.example.app | grep -m1 userId'
# 输出：userId=10123
```

> 不知道包名就先 `./rish -c 'pm list packages | grep -i 关键词'`

---

## 第 2 步：按 uid 抓日志

```bash
# 一次性 dump（推荐加 -b all 拿全 buffer）
./rish -c 'logcat -b all -d -v threadtime --uid=10123' > ~/app.log

# 实时跟踪（Ctrl-C 停）
./rish -c 'logcat -v threadtime --uid=10123'

# 只看崩溃
./rish -c 'logcat -b crash -d -v threadtime --uid=10123'

# 只看最近 500 行
./rish -c 'logcat -d -v threadtime -t 500 --uid=10123'

# 存到手机存储而不是 Termux 私有目录
./rish -c 'logcat -f /sdcard/app.log -r 4096 -n 4 --uid=10123'
```

<details>
<summary><b>如果 <code>--uid</code> 报错（Android 9 及更早没有这个选项）</b></summary>

先自查：

```bash
./rish -c 'logcat --help 2>&1 | grep -i uid'
```

没有的话退回按 pid，但要注意多进程问题（见下方"坑"）：

```bash
./rish -c 'logcat -v threadtime --pid=$(pidof com.example.app)'
```

</details>

---

## 第 3 步：加业务过滤

```bash
# 在 Termux 侧过滤（管道在 rish 外面，能正常收到输出）
./rish -c 'logcat -v threadtime --uid=10123' \
  | grep -E --line-buffered 'Exception|FATAL|ANR|关键字'

# 或者在 rish 内部过滤，避免管道缓冲问题
./rish -c "logcat -v threadtime --uid=10123 | grep -E 'Exception|FATAL'"

# 只看某个 tag（前提是你自己打的 tag，别指望系统 tag 只属于你）
./rish -c 'logcat -v threadtime --uid=10123 -s MyTag:V AnotherTag:D'
```

---

## 关于 `rish` 的调用方式

```bash
./rish                      # 进入交互 shell，之后直接敲 logcat
./rish -c 'logcat -d'       # 单条命令
```

如果你的 `rish` 版本不认 `-c`，就进交互 shell 里敲；两者等价，因为 `rish` 里跑的本来就是 `shell`(2000) 用户。

---

## 几个真实存在的坑

<details>
<summary><b>1. 多进程 App 抓不全</b></summary>

`pidof com.example.app` **只匹配主进程**，`:push`、`:remote`、`:widget` 这些子进程的进程名是 `com.example.app:push`，匹配不到。

先看清楚有几个进程：

```bash
./rish -c 'ps -A -o PID,NAME | grep com.example.app'
```

- 用 `--uid` → 自动覆盖所有进程（这就是首选 uid 的原因）
- 只能用 pid 时 → 每个进程单独开一个 logcat，或 `pgrep` 逐个套

</details>

<details>
<summary><b>2. <code>--pid</code> 只能给一个，且 App 重启后失效</b></summary>

`logcat --pid=X` 在进程死掉后**不会自己退出**，也不会自动换成新 pid，表现是"日志突然静默"。适合短时间抓取，长时间跟要用 `--uid`，或包一层循环：

```bash
./rish -c '
while :; do
  p=$(pidof com.example.app)
  [ -n "$p" ] && timeout 20 logcat -v threadtime --pid=$p
  sleep 1
done'
```

</details>

<details>
<summary><b>3. 日志里没有"包名"这个字段</b></summary>

`logcat` 的默认格式只有 `时间 pid tid 级别 tag: 内容`，**没有进程名/包名列**。所以 `grep 包名` 只能碰运气（命中那些恰好把包名打出来的行），这不是过滤手段。

想看 uid 列可以：

```bash
./rish -c 'logcat -v uid,threadtime --uid=10123'
```

</details>

<details>
<summary><b>4. 工作资料/多用户下 uid 不同</b></summary>

同一个 App 在"工作资料"或第二用户里 uid 是另一套（通常 10xxxxx）。用 `pm list packages -U --user 10 com.example.app` 指定用户去查。

</details>

<details>
<summary><b>5. 输出有延迟 / 管道卡住</b></summary>

如果发现 `| grep` 后要等很久才出东西，把 grep 挪到 rish 内部（见上面第 3 步的第二种写法），或用 `grep --line-buffered`。

</details>

---

## 一条可直接用的组合

```bash
# 抓目标 App 全部 buffer、带时间线程信息、含异常行，存到 Termux 家目录
PKG=com.example.app
UID=$(./rish -c "pm list packages -U $PKG" | sed 's/.*uid://' | tr -d '\r')
echo "uid = $UID"
./rish -c "logcat -b all -d -v threadtime --uid=$UID" > ~/${PKG}_$(date +%H%M%S).log
wc -l ~/${PKG}_*.log
```
