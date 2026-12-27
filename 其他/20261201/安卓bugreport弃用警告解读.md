# 安卓bugreport弃用警告解读

## 🧑‍💻 User

alioth:/ $ bugreport /sdcard/bugreport.zip          =============================================================================                                   WARNING: Flat (text file, non-zipped) bugreports are deprecated.                                                WARNING: Please generate zipped bugreports instead.     WARNING: On the host use: adb bugreport filename.zip    WARNING: On the device use: bugreportz                  WARNING: bugreportz will output the filename to use with adb pull.                                              =============================================================================                                                                                                                                                   alioth:/ $

这是什么意思

---
## 😀 默认助手 (7)

## 一句话结论

这只是**弃用（deprecated）警告**，并不是报错；你没有敲的命令本身写错，只是你用的是旧的 `bugreport` 命令，它只能输出「不压缩的纯文本」格式，官方已经不推荐。真正推荐的是 `bugreportz`（设备端）或 `adb bugreport xxx.zip`（电脑端）。

---

## 逐行翻译

```
WARNING: Flat (text file, non-zipped) bugreports are deprecated.
```
`Flat` = 平铺的单个纯文本文件。这种「不打包、不压缩」的 bugreport 已被弃用。

```
WARNING: Please generate zipped bugreports instead.
```
请改成生成**压缩包（zip）**形式的 bugreport。

```
WARNING: On the host use: adb bugreport filename.zip
```
在**电脑上**执行时，用 `adb bugreport 文件名.zip`。

```
WARNING: On the device use: bugreportz
```
在**手机里**（adb shell）执行时，用 `bugreportz`，它会把生成的 zip 文件名打印出来。

---

## 你这条命令实际发生了什么

```bash
bugreport /sdcard/bugreport.zip
```

旧版 `bugreport` 只是「加了个警告」，然后仍然按老方式抓取。所以有一个很坑的点：

> **它生成的文件名叫 `.zip`，但内容其实是纯文本，并不是真正的 zip 包。**

这就是它被弃用的核心原因：一个文件动辄几百 MB、无法压缩、所有 section 糊在一起、解析起来很痛苦。

<div></div>

<details>
<summary>⚠️ 立即验证：刚才到底生成没生成？（点开）</summary>

```bash
alioth:/ $ ls -l /sdcard/bugreport.zip
alioth:/ $ head -c 120 /sdcard/bugreport.zip
```

- 如果 `head` 出来是像 `========================================================` / `== dumpstate: 2024-...` 这样的可读文本 → 说明是**假 zip**，纯文本。
- 如果提示 `No such file` 或大小是 0 → 说明这次其实**没抓成功**（你贴的输出里警告后马上回到 `$`，正常抓取要跑几十秒到几分钟，很可能提前退出了）。

</details>

---

## 推荐做法

### 方式 A：手机端用 `bugreportz`（官方推荐）

```bash
alioth:/ $ bugreportz
OK:/sdcard/bugreport-2024-06-01-12-34-56.zip

# 然后把上面 OK: 后面那个路径 pull 出来
alioth:/ $ exit
adb pull /sdcard/bugreport-2024-06-01-12-34-56.zip
```

常用参数：

```bash
bugreportz -p          # 显示进度
bugreportz -n          # 不打印进度
bugreportz -s          # 把 zip 直接输出到 stdout（配合 adb exec-out）
```

例如「不落地直接传到电脑」：

```bash
adb exec-out bugreportz -s > bugreport.zip
```

### 方式 B：电脑端一条命令搞定（最省事）

```bash
adb bugreport bugreport.zip
```

它会自动调用设备上的 `bugreportz`、显示进度、并把结果拉回电脑，生成的就是**真正的 zip**。

---

## 小提示

- `alioth` 是 Redmi K40 / POCO F3 / Mi 11X 的代号，`bugreportz` 完全支持，放心用。
- 生成的 zip 里通常包含 `bugreport-*.txt`、`main_entry.txt`、`version.txt`、`dumpstate_board.txt`、`proto/` 等，方便分节查看。
- 这类文件通常几百 MB 到 1 GB+，**别直接贴聊天窗口**，上传网盘或只提取需要的部分（比如 `logcat`、`dumpsys` 段落）再发。
- 抓取前最好复现一次问题，抓完尽快取，避免日志被覆盖。

**总结**：把 `bugreport` 换成 `bugreportz`（设备上）或 `adb bugreport bugreport.zip`（电脑上）即可，这条警告就消失了。

---
## 🧑‍💻 User

怎么copy到sdcard

---
## 😀 默认助手 (7)

## 先搞清楚一件事：`bugreportz` 通常**直接写到 `/sdcard`**

运行完 `bugreportz` 后打印的那行 `OK:` 就是文件的真实路径：

```bash
alioth:/ $ bugreportz -p
...
OK:/sdcard/bugreport-2024-06-01-12-34-56.zip
     ↑ 已经就在 /sdcard 上了，不用再 copy
```

有些设备或 ROM 会写到 `/bugreports/` 或 `/data/local/tmp/`。先确认位置：

```bash
alioth:/ $ ls -l /sdcard/*.zip /sdcard/Download/*.zip /data/local/tmp/*.zip /bugreports/*.zip 2>/dev/null
```

---

## 情况一：文件在别处，设备内 `cp` 过去（最常用）

```bash
alioth:/ $ mkdir -p /sdcard/Download
alioth:/ $ cp /data/local/tmp/bugreport-xxxx.zip /sdcard/Download/
```

> 建议放 `/sdcard/Download/`，这样**文件管理器、USB/MTP、微信发文件**都能直接看到根目录下的 `bugreport.zip` 有时在 MTP 里不好找。

验证：

```bash
alioth:/ $ ls -l /sdcard/Download/bugreport-xxxx.zip
```

`/sdcard` 就是 `/storage/emulated/0` 的软链接，`shell` 用户有写权限，一般不需要 root。

---

## 情况二：`cp` 报 `Permission denied`

说明源文件 `shell` 读不了（常见于 `/data/...` 下）。

```bash
alioth:/ $ su
alioth:/ # cp /data/xxx/bugreport.zip /sdcard/Download/
alioth:/ # chmod 644 /sdcard/Download/bugreport.zip
alioth:/ # exit
```

或者电脑端一条搞定：

```bash
adb shell su -c 'cp /data/xxx/bugreport.zip /sdcard/Download/'
```

如果设备能 `adb root`（userdebug/eng 版才行，零售机不行），也可以先 `adb root` 再 `adb pull` 直接取，不必绕 `/sdcard`。

---

## 情况三：省一份空间，直接流式传到电脑

文件可能 1 GB+，`/sdcard` 空间不够时用这招，**不落第二份**：

```bash
# 直接从设备读出
adb exec-out 'cat /data/local/tmp/bugreport-xxxx.zip' > bugreport.zip

# 或者干脆让 bugreportz 直接输出到电脑（推荐）
adb exec-out bugreportz -s > bugreport.zip
```

---

## 情况四：反向——从电脑放进 sdcard

```bash
adb push bugreport.zip /sdcard/Download/
```

---

<details>
<summary>💡 几个容易踩的坑（点开看）</summary>

- **`mv` 不比 `cp` 快**：`/data` → `/sdcard` 是两个不同的文件系统，`mv` 内部还是「复制+删除」，别以为能秒完成。同目录内改名才快。
- **先看空间**：`df -h /sdcard`，bugreport 常有几百 MB～1 GB+，空间不足会写出截断文件（大小不对就是失败了）。
- **大文件传输会卡住没输出**：`cp` 期间没进度条是正常的，耐心等，别 Ctrl+C。
- **复制后核对大小**：`ls -l` 源和目的应一致，`cmp` 太慢就不必了。
- **用完及时删**：`rm /sdcard/Download/bugreport-*.zip`，这玩意儿很占空间。
- **别重命名成 `.zip` 却发现打不开**：确认它是**真 zip**——`unzip -l` 能列出 `bugreport-*.txt`、`main_entry.txt` 才是对的；如果 `head -c 50` 出来是可读文本，那就是旧 `bugreport` 生成的「假 zip」。
- 想看 `bugreportz` 全部参数：`bugreportz -h`（不同 Android 版本参数略有差异）。

</details>

---

**最简答案**：`bugreportz` 跑完看 `OK:` 那行的路径，如果不在 `/sdcard`，就

```bash
cp /那个路径/bugreport-xxxx.zip /sdcard/Download/
```

然后再用 `adb pull /sdcard/Download/bugreport-xxxx.zip` 或文件管理器取走即可。

---
## 🧑‍💻 User

Welcome to Termux!

Community forum: https://termux.com/community
Gitter chat:     https://gitter.im/termux/termux
IRC channel:     #termux on libera.chat

Working with packages:

 * Search packages:   pkg search <query>
 * Install a package: pkg install <package>
 * Upgrade packages:  pkg upgrade

Subscribing to additional repositories:

 * Root:     pkg install root-repo
 * X11:      pkg install x11-repo

Report issues at https://termux.com/issues

~ $ ~/rish
alioth:/ $ bugreportz
~ $

---
## 😀 默认助手 (7)

## 先说现象说明了什么

```bash
~ $ ~/rish
alioth:/ $ bugreportz      ← 无任何输出
~ $                        ← 直接退回了 Termux，不是 alioth 提示符
```

这里有**两个**问题：

1. `bugreportz` **完全没输出**（正常应该打印进度，最后一行是 `OK:/path/xxx.zip`，失败则是 `FAIL:原因`）。
2. 你的 `rish` 会话**被中断了**，直接掉回 `~ $`。

另外注意提示符是 `alioth:/ $`——`$` 表示 **shell 用户（uid 2000），不是 root**。`rish` 本来就是通过本机 adb 拿到 shell 权限，不是 `su`。

---

## 为什么「静默失败」——三个最可能的原因

<details>
<summary><b>① 输出目录不可写 / 不存在，错误被吞掉</b>（最常见）</summary>

`bugreportz` 让 `dumpstate` 往默认目录写 zip，不同 ROM 默认目录不一样（`/bugreports/`、`/data/local/tmp/`、`/data/user_de/0/com.android.shell/files/bugreports/`）。某些设备上 `/bugreports` 根本不存在或 shell 无写权限，`dumpstate` 直接失败，而错误只往 `stderr` 走一圈就没了。
</details>

<details>
<summary><b>② pty / 会话被 dumpstate 拆掉了</b></summary>

`dumpstate` 抓取时会 `setsid()`、抢占终端、大量 fork 进程。在 `rish`（TCP → adbd → pty）这种链路上，pty 一断，`adbd` 的 shell 就退出，于是你直接回到 Termux 提示符，**前面所有输出一起丢了**。
</details>

<details>
<summary><b>③ 内存/空间不足被 OOM 杀掉</b></summary>

bugreport 动辄几百 MB～1 GB，低配机或 `/sdcard` 快满时，`dumpstate` 会被 OOM killer 干掉，`bugreportz` 静默退出。顺手查一下：`df -h /sdcard`。
</details>

---

## 先诊断：让它的嘴张开

```bash
~/rish
alioth:/ $ id
alioth:/ $ command -v bugreportz dumpstate
alioth:/ $ df -h /sdcard
alioth:/ $ bugreportz >/sdcard/Download/br.log 2>&1; echo "rc=$?"
alioth:/ $ cat /sdcard/Download/br.log
```

看 `rc` 和日志内容：

| 情况 | 说明 |
|---|---|
| `rc=0` 且日志里有 `OK:/xxx/xxx.zip` | 其实**成功了**，只是输出没显示出来，直接去那个路径取 |
| `rc=1` 且是 `FAIL:xxx` | 原因写在冒号后面，对症处理 |
| 日志是空的、`rc=0` | 大概率是 ②，pty 被杀，换下面「脱离终端」的写法 |
| `bugreportz: not found` | 该 ROM 没这个命令，直接用 `dumpstate` |

再看内核/SELinux 有没有拦：

```bash
alioth:/ $ logcat -d -b all 2>/dev/null | grep -iE 'dumpstate|bugreport|avc.*denied' | tail -40
```

---

## 绕过办法（按可靠性排序）

### 方案 1：脱离终端跑，防止 pty 被杀

```bash
alioth:/ $ setsid bugreportz -p >/sdcard/Download/br.log 2>&1 </dev/null &
alioth:/ $ sleep 20; cat /sdcard/Download/br.log
```

后台跑完再看日志，即使 rish 会话断开也不影响。

### 方案 2：直接调 `dumpstate`，自己指定输出目录

```bash
alioth:/ $ dumpstate -h                      # 先看你这台支持哪些参数
alioth:/ $ mkdir -p /sdcard/Download/br
alioth:/ $ dumpstate -z -o /sdcard/Download/br
```

`-z` = 生成 zip，`-o` = 指定输出目录。成功后会打印 `OK:/sdcard/Download/br/bugreport-xxxx.zip`。

### 方案 3：`bugreportz -s` 流式 + 重定向（省一份空间）

```bash
alioth:/ $ bugreportz -s > /sdcard/Download/bugreport.zip
```

⚠️ 这条**不能**在 pty 被杀的情况下用，会得到一个残缺的 zip；配合方案 1 的 `setsid` 更稳。

### 方案 4：Termux 里直接走 adb（不用 rish）

```bash
~ $ pkg install android-tools
~ $ adb connect localhost:5555          # 需在开发者选项开启「无线调试」
~ $ adb bugreport ~/bugreport.zip       # 最可靠，自动调 bugreportz 并拉回来
```

### 方案 5：有 root 的话一步到位

```bash
~ $ su -c 'bugreportz'
```

### 方案 6：干脆不用命令行（最省事）

开发者选项 → **「生成 bug 报告」** → 类型选「完整报告」→ 完成后通知栏点进去「保存/分享」。文件通常落在：

```
/data/user_de/0/com.android.shell/files/bugreports/bugreport-xxxx.zip
```
再用文件管理器或 `adb pull` 取。

---

## 验证拿到的文件是真的

```bash
~ $ unzip -l bugreport.zip | head
```

能看到 `bugreport-*.txt`、`main_entry.txt`、`version.txt` 才是好包；如果是可读纯文本，那又是旧 `bugreport` 的「假 zip」。

---

**建议先跑诊断那 5 条命令**，把 `rc` 和 `br.log` 内容贴出来，就能定位到底是「权限/路径」还是「pty 被杀」。同时**先试方案 1 的 `setsid` 写法**——按你描述的现象（无输出 + 会话直接断开），这一条命中率最高。
