# Android ADB解除IPv6连接限制

## 🧑‍💻 User

android adb如何解除ipv6连接限制（无法通过4g流量连接wifi adb，也ping不通设备），目前shell可用

---
## 😀 默认助手 (7)

## 结论先行

Android **没有「IPv6 连接限制」这个开关**。`adbd` 在 TCP 模式下默认是**双栈监听**（`::` + `0.0.0.0`），内核默认 `disable_ipv6=0`，系统防火墙只按 **app uid** 过滤，不针对 root/shell 的 `adbd`。

所以「4G 连不上 Wi-Fi adb、连 ping 都不通」几乎不可能是 Android 自身在拦，而是下面三层之一断开：

| 现象 | 大概率原因 | 设备侧能否解决 |
|---|---|---|
| `ip -6 addr` 只有 `fe80::` / `fd..`（ULA） | 上游没下发全球前缀（路由器没开 IPv6 / 运营商只有 v4） | ❌ 改不了，要动路由器 |
| 有公网 `2xxx:/240e:` 地址，但外部 ping 不通、TCP 也不通 | **路由器 IPv6 防火墙默认丢弃所有入站**（最常见） | ❌ 要在路由器加入站放行 |
| `[::]:5555` 不存在，只有 `0.0.0.0:5555` 或 `127.0.0.1:5555` | adbd 没监听 IPv6 / 只监听回环 | ✅ 可改 |
| 有地址、端口也通，但连上后 `unauthorized` | 只是 RSA 授权对话框没点 | ✅ 亮屏解锁点允许 |

关键心态：**「ping 不通」不能证明端口不通**。绝大多数 IPv6 防火墙允许「已建立的连接」出站回包，但丢弃 `ICMPv6 echo`。必须单独测 TCP 5555。

---

## 一、设备侧逐层验证（shell 可用，直接跑）

### 1.1 地址与路由层

```bash
# 有没有全球地址？看 scope global 的 2xxx:/240e:/2001: 开头
ip -6 addr show wlan0
ip -6 addr show dev wlan0 | grep -E 'inet6|valid_lft|deprecated'

# 默认路由在哪张表
ip -6 route show table all | grep -E 'default|wlan0'
ip -6 rule

# 出站是否真的通（这步最关键）
ping6 -c3 -W2 2400:3200::1      # 阿里公共 DNS
ping6 -c3 -W2 2400:3200:baba::1 # 或随便一个公网 v6
```

- 出站 `ping6` 通 + 有 `scope global` 地址 → 设备侧网络没问题，问题在**入站方向（路由器/运营商）**，跳到第三节。
- 出站 `ping6` 不通或只有 `fe80::` → 这个 Wi-Fi 根本没有可用 IPv6，别在设备上折腾了。

辅助确认：

```bash
ip -6 route get 2400:3200::1     # 看选中的源地址是不是你要连的那个
ip -6 neigh show dev wlan0       # 网关 fe80:: 是否 REACHABLE
cat /proc/net/ipv6_route | head
```

> ⚠️ 注意：如果你用 `temporary`（隐私）地址，地址会定期轮换，外部连的那个地址可能已经 `deprecated` 了。要用 `valid_lft` 里没标记 `deprecated` 的那个。

### 1.2 adbd 监听层

```bash
getprop service.adb.tcp.port
getprop persist.adb.tcp.port
getprop service.adb.listen_addrs

ss -6 -ltnp 2>/dev/null | grep 5555 || netstat -ltnp 2>/dev/null | grep 5555
```

期望看到 `[::]:5555` 或 `*:5555`（双栈）。如果看到的是：

- `0.0.0.0:5555` → 只有 v4 监听
- `127.0.0.1:5555` → 只绑回环（部分 OEM / Android 11+ 无线调试对未配对状态如此）

修复（二选一）：

```bash
# 方式 A：主机侧，无需 root（推荐）
adb tcpip 5555        # 会打印 restarting in TCP mode port: 5555

# 方式 B：设备内，需要 root
su
setprop service.adb.tcp.port 5555
stop adbd; start adbd        # 或 setprop ctl.restart adbd
getprop service.adb.tcp.port
```

> `service.adb.listen_addrs` 一般不用动，改成非法值会让 adb 起不来。默认 `tcp:5555` 就会双栈。

Android 11+ 的「无线调试」是另一套：端口随机、需要 TLS 配对，而且 **mDNS 发现只在本链路有效**，跨网必须手动配对：

```bash
adb pair [240e:xxxx::abcd]:37123 123456    # 配对码来自手机屏幕
adb connect [240e:xxxx::abcd]:43123        # 端口以手机「无线调试」主界面为准
```

跨网时 mDNS 自动发现必然失败——这是很多人误以为「IPv6 被限制」的真实原因。

### 1.3 内核 IPv6 开关层（这才算「解除限制」的正主）

```bash
su
for f in disable_ipv6 accept_ra autoconf forwarding use_tempaddr addr_gen_mode; do
  printf '%-14s wlan0=%s\n' "$f" "$(cat /proc/sys/net/ipv6/conf/wlan0/$f 2>/dev/null)"
done
cat /proc/sys/net/ipv6/conf/all/disable_ipv6
cat /proc/sys/net/ipv6/conf/all/forwarding
```

| 参数 | 正常值 | 异常时的后果 / 修法 |
|---|---|---|
| `disable_ipv6` | `0` | 为 1 则整接口无 v6：`echo 0 > /proc/sys/net/ipv6/conf/all/disable_ipv6` 和 `wlan0/disable_ipv6` |
| `accept_ra` | `1`（或 `2`） | 为 0 收不到 RA → 没地址；`echo 2 > .../wlan0/accept_ra` |
| `autoconf` | `1` | 为 0 不生成 SLAAC 地址 |
| `forwarding` | `0` | **为 1 时常导致 RA 被忽略**（开过热点/共享后残留），必须配合 `accept_ra=2` |
| `use_tempaddr` | `0` 或 `2` | 想地址稳定就设 0，避免连的地址轮换掉 |
| `addr_gen_mode` | `0/2/3` | 0=EUI64、2=stable-privacy、3=random；改这个会换地址 |

一次性放开（root）：

```bash
su
echo 0 > /proc/sys/net/ipv6/conf/all/disable_ipv6
echo 0 > /proc/sys/net/ipv6/conf/wlan0/disable_ipv6
echo 2 > /proc/sys/net/ipv6/conf/wlan0/accept_ra
echo 1 > /proc/sys/net/ipv6/conf/wlan0/autoconf
echo 0 > /proc/sys/net/ipv6/conf/wlan0/forwarding
echo 0 > /proc/sys/net/ipv6/conf/wlan0/use_tempaddr

# disable_ipv6 只在接口 up 时生效，必须重连 Wi-Fi
svc wifi disable; sleep 2; svc wifi enable
```

> ⚠️ `netd` / `IpClient` 会在网络切换时**覆盖**这些值。这只用于验证问题，不做持久化。真要持久化得改 init 脚本或 ROM。

### 1.4 防火墙层（`ip6tables`）

```bash
su
ip6tables -S
ip6tables -L INPUT -nv --line-numbers
ip6tables -L OUTPUT -nv | head
# Android netd 的链，按需看
for c in fw_INPUT fw_dozable fw_standby fw_powersave fw_restricted; do
  echo "=== $c ==="; ip6tables -L $c -nv 2>/dev/null | head -20
done
```

判断方法：**拿它和 `iptables -S`（v4）对比**。如果 v4 的 INPUT 策略是 `ACCEPT` 且没有针对 `wlan0` 的 DROP，而 v6 多出了一条「新连接 DROP」，那就是设备侧真在拦：

```bash
# 临时放行（重启失效，netd 可能刷掉）
ip6tables -I INPUT 1 -p tcp --dport 5555 -j ACCEPT
ip6tables -I INPUT 1 -p ipv6-icmp -j ACCEPT
ip6tables -L INPUT -nv --line-numbers | head
```

> 🚫 不要 `ip6tables -P INPUT ACCEPT`，会破坏 Android 的 netd 语义。
> 也别指望 `cmd netpolicy get restrict-background` 能解决——`fw_dozable` / `fw_standby` 只按 **uid** 挡应用，`adbd`（uid 2000/0）本来就不在名单里。

### 1.5 Android 网络栈视图（确认「系统认为」的地址）

```bash
dumpsys connectivity | grep -iE 'LinkAddresses|ipv6|TRANSPORT_WIFI' | head -40
dumpsys wifi | grep -iE 'ipv6|inet6' | head
```

这里看到的就是 App 层和 adbd 实际用的地址，和 `ip -6 addr` 对不上的话说明存在多张路由表/多条地址，选错了源地址。

---

## 二、真正挡路的：路由器 / 运营商（设备侧改不了）

这才是「ping 不通 + 4G 连不上」的绝大多数答案。

<details>
<summary><b>家庭路由器 IPv6 防火墙（头号嫌疑）</b></summary>

家用路由器 IPv6 默认策略一般是：**允许 LAN→WAN，丢弃一切 WAN→LAN 的新连接**（含 ICMPv6 echo）。这是正确安全实践，不是 bug。

要做的是在路由器上给这台手机开一个 **pinhole（针孔放行）**：

- 目标地址：手机的 IPv6（`/128`），或整段 `/64`（不推荐，等于全开）
- 协议/端口：`tcp 5555`，另加 `ipv6-icmp`（想让它能 ping）
- 源：`wan`

OpenWrt 示例：

```uci
config rule
    option name 'Allow-ADB6-phone'
    option src 'wan'
    option family 'ipv6'
    option dest 'lan'
    option dest_ip '240e:xxxx:xxxx:xxxx::abcd/128'
    option proto 'tcp'
    option dest_port '5555'
    option target 'ACCEPT'
```

其他品牌找「IPv6 防火墙 / 端口映射 / IPv6 放行」，把「防火墙级别」调低有时也能放通（不建议）。

**坑**：手机地址带隐私扩展会变，放行就失效。要么关掉 `use_tempaddr`，要么路由器按 **DUID/MAC 做静态 DHCPv6**，要么干脆放行 `/64` 里的 5555（风险自担）。
</details>

<details>
<summary><b>运营商 / 4G 侧</b></summary>

- 不少 4G 套餐给的是**纯 IPv4 + CGNAT**，PC 上根本 `ping -6` 都发不出去 → 先确认 PC 有公网 v6（`ipconfig` / `curl -6 ifconfig.co`）。
- 部分家宽/移动网络会过滤入站端口（80/443 常见，5555 少见）。
- 手机连的是**公共 Wi-Fi / 企业网**：AP isolation、无全局前缀、强制门户，全会导致「有 fe80 但没法连」。这种情况下设备侧无解。
</details>

---

## 三、跨网 ADB 的可靠方案（入站被挡就走反向）

既然「出站」两边都通，最稳的是**隧道**，而不是硬开入站端口：

| 方案 | 设备端要求 | 说明 |
|---|---|---|
| **Tailscale** | 装 App（VpnService，免 root） | 两端同一 tailnet，`adb connect 100.x.y.z:5555`，自动打洞，懒人最优 |
| **WireGuard** | 装 App（免 root） | 自建，可控，需自己配 MTU/AllowedIPs |
| **sshd + 反向隧道** | root 或 Termux（需 `sshd`） | 见下 |
| **frp / ngrok 类** | 设备跑 client | 走公网中继，延迟略高 |

反向 SSH 思路（设备主动连出，PC 通过 VPS 转发）：

```bash
# 设备上（Termux 或 root）
ssh -N -R 15555:127.0.0.1:5555 user@your-vps

# PC 上
ssh -N -L 15555:127.0.0.1:15555 user@your-vps
adb connect 127.0.0.1:15555
```

隧道方案下，前面那一堆 IPv6 / 防火墙问题全部绕开，这是长期可用的解法。

---

## 四、必须注意的 5 个坑

1. **`ping` 和端口是两回事**。先 `nc -6 -vz <addr> 5555` / `nmap -6 -Pn -p 5555 <addr>` / Windows `Test-NetConnection`，别用 ping 判死刑。
2. **`adb connect` 的 IPv6 必须加方括号**：`adb connect [240e:xxxx::abcd]:5555`，裸写会解析失败。
3. **首次连接会 `unauthorized`**：手机要**亮屏 + 解锁**才会弹「允许 USB 调试」，否则永远连不上（表现为连接建立但立刻被断）。
4. **`adb tcpip` 不持久**：重启、切网、部分 OEM 省电策略会复位，需要重新设置或写 `persist.adb.tcp.port`。
5. **国产 ROM 有额外开关**：MIUI/HyperOS「USB 调试（安全设置）」、各家「安全中心 → 网络防火墙」都会挡 ADB over Wi-Fi，先去开发者选项里确认。

---

## 一句话行动顺序

1. 设备上 `ping6 2400:3200::1` → 不通就结束（上游没 v6）。
2. 通了就 `ss -6 -ltnp | grep 5555` 确认监听是 `[::]`。
3. 都正常 → 在路由器给手机 `/128` 放行 `tcp/5555`（这一步才是「解除限制」的真正位置）。
4. 路由器不放行 / 运营商封 → **Tailscale 或反向 SSH**，别在设备上继续改内核参数了。

---
## 🧑‍💻 User

我已经搞定了shizuku+termux，能在本机adb，有什么更简单的办法让远程电脑adb连接吗？
甚至能直接和shizuku通信更好

---
## 😀 默认助手 (7)

## 先定调

你已经有“本机 adb + Shizuku”，说明 `adbd` 已在跑、授权也通了。**剩下要解决的只是“把已有连接换个传输方式暴露给 PC”**，不需要再碰 IPv6 / 端口映射。

最省事的三条路，按推荐度排序：

| 方案 | 额外要求 | PC 端命令 | 端口稳定 | 备注 |
|---|---|---|---|---|
| **① Tailscale/ZeroTier + 无线调试** | 装个 App | `adb pair` / `adb connect` | 重启后会变 | 5 分钟搞定，最稳 |
| **② 设备 adb server 对外监听** | 一条命令 | `ADB_SERVER_SOCKET=...` | 稳定 | PC 端零配对，最"懒" |
| **③ `adb tcpip 5555`** | 已连上一次 adb | `adb connect ip:5555` | 固定 | 会顶掉无线调试的 TLS 端口 |
| ④ ngrok/frp/反代 SSH | VPS 或第三方 | `adb connect` | 固定 | 公网暴露，不推荐 |

---

## ① Tailscale + 系统「无线调试」（推荐）

跨 4G 的入站问题由 Tailscale 打洞解决，**不用改任何设备参数**。

```bash
# 手机 & PC 都装 Tailscale，登录同一账号；手机端关掉电池优化
# 手机上记下 100.x.y.z

# 手机：开发者选项 → 无线调试 → 打开
#       点「使用配对码配对设备」记下  IP:配对端口  和 6 位码

# PC：
adb pair 100.x.y.z:37123 123456      # 只做一次
adb connect 100.x.y.z:43123          # 端口以无线调试主界面为准
adb devices
```

几个要点：

- **跨网 mDNS 无效**，必须手输 `IP:端口`，`adb mdns services` 一定看不到东西，这不是故障。
- 配对端口 ≠ 连接端口，别混用。
- **无线调试关掉/手机重启后，连接端口会变**，要重新看一眼。想免这一步就用方案 ② 或 ③。
- Tailscale 是 VpnService 的 tun，`adbd` 监听 `::`，所以经过 tun 的入站连接能正常被接受——这是它好用的原因。

---

## ② 把设备上的 adb server 直接开给 PC（PC 端零配对）

你已经有 Termux 的本机 adb，只要让它 **listen on all interfaces**，PC 的 adb 客户端就能直接挂到“设备上的 adb server”上，由设备自己去和本机 `adbd` 握手（配对码/密钥全在设备上，PC 不需要）。

```bash
# 设备 Termux 里
adb kill-server
adb -a -P 5037 nodaemon server &        # -a = 监听所有网卡
adb connect 127.0.0.1:<你现在的无线调试端口>   # 恢复本机 transport

# PC 上（每次开新终端设一次，或写进 ~/.zshrc / 系统环境变量）
export ADB_SERVER_SOCKET=tcp:100.x.y.z:5037
adb devices
adb shell
scrcpy            # 也认这个环境变量，直接能用
```

优点：PC 上永远不用配对、不用记端口（只要设备侧 Termux 重启后自动跑起来，配 `Termux:Boot`）。
缺点：**两边 adb 版本必须一致**（client 和服务端协议号不匹配时 client 会尝试 kill server，远程场景会失败）。用同一份 platform-tools / 同一个 Termux `android-tools` 包即可。

> 安全：5037 是明文 adb 协议，只在 Tailscale 网内开；**绝对不要**用端口映射把它暴露到公网。

---

## ③ 固定成 5555（传统做法）

已经连上一次 adb 时，直接让 `adbd` 换成明文 TCP 监听：

```bash
adb -s 100.x.y.z:43123 tcpip 5555
adb connect 100.x.y.z:5555
```

- 之后每次只要 `adb connect ip:5555`，PC 首次会弹「允许 USB 调试」（亮屏解锁点一下）。
- **注意**：这一步会把 `adbd` 从无线调试的 TLS 模式切到明文 5555，**多数机型两者可共存，个别 ROM 会顶掉无线调试**（表现为无线调试界面端口失效）。切之前先确认 Shizuku 已经在跑——Shizuku 的 server 是独立进程，`adbd` 重启不会杀它，但下次重启手机后它需要重新通过无线调试启动。
- 重启后失效，要重来一次。

---

## 关于「直接和 Shizuku 通信」

先把事实说清楚，免得你绕远路：

<details>
<summary><b>Shizuku 没有网络接口，这是设计如此</b></summary>

Shizuku 对外只有两条通道：

1. **Binder**：`moe.shizuku.server.IShizukuService`，通过 `ShizukuProvider` 分发给声明了 `moe.shizuku.manager.permission.API_V23` 的 App。Binder 不出设备。
2. **`rish`**：`rish` 脚本 + `rish_shizuku.dex`，用 `app_process` 以 shell 身份连到 Shizuku server 的本地 socket。同样不出设备。

而且——**Shizuku 的本质就是“uid 2000 的 shell”**。所以你在 PC 上 `adb shell` 拿到的权限，和 Shizuku 给 App 的权限是同一层级。远程场景下，`adb shell` 就是 Shizuku 的等价物，`pm` / `appops` / `settings` / `am` / `cmd` 全都能用。

所以：**如果你的目的是“远程执行特权命令”，方案 ① ② 已经解决了，不需要再碰 Shizuku。**
</details>

<details>
<summary><b>如果你确实要 binder 级 API（写工具/做自动化）</b></summary>

唯一现实做法是**在设备上放一个桥接 App**，把 Shizuku 能力包成 HTTP/WebSocket，再用 Tailscale 或 `adb forward` 暴露。骨架大约 30 行：

```kotlin
// build.gradle: 依赖 dev.rikka.shizuku:api + :provider
// AndroidManifest: <uses-permission android:name="moe.shizuku.manager.permission.API_V23"/>

fun runShell(cmd: String): String {
    val p = Shizuku.newProcess(arrayOf("sh", "-c", cmd), null, null)
    return p.inputStream.bufferedReader().readText() + p.errorStream.bufferedReader().readText()
}

// 直接拿系统服务 binder，绕过 adb shell 的文本解析
val pm = IPackageManager.Stub.asInterface(
    ShizukuBinderWrapper(SystemServiceHelper.getSystemService("package"))
)
pm.grantRuntimePermission(pkg, perm, 0)
```

然后用 NanoHTTPD / Ktor 起个 `127.0.0.1:8080`，PC 侧 `adb forward tcp:8080 tcp:8080` 或走 Tailscale 直连 `http://100.x.y.z:8080/exec?cmd=...`。

代价：要维护一个 App。收益：能拿到结构化返回、能调 `IPackageManager` 这类没有 shell 命令的 API。**除非你要做批量自动化，否则不值得。**

</details>

<details>
<summary><b>更轻的替代：Termux sshd / rish</b></summary>

- **Termux `sshd`**：PC `ssh -p 8022 u@100.x.y.z` 进 Termux（uid 10xxx），在里面跑本地 `adb`，等于“PC 上有个设备侧的跳板”。适合跑脚本，不适合 scrcpy。
- **`rish`**：把 `rish` + `rish_shizuku.dex` 放到设备上，可以从 Termux 拿到 shell uid 的 shell，**不需要 adb**。这对“设备重启后 Shizuku 还在、但无线调试没开”的场景有用，跟远程 PC 无关。
</details>

---

## 一句话建议

**装 Tailscale，用系统「无线调试」手动 `adb pair` + `adb connect`，就完了。** 如果你嫌每次看端口麻烦，再加方案 ②（设备 Termux 跑 `adb -a nodaemon server`，PC 设 `ADB_SERVER_SOCKET`），PC 端从此一条命令都不用拼端口。

Shizuku 在这条链路上帮不上忙——它和 `adb shell` 是同一权限层，远程要的就是 `adb shell` 本身。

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

~ $ adb kill-server
cannot connect to daemon at tcp:5037: Connection refused
~ $ adb -a -P 5037 nodaemon server &
[1] 16681
~ $ adb connect 127.0.0.1:39109
12-12 19:25:49.330 16681 17028 I adb     : tls_connection.cpp:92 [client]: Initializing adbwifi TlsConnection
12-12 19:25:49.331 16681 17028 I adb     : tls_connection.cpp:212 [client]: Starting adbwifi tls handshake
12-12 19:25:49.364 16681 17028 E adb     : tls_connection.cpp:291 [client]: Post-handshake SSL_peek failed [SSLV3_ALERT_CERTIFICATE_UNKNOWN]
12-12 19:25:49.364 16681 17028 I adb     : transport.cpp:1128 kicking transport 0xb400007819207000 127.0.0.1:39109
12-12 19:25:49.364 16681 17031 I adb     : transport.cpp:1227 127.0.0.1:39109: connection terminated: read failed
failed to connect to 127.0.0.1:39109
~ $
---
下一步怎么做

---
## 😀 默认助手 (7)

## 这个报错不是证书坏了，是"没配对"

```
Post-handshake SSL_peek failed [SSLV3_ALERT_CERTIFICATE_UNKNOWN]
```

这是 adb 无线调试的**标准"不信任此客户端"信号**：TLS 握手本身成功了，但 `adbd` 在握手后检查你的客户端公钥（`~/.android/adbkey.pub`），发现它不在 `/data/misc/adb/adb_keys` 里，于是回了 `certificate_unknown` 并踢掉连接。

`39109` 是**连接端口**，它天生就要求"先配对过"。所以现在缺的是 `adb pair` 这一步——你之前的"本机 adb 能用"大概是走了别的路（明文 5555 或别的 key），和这个 TLS 端口不是一回事。

---

## 立刻补齐配对（3 步）

**1. 手机上取配对端口**（和 39109 不是一个端口）

开发者选项 → 无线调试 → 点 **「使用配对码配对设备」** → 屏幕显示：

```
IP 地址和端口   192.168.x.x:41234      ← 这是配对端口
Wi-Fi 配对码    123456
```

这个对话框约 1 分钟不用就会关，也会在息屏后关，动作要快。

**2. Termux 里配对**

```bash
# 你的 adb server 还在跑（PID 16681），直接 pair
adb pair 127.0.0.1:41234 123456
```

成功会打印：

```
Successfully paired to 127.0.0.1:41234 [guid=adb-xxxxxxxx-XXXXXXXX]
```

> 如果 `127.0.0.1` 配对失败（个别 ROM 的配对服务只绑 wlan 网卡），换成手机的局域网地址试：`adb pair 192.168.x.x:41234 123456`。

**3. 再连一次**

```bash
adb connect 127.0.0.1:39109
adb devices          # 应看到  127.0.0.1:39109   device
adb shell echo ok
```

配对成功后**这对密钥会一直留在设备上**，以后同一 Termux 环境不用再配对；但无线调试关掉再开会换端口，要重新 `adb connect` 一次（`adb pair` 不用重做）。

---

## 把这条链路保持住

配对只是让**设备上的 adb server** 有了 transport，PC 那边还是靠 `ADB_SERVER_SOCKET` 挂过来。所以 server 必须常驻：

```bash
# 后台常驻 + 防止 Termux 被系统杀
termux-wake-lock
nohup adb -a -P 5037 nodaemon server >/dev/null 2>&1 &

# 顺手在 Termux:Boot 里加同样两行，开机自动起
```

然后 **PC 上**：

```bash
export ADB_SERVER_SOCKET=tcp:100.x.y.z:5037
adb devices
adb shell
```

⚠️ **关键提醒**：`5037` 只是设备本机端口。PC 要能连到它，**依然需要 Tailscale / 同局域网 / IPv6 入站放行**——这一步没解决，所有方案都一样连不上。如果你还没装 Tailscale，现在就是装它的时机。

⚠️ **版本一致**：PC 的 adb 和 Termux `android-tools` 的 adb 协议号必须匹配，否则 client 会尝试 kill 远端 server 然后失败。两边用同一份 platform-tools。

---

## 两条更省事的替代路线

<details>
<summary><b>路线 A：干脆让 PC 自己配对（跳过 Termux 这一层）</b></summary>

既然最终是 PC 要用，最直接的是：

```bash
# PC 上，走 Tailscale
adb pair 100.x.y.z:41234 123456
adb connect 100.x.y.z:39109
```

PC 自己的 `~/.android/adbkey` 被配对，之后直接连，**完全不依赖 Termux 和 5037**。Termux 那套只在你想"PC 零配对"时才值得。两者选一即可，别同时维护。

</details>

<details>
<summary><b>路线 B：一次配对后切成固定端口 5555（免看端口）</b></summary>

配对成功、`adb devices` 能看到设备后：

```bash
adb -s 127.0.0.1:39109 tcpip 5555      # 让 adbd 切成明文 TCP 监听
adb connect 127.0.0.1:5555
```

之后端口固定，PC 侧 `adb connect <可达IP>:5555` 即可（首次会弹「允许 USB 调试」，亮屏解锁点一下）。

代价：**会把 adbd 从无线调试的 TLS 模式切走**，无线调试界面显示"已断开"，Shizuku 的"通过无线调试启动"下次重启后要重新开无线调试。适合你确定不再用无线调试的场景。

</details>

---

## 顺手确认一下 server 真的在对外监听

```bash
pkg install iproute2        # 没装的话
ss -tlnp | grep 5037
# 期望：  *:5037   或   [::]:5037     ← 如果是 127.0.0.1:5037 说明 -a 没生效
```

如果是 `127.0.0.1:5037`，说明启动参数没吃到 `-a`，重来一次：`adb kill-server && adb -a -P 5037 nodaemon server &`。

**下一步就一条命令**：手机上点开「使用配对码配对设备」，把端口和码填进 `adb pair 127.0.0.1:<端口> <码>`。

---
## 🧑‍💻 User

~ $ adb kill-server
cannot connect to daemon at tcp:5037: Connection refused
~ $ adb -a -P 5037 nodaemon server &
[1] 16681
~ $ adb connect 127.0.0.1:39109
12-12 19:25:49.330 16681 17028 I adb     : tls_connection.cpp:92 [client]: Initializing adbwifi TlsConnection
12-12 19:25:49.331 16681 17028 I adb     : tls_connection.cpp:212 [client]: Starting adbwifi tls handshake
12-12 19:25:49.364 16681 17028 E adb     : tls_connection.cpp:291 [client]: Post-handshake SSL_peek failed [SSLV3_ALERT_CERTIFICATE_UNKNOWN]
12-12 19:25:49.364 16681 17028 I adb     : transport.cpp:1128 kicking transport 0xb400007819207000 127.0.0.1:39109
12-12 19:25:49.364 16681 17031 I adb     : transport.cpp:1227 127.0.0.1:39109: connection terminated: read failed
failed to connect to 127.0.0.1:39109
~ $ adb pair 127.0.0.1:43499 744700
12-12 19:28:01.803 16681 18422 I adb     : tls_connection.cpp:92 [client]: Initializing adbwifi TlsConnection
12-12 19:28:01.803 16681 18422 I adb     : tls_connection.cpp:212 [client]: Starting adbwifi tls handshake
12-12 19:28:01.822 16681 18422 I adb     : tls_connection.cpp:299 [client]: Handshake succeeded.
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1797074881.830919   18421 adb_wifi.cpp:87] Failed to rename /data/data/com.termux/files/home/.android/adb_known_hosts.pb: No such file or directory [2]
12-12 19:28:01.831 16681 18421 I native  : I0000 00:00:1797074881.830919   18421 adb_wifi.cpp:87] Failed to rename /data/data/com.termux/files/home/.android/adb_known_hosts.pb: No such file or directory [2]
12-12 19:28:01.831 16681 18421 I native  :
Successfully paired to 127.0.0.1:43499 [guid=adb-39c0618e-EAJsrz]
~ $ adb connect 127.0.0.1:39109
12-12 19:28:20.410 16681 18456 I adb     : tls_connection.cpp:92 [client]: Initializing adbwifi TlsConnection
12-12 19:28:20.410 16681 18456 I adb     : tls_connection.cpp:212 [client]: Starting adbwifi tls handshake
12-12 19:28:20.411 16681 18456 E adb     : tls_connection.cpp:279 [client]: Handshake failed in SSL_accept/SSL_connect [invalid library (0)]
12-12 19:28:20.411 16681 18455 I adb     : transport.cpp:1227 127.0.0.1:39109: connection terminated: write failed
12-12 19:28:20.411 16681 18456 I adb     : transport.cpp:1128 kicking transport 0xb400007819207200 127.0.0.1:39109
failed to connect to 127.0.0.1:39109

---
接下来如何操作

---
## 😀 默认助手 (7)

## 进展是好的：配对已经成功

`Successfully paired to 127.0.0.1:43499` —— 密钥已经写进设备的 `adb_keys` 了。现在这步 `SSL_accept/SSL_connect [invalid library (0)]` 是**另一个问题**：错误码 0 表示"对端在握手过程中直接把连接关了"，不是证书问题。

最常见的两个原因，按概率排：

1. **`39109` 这个端口已经过期**。打开「配对码」对话框会重建无线调试的 TLS 服务，端口会变。你用的是配对之前读到的旧端口。
2. **adb server 里有半死的 transport 缓存**（前面失败过两次），需要重置。

---

## Step 1：重置 server + 重读端口（先做这个）

```bash
# 1. 清掉脏状态
adb kill-server

# 2. 手机切到开发者选项 → 无线调试，确认开关是「开」
#    看主界面那行 IP:端口，不要用 39109，用现在显示的这个
#    （例：192.168.1.20:41733  →  取 127.0.0.1:41733）

# 3. 先不带 -a 起 server，连上再说
adb start-server
adb connect 127.0.0.1:<新端口>
adb devices
```

期望：

```
List of devices attached
127.0.0.1:41733    device
```

看到 `device` 再切回对外监听：

```bash
adb kill-server
adb -a -P 5037 nodaemon server &
adb connect 127.0.0.1:<新端口>
adb devices
```

> 🔑 **不用再 `adb pair`**。配对一次就够，密钥持久。只有端口会变。

---

## Step 2：如果拿不到/看不清端口，用 mDNS 自动查

Termux 里 adb 自带 mDNS 发现，能直接列出**当前活着的端口**，不用看屏幕：

```bash
adb mdns check
adb mdns services
```

输出里找：

```
adb-39c0618e-EAJsrz  _adb-tls-connect._tcp  127.0.0.1:41733
adb-39c0618e-EAJsrz  _adb-tls-pairing._tcp  -
```

`_adb-tls-connect._tcp` 那一行的端口就是你要连的。`guid=adb-39c0618e-EAJsrz` 和你配对时打印的一致，说明是同一台。

（mDNS 在 Termux 里偶尔拿不到组播，失败就回 Step 1 看屏幕。）

---

## Step 3：如果新端口还是同样的报错

那基本可以判定是 **Termux 这份 `android-tools` 的 adbwifi 客户端在 loopback 自连上有 bug**（配对能过、connect 不能过，这个组合在 Termux 的旧 adb 构建上有先例）。别在这上面继续耗，换下面两条路，都更省事：

<details open>
<summary><b>路线 A（最推荐）：让 PC 自己配对，彻底绕开 Termux</b></summary>

反正最终是 PC 要用 adb，Termux 这层中转本来就不必要：

```bash
# PC 上（走 Tailscale；手机端无线调试保持开启）
adb pair 100.x.y.z:<配对端口> <配对码>
adb connect 100.x.y.z:<连接端口>
adb devices
```

PC 的 platform-tools 是官方最新版，不存在 Termux 那份构建的兼容性问题。配对一次、之后只 `adb connect`。

Termux 里那套 `5037 -a` 可以整个删掉，少一层故障点。
</details>

<details>
<summary><b>路线 B（终极省事）：插一次 USB，`adb tcpip 5555`，之后再也不碰 TLS</b></summary>

如果你手边有数据线，这是**最干净**的方案——一次性干掉配对、端口漂移、TLS 握手全部问题：

```bash
# PC 上，手机插 USB，授权 USB 调试
adb devices
adb tcpip 5555                  # adbd 切成明文 TCP 5555
adb disconnect

# 拔线，之后走 Tailscale：
adb connect 100.x.y.z:5555
```

从此 PC 只有一条固定命令 `adb connect 100.x.y.z:5555`，重启手机后重做一次 `tcpip` 即可（可以用 Tasker / Termux:Boot 自动跑）。

代价：无线调试的 TLS 端口会被顶掉，Shizuku 重启后需要重新通过无线调试拉起。
</details>

---

## 顺手修掉那个 warning

```
Failed to rename .../adb_known_hosts.pb: No such file or directory
```

无害（只是没能缓存"已知主机"），但说明 `~/.android` 目录状态不干净：

```bash
ls -la ~/.android/
# 应该至少有 adbkey / adbkey.pub
# 缺文件的话：
mkdir -p ~/.android && chmod 700 ~/.android
adb keygen ~/.android/adbkey
```

**注意**：如果 `adb keygen` 重新生成了密钥，你刚才的配对就作废了，得重新 `adb pair` 一次。所以先 `ls` 确认，**只在 adbkey 真的丢了时才 keygen**。

---

## 下一步就两件事

1. `adb kill-server` → 重读手机上无线调试主界面的**当前端口** → `adb start-server && adb connect 127.0.0.1:<新端口>`。
2. 如果还是 `invalid library (0)`，直接走**路线 A**（PC 端配对）或**路线 B**（USB `tcpip 5555`），别在 Termux 的 adb 上继续调试了——投入产出比已经不划算。
