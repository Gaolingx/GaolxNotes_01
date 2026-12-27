# Android WiFi ADB的IPv6连接

## 🧑‍💻 User

android wifi adb可以用ipv6连接吗？

---
## 😀 默认助手 (7)

## 结论：可以，但地址必须用方括号包住端口，且新版 platform-tools 和较新的 adbd 才可靠

### 1. 正确写法

```bash
# 全局 IPv6
adb connect [2408:8207:1234:5678::1]:5555

# 链路本地地址（fe80:: 开头）必须带 zone/scope
adb connect [fe80::1234:56ff:fe78:9abc%wlan0]:5555     # Linux/macOS，% 后是“主机”网卡名
adb connect [fe80::1234:56ff:fe78:9abc%12]:5555         # Windows，% 后是接口索引
```

要点：

- **端口必须写在 `]:` 后面**。写成 `adb connect fe80::1:5555` 会被整体当成一个 IPv6 地址（最后一个 `:5555` 被当作地址的一部分），端口就丢了。
- 裸 IPv6 **不带端口**是合法的，走默认 5555：`adb connect fe80::1%wlan0`（解析器把“没有点号、冒号数 2~7”的串视为无端口 IPv6）。
- `%` 不要写成 `%25`（不是 URL，adbd/adb 会原样交给 `getaddrinfo`）。
- 连上后序列号就是 `[addr]:port`，多设备时记得加引号，防止 shell 把 `[` 当通配符：

```bash
adb -s '[fe80::1%wlan0]:5555' shell
```

### 2. 两端到底支不支持

| 侧 | 行为 |
|---|---|
| adb 客户端（host） | `adb connect` 的目标串由 `ParseNetAddress` 解析，**原生支持 `[v6]:port` 与裸 IPv6**；连接用 `getaddrinfo(AF_UNSPEC)`，IPv6 字面量可直连 |
| adbd（设备端） | `adb tcpip` 与 Android 11+ 无线调试的 TLS server **都用同一个 any-addr 绑定**：`network_inaddr_any_server` → `socket_inaddr_any_server`，内部是 `AF_INET6` + `in6addr_any`（`::`）。Linux/Android 默认 `net.ipv6.bindv6only=0`，所以是**双栈**，IPv4 也照常能连 |

也就是说：**设备端默认就在 `::` 上监听，IPv6 能不能用主要卡在客户端解析写法和网络可达性上**，不是 adbd 只监听 IPv4。

<details>
<summary>源码依据（AOSP main）</summary>

- `socket_spec.cpp` → `parse_tcp_socket_spec` → `android::base::ParseNetAddress`，其中显式处理 `[::1]:123` 形式；listen 时若 host 为空则调 `network_inaddr_any_server(port, SOCK_STREAM, error)`。
- `sysdeps.h`（!\_WIN32 分支）：`network_inaddr_any_server` = `socket_inaddr_any_server(port, type)`。
- `system/core/libcutils/socket_inaddr_any_server_unix.cpp`：`sin6_family = AF_INET6; sin6_addr = in6addr_any;`
- `daemon/adb_wifi.cpp`：`TlsServer::Start()` 里 `network_inaddr_any_server(port_, SOCK_STREAM, &err)`，即无线调试也是双栈监听。

</details>

### 3. 常见失败原因（按概率排序）

1. **platform-tools 太旧**：老版本 `adb connect` 对 IPv6 支持残缺（报 `bad port number` / `unable to connect`）。建议 r34+。
2. **链路本地地址没带 zone**，或 zone 用了“手机侧”的网卡名（`wlan0` 是**你电脑**的网卡名）。
3. **公网 IPv6 被 CPE/路由器防火墙拦入站**。IPv6 没有 NAT，但家用路由器默认“禁止入站”，运营商光猫的 IPv6 防火墙尤其严；手机上有地址 ≠ 能连。
4. **隐私扩展/临时地址**：手机 SLAAC 地址会轮换，昨天能连的地址今天失效。想稳定就用固定后缀（关闭 privacy extensions）或走 mDNS。
5. **端口是随机的**（无线调试每次开关都变），别硬编码上次的端口。

### 4. 排查命令

```bash
# 1) 拿手机的 IPv6 地址
adb shell ip -6 addr show wlan0

# 2) 确认 adbd 在监听（:: 表示双栈）
adb shell 'cat /proc/net/tcp6' | head
# 或 adb shell netstat -ln | grep 5555

# 3) 连通性
ping6 <phone-v6>
nc -6 -vz <phone-v6> 5555

# 4) 连接
adb connect [<phone-v6>]:5555 && adb devices
```

### 5. 实在连不上时的绕行

在一台双栈机器（或你的电脑）上做 TCP 中继，让 adb 只看到 IPv4：

```bash
socat TCP4-LISTEN:15555,fork TCP6:[2408:...:1]:5555
adb connect 127.0.0.1:15555
```

> 注：Android 11+ 的 `adb pair` 走同一套 tcp spec，写法一样：`adb pair [<v6>]:<pairPort> <code>`；mDNS 自动发现用的是实例名而不是地址，跨 IPv6 网络时通常直接手写地址更省事。
