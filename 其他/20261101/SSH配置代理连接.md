# SSH配置代理连接

## 🧑‍💻 User

ssh连接服务器 走系统代理

---
## 😀 默认助手 (7)

## 先确认两件事

1. **代理端口**：Clash 一般是 `7890`（混合端口，也可当 HTTP 用）/ `7891`（SOCKS5）；v2rayN 是 `10808`（SOCKS5）和 `10809`（HTTP）；Surge、Mac 上的各自再查。
2. **代理类型**：SOCKS5 还是 HTTP CONNECT。下面两种都给了写法。

SSH 本身**不读系统代理设置**（不像浏览器和 curl 会自动读环境变量），必须显式配置 `ProxyCommand`。

---

## 方案一：写进 `~/.ssh/config`（推荐）

```
Host myserver
    HostName 1.2.3.4
    User root
    Port 22
    ProxyCommand nc -X 5 -x 127.0.0.1:7890 %h %p
```

`%h` `%p` 是 SSH 传入的目标主机名和端口，**必须保留**。配置完 `chmod 600 ~/.ssh/config`。

### 各平台对应的 `ProxyCommand`

| 环境 | 工具 | SOCKS5 写法 | HTTP CONNECT 写法 |
|---|---|---|---|
| Linux / macOS | `nc`（OpenBSD 版） | `nc -X 5 -x 127.0.0.1:7890 %h %p` | `nc -X connect -x 127.0.0.1:7890 %h %p` |
| Linux / macOS | `ncat`（nmap） | `ncat --proxy 127.0.0.1:7890 --proxy-type socks5 %h %p` | `--proxy-type http` |
| Linux / macOS | `socat` | `socat - SOCKS4A:127.0.0.1:%h:%p,socksport=7890` | 用 `nc` 更省事 |
| Windows（Git for Windows 自带） | `connect.exe` | `connect -S 127.0.0.1:7890 %h %p` | `connect -H 127.0.0.1:7890 %h %p` |

Windows 上路径带空格要加引号：

```
Host myserver
    HostName 1.2.3.4
    ProxyCommand "C:\Program Files\Git\mingw64\bin\connect.exe" -S 127.0.0.1:7890 %h %p
```

> ⚠️ Debian/Ubuntu 默认装的可能是 `netcat-traditional`，**不支持 `-X`**。先 `nc -h` 看有没有 `-X`，没有就 `sudo apt install netcat-openbsd`。

---

## 方案二：不写配置，临时用

```bash
ssh -o ProxyCommand='nc -X 5 -x 127.0.0.1:7890 %h %p' root@1.2.3.4
```

先这样验证通了，再落到配置文件里。

---

## 方案三：proxychains（不动 SSH 配置）

适合「想让所有命令走代理」的场景。

```bash
# ~/.proxychains/proxychains.conf 末尾
[ProxyList]
socks5 127.0.0.1 7890
```

```bash
proxychains4 ssh root@1.2.3.4
```

macOS 装 `brew install proxychains-ng`，配置文件在 `/usr/local/etc/proxychains.conf`。

---

## 方案四：已有另一台能连的机器 → ProxyJump

如果有跳板机，不需要本地代理：

```
Host target
    HostName 10.0.0.5
    ProxyJump jumpuser@jump.example.com
```

---

<details>
<summary>常见坑（点开）</summary>

- **DNS 解析位置**：`nc -X 5` 和 `connect -S` 都是让代理端做域名解析（等价 `socks5h`），目标域名被污染时也能连通。`nc -X connect`（HTTP）是本地解析后发 `CONNECT host:port`，通常也没问题。
- **代理只开了 HTTP 端口**：把 `-X 5` 换 `-X connect`，或用 `connect -H`。
- **`Host *` 全局代理要慎用**：内网机器、Git 服务器等会一起被代理，可能连不上。建议按需给每个 Host 单独加，或用 `Match` 块控制范围。
- **HTTP 代理要认证**：`connect -H user:pass@127.0.0.1:7890 %h %p`。
- **验证是否生效**：`ssh -vvv host` 输出里会有 `Executing proxy command: ...`；或单独测端口 `nc -X 5 -x 127.0.0.1:7890 -v 1.2.3.4 22`。
- **macOS 系统代理 ≠ SSH 代理**：系统设置里的「网络代理」只影响 Cocoa/CFNetwork 应用，命令行工具一律不认。

</details>

---

告诉我你的**操作系统**和**代理软件/端口**，我可以直接给你一份能粘贴的完整 `~/.ssh/config`。
