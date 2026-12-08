# Linux端口扫描方法

## 🧑‍💻 User

linux如何扫描局域网127.0.0.1开放的端口？

---
## 😀 默认助手 (7)

## 先澄清一个概念

`127.0.0.1` **不是局域网地址**，它是本机的回环地址（loopback，整个 `127.0.0.0/8`）。发往它的数据包永远不会经过网卡，只有本机能访问。

所以你的问题其实包含两件事：

| 目标 | 地址该怎么写 | 扫描意味着什么 |
|---|---|---|
| 扫**本机**监听的端口 | `127.0.0.1`、`localhost` | 查本机进程开了哪些端口，**不需要扫描**，直接查监听表即可 |
| 扫**局域网**其他机器 | `192.168.x.0/24`、`10.0.0.0/24` 等真实网段 | 需要进行主机发现和端口扫描，还可能受到对方防火墙干扰 |

---

## 一、查本机（127.0.0.1）开放端口

### 1. 最佳方式：直接读监听表（秒出结果，无需扫描）

```bash
# 现代系统（推荐）
sudo ss -tulnp

# 只看 TCP 且状态为 LISTEN
sudo ss -lntp

# 旧系统
sudo netstat -tulnp

# 按端口号排序，便于查看
sudo ss -tulnp | sort -k5
```

输出里 `Local Address:Port` 是 `127.0.0.1:631` 的只在本地可达；是 `0.0.0.0:22` 或 `*:22` 的则**外部也能访问**（同样可以用 `127.0.0.1:22` 访问到）。

> 加 `sudo` 才能看到其他用户的进程名；不加也能看到端口，只是 `users:(("..."))` 那列会是空的。

### 2. 用 nmap 主动扫描回环

```bash
# 扫描全部 65535 个 TCP 端口（-sT 免 root）
nmap -sT -p- 127.0.0.1

# 有 root 时用 SYN 扫描更快
sudo nmap -sS -p- 127.0.0.1

# 顺便识别服务版本
sudo nmap -sV -p- 127.0.0.1

# 常用端口快速版
nmap -sT -p 1-10000 127.0.0.1
```

### 3. 没装 nmap 的替代方案

<details>
<summary>bash /dev/tcp、nc、Python（点击展开）</summary>

```bash
# bash 内建 /dev/tcp，无需装任何东西（串行较慢）
for p in $(seq 1 65535); do
  (echo > /dev/tcp/127.0.0.1/$p) 2>/dev/null && echo "open: $p"
done

# GNU netcat 支持端口范围
nc -zvn 127.0.0.1 1-65535 2>&1 | grep succeeded

# Python 并发扫描
python3 - <<'EOF'
import socket, concurrent.futures
def chk(p):
    s = socket.socket(); s.settimeout(0.3)
    try:
        return p if s.connect_ex(("127.0.0.1", p)) == 0 else None
    finally:
        s.close()
with concurrent.futures.ThreadPoolExecutor(500) as ex:
    print(sorted(x for x in ex.map(chk, range(1, 65536)) if x))
EOF

# 直接看内核维护的表
cat /proc/net/tcp | awk 'NR>1 && $4=="0A" {print $2}'   # 0A = LISTEN
```
</details>

> ⚠️ 注意：扫 `127.0.0.1` 只能看到**本机视角**。如果本机 iptables 或 nftables 有 DNAT、REDIRECT、只绑定 `127.0.0.1` 的服务，或 Docker 端口映射，那么结论会与“外部能否访问”不同。要判断真实暴露面，必须**从另一台机器**扫本机的 LAN IP。

---

## 二、扫真正的局域网

### 1. 先确认自己的网段

```bash
ip -4 addr show          # 看本机 IP 和掩码
ip route                 # 看默认网关和网段
```

假设得到 `192.168.1.23/24`，网段就是 `192.168.1.0/24`。

### 2. 主机发现（哪些机器活着）

```bash
sudo nmap -sn 192.168.1.0/24
# 或
sudo arp-scan --localnet
ip neigh                 # 看 ARP 缓存（最快，但只有最近通信过的）
```

### 3. 端口扫描

```bash
# 扫常见端口
sudo nmap -sS -p 22,80,443,445,3389,3306 192.168.1.0/24

# 扫全端口（慢，建议配合 --min-rate）
sudo nmap -sS -p- --min-rate 2000 192.168.1.0/24

# 服务版本 + 系统识别
sudo nmap -sV -O 192.168.1.10

# 用 masscan 追求速度（先扫端口再 nmap 精扫）
sudo masscan 192.168.1.0/24 -p1-65535 --rate=5000
```

### 4. 关键参数速查

| 参数 | 作用 |
|---|---|
| `-sS` | SYN 半开扫描，快、隐蔽，**需 root** |
| `-sT` | 完整 TCP 连接，不需 root，较慢 |
| `-sn` | 只做主机发现，不扫端口 |
| `-p-` | 全部 65535 端口 |
| `-Pn` | 跳过主机发现，直接扫（对方禁 ping 时必加） |
| `-sU` | UDP 扫描（慢，DNS/SNMP 用） |
| `-T4` | 提速（局域网可用 `-T4`，别用 `-T5` 以免丢包） |
| `-oN out.txt` / `-oX` | 保存结果 |

---

## 三、合法性与风险提示

- **只扫描自己拥有或已获书面授权的网络/主机**。未经授权扫他人在很多司法辖区属违法行为。
- 局域网扫描可能触发 IDS/IPS 告警、被交换机端口安全策略阻断，甚至让老旧设备崩溃。
- 生产环境优先用 `ss`/`netstat` 查监听，而不是全端口扫描。
