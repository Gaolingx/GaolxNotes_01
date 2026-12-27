# 安卓4G下IPv6单向不通排查

## 🧑‍💻 User

android系统无法通过4g ipv6 ping通设备，已知设备本身能ping6成功其他设备，反向不响应，但是wifi可以，如何解决？

---
## 😀 默认助手 (7)

## 先明确判断方向：卡在“去程”还是“回程”

“设备能 ping6 出去，别人 ping 它不回，WiFi 下正常”是一个很典型的**单向可达**问题。要解决它，必须先分清卡在哪条方向，否则会一直在改错地方。

一个决定性的判断实验分组（约 2 分钟就能判断出结论）如下：

| 实验 | 结果 | 说明 |
|---|---|---|
| ① 4G 手机 `ping6` 公网地址（如 `240c::6666`） | 通 | 手机 4G 的 IPv6 本身正常，去程没问题 |
| ② **设备主动** `ping6` 手机 4G 地址 | 通 | **回程到手机的入站路径没问题**，问题在设备入站方向 |
| ② | 不通 | 你手机 4G 的**入站方向被运营商过滤**，属于运营商的限制 |
| ③ WiFi 下手机 `ping6` 设备 | 通 | 说明设备上的服务、内核、地址在局域网内都正常 |
| ④ 公网 VPS 或其他宽带 `ping6` 设备 GUA | 通 | 设备的公网入站没被拦，问题在移动网络侧 |
| ④ | 不通 | 设备或它上游的路由器/防火墙默认丢弃入站包 |

> 判别逻辑的关键点是：**echo reply 从设备回到手机，走的就是“入站到手机”这条路径**。因此①通、②不通，几乎可以确定是 4G 侧入站过滤；①通、②也通，问题就在设备侧。

---

## 情形 A：手机 4G 的入站被运营商过滤（最常见）

国内 4G/5G 的 IPv6 普遍是“可出不可入”：运营商在省网或骨干侧对移网地址做了状态防火墙或入站丢弃，echo reply 回不到手机。这种现象和 Android 无关，换手机、换机型也一样。WiFi 之所以能通，是因为家庭宽带的入站限制宽松，或者两者本来就同在一个网段。

**能做的处理：**

1. **换 APN / 换运营商验证**：把 APN 协议设为 `IPv4/IPv6`（部分 APN 默认只有 IPv4 或 NAT64），再换 `cmnet`、`ctlte`、`uninet` 或换一张卡试。有的地区、有的卡入站策略不同。
2. **不要依赖入站**，改让**设备主动建连**，这是生产环境的正解：
   - MQTT / WebSocket 长连接，保活 30~60s，这样也顺便穿透了状态防火墙的会话老化。
   - WireGuard / Tailscale / ZeroTier：设备主动向公网端点建隧道，手机通过隧道访问；在双栈或纯 IPv6 下 Tailscale 的直连成功率很高。
   - 公网 VPS + `frp` / `ngrok` / `rathole` 反代。
3. IPv6 下的 P2P 打洞（WebRTC、STUN over IPv6）在移网下**不稳定**，因为运营商有状态防火墙和会话超时；做 demo 可以，做产品不建议。
4. 需要固定可达时，走**专线 / 企业 APN / 固定 IP 业务**，由运营商侧放通。

---

## 情形 B：设备侧入站被挡（地址类型 / 防火墙 / 路由）

按这个顺序查，90% 的情况在前两步。

<details>
<summary><b>B1. 先确认 WiFi 下 ping 的是哪个地址（最容易被忽略的坑）</b></summary>

```bash
# 设备上
ip -6 addr show
ip -6 route show
```

- 如果 WiFi 下手机 ping 的是 `fe80::`（链路本地）或 `fd00::/8`（ULA），那么 **4G 下必然不通**，因为它们本来就不可路由。
- 必须确认设备有 **GUA（`2000::/3`）地址**，并且该地址是通过 RA/SLAAC 或 DHCPv6 从上游正常获得的（而不是自己手配的、或路由器做 NAT66 的假地址）。
- 同时确认设备 GUA 的**前缀和上游路由器拿到的一致**（`/64` 派发正确、路由器没有只做 NAT66 不路由）。
</details>

<details>
<summary><b>B2. 抓包定位：包到没到设备</b></summary>

```bash
# 设备上监听（同时开着 4G 手机 ping）
tcpdump -ni any icmp6 and host <手机4G的IPv6地址>

# 防火墙/规则
nft list ruleset              # 或 ip6tables -S
ip6tables -L INPUT -n -v

# 回程路由与源地址选择（关键！）
ip -6 route get <手机4G地址>
# 输出里的 src= 就是回包源地址，必须和收到的目的地址一致
```

三种抓包结果对应三种病因：

| 设备看到 request | 设备回 reply | 结论 |
|---|---|---|
| 是 | 是 | **回程被拦**：运营商入站过滤，或回包源地址选错（多网卡/多前缀） |
| 是 | 否 | 设备内核或防火墙丢弃：补放行 `ipv6-icmp` |
| 否 | — | 路径被拦：设备上游路由器/防火墙 drop，或地址不可路由 |
</details>

<details>
<summary><b>B3. 需要放行的 ICMPv6 类型（别只放 echo-request）</b></summary>

```bash
# 最小可用集合
ip6tables -A INPUT -p ipv6-icmp --icmpv6-type 128 -j ACCEPT   # echo request
ip6tables -A INPUT -p ipv6-icmp --icmpv6-type 129 -j ACCEPT   # echo reply
ip6tables -A INPUT -p ipv6-icmp --icmpv6-type 1   -j ACCEPT   # destination unreachable
ip6tables -A INPUT -p ipv6-icmp --icmpv6-type 2   -j ACCEPT   # packet too big（MTU 黑洞元凶）
ip6tables -A INPUT -p ipv6-icmp --icmpv6-type 133:137 -j ACCEPT # RS/RA/NS/NA/Redirect
```

OpenWrt 用户：`uci show firewall` 里确认 `Allow-ICMPv6-Input` 这类规则存在，且 WAN 侧 zone 的 `input` 不是 `REJECT`。

> 如果“ping 小包通、大包不通”，基本就是 **packet too big 被过滤** 造成的 PMTUD 黑洞，而不是防火墙整体丢包。
</details>

<details>
<summary><b>B4. 多网卡 / 双栈设备的回程源地址问题</b></summary>

设备同时挂 WiFi 和 4G/有线时，从 A 口进来的包，回包可能被默认路由带到 B 口出去，源地址也选成了 B 口的地址，对端会直接丢弃（IPv6 没有 NAT 兜底，源地址必须可达）。

```bash
# 确认源地址选择
ip -6 route get <对端地址> from <收到的目的地址>
# 加策略路由，保证回包从入口接口出
ip -6 rule add from <设备GUA> lookup 100
ip -6 route add default via <上游> dev <入口接口> table 100
```

同时关掉 IPv6 隐私临时地址（`net.ipv6.conf.<if>.use_tempaddr=0`），用稳定地址，避免对端缓存了过期地址。
</details>

---

## 情形 C：手机 4G 根本没有可用的 IPv6

- 检查 `adb shell ip -6 addr show dev rmnet_data0`：有没有 `2000::/3` 的 GUA。
- 只有 `v4-rmnet_data0`（CLAT）说明是 **464XLAT / NAT64** 环境：此时 IPv4 目标走不通，只能用域名、走 DNS64，或直接用 IPv6 字面量。
- `adb shell ip -6 route` 看默认路由是否指向 `rmnet_data0`。
- 关掉 **always-on VPN、Clash/Surge/AdGuard/NetGuard** 这类会接管网络的 App，它们在移动数据下更容易拦截。
- 关掉「流量节省程序」「后台数据限制」，并用 `adb shell dumpsys deviceidle` 确认没有处于 Doze（Doze 会限制网络）。
- 换 `ping -6 -I rmnet_data0 <地址>` 显式绑定接口试一次（Android 10+ 上 `ping6` 可能不存在，用 `ping -6`）。

---

## 实操建议顺序

1. 跑上面的实验组判断分组 —— **先分清 A 还是 B，再动手**。
2. 属于 A：别在手机上继续折腾，直接上 **Tailscale/WireGuard 隧道** 或 **MQTT 长连接**，这是移动网络下最省事的方案。
3. 属于 B：优先查 **地址是不是 ULA/link-local**，其次查 **设备及其上游路由器的入站防火墙**，最后查 **多网卡回程路由**。
4. 加固时记得放行 `packet too big`，否则 TCP 大包会神秘卡死。

如果你能提供两组信息——**设备 `ip -6 addr` 的输出**，以及**设备抓包时 4G 手机 ping 的原始结果**——我可以直接帮你定位到具体是哪一层的规则拦掉的。
