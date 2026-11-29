# 手机SoC屏蔽EL2与虚拟化的原因

## 🧑‍💻 User

不知道为什么手机的soc一直要坚持屏蔽半虚拟化 骁龙/天玑都这样

---
## 😀 默认助手 (7)

## 先澄清一个点：手机上被屏蔽掉的主要是 EL2，并非“半虚拟化”

“半虚拟化”（paravirtualization）本身是一种**软件技术**：guest 知道自己运行在 hypervisor 上，于是用 hypercall 和 virtio 这类专门接口代替陷入模拟。它并不依赖任何硬件扩展，按道理没人能“屏蔽”它，除非你先有 hypervisor。

真正被手机 SoC 藏起来的是 **ARMv8 的 EL2（Hypervisor 异常级）和配套的 stage-2 MMU**。没有 EL2，你就当不了 hypervisor，想运行 KVM、Xen 这类全虚拟化或半虚拟化宿主都没有机会。社区里说的“手机不让虚拟化”，指的就是这件事。

| 异常级 | 角色 | 手机上实际运行的内容 |
|---|---|---|
| EL0 | 用户态 | App |
| EL1 | 内核态 | Android/Linux 内核（**只能运行到这里**） |
| EL2 | Hypervisor | 厂商固件自己的 hypervisor |
| EL3 / S-EL1 | Secure Monitor / TEE | TrustZone、Keymaster、DRM |

所以，你在手机上看到的真正的现象是：内核检测到 `ID_AA64PFR0_EL1.EL2 = 0`，或者虽然 EL2 物理存在，但启动链根本没有把它交给非安全世界，于是 `CONFIG_KVM` 一加载就失败，`/dev/kvm` 也不存在。

---

## EL2 实际由厂商固件占用

这是关键：近年手机的 EL2 **确实被占用了**，并非没有被实现。

| 厂商 | EL2 上运行的内容 | 对普通 OS 的结果 |
|---|---|---|
| 高通 | Gunyah（开源 type-1 hypervisor）+ QHEE，部分机型还运行 DSP/安全相关子服务 | Linux 停在 EL1，没有 KVM |
| 联发科 | 自家 hypervisor（GenieZone 那一套）+ Microtrust TEE 生态 | 同样停在 EL1 |
| Google Pixel | **pKVM**（Android 13 起） | 内核本身成了 pKVM 的“客户机”，只能通过受限接口创建虚拟机 |
| 苹果 | 自家 hypervisor（iOS 一直如此） | 不对外提供 |

讽刺的地方在这里：你在 Pixel 上通过 AVF 运行 Debian 或 microdroid 时，**得到的恰恰是一整套半虚拟化接口**（PVIO、virtio）。被屏蔽的是“你自己当宿主”这件事，并非半虚拟化本身。

---

## 厂商坚持这么做的原因

<details>
<summary><b>1. 安全与可信链：这是最重要的一条</b></summary>

手机的钱包、支付、Netflix L1、Play Integrity 硬件证明，全都依赖“从 BootROM 到 TEE 的可信链”。一旦把 EL2 交给非安全世界的内核，就相当于把最外层的隔离层交给用户可改动的代码。

- 恶意 hypervisor 可以**伪造或隐藏**对 secure world 的访问痕迹，也可以绕开基于内核的检测（root 检测、反外挂、反模拟器）
- 反过来，hypervisor 级别的 rootkit 是现有 Android 安全模型里最可怕的形态：它比内核 root 更隐藏，重装系统也难以清除
- DRM 强隔离（Secure Video Path）在骁龙上就是靠 hypervisor + TEE 两级实现的

厂商的立场很明确：**虚拟化的钥匙必须握在自己手里**。
</details>

<details>
<summary><b>2. 一颗芯片，多个 SKU：手机、车机、PC 共用同一颗</b></summary>

高通同一代 die 会出现在手机（SM 系列）、车机（SA 系列）、Windows on ARM（Snapdragon X）上。车机和 PC 侧**确实需要** hypervisor 来做多系统隔离、IVI 与仪表分离。

结果就是：hyp 固件在这些平台上是标配，手机 SKU 只是“顺便也开着”。为手机单独做一套“把 EL2 让给 Linux”的固件配置，等于多一条验证线、多一堆 CVEs 要背、多一轮运营商和 Google 认证，商业上完全不划算。
</details>

<details>
<summary><b>3. 支持成本与“别把手机当 PC”</b></summary>

如果放开 EL2，用户就能安装 Windows、安装各种 Linux 发行版；这会带来一堆厂商无法支持的问题，包括功耗、热、充电协议、modem 不工作、相机不工作，以及投诉和退货。而 OEM 的 KPI 是“稳定出货”，并不是“可玩性”。

反过来说，老机器能玩的原因也很清楚：SDM845、SDM855 那一代，高通 Android 侧根本没有启用 hypervisor，ABL 就把 EL2 留给了 Linux；解锁后刷主线内核，社区确实有成功运行 KVM 的案例。**到了近几代，hyp 成为默认开启后，这条路就基本被堵上了。**
</details>

<details>
<summary><b>4. 认证与合规成本</b></summary>

GKI、CDD、CTS、运营商入库、金融级安全评估，都对“谁能运行在 EL2”有隐含要求。对外开放 EL2 意味着要给一个不受控的宿主提供 stage-2 隔离正确性保证，这需要额外的安全评估，而且没人愿意为它付费。
</details>

<details>
<summary><b>5. 面积与验证成本（仅对低端 SoC 成立）</b></summary>

在 ARM 的 IP 配置里，EL2 是可裁剪的。部分低端或 IoT 芯片干脆**不实现** EL2，既省面积也省验证；这种情况下，EL2 是真的没有，并非仅在逻辑上被禁用。
</details>

---

## 如果想在手机上运行虚拟机，还有哪些路径

- **官方渠道**：Android 的 AVF 加 microdroid，以及 Android 16 起 Pixel 上的“Linux 终端”（pKVM 下的 Debian 虚拟机）。你能运行 Linux，但虚拟机由框架管理，payload 需要签名，不能任意自定义内核。
- **QEMU TCG**：不需要虚拟化支持，纯软件模拟，能在 Termux 里运行，但速度大约慢一个数量级，只适合做玩具或跑老系统。
- **容器可以，虚拟机不行**：proot、chroot 这类方案完全依赖 EL0/EL1，因此可用；但它们不是虚拟化。
- **老设备或开发板**：高通 QRB/QRD 机器人板、车机板这类“给你 hyp 控制权”的 SKU，是真正能把 EL2 拿回来的地方。
- **解锁 bootloader 后**：现代机型基本无效，因为 EL2 的配置在签名的 ABL 和 hyp 固件里，刷内核改不了。

---

## 如何检查自己手机的实际情况

```bash
# 有没有 KVM 设备节点
ls -l /dev/kvm

# 内核是否报过相关线索
dmesg | grep -iE 'kvm|hyp|gunyah|geniezone|pkvm'

# 设备树里有没有 hypervisor 节点
ls /proc/device-tree/ | grep -i -E 'hyp|virt'

# 被 hyp 占掉的内存区域（能看出来 reserved 段）
grep -iE 'hyp|gunyah' /proc/iomem
```

如果 `dmesg` 里出现 `kvm: no hardware support`，或者 `ID_AA64PFR0_EL1.EL2` 读到 0，就说明 EL2 对你不可见。这不能简单地归结为某个 CONFIG 没有开启。

---

**一句话总结**：手机 SoC 封锁的其实是“让用户自己当 hypervisor”的权限（EL2 加 stage-2），而半虚拟化只是它顺带提供给你的东西。这么做同时满足了 DRM 和支付安全、自家 hypervisor 复用（车机/PC）、以及“别指望手机变成 PC”这三件事，三个理由加起来，没有哪个 OEM 有动力给用户解锁。
