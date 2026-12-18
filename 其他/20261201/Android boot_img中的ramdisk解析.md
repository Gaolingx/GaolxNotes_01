# Android boot.img中的ramdisk解析

## 🧑‍💻 User

解包android镜像中，boot.img的ramdisk是什么

---
## 😀 默认助手 (7)

## 一句话答案

**ramdisk 是 `boot.img` 中的第二个组成部分（仅次于 kernel），它是一个经过压缩的 cpio 归档（即 initramfs）。** 内核启动时，会把它解压进内存，作为最初的根文件系统（rootfs）；里面的 `/init` 程序负责运行第一阶段的初始化，挂载 `system`、`vendor` 等真实分区，再把执行流程交给真正的 init 进程。

因此，ramdisk 本质上是一个小型的根文件系统；它实际是一个能被内核解压并直接展开的 cpio 归档，并非一个磁盘镜像。

---

## ramdisk 在 boot.img 中的位置

Android boot image 的结构由 header 描述，header 中直接给出了各段的大小和偏移，因此在文件中，ramdisk 就是一段连续的字节流：

| header 版本 | 布局 |
|---|---|
| v0 / v1 / v2 | `header` → `kernel` → **`ramdisk`** → `second` → `recovery_dtbo`(v1) → `dtb`(v2) |
| v3 / v4（Android 10+，含 GKI） | `header` → `kernel` → **`ramdisk`** → `bootconfig`(v4) |

关键字段如下：

- `kernel_size`
- `ramdisk_size`
- `second_size`、`recovery_dtbo_size`、`dtb_size`

各段均按页（通常为 2048 字节）对齐。`ramdisk_size` 为 0 是**合法且常见**的情况，原因见后文。

---

## ramdisk 里面装了什么

这是一个精简到极致的 initramfs，内容随 Android 版本差异很大。典型情况如下：

```text
/
├── init                      # 第一阶段的 init（stage 1，或 system-as-root 时的 stub）
├── init.rc                   # 第一阶段 rc（含 import 语句）
├── ueventd.rc
├── first_stage_ramdisk/      # system-as-root 标志：内含 fstab.*，挂载后会 pivot
├── fstab.<hardware>          # 老版本放的位置；新版本移到 first_stage_ramdisk/
├── system/                   # system-as-root 布局下的空挂载点
├── metadata/                 # 空挂载点（FBE 加密元数据）
├── dev/  proc/  sys/         # 空挂载点
├── res/images/               # 关机充电（charger）动画图片
├── sbin/                     # 旧版本（≤ Android 9）的 init/shell 等
├── lib/modules/*.ko          # 旧版本的内核模块（现在多在 vendor_boot / vendor_dlkm）
├── apex/                     # 空挂载点（Android 10+）
└── force_normal_boot         # 空文件，标记走正常启动流程（非 recovery）
```

**判断依据**：如果 `ramdisk` 里有 `first_stage_ramdisk/`（或 `/system/init` 存在），这便是 **system-as-root** 布局。Android 10 之后这项设置被强制启用，`/system` 直接作为根，不再有独立的 `/` 分区。

---

## 格式与压缩

分两层，解包时都要处理：

1. **压缩层**：`gzip`、`lz4`（legacy frame，magic `0x184C2102`，Android 常用）、`lzma`、`xz`、`lzo`。
2. **归档层**：cpio **newc** 格式（magic `070701`）。
   - 注意：某些厂商镜像会把**多段 cpio 拼接**在一起，例如 `gzip(cpio A) + gzip(cpio B)`，需要循环解压、拼接（`magiskboot` 会自动处理）。

用 `file ramdisk` 可以发现压缩类型，识别不出时按 magic 逐个尝试。

---

## 实际操作：把 ramdisk 拿出来

### 方式一：AOSP 官方 `unpack_bootimg`

```bash
# 编译 or 直接下载 mkbootimg 工具集
unpack_bootimg --boot_img boot.img --out boot_out/
ls boot_out/
# boot_out/kernel  boot_out/ramdisk  boot_out/bootconfig ...
```

### 方式二：Magisk 的 magiskboot（最省事）

```bash
magiskboot unpack boot.img
# 输出: kernel  ramdisk.cpio  [dtb] [second] [extra] ...
# 它已经把压缩解掉了，ramdisk.cpio 是裸露的 cpio

mkdir rd && cd rd
cpio -idmv < ../ramdisk.cpio
```

### 方式三：纯手工（理解原理最好的方式）

```bash
# 1. 解析 header，读 kernel_size / ramdisk_size / header_version
python3 - <<'EOF'
import struct
h = open('boot.img','rb').read(4096)
magic, ksize, kaddr, rsize, raddr = struct.unpack('<8sIIII', h[:24])
ver = struct.unpack('<I', h[40:44])[0]
print(magic, 'kernel_size=', ksize, 'ramdisk_size=', rsize, 'header_version=', ver)
EOF

# 2. 按 2048 页对齐算出偏移并 dd 出来
python3 - <<'EOF'
import struct
d = open('boot.img','rb').read()
ksize, = struct.unpack('<I', d[8:12])
rsize, = struct.unpack('<I', d[16:20])
def page(x): return (x + 2047) // 2048 * 2048
off = 2048 + page(ksize)
open('ramdisk.gz','wb').write(d[off:off+rsize])
EOF

# 3. 识别并解压
file ramdisk.gz
gunzip -c ramdisk.gz > ramdisk.cpio   # 或 lz4 -d / xz -d
# 4. 展开
mkdir rd && (cd rd && cpio -idmv < ../ramdisk.cpio)
```

---

## 现代 Android 的重要变化（这通常会让人困惑）

<details>
<summary><b>Android 11+：ramdisk 分流到 `vendor_boot.img`</b></summary>

GKI（通用内核镜像）引入后，`boot.img` 只保留**通用**部分，厂商相关内容被移到 `vendor_boot.img`：

- `boot.img`：`kernel` + generic ramdisk（可能很小或为 0）
- `vendor_boot.img`：`vendor_ramdisk`（内核模块、first-stage init 的厂商部分）、`dtb`、`vendor_bootconfig`

`vendor_boot` 的 header（v3/v4）里有 `vendor_ramdisk_size`。**所以只解 `boot.img` 拿不到完整 ramdisk**，内核模块也会丢。
</details>

<details>
<summary><b>Android 13+：`init_boot.img` 独立出来</b></summary>

从 Android 13（GKI 2.0）起，generic ramdisk 被从 `boot.img` 中剥离，放进新的 **`init_boot.img`**：

- `boot.img`：只有 `kernel`（`header_version` 4），`ramdisk_size` 可能为 0
- `init_boot.img`：只有 ramdisk → **刷 Magisk 现在通常改这个**

因此，「解包 `boot.img` 找不到 ramdisk / ramdisk 为空」在 Android 13+ 的设备上属于正常现象。
</details>

<details>
<summary><b>boot 与 recovery 的 ramdisk</b></summary>

- `header_version ≤ 2`：recovery 使用独立 `recovery.img`，内部有自己的 ramdisk。
- `header_version ≥ 3`：支持「boot + recovery 合并」，recovery ramdisk 以 `vendor_ramdisk` 中的 `recovery_ramdisk` 类型存在，由 `androidboot.force_normal_boot=0/1` 切换入口。
- 这也解释了 ramdisk 里为什么会有 `force_normal_boot` 这个空文件。
</details>

---

## 常见误区

| 误解 | 事实 |
|---|---|
| ramdisk 是 ext4 镜像，可以 `mount -o loop` | 不行，它是 **cpio (initramfs)**，要用 `cpio -id` 展开 |
| ramdisk 就是 `system` 分区的内容 | 不是，它只包含挂载 `system` 所需的**最小**用户态 |
| `boot.img` 里一定有 ramdisk | v4 的 `boot.img` 可以完全不含 ramdisk |
| 解压出的 `ramdisk.cpio` 一定是单段 | 可能是多段拼接，`magiskboot` 会合并 |
| 里面能看到 `init.rc` 全部逻辑 | 只有第一阶段 rc；主逻辑在 `/system/etc/init/` |

如果你有具体的 `boot.img`（或某台设备的 Android 版本），告诉我 `header_version` 和设备型号，我可以直接说出该机的 ramdisk 应在哪个分区，并给出对应的解包命令。
