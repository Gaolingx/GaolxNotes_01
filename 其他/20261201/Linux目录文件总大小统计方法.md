# Linux目录文件总大小统计方法

## 🧑‍💻 User

linux列出目录下文件总大小怎么做

---
## 😀 默认助手 (7)

## 最常用：`du`

```bash
# 整个目录（含所有子目录）的总大小
du -sh /path/to/dir

# 目录下每个文件/子目录各自的大小
du -sh /path/to/dir/*
```

`-s` 表示只汇总每个参数，不展开；`-h` 表示使用人类可读单位（K、M、G）。

## 只看当前这一层，并按大小排序

```bash
du -h --max-depth=1 /path/to/dir | sort -rh | head -20
```

`sort -rh` 按人类可读的大小逆序排列，这样就能很快看出哪个文件或子目录占用空间最大。如果还用 `du`，建议改成 `du -h -d 1`，效果相同，而且更短。

## 只统计“普通文件”，不把子目录算进去

如果目录下有一些体积很大的子目录，而你只想统计当前这一层文件的大小，可以用下面的命令：

```bash
# 汇总当前层所有普通文件的字节数
find /path/to/dir -maxdepth 1 -type f -printf '%s\n' | awk '{s+=$1} END {printf "%.2f MB\n", s/1024/1024}'

# 逐个列出当前层文件大小，并统计总和
find /path/to/dir -maxdepth 1 -type f -exec du -ch {} + | tail -1
```

想列出当前层的文件和子目录各自的大小（用 `du -sh dir/*` 会漏掉隐藏文件）：

```bash
du -sh /path/to/dir/* /path/to/dir/.[!.]* 2>/dev/null
```

## 需要精确字节数时

```bash
du -sb /path/to/dir        # 字节数，不含单位
du -sb --apparent-size /path/to/dir
```

## 容易出错的地方

| 问题 | 说明 |
|---|---|
| `du` 与 `ls -l` 结果不一致 | `du` 默认统计的是**磁盘实际占用**（按块取整，稀疏文件会更小）；加上 `--apparent-size` 才等于文件逻辑大小之和 |
| 硬链接被重复统计 | 在同一个命令行里 `du` 对同一 inode 只算一次；如果分开执行，就会重复计算 |
| 权限不足 | 遇到无权访问的子目录时，`du` 会报错，并且统计结果偏小，可以用 `2>/dev/null` 屏蔽错误，或者用 `sudo` 执行 |
| 符号链接 | 默认不跟随符号链接；需要跟随时加 `-L`，但要注意可能形成循环 |
| `ls -l` 里的 `total` | 这一行是块数，并非字节数，用 awk 求和时要先 `NR>1` 排除掉 |

## 更直观的交互式工具

```bash
ncdu /path/to/dir      # 可交互浏览、按大小排序、直接删除
gdu /path/to/dir       # 并行扫描，超大目录更快
dust                   # 树状图输出，无需安装依赖
```

`ncdu` 是排查“到底是谁占满了磁盘”时最省事的工具。
