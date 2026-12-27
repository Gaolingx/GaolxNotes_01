# BLAST BufferQueue 和 Garlloc 是什么

## 🧑‍💻 User

BLAST BufferQueue 和 Gralloc 是什么

---
## 😀 默认助手 (7)

# BLAST BufferQueue 与 Gralloc

这两个东西都属于 Android 图形栈里**最底层**的部分，但职责完全不同，容易混为一谈。先给结论：

| | **Gralloc** | **BufferQueue / BLAST** |
|---|---|---|
| 全称 | Graphics Memory Allocator | BufferQueue（BLAST 是它在 SurfaceFlinger 侧的实现形态） |
| 解决的问题 | **显存从哪来、长什么样**（分配 + 格式/布局描述） | **这块内存怎么在进程间流转、何时可复用**（生产者与消费者队列） |
| 层次 | HAL（厂商实现） | framework native（`libgui` / `SurfaceFlinger`） |
| 核心对象 | `buffer_handle_t` / `AHardwareBuffer` | `IGraphicBufferProducer` / `BufferQueueCore` |
| 引入版本 | 一直存在（Android 1.x 起）；gralloc4 是 AIDL 化 | BufferQueue 一直存在；**BLAST 于 Android 11 引入** |

一句话概括两者关系：**BufferQueue 管理的是“一组已经由 Gralloc 分配好的 buffer 的使用权”，Gralloc 管理的是“buffer 本身背后的物理内存”**。

---

## 一、Gralloc：图形内存分配器

### 1. 它到底做什么

`allocate()` 的典型入参是 `width, height, pixel format, layerCount, usage flags`，返回一个 `buffer_handle_t`（本质是 `native_handle_t`，里面携带 dma-buf fd）。这个 handle **可以通过 Binder 跨进程传递**，收到 fd 的进程 mmap 一下就能访问同一块物理内存——**图像数据全程零拷贝**，这也是 BufferQueue “只传 handle 不传内容”的基础。

关键点：Gralloc 并不只是 `malloc`。它真正的价值在于**格式协商**：

- 生产者说格式是 `RGBA_8888`，但 usage 里只声明了 `HW_TEXTURE`（CPU 不碰），Gralloc 就完全可以返回 BGRA 排列、甚至非线性的 swizzle/tile 布局、厂商私有压缩格式；
- 如果同时声明了 `SW_READ_OFTEN`（CPU 要读），布局就必须退化成线性、CPU 可理解的排布。

所以 **usage flags 必须由生产者和消费者一致约定**，否则会出现“花屏 / 颜色通道错位”这类经典问题。

### 2. HAL 演进

| 版本 | 形态 | 说明 |
|---|---|---|
| gralloc0 (`gralloc.h`) | legacy `.so`，`hw_get_module()` | Android 8 之前 |
| gralloc3 | HIDL：`android.hardware.graphics.allocator@3.0` + `mapper@3.0` | Android 8~10，**分配与映射拆成两个接口** |
| gralloc4 | AIDL：`IAllocator` + `IMapper`（`hardware/interfaces/graphics/allocator/`、`mapper/`） | Android 11+，当前标准 |

拆成 **allocator + mapper** 是重要设计：allocator 只管“分配/导入”，mapper 只管“查询元数据 + CPU 上锁读写”。因为很多场景（比如 app 从相机拿到 buffer）只需要 mapper 能力。

### 3. 调用链（从上到下）

```
App / 系统进程
  AHardwareBuffer (NDK)  /  GraphicBuffer (libui)
        ↓
  GraphicBufferAllocator  ←单例→  GraphicBufferMapper
        ↓ (binder, AIDL)
  android.hardware.graphics.allocator.IAllocator   ← 独立进程的 HAL service
  android.hardware.graphics.mapper.IMapper
        ↓
  厂商 gralloc .so（常基于 libdrm / 自研驱动）
        ↓
  kernel: /dev/dma_heap/*（Android 11 前是 ION）、CMA、carveout
```

> 注意：**Gralloc 是 binderized service**（独立进程），所以“分配一块 buffer”本身就是一次 IPC。这也是 buffer 池化的动机之一。

<details>
<summary><b>gralloc4 里能查到的元数据（展开看）</b></summary>

`IMapper::get()` 支持的标准 metadata：

- `WIDTH` / `HEIGHT` / `PIXEL_FORMAT_REQUESTED` / `PIXEL_FORMAT_FOURCC` / `DATASPACE`
- `STRIDE` / `PLANE_LAYOUTS` / `ALLOCATION_SIZE`（这块最容易踩坑，stride ≠ width）
- `USAGE` / `PROTECTED_CONTENT`
- `COMPRESSION`（AFBC 等）
- 视频/HDR 相关：`SMPTE2086`、`CTA861_3`、`HDR10_PLUS`、`BLEND_MODE`、`PARCELABLE_FD`
- 厂商自定义 metadata（`getSupportedMetadata` 里枚举）

</details>

<details>
<summary><b>Protected buffer 与 DRM（展开看）</b></summary>

`GRALLOC_USAGE_PROTECTED` 的 buffer **只能走硬件保护通路显示**（HWC 的 overlay plane），SurfaceFlinger / GPU 都无法读取内容。Widevine L1 必须用 SurfaceView 走这条路；一旦 HWC 退化成 GPU 合成，受保护视频就会直接消失（黑屏），这是 DRM 播放黑屏排查的常见根因。

</details>

---

## 二、BLAST BufferQueue

### 1. 先理解原生 BufferQueue

BufferQueue 是**一个 buffer 池 + 两条队列**，把“生产者”和“消费者”解耦。四个核心调用：

```cpp
dequeueBuffer()  // 生产者：要一个空闲 slot（可能阻塞 / 返回错误 / 丢弃旧帧）
queueBuffer()    // 生产者：填好数据，连同 fence 交回去
acquireBuffer()  // 消费者：取最新一帧（拿到 acquire fence）
releaseBuffer()  // 消费者：用完还回来（release fence 表示何时可重写）
```

同步靠 **sync fence**（`acquire_fence` / `release_fence`）而非阻塞等待，这是 Android 图形管线能做到流水线并行、低延迟的根本（见官方 [Synchronization framework](https://source.android.com/docs/core/graphics/sync)）。运行模式有三种：同步式（阻塞）、非阻塞（报错）、丢弃式（如 TextureView 场景）。

### 2. Android 11 之前的老模型及其痛点

老架构里，**`BufferQueueCore` 分配在 App 进程**，SurfaceFlinger 只是通过 Binder 拿着 consumer 端的代理去 `acquireBuffer`：

```
┌──────────── App 进程 ────────────┐        ┌──── SurfaceFlinger 进程 ────┐
│  Surface                         │        │  Layer                      │
│   ├─ IGraphicBufferProducer      │        │   └─ BufferQueueConsumer    │
│   └─ BufferQueueCore (slot 表)   │◄───────┼───  (binder 代理)          │
└──────────────────────────────────┘        └─────────────────────────────┘
```

痛点：

1. **buffer 状态的所有权在 app 侧**，SF 处理 buffer 时其生命周期元数据却由另一个进程管理，一致性/安全边界都很别扭；
2. **buffer 提交与图层属性更新是两次独立 IPC**（`queueBuffer` + `Transaction`），中间能被打断 → SurfaceView 缩放时出现**一帧几何尺寸与 buffer 尺寸不匹配**（闪烁、黑边、拉伸）；
3. SurfaceView 的 producer 在 app 进程、consumer 在 SF，跨进程交互路径长，难以做精细的帧率/latch 控制。

### 3. BLAST 的做法

> BLAST 一般展开为 *BufferQueue Logic At SurfaceFlinger*（不同文档写法略有出入，不必纠结缩写）——核心就一句话：**把 BufferQueue 搬进 SurfaceFlinger 进程**。

```
┌──────── App 进程 ────────────┐        ┌────────── SurfaceFlinger 进程 ──────────┐
│  Surface                     │        │  BLASTBufferQueue                        │
│   └─ IGraphicBufferProducer  │        │   ├─ BufferQueueCore / Producer / Consumer│
│      （只是一个 binder 代理）│◄──────►│   └─ BLASTBufferItemConsumer              │
└──────────────────────────────┘        │  Layer ── latch buffer 与 transaction 同一帧│
                                        └──────────────────────────────────────────┘
```

要点：

- **BufferQueue 的实现没有消失**，`BufferQueueCore/Producer/Consumer` 仍然存在，只是实例化位置变成了 SF；`BLASTBufferQueue` 是 SF 侧的“宿主”类，app 侧的 `Surface` 持有的 `IGraphicBufferProducer` 指向它。
- buffer 分配依然发生在 **producer 进程**（`GraphicBufferAllocator` → gralloc allocator service），SF 只是通过 handle 拿到同一块 dma-buf。**所以 BLAST 并不减少 Gralloc，只是重新安排了 buffer 队列的所有权。**
- **原子提交（最重要的收益）**：`queueBuffer` 携带的 buffer 可以和 `Transaction` 里的几何/裁剪/变换等属性在**同一次 latch**中生效，从根本上消除了“尺寸错帧”。
- **`TransactionCompletedListener`**：producer 能得知“这批状态何时真正被 SF 应用”，从而安全复用 buffer（帧率控制、`setFrameRate` 精确生效依赖它）。
- Android 12 起，`SurfaceControl.Transaction#setBuffer(SurfaceControl, HardwareBuffer)` 让**直接给图层塞 buffer**成为公开 API，这正是 BLAST 架构才做得自然的事。

<details>
<summary><b>BLAST 直接带来的能力（展开看）</b></summary>

- **SurfaceView 彻底重写**：不再依赖老的跨进程 producer/consumer 交互，改为 App 侧持 `BLASTBufferQueue` + `SurfaceControl`，通过与窗口同步的 transaction 提交 buffer。这解决了长期存在的 SurfaceView 白边/黑边/位置跳变问题。
- **Buffer stuffing（Android 12+）**：buffer 池在 SF 侧，producer 可以在 SF 消费前预先排队多帧，减少“等 dequeue”造成的抖动，让 SurfaceView 的送帧节奏更贴近显示节奏。
- **Per-layer frame rate**：`Surface#setFrameRate()` / `Transaction#setFrameRate()` 能精确作用到具体图层，配合可变刷新率（ARR）做帧率切换。
- **更低的提交延迟**：减少一次跨进程往返与状态同步点。

</details>

---

## 三、把两者放进同一条数据流

```
画布/GL/Vulkan 编码器（生产者）
        │  ① dequeueBuffer → 从 BufferQueue 拿 slot
        ▼
   Gralloc  ←── ② 该 slot 首次使用时，按 (w,h,format,usage) 分配图形内存
        │         （AHardwareBuffer / GraphicBuffer / IMapper 查元数据）
        ▼
   生产者渲染进这块内存（GPU / CPU，用 fence 同步）
        │  ③ queueBuffer(handle, acquire_fence)
        ▼
   BLASTBufferQueue（在 SurfaceFlinger 进程内）── 与 Transaction 一起原子提交
        │  ④ acquireBuffer(handle, fence) → HWC 硬件合成 / GPU 合成
        ▼
      Display
        │  ⑤ releaseBuffer(release_fence) → buffer 回到池中可复用
        └──────────────────────────────────────────────► 回到 ①
```

**记法**：Gralloc 决定“内存是什么”；BufferQueue 决定“内存在谁手里”；BLAST 决定“这个决策过程发生在哪个进程、和谁原子地一起生效”。

---

## 四、排错时对应的工具

| 现象 | 先看什么 |
|---|---|
| 花屏 / 颜色错 / 拉伸 | Gralloc 的 `usage` 与 `stride`（`PLANE_LAYOUTS`）；`dumpsys SurfaceFlinger` 里的 format 与 dataspace |
| 掉帧 / 卡顿 | Perfetto 的 `gfx`、`view`、`sched` 轨道里的 BufferQueue 计数（入队↑ / 出队↓） |
| 帧率不匹配 | `dumpsys SurfaceFlinger --latency`、`Transaction#setFrameRate` 是否生效 |
| SurfaceView 闪烁/黑边 | Winscope 中 Layer 的 geometry 与 buffer 是否同一帧生效（BLAST 是否正常工作） |
| 内存吃紧 | `dumpsys meminfo`、buffer 池数量与 Gralloc 分配大小（`ALLOCATION_SIZE`） |
| DRM 黑屏 | 是否退化为 GPU 合成（protected buffer 只能走 HWC overlay） |

---

**相关官方文档**：[BufferQueue and Gralloc](https://source.android.com/docs/core/graphics/arch-bq-gralloc)、[Synchronization framework](https://source.android.com/docs/core/graphics/sync)、[Surface and SurfaceHolder](https://source.android.com/docs/core/graphics/arch-sh)、[SurfaceView and GLSurfaceView](https://source.android.com/docs/core/graphics/arch-sv-glsv)。源码入口：`frameworks/native/libs/gui/`（`BufferQueueCore.cpp`、`BlastBufferQueue.cpp`）、`frameworks/native/libs/ui/`（`GraphicBuffer.cpp`、`Gralloc4.cpp`）、`hardware/interfaces/graphics/`。
