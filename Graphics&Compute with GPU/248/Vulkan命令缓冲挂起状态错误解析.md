# Vulkan命令缓冲挂起状态错误解析

## 🧑‍💻 User

All VkCommandBuffer objects allocated from commandPool must not be in the pending state是什么意思

---
## 😀 默认助手 (7)

## 一句话解释

这是 Vulkan 校验层的错误，对应 **`VUID-vkDestroyCommandPool-commandPool-00041`**：

> 调用 `vkDestroyCommandPool(pool)` 时，从该 pool 分配出去的**所有** `VkCommandBuffer` 都不允许处于 **pending（挂起）** 状态。

也就是说：**GPU 还在执行（或排队等待执行）这个 pool 中的命令缓冲，而你却把这个 pool 销毁了。**这是未定义行为，校验层会报错。

---

## "Pending" 到底指什么

`VkCommandBuffer` 的生命周期是一个状态机（primary command buffer）：

| 状态 | 如何进入 | 如何离开 |
|---|---|---|
| **Initial** | `vkAllocateCommandBuffers` | `vkBeginCommandBuffer` |
| **Recording** | `vkBeginCommandBuffer` | `vkEndCommandBuffer` |
| **Executable** | `vkEndCommandBuffer` | `vkQueueSubmit` 或 `vkResetCommandPool` |
| **Pending** | `vkQueueSubmit` 提交到队列 | 该次提交**执行完成**（对应 fence 被 signal，或 `vkQueueWaitIdle` / `vkDeviceWaitIdle` 返回） |
| **Invalid** | 重置/释放 | — |

关键点：

- **只要 `vkQueueSubmit` 之后、对应 fence 还没被 signal，这个 command buffer 就处于 pending。**
- 一个 command buffer 可能被多次提交，pending 的“最晚结束”那次提交决定何时脱离 pending。
- 如果提交时**没有附带 fence**，又从不调用 `vkQueueWaitIdle`，那你在 API 层面**永远无法确认**它已经执行完，非常容易踩这个坑。

注意区分：**Executable 不算 pending**。录完还没提交的 command buffer 完全可以留在 pool 里，销毁 pool 没问题。

---

## 为什么会报这个错

Vulkan 规定 `vkDestroyCommandPool` 会**隐式释放**该 pool 中所有 command buffer，不需要你自己 `vkFreeCommandBuffers`。但隐式释放的前提是它们**不能被 GPU 使用中**。如果仍然 pending，驱动可能正在读这些命令缓冲占用的内存，回收后就是 use-after-free，所以规范把它定为未定义行为，校验层直接拦下来。

> 顺带一提：`vkResetCommandPool` 也有同样的约束（`VUID-vkResetCommandPool-commandPool-00040`），单个 `vkFreeCommandBuffers` 时 pending 则对应 `VUID-vkFreeCommandBuffers-pCommandBuffers-00047`。

---

## 常见触发场景

<details>
<summary>展开查看典型代码问题</summary>

1. **提交后立刻销毁 pool**（最常见的关闭流程错误）：

```cpp
vkQueueSubmit(queue, 1, &submitInfo, fence);  // fence 还没 wait
vkDestroyCommandPool(device, pool, nullptr);  // ❌ 此时 buffer 仍是 pending
```

2. **退出时清理顺序不对**：窗口关闭 → 直接走 cleanup → 先销毁 pool 再销毁 device，中间没有 `vkDeviceWaitIdle`。

3. **Swapchain 重建**：`vkDeviceWaitIdle` 没调或者在错误的时机调，旧 pool 在 flight 中就被回收。

4. **多帧并行（frames in flight）**：per-frame 的 command buffer 只按“第几帧”轮转复用，但**没有对该槽位的 fence 做 `vkWaitForFences`**，导致上一轮还没执行完就 `vkResetCommandPool` / 销毁。

5. **只等了一个 fence**：`vkWaitForFences` 只等待了最后提交的那个 fence，但之前的提交仍在队列中 pending。

6. **`vkQueueSubmit` 失败后忽略返回值**，但 fence 也没被 signal，状态判断出错。

7. **多个线程各自 submit，销毁时只同步了其中一个线程。**

</details>

---

## 如何修复

### 方案 A：粗暴但可靠（调试/关闭阶段够用）

```cpp
// 销毁 pool 之前
vkDeviceWaitIdle(device);              // 等待所有队列的所有提交完成
// 或者只等某个队列：
// vkQueueWaitIdle(graphicsQueue);

vkDestroyCommandPool(device, pool, nullptr);  // ✅
```

**退出流程推荐顺序**：

```cpp
void cleanup() {
    vkDeviceWaitIdle(device);   // 必须最先做
    vkDestroyCommandPool(device, pool, nullptr);
    // ... 销毁其他资源
    vkDestroyDevice(device, nullptr);
}
```

### 方案 B：等 fence（推荐，性能好）

```cpp
// 提交
VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
si.commandBufferCount = 1;
si.pCommandBuffers     = &cmd;
vkQueueSubmit(queue, 1, &si, frame.fence);

// ... 使用若干帧后，回收这一帧的资源前：
vkWaitForFences(device, 1, &frame.fence, VK_TRUE, UINT64_MAX);
vkResetFences(device, 1, &frame.fence);
vkResetCommandPool(device, pool, 0);   // ✅ 此时该帧的 buffer 已不 pending
```

**多帧 in-flight 的正确骨架**（重点在第 1 步）：

```cpp
Frame& f = frames[currentFrame];

// 1. 先等这一槽位上一次的提交完成，再碰它的 pool / command buffer
vkWaitForFences(device, 1, &f.inFlightFence, VK_TRUE, UINT64_MAX);

// 2. 然后才能 reset 该帧的 pool
vkResetCommandPool(device, f.pool, 0);
vkBeginCommandBuffer(f.cmd, &beginInfo);
// ... 录制 ...
vkEndCommandBuffer(f.cmd);

// 3. 重置 fence 后再提交（否则 wait 会立刻返回）
vkResetFences(device, 1, &f.inFlightFence);
vkQueueSubmit(queue, 1, &si, f.inFlightFence);
```

### 销毁 pool 的正确姿势

```cpp
vkDeviceWaitIdle(device);   // 或者已对所有 in-flight fence 做过 vkWaitForFences
for (auto& f : frames) {
    vkDestroyCommandPool(device, f.pool, nullptr);
}
```

---

## 排查清单

- [ ] 每个 `vkQueueSubmit` 是否都带了 fence，或最终有 `vkQueueWaitIdle` / `vkDeviceWaitIdle`？
- [ ] `vkResetCommandPool` / `vkFreeCommandBuffers` / `vkDestroyCommandPool` 之前，对应提交是否**确定**完成？
- [ ] frames-in-flight 的 `vkWaitForFences` 是否在 reset pool **之前**，而不是之后？
- [ ] 关闭流程里 `vkDeviceWaitIdle` 是否在销毁任何 pool 之前？
- [ ] 有没有在 `vkQueueSubmit` 失败（非 `VK_SUCCESS`）后仍然继续销毁资源？
- [ ] command pool 是否设置了 `VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT` 并且每帧用的是 `vkResetCommandBuffer` 而不是重新分配？

---

## 补充说明

- **`vkDeviceWaitIdle` 会隐式结束所有 pending 状态**：它返回时，所有已提交的命令都已完成，因此紧跟着销毁 pool 绝对安全。这是最省心的写法，代价是序列化 CPU/GPU，不适合每帧调用，但用在初始化/关闭/重建阶段非常合适。
- **不要依赖驱动“看起来没崩”**：校验层报这个错代表 UB，可能在某些 GPU/驱动上正常，换驱动就崩。
- 启用校验层时，这条消息通常形如：

```
Validation Error: [ VUID-vkDestroyCommandPool-commandPool-00041 ]
Object 0: handle = 0x..., type = VK_OBJECT_TYPE_COMMAND_POOL;
vkDestroyCommandPool(): VkCommandPool 0x...[] is still in use...
```

看到具体 handle 后，可以用 `VK_EXT_debug_utils` 给 pool 打名字（`vkSetDebugUtilsObjectNameEXT`），快速定位到是哪个 pool、哪一帧的资源。
