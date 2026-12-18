# Vulkan实例级与设备级扩展区别

## 🧑‍💻 User

VkInstanceCreatelnfo 的 ppEnabledExtensionNames 和 VkDeviceCreatelnfo 的 ppEnabledExtensionNames 有什么区别

---
## 😀 默认助手 (7)

# 核心区别一句话

两者都是"把扩展名字符串列表传给创建函数"，但**作用层级、查询方式、作用域和函数指针获取途径完全不同**：

- `VkInstanceCreateInfo::ppEnabledExtensionNames` → **实例级(Instance Level)** 扩展，对应**整个 Vulkan 实例**（loader + 实例 + 其下所有设备共享的环境能力）。
- `VkDeviceCreateInfo::ppEnabledExtensionNames` → **设备级(Device Level)** 扩展，对应**某一个 logical device**（也就是某一块具体的物理 GPU 上的能力，可能与实例本身无关）。

---

## 对比表

| 维度 | `VkInstanceCreateInfo::ppEnabledExtensionNames` | `VkDeviceCreateInfo::ppEnabledExtensionNames` |
|---|---|---|
| 创建时机 | `vkCreateInstance` | `vkCreateDevice`（必须先有 instance，并选定 physical device） |
| 作用对象 | 整个实例进程内可见的 Vulkan 环境 | 单个 logical device |
| 作用域粒度 | 全局，实例内所有设备共享 | 每块 GPU / 每个 device 独立，多 GPU 可各不相同 |
| 查询接口 | `vkEnumerateInstanceExtensionProperties(layerName, ...)` | `vkEnumerateDeviceExtensionProperties(physicalDevice, layerName, ...)` |
| 函数指针获取 | `vkGetInstanceProcAddr` | `vkGetDeviceProcAddr`（device 级命令通常用这个） |
| 典型内容 | WSI 平台集成（`VK_KHR_surface`、`VK_KHR_win32_surface`、`VK_KHR_xlib_surface`、`VK_EXT_metal_surface`）、调试（`VK_EXT_debug_utils`、`VK_EXT_debug_report`）、枚举/属性（`VK_KHR_get_physical_device_properties2`）、profiling/headless（`VK_EXT_headless_surface`、`VK_KHR_display`）、`VK_KHR_portability_enumeration` | `VK_KHR_swapchain`、各种 feature 扩展（`VK_KHR_dynamic_rendering`、`VK_EXT_descriptor_indexing`、Ray Tracing、`VK_KHR_external_memory`、`VK_KHR_portability_subset` …） |
| 不存在时的返回 | `vkCreateInstance` 返回 `VK_ERROR_EXTENSION_NOT_PRESENT` | `vkCreateDevice` 返回 `VK_ERROR_EXTENSION_NOT_PRESENT` |
| 与 layer 的关系 | 启用某 layer 后，才能启用该 layer 提供的**实例**扩展（枚举时传 `layerName`） | 同理，layer 提供的**设备**扩展也要传 `layerName` 去枚举，且要在 device 创建时启用 |
| 生命周期 | 随 instance 存活 | 随 device 存活；device 销毁前一直有效，**创建后不可追加** |

---

## 为什么必须是两层（不能合并）

1. **`ppEnabledExtensionNames` 在 instance 层就已经被确定**，而 device 级扩展必须**先枚举出某一 physical device** 才可能知道它支持什么。所以在 `vkCreateInstance` 时，你根本还不知道会有哪块 GPU。
2. **扩展名不能跨层混用**。把 `VK_KHR_swapchain`（设备扩展）写进 instance 列表，轻则验证层报错，重则 `VK_ERROR_EXTENSION_NOT_PRESENT`。反之亦然。
3. **依赖关系是跨层的**。设备扩展可能"依赖"实例扩展，典型 WSI 链路：

```text
实例层:  VK_KHR_surface  +  <平台 surface 扩展，如 VK_KHR_win32_surface>
            ↓ (必须先启用，swapchain 才能工作)
设备层:  VK_KHR_swapchain
```

也就是说：**要在 device 上启用 `VK_KHR_swapchain`，必须先在 instance 上启用 `VK_KHR_surface` 和对应的平台 surface 扩展。**

---

## 代码上的典型写法

```c
// ---- 1. Instance 层 ----
uint32_t instExtCount = 0;
vkEnumerateInstanceExtensionProperties(NULL, &instExtCount, NULL);
VkExtensionProperties* instExts = malloc(instExtCount * sizeof(*instExts));
vkEnumerateInstanceExtensionProperties(NULL, &instExtCount, instExts);

const char* instExtNames[] = {
    "VK_KHR_surface",
    "VK_KHR_win32_surface",
    "VK_EXT_debug_utils",
};

VkInstanceCreateInfo ici = {
    .sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    .enabledExtensionCount   = 3,
    .ppEnabledExtensionNames = instExtNames,
};
vkCreateInstance(&ici, NULL, &instance);

// ---- 2. 枚举物理设备 ----
uint32_t gpuCount = 0;
vkEnumeratePhysicalDevices(instance, &gpuCount, NULL);
VkPhysicalDevice* gpus = malloc(gpuCount * sizeof(*gpus));
vkEnumeratePhysicalDevices(instance, &gpuCount, gpus);

// ---- 3. Device 层（必须针对具体 physical device 查询）----
for (uint32_t i = 0; i < gpuCount; ++i) {
    uint32_t devExtCount = 0;
    vkEnumerateDeviceExtensionProperties(gpus[i], NULL, &devExtCount, NULL);
    VkExtensionProperties* devExts = malloc(devExtCount * sizeof(*devExts));
    vkEnumerateDeviceExtensionProperties(gpus[i], NULL, &devExtCount, devExts);
    // ... 检查 "VK_KHR_swapchain" 是否在其中 ...
}

const char* devExtNames[] = { "VK_KHR_swapchain" };

VkDeviceCreateInfo dci = {
    .sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    .enabledExtensionCount   = 1,
    .ppEnabledExtensionNames = devExtNames,
};
vkCreateDevice(gpus[0], &dci, NULL, &device);

// ---- 4. 函数指针获取途径也不同 ----
PFN_vkCreateSwapchainKHR pfnCreateSwapchain =
    (PFN_vkCreateSwapchainKHR)vkGetDeviceProcAddr(device, "vkCreateSwapchainKHR"); // device 级
PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR pfnGetCaps =
    (PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR)vkGetInstanceProcAddr(instance,
        "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");                              // instance 级
```

---

<details>
<summary>⚠️ 常见陷阱（展开）</summary>

1. **名字重复**：`ppEnabledExtensionNames` 里不要出现重复项，验证层通常会报 VUID 错误。
2. **字符串必须带 `VK_KHR_` / `VK_EXT_` 前缀且完全一致**，`ppEnabledExtensionNames` 是 `const char* const*` 指向 NUL 结尾 UTF-8 字符串，不做任何大小写或别名映射。
3. **"支持" ≠ "启用"**：扩展被枚举出来只代表可用，不启用就等于不存在；调用未启用扩展的函数是**未定义行为**（验证层会报 "extension not enabled"）。
4. **多 GPU 各不相同**：不同 physical device 的设备扩展集可能不同。跨 GPU 共享代码时，要按 device 单独查询和启用，不要缓存"全局设备扩展列表"。
5. **promoted-to-core 的扩展**：如 `VK_KHR_dynamic_rendering` 在 `VK_API_VERSION_1_3` 中已成为核心。此时可以完全不用启用扩展名，直接使用核心函数；实例层同理（如 `VK_KHR_get_physical_device_properties2` 在 1.1 起进入核心）。
6. **portability 的坑（macOS/MoltenVK）**：`VK_KHR_portability_enumeration` 是**实例**扩展（还要求 instance 创建标志 `VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR`），而 `VK_KHR_portability_subset` 是**设备**扩展且**必须启用**——这两个名字极易混用。
7. **成对设计的扩展需要分别处理**，例如 `VK_KHR_external_memory_capabilities`（实例级，查询能力）+ `VK_KHR_external_memory`（设备级，实际使用）；`VK_KHR_external_semaphore_capabilities` + `VK_KHR_external_semaphore`。名字相似但分工不同，必须在各自层级启用。

</details>

---

## 记忆口诀

> **Instance 管"环境与窗口系统"，Device 管"GPU 功能"。**
> 先 instance 后 device；先选卡再启用；instance 扩展全局共享，device 扩展逐卡独立；函数指针分别走 `vkGetInstanceProcAddr` / `vkGetDeviceProcAddr`。
