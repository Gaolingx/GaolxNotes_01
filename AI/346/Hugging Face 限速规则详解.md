# Hugging Face 限速规则详解

## 🧑‍💻 User

huggingface限速规则有哪些

---
## 😀 默认助手 (7)

## Hugging Face 限速规则（Hub 官方文档）

以下信息来自 Hub 官方文档 *Hub Rate limits*（数据截至 2025 年 9 月）以及相关页面。

### 一、三类请求桶（bucket）

HF 把对 Hub 的所有请求分成三类，并分别为这三类请求设置限额：

| 桶 | 覆盖范围 | 特点 |
|---|---|---|
| **Hub APIs** | 模型或数据集搜索、创建仓库、用户管理等，即 `/api/...` 下的接口 | 限额中等 |
| **Resolvers** | 路径中包含 `/resolve/` 的所有 URL，即 `transformers`、`datasets`、`vLLM`、`llama.cpp`、LM Studio、ollama 等用来下载权重或数据文件的 URL | 限额最高，速度最快 |
| **Pages** | `huggingface.co` 上的网页浏览请求 | 限额最低，通常是在人工浏览 |

> 所有配额都按 **5 分钟固定窗口（fixed window）** 计算；这种设计允许一定程度的突发流量（burstiness）。换算成平均值，就是 $\text{限额} / 300$ 请求/秒。

### 二、各套餐限额（每 5 分钟请求数）

| 套餐 | API | Resolvers | Pages |
|---|---|---|---|
| 匿名用户（按 IP） | 500\* | 3,000\* | 100\* |
| 免费登录用户 | 1,000\* | 5,000\* | 200\* |
| PRO 用户 | 2,500 | 12,000 | 400 |
| Team 组织 | 3,000 | 20,000 | 400 |
| Enterprise 组织 | 6,000 | 50,000 | 600 |
| Enterprise Plus | 10,000 | 100,000 | 1,000 |
| Enterprise Plus + 启用 “Higher Hub Rate Limits” | 100,000 | 500,000 | 10,000 |
| Academia Hub 组织 | 3,000 | 20,000 | 400 |

\* 匿名和免费用户的额度会随平台负载动态调整。

注意：**组织套餐的限额按每个成员分别计算**，不会在成员之间共享。

### 三、HTTP 头与 429

当请求超限时，HF 会返回 **429 Too Many Requests**，并实现 IETF `draft-ietf-httpapi-ratelimit-headers`（v9）草案中的两个响应头：

| Header | 示例 / 含义 |
|---|---|
| `RateLimit` | `"api|pages|resolvers";r=[剩余];t=[重置剩余秒数]` |
| `RateLimit-Policy` | `"fixed window";"api|pages|resolvers";q=[窗口总额度];w=[窗口时长秒]` |

### 四、查看当前用量
Billing 页面右侧有三个仪表：`https://huggingface.co/settings/billing`，实时显示最近 5 分钟各桶已用请求数与对应限额；如果超限，进度条会变红。

### 五、被限速后的处理建议
1. **确保所有下游库和工具都带上 `HF_TOKEN`**。这是最常见的原因，也最容易修正。
2. 把请求分散到更长的时间段。
3. 能用 Resolver 的接口，就避免调用 Hub API（前者的限额高得多）。
4. 升级到 PRO、Team 或 Enterprise。
5. 使用 **`huggingface_hub` ≥ 1.2.0**：它会在收到 429 时解析 `RateLimit` 头，算出精确的重置秒数并等待该时长后重试（适用于文件下载和分页式 API 调用）。官方强烈建议所有程序化访问都通过它进行，而不是自己实现退避。

### 六、未公开的细粒度动作限速
除上述三大桶外，HF 还对特定用户操作单独限流，例如**创建仓库、仓库 commit、discussions 评论、审核（moderation）操作**等。这些限额**不公开**，因为变化频繁；一旦遇到配额错误，官方建议升级套餐并联系支持。

### 七、容易混淆的“其他限速”
- **Inference Providers / `router.huggingface.co`**：走的是**计费额度**体系（免费用户没有月度包含额度，PRO、Team 各 $2/seat 月度通用 credits，超出则按量付费），与上面的 Hub 请求限速是两套独立机制；各家 provider 自身也有速率和并发限制。
- **Inference Endpoints（专属实例）**：按你部署的硬件规格和副本数决定吞吐，不受 Hub 限速影响。
- **Spaces / Jobs**：有各自的资源配额（CPU、GPU、ZeroGPU 时长等），同样不属于 Hub 请求限速。

> 结论一句话：**按桶分档、5 分钟固定窗口、429 + `RateLimit` 头告知重置时间，带上 Token 并用 `huggingface_hub` 是唯一的最佳实践。**

如果你说明具体场景（比如批量下载模型、跑爬虫式搜索、或调用推理 API），我可以帮你估算要落在哪个桶、预算够不够、以及怎么加限流/重试。
