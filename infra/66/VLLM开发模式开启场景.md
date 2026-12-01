# VLLM开发模式开启场景

## 🧑‍💻 User

什么情况下开VLLM_SERVER_DEV_MODE=1

---
## 😀 默认助手 (7)

## 一句话结论

`VLLM_SERVER_DEV_MODE=1` 不会改变推理逻辑或性能，它只是向 API server **注册一批未公开的、用于维护和调试的 endpoint**；默认不注册，因为这些接口缺少鉴权和参数校验，其中一些还能让进程崩溃或终止进程。所以判断标准很简单：**你是否需要由外部程序去操作推理引擎的内部状态（释放显存、更换权重、清空缓存、执行 collective RPC）？** 需要就开启；如果只是提供在线服务，就不要开启。

---

## 它具体切换了哪些接口

在最新代码中，逻辑位于 `vllm/entrypoints/launchers/api_server/routers.py`：只有 `if envs.VLLM_SERVER_DEV_MODE:` 成立时，才会额外注册 `register_vllm_dev_api_routers()` 和 `register_rl_api_routers()`；同时日志会输出一条 `SECURITY WARNING: Development endpoints are enabled!`

<details>
<summary>dev 模式解锁的 5 组接口（点击展开）</summary>

| 分组 | 路由 | 作用 |
|---|---|---|
| cache | `POST /reset_prefix_cache`、`/reset_mm_cache`、`/reset_encoder_cache` | 清空前缀缓存、多模态缓存、encoder 缓存；`reset_prefix_cache` 返回 `{"success": bool}`，在 block 仍被占用时会失败 |
| rpc | `POST /collective_rpc` | 向所有 worker 下发任意方法调用（`method`、`args`、`kwargs` 均以字符串传递） |
| sleep | `POST /sleep?level=0..2`、`POST /wake_up`、`GET /is_sleeping`、`POST /release_kv_cache_memory` | 睡眠模式：把权重或 KV cache 挪回 CPU，以腾出显存 |
| server_info | `GET /server_info?config_format=text\|json` | 导出 `vllm_config`、全部 `VLLM_*` 环境变量和系统环境 |
| RL | `POST /pause`、`/resume`、`/is_paused`、`/abort_requests`、`/init_weight_transfer_engine`、`/start_weight_update`、`/update_weights`、`/finish_weight_update`、`/update_weight_version`、`/weight_info`、`/weight_checker`、`GET /get_world_size` | 暂停或恢复生成、中断在途请求、热更新权重 |

`/get_world_size` 会返回 `TP*PP(*DP)`，RL 侧要用它决定 NCCL 通信组的大小。`/weight_checker` 可以对权重做 checksum 比对，确认热更新是否真的生效。

</details>

> 版本差异：v0.8～v0.11 这些路由都挤在 `vllm/entrypoints/openai/api_server.py` 里，`/pause`、`/update_weights` 等同样受同一个开关控制；新版本把它们拆分到 `vllm/entrypoints/serve/dev/*` 和 `vllm/entrypoints/rl/online/*`。列表会变，**这正是它标为“dev”的原因：没有稳定性承诺，跨版本可能直接失效**。

---

## 应该开启的场景

1. **RL 后训练或权重热同步**（最常见）：verl、OpenRLHF、SLIME、AReaL、ROLL 这类框架在 rollout 与 update 之间需要 `pause`→`init_weight_transfer_engine`→`update_weights`→`finish_weight_update`→`resume`，或者直接使用 `collective_rpc` 进行 NCCL 广播。不开这个开关，这些框架会报 404。
2. **训练与推理共用 GPU，需要轮流占用显存**：先由 `--enable-sleep-mode` 启动，再用 `POST /sleep?level=2` 把权重和 KV cache 释放回 CPU，训练结束后用 `POST /wake_up` 唤醒。这一组必须开启 dev 模式，并且引擎侧必须配置 sleep mode。
3. **压测、性能调优和离线评测**：每轮 benchmark 前调用 `reset_prefix_cache`，否则上一轮的 prefix cache 会让 TTFT 和吞吐失真；多模态模型还要调用 `reset_mm_cache`。同时 `GET /server_info` 可以确认参数和环境变量真的生效了（比翻日志快）。
4. **调试 vLLM 自身**：复现 issue、验证某个 worker 方法、查看内部状态、给 API server 增加新接口。
5. **自研编排层或网关**：需要读取 world size、灰度换权重、提供统一的“清空状态”语义，或者在同一进程里反复跑不同请求集。
6. **故障排查**：服务疑似被 OOM 或僵尸请求卡住，而 `POST /abort_requests` 可以清空在途请求。

---

## 不该开启的场景（需要注意的前提）

- **公网或多租户生产服务**：这些接口没有鉴权，也绕过低层校验。`/collective_rpc` 本质上相当于远程执行 worker 方法，`/sleep`、`/pause`、`/reset_prefix_cache` 会直接影响正在进行的业务请求。如果确实要在内网开启，**至少限制在 `127.0.0.1` 或 unix socket，并在前面放网关**。
- **你其实只想获取 `/metrics`、`/tokenize`、profiler 或动态 LoRA**：这些接口**不需要** dev 模式：`/metrics` 默认就有；`/start_profile` 和 `/stop_profile` 在注册路由时本来就启用（要设置 `VLLM_TORCH_PROFILER_DIR` 才有输出）；`/v1/load_lora_adapter` 受 `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` 控制。看到“接口 404”就开启 dev 模式是常见的误判。
- **以为它能开启某些性能特性**：它只是路由开关，不碰 kernel、调度和编译。

---

## 怎么设置才正确

```bash
# 必须在进程启动前设置：envs 在 import 时读取并缓存，运行中 patch 无效，改完要重启
VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen3-8B \
  --enable-sleep-mode \
  --api-key <token>          # 仅用 api-key 兜底，dev 接口并不做细粒度鉴权
```

```bash
# 验证是否真的开启（日志里应出现 SECURITY WARNING: Development endpoints are enabled!）
curl -s localhost:8000/server_info?config_format=json | head -c 400

# 典型用法
curl -X POST 'localhost:8000/pause?mode=abort'
curl -X POST 'localhost:8000/sleep?level=2'
curl -X POST localhost:8000/wake_up
curl -X POST localhost:8000/reset_prefix_cache
```

几个容易出错的地方：

- **每个实例都要设置**：在多副本或 DP 部署下，网关打到哪个实例，哪个实例就需要开启。
- **容器或 K8s**：写进 `env:` 或 Dockerfile 的 `ENV`，不要指望在 runtime 中 export。
- **sleep 相关接口依赖引擎参数**：`/sleep` 能调用成功但没有效果，通常是因为起步时没有加 `--enable-sleep-mode`。
- **`/collective_rpc` 只接收字符串化的参数**：`args` 和 `kwargs` 会被当作 `str` 传入，方法内部自行反序列化；如果传 dict，会被转成字符串，容易静默出错。
- **`/reset_prefix_cache` 可能返回 `success: false`**：有运行中的请求或异步 KV offload 正在传输时，会拒绝清空，需要重试或先 `abort_requests`。

---

**总结成一句话**：它是“运维和实验接口的总开关”，用于为 RL 权重同步、显存让位和压测清理状态；在线业务对外提供服务时不应打开。
