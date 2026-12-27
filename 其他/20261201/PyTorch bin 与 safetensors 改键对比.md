# PyTorch bin 与 safetensors 改键对比

## 🧑‍💻 User

为什么pytorch bin做实验比safetensors方便，比如需要频繁改key/statedict时候

---
## 😀 默认助手 (7)

## 一句话结论

原因并不在于“改 key 更顺手”，而在于**两者的数据模型完全不同**：`torch.save`/`.bin` 保存的是**任意 Python 对象图**（pickle），`.safetensors` 保存的是**扁平、强 schema 的纯张量容器**（`dict[str, Tensor]` + `dict[str, str]` 元数据）。

实验阶段你保存的 checkpoint 是**活的调试状态**，其中包含 optimizer 的 `step` 浮点数、RNG 状态、`scaler` 的 float、`None` 占位、嵌套子字典、tied 权重和量化/稀疏张量；而 safetensors 要求这是一份**已定稿的发布产物**。因此，每多改一次 key，你就多撞一次 schema 的墙。

---

## 具体差异（按你实际会卡的顺序）

| 维度 | `.bin` (torch.save) | `.safetensors` |
|---|---|---|
| 非张量载荷 | 任意 Python 对象（float/int/str/None/dataclass/RNG state） | **只能存 tensor**，元数据限定 `str→str` |
| 结构 | 可任意嵌套 dict/list | **必须扁平**，嵌套要靠 `"."` 拼接再自己重建 |
| 共享存储 / tied weights | 自动去重（同一 storage 只写一份），load 回来仍是 alias | **直接报错** `Some tensors share memory`，必须 clone 或丢一份 |
| dtype 覆盖 | sparse、quantized(`qint8` QTensor)、嵌套张量都能序列化 | 不支持量化/稀疏张量，得拆成 `int8 + scale + zero_point` 自己存 |
| 存“模块对象本身” | `torch.save(model)` 可以，load 完直接 forward，不用重建架构 | 必须用代码先 `Model(cfg)` 实例化 |
| 保存时校验 | 无校验，写就完了 | 查重 key、查共享内存、查 dtype，**炸了就得改代码** |
| `_metadata` / version | `OrderedDict._metadata` 保留，HF 的 `_load_from_state_dict` 老 ckpt 兼容逻辑依赖它 | load 出来是 plain dict，**`_metadata` 丢失** |
| 任意代码执行 | 有（安全隐患） | 无（这是它的核心卖点） |
| 部分读取 / lazy | `torch.load(..., mmap=True)` 才有 | 原生 `safe_open` + `get_tensor(k)`，**这点 safetensors 反而赢** |

---

## 关键点展开

### 1. 真正的摩擦是“payload 类型”，不是“key 名字”

改 key 时你往往顺手塞进非张量东西：

```python
ckpt = {
    "model": model.state_dict(),
    "optim": optim.state_dict(),          # 里面 step 是 python float（fused Adam）
    "scaler": scaler.state_dict(),        # 全是 python float
    "rng":  {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()},
    "step": 12000,                        # int
    "cfg":  cfg,                          # dataclass / OmegaConf
    "debug": {"skip_keys": None},         # None
}
torch.save(ckpt, f"ckpt_{step}.bin")      # ✅ 一行搞定
```

换成 safetensors，你得：拍平、把 float 转成 0-dim tensor、把 `None` 删掉、把 `cfg` 用 `json.dumps` 塞进 `metadata`、tied 权重再丢一份。**本来 10 秒的事变成 10 分钟的 boilerplate**，这就是“不方便”的来源。

### 2. 共享存储：实验期最常踩的地雷

```python
model.lm_head.weight = model.embed.weight   # tie 一下，debug 更快
torch.save(model.state_dict(), "a.bin")     # ✅ 文件里只存一份，load 回来还是 tied
save_file(model.state_dict(), "a.safetensors")  # 💥 RuntimeError: Some tensors share memory
```

`torch.save` 用 storage 的 `persistent_id` 做 memo，天然处理 aliasing；safetensors 的格式里**没有“这个 tensor 是那个 tensor 的 view”这个概念**，所以只能拒绝或复制。而“改 key 结构”时你会疯狂 copy/pop/splice 模块，aliasing 无处不在。

### 3. 嵌套结构 vs 扁平 key

```python
# .bin 里合法的嵌套
{"blocks.0": {"attn": {...}, "mlp": {...}}, "extra": [t1, t2]}
```

safetensors 只能 `"blocks.0.attn.qkv.weight"` 这种字符串拼接。你**改动一次层级命名，就要重写一遍拆/拼路径的代码**；而 `.bin` 里你 `del d["blocks"][0]["attn"]` 就完事了。

### 4. `weights_only` 的新变化（PyTorch ≥ 2.6）

从 2.6 起 `torch.load` 默认 `weights_only=True`，**pickle 的“任意对象”超能力被收紧了**：能存普通 tensor + 基本类型的嵌套 dict，但自定义类、numpy 对象、`torch.device` 之类要 `torch.serialization.add_safe_globals([...])`，或者显式 `weights_only=False`（不安全）。

这是好事（`torch.load` 现在也安全多了），但也意味着：

- **纯 tensor state dict 场景**，`.bin` 和 safetensors 的安全性差距缩小了；
- 想存整个 `nn.Module` 这种骚操作现在要额外加 globals —— 但依然比 safetensors 能做到的多。

### 5. 公平地说：safetensors 在“改 key”上也有一手

```python
from safetensors import safe_open
with safe_open("big.safetensors", framework="pt", device="cpu") as f:
    for k in f.keys():
        if k.startswith("module."):
            ...  # 按需 get_tensor，不用把整个模型读进 RAM
```

safetensors 支持**按 key lazy 读取**，做大规模 rename/merge 时峰值内存比 `torch.load` 整个文件更低。所以它是“**发布、推理、大模型分片**”的最优解；`.bin` 是“**实验、resume、调试**”的最优解。

---

## 实践建议

<details>
<summary>推荐的混合策略（点开）</summary>

**1. 实验期就用 `.bin`（`save_pretrained(..., safe_serialization=False)`）**

```python
# 改 key / 注入初始化 时极其丝滑
sd = torch.load("old.bin", map_location="cpu", weights_only=True)
sd = {k.removeprefix("module."): v for k, v in sd.items()}
sd["lm_head.weight"] = sd.pop("embed.weight")       # 顺手 re-tie，不报错
sd["blocks.12.attn.qkv.weight"] = torch.zeros_like(sd["blocks.11.attn.qkv.weight"])  # 扩层
torch.save(sd, "new.bin")
```

**2. 真需要 safetensors 时，给它的坑写个 wrapper**

```python
from safetensors.torch import save_file

def safe_save(sd, path, meta=None):
    out, seen = {}, {}
    for k, v in sd.items():
        if v is None or not isinstance(v, torch.Tensor):
            continue                      # 非张量直接丢，另存 pickle sidecar
        v = v.detach().contiguous().cpu()
        key = (v.data_ptr(), v.dtype, tuple(v.shape))
        if key in seen:                   # 共享存储：只留一份，靠 metadata 记 alias
            continue
        seen[key] = k
        out[k] = v
    save_file(out, path, metadata=meta or {})
```

**3. 交付/发布再转一次**

```python
model.save_pretrained(out_dir, safe_serialization=True)  # 内部靠 _tied_weights_keys 处理 tie
```

**4. 折中方案：`dict` of safetensors + pickle sidecar**

`model.safetensors` 放权重，`trainer_state.pkl` 放 optimizer/scaler/rng/cfg。既有零拷贝加载，又不用为了存个 `float` 改代码。
</details>

---

## 总结

- **`.bin` 方便的本质**：checkpoint 就是内存里那个 Python 数据结构，你想怎么改就怎么改；schema 由你运行时决定，不在文件头里。
- **safetensors 的不方便本质**：schema 前置且强类型（扁平 `str→Tensor`），并且**禁止共享存储**。它牺牲了表达能力换取 mmap 零拷贝、安全、跨语言。
- 所以：**实验期用 `.bin` 追求“改得动”，发布期用 `.safetensors` 追求“加载快、不执行代码”**，这已经是大厂和 HF 生态的默认分工。
