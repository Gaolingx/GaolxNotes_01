# PyTorch StridedShard特性引入版本

## 🧑‍💻 User

pytorch _StridedShard是哪个版本引入的新特性

---
## 😀 默认助手 (7)

## 结论

`_StridedShard` 是 **PyTorch 2.5.0** 引入的私有 DTensor 放置类型（placement）；**PyTorch 2.4 及更早版本中没有这个类**。

## 证据

| 版本 | `placement_types.py` 中是否存在 `_StridedShard` |
|---|---|
| `v2.4.0`（`torch/distributed/_tensor/placement_types.py`） | ❌ 不存在（只有 `Shard`、`Replicate`、`Partial`） |
| `v2.5.0`（`torch/distributed/tensor/placement_types.py`） | ✅ 已存在 |

引入它的 PR 是 [pytorch#126697](https://github.com/pytorch/pytorch/pull/126697)，标题为 *[1/N][dtensor] introduce StridedShard placement type and `_split_tensor()` logic*。该 PR 的作者是 Xilun Wu，合入 main 的时间是 **2024-08-07**（commit `92a17f4`）；这个时间点晚于 2.4 分支切出时间（2.4.0 于 2024-07-24 发布），早于 2.5.0 发布（2024-10-17），因此该特性首次随 **2.5.0** 发行。

<details>
<summary>它解决什么问题（点开看设计动机）</summary>

DTensor 默认是"从左到右"分片：先按 `dp` 网格维切，再按 `tp` 网格维切。但在 **FSDP2 + TP 2D 组合** 中，实际顺序是反的，即先按 TP 切、再按 FSDP 切（"right-to-left sharding"）。这会导致 `full_tensor()` 调用 all-gather 后的拼接顺序错误。

`_StridedShard(dim, split_factor)` 的作用就是把这种"交错分片"用符合从左到右约定的形式表达出来：

```python
# 张量 [8, 8]，mesh=[[0,1],[2,3]] names=("dp","tp")
placements = [_StridedShard(0, split_factor=2), Shard(0)]
```

其中 `split_factor` 表示处理该 placement 之前，目标张量维度上**已有的分片数**（上例中 TP 已经把 dim0 切成 2 份）。这样 `distribute_tensor`/`redistribute` 只按从左到右处理，就能得到与 FSDP2+TP 一致的结果。

源码里的 TODO 明确提到：这是过渡方案，将来 `Shard` 统一后会被移除。
</details>

<details>
<summary>后续演进时间线（如果关心各版本能力差异）</summary>

- **#126697**（2024-08-07，2.5.0）：引入 `_StridedShard` 类本体 + `_split_tensor()`。
- **#132391**（2024-08-07）：修改 `compute_local_shape_and_global_offset`，用于 strided sharding 的 offset 计算；并新增 `DTensorSpec.num_shards_map`。
- **#130760**（2024-08-08）：FSDP 真正开始对 FSDP+TP 选择 `_StridedShard` 来表达嵌套分片，修复 #129229 / #129206。
- **#150493 + #150490**（2025-04-09）：新增 `_explicit_order_placements`，并**支持不均匀（uneven）strided sharding** —— 在此之前 `_StridedShard` 只允许整除分片，否则直接 assert 失败。这一改动随 **2.8** 系列发布。
</details>

## 使用提醒

- 该类以下划线开头，**不在** `torch.distributed.tensor.placement_types.__all__` 中，属于 **private API**，签名（如 `split_factor`、`_split_tensor` 的 padding 行为）随时可能变化，业务代码不应直接构造它。
- 如需导入（调试/测试用）：`from torch.distributed.tensor.placement_types import _StridedShard`。
- 官方推荐路径：用 `fully_shard()` + `parallelize_module()` 组合 FSDP2 与 TP，让框架自动生成该 placement。
