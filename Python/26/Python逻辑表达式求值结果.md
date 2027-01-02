# Python逻辑表达式求值结果

## 🧑‍💻 User

python 中，执行a=0 and 3 or 7，a的值是什么

---
## 😀 默认助手 (7)

`a` 的值是 `7`。

Python 中 `and` 的优先级高于 `or`，所以表达式相当于：

```python
(0 and 3) or 7
```

`0 and 3` 因为 `0` 是假值，结果为 `0`；接着 `0 or 7` 的结果是 `7`。
