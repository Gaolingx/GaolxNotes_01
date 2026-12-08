# Python pip导出项目依赖txt文件

## 🧑‍💻 User

python pip如何将项目依赖导出txt

---
## 😀 默认助手 (7)

## 最常用：`pip freeze`

```bash
pip freeze > requirements.txt
```

这会导出**当前环境里所有已安装包**（含间接依赖），格式是 `包名==版本号`。

需要恢复依赖环境时：

```bash
pip install -r requirements.txt
```

### 几个实用变体

```bash
# 排除以开发模式(-e)安装的本地包，避免写入本地路径
pip freeze --exclude-editable > requirements.txt

# 效果基本等同 freeze，但 -e 安装的包不会输出本地 file:// 路径
pip list --format=freeze > requirements.txt

# 只要项目实际用到的（需先安装 pipreqs）
pip install pipreqs
pipreqs ./ --encoding=utf-8 --force
# 生成 requirements.txt（会询问是否覆盖）
```

<details>
<summary><strong>`pip freeze` vs `pipreqs` 怎么选</strong>（点击展开）</summary>

| 方式 | 依据 | 优点 | 缺点 |
|---|---|---|---|
| `pip freeze` | 当前环境已安装包 | 精确、可完全复现 | 混入无关包；包含全部间接依赖；环境不干净时导出内容会杂乱 |
| `pipreqs` | 扫描源码 `import` | 干净、只含直接依赖 | 漏掉动态导入、CLI 工具、`extras`；版本是当前环境的 |
| `pip-compile`（pip-tools） | 手写 `requirements.in` | 直接依赖与锁定依赖分离，可复现且可维护 | 多一步编译流程 |

</details>

<details>
<summary><strong>更规范的做法：pip-tools（推荐用于正式项目）</strong></summary>

```bash
pip install pip-tools

# requirements.in 里只写直接依赖，例如：
# requests
# flask>=3.0

# 生成锁定文件 requirements.txt（含哈希、全部间接依赖）
pip-compile requirements.in --generate-hashes -o requirements.txt

# 同步安装
pip-sync requirements.txt
```

这样 `requirements.in` 用于人读，`requirements.txt` 用于机器复现。

</details>

<details>
<summary><strong>其他包管理器的导出方式</strong></summary>

```bash
# Poetry
poetry export -f requirements.txt --output requirements.txt --without-hashes

# uv
uv export --format requirements-txt > requirements.txt
# 或锁定
uv pip freeze > requirements.txt

# PDM
pdm export -o requirements.txt
```

</details>

<details>
<summary><strong>常见问题</strong></summary>

- **导出了 `-e /path/to/pkg` 或 `file:///...`**：说明环境里有本地可编辑安装，用 `--exclude-editable` 或改用 `pip list --format=freeze`。
- **导出了 `pkg==1.2.3` 但装不上**：检查是否包含私有源包，需要在 `requirements.txt` 里加 `--index-url` 或 `--extra-index-url`。
- **只想导出一个子集**：
  ```bash
  pip freeze | grep -Ei 'flask|requests|numpy' > requirements.txt
  ```
- **一定要用干净环境导出**：在 `venv` / `conda` 里只装项目需要的包，再 `pip freeze`，结果最接近真实依赖。

</details>

**一句话建议**：临时用 `pip freeze > requirements.txt`；项目需要长期维护就用 `pip-tools` 或 `uv`/`poetry` 的锁定 + 导出。
