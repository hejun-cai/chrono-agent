# 日程助手

单机使用的日程助手：左侧对话，右侧显示所选基准日的今日安排与笔记。顶栏时钟是虚拟「现在」，请求会以 `current_datetime` 发给后端。

## 安装

需要 Python 3。在仓库根目录执行：

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 配置

复制 `.env.example` 为 `.env`，填写必填项：`LLM_ENDPOINT`、`LLM_MODEL`、`LLM_API_KEY`。示例里默认端点为 `https://api.deepseek.com/chat/completions`，默认模型为 `deepseek-flash`。

`.env.example` 中还有可选项（未设置时行为如下）：

| 变量 | 默认 |
| :--- | :--- |
| `LLM_TIMEOUT` | `60` |
| `LLM_MAX_STEPS` | `6` |
| `LLM_FALLBACK_MODEL` | 空（不切换备用模型；可重试错误最多再试 2 次） |
| `LLM_THINKING` | `enabled` |
| `LLM_REASONING_EFFORT` | `low` |
| `SQLITE_PATH` | `data/app.db` |

进程只读环境变量。若仓库根目录存在 `.env`，启动时会加载它，且不会覆盖已在环境中设置的变量。不读取任何 YAML 或其它配置文件。

未配置上述三个必填项时，服务仍可启动并打开页面；只有在对话请求调用模型时才需要它们。缺省或留空会报错：`Missing or invalid required environment variable: {name}`（`{name}` 为变量名）。

`.env` 已在 `.gitignore` 中，请勿提交。

## 启动

在仓库根目录：

```powershell
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

浏览器打开 [http://127.0.0.1:8000/](http://127.0.0.1:8000/)。