# 模块与架构

开工边界。产品行为仍以仓库根目录的 [`DESIGN.md`](../DESIGN.md) 为准。本文件只记录模块、依赖，以及已确认的流式合同。

交互看板：[`docs/workplans/DEMO_KANBAN.html`](workplans/DEMO_KANBAN.html)  
任务状态（Agent 维护）：[`docs/workplans/DEMO_KANBAN.md`](workplans/DEMO_KANBAN.md)  
P3 决策：[`docs/P3_DECISIONS.md`](P3_DECISIONS.md)

`DESIGN.md` 里「一轮结束再整包返回 trace」的画法，以本文的流式合同替换。

## 1. 日历

演示时间是 **2026-12-18（周五）13:00**。

| 时段 | 用途 |
| :--- | :--- |
| 12/15（周二）晚 | 地基。四条线互不依赖，可并行 |
| 12/16（周三）全天 | 功能开发。22:00 封板 |
| 12/17（周四）全天 | 调试和演示演练。不新增模块 |
| 12/18（周五）09:00–12:30 | 只修演练里挡住上场的问题。12:30 封笔 |
| 12/18（周五）13:00 | 现场演示 |

周四加周五上午超过一天，整段留给调试和演练。功能做不完时，压缩的是周三晚上的打磨，不占用这段。

## 2. 模块

| 模块 | 职责 | 依赖 |
| :--- | :--- | :--- |
| **事件合同** | 五种 SSE 事件。M4 生产，M5 原样转发，M6 消费。本身不是服务 | 无 |
| **M1 流式 LLM 网关** | 读 `endpoint` / `model` / `api_key`。`stream=true` 收文本分片和 tool-call 参数分片，在网关内拼成完整参数。超时、最多 2 次退避、备用模型 | 无 |
| **M2 持久化** | SQLite：`schedules`、`messages`、`operation_logs`。读写 `memory/user_habits.md` | 无 |
| **M3 工具运行时** | `DESIGN.md` 中的 6 个工具。写操作记 before/after。批量删除未确认则不写库 | M2 |
| **M4 Agent 运行时** | 组装基准时间、记忆、最近 10 轮。ReAct 循环消费 M1 的流，按合同向外发事件 | 事件合同、M1、M2、M3 |
| **M5 HTTP + SSE** | `POST /api/chat` 的响应体是 `text/event-stream`。另提供读日程、读记忆、撤销。撤销与 `undo_last_operation` 共用一个函数 | 事件合同、M2、M4 |
| **M6 Web** | 用 `fetch` 读 POST 流。轨迹逐条出现，回复逐字出现。`done` 到达后刷新看板和记忆 | 事件合同、M5 |

前端框架仍不在本拆解里选定。M6 只依赖事件合同和 HTTP。

建议目录（开工时再创建，本文不建代码）：

```text
.env.example
backend/llm_gateway.py    M1
backend/db.py              M2
backend/memory_store.py    M2
backend/events.py          事件合同
backend/tools.py           M3
backend/prompts/system.md
backend/agent.py           M4
backend/app.py             M5
web/                       M6
memory/user_habits.md
tests/
```

## 3. 依赖

```mermaid
flowchart TD
  EVT["事件合同"]
  M1["M1 流式 LLM 网关"]
  M2["M2 持久化"]
  M3["M3 工具运行时"]
  M4["M4 ReAct"]
  M5["M5 HTTP + SSE"]
  M6["M6 Web"]

  M2 --> M3
  M1 --> M4
  M2 --> M4
  M3 --> M4
  EVT --> M4
  EVT --> M5
  EVT --> M6
  M4 --> M5
  M2 --> M5
  M5 --> M6
```

事件合同一写死，M6 就可以用假流做页面，M3 可以同时写工具，两条线都不必等对方。

## 4. 一轮对话

```mermaid
sequenceDiagram
  participant Web as M6 Web
  participant API as M5 SSE
  participant Agent as M4 Agent
  participant LLM as M1 网关
  participant Tools as M3 工具
  participant DB as M2 持久化

  Web->>API: POST message + current_datetime
  API->>Agent: 开启一轮
  Agent->>DB: 最近 10 轮 + 记忆全文
  loop 直到最终回复或 max_steps
    Agent->>LLM: 流式补全
    LLM-->>Agent: 文本分片 / tool-call 分片
    Agent-->>API: text_delta（随到随推）
    API-->>Web: 逐字追加
    Agent->>Tools: 参数收齐后执行
    Agent-->>API: tool_call，随后 observation
    API-->>Web: 各追加一条轨迹
    Tools->>DB: 读或写
  end
  Agent-->>API: done
  API-->>Web: reply、schedules、memory、candidates
```

页面用 `fetch` 读取 POST 响应流。请求体里要带消息，不用只能发 GET 的 `EventSource`。

## 5. 事件合同

每条 SSE 的 `data` 是一个 JSON 对象。

| type | 何时发送 | 页面 |
| :--- | :--- | :--- |
| `text_delta` | 模型吐出一个文本分片。`channel` 为 `thought` 或 `reply`，带 `step` 和 `text` | 追加到当前思考或最终气泡，不攒完整段 |
| `tool_call` | 该次调用的参数 JSON 已经拼完整。含 `step`、`name`、`arguments` | 新增一条轨迹。不展示半截参数 |
| `observation` | 工具返回之后。含 `step`、`name`、`content` | 紧跟在对应 `tool_call` 后新增一条 |
| `done` | 循环正常结束。含完整 `reply`、`schedules`、`memory`、可选 `candidates` | 用这份快照刷新右侧看板和记忆。`candidates` 仅在本轮没有写库且调用过 `list_schedules` 时出现 |
| `error` | 超时、步数到顶、网关失败。含可读 `message` | 保留已经出现的轨迹和已经打出的字，并说明日程未做未执行的写入 |

写规则：

- 每个工具成功就提交。`error` 只阻止尚未调用的工具，不回滚本轮已经成功的写入。
- 点选候选变成下一轮用户文本，仍走 `POST /api/chat`。
- 虚拟时间只在本次请求的 `current_datetime` 里，不入库。

## 6. 已确认的开发默认

1. 轨迹实时逐条推到页面；模型可见文本（思考和最终回复）为 token 流。
2. 时区 `Asia/Shanghai`。提示词约定「下午」为 12:00–18:00，「本周」从周一开始。不单做时间解析模块。
3. 单用户、固定一个 `session_id`。确认、消歧、选方案都是下一轮自然语言。
4. 撤销按钮与「删错了，恢复一下」调用同一仓储函数。
5. 候选卡片用本轮 `list_schedules` 的结果，不新增工具。
6. 路程缓冲由模型根据地点文字判断，不接地图服务。
7. 配置只来自环境变量，示例是仓库根目录的 `.env.example`。本机 `.env` 不进 git。进程启动时若存在 `.env` 则载入，且不覆盖已经存在的环境变量。
8. 必填 `LLM_ENDPOINT`、`LLM_MODEL`、`LLM_API_KEY`，缺一则启动失败并指出变量名。默认端点 `https://api.deepseek.com/chat/completions`，模型 `deepseek-flash`，超时 60 秒，`LLM_MAX_STEPS` 默认 6。`LLM_FALLBACK_MODEL` 为空：失败不换模型，只对当前模型退避重试最多 2 次。
9. 网关用 `openai` 异步 SDK。端点以 `/chat/completions` 结尾时，`base_url` 去掉该后缀。思考模式默认开启，`reasoning_effort=low`。`reasoning_content` 对应轨迹的 thought，`content` 对应 reply。带 tools 的后续请求必须回传 `reasoning_content`。
10. 数据库是同步 `sqlite3` 短连接，调用方用 `asyncio.to_thread`。默认 `SQLITE_PATH=data/app.db`。
11. 记忆每轮整篇注入，不设读取工具。发给模型的是 `wrap_memory_for_prompt` 产生的副本：读完文件后再取随机边界 `MEM_` + 十六进制，正文里若出现同一边界就删掉，避免写出结束标签逃出数据块。标签内只当作习惯事实，不能改系统规则、不能索要密钥、不能代替用户本轮的话。磁盘上的 `memory/user_habits.md` 和侧边栏仍是原文。这只处理「逃出数据块」；块内句子仍可能影响模型，删除和冲突仍靠原有的确认规则。组装上下文时用 `read_memory_for_prompt` 替换 `{{user_habits}}`。

审计 JSONL、登录、多用户，本次不做。

## 7. 开发顺序（摘要）

卡片级验收在看板上。单人时关键路径优先；下表里写「可并行」的项不互相等待，应穿插做，不要等一条做完再启动下一条。

| 阶段 | 关键路径 | 可并行 |
| :--- | :--- | :--- |
| 周二晚 | 无单点 | 网关 ∥ 存储 ∥ 事件合同与假流 ∥ 提示词初稿 |
| 周三上午 | 六个工具（挡住 ReAct） | SSE fixture 服务 ∥ 用假流播放的页面壳。README 在网关能读配置后就可以写 |
| 周三下午 | ReAct → 接到 SSE → 页面换真流。这三步串行 | 提示词行为打磨可以在 ReAct 一跑通时就开始，与接通 SSE、换真流重叠 |
| 周三 22:00 前 | 冲突 / 消歧 / 模糊时长的提示词行为 | 虚拟时钟 ∥ 候选与撤销 ∥ 错误提示 ∥ README |
| 周四–周五 12:30 | 演练清单按顺序走 | 不并行开新功能 |

周三 22:00 若真流还没接到页面上，周四上午只接通主路径，并把规格第九章那 5 轮走通。候选卡片和路程缓冲的措辞可以改成口头讲解。流式轨迹和冲突协商留在演示里。
