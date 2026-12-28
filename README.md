# deep-research-agent

面向 TiDB 用户的研究助手 Agent：先查官方文档，文档里没有再上网，并且说清每条信息来自哪里。另有一套多 Agent 研究流程，把复杂问题拆成几个子问题并行调研，再合成一份带引用的报告。

> **状态：开发中。** 单 Agent 和多 Agent 都已完成并做过评测。评测没有看出多 Agent 答得更全，拆题后的成本却是单 Agent 的 3 倍以上，所以网页和接口默认用单 Agent，多 Agent 目前只能在命令行运行。

文档检索由另一个项目 [tidb-doc-assistant](https://github.com/bai7lanee/tidb-doc-assistant) 提供。

## 功能

- **对话**：网页界面，用 SSE 实时显示每一步调用了什么工具
- **四个工具**：查 TiDB 文档、网页搜索、计算器、当前时间，另有一个写长期记忆的 `remember`
- **记忆**：滚动摘要压缩较早的对话；长期记忆按用户保存，换一个新对话也能用
- **容错**：超时、重试；文档检索服务不可用时，改为在 TiDB 官网里搜索；步数用完时给出兜底回答并注明
- **深度研究（命令行）**：拆题、并行调研、写报告，引用编号由代码统一分配和校验；可以先停下来让用户确认或删减计划，再开始调研
- **通过 MCP 查文档**：文档检索服务以 MCP Server 的形式提供，Agent 作为 MCP 客户端调用

## 架构

单 Agent（`app/graph_agent.py`），网页和 `/chat` 接口用的就是它：

```mermaid
flowchart LR
    S([开始]) --> L[llm：问一次大模型]
    L -->|要调用工具| T[tools：执行工具]
    T -->|步数没用完| L
    T -->|步数用完| F[fallback：用已有信息回答]
    L -->|直接回答| E([结束])
    F --> E
```

多 Agent（`app/research_graph.py`），其中每个 researcher 内部就是一个单 Agent：

```mermaid
flowchart LR
    S([开始]) --> P[planner：拆成 1 到 4 个子问题]
    P -->|只有 1 个| G[single：单 Agent 直接回答]
    P -->|2 个以上，并行| R[researcher：每个子问题一份]
    R --> W[writer：写报告]
    G --> E([结束])
    W --> E
```

几个设计选择：

- **引用编号由代码保证，不靠提示词。** 代码从工具日志里抽出真正查到过的出处，统一编号后交给 writer；写完再检查有没有越界的编号，有就重写一次，还不对就在报告里标出来。
- **先判断值不值得拆。** planner 先数问题里有几个独立的主题，只有一个就交给单 Agent。最初的提示词会把 80 道评测题里的 66 道拆开，后来另备 26 道练习题调整，再看这 80 道时只拆 5 道。
- **一个 researcher 失败，不连累其他人。** 失败的子问题会在报告里注明没有查全。
- **长期记忆写到谁名下，由代码决定。** 大模型看不到也改不了用户编号，网页里藏的恶意指令无法把内容写进别人的记忆。

## 运行

以下命令用 PowerShell，需要先装好 [uv](https://docs.astral.sh/uv/) 和 Docker。

**1. 下载并安装依赖**（需要 Python 3.14，uv 会自动准备）

```powershell
git clone https://github.com/bai7lanee/deep-research-agent.git
cd deep-research-agent
uv sync
Copy-Item .env.example .env
```

打开 `.env`，填入 `DEEPSEEK_API_KEY`（[DeepSeek](https://platform.deepseek.com)）和 `TAVILY_API_KEY`（[Tavily](https://tavily.com)，网页搜索用）。

**2. 启动 PostgreSQL 并建表**

```powershell
docker run -d --name agent-pg -e POSTGRES_USER=agent -e POSTGRES_PASSWORD=agent -e POSTGRES_DB=agent -p 127.0.0.1:5432:5432 postgres:16
uv run alembic upgrade head
```

这里的密码只适合本机试用。

**3. 启动文档检索服务**

按 [tidb-doc-assistant](https://github.com/bai7lanee/tidb-doc-assistant) 的说明建好索引，然后在那个项目的目录里另开一个窗口运行：

```powershell
uv run uvicorn tidb_rag.server:app --port 8001
```

不启动也能对话，查文档时会退回到在 TiDB 官网里搜索。

**4. 启动**

```powershell
uv run python -m app.serve
```

打开 http://127.0.0.1:8000 开始对话，接口文档在 http://127.0.0.1:8000/docs 。Windows 上不要直接用 `uvicorn` 命令启动，原因写在 `app/serve.py` 里。

**试跑多 Agent**（会调用真实接口，产生少量费用）

```powershell
uv run python -m app.research_graph
```

先确认计划再调研，分两条命令；停下后进度存在 PostgreSQL 里，隔天再确认也能接着跑：

```powershell
uv run python -m app.research_confirm start --thread r1 "TiDB 和 MySQL 在隔离级别、在线 DDL、分区表三方面有什么区别？"
uv run python -m app.research_confirm resume --thread r1 "1,3"    # 只留第 1、3 个；全部同意写 ok
```

用 `app.research_graph` 试跑时，加 `--compare` 会用单 Agent 再跑一遍同一道题，对比耗时和成本；加 `--check` 会在写完后让大模型核对报告的每一段是否有原文支持。

## 接口

| 接口 | 说明 |
|---|---|
| `GET /` | 对话网页 |
| `POST /chat` | 一次返回完整回答 |
| `POST /chat/stream` | SSE 流式返回，事件有 `step`、`done`、`error` |
| `GET /health` | 健康检查 |

两个对话接口的请求体相同：`message` 必填；`conversation_id` 用来接着之前的对话，不传就新建；`user_id` 决定用谁的长期记忆。

## 评测

### 常规题：80 道

从 tidb-doc-assistant 的开发集里分层抽了 80 道题：60 道能从文档里找到答案，20 道文档里没有答案。每个配置跑两遍，由大模型对照参考答案判分，表中是两遍各自的正确率。

| 系统 | 能答的题（60） | 文档里没有答案的题（20） | 整体（80） |
|---|---|---|---|
| 纯 RAG（tidb-doc-assistant 当前默认配置） | 0.80 / 0.82 | 1.00 / 0.95 | 0.85 / 0.85 |
| 单 Agent，最初的提示词 | 0.88 / 0.88 | 0.15 / 0.15 | 0.70 / 0.70 |
| 单 Agent，加上来源规则（当前默认） | 0.90 / 0.87 | 0.85 / 0.90 | 0.89 / 0.88 |
| 多 Agent，planner 自动选路 | 0.90 / 0.87 | 0.95 / 0.95 | 0.91 / 0.89 |

- **来源规则有效。** 最初的 Agent 遇到文档里没有的问题，会直接拿网上的内容作答，不说明来源。提示词加上规则后，13 道题两遍一致由错变对，没有题两遍一致由对变错。成功标准是在跑之前定好的。
- **还不能说单 Agent 比纯 RAG 更准。** 能答的题里，两遍一致变好的只有 2 道，变差的 0 道，差距可能是波动。遇到文档里没有答案的题，纯 RAG 更稳，因为它不能上网，只会说没找到。
- **多 Agent 没有影响常规题，但也看不出好处。** 两遍里分别只有 7 道和 6 道题真的被拆开，其余仍由单 Agent 回答。文档里没有答案的 20 道题一道都没有拆，所以那一列的提高不是多 Agent 带来的。
- **开销**：单 Agent 当前版本平均每题约 $0.007，耗时中位数 13 到 17 秒，90% 的题在 47 秒内完成。多 Agent 平均每题约 $0.008，耗时中位数 24 到 27 秒；两者不是同一天跑的，当天大模型接口明显更慢，耗时不能直接比较。成本按 2026-12-20 的 DeepSeek 高峰价计算。

这 80 道题来自开发集，纯 RAG 和 Agent 的提示词都参考过开发集上的结果，所以数字可能偏乐观。

### 宽题：5 道

常规题大多只问一两件事，所以另外准备了 5 道涉及面更广的题，跑之前从官方文档里整理出 38 个答案要点，由大模型数每份回答说到了几个。每组跑两遍：

| | 说到的要点（共 38 个） | 平均每题成本 | 平均耗时 |
|---|---|---|---|
| 单 Agent | 36 / 34 | $0.008 / $0.009 | 25 / 25 秒 |
| 多 Agent，planner 自动选路 | 31 / 34 | $0.013 / $0.015 | 39 / 38 秒 |
| 单 Agent（补充实验） | 37 / 34 | $0.010 / $0.008 | 27 / 19 秒 |
| 多 Agent（补充实验，强制拆题） | 34 / 33 | $0.031 / $0.036 | 46 / 54 秒 |

- **没有达到预先定的标准。** 标准是多 Agent 两遍都比单 Agent 说到的要点多。不过自动选路时，10 次回答只有 3 次真的拆了题，算不上有效的比较。
- **补充实验也没看出多 Agent 更全。** 看到上面的结果后，又加了一组强制拆题的实验：成本是单 Agent 的 3 到 4.7 倍，耗时 1.7 到 2.8 倍。只有 5 道题，差距也小，所以不能反过来说多 Agent 答得更差。
- **信息丢在交接的时候，不是没查到。** 强制拆题时漏掉的 9 个要点，在检索到的原文里都能按关键词找到：6 个 researcher 没有写进资料卡，2 个只写了一部分，1 个写了但 writer 没有采用。为了控制成本，资料卡限制在 10 条左右，这很可能是原因之一。

结果文件在 `eval/results/`，重新汇总已有结果不花钱：

```powershell
uv run python -m eval.run_agent_eval --show p1-run1        # 单 Agent；多 Agent 是 research-run1
uv run python -m eval.wide_eval --show wide-forced-run1    # 宽题
```

第一条命令显示的“纯RAG”整体是 0.800，和上表的 0.85 不同：结果文件里存的是 RAG 旧提示词（v1）的成绩，上表换成了当前默认的 v5，数据来自 tidb-doc-assistant 的 `eval/results/v2/prompt-v5-full-run1.json` 和 `run2`，取的是同样 80 道题。

## 测试

```powershell
uv run pytest
```

共 300 多个测试，用假的大模型和临时数据库，不花钱，也不需要启动 Docker。运行前要有 `.env` 文件，直接复制 `.env.example` 即可，不用填真实密钥。

## 已知限制

- 没有登录，`user_id` 由客户端自己报，所以只适合在本机使用
- 引用编号能保证来源真实存在，但不能保证报告对来源的转述没有错。补充实验里核对了 9 份报告，大模型标出 35 处原文支持不足的说法，还没有逐条人工确认
- 所有请求共用一个存档连接，不适合高并发

## 后续计划

- 减少多 Agent 交接时丢失的信息，再用新的宽题评测
- 长任务异步执行（包括在网页上确认研究计划）、缓存和压测
- 登录、调用追踪、Docker Compose 一键部署

## 目录

| 路径 | 内容 |
|---|---|
| `app/agent_core.py` | 手写的 Agent 循环、系统提示词、工具执行 |
| `app/graph_agent.py` | LangGraph 单 Agent、对话摘要 |
| `app/research_graph.py` | 多 Agent 研究流程 |
| `app/research_confirm.py` | 命令行里先确认计划再调研 |
| `app/tools/` | 工具和容错 |
| `app/memory.py`、`app/checkpoint.py` | 长期记忆、多轮对话存档 |
| `app/main.py`、`app/static/` | 接口和网页 |
| `eval/` | 评测题、评测脚本和结果（`run_agent_eval.py` 常规题，`wide_eval.py` 宽题，`route_check.py` 选路） |
| `migrations/` | 数据库迁移 |

## 开发说明

这是我学习 Agent 开发时做的项目，开发中使用了 Claude。代码注释里标了分工：“你写”指我写的部分，“Claude 写”指 Claude 写的部分，主要是提示词、脚手架、测试和一些流程代码。

## 数据来源

`eval/` 里的部分内容来自第三方：

- **TiDB 官方文档**：评测题、参考答案和答案要点根据 [TiDB 中文文档](https://github.com/pingcap/docs-cn)整理或由大模型改写，评测结果里的回答也引用了文档内容。文档采用 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) 许可证，源自文档的内容沿用该许可证。
- **TiDB 社区论坛**：`questions-rag.jsonl` 中 `type` 为 `real` 的 25 道题，以及 `questions-route.jsonl` 中 `type` 为 `real` 的 8 道题，来自论坛用户的公开提问，不含用户名。按题目编号可以在 tidb-doc-assistant 的 `eval/testset-v2.jsonl` 里找到原帖链接。

本项目是个人学习项目，与 PingCAP 没有关联。
