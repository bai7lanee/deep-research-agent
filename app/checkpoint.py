"""D5 下半天：给图配一个存档员（Postgres checkpointer），让同一个 thread_id 的多轮对话能"读档继续"。

    游戏存档            LangGraph
    每过一关自动存档    每经过一个工位，给托盘拍一张快照存进数据库
    存档槽位            thread_id（一条对话的编号）
    读档继续玩          同一个 thread_id 再 ainvoke：先恢复最新托盘，再把这次的输入【按放法】合并上去

你只写一处：turn_input（这一轮开单时，托盘上每一格放什么）。其余都是脚手架。

测试：    uv run pytest tests/test_checkpoint.py -x       （用内存存档员，不用开 Docker）
真实试跑：uv run python -m app.checkpoint --thread demo-1 "我叫小明，帮我算 23*47"
          uv run python -m app.checkpoint --thread demo-1 "我叫什么？刚才算的结果是多少？"
看存档：  docker exec agent-pg psql -U agent -d agent -c "select thread_id, count(*) from checkpoints group by 1"
"""

import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from openai import AsyncOpenAI

from app.agent_core import SYSTEM_PROMPT, AgentRun
from app.memory import DEFAULT_USER, MemoryStore
from app.graph_agent import SUMMARY_BATCH, WINDOW_SIZE, build_graph, recursion_limit


# ═══════════════════════ 脚手架：存档员 ═══════════════════════


def psycopg_url(database_url: str) -> str:
    """D4 的地址是 postgresql+asyncpg://...，"+asyncpg" 是写给 SQLAlchemy 看的，告诉它用 asyncpg 这个驱动。
    checkpointer 不走 SQLAlchemy，自己用另一个驱动 psycopg 直接连库，它只认 postgresql://...，所以把这段去掉。
    同一个数据库、同一个用户，只是"打电话的话机"不同。"""
    return database_url.replace("+asyncpg", "")


# 存档要把托盘"压扁"成二进制存进去，读档时再"还原"。托盘上的 ToolLog 是我们自己定义的类，
# 出于安全考虑，LangGraph 只肯还原它认识的类型，所以要把 ToolLog 登记进白名单，否则读档时会警告（以后会直接拒绝）。
# D8：托盘上又多了 LlmLog（每问一次 LLM 的记账单），一样要登记
SERDE = JsonPlusSerializer(
    allowed_msgpack_modules=[("app.agent_core", "ToolLog"), ("app.agent_core", "LlmLog")]
)


@asynccontextmanager
async def open_checkpointer(database_url: str) -> AsyncIterator[AsyncPostgresSaver]:
    """打开存档员，用完自动断开。setup() 第一次会建 4 张表（checkpoints 等），以后再调用什么都不做。"""
    async with AsyncPostgresSaver.from_conn_string(
        psycopg_url(database_url), serde=SERDE
    ) as cp:
        await cp.setup()
        yield cp


# ═══════════════════════ 你来写：这一轮开单 ═══════════════════════


def turn_input(question: str, is_new_thread: bool) -> dict:
    """返回这一轮交给 ainvoke 的输入。框架会把它【按放法】合并到读档恢复出来的托盘上。

    is_new_thread=True：这个 thread_id 还没有任何存档（第一轮），托盘是空的
    is_new_thread=False：已经有存档了，托盘上有之前所有轮次的东西

    对每一格想清楚两件事：
      1. 它应该【跨轮保留】（记忆），还是【每轮重新开始】（本轮的计数）？
      2. 它的放法是追加 / 合并 / 覆盖，那这一轮应该交什么进去，才能得到想要的结果？

    提示：
      - 回忆问 2、问 3：第二轮还用 initial_state 会怎样？只传 messages 又会怎样？
      - 第一轮的托盘是空的：run_graph_turn 最后要读 final["tool_logs"]，
        如果这一轮 LLM 直接回答、一个工具都没用，这一格有没有可能从来没被放过东西？
      - 消息的格式和 graph_agent.initial_state 里一样（SYSTEM_PROMPT 已经 import 好了）

    D6-4（你来改）：托盘多了 summary（摘要）、summarized（书签）两格，都是【覆盖】。
      新对话放什么？老对话的每一轮要不要传？（检查题 1 的点评）
    """
    if is_new_thread:
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            "tool_logs": {},
            "steps": 0,
            "summary": "",
            "summarized": 1,
        }
    return {"messages": [{"role": "user", "content": question}], "steps": 0}


# ═══════════════════════ 你来写：只交出这一轮新增的部分（D5 遗留 C） ═══════════════════════


def this_turn(before: dict, final: dict) -> AgentRun:
    """TODO：根据【开跑前】和【跑完后】两个托盘，做出只包含这一轮内容的 AgentRun。

    before：这一轮开跑前、读档恢复出来的托盘（新对话时是空字典 {}）
    final： 这一轮跑完后的托盘（整本历史：之前所有轮 + 这一轮）

    返回的 AgentRun 三格：
      answer     这一轮的最终回答
      messages   只要这一轮新增的消息（第一轮会带上 system，没关系，save_run 会跳过它）
      tool_logs  只要这一轮新增的消息里，那些纸条对应的日志

    为什么：save_run 拿到什么就存什么。交整本历史，前几轮的消息和工具日志就会被重复写进账本。

    提示：
      - messages 是"只追加"的格子：之前的消息永远排在前面、一条不少、顺序不变。
        那么"这一轮新增的"在 final["messages"] 的什么位置？用 before 能算出从第几条开始吗？
      - 新对话 before 是 {}，取 before["messages"] 会 KeyError（save_run 里用过的那个办法）
      - tool_logs 是"合并"的格子，开跑前就有的旧日志清不掉。
        想想 save_run 是怎么找日志的（热身问 2）：只认【消息里写着的纸条编号】。
        纸条编号是 LLM 给的，不保证每轮都不一样 —— 编号撞车时，"before 里没有的才算新的"这种判断会出错。
      - 纸条在 assistant 消息的哪个键里、编号在哪个键里？（D5 混淆过的点）
    """
    start = len(before.get("messages", []))
    new_messages = final["messages"][start:]

    ids = []
    for message in new_messages:
        call_id = message.get("tool_call_id")
        if call_id:
            ids.append(call_id)

    tool_logs = {}
    for call_id in ids:
        tool_logs[call_id] = final["tool_logs"][call_id]

    answer = new_messages[-1]["content"]
    # D8（Claude 加）：llm_logs 和 messages 一样是"只追加"的格子，按开跑前有几张切出这一轮的
    llm_logs = final.get("llm_logs", [])[len(before.get("llm_logs", [])):]
    return AgentRun(
        answer=answer, messages=new_messages, tool_logs=tool_logs, llm_logs=llm_logs
    )


# ═══════════════════════ 脚手架：跑一轮 ═══════════════════════


async def run_graph_turn(
    question: str,
    thread_id: str,
    client: AsyncOpenAI,
    model: str,
    max_steps: int,
    checkpointer,
    window_size: int = WINDOW_SIZE,
    summary_batch: int = SUMMARY_BATCH,
    user_id: str = DEFAULT_USER,
    memory: MemoryStore | None = None,
) -> AgentRun:
    """在 thread_id 这条对话上跑一轮。返回的 AgentRun 只包含【这一轮新增】的消息和工具日志（this_turn）。"""
    app = build_graph(
        client, model, max_steps, checkpointer=checkpointer,
        window_size=window_size, summary_batch=summary_batch, memory=memory,
    )
    config = {
        "configurable": {"thread_id": thread_id, "user_id": user_id},  # D6-5：user_id 和 thread_id 坐同一趟车
        "recursion_limit": recursion_limit(max_steps),
    }
    snapshot = await app.aget_state(
        config
    )  # 看看这个槽位有没有存档：没有的话 values 是空字典 {}
    is_new_thread = not snapshot.values
    final = await app.ainvoke(turn_input(question, is_new_thread), config)
    return this_turn(snapshot.values, final)


async def count_snapshots(app, thread_id: str) -> int:
    """这条对话一共存了几张档。"""
    n = 0
    async for _ in app.aget_state_history({"configurable": {"thread_id": thread_id}}):
        n += 1
    return n


async def _main() -> None:
    from app.config import get_settings

    args = sys.argv[1:]
    # D6-4 真机验收：加 --small 就用很小的窗口（n=4、k=2），聊两三轮就能触发压缩
    small = "--small" in args
    args = [a for a in args if a != "--small"]
    if len(args) < 3 or args[0] != "--thread":
        print('用法：uv run python -m app.checkpoint --thread demo-1 [--small] "你的问题"')
        return
    thread_id, question = args[1], " ".join(args[2:])
    n, k = (4, 2) if small else (WINDOW_SIZE, SUMMARY_BATCH)

    s = get_settings()
    client = AsyncOpenAI(api_key=s.deepseek_api_key, base_url=s.deepseek_base_url)
    async with open_checkpointer(s.database_url) as cp:
        run = await run_graph_turn(
            question, thread_id, client, s.deepseek_model, s.max_agent_steps, cp,
            window_size=n, summary_batch=k,
        )
        app = build_graph(client, s.deepseek_model, s.max_agent_steps, checkpointer=cp)
        count = await count_snapshots(app, thread_id)
        tray = (await app.aget_state({"configurable": {"thread_id": thread_id}})).values

    print(run.answer)
    print(
        f"\n[存档] thread_id={thread_id}，这一轮新增 {len(run.messages)} 条消息、"
        f"{len(run.tool_logs)} 条工具日志，这条对话累计 {count} 张存档"
    )
    print("[这一轮的角色] " + " ".join(m["role"] for m in run.messages))
    bookmark = tray.get("summarized", 1)
    print(
        f"[摘要] n={n}、k={k}，托盘 {len(tray['messages'])} 条，书签 {bookmark}，"
        f"窗口 {len(tray['messages']) - bookmark} 条"
    )
    print("[摘要内容] " + (tray.get("summary") or "（还没有）"))


if __name__ == "__main__":
    # psycopg 的异步模式在 Windows 默认的事件循环（ProactorEventLoop）上跑不起来，
    # 会报 "Psycopg cannot use the 'ProactorEventLoop' to run in async mode"。换成 SelectorEventLoop 就好。
    # （Linux / macOS 上本来就是这种，写上也没影响。）
    asyncio.run(_main(), loop_factory=asyncio.SelectorEventLoop)
