"""D6-1：流式输出。把图的每一步（每份改单）实时推给前端。

    /chat         做完才送：等整轮跑完，一次性返回回答
    /chat/stream  订单状态：每个工位交出改单，就推一条 SSE 事件；最后推一条 done

LangGraph 的 app.astream(输入, config, stream_mode="updates") 每经过一个工位，吐出一份改单的复印件：
    {"llm":   {"messages": [assistant 消息], "steps": 1}}
    {"tools": {"messages": [tool 消息, ...], "tool_logs": {"call_1": ToolLog(...)}}}
    {"fallback": {"messages": [assistant 消息]}}
外层只有一个键：工位名；里面是这个工位交的改单（只有它写的那几格）。

你写两处：to_event（把改单翻译成前端事件）、run_graph_turn_stream（跑一轮，边跑边吐）。

测试：uv run pytest tests/test_stream.py -x
"""

from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI

from app.checkpoint import this_turn, turn_input
from app.graph_agent import build_graph, recursion_limit
from app.memory import DEFAULT_USER, MemoryStore

PREVIEW_CHARS = (
    300  # 工具结果可能很长（RAG 一次返回好几段文档），推给前端只看开头这么多字
)


# ═══════════════════════ 你来写：改单 → 前端事件 ═══════════════════════


def to_event(node: str, update: dict) -> dict:
    """TODO：把一个工位的改单翻译成前端看得懂的事件（一个能直接转成 JSON 的普通 dict）。

    node    工位名："llm" / "tools" / "fallback"
    update  这个工位交的改单（就是你 D5 在工位里 return 的那个 dict）

    要返回的样子（键名、结构要和下面一模一样，测试和前端都按这个读）：

      llm：      {"node": "llm",
                  "content": 这条 assistant 消息的 content（可能是 None）,
                  "tool_calls": [{"name": 工具名, "arguments": 参数字符串}, ...]}   ← 没有纸条就是 []

      tools：    {"node": "tools",
                  "results": [{"name": 工具名, "status": 状态, "duration_ms": 耗时,
                               "result": 结果的前 PREVIEW_CHARS 个字}, ...]}   ← 每张纸条一项，顺序和 tool 消息一致

      fallback： {"node": "fallback", "content": 兜底回答}

    提示：
      - 你在问 4 里想到的两件事：ToolLog 不是 JSON 认识的类型；reasoning_content 很长，前端不需要。
        所以只挑前端要的字段，一个个抄出来，不要把改单（或者消息、ToolLog）整个塞进去。
      - llm 和 fallback 改单里的 messages 都只有一条（是列表！）；纸条在哪个键、工具名在第几层？（D5 混淆过的点）
      - tools 的结果从哪拿最方便？改单里有两格：messages（tool 消息，只有编号和 content）和
        tool_logs（ToolLog，名字、状态、耗时、结果都有）。按 tool 消息的顺序，用编号去 tool_logs 里取。
      - 字符串切前 N 个字：s[:N]
    """
    if node == "llm":
        tool_calls = []
        for tool_call in update["messages"][0].get("tool_calls", []):
            tool_calls.append(
                {
                    "name": tool_call["function"]["name"],
                    "arguments": tool_call["function"]["arguments"],
                }
            )
        return {
            "node": "llm",
            "content": update["messages"][0]["content"],
            "tool_calls": tool_calls,
        }

    if node == "tools":
        results = []
        for message in update["messages"]:
            tool_log = update["tool_logs"][message["tool_call_id"]]
            results.append(
                {
                    "name": tool_log.tool_name,
                    "status": tool_log.status,
                    "duration_ms": tool_log.duration_ms,
                    "result": tool_log.result[:PREVIEW_CHARS],
                }
            )
        return {"node": "tools", "results": results}

    if node == "fallback":
        return {"node": "fallback", "content": update["messages"][0]["content"]}


# ═══════════════════════ 你来写：跑一轮，边跑边吐 ═══════════════════════


async def run_graph_turn_stream(
    question: str,
    thread_id: str,
    client: AsyncOpenAI,
    model: str,
    max_steps: int,
    checkpointer,
    user_id: str = DEFAULT_USER,
    memory: MemoryStore | None = None,
) -> AsyncIterator[tuple[str, Any]]:
    """TODO：和 checkpoint.run_graph_turn 做同一件事，区别是【边跑边吐】。

    这是一个"异步生成器"：函数里写 yield，调用方用 async for 一条条拿。它吐两种东西：
      ("step", 事件 dict)    每经过一个工位吐一次，事件由 to_event 翻译
      ("done", AgentRun)     最后吐一次：只包含这一轮新增内容的 AgentRun（交给 save_run 落库）

    步骤（先把 run_graph_turn 读一遍，前三行几乎可以照抄）：
      1. 造图、造 config、读档拿到【开跑前】的托盘 before
      2. 用 astream 代替 ainvoke（参数一样，多一个 stream_mode="updates"），async for 每份改单：
         改单外层是 {工位名: 改单}，拆开交给 to_event，yield 出去
      3. 流跑完了：this_turn 要的 final 从哪里来？（你答的问 3：从存档员那里，用第 1 步读档的同一个方法）
      4. yield ("done", this_turn(before, final))

    提示：
      - 生成器里不能 return 一个值给调用方（async 生成器里写 return 值 直接是语法错误），所以结果也用 yield 交出去
      - 一个字典只有一个键时，拆开它：for node, update in chunk.items(): ...
      - 第 1 步读到的是快照对象 snapshot，托盘在 snapshot.values；第 3 步也一样
    """
    app = build_graph(
        client, model, max_steps, checkpointer=checkpointer, memory=memory
    )
    config = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": user_id,
        },  # D6-5：user_id 和 thread_id 坐同一趟车
        "recursion_limit": recursion_limit(max_steps),
    }
    snapshot = await app.aget_state(config)  # 读档，存档员按照thread_id取出最新托盘
    is_new_thread = not snapshot.values

    async for chunk in app.astream(
        turn_input(question, is_new_thread), config, stream_mode="updates"
    ):
        for node, update in chunk.items():
            event = to_event(node, update)
            yield ("step", event)
    final = (await app.aget_state(config)).values
    yield ("done", this_turn(snapshot.values, final))
