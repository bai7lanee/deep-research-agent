"""D5：用 LangGraph 实现的 Agent。和 agent_core.py 的手写版做同一件事，换一种写法。

    手写版：流程写在一个 for 循环里（"厨师脑子里的流程"）
    图版：  流程画成一张图（"墙上的流程图"），托盘 State 在工位之间流转

          ┌──(没有纸条)──────────────────→ END
START → llm ──(有纸条)──→ tools ──(步数没用完)──→ 回到 llm
                                └──(步数用完)──→ fallback → END

复用：tool_schema、run_tool、classify_status、assistant_to_dict、ToolLog、AgentRun 全部从 agent_core 拿，
      所以 D3 的注册表、容错、降级原样生效；返回值还是 AgentRun，save_run 和 /chat 不用改。

测试：    uv run pytest tests/test_graph.py -x      （和手写版"对拍"，不花钱）
真实试跑：uv run python -m app.graph_agent "现在几点？顺便算一下 23*47"
"""

import operator
import time
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import AsyncOpenAI

from app.agent_core import (
    FALLBACK_HINT,
    FALLBACK_NOTE,
    SYSTEM_PROMPT,
    AgentRun,
    ToolLog,
    assistant_to_dict,
    classify_status,
    run_tool,
    tool_schema,
)
from app.tools import TOOLS


# ═══════════════════════ 第 1 部分：托盘（State） ═══════════════════════


class AgentState(TypedDict):
    """托盘上的三格。

      messages   整本对话记录（list[dict]），新消息【追加】到后面
      tool_logs  工具日志（dict[str, ToolLog]，key 是纸条编号），新日志【合并】进来
      steps      已经问过几次 LLM（int），新值直接【覆盖】

    写法：  格子名: Annotated[类型, 放法]     （覆盖的格子不用 Annotated，直接写类型）
    放法：  operator.add（列表相加）、operator.or_（字典合并）
    """

    messages: Annotated[list[dict], operator.add]
    tool_logs: Annotated[dict[str, ToolLog], operator.or_]
    steps: int


# ═══════════════════════ 第 1.5 部分：滑动窗口（D6-3） ═══════════════════════


WINDOW_SIZE = 20  # 交给 LLM 时，除了 system，最多再带几条消息


def window(messages: list[dict], n: int) -> list[dict]:
    """D6-3（你来写）：从托盘的整本 messages 里"复印"出交给 LLM 的那一份。托盘本身一条都不动。

    规矩：
      ① 第 0 条 system 永远带上
      ② 其余部分只带最近 n 条（所以结果最多 n + 1 条）
      ③ system 后面的第一条不能是 tool 回执：起点往后挪，扔掉孤儿回执（检查题 3 的结论）
      ④ （D6-3 第二步，你来加）托盘里最后一条 user（这一轮的问题）必须在窗口里：
         最近 n 条里已经有它 → 什么都不加；没有 → 把它钉在 system 后面。所以结果最多 n + 2 条

    例子（讲解里那个托盘，下标 0～9）：
      n=4 → [0] + [6..9]
      n=6 → 起点落在 [4]（call_2 的回执，纸条在 [2]）→ 往后挪 → [0] + [5..9]
      n=7 → 起点落在 [3]，[3][4] 都是孤儿 → [0] + [5..9]
      消息不到 n 条 → 原样全部带上
      n=1 → 最近 1 条是 [9]，最后一条 user 是 [6]，不在里面 → [0] + [6] + [9]

    例子（一轮里连调 4 次工具：[0]s [1]u [2]a [3]t [4]a [5]t [6]a [7]t [8]a [9]t）：
      n=6 → 最近 6 条是 [4..9]，[1] 不在里面 → [0] + [1] + [4..9]，共 8 条
      n=3 → 最近 3 条是 [7..9]，[7] 是孤儿扔掉 → [8..9]；再钉上 [1] → [0] + [1] + [8..9]

    提示：
      - 先把 system 和"其余部分"分开，再从其余部分里取最后 n 条（切片取最后几个元素怎么写？）
      - 挪起点：开头那条是 tool 就去掉，直到开头不是 tool（或者去光了）为止
      - 不要改传进来的列表（它就是托盘里那一份），用切片和 + 造新列表
      - ④：从后往前找最后一条 user，记下标（检查题 4）。用下标判断它在不在窗口里，比按内容比较可靠
      - ④：托盘可能只有 system、一条 user 都没有（测试会试），这时候怎么办？
    """
    others = messages[1:]
    tail = others[-n:]
    while tail and tail[0]["role"] == "tool":
        tail = tail[1:]

    ans = 1
    for i in range(len(messages) - 1, 0, -1):
        if messages[i]["role"] == "user":
            ans = i
            break
    if ans >= len(messages) - len(tail):
        return [messages[0]] + tail
    return [messages[0]] + [messages[ans]] + tail


# ═══════════════════════ 第 2 部分：工位、分拣员、连线 ═══════════════════════


def build_graph(
    client: AsyncOpenAI,
    model: str,
    max_steps: int,
    checkpointer=None,
    window_size: int = WINDOW_SIZE,
):
    """造一张图并 compile 成可以运行的 app。

    为什么工位都写在这个函数【里面】？
      工位要用到 client、model、max_steps，但 LangGraph 调用工位时只会递给它一个托盘（state）。
      写在里面的函数可以直接用外层函数的变量 —— 相当于开工前先给每个工位配好工具，
      之后谁来干活都不用再递一次。（这叫"闭包"，和 D1 的依赖注入是同一个目的：工具从外面给进来。）

    window_size：交给 LLM 时用 window(..., window_size) 裁出窗口（D6-3）。托盘照旧整本保留。

    工位的规矩：收到 state（托盘，像字典一样用 state["格子名"] 读），
               返回一个 dict（改单），只写【要改的格子】和【新的东西】，不要把整个托盘交回去。
    """
    tools = [tool_schema(t) for t in TOOLS.values()]  # 工具清单（菜单），和手写版一样

    async def llm_node(state: AgentState) -> dict:
        """问一次 LLM（带工具清单），把回复追加进 messages，steps 加 1。"""
        resp = await client.chat.completions.create(
            model=model, messages=window(state["messages"], window_size), tools=tools
        )
        msg = [assistant_to_dict(resp.choices[0].message)]
        steps = state["steps"] + 1
        return {"messages": msg, "steps": steps}

    async def tools_node(state: AgentState) -> dict:
        """执行最后一条消息里的所有纸条，每张纸条：计时、run_tool、做 ToolLog、做一条 tool 消息。"""
        messages = []
        tool_logs = {}
        for call in state["messages"][-1]["tool_calls"]:
            tool_name = call["function"]["name"]
            tool_args = call["function"]["arguments"]

            start = time.perf_counter()
            result = await run_tool(tool_name, tool_args)
            end = time.perf_counter()
            tool_log = ToolLog(
                llm_call_id=call["id"],
                tool_name=tool_name,
                arguments=tool_args,
                result=result,
                status=classify_status(result),
                duration_ms=int((end - start) * 1000),
            )

            tool_logs[call["id"]] = tool_log
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": result}
            )
        return {"messages": messages, "tool_logs": tool_logs}

    async def fallback_node(state: AgentState) -> dict:
        """保险丝断了。临时拼上兜底提示 FALLBACK_HINT（一条 user 消息），再问一次 LLM（【不带】工具清单），
        回答末尾加上 FALLBACK_NOTE，作为一条 assistant 消息。

        """
        hint = [{"role": "user", "content": FALLBACK_HINT}]
        resp = await client.chat.completions.create(
            model=model, messages=window(state["messages"], window_size) + hint
        )
        # 在兜底回答的末尾加上 FALLBACK_NOTE
        final = resp.choices[0].message.content + FALLBACK_NOTE
        messages = [{"role": "assistant", "content": final}]
        return {"messages": messages}

    def route_after_llm(state: AgentState) -> str:
        """分拣员 ①。llm 工位刚干完：最后一条消息有纸条 → 返回 "tools"；没有 → 返回 END。

        提示：没有纸条时，那条字典里可能根本没有 "tool_calls" 这个键（看 assistant_to_dict）。
              用 ["键"] 取会报 KeyError，用什么取不会报错？（save_run 里用过）
        """
        if not state["messages"][-1].get("tool_calls"):
            return END
        return "tools"

    def route_after_tools(state: AgentState) -> str:
        """分拣员 ②。tools 工位刚干完：步数用完 → 返回 "fallback"；没用完 → 返回 "llm"。"""
        if state["steps"] >= max_steps:
            return "fallback"
        return "llm"

    graph = StateGraph(AgentState)
    # TODO：连线。用到这几个（都是 graph 的方法）：
    #   graph.add_node("工位名", 工位函数)                          —— 把工位放上墙（三个）
    #   graph.add_edge(起点, 终点)                                  —— 普通边；START、END 是两个特殊的起点/终点
    #   graph.add_conditional_edges("工位名", 分拣函数, [可能的去向])  —— 条件边；最后的列表写分拣员可能返回的所有值
    # 工位名必须是 "llm"、"tools"、"fallback"（测试按这三个名字检查）。对照文件开头的图，一共 3 个工位 + 4 条线。
    graph.add_node("llm", llm_node)
    graph.add_node("tools", tools_node)
    graph.add_node("fallback", fallback_node)
    graph.add_edge(START, "llm")
    graph.add_edge("fallback", END)
    graph.add_conditional_edges("llm", route_after_llm, ["tools", END])
    graph.add_conditional_edges("tools", route_after_tools, ["llm", "fallback"])
    return graph.compile(checkpointer=checkpointer)


# ═══════════════════════ 脚手架：开单、取结果、试跑 ═══════════════════════


def recursion_limit(max_steps: int) -> int:
    """LangGraph 自带一根保险丝：一次运行最多经过多少个工位（默认 25），超了就抛 GraphRecursionError。
    我们的保险丝是 max_steps（问几次 LLM）。每一轮要过 llm + tools 两个工位，再加上兜底，
    所以给它留够 2 * max_steps + 余量，让【我们的】保险丝先断、走兜底出口，而不是让框架直接报错。"""
    return 2 * max_steps + 5


def initial_state(question: str) -> AgentState:
    """开单：托盘的初始样子。和手写版开头的 messages 一模一样。"""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "tool_logs": {},
        "steps": 0,
    }


async def run_graph_detailed(
    question: str,
    client: AsyncOpenAI,
    model: str,
    max_steps: int = 8,
    window_size: int = WINDOW_SIZE,
) -> AgentRun:
    """和 run_agent_detailed 同样的签名、同样的返回值，所以 save_run、/chat 一行都不用改。"""
    app = build_graph(client, model, max_steps, window_size=window_size)
    final = await app.ainvoke(
        initial_state(question), {"recursion_limit": recursion_limit(max_steps)}
    )
    return AgentRun(
        answer=final["messages"][-1]["content"],
        messages=final["messages"],
        tool_logs=final["tool_logs"],
    )


async def _main() -> None:
    import sys

    from app.config import get_settings

    s = get_settings()
    client = AsyncOpenAI(api_key=s.deepseek_api_key, base_url=s.deepseek_base_url)
    question = " ".join(sys.argv[1:]) or "现在几点？顺便算一下 23*47。"
    run = await run_graph_detailed(
        question, client, s.deepseek_model, s.max_agent_steps
    )
    for log in run.tool_logs.values():
        print(
            f"[工具] {log.tool_name}({log.arguments}) {log.status} {log.duration_ms}ms -> {log.result[:100]}"
        )
    print(run.answer)


if __name__ == "__main__":
    import asyncio

    asyncio.run(_main())
