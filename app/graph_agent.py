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


# ═══════════════════════ 第 2 部分：工位、分拣员、连线 ═══════════════════════


def build_graph(client: AsyncOpenAI, model: str, max_steps: int, checkpointer=None):
    """造一张图并 compile 成可以运行的 app。

    为什么工位都写在这个函数【里面】？
      工位要用到 client、model、max_steps，但 LangGraph 调用工位时只会递给它一个托盘（state）。
      写在里面的函数可以直接用外层函数的变量 —— 相当于开工前先给每个工位配好工具，
      之后谁来干活都不用再递一次。（这叫"闭包"，和 D1 的依赖注入是同一个目的：工具从外面给进来。）

    工位的规矩：收到 state（托盘，像字典一样用 state["格子名"] 读），
               返回一个 dict（改单），只写【要改的格子】和【新的东西】，不要把整个托盘交回去。
    """
    tools = [tool_schema(t) for t in TOOLS.values()]   # 工具清单（菜单），和手写版一样

    async def llm_node(state: AgentState) -> dict:
        """TODO：问一次 LLM（带工具清单），把回复追加进 messages，steps 加 1。

        提示：调用方式和手写版一模一样；回复对象怎么变成字典？手写版里有现成的函数。
        想一想：改单里 messages 那格放的是【整本】还是【只有新的那一条】？
        """
        resp = await client.chat.completions.create(model=model, 
                                                    messages=state["messages"],
                                                    tools=tools)
        msg = [assistant_to_dict(resp.choices[0].message)]
        steps = state["steps"] + 1
        return {"messages": msg, "steps": steps}

    async def tools_node(state: AgentState) -> dict:
        """TODO：执行最后一条消息里的所有纸条，每张纸条：计时、run_tool、做 ToolLog、做一条 tool 消息。

        提示：
          - 纸条在哪？托盘上最后一条消息的 "tool_calls" 里
          - ⚠️ 托盘上的纸条是 assistant_to_dict 造出来的。它是【字典】还是【对象】？
            手写版里写的是 call.function.name，这里还能照抄吗？（热身题 3）
          - 先用两个空容器（一个列表、一个字典）把这一轮的新消息、新日志攒起来，最后一起放进改单
        """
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
                duration_ms=int((end-start) * 1000))
                        
            tool_logs[call["id"]] = tool_log
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        return {"messages": messages, "tool_logs": tool_logs}


    async def fallback_node(state: AgentState) -> dict:
        """TODO：保险丝断了。追加兜底提示 FALLBACK_HINT（一条 user 消息），再问一次 LLM（【不带】工具清单），
        回答末尾加上 FALLBACK_NOTE，作为一条 assistant 消息。

        提示：手写版是先 messages.append(提示) 再问 LLM。但工位不能直接改托盘 ——
              那就先在本地拼一个"托盘上的消息 + 提示"的新列表拿去问 LLM，
              然后改单里放【两条】新消息：提示 和 最终回答（顺序要和手写版一致）。
        """
        messages = [{"role": "user", "content": FALLBACK_HINT}]
        resp = await client.chat.completions.create(model=model, 
                                                    messages=state["messages"] + messages)
        # 在兜底回答的末尾加上 FALLBACK_NOTE
        final = resp.choices[0].message.content + FALLBACK_NOTE
        messages.append({"role": "assistant", "content": final})
        return {"messages": messages}

    def route_after_llm(state: AgentState) -> str:
        """TODO：分拣员 ①。llm 工位刚干完：最后一条消息有纸条 → 返回 "tools"；没有 → 返回 END。

        提示：没有纸条时，那条字典里可能根本没有 "tool_calls" 这个键（看 assistant_to_dict）。
              用 ["键"] 取会报 KeyError，用什么取不会报错？（save_run 里用过）
        """
        if not state["messages"][-1].get("tool_calls"):
            return END
        return "tools"

    def route_after_tools(state: AgentState) -> str:
        """TODO：分拣员 ②。tools 工位刚干完：步数用完 → 返回 "fallback"；没用完 → 返回 "llm"。

        提示：用你在问 3 里走过的 max_steps=1 的例子检查一下："用完"是 > 还是 >=？
        """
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


async def run_graph_detailed(question: str, client: AsyncOpenAI, model: str, max_steps: int = 8) -> AgentRun:
    """和 run_agent_detailed 同样的签名、同样的返回值，所以 save_run、/chat 一行都不用改。"""
    app = build_graph(client, model, max_steps)
    final = await app.ainvoke(initial_state(question), {"recursion_limit": recursion_limit(max_steps)})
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
    run = await run_graph_detailed(question, client, s.deepseek_model, s.max_agent_steps)
    for log in run.tool_logs.values():
        print(f"[工具] {log.tool_name}({log.arguments}) {log.status} {log.duration_ms}ms -> {log.result[:100]}")
    print(run.answer)


if __name__ == "__main__":
    import asyncio

    asyncio.run(_main())
