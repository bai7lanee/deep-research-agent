"""D11 小例子：interrupt 怎么停、怎么继续。不调 LLM，不用数据库，不花钱。

运行：uv run python playground/d11_interrupt_demo.py
"""

from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class State(TypedDict):
    plan: list[str]


def planner(state):
    print("  planner：拆出 3 个子问题")
    return {"plan": ["隔离级别", "在线DDL", "分区表"]}


def confirm(state):
    print("  confirm：A 行，准备问用户")
    answer = interrupt(state["plan"])
    print("  confirm：B 行，answer =", answer)
    return {"plan": answer}


def researcher(state):
    print("  researcher：开工，要查", state["plan"])
    return {}


graph = StateGraph(State)
graph.add_node("planner", planner)
graph.add_node("confirm", confirm)
graph.add_node("researcher", researcher)
graph.add_edge(START, "planner")
graph.add_edge("planner", "confirm")
graph.add_edge("confirm", "researcher")
graph.add_edge("researcher", END)
app = graph.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "t1"}}

print("【第一次 invoke】")
result = app.invoke({"plan": []}, config)
print("第一次 invoke 返回了，用户看到：", result["__interrupt__"][0].value)
print("存档里记着，下一个要跑的工位：", app.get_state(config).next)

print()
print("（这里可以隔 3 秒，也可以隔 3 天）")
print()

print("【第二次 invoke】")
result = app.invoke(Command(resume=["分区表"]), config)
print("第二次 invoke 返回了，最终 plan：", result["plan"])
print("存档里记着，下一个要跑的工位：", app.get_state(config).next)
