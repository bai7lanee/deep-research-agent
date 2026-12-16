"""D5：LangGraph 版 Agent。

核心思路是"对拍"：同一个假 LLM 剧本，分别交给手写版 run_agent_detailed 和图版 run_graph_detailed，
两边必须调用 LLM 一样多次、每次发出去的 messages 一模一样、最后的 AgentRun 也一样。
手写版已经被 D2～D4 的测试验证过，所以图版只要和它"对得上"就是对的。

测试从简单到复杂排列，可以一个一个攻克：
    uv run pytest tests/test_graph.py -x        # -x：遇到第一个失败就停，先修它
"""

import asyncio

import pytest

from app.agent_core import FALLBACK_HINT, FALLBACK_NOTE, AgentRun, run_agent_detailed
from app.graph_agent import build_graph, run_graph_detailed
from app.models import Message, ToolCall
from app.persistence import save_run
from tests.db_helpers import all_rows, make_test_db
from tests.test_agent_core import FakeClient, note, reply


# ─────────────── 小工具 ───────────────


def run_both(script, max_steps=8):
    """同一个剧本跑两遍：手写版一遍、图版一遍。"""
    hand_fake, graph_fake = FakeClient(script), FakeClient(script)
    hand = asyncio.run(run_agent_detailed("测试", hand_fake, model="fake", max_steps=max_steps))
    # D6-3：手写版没有滑动窗口，对拍时把图版的窗口开到足够大（等于关掉），只比"图的走法"
    graph = asyncio.run(run_graph_detailed("测试", graph_fake, model="fake", max_steps=max_steps, window_size=10**6))
    return hand, hand_fake, graph, graph_fake


def logs_without_time(run: AgentRun) -> dict:
    """耗时每次都不一样，对拍时去掉。"""
    return {k: (v.llm_call_id, v.tool_name, v.arguments, v.result, v.status) for k, v in run.tool_logs.items()}


def assert_same(hand, hand_fake, graph, graph_fake):
    assert len(graph_fake.calls) == len(hand_fake.calls), \
        f"图版问了 LLM {len(graph_fake.calls)} 次，手写版问了 {len(hand_fake.calls)} 次"
    for i, (h, g) in enumerate(zip(hand_fake.calls, graph_fake.calls), 1):
        assert [m["role"] for m in g["messages"]] == [m["role"] for m in h["messages"]], \
            f"第 {i} 次问 LLM 时，两边 messages 的角色顺序不一样（多了或少了消息？是不是有重复？）"
        assert g["messages"] == h["messages"], f"第 {i} 次问 LLM 时，两边发出去的 messages 内容不一样"
        assert bool(g.get("tools")) == bool(h.get("tools")), f"第 {i} 次问 LLM 时，一边带了工具清单、一边没带"
    assert graph.messages == hand.messages, "最终的整本 messages 不一样"
    assert graph.answer == hand.answer
    assert logs_without_time(graph) == logs_without_time(hand), "工具日志不一样"


# ─────────────── 第 1 关：图的形状 ───────────────


def test_graph_has_three_nodes():
    app = build_graph(FakeClient(lambda n, kw: reply(content="x")), "fake", 8)
    nodes = set(app.get_graph().nodes) - {"__start__", "__end__"}
    assert nodes == {"llm", "tools", "fallback"}, f"工位名字应该是 llm、tools、fallback，现在是 {nodes}"


# ─────────────── 第 2 关：不用工具，直接回答（只需要 llm 工位 + 第一个分拣员） ───────────────


def test_direct_answer():
    out = run_both(lambda n, kw: reply(content="你好！"))
    assert_same(*out)
    assert out[2].answer == "你好！"


# ─────────────── 第 3 关：用一次工具（需要 tools 工位 + 第二个分拣员） ───────────────


def test_one_tool_then_answer():
    def script(n, kw):
        if n == 1:
            return reply(tool_calls=[note("call_1", "calculator", '{"expression": "23*47"}')])
        return reply(content="等于 1081")

    hand, hand_fake, graph, graph_fake = out = run_both(script)
    assert_same(*out)
    assert graph.tool_logs["call_1"].result == "1081"
    assert graph.tool_logs["call_1"].status == "ok"
    assert isinstance(graph.tool_logs["call_1"].duration_ms, int)


def test_two_notes_in_one_reply():
    """一次回复两张纸条：tools 工位要把两张都执行，按顺序交回两条 tool 消息。"""

    def script(n, kw):
        if n == 1:
            return reply(tool_calls=[
                note("call_A", "calculator", '{"expression": "1+1"}'),
                note("call_B", "calculator", '{"expression": "1/0"}'),
            ])
        return reply(content="算好了")

    hand, hand_fake, graph, graph_fake = out = run_both(script)
    assert_same(*out)
    assert graph.tool_logs["call_B"].status == "error"


def test_bad_arguments_go_back_to_llm():
    def script(n, kw):
        if n == 1:
            return reply(tool_calls=[note("call_1", "calculator", '{"expr": "2+2"}')])
        if n == 2:
            return reply(tool_calls=[note("call_2", "calculator", '{"expression": "2+2"}')])
        return reply(content="等于 4")

    assert_same(*run_both(script))


# ─────────────── 第 4 关：保险丝和兜底（需要 fallback 工位） ───────────────


def stubborn(n, kw):
    """犯倔的 LLM：只要给了工具清单就一直写纸条；兜底那次没给清单，只能总结。"""
    if not kw.get("tools"):
        return reply(content="兜底总结")
    return reply(tool_calls=[note(f"call_{n}", "calculator", f'{{"expression": "{n}+{n}"}}')])


@pytest.mark.parametrize("max_steps", [1, 3])
def test_fuse_and_fallback(max_steps):
    hand, hand_fake, graph, graph_fake = out = run_both(stubborn, max_steps=max_steps)
    assert_same(*out)
    assert len(graph_fake.calls) == max_steps + 1, f"{max_steps} 步 + 1 次兜底"
    assert graph.answer == "兜底总结" + FALLBACK_NOTE
    # D5 遗留 A：兜底提示只"说给 LLM 听"，不进托盘（否则会被存档、落库，看起来像用户说的）
    assert graph_fake.calls[-1]["messages"][-1] == {"role": "user", "content": FALLBACK_HINT}, \
        "兜底那次问 LLM 时，发出去的最后一条仍然要是兜底提示"
    assert all(m.get("content") != FALLBACK_HINT for m in graph.messages), \
        "兜底提示不能留在最终的 messages 里"
    assert [m["role"] for m in graph.messages[-2:]] == ["tool", "assistant"], \
        "最后应该是：最后一条工具结果 → 兜底回答，中间没有别的"


def test_big_max_steps_does_not_hit_langgraph_limit():
    """max_steps=15 时要经过 30 多个工位，超过 LangGraph 默认的 25。
    脚手架里的 recursion_limit 会放宽限制，应该走我们的兜底，而不是抛 GraphRecursionError。"""
    hand, hand_fake, graph, graph_fake = out = run_both(stubborn, max_steps=15)
    assert_same(*out)
    assert len(graph_fake.calls) == 16


# ─────────────── 第 5 关：记账员 save_run 照样能用 ───────────────


def test_graph_run_can_be_saved(tmp_path):
    def script(n, kw):
        if n == 1:
            return reply(tool_calls=[note("call_1", "calculator", '{"expression": "6*7"}')])
        return reply(content="42")

    graph = asyncio.run(run_graph_detailed("6*7=?", FakeClient(script), model="fake"))
    sm = make_test_db(tmp_path / "t.db")

    async def save():
        async with sm() as s:
            return await save_run(s, graph)

    asyncio.run(save())
    msgs = asyncio.run(all_rows(sm, Message))
    calls = asyncio.run(all_rows(sm, ToolCall))
    assert [m.role for m in msgs] == ["user", "assistant", "tool", "assistant"]
    assert len(calls) == 1 and calls[0].result == "42" and calls[0].message_id == msgs[1].id
