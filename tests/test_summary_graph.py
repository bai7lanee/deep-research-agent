"""D6-4 第 2 步（下）：llm / fallback 两个工位接上摘要。

假 LLM 同时扮演两个角色：
  摘要员 —— 第一条消息是 SUMMARY_SYSTEM_PROMPT 的那次调用，依次回 "摘要v1"、"摘要v2"……
  Agent  —— 其余调用，按各个测试的剧本回复

    uv run pytest tests/test_summary_graph.py -x
"""

import asyncio

from app.agent_core import FALLBACK_HINT
from app.graph_agent import (
    SUMMARY_SYSTEM_PROMPT,
    build_graph,
    context,
    initial_state,
    recursion_limit,
    summarize,
)
from tests.test_agent_core import FakeClient, note, reply


def is_summary_call(kw) -> bool:
    return kw["messages"][0]["content"] == SUMMARY_SYSTEM_PROMPT


class TwoRoles:
    """把"摘要员"和"Agent"的调用分开记，agent(k, kw) 里的 k 只数 Agent 的调用。"""

    def __init__(self, agent):
        self.agent = agent
        self.summary_calls: list[dict] = []
        self.agent_calls: list[dict] = []

    def __call__(self, n, kw):
        if is_summary_call(kw):
            self.summary_calls.append(kw)
            return reply(content=f"摘要v{len(self.summary_calls)}")
        self.agent_calls.append(kw)
        return self.agent(len(self.agent_calls), kw)


def run(agent, max_steps, n, k, state=None):
    roles = TwoRoles(agent)
    fake = FakeClient(roles)
    app = build_graph(fake, "fake", max_steps, window_size=n, summary_batch=k)
    final = asyncio.run(
        app.ainvoke(state or initial_state("帮我查一个难问题"), {"recursion_limit": recursion_limit(max_steps)})
    )
    # FakeClient 记下的是深拷贝，以它为准
    roles.summary_calls = [c for c in fake.calls if is_summary_call(c)]
    roles.agent_calls = [c for c in fake.calls if not is_summary_call(c)]
    return roles, final


def tool_note(k):
    return reply(tool_calls=[note(f"call_{k}", "calculator", '{"expression": "1+1"}')])


# ─────────────── 第 0 关：摘要员（脚手架，Claude 写的，先确认它能用） ───────────────


def test_summarize_scaffold():
    fake = FakeClient(lambda n, kw: reply(content="  新摘要  "))
    msgs = [
        {"role": "user", "content": "我叫小明"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "calculator", "arguments": '{"expression": "23*47"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "1081"},
    ]
    assert asyncio.run(summarize(fake, "fake", "旧摘要", msgs)) == "新摘要"
    call = fake.calls[0]
    assert not call.get("tools"), "摘要员不带工具清单"
    text = call["messages"][1]["content"]
    for piece in ("旧摘要", "我叫小明", "calculator", "1081"):
        assert piece in text


# ─────────────── 第 1 关：短对话不压缩，和以前一样 ───────────────


def test_short_turn_never_summarizes():
    roles, final = run(lambda k, kw: tool_note(k) if k == 1 else reply(content="好了"), 8, 20, 10)
    assert roles.summary_calls == [], "消息远远不够 n+k，不该叫摘要员"
    assert final["summary"] == "" and final["summarized"] == 1
    assert roles.agent_calls[-1]["messages"] == final["messages"][:-1], "没压缩时，交给 LLM 的就是整本托盘"


# ─────────────── 第 2 关：一轮里连调 5 次工具，n=4、k=2 ───────────────
#
# 每次问 Agent 之前托盘有几条、书签在哪（[0]s [1]u [2]a [3]t [4]a [5]t ……）：
#   第 1 次  2 条   窗口 1 条                         不压
#   第 2 次  4 条   窗口 3 条                         不压
#   第 3 次  6 条   窗口 5 条                         不压
#   第 4 次  8 条   窗口 7 条 ≥ 6 → 切点 3 是回执 → 4  压 [1..3] → 摘要v1，书签 4
#   第 5 次 10 条   窗口 6 条 ≥ 6 → 切点 6             压 [4..5] → 摘要v2，书签 6
#   第 6 次 12 条   窗口 6 条 ≥ 6 → 切点 8             压 [6..7] → 摘要v3，书签 8
EXPECTED = [(2, "", 1), (4, "", 1), (6, "", 1), (8, "摘要v1", 4), (10, "摘要v2", 6), (12, "摘要v3", 8)]


def long_turn():
    return run(lambda k, kw: tool_note(k) if k <= 5 else reply(content="查完了"), 8, 4, 2)


def test_long_turn_summarizes_at_the_right_time():
    roles, final = long_turn()
    assert len(roles.agent_calls) == 6, "Agent 应该被问 6 次（5 次开纸条 + 1 次回答）"
    assert len(roles.summary_calls) == 3, f"应该压 3 次（第 4、5、6 次问 Agent 之前），实际 {len(roles.summary_calls)} 次"
    assert final["summary"] == "摘要v3" and final["summarized"] == 8, "最后的摘要和书签不对"
    assert final["steps"] == 6, "steps 只数 Agent，不数摘要员"
    assert len(final["messages"]) == 13, "托盘要整本保留"


def test_each_agent_call_uses_fresh_summary():
    """先压再拼，而且拼的时候用的是【刚算出来的】摘要和书签。"""
    roles, final = long_turn()
    for i, (length, summary, summarized) in enumerate(EXPECTED, 1):
        got = roles.agent_calls[i - 1]["messages"]
        want = context(final["messages"][:length], summary, summarized)
        assert got == want, (
            f"第 {i} 次问 Agent：应该是 context(托盘前 {length} 条, {summary!r}, {summarized})。"
            "如果摘要晚了一拍，多半是先拼后压，或者拼的时候又去读了 state"
        )
        assert roles.agent_calls[i - 1].get("tools"), "llm 工位还要带工具清单"


def test_summarizer_gets_the_right_slice():
    roles, final = long_turn()
    first = roles.summary_calls[0]["messages"][1]["content"]
    assert "（无）" in first, "第一次压缩时还没有旧摘要"
    for piece in ("帮我查一个难问题", "calculator", "工具结果"):
        assert piece in first, "第一次压的是 [1..3]：问题、纸条、回执，三样都要交给摘要员"
    second = roles.summary_calls[1]["messages"][1]["content"]
    assert "摘要v1" in second, "第二次压缩要把上一版摘要交进去（滚动摘要）"
    assert "帮我查一个难问题" not in second, "第二次只压 [4..5]，[1] 已经在摘要里了，不能重复压"


# ─────────────── 第 3 关：兜底只拼、不压 ───────────────
#
# n=2、k=1、max_steps=3，每次都开纸条：
#   第 1 次  2 条 窗口 1  不压
#   第 2 次  4 条 窗口 3 ≥ 3 → 切点 2       → 摘要v1，书签 2
#   第 3 次  6 条 窗口 4 ≥ 3 → 切点 3 是回执 → 4 → 摘要v2，书签 4
#   兜底     8 条 窗口 4（够了，但兜底不压）


def test_fallback_uses_context_without_compressing():
    roles, final = run(lambda k, kw: reply(content="兜底回答") if k == 4 else tool_note(k), 3, 2, 1)
    assert len(roles.summary_calls) == 2, "只有前两次 llm 工位压过，兜底那次不压"
    last = roles.agent_calls[-1]
    assert not last.get("tools"), "兜底不带工具清单"
    hint = {"role": "user", "content": FALLBACK_HINT}
    assert last["messages"] == context(final["messages"][:8], "摘要v2", 4) + [hint], \
        "兜底交给 LLM 的应该是 context(托盘, 摘要, 书签) + 兜底提示"
    assert final["summary"] == "摘要v2" and final["summarized"] == 4


# ─────────────── 第 4 关：老存档里没有这两格 ───────────────


def test_old_snapshot_without_new_fields():
    """D6-4 之前存的对话：托盘里没有 summary、summarized。不能 KeyError，要当成"没摘要、书签在 1"。"""
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(3):
        msgs += [{"role": "user", "content": f"问{i}"}, {"role": "assistant", "content": f"答{i}"}]
    msgs.append({"role": "user", "content": "新问题"})  # 共 8 条，窗口 7 ≥ 6
    old_state = {"messages": msgs, "tool_logs": {}, "steps": 0}
    roles, final = run(lambda k, kw: reply(content="好"), 8, 4, 2, state=old_state)
    assert len(roles.summary_calls) == 1, "从书签 1 开始算，窗口 7 条 ≥ 6，要压一次"
    assert final["summary"] == "摘要v1" and final["summarized"] == 3


# ─────────────── 第 5 关：真机验收的 bug（问和答不能拆开） ───────────────


def test_real_bug_summarizer_sees_question_and_answer():
    from tests.test_compress import sum1_tray

    state = {"messages": sum1_tray(), "tool_logs": {}, "steps": 0, "summary": "小明，关心 TiDB", "summarized": 6}
    roles, final = run(lambda k, kw: reply(content="你叫小明"), 8, 4, 2, state=state)
    assert len(roles.summary_calls) == 1
    text = roles.summary_calls[0]["messages"][1]["content"]
    assert "现在几点" in text and "20:27" in text, "问题和它的回答要一起交给摘要员"
    assert final["summarized"] == 11
    assert roles.agent_calls[0]["messages"][1:] == [final["messages"][11]], "压完后窗口只剩这一轮的问题"
