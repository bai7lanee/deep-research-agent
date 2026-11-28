"""D5 下半天：checkpointer 多轮对话。用 LangGraph 自带的内存存档员（InMemorySaver），不用开 Docker。
内存存档员和 Postgres 存档员的行为一样，只是存在内存里、程序一退出就没了。

    uv run pytest tests/test_checkpoint.py -x
"""

import asyncio

from langgraph.checkpoint.memory import InMemorySaver

from app.agent_core import FALLBACK_NOTE, SYSTEM_PROMPT
from app.checkpoint import SERDE, psycopg_url, run_graph_turn, turn_input
from tests.test_agent_core import FakeClient, note, reply


def chat(client, turns, thread_id="t1", max_steps=8, saver=None):
    """在同一个存档员上，按顺序跑好几轮。返回每一轮的 AgentRun。"""
    saver = saver or InMemorySaver(serde=SERDE)

    async def go():
        return [await run_graph_turn(q, tid, client, "fake", max_steps, saver)
                for q, tid in ((q, thread_id) if isinstance(q, str) else q for q in turns)]

    return asyncio.run(go())


def always_one_tool(n, kw):
    """每轮：先用一次工具，拿到结果后回答。靠"最后一条是不是 tool 消息"判断现在该干什么。"""
    if not kw.get("tools"):
        return reply(content="兜底总结")
    if kw["messages"][-1]["role"] == "tool":
        return reply(content=f"第 {n} 次回答")
    return reply(tool_calls=[note(f"call_{n}", "calculator", '{"expression": "1+1"}')])


# ─────────────── 第 1 关：开单（只测你写的 turn_input） ───────────────


def test_first_turn_input():
    d = turn_input("你好", is_new_thread=True)
    assert d["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "你好"},
    ]
    assert d["steps"] == 0
    assert d.get("tool_logs") == {}, "第一轮托盘是空的，tool_logs 这一格要先放一个空字典，不然 LLM 直接回答时这一格从来没被放过"


def test_later_turn_input():
    d = turn_input("第二问", is_new_thread=False)
    assert d["messages"] == [{"role": "user", "content": "第二问"}], \
        "已经有存档时，messages 只交这一轮的新问题（system 在第一轮已经存进去了，追加会变成两条）"
    assert d.get("steps") == 0, "steps 是本轮的计数，每轮都要清零；不传的话会接着上一轮的值往上数"


# ─────────────── 第 2 关：真的读档 ───────────────


def test_second_turn_remembers_first():
    fake = FakeClient(lambda n, kw: reply(content=f"回答{n}"))
    r1, r2 = chat(fake, ["我叫小明", "我叫什么？"])
    second_call = fake.calls[1]["messages"]
    assert [m["role"] for m in second_call] == ["system", "user", "assistant", "user"], \
        "第二轮问 LLM 时，应该带上第一轮的问答，而且只有一条 system"
    assert second_call[1]["content"] == "我叫小明"
    assert r2.answer == "回答2"


def test_direct_answer_on_first_turn_has_empty_tool_logs():
    (r1,) = chat(FakeClient(lambda n, kw: reply(content="你好")), ["你好"])
    assert r1.tool_logs == {}


def test_threads_are_separate():
    fake = FakeClient(lambda n, kw: reply(content=f"回答{n}"))
    saver = InMemorySaver(serde=SERDE)
    chat(fake, [("我叫小明", "A")], saver=saver)
    chat(fake, [("我叫什么？", "B")], saver=saver)
    assert [m["role"] for m in fake.calls[1]["messages"]] == ["system", "user"], \
        "不同的 thread_id 是不同的存档槽位，B 不应该看到 A 的对话"


# ─────────────── 第 3 关：保险丝每轮重新计数（问 3） ───────────────


def test_steps_reset_every_turn():
    """max_steps=2，每轮问 LLM 2 次（开纸条 + 回答），刚好不触发兜底。
    如果 steps 没有每轮清零，第 2 轮一开始就是 2，用一次工具就会被误判为"步数用完"。"""
    runs = chat(FakeClient(always_one_tool), ["第一问", "第二问", "第三问"], max_steps=2)
    for i, r in enumerate(runs, 1):
        assert not r.answer.endswith(FALLBACK_NOTE), f"第 {i} 轮不应该走兜底"


def test_tool_logs_with_toollog_survive_reload():
    """ToolLog 存进去再读出来，还是 ToolLog（序列化白名单 SERDE 起作用）。"""
    runs = chat(FakeClient(always_one_tool), ["第一问", "第二问"])
    log = runs[1].tool_logs["call_1"]       # 第一轮的日志，第二轮读档后还在（问 4 的坑之一）
    assert log.tool_name == "calculator" and log.result == "2"


# ─────────────── 脚手架 ───────────────


def test_psycopg_url():
    assert psycopg_url("postgresql+asyncpg://agent:agent@127.0.0.1:5432/agent") == \
        "postgresql://agent:agent@127.0.0.1:5432/agent"
