"""D5 下半天：checkpointer 多轮对话。用 LangGraph 自带的内存存档员（InMemorySaver），不用开 Docker。
内存存档员和 Postgres 存档员的行为一样，只是存在内存里、程序一退出就没了。

    uv run pytest tests/test_checkpoint.py -x
"""

import asyncio

from langgraph.checkpoint.memory import InMemorySaver

from app.agent_core import FALLBACK_NOTE, SYSTEM_PROMPT, ToolLog
from app.checkpoint import SERDE, psycopg_url, run_graph_turn, this_turn, turn_input
from app.graph_agent import build_graph
from app.models import Message, ToolCall
from app.persistence import save_run
from tests.db_helpers import all_rows, count, make_test_db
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
    """ToolLog 存进去再读出来，还是 ToolLog（序列化白名单 SERDE 起作用）。
    直接去存档里读：第二轮跑完后，第一轮的日志还在托盘上（合并的格子清不掉）。"""
    fake, saver = FakeClient(always_one_tool), InMemorySaver(serde=SERDE)
    chat(fake, ["第一问", "第二问"], saver=saver)
    app = build_graph(fake, "fake", 8, checkpointer=saver)
    snapshot = asyncio.run(app.aget_state({"configurable": {"thread_id": "t1"}}))
    log = snapshot.values["tool_logs"]["call_1"]
    assert isinstance(log, ToolLog) and log.tool_name == "calculator" and log.result == "2"


# ─────────────── 第 4 关：只交出这一轮新增的部分（D5 遗留 C，测你写的 this_turn） ───────────────


def log(call_id, result="2") -> ToolLog:
    return ToolLog(call_id, "calculator", '{"expression": "1+1"}', result, "ok", 5)


def paper(call_id) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": "calculator", "arguments": '{"expression": "1+1"}'}}


# 第一轮跑完的托盘：问题 → 写纸条 → 工具结果 → 回答（就是 demo-1 第一轮的样子）
ROUND1 = {
    "messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "我叫小明，帮我算 1+1"},
        {"role": "assistant", "content": None, "tool_calls": [paper("call_a")]},
        {"role": "tool", "tool_call_id": "call_a", "content": "2"},
        {"role": "assistant", "content": "小明你好，1+1=2"},
    ],
    "tool_logs": {"call_a": log("call_a")},
    "steps": 2,
}


def test_this_turn_first_turn_keeps_everything():
    run = this_turn({}, ROUND1)
    assert run.answer == "小明你好，1+1=2"
    assert run.messages == ROUND1["messages"], "第一轮开跑前托盘是空的，跑完的全部都是这一轮新增的"
    assert set(run.tool_logs) == {"call_a"}


def test_this_turn_direct_answer():
    final = {**ROUND1, "messages": ROUND1["messages"] + [
        {"role": "user", "content": "我叫什么？"},
        {"role": "assistant", "content": "你叫小明"},
    ]}
    run = this_turn(ROUND1, final)
    assert run.answer == "你叫小明"
    assert [m["role"] for m in run.messages] == ["user", "assistant"], "只要第二轮新增的两条"
    assert run.tool_logs == {}, "第二轮没用工具，第一轮的 call_a 不是这一轮的"


def test_this_turn_with_tool():
    final = {
        "messages": ROUND1["messages"] + [
            {"role": "user", "content": "再算 2+2"},
            {"role": "assistant", "content": None, "tool_calls": [paper("call_b")]},
            {"role": "tool", "tool_call_id": "call_b", "content": "4"},
            {"role": "assistant", "content": "2+2=4"},
        ],
        "tool_logs": {"call_a": log("call_a"), "call_b": log("call_b", "4")},
        "steps": 2,
    }
    run = this_turn(ROUND1, final)
    assert [m["role"] for m in run.messages] == ["user", "assistant", "tool", "assistant"]
    assert set(run.tool_logs) == {"call_b"}, "tool_logs 里第一轮的 call_a 清不掉，但它不属于这一轮"
    assert run.tool_logs["call_b"].result == "4"


def test_this_turn_call_id_reused():
    """纸条编号是 LLM 给的，不保证每轮都不同。第二轮又出现了 call_a：
    合并（operator.or_）时新日志覆盖旧日志，所以 final 里 call_a 已经是第二轮的那条了，它属于这一轮。"""
    final = {
        "messages": ROUND1["messages"] + [
            {"role": "user", "content": "再算一次"},
            {"role": "assistant", "content": None, "tool_calls": [paper("call_a")]},
            {"role": "tool", "tool_call_id": "call_a", "content": "2（第二轮）"},
            {"role": "assistant", "content": "还是 2"},
        ],
        "tool_logs": {"call_a": log("call_a", "2（第二轮）")},
        "steps": 2,
    }
    run = this_turn(ROUND1, final)
    assert set(run.tool_logs) == {"call_a"}, \
        "这一轮的纸条里写着 call_a，它的日志就是这一轮的。用“before 里没有才算新”来判断，会把它漏掉"
    assert run.tool_logs["call_a"].result == "2（第二轮）"


def test_this_turn_does_not_touch_trays():
    before = {**ROUND1, "messages": list(ROUND1["messages"]), "tool_logs": dict(ROUND1["tool_logs"])}
    final = {**before, "messages": before["messages"] + [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    n_before, n_final = len(before["messages"]), len(final["messages"])
    this_turn(before, final)
    assert (len(before["messages"]), len(final["messages"])) == (n_before, n_final), "只读两个托盘，不要改它们"


def test_two_turns_saved_without_duplicates(tmp_path):
    """端到端：真的跑两轮图（带内存存档员），每轮都 save_run 进同一个会话，账本里不能有重复。"""
    runs = chat(FakeClient(always_one_tool), ["第一问", "第二问"])
    assert [m["role"] for m in runs[1].messages] == ["user", "assistant", "tool", "assistant"]

    sm = make_test_db(tmp_path / "t.db")

    async def go():
        async with sm() as s:
            cid = await save_run(s, runs[0])
        async with sm() as s:
            await save_run(s, runs[1], cid)
        return await all_rows(sm, Message), await count(sm, ToolCall)

    msgs, n_calls = asyncio.run(go())
    assert [m.role for m in msgs] == ["user", "assistant", "tool", "assistant"] * 2, \
        "每轮 4 条（system 不存），两轮一共 8 条；多出来的就是重复写入"
    assert [m.content for m in msgs if m.role == "user"] == ["第一问", "第二问"]
    assert n_calls == 2, "每轮用了一次工具，一共 2 条工具日志"


# ─────────────── 脚手架 ───────────────


def test_psycopg_url():
    assert psycopg_url("postgresql+asyncpg://agent:agent@127.0.0.1:5432/agent") == \
        "postgresql://agent:agent@127.0.0.1:5432/agent"
