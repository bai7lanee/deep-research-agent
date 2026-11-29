"""D4：工具日志的记录（run_agent_detailed）和落库（save_run）。不调用真实 LLM，不开 Docker。"""

import asyncio

import pytest
from pydantic import BaseModel

from app.agent_core import FALLBACK_NOTE, AgentRun, ToolLog, classify_status, run_agent_detailed
from app.models import Conversation, Message, ToolCall
from app.persistence import save_run
from app.tools import tool
from tests.db_helpers import all_rows, count, make_test_db
from tests.test_agent_core import FakeClient, note, reply


# ─────────────── 第 1 段：classify_status ───────────────


@pytest.mark.parametrize(
    "result, expected",
    [
        ("1081", "ok"),
        ("错误：工具weather不存在", "error"),
        ("错误：执行工具时出错 - division by zero", "error"),
        ("（降级）知识库暂时不可用，以下内容来自 TiDB 官网网页搜索", "degraded"),
        ("没有检索到相关内容", "ok"),             # 空结果不是错误
        ("结果里提到了错误：xxx", "ok"),          # 只看开头，中间出现"错误"不算
    ],
)
def test_classify_status(result, expected):
    assert classify_status(result) == expected


# ─────────────── 第 2 段：run_agent_detailed 记录工具日志 ───────────────


def run_detailed(client, max_steps=8) -> AgentRun:
    return asyncio.run(run_agent_detailed("测试", client, model="fake", max_steps=max_steps))


def test_tool_logs_recorded():
    def script(n, kw):
        if n == 1:
            return reply(tool_calls=[
                note("c1", "calculator", '{"expression": "23*47"}'),
                note("c2", "calculator", '{"expression": "1/0"}'),
            ])
        return reply(content="算好了")

    run = run_detailed(FakeClient(script))
    assert run.answer == "算好了"
    assert set(run.tool_logs) == {"c1", "c2"}, "tool_logs 的 key 应该是纸条编号"

    c1, c2 = run.tool_logs["c1"], run.tool_logs["c2"]
    assert (c1.tool_name, c1.arguments, c1.result, c1.status) == ("calculator", '{"expression": "23*47"}', "1081", "ok")
    assert c2.status == "error" and c2.result.startswith("错误")
    for log in (c1, c2):
        assert isinstance(log.duration_ms, int) and log.duration_ms >= 0, "duration_ms 要是整数毫秒"

    assert [m["role"] for m in run.messages] == ["system", "user", "assistant", "tool", "tool", "assistant"]


def test_degraded_status(clean_tools):
    class QArgs(BaseModel):
        """测试用。"""
        q: str

    @tool(QArgs)
    def fake_rag(args: QArgs) -> str:
        return "（降级）知识库暂时不可用，以下内容来自官网"

    def script(n, kw):
        return reply(tool_calls=[note("c1", "fake_rag", '{"q": "x"}')]) if n == 1 else reply(content="好")

    assert run_detailed(FakeClient(script)).tool_logs["c1"].status == "degraded"


def test_slow_tool_duration(clean_tools):
    class WaitArgs(BaseModel):
        """测试用。"""

    @tool(WaitArgs)
    async def slow(args: WaitArgs) -> str:
        await asyncio.sleep(0.2)
        return "done"

    def script(n, kw):
        return reply(tool_calls=[note("c1", "slow", "{}")]) if n == 1 else reply(content="好")

    ms = run_detailed(FakeClient(script)).tool_logs["c1"].duration_ms
    assert 150 <= ms < 2000, f"等了 0.2 秒，应该记成 200 毫秒左右，实际是 {ms}。秒和毫秒换算对了吗？"


def test_fallback_answer_appended_to_messages():
    always_note = lambda n, kw: (
        reply(content="兜底回答") if "tools" not in kw
        else reply(tool_calls=[note(f"c{n}", "calculator", '{"expression": "1+1"}')])
    )
    run = run_detailed(FakeClient(always_note), max_steps=2)
    assert run.answer == "兜底回答" + FALLBACK_NOTE
    assert run.messages[-1] == {"role": "assistant", "content": run.answer}, "兜底回答也要追加进 messages，否则落库会丢"
    assert run.messages[-2]["role"] == "tool", "D5 遗留 A：兜底提示只发给 LLM，不留在 messages 里"
    assert set(run.tool_logs) == {"c1", "c2"}


# ─────────────── 第 3 段：save_run 落库 ───────────────


def sample_run(drop_log: str | None = None) -> AgentRun:
    """一轮典型对话：问题 → 两张纸条 → 两个工具结果 → 回答。"""
    messages = [
        {"role": "system", "content": "系统提示"},
        {"role": "user", "content": "TiDB 和 MySQL 有什么区别？"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "search_tidb_docs", "arguments": '{"query": "TiDB"}'}},
            {"id": "c2", "type": "function", "function": {"name": "web_search", "arguments": '{"query": "MySQL"}'}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "（降级）知识库暂时不可用……"},
        {"role": "tool", "tool_call_id": "c2", "content": "[1] MySQL 是……"},
        {"role": "assistant", "content": "区别如下……"},
    ]
    logs = {
        "c1": ToolLog("c1", "search_tidb_docs", '{"query": "TiDB"}', "（降级）知识库暂时不可用……", "degraded", 1200),
        "c2": ToolLog("c2", "web_search", '{"query": "MySQL"}', "[1] MySQL 是……", "ok", 800),
    }
    if drop_log:
        del logs[drop_log]
    return AgentRun(answer="区别如下……", messages=messages, tool_logs=logs)


async def save(sm, run, conversation_id=None) -> int:
    async with sm() as s:
        return await save_run(s, run, conversation_id)


def test_save_new_conversation(tmp_path):
    sm = make_test_db(tmp_path / "t.db")

    async def go():
        cid = await save(sm, sample_run())
        return cid, await all_rows(sm, Conversation), await all_rows(sm, Message), await all_rows(sm, ToolCall)

    cid, convs, msgs, calls = asyncio.run(go())

    assert [c.id for c in convs] == [cid], "应该新建恰好 1 个会话，并返回它的 id"
    assert [m.role for m in msgs] == ["user", "assistant", "tool", "tool", "assistant"], "system 不存，其余按顺序存"
    assert all(m.conversation_id == cid for m in msgs)
    assert msgs[1].content is None, "只写纸条的 assistant 消息，content 是空的"
    assert [m.tool_call_id for m in msgs] == [None, None, "c1", "c2", None]

    assert len(calls) == 2
    assert all(c.message_id == msgs[1].id for c in calls), "工具日志要挂在写纸条的那条 assistant 消息上"
    by_id = {c.llm_call_id: c for c in calls}
    assert (by_id["c1"].tool_name, by_id["c1"].status, by_id["c1"].duration_ms) == ("search_tidb_docs", "degraded", 1200)
    assert (by_id["c2"].arguments, by_id["c2"].result, by_id["c2"].status) == ('{"query": "MySQL"}', "[1] MySQL 是……", "ok")


def test_save_into_existing_conversation(tmp_path):
    sm = make_test_db(tmp_path / "t.db")

    async def go():
        cid1 = await save(sm, sample_run())
        cid2 = await save(sm, sample_run(), conversation_id=cid1)
        return cid1, cid2, await count(sm, Conversation), await count(sm, Message), await count(sm, ToolCall)

    cid1, cid2, n_conv, n_msg, n_call = asyncio.run(go())
    assert cid2 == cid1, "传了 conversation_id 就记到这个会话下，不要新建"
    assert (n_conv, n_msg, n_call) == (1, 10, 4)


def test_all_or_nothing(tmp_path):
    """事务：中途出错，这一轮什么都不能留下（包括已经 flush 过的会话和消息）。"""
    sm = make_test_db(tmp_path / "t.db")

    async def go():
        with pytest.raises(KeyError):
            await save(sm, sample_run(drop_log="c2"))   # 找不到 c2 的日志 → 中途抛 KeyError
        return await count(sm, Conversation), await count(sm, Message), await count(sm, ToolCall)

    assert asyncio.run(go()) == (0, 0, 0), "只能在最后 commit 一次；中途 commit 会留下半轮对话"


# ─────────────── D5 遗留 B：reasoning_content 落库 ───────────────


def test_save_reasoning_content(tmp_path):
    """DeepSeek 思考模式下，assistant 消息会带 reasoning_content（思考过程），要原样存进 messages 表。
    没有思考过程的消息（user、tool、普通 assistant），这一列是空的。"""
    sm = make_test_db(tmp_path / "t.db")
    run = sample_run()
    run.messages[2]["reasoning_content"] = "用户问区别，先查 TiDB 文档，再搜 MySQL"   # 写纸条那条
    run.messages[-1]["reasoning_content"] = "两边资料都齐了，整理成对比"             # 最终回答那条

    async def go():
        await save(sm, run)
        return await all_rows(sm, Message)

    msgs = asyncio.run(go())
    assert [m.reasoning_content for m in msgs] == [
        None,
        "用户问区别，先查 TiDB 文档，再搜 MySQL",
        None,
        None,
        "两边资料都齐了，整理成对比",
    ]
