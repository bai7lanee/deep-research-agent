"""D6-1：流式输出。假 LLM + 内存存档员 + 临时 SQLite，不花钱、不开 Docker。

    uv run pytest tests/test_stream.py -x
"""

import asyncio
import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from app.agent_core import FALLBACK_NOTE, AgentRun, ToolLog
from app.checkpoint import SERDE, run_graph_turn
from app.db import get_session
from app.memory import MemoryStore
from app.llm import get_memory, get_checkpointer, get_client, get_stream_agent
from app.main import app
from app.models import Conversation, Message, ToolCall
from app.stream import PREVIEW_CHARS, run_graph_turn_stream, to_event
from tests.db_helpers import all_rows, count, make_test_db
from tests.test_agent_core import FakeClient, note, reply


def paper(id, name, arguments):
    """托盘上的一张纸条（assistant_to_dict 造出来的样子）。"""
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


def log(id, name, result, status="ok", ms=12):
    return ToolLog(llm_call_id=id, tool_name=name, arguments="{}", result=result, status=status, duration_ms=ms)


# ─────────────── 第 1 关：改单 → 事件（只测你写的 to_event） ───────────────


def test_llm_with_notes():
    update = {
        "messages": [{
            "role": "assistant", "content": None,
            "tool_calls": [paper("call_1", "calculator", '{"expression": "23*47"}'),
                           paper("call_2", "get_current_time", "{}")],
            "reasoning_content": "想了很久" * 500,
        }],
        "steps": 1,
    }
    assert to_event("llm", update) == {
        "node": "llm",
        "content": None,
        "tool_calls": [
            {"name": "calculator", "arguments": '{"expression": "23*47"}'},
            {"name": "get_current_time", "arguments": "{}"},
        ],
    }, "只挑前端要的三个键；纸条只要名字和参数；reasoning_content、steps 都不要"


def test_llm_answer_without_notes():
    update = {"messages": [{"role": "assistant", "content": "23×47 = 1081"}], "steps": 2}
    assert to_event("llm", update) == {"node": "llm", "content": "23×47 = 1081", "tool_calls": []}, \
        "没有纸条时，这条消息里根本没有 tool_calls 这个键 —— 用什么取不会报错？取不到时要给 []"


def test_tools_results_in_message_order_and_truncated():
    long = "文档片段" * 200
    update = {
        "messages": [
            {"role": "tool", "tool_call_id": "call_b", "content": "1081"},
            {"role": "tool", "tool_call_id": "call_a", "content": long},
        ],
        # 故意让 tool_logs 的顺序和消息不一样：结果要按 tool 消息的顺序
        "tool_logs": {"call_a": log("call_a", "search_tidb_docs", long, "degraded", 900),
                      "call_b": log("call_b", "calculator", "1081")},
    }
    e = to_event("tools", update)
    assert e["node"] == "tools"
    assert [r["name"] for r in e["results"]] == ["calculator", "search_tidb_docs"], "顺序跟着 tool 消息走"
    assert e["results"][0] == {"name": "calculator", "status": "ok", "duration_ms": 12, "result": "1081"}
    assert e["results"][1]["status"] == "degraded" and e["results"][1]["duration_ms"] == 900
    assert e["results"][1]["result"] == long[:PREVIEW_CHARS], "长结果只推前 PREVIEW_CHARS 个字"


def test_fallback():
    update = {"messages": [{"role": "assistant", "content": "只能答到这里" + FALLBACK_NOTE}]}
    assert to_event("fallback", update) == {"node": "fallback", "content": "只能答到这里" + FALLBACK_NOTE}


def test_events_are_plain_json():
    """问 4：ToolLog 不是 JSON 认识的类型。事件里只要混进一个 ToolLog，这里就会报 TypeError。"""
    update = {"messages": [{"role": "tool", "tool_call_id": "c", "content": "1"}], "tool_logs": {"c": log("c", "calculator", "1")}}
    json.dumps(to_event("tools", update), ensure_ascii=False)


# ─────────────── 第 2 关：边跑边吐（run_graph_turn_stream） ───────────────


def calc_then_answer(n, kw):
    """每轮：先算一次 23*47，拿到结果再回答。"""
    if not kw.get("tools"):
        return reply(content="兜底总结")
    if kw["messages"][-1]["role"] == "tool":
        return reply(content=f"第 {n} 次回答：1081")
    return reply(tool_calls=[note(f"call_{n}", "calculator", '{"expression": "23*47"}')])


def collect(client, question, thread_id="s1", max_steps=8, saver=None):
    saver = saver or InMemorySaver(serde=SERDE)

    async def go():
        return [item async for item in run_graph_turn_stream(question, thread_id, client, "fake", max_steps, saver)]

    return asyncio.run(go())


def test_stream_steps_then_done():
    items = collect(FakeClient(calc_then_answer), "算 23*47")
    assert [k for k, _ in items] == ["step", "step", "step", "done"], "每个工位吐一条 step，最后一条 done"
    assert [e["node"] for k, e in items[:-1]] == ["llm", "tools", "llm"], "你答的问 2"
    assert items[1][1]["results"][0]["result"] == "1081", "step 里装的是 to_event 翻译好的事件"
    run = items[-1][1]
    assert isinstance(run, AgentRun)
    assert run.answer == "第 2 次回答：1081"
    assert [m["role"] for m in run.messages] == ["system", "user", "assistant", "tool", "assistant"]
    assert list(run.tool_logs) == ["call_1"]


def test_stream_fuse_goes_to_fallback():
    items = collect(FakeClient(calc_then_answer), "算 23*47", max_steps=1)
    assert [e["node"] for k, e in items if k == "step"] == ["llm", "tools", "fallback"], "你答的问 2：max_steps=1"
    assert items[-1][1].answer == "兜底总结" + FALLBACK_NOTE


def test_stream_second_turn_only_new_part():
    saver, fake = InMemorySaver(serde=SERDE), FakeClient(calc_then_answer)
    collect(fake, "第一问", saver=saver)
    run = collect(fake, "第二问", saver=saver)[-1][1]
    assert [m["role"] for m in run.messages] == ["user", "assistant", "tool", "assistant"], \
        "done 里的 AgentRun 只要这一轮新增的 —— before 要在 astream 之前读，final 要在流跑完之后读"
    assert list(run.tool_logs) == ["call_3"]


def test_stream_matches_non_stream():
    """对拍：同一个剧本，流式版吐出的 AgentRun 和 D5 的 run_graph_turn 一模一样。"""
    a = asyncio.run(run_graph_turn("算 23*47", "x", FakeClient(calc_then_answer), "fake", 8, InMemorySaver(serde=SERDE)))
    b = collect(FakeClient(calc_then_answer), "算 23*47")[-1][1]

    def without_ms(logs):  # 耗时每次都可能差 1 毫秒，不参与比较
        return {key: replace(log, duration_ms=0) for key, log in logs.items()}

    assert (a.answer, a.messages) == (b.answer, b.messages)
    assert without_ms(a.tool_logs) == without_ms(b.tool_logs)


# ─────────────── 第 3 关：/chat/stream 接口 ───────────────


def parse_sse(text: str) -> list[tuple[str, dict]]:
    """把 SSE 文字拆成 [(event, data), ...]。一条消息以空行结束。"""
    out = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((fields["event"], json.loads(fields["data"])))
    return out


class FakeStreamAgent:
    """假的流式 Agent：吐两条 step，再吐 done。记下每次拿到的 (问题, thread_id)。"""

    def __init__(self, fail: bool = False):
        self.calls: list[tuple[str, str]] = []
        self.users: list[str] = []
        self.fail = fail

    async def __call__(self, question: str, thread_id: str, user_id: str = "default"):
        self.calls.append((question, thread_id))
        self.users.append(user_id)
        yield "step", {"node": "llm", "content": None, "tool_calls": [{"name": "calculator", "arguments": "{}"}]}
        if self.fail:
            raise RuntimeError("LLM 超时了（模拟）")
        yield "step", {"node": "llm", "content": f"假回答：{question}", "tool_calls": []}
        yield "done", AgentRun(
            answer=f"假回答：{question}",
            messages=[{"role": "user", "content": question}, {"role": "assistant", "content": f"假回答：{question}"}],
        )


@pytest.fixture
def db(tmp_path):
    sm = make_test_db(tmp_path / "t.db")

    async def test_session():
        async with sm() as s:
            yield s

    app.dependency_overrides[get_session] = test_session
    app.dependency_overrides[get_memory] = lambda: MemoryStore(sm)  # D6-5：档案柜也用测试库，不连真的 PostgreSQL
    yield sm
    app.dependency_overrides.clear()


@pytest.fixture
def agent(db):
    a = FakeStreamAgent()
    app.dependency_overrides[get_stream_agent] = lambda: a
    return a


@pytest.fixture
def client(agent):
    return TestClient(app)   # 不写 with：不触发 lifespan，不连真的 Postgres


def test_stream_endpoint_events(client):
    r = client.post("/chat/stream", json={"message": "你好"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert [e for e, _ in events] == ["step", "step", "done"]
    done = events[-1][1]
    assert done["answer"] == "假回答：你好" and isinstance(done["conversation_id"], int)


def test_stream_uses_conversation_id_as_thread(client, agent):
    cid = parse_sse(client.post("/chat/stream", json={"message": "A"}).text)[-1][1]["conversation_id"]
    parse_sse(client.post("/chat/stream", json={"message": "B", "conversation_id": cid}).text)
    assert agent.calls == [("A", str(cid)), ("B", str(cid))]


def test_stream_saves_each_turn_once(client, db):
    cid = parse_sse(client.post("/chat/stream", json={"message": "一"}).text)[-1][1]["conversation_id"]
    client.post("/chat/stream", json={"message": "二", "conversation_id": cid})
    msgs = asyncio.run(all_rows(db, Message))
    assert [(m.role, m.content) for m in msgs] == [
        ("user", "一"), ("assistant", "假回答：一"), ("user", "二"), ("assistant", "假回答：二")]
    assert asyncio.run(count(db, Conversation)) == 1


def test_stream_unknown_conversation_is_real_404(client, agent):
    r = client.post("/chat/stream", json={"message": "你好", "conversation_id": 999})
    assert r.status_code == 404, "404 要在开始推流之前判断（get_conversation_id 依赖），流一开始状态码就是 200 了"
    assert agent.calls == []


def test_stream_error_event_and_no_empty_shell(db):
    app.dependency_overrides[get_stream_agent] = lambda: FakeStreamAgent(fail=True)
    events = parse_sse(TestClient(app).post("/chat/stream", json={"message": "你好"}).text)
    assert [e for e, _ in events] == ["step", "error"], "出错时最后推一条 error 事件"
    assert "超时" in events[-1][1]["message"]
    assert asyncio.run(count(db, Conversation)) == 0, "出错的这一轮没 commit，会话也不该留下"


def test_stream_end_to_end(db):
    """真的图 + 假 LLM + 内存存档员：两轮都走 /chat/stream，第二轮能读档。"""
    fake_llm, saver = FakeClient(calc_then_answer), InMemorySaver(serde=SERDE)
    app.dependency_overrides[get_client] = lambda: fake_llm
    app.dependency_overrides[get_checkpointer] = lambda: saver
    c = TestClient(app)

    e1 = parse_sse(c.post("/chat/stream", json={"message": "我叫小明，算 23*47"}).text)
    assert [d.get("node", e) for e, d in e1] == ["llm", "tools", "llm", "done"]
    cid = e1[-1][1]["conversation_id"]
    e2 = parse_sse(c.post("/chat/stream", json={"message": "再算一次", "conversation_id": cid}).text)
    assert e2[-1][1]["answer"] == "第 4 次回答：1081"
    assert [m["role"] for m in fake_llm.calls[2]["messages"]][:6] == ["system", "user", "assistant", "tool", "assistant", "user"]

    assert [m.role for m in asyncio.run(all_rows(db, Message))] == ["user", "assistant", "tool", "assistant"] * 2
    assert asyncio.run(count(db, ToolCall)) == 2


# ─────────────── D6-5：user_id 从请求体传到流式 Agent ───────────────


def test_stream_user_id_reaches_agent(client, agent):
    client.post("/chat/stream", json={"message": "A", "user_id": "u-7"})
    assert agent.users == ["u-7"]
