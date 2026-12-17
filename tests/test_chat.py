"""/chat 接口：假 Agent / 假 LLM + 内存存档员 + 临时 SQLite，不调用真实 LLM，不开 Docker。

D5 遗留 D：/chat 换成图版 + 存档员，会话编号（conversation_id）就是存档槽位（thread_id）。
    uv run pytest tests/test_chat.py -x
"""

import asyncio

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from app.agent_core import AgentRun
from app.checkpoint import SERDE
from app.db import get_session
from app.memory import MemoryStore
from app.llm import get_memory, get_agent, get_checkpointer, get_client
from app.main import app
from app.models import Conversation, Message, ToolCall
from tests.db_helpers import all_rows, count, make_test_db
from tests.test_agent_core import FakeClient, note, reply


class FakeAgent:
    """假 Agent：记下每次被调用时拿到的 (问题, thread_id)，返回一轮最简单的问答。D6-5：user_id 另记在 users 里。"""

    def __init__(self, fail: bool = False):
        self.calls: list[tuple[str, str]] = []
        self.users: list[str] = []
        self.fail = fail

    async def __call__(self, question: str, thread_id: str, user_id: str = "default") -> AgentRun:
        self.calls.append((question, thread_id))
        self.users.append(user_id)
        if self.fail:
            raise RuntimeError("LLM 超时了（模拟）")
        return AgentRun(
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
def fake_agent(db):
    agent = FakeAgent()
    app.dependency_overrides[get_agent] = lambda: agent
    return agent


@pytest.fixture
def client(fake_agent):
    # 不写 with TestClient(app)：这样不会触发 lifespan，测试不会去连真的 Postgres
    return TestClient(app)


# ─────────────── 第 1 关：接口的基本行为（D4 就有的） ───────────────


def test_chat_ok(client):
    r = client.post("/chat", json={"message": "你好"})
    assert r.status_code == 200
    assert r.json()["answer"] == "假回答：你好"
    assert isinstance(r.json()["conversation_id"], int)


def test_chat_empty_message(client):
    assert client.post("/chat", json={"message": ""}).status_code == 422


def test_chat_wrong_field(client):
    assert client.post("/chat", json={"msg": "你好"}).status_code == 422


# ─────────────── 第 2 关：会话编号就是 thread_id ───────────────


def test_new_conversation_uses_its_id_as_thread_id(client, fake_agent):
    cid = client.post("/chat", json={"message": "第一句"}).json()["conversation_id"]
    assert fake_agent.calls == [("第一句", str(cid))], \
        "新对话：跑 Agent 之前就要有会话编号，并且把它（转成字符串）当 thread_id 交给 Agent"


def test_continue_conversation_same_thread(client, fake_agent):
    cid = client.post("/chat", json={"message": "第一句"}).json()["conversation_id"]
    r = client.post("/chat", json={"message": "第二句", "conversation_id": cid})
    assert r.status_code == 200 and r.json()["conversation_id"] == cid
    assert [t for _, t in fake_agent.calls] == [str(cid), str(cid)], "同一个会话，两轮用的是同一个存档槽位"


def test_different_conversations_different_threads(client, fake_agent):
    a = client.post("/chat", json={"message": "A"}).json()["conversation_id"]
    b = client.post("/chat", json={"message": "B"}).json()["conversation_id"]
    assert a != b and fake_agent.calls[0][1] != fake_agent.calls[1][1]


def test_unknown_conversation_404_without_running_agent(client, fake_agent):
    assert client.post("/chat", json={"message": "你好", "conversation_id": 999}).status_code == 404
    assert fake_agent.calls == [], "会话不存在就直接 404，不要白跑一遍 Agent"


def test_saved_once_per_turn(client, db):
    cid = client.post("/chat", json={"message": "第一句"}).json()["conversation_id"]
    client.post("/chat", json={"message": "第二句", "conversation_id": cid})
    msgs = asyncio.run(all_rows(db, Message))
    assert [(m.role, m.content) for m in msgs] == [
        ("user", "第一句"), ("assistant", "假回答：第一句"),
        ("user", "第二句"), ("assistant", "假回答：第二句"),
    ]
    assert asyncio.run(count(db, Conversation)) == 1


# ─────────────── 第 3 关：Agent 出错时，账本里不留空壳 ───────────────


def test_agent_error_leaves_no_empty_conversation(db):
    app.dependency_overrides[get_agent] = lambda: FakeAgent(fail=True)
    with pytest.raises(RuntimeError):
        TestClient(app).post("/chat", json={"message": "你好"})
    assert asyncio.run(count(db, Conversation)) == 0, \
        "Agent 出错，这一轮什么都不该留下。造会话时是不是提前 commit 了？"


# ─────────────── 第 4 关：端到端（真的图 + 假 LLM + 内存存档员） ───────────────


def test_end_to_end_two_turns_with_memory(db):
    """不换 Agent，只换它的零件：LLM 换成假的，存档员换成内存版。整条链路都是真代码。"""

    def script(n, kw):
        if n == 1:
            return reply(tool_calls=[note("call_1", "calculator", '{"expression": "23*47"}')])
        if n == 2:
            return reply(content="小明你好，23*47=1081")
        return reply(content="你叫小明，刚才的结果是 1081")

    fake_llm, saver = FakeClient(script), InMemorySaver(serde=SERDE)
    app.dependency_overrides[get_client] = lambda: fake_llm
    app.dependency_overrides[get_checkpointer] = lambda: saver
    c = TestClient(app)

    cid = c.post("/chat", json={"message": "我叫小明，帮我算 23*47"}).json()["conversation_id"]
    r = c.post("/chat", json={"message": "我叫什么？刚才算的结果是多少？", "conversation_id": cid})
    assert r.json()["answer"] == "你叫小明，刚才的结果是 1081"

    third_call = fake_llm.calls[2]["messages"]
    assert [m["role"] for m in third_call] == ["system", "user", "assistant", "tool", "assistant", "user"], \
        "第二轮只发了一句新问题，LLM 却能看到第一轮的全部内容 —— 这就是存档员的读档"

    msgs, n_calls = asyncio.run(all_rows(db, Message)), asyncio.run(count(db, ToolCall))
    assert [m.role for m in msgs] == ["user", "assistant", "tool", "assistant", "user", "assistant"], \
        "账本里每条消息只出现一次（任务 C 的成果）"
    assert n_calls == 1


# ─────────────── D6-5：user_id 从请求体传到 Agent ───────────────


def test_user_id_reaches_agent(client, fake_agent):
    client.post("/chat", json={"message": "你好", "user_id": "u-9"})
    client.post("/chat", json={"message": "你好"})
    assert fake_agent.users == ["u-9", "default"], "请求体里的 user_id 要原样交给 Agent；不传就是 default"
