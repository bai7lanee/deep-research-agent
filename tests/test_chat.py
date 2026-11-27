"""/chat 接口：假 Agent + 临时 SQLite，不调用真实 LLM，不开 Docker。"""

import pytest
from fastapi.testclient import TestClient

from app.agent_core import AgentRun
from app.db import get_session
from app.llm import get_agent
from app.main import app
from tests.db_helpers import make_test_db


async def fake_agent(question: str) -> AgentRun:
    return AgentRun(
        answer=f"假回答：{question}",
        messages=[
            {"role": "system", "content": "s"},
            {"role": "user", "content": question},
            {"role": "assistant", "content": f"假回答：{question}"},
        ],
    )


@pytest.fixture
def client(tmp_path):
    sm = make_test_db(tmp_path / "t.db")

    async def test_session():
        async with sm() as s:
            yield s

    app.dependency_overrides[get_agent] = lambda: fake_agent
    app.dependency_overrides[get_session] = test_session
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_chat_ok(client):
    r = client.post("/chat", json={"message": "你好"})
    assert r.status_code == 200
    assert r.json()["answer"] == "假回答：你好"
    assert isinstance(r.json()["conversation_id"], int)


def test_chat_continue_conversation(client):
    cid = client.post("/chat", json={"message": "第一句"}).json()["conversation_id"]
    r = client.post("/chat", json={"message": "第二句", "conversation_id": cid})
    assert r.status_code == 200 and r.json()["conversation_id"] == cid


def test_chat_unknown_conversation(client):
    assert client.post("/chat", json={"message": "你好", "conversation_id": 999}).status_code == 404


def test_chat_empty_message(client):
    assert client.post("/chat", json={"message": ""}).status_code == 422


def test_chat_wrong_field(client):
    assert client.post("/chat", json={"msg": "你好"}).status_code == 422
