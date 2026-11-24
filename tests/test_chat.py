from fastapi.testclient import TestClient
from app.llm import get_llm
from app.main import app

class FakeLLM:
    async def chat(self, message: str) -> str:
        return "假回答"

app.dependency_overrides[get_llm] = lambda: FakeLLM()
client = TestClient(app)

def test_chat_ok():
    r = client.post("/chat", json={"message": "你好"})
    assert r.status_code == 200 and r.json()["answer"] == "假回答"

def test_chat_empty_message():
    assert client.post("/chat", json={"message": ""}).status_code == 422

def test_chat_wrong_field():
    assert client.post("/chat", json={"msg": "你好"}).status_code == 422