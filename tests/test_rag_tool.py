"""D3 第 3 步：RAG 工具。用 httpx 的 MockTransport 当"假检索服务"，不需要真的启动 RAG 项目。"""

import asyncio
import json

import httpx
import pytest

from app.agent_core import run_tool, tool_schema
from app.tools import TOOLS
from app.tools import rag

CHUNKS = [
    {"source": "auto-random.md", "content": "该属性必须指定在主键列上。"},
    {"source": "auto-random.md#使用场景", "content": "用于避免写热点。"},
]


@pytest.fixture
def fake_service(monkeypatch):
    """把 make_client 换成连向假服务的电话。返回一个 dict，测试里可以改它来决定假服务怎么回答。"""
    state = {"status": 200, "chunks": CHUNKS, "error": None, "requests": []}

    def handler(request: httpx.Request) -> httpx.Response:
        state["requests"].append(request)
        if state["error"]:
            raise state["error"]
        return httpx.Response(state["status"], json={"chunks": state["chunks"]})

    monkeypatch.setattr(
        rag, "make_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://rag.test"),
    )
    return state


def call(query: str = "AUTO_RANDOM 有哪些限制") -> str:
    return asyncio.run(run_tool("search_tidb_docs", json.dumps({"query": query}, ensure_ascii=False)))


def test_registered_with_real_description():
    assert "search_tidb_docs" in TOOLS
    desc = tool_schema(TOOLS["search_tidb_docs"])["function"]["description"]
    assert "TiDB" in desc and "TODO" not in desc, "description 要写清楚，并删掉 TODO"
    params = tool_schema(TOOLS["search_tidb_docs"])["function"]["parameters"]
    assert "TODO" not in params["properties"]["query"]["description"]


def test_sends_query_and_formats_chunks(fake_service):
    result = call("AUTO_RANDOM 有哪些限制")

    req = fake_service["requests"][0]
    assert req.method == "POST" and req.url.path == "/search"
    assert json.loads(req.content) == {"query": "AUTO_RANDOM 有哪些限制"}

    assert "[1]" in result and "[2]" in result, "每条要编号，LLM 写引用时要用"
    assert "auto-random.md#使用场景" in result, "出处不能丢"
    assert "该属性必须指定在主键列上。" in result


def test_no_results_is_honest_not_error(fake_service):
    fake_service["chunks"] = []
    result = call()
    assert result.startswith("没有检索到"), "空结果不是错误，要如实告诉 LLM"


def test_server_error_goes_back_to_llm(fake_service):
    fake_service["status"] = 500
    assert call().startswith("错误"), "状态码 500 要变成异常，交给 run_tool 变成 '错误：……'"


def test_service_down_goes_back_to_llm(fake_service):
    fake_service["error"] = httpx.ConnectError("连不上")  # 模拟检索服务没启动
    assert call().startswith("错误")
