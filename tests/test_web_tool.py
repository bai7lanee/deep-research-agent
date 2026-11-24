"""D3 第 4 步：网页搜索工具。用 MockTransport 当"假 Tavily"，不花额度、不联网。"""

import asyncio
import json

import httpx
import pytest

from app.agent_core import run_tool, tool_schema
from app.tools import TOOLS, web

RESULTS = [
    {"title": "PostgreSQL: CREATE INDEX", "url": "https://www.postgresql.org/docs/current/sql-createindex.html",
     "content": "CREATE INDEX constructs an index on the specified column(s).", "score": 0.9},
    {"title": "索引入门", "url": "https://example.com/index", "content": "索引可以加快查询。", "score": 0.7},
]


@pytest.fixture
def fake_tavily(monkeypatch):
    state = {"status": 200, "results": RESULTS, "requests": []}

    def handler(request: httpx.Request) -> httpx.Response:
        state["requests"].append(request)
        return httpx.Response(state["status"], json={"query": "x", "results": state["results"]})

    monkeypatch.setattr(
        web, "make_client",
        lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://tavily.test",
            headers={"Authorization": "Bearer tvly-test"},
        ),
    )
    return state


def call(query: str = "PostgreSQL 创建索引") -> str:
    return asyncio.run(run_tool("web_search", json.dumps({"query": query}, ensure_ascii=False)))


def test_registered_and_points_tidb_questions_elsewhere():
    assert "web_search" in TOOLS
    desc = tool_schema(TOOLS["web_search"])["function"]["description"]
    assert "search_tidb_docs" in desc, "要告诉 LLM：TiDB 的问题优先用文档库"
    rag_desc = tool_schema(TOOLS["search_tidb_docs"])["function"]["description"]
    assert "web_search" in rag_desc, "反过来，文档库也要告诉 LLM：其他问题改用 web_search"


def test_sends_query_with_key_and_formats_results(fake_tavily):
    result = call("PostgreSQL 创建索引")

    req = fake_tavily["requests"][0]
    assert req.method == "POST" and req.url.path == "/search"
    assert req.headers["Authorization"] == "Bearer tvly-test"
    body = json.loads(req.content)
    assert body["query"] == "PostgreSQL 创建索引" and body["max_results"] == web.MAX_RESULTS

    assert "[1] PostgreSQL: CREATE INDEX" in result and "[2]" in result
    assert "https://www.postgresql.org/docs/current/sql-createindex.html" in result, "网址就是出处，不能丢"


def test_no_results_is_honest(fake_tavily):
    fake_tavily["results"] = []
    assert call().startswith("没有搜到")


@pytest.mark.parametrize("status", [401, 429, 432, 500])
def test_http_errors_go_back_to_llm(fake_tavily, status):
    fake_tavily["status"] = status
    assert call().startswith("错误")


def test_real_client_carries_key(monkeypatch):
    """不打电话，只检查 make_client 造出来的电话有没有带上 key。"""

    class FakeSettings:
        tavily_api_key = "tvly-abc"

    monkeypatch.setattr(web, "get_settings", lambda: FakeSettings())
    client = web.make_client()
    assert client.headers["Authorization"] == "Bearer tvly-abc"
    assert str(client.base_url).startswith("https://api.tavily.com")
    asyncio.run(client.aclose())
