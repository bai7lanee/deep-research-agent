"""RAG 工具。D11 起通过 MCP 调用检索服务：用内存里的假 MCP 服务，不需要真的启动 RAG 项目。

    uv run pytest tests/test_rag_tool.py -x
"""

import asyncio
import json

import pytest
from fastmcp import Client, FastMCP

from app.agent_core import run_tool, tool_schema
from app.tools import TOOLS, rag, web

TEXT = "[1] 来源：auto-random.md\n该属性必须指定在主键列上。\n\n[2] 来源：auto-random.md#使用场景\n用于避免写热点。"


@pytest.fixture
def fake_service(monkeypatch):
    """把 make_client 换成连向假服务的客户端。返回一个 dict，测试里可以改它来决定假服务怎么回答。"""
    state = {"text": TEXT, "queries": []}
    server = FastMCP("假的检索服务")

    @server.tool
    def search_tidb_docs(query: str) -> str:
        state["queries"].append(query)
        return state["text"]

    async def no_web(query):
        raise AssertionError("检索服务是好的，不应该降级到网页搜索")

    monkeypatch.setattr(rag, "make_client", lambda: Client(server))
    monkeypatch.setattr(web, "search_official_site", no_web)
    return state


def call(query: str = "AUTO_RANDOM 有哪些限制") -> str:
    return asyncio.run(run_tool("search_tidb_docs", json.dumps({"query": query}, ensure_ascii=False)))


def test_registered_with_real_description():
    assert "search_tidb_docs" in TOOLS
    desc = tool_schema(TOOLS["search_tidb_docs"])["function"]["description"]
    assert "TiDB" in desc and "TODO" not in desc, "description 要写清楚，并删掉 TODO"
    params = tool_schema(TOOLS["search_tidb_docs"])["function"]["parameters"]
    assert "TODO" not in params["properties"]["query"]["description"]


def test_ask_service_calls_tool(fake_service):
    """TODO ①"""

    async def go():
        async with rag.make_client() as client:
            return await rag.ask_service(client, "AUTO_RANDOM 有哪些限制")

    assert asyncio.run(go()) == TEXT, "要返回结果里的文字（str），不是整个结果对象"
    assert fake_service["queries"] == ["AUTO_RANDOM 有哪些限制"]


def test_tool_returns_service_text_as_is(fake_service):
    """TODO ②"""
    assert call() == TEXT, "检索服务已经整理好了，原样交给 LLM"


def test_no_results_is_honest_not_error(fake_service):
    fake_service["text"] = "没有检索到与「x」相关的内容。"
    assert call().startswith("没有检索到"), "空结果不是错误，要如实告诉 LLM"


# 连不上、超时这类故障：重试和降级的测试在 tests/test_resilience.py
