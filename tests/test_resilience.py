"""D3 第 5、6 步：容错三件套 + 模拟故障。

用"剧本"控制假服务每一次怎么回应（成功 / 报错 / 超时 / 连不上），检查：
  - 该重试的重试了、不该重试的没有白白重试
  - 重试也失败时，RAG 工具会降级到 TiDB 官网搜索
  - 降级也失败时，错误交回给 LLM，Agent 不会崩，并如实告诉用户
"""

import asyncio
import json

import httpx
import pytest
from fastmcp import Client, FastMCP

from app.agent_core import run_agent, run_tool
from app.tools import rag, web
from app.tools.resilience import MAX_ATTEMPTS, WEB_TIMEOUT, ServiceUnavailable, is_retryable
from tests.test_agent_core import FakeClient, note, reply

DOC_TEXT = "[1] 来源：auto-random.md\n该属性必须指定在主键列上。"
OFFICIAL = [{"title": "AUTO_RANDOM | PingCAP 文档中心",
             "url": "https://docs.pingcap.com/zh/tidb/stable/auto-random", "content": "AUTO_RANDOM 用于……"}]


def status_error(code: int) -> httpx.HTTPStatusError:
    req = httpx.Request("POST", "http://test/search")
    return httpx.HTTPStatusError(f"HTTP {code}", request=req, response=httpx.Response(code, request=req))


def scripted(monkeypatch, module, base_url: str) -> dict:
    """把 module.make_client 换成按剧本回应的假服务。
    剧本是一个列表，每次请求用掉一项；只剩最后一项时一直重复它。
    每一项是 (状态码, JSON) 或者一个要抛出的异常。"""
    state = {"script": [(200, {})], "requests": []}

    def handler(request: httpx.Request) -> httpx.Response:
        state["requests"].append(request)
        item = state["script"].pop(0) if len(state["script"]) > 1 else state["script"][0]
        if isinstance(item, Exception):
            raise item
        status, body = item
        return httpx.Response(status, json=body)

    monkeypatch.setattr(
        module, "make_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=base_url),
    )
    return state


@pytest.fixture
def rag_svc(monkeypatch):
    """D11：假的 MCP 检索服务。剧本每一项是要返回的文字，或者一个要抛出的异常（= 这次没打通）。"""
    state = {"script": [DOC_TEXT], "requests": []}
    server = FastMCP("假的检索服务")

    @server.tool
    def search_tidb_docs(query: str) -> str:
        return state["now"]

    def make_client():
        state["requests"].append("一次")
        item = state["script"].pop(0) if len(state["script"]) > 1 else state["script"][0]
        if isinstance(item, Exception):
            raise item
        state["now"] = item
        return Client(server)

    monkeypatch.setattr(rag, "make_client", make_client)
    return state


@pytest.fixture
def tavily(monkeypatch):
    return scripted(monkeypatch, web, "https://tavily.test")


def call(name: str, query: str = "AUTO_RANDOM 有哪些限制") -> str:
    return asyncio.run(run_tool(name, json.dumps({"query": query}, ensure_ascii=False)))


# ─────────────── 重试：哪些错误值得重试 ───────────────


@pytest.mark.parametrize(
    "exc, expected",
    [
        (httpx.ReadTimeout("等太久了"), True),
        (httpx.ConnectTimeout("拨号超时"), True),
        (httpx.ConnectError("连不上"), True),
        (status_error(429), True),
        (status_error(500), True),
        (status_error(503), True),
        (status_error(400), False),
        (status_error(401), False),
        (status_error(422), False),
        (status_error(432), False),
        (ServiceUnavailable("检索服务没启动"), True),
        (ValueError("我们自己的 bug"), False),
        (KeyError("chunks"), False),
    ],
)
def test_is_retryable(exc, expected):
    assert is_retryable(exc) is expected


# ─────────────── 超时 ───────────────


def test_web_client_has_timeout(monkeypatch):
    class FakeSettings:
        tavily_api_key = "tvly-test"

    monkeypatch.setattr(web, "get_settings", lambda: FakeSettings())
    client = web.make_client()
    assert client.timeout.read == WEB_TIMEOUT, "每部电话都要有超时，不能无限等"
    asyncio.run(client.aclose())


def test_rag_call_has_timeout(monkeypatch, tavily):
    """真的起一个"接了电话但永远不说话"的服务：每次最多等 RAG_TIMEOUT 秒，然后降级。"""
    calls = []

    async def silent(reader, writer):
        calls.append(1)
        await asyncio.sleep(60)

    async def go():
        server = await asyncio.start_server(silent, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(rag, "make_client", lambda: Client(f"http://127.0.0.1:{port}/mcp/"))
        monkeypatch.setattr(rag, "RAG_TIMEOUT", 0.3)
        tavily["script"] = [(200, {"results": OFFICIAL})]
        return await asyncio.wait_for(run_tool("search_tidb_docs", '{"query": "x"}'), 10)

    result = asyncio.run(go())
    assert len(calls) == MAX_ATTEMPTS and result.startswith("（降级）")


# ─────────────── RAG：重试 → 降级 → 交回给 LLM ───────────────


def test_rag_retries_then_succeeds(rag_svc, tavily):
    rag_svc["script"] = [RuntimeError("Client failed to connect"), TimeoutError(), DOC_TEXT]
    result = call("search_tidb_docs")
    assert len(rag_svc["requests"]) == 3, "连不上和超时都是临时故障，应该重拨"
    assert result.startswith("[1] 来源：auto-random.md")
    assert tavily["requests"] == [], "重试成功了，就不需要降级"


def test_rag_down_degrades_to_official_site(rag_svc, tavily):
    rag_svc["script"] = [RuntimeError("连不上检索服务")]
    tavily["script"] = [(200, {"results": OFFICIAL})]
    result = call("search_tidb_docs")

    assert len(rag_svc["requests"]) == MAX_ATTEMPTS, "连不上是临时故障，要拨满 MAX_ATTEMPTS 次"
    body = json.loads(tavily["requests"][0].content)
    assert body["include_domains"] == [web.TIDB_OFFICIAL_SITE], "降级时只在 TiDB 官网里搜"
    assert result.startswith("（降级）"), "要让 LLM 知道这是降级结果"
    assert "连不上检索服务" in result, "说明里要带上失败原因"
    assert "https://docs.pingcap.com/zh/tidb/stable/auto-random" in result


def test_rag_and_fallback_both_down_goes_back_to_llm(rag_svc, tavily):
    rag_svc["script"] = [RuntimeError("连不上检索服务")]
    tavily["script"] = [(500, {})]
    result = call("search_tidb_docs")
    assert len(tavily["requests"]) == MAX_ATTEMPTS, "备胎也会按规则重试"
    assert result.startswith("错误"), "降级也失败，就交回给 LLM"


# ─────────────── 网页搜索：重试 → 交回给 LLM（没有备胎） ───────────────


def test_web_429_retries_then_succeeds(tavily):
    tavily["script"] = [(429, {}), (200, {"results": OFFICIAL})]
    result = call("web_search", "PostgreSQL 创建索引")
    assert len(tavily["requests"]) == 2
    assert result.startswith("[1]")


def test_web_quota_exceeded_no_retry(tavily):
    tavily["script"] = [(432, {})]
    result = call("web_search", "PostgreSQL 创建索引")
    assert len(tavily["requests"]) == 1, "额度用完了，重拨多少次都没用"
    assert result.startswith("错误")


def test_web_empty_results_is_honest(tavily):
    tavily["script"] = [(200, {"results": []})]
    assert call("web_search", "一个搜不到的词").startswith("没有搜到")


# ─────────────── 整个 Agent：故障时不崩，如实告诉用户 ───────────────


def test_agent_survives_all_services_down(rag_svc, tavily):
    rag_svc["script"] = [RuntimeError("连不上检索服务")]
    tavily["script"] = [httpx.ReadTimeout("Tavily 超时")]

    def script(n, kwargs):
        if n == 1:
            return reply(tool_calls=[note("call_1", "search_tidb_docs", '{"query": "AUTO_RANDOM"}')])
        tool_msg = kwargs["messages"][-1]
        assert tool_msg["role"] == "tool" and tool_msg["content"].startswith("错误"), "LLM 要能看到出错了"
        return reply(content="抱歉，知识库和网页搜索暂时都不可用，我没法查到可靠资料。")

    fake = FakeClient(script)
    answer = asyncio.run(run_agent("AUTO_RANDOM 有哪些限制？", fake, model="fake"))
    assert answer.startswith("抱歉"), "Agent 不崩，而且如实告诉用户"
