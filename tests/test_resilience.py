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

from app.agent_core import run_agent, run_tool
from app.tools import rag, web
from app.tools.resilience import MAX_ATTEMPTS, RAG_TIMEOUT, WEB_TIMEOUT, is_retryable
from tests.test_agent_core import FakeClient, note, reply

CHUNKS = [{"source": "auto-random.md", "content": "该属性必须指定在主键列上。"}]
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
    return scripted(monkeypatch, rag, "http://rag.test")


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
        (ValueError("我们自己的 bug"), False),
        (KeyError("chunks"), False),
    ],
)
def test_is_retryable(exc, expected):
    assert is_retryable(exc) is expected


# ─────────────── 超时 ───────────────


def test_clients_have_timeouts(monkeypatch):
    class FakeSettings:
        rag_base_url = "http://rag.test"
        tavily_api_key = "tvly-test"

    monkeypatch.setattr(rag, "get_settings", lambda: FakeSettings())
    monkeypatch.setattr(web, "get_settings", lambda: FakeSettings())
    for make, expected in [(rag.make_client, RAG_TIMEOUT), (web.make_client, WEB_TIMEOUT)]:
        client = make()
        assert client.timeout.read == expected, "每部电话都要有超时，不能无限等"
        asyncio.run(client.aclose())


# ─────────────── RAG：重试 → 降级 → 交回给 LLM ───────────────


def test_rag_retries_then_succeeds(rag_svc, tavily):
    rag_svc["script"] = [(503, {}), httpx.ReadTimeout("慢"), (200, {"chunks": CHUNKS})]
    result = call("search_tidb_docs")
    assert len(rag_svc["requests"]) == 3, "503 和超时都是临时故障，应该重拨"
    assert result.startswith("[1] 来源：auto-random.md")
    assert tavily["requests"] == [], "重试成功了，就不需要降级"


def test_rag_down_degrades_to_official_site(rag_svc, tavily):
    rag_svc["script"] = [httpx.ConnectError("连不上检索服务")]
    tavily["script"] = [(200, {"results": OFFICIAL})]
    result = call("search_tidb_docs")

    assert len(rag_svc["requests"]) == MAX_ATTEMPTS, "连不上是临时故障，要拨满 MAX_ATTEMPTS 次"
    body = json.loads(tavily["requests"][0].content)
    assert body["include_domains"] == [web.TIDB_OFFICIAL_SITE], "降级时只在 TiDB 官网里搜"
    assert result.startswith("（降级）"), "要让 LLM 知道这是降级结果"
    assert "连不上检索服务" in result, "说明里要带上失败原因"
    assert "https://docs.pingcap.com/zh/tidb/stable/auto-random" in result


def test_rag_client_error_degrades_without_retry(rag_svc, tavily):
    rag_svc["script"] = [(422, {"detail": "bad"})]
    tavily["script"] = [(200, {"results": OFFICIAL})]
    result = call("search_tidb_docs")
    assert len(rag_svc["requests"]) == 1, "422 是请求本身有问题，重拨没用"
    assert result.startswith("（降级）")


def test_rag_and_fallback_both_down_goes_back_to_llm(rag_svc, tavily):
    rag_svc["script"] = [httpx.ConnectError("连不上检索服务")]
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
    rag_svc["script"] = [httpx.ConnectError("连不上检索服务")]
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
