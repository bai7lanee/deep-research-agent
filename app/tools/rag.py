"""RAG 工具：查 TiDB 文档知识库。

知识库本身在另一个项目 tidb-doc-assistant 里，以 HTTP 服务的形式运行（"外卖窗口"）：
    （在 tidb-doc-assistant 项目根目录执行）
    uv run uvicorn tidb_rag.server:app --port 8001
这里的工具只负责"打电话点单"。D11 起通过 MCP 点单（call_tool），拿回来的就是带编号和出处的文字，不用再整理。

容错（第 5 步）：超时写在 fetch_docs 里，重试由 fetch_docs 上的 @http_retry 负责，
降级写在 search_tidb_docs 里：知识库实在不可用时，改去 TiDB 官网做网页搜索。
"""

import asyncio

from fastmcp import Client
from pydantic import BaseModel, Field

from app.config import get_settings
from app.tools import web
from app.tools.registry import tool
from app.tools.resilience import RAG_TIMEOUT, ServiceUnavailable, http_retry


class SearchTidbDocsArgs(BaseModel):
    """检索 TiDB 官方中文文档知识库（含各版本发版说明）。
    适合：TiDB 的概念、功能用法、配置参数、SQL 语法、限制、报错排查、版本差异等问题，
    例如"AUTO_RANDOM 有哪些使用限制""TiFlash 怎么部署"。
    不适合：其他数据库（MySQL、PostgreSQL 等）的专属问题、新闻和实时信息、与数据库无关的问题，这些请改用 web_search。
    返回：最相关的若干条原文片段，每条带编号和出处（文档路径），不是现成的答案；
    回答时请依据这些片段，并用 [编号] 标注引用。没检索到时如实告诉用户，不要编造。"""

    query: str = Field(
        description="检索词。用中文写，保留 TiDB 的专有名词和关键词（如 AUTO_RANDOM、TiFlash、tidb_mem_quota_query）；"
        "一次只查一个点，复杂问题请拆开多次调用"
    )


def make_client() -> Client:
    """造一个 MCP 客户端，地址是检索服务的 /mcp/。测试时会被换成假服务。"""
    return Client(f"{get_settings().rag_base_url}/mcp/")


async def ask_service(client: Client, query: str) -> str:
    """下单：请检索服务执行它的 search_tidb_docs 工具，取出结果里的文字。"""
    result = await client.call_tool(name="search_tidb_docs", arguments={"query": query})
    return result.content[0].text


@http_retry
async def fetch_docs(query: str) -> str:
    """（Claude 写）打一次电话：连上 → 下单 → 挂断，全程最多 RAG_TIMEOUT 秒。失败了要不要重拨，由 @http_retry 决定。

    出什么错都包成 ServiceUnavailable，原因见 resilience.py。
    """
    try:
        async with asyncio.timeout(RAG_TIMEOUT), make_client() as client:
            return await ask_service(client, query)
    except Exception as e:
        raise ServiceUnavailable(f"{type(e).__name__}: {e}") from e


@tool(SearchTidbDocsArgs)
async def search_tidb_docs(args: SearchTidbDocsArgs) -> str:
    """查 TiDB 文档知识库；知识库重试后仍然不可用时，降级为在 TiDB 官网上做网页搜索。"""
    try:
        return await fetch_docs(args.query)  # 检索服务已经整理好了，原样交给 LLM
    except Exception as e:
        parts = await web.search_official_site(args.query)
        return (
            f"（降级）知识库暂时不可用 {e}，以下内容来自 TiDB 官网网页搜索:\n\n" + parts
        )
