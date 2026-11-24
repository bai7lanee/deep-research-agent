"""RAG 工具：查 TiDB 文档知识库。

知识库本身在另一个项目 tidb-doc-assistant 里，以 HTTP 服务的形式运行（"外卖窗口"）：
    conda activate tidb-rag
    uvicorn tidb_rag.server:app --port 8001
这里的工具只负责"打电话点单"：POST /search，拿回原文片段和出处，整理成文字交给 LLM。
"""

import httpx
from pydantic import BaseModel, Field

from app.config import get_settings
from app.tools.registry import tool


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


def make_client() -> httpx.AsyncClient:
    """（已写好）造一部"电话"，拨号前缀是检索服务的地址。测试时会被换成假电话。"""
    return httpx.AsyncClient(base_url=get_settings().rag_base_url)


@tool(SearchTidbDocsArgs)
async def search_tidb_docs(args: SearchTidbDocsArgs) -> str:
    """请求 TiDB 文档检索服务，把原文片段整理成带编号和出处的文字。

    这里不自己 try/except：出错了让异常抛出去，由 run_tool 接住并变成 "错误：……" 交回给 LLM。
    """
    async with make_client() as client:
        resp = await client.post("/search", json={"query": args.query})
        resp.raise_for_status()
    chunks = resp.json()["chunks"]
    if not chunks:
        return f"没有检索到与「{args.query}」相关的内容。可以换个关键词再查一次；仍然没有的话，如实告诉用户知识库里没有相关资料。"
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(f"[{i}] 来源：{chunk['source']}\n{chunk['content']}")
    return '\n\n'.join(parts)