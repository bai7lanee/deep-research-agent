"""网页搜索工具：调用 Tavily 搜索 API（https://docs.tavily.com）。

结构和 rag.py 一模一样：@tool 登记 + httpx.AsyncClient 打电话 + 整理成带编号的文字。
不同点只有两个：
  1. 对方是外部服务，要带 API key（放在请求头 Authorization: Bearer ... 里）
  2. 返回的 JSON 格式不同：{"results": [{"title", "url", "content", "score"}, ...]}
"""

import httpx
from pydantic import BaseModel, Field

from app.config import get_settings
from app.tools.registry import tool
from app.tools.resilience import WEB_TIMEOUT, http_retry

TAVILY_BASE_URL = "https://api.tavily.com"
MAX_RESULTS = 5  # 每次最多要几条结果。条数越多，塞给 LLM 的字越多（token 越贵）
TIDB_OFFICIAL_SITE = "docs.pingcap.com"  # 降级时只在 TiDB 官网里搜


class WebSearchArgs(BaseModel):
    """在互联网上搜索公开信息。
    适合：TiDB 文档库覆盖不到的问题，例如其他数据库和技术（MySQL、PostgreSQL 等）、技术对比、行业动态、新闻和近期发生的事。
    不适合：TiDB 本身的概念、用法、配置问题，这些请优先用 search_tidb_docs（官方文档更权威）。
    返回：若干条网页结果，每条带编号、标题、网址和摘要，不是现成的答案；
    回答时请依据摘要，并用 [编号] 标注引用。没搜到时如实告诉用户，不要编造。"""

    query: str = Field(
        description="搜索词。写成简短的关键词组合，一次只搜一个点；搜英文技术资料时可以直接用英文"
    )


def make_client() -> httpx.AsyncClient:
    """造一部打给 Tavily 的电话：拨号前缀是 Tavily 的地址，每次通话都自动带上 API key；timeout 是最多等多久。
    测试时会被换成假电话。"""
    return httpx.AsyncClient(
        base_url=TAVILY_BASE_URL,
        headers={"Authorization": f"Bearer {get_settings().tavily_api_key}"},
        timeout=WEB_TIMEOUT,
    )


@http_retry
async def fetch_results(
    query: str, include_domains: list[str] | None = None
) -> list[dict]:
    """打一次电话，拿回网页结果。include_domains：只在这些网站里搜（降级时用）。

    Tavily 的常见错误码：401 key 不对、429 请求太频繁、432 免费额度用完、500 对方出错。
    哪些值得重拨，由 @http_retry 里的 is_retryable 决定。
    """
    body: dict = {"query": query, "max_results": MAX_RESULTS}
    if include_domains:
        body["include_domains"] = include_domains
    async with make_client() as client:
        resp = await client.post("/search", json=body)
        resp.raise_for_status()  # 4xx / 5xx → 抛出 HTTPStatusError，后面的代码不再执行，此时被http_retry判断是否要重试
    return resp.json().get("results", [])


def format_results(results: list[dict], query: str) -> str:
    """把网页结果整理成带编号、标题、网址和摘要的文字。"""
    if not results:
        return f"没有搜到与「{query}」相关的网页。可以换个关键词再搜一次；仍然没有的话，如实告诉用户。"
    parts = [
        f"[{i}] {r['title']}\n网址：{r['url']}\n{r['content']}"
        for i, r in enumerate(results, 1)
    ]
    return "\n\n".join(parts)


@tool(WebSearchArgs)
async def web_search(args: WebSearchArgs) -> str:
    """调用 Tavily 搜索全网。出错了不自己 try/except：重试由 fetch_results 负责，最终失败交给 run_tool。"""
    return format_results(await fetch_results(args.query), args.query)


async def search_official_site(query: str) -> str:
    """降级专用（普通函数，没有 @tool，LLM 看不到它）：只在 TiDB 官网里搜。给 search_tidb_docs 当备胎。"""
    return format_results(
        await fetch_results(query, include_domains=[TIDB_OFFICIAL_SITE]), query
    )
