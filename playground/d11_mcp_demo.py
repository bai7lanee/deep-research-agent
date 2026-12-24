"""D11 小例子：MCP 的服务端和客户端。不联网，不调 LLM，不花钱。

运行：uv run --with fastmcp python playground/d11_mcp_demo.py
"""

import asyncio

from fastmcp import Client, FastMCP

# ─────────── 服务端：提供工具的一方 ───────────

server = FastMCP("TiDB 文档")


@server.tool
def search_docs(query: str) -> str:
    """检索 TiDB 官方文档，返回原文片段。"""
    return f"[1] 来源：auto-random.md\n（和「{query}」有关的原文……）"


# ─────────── 客户端：使用工具的一方 ───────────


async def main():
    async with Client(server) as client:
        print("【第 1 步】问：你有哪些工具？")
        tools = await client.list_tools()
        for t in tools:
            print("  名字：", t.name)
            print("  说明：", t.description)
            print("  参数：", t.input_schema)

        print("【第 2 步】说：帮我用这个工具")
        result = await client.call_tool("search_docs", {"query": "AUTO_RANDOM"})
        print("  结果：", result.content[0].text)


asyncio.run(main())
