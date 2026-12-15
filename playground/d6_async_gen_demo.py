"""D6 知识环节：异步生成器（async def + yield）和 async for。

场景：LLM 一次写了 2 张纸条（和你 D5 tools_node 里循环的纸条长得一样）。
      run_tool 是假的：不联网，只用 asyncio.sleep 假装工具在跑。

运行：uv run python playground/d6_async_gen_demo.py
先别运行！先猜：版本 A 和版本 B，"收到" 那几行分别在第几秒打印出来？
"""

import asyncio
import time

PAPERS = [
    {"id": "call_1", "function": {"name": "calculator",       "arguments": '{"expression": "23*47"}'}},
    {"id": "call_2", "function": {"name": "search_tidb_docs", "arguments": '{"query": "TiDB 事务"}'}},
]
SECONDS = {"calculator": 0.5, "search_tidb_docs": 2}        # 计算器很快，RAG 查文档很慢
RESULTS = {"calculator": "1081", "search_tidb_docs": "TiDB 默认乐观事务……"}


async def run_tool(name: str, arguments: str) -> str:
    """假的 run_tool：等一会儿，返回结果。（真的 run_tool 也是 async def，你在 tools_node 里 await 过它）"""
    await asyncio.sleep(SECONDS[name])
    return RESULTS[name]


# ─────────── 版本 A：return —— 和你 D5 的 tools_node 一样，全部跑完才交 ───────────

async def run_all(papers):
    results = []
    for call in papers:
        name = call["function"]["name"]
        result = await run_tool(name, call["function"]["arguments"])
        results.append((name, result))
    return results                              # 交【一次】，交的是整个列表


# ─────────── 版本 B：yield —— 跑完一张就交一张 ───────────

async def run_each(papers):
    for call in papers:
        name = call["function"]["name"]
        result = await run_tool(name, call["function"]["arguments"])
        yield (name, result)                    # 交【一张】，然后在这里暂停，等对方来要下一张


async def main():
    print("—— 版本 A：await 接 ——")
    t0 = time.perf_counter()
    results = await run_all(PAPERS)             # 交一个结果 → 用 await 接
    for name, result in results:
        print(f"{time.perf_counter() - t0:.1f}s  收到 {name}: {result}")

    print("—— 版本 B：async for 接 ——")
    t0 = time.perf_counter()
    async for name, result in run_each(PAPERS): # 交一串结果 → 用 async for 接
        print(f"{time.perf_counter() - t0:.1f}s  收到 {name}: {result}")


asyncio.run(main())
