"""D3 第 2 步：run_tool 改成 async 后，同步工具和异步工具要能共存，而且都不能卡住服务员。"""

import asyncio
import time

from pydantic import BaseModel

from app.agent_core import run_tool
from app.tools import tool


class WaitArgs(BaseModel):
    """测试用：假装等一会儿网络。"""

    seconds: float


ARGS = '{"seconds": 0.3}'


def timed(coro_factory) -> float:
    """跑一段 async 代码，返回用了几秒。"""
    t = time.perf_counter()
    asyncio.run(coro_factory())
    return time.perf_counter() - t


def test_async_tool_is_awaited(clean_tools):
    @tool(WaitArgs)
    async def async_wait(args: WaitArgs) -> str:
        await asyncio.sleep(args.seconds)
        return "异步工具完成"

    # 如果 run_tool 忘了 await，拿到的会是一张"订单"（协程对象），不是字符串
    assert asyncio.run(run_tool("async_wait", ARGS)) == "异步工具完成"


def test_async_tool_error_goes_back_to_llm(clean_tools):
    @tool(WaitArgs)
    async def async_broken(args: WaitArgs) -> str:
        await asyncio.sleep(0)
        raise ConnectionError("网络断了")

    result = asyncio.run(run_tool("async_broken", ARGS))
    assert result.startswith("错误") and "网络断了" in result


def test_two_async_tools_wait_together(clean_tools):
    @tool(WaitArgs)
    async def async_wait(args: WaitArgs) -> str:
        await asyncio.sleep(args.seconds)
        return "ok"

    async def two_at_once():
        await asyncio.gather(run_tool("async_wait", ARGS), run_tool("async_wait", ARGS))

    # 两个各等 0.3 秒，一起等应该约 0.3 秒，而不是 0.6 秒
    assert timed(two_at_once) < 0.5


def test_slow_sync_tool_does_not_block(clean_tools):
    @tool(WaitArgs)
    def sync_wait(args: WaitArgs) -> str:
        time.sleep(args.seconds)  # 同步的死等，比如同步的数据库客户端
        return "ok"

    async def two_at_once():
        await asyncio.gather(run_tool("sync_wait", ARGS), run_tool("sync_wait", ARGS))

    # 交给 to_thread（后厨帮工）的话两个能一起等，约 0.3 秒；
    # 直接在服务员身上调用的话会卡住，变成 0.6 秒
    assert timed(two_at_once) < 0.5
