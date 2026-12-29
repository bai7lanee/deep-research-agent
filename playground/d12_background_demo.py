"""D12 概念 2：await（站在柜台等）和 create_task（交给后间，先走）差在哪。不花钱，用 sleep 假装在做研究。

    uv run python playground/d12_background_demo.py
"""

import asyncio
import time

begin = time.perf_counter()


def say(text: str) -> None:
    print(f"[{time.perf_counter() - begin:.1f}s] {text}")


async def fake_research(name: str) -> None:
    say(f"{name}：开始研究")
    await asyncio.sleep(3)
    say(f"{name}：报告写好了")


async def submit_and_wait() -> None:
    """写法一：站在柜台等。"""
    await fake_research("写法一")
    say("写法一：回复用户")


async def submit_and_leave() -> asyncio.Task:
    """写法二：交给后间，马上回复用户。"""
    task = asyncio.create_task(fake_research("写法二"))
    say("写法二：回复用户")
    return task


async def main() -> None:
    await submit_and_wait()
    print("-" * 30)
    task = await submit_and_leave()
    # 演示用：不等一下的话，main 一结束程序就退出，后间的活会被直接取消
    # （API 服务一直开着，不会这样）
    await task


asyncio.run(main())
