import asyncio
import time


async def 做菜(菜名: str, 秒: int) -> str:
    print(f"  开始做 {菜名}")
    await asyncio.sleep(秒)          # 模拟"等网络"：等的时候把厨房让给别人
    print(f"  {菜名} 好了")
    return 菜名


async def 做菜_死等(菜名: str, 秒: int) -> str:
    print(f"  开始做 {菜名}")
    time.sleep(秒)                   # 同步的等：站在锅前一动不动，谁也别想用厨房
    print(f"  {菜名} 好了")
    return 菜名


async def main() -> None:
    print("实验 1：一道一道 await")
    t = time.perf_counter()
    await 做菜("番茄炒蛋", 2)
    await 做菜("米饭", 2)
    print(f"→ 用时 {time.perf_counter() - t:.1f} 秒\n")

    print("实验 2：用 gather 同时等")
    t = time.perf_counter()
    结果 = await asyncio.gather(做菜("番茄炒蛋", 2), 做菜("米饭", 2))
    print(f"→ 用时 {time.perf_counter() - t:.1f} 秒，拿到 {结果}\n")

    print("实验 3：gather 里用了 time.sleep")
    t = time.perf_counter()
    await asyncio.gather(做菜_死等("番茄炒蛋", 2), 做菜_死等("米饭", 2))
    print(f"→ 用时 {time.perf_counter() - t:.1f} 秒\n")

    print("实验 4：忘了写 await")
    x = 做菜("饺子", 1)
    print(f"→ 拿到的是：{x}")
    x.close()  # 收尾，避免警告刷屏


asyncio.run(main())
