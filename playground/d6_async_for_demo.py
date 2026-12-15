"""D6 知识环节（重讲）：async for 和异步生成器。每一段都能单独看输出。

运行：uv run python playground/d6_async_for_demo.py
"""

import asyncio


# ═══════════ 第 1 段：调用异步生成器函数，函数体一行都不跑 ═══════════

async def kitchen():
    print("    厨房：开工了")
    for dish in ["凉菜", "汤"]:
        await asyncio.sleep(0.1)                   # 等菜做好
        print(f"    厨房：{dish} 做好，端出去，然后停住")
        yield dish
        print(f"    厨房：被叫醒，接着干")
    print("    厨房：最后一个 yield 之后的代码，也会跑完")


async def part1():
    print("【第 1 段】")
    k = kitchen()                                  # 只是"叫来一个传菜员"，还没开工
    print("  顾客：叫来了传菜员，类型是", type(k).__name__)
    print("  顾客：注意上面没有打印'厨房：开工了'")


# ═══════════ 第 2 段：async for 一圈一圈，两边交替跑 ═══════════

async def part2():
    print("【第 2 段】")
    async for dish in kitchen():
        print(f"  顾客：收到 {dish}，吃完再要下一个")
    print("  顾客：循环结束（厨房说'没有了'）")


# ═══════════ 第 3 段：三层套娃（你的 run_graph_turn_stream 就在中间那层） ═══════════

async def middle():
    """中间层：上游用 async for 接，下游用 yield 交。"""
    print("    中间：开工了")
    async for dish in kitchen():
        print(f"    中间：接到 {dish}，贴上标签，交给下游")
        yield ("step", f"[{dish}]")
    print("    中间：上游循环结束了 —— 这里才是'全部做完'的时刻")
    yield ("done", "全部上齐")


async def part3():
    print("【第 3 段】")
    async for kind, item in middle():
        print(f"  顾客：收到 {kind} {item}")
    print("  顾客：循环结束")


# ═══════════ 第 4 段：四种常见写错，看看分别报什么错 ═══════════

async def part4():
    print("【第 4 段】")
    try:
        await kitchen()                            # 错 ①：拿 await 接一串
    except TypeError as e:
        print("  ① await 一个异步生成器 →", type(e).__name__, ":", e)

    try:
        for dish in kitchen():                     # 错 ②：拿普通 for 接异步生成器
            pass
    except TypeError as e:
        print("  ② 普通 for 接异步生成器 →", type(e).__name__, ":", e)

    try:
        compile("def f():\n    async for x in g():\n        pass\n", "<demo>", "exec")   # 错 ③
    except SyntaxError as e:
        print("  ③ 在普通 def 里写 async for →", type(e).__name__, ":", e.msg)

    try:
        compile("async def f():\n    yield 1\n    return 2\n", "<demo>", "exec")       # 错 ④
    except SyntaxError as e:
        print("  ④ 异步生成器里 return 一个值 →", type(e).__name__, ":", e.msg)


async def main():
    await part1()
    await part2()
    await part3()
    await part4()


asyncio.run(main())
