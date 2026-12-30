"""D12：研究任务在后间怎么跑，账本怎么记。

    干洗店            这里
    取件小票          ResearchTask 的 id（同时也是图的 thread_id，见 config_for）
    账本              research_tasks 表，给用户看：现在什么情况
    衣服洗到哪一步    checkpoint，给程序看：图停在哪个工位、托盘上有什么

你来写一处：run_task。其余是脚手架。
测试：uv run pytest tests/test_research_tasks_run.py -x
"""

import asyncio
from collections.abc import Coroutine
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models import ResearchTask
from app.research_confirm import config_for
from app.research_graph import initial_research_state


# ═══════════════════════ 脚手架：改账本 ═══════════════════════


async def update_task(
    sm: async_sessionmaker[AsyncSession], task_id: str, **values
) -> None:
    """（Claude 写）改账本上的一行。例：await update_task(sm, "abc", status="done", report="...")

    自己开窗口、自己结账，和 MemoryStore.add 一样。不能借用接口的 session：
    接口返回 202 之后，那个 session 就关了，而后台任务这时才刚开始干活。
    """
    async with sm() as s:
        task = await s.get(ResearchTask, task_id)
        for name, value in values.items():
            setattr(task, name, value)
        await s.commit()


# ═══════════════════════ 脚手架：看计划 ═══════════════════════


async def read_plan(graph, task_id: str) -> list[str]:
    """（Claude 写）图停在 confirm 时，把计划从存档里读出来。和 D11 的 resume_command 读法一样。

    账本上没有计划这一列：计划本来就在 checkpoint 里，不用再抄一份。
    """
    snapshot = await graph.aget_state(config_for(task_id))
    return snapshot.interrupts[0].value["sub_questions"]


# ═══════════════════════ 脚手架：交给后间 ═══════════════════════

BACKGROUND: set[asyncio.Task] = set()  # 后间正在做的活


def start_background(job: Coroutine) -> None:
    """（Claude 写）就是 asyncio.create_task，多做一件事：把任务放进 BACKGROUND 存着，做完再拿掉。

    为什么要存：asyncio 自己不会牢牢抓住任务，没有别的地方记着它，做到一半可能被 Python 当垃圾清掉
    （官方文档专门提醒过）。演示里的 tasks.add(job) 也是这个作用。
    """
    task = asyncio.create_task(job)
    BACKGROUND.add(task)
    task.add_done_callback(BACKGROUND.discard)


# ═══════════════════════ 你来写：后台任务 ═══════════════════════


async def run_task(
    app, graph_input: Any, task_id: str, sm: async_sessionmaker[AsyncSession]
) -> None:
    """TODO（D12 第 3 步，你来写）：跑一段图，然后把结果记到账本上。

    app          编译好的图（need_confirm=True）
    graph_input  交给 ainvoke 的东西。提交时是开单 initial_research_state(问题)，确认时是 Command(resume=答复)。
                 这里不用管是哪一种，原样交给 ainvoke 就行，所以提交和确认能共用这一个函数
    task_id      小票编号。config 用 config_for(task_id) 造

    图跑完这一段，有三种结局，各记一笔账（用 update_task）：
      停在 confirm 等用户   → status="waiting_confirm"
      报告写好了            → status="done"，report 存报告
      抛了异常              → status="failed"，error 存 "异常类名: 异常信息"，例如 "RuntimeError: 数据库断了"

    没有返回值，也不能往外抛异常：接口早就返回 202 走了，没有人在等它，抛出去也没人接。

    提示：
      - 怎么看出图是停下了还是跑完了？D11 的 start_command 里判断过
      - 异常类名怎么取，D9 的 researcher_node 里写过；异常信息是 str(e)
      - try 里只放可能出错的那一步（跑图），记账放外面
      - 开头不用写 status="running"：小票刚开好就是 running；用户确认时，由接口改回 running
    """
    try:
        result = await app.ainvoke(graph_input, config_for(task_id))
    except Exception as e:
        await update_task(
            sm, task_id, status="failed", error=type(e).__name__ + ": " + str(e)
        )
        return

    if "__interrupt__" in result:
        await update_task(sm, task_id, status="waiting_confirm")
    else:
        await update_task(sm, task_id, status="done", report=result["report"])


# ═══════════════════════ D12 第 9 步：崩溃后续跑 ═══════════════════════


async def stop_background() -> None:
    """（Claude 写）正常关服务（Ctrl+C）时调用：让后间的活立刻停下。小票会留在 running，下次启动接着跑。

    为什么不会被记成 failed：取消任务抛的是 CancelledError，它不属于 Exception，run_task 的 except 接不住，正合适。
    不主动停的话：存档员先断开连接，图报"连接已关闭"，反而会被记成 failed，下次就不会续跑了。
    """
    jobs = list(BACKGROUND)
    for job in jobs:
        job.cancel()
    await asyncio.gather(*jobs, return_exceptions=True)


async def resume_unfinished(app, sm: async_sessionmaker[AsyncSession]) -> None:
    """TODO（D12 第 9 步，你来写）：服务启动时调用一次，把上次断掉的任务接着跑。

      ① 从账本里找出所有 status 是 running 的小票
      ② 对每一张，看它有没有存档，决定交给图什么：
           有存档   → None（从存档接着做）
           没有存档 → 开单 initial_research_state(原问题)，从头开始
      ③ 交给后间：和 submit_research 一样，start_background(run_task(图, 交什么, 编号, sm))

    提示：
      - 这里不是接口函数，没有 session，要用 sm 自己开窗口（和 update_task 一样）
      - 找一张用 scalar，找很多张用 scalars，再 .all() 变成列表：
            tasks = (await s.scalars(select(哪本账).where(条件))).all()
      - 有没有存档：snapshot = await app.aget_state(config_for(编号))，snapshot.values 是空的就是没有存档
        （D11 的 start_command 用过）

    只适合开一个服务：开两个的话，第二个启动时会把第一个正在跑的也当成断掉的。
    """
    async with sm() as s:
        tasks = (
            await s.scalars(
                select(ResearchTask).where(ResearchTask.status == "running")
            )
        ).all()

    for task in tasks:
        snapshot = await app.aget_state(config_for(task.id))
        if snapshot.values:
            graph_input = None
        else:
            graph_input = initial_research_state(task.question)
        start_background(run_task(app, graph_input, task.id, sm))
