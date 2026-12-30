"""D12 第 9 步：崩溃后续跑。假图 / 假 LLM + 临时 SQLite，不花钱，不用开 Docker。

    uv run pytest tests/test_research_resume.py -x
"""

import asyncio
from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.checkpoint import SERDE
from app.models import ResearchTask
from app.research_confirm import config_for
from app.research_graph import build_research_graph, initial_research_state
from app.research_tasks import BACKGROUND, resume_unfinished, run_task, start_background, stop_background
from tests.db_helpers import make_test_db
from tests.test_agent_core import FakeClient
from tests.test_research_graph import Q, SUBS, is_planner_call, is_researcher_call, is_writer_call, research_script, which_sub


class FakeGraph:
    """假图：saved 里的编号有存档，其余没有。记下每次 ainvoke 收到什么。"""

    def __init__(self, saved=()):
        self.saved = {config_for(i)["configurable"]["thread_id"] for i in saved}
        self.calls = {}

    async def aget_state(self, config):
        has = config["configurable"]["thread_id"] in self.saved
        return SimpleNamespace(values={"question": "存档里的问题"} if has else {}, interrupts=())

    async def ainvoke(self, graph_input, config):
        self.calls[config["configurable"]["thread_id"]] = graph_input
        return {"report": "写好的报告"}


async def add_task(sm, task_id, status="running", question=Q):
    async with sm() as s:
        s.add(ResearchTask(id=task_id, question=question, status=status))
        await s.commit()


async def read(sm, task_id) -> ResearchTask:
    async with sm() as s:
        return await s.get(ResearchTask, task_id)


async def finish_background():
    await asyncio.gather(*BACKGROUND, return_exceptions=True)


def test_only_running_tasks(tmp_path):
    sm = make_test_db(tmp_path / "t.db")

    async def go():
        for status in ("running", "waiting_confirm", "done", "failed"):
            await add_task(sm, status, status)  # 编号直接用状态的名字，方便看
        await add_task(sm, "running-2")
        graph = FakeGraph(saved=["running", "waiting_confirm", "done", "failed", "running-2"])
        await resume_unfinished(graph, sm)
        await finish_background()
        return graph, [(await read(sm, i)).status for i in ("running", "running-2", "waiting_confirm", "done", "failed")]

    graph, statuses = asyncio.run(go())
    assert set(graph.calls) == {"research-running", "research-running-2"}, "只续跑 running 的，而且一张都不能漏"
    assert statuses == ["done", "done", "waiting_confirm", "done", "failed"]


def test_input_depends_on_checkpoint(tmp_path):
    sm = make_test_db(tmp_path / "t.db")

    async def go():
        await add_task(sm, "has", question="问题一")
        await add_task(sm, "none", question="问题二")
        graph = FakeGraph(saved=["has"])
        await resume_unfinished(graph, sm)
        await finish_background()
        return graph.calls

    calls = asyncio.run(go())
    assert calls["research-has"] is None, "有存档：交 None，从存档接着做"
    assert calls["research-none"] == initial_research_state("问题二"), "没有存档：用账本上的原问题重新开单"


def test_does_not_wait_for_background(tmp_path):
    """服务启动时调用它。要是等所有任务跑完才返回，服务会几十秒打不开。"""
    sm = make_test_db(tmp_path / "t.db")

    async def go():
        await add_task(sm, "slow")
        graph = FakeGraph()
        gate = asyncio.Event()

        async def slow_ainvoke(graph_input, config):
            await gate.wait()
            return {"report": "写好的报告"}

        graph.ainvoke = slow_ainvoke
        try:
            await asyncio.wait_for(resume_unfinished(graph, sm), timeout=2)
        except TimeoutError:
            pytest.fail("resume_unfinished 一直没返回：是不是在等后间做完？")
        gate.set()
        await finish_background()
        return (await read(sm, "slow")).status

    assert asyncio.run(go()) == "done"


# ─────────────── 真的图 ───────────────


def new_graph(saver):
    """每次重新造一张图：模拟"服务重启"。只有存档员是同一个。"""
    fake = FakeClient(research_script)
    return build_research_graph(fake, "fake", need_confirm=True, checkpointer=saver), fake


def test_power_cut_in_the_middle(tmp_path):
    """三个记者，前两个交稿了，第三个查到一半，服务停了。重启后只补第三个，不重新拆题。"""
    sm, saver = make_test_db(tmp_path / "t.db"), InMemorySaver(serde=SERDE)
    subs = list(SUBS)

    async def go():
        await add_task(sm, "t1")
        app1, fake1 = new_graph(saver)
        await run_task(app1, initial_research_state(Q), "t1", sm)  # 跑到 confirm
        answer = fake1.chat.completions.create

        async def third_one_hangs(**kw):
            if is_researcher_call(kw) and which_sub(kw) == subs[2]:
                await asyncio.sleep(60)
            return await answer(**kw)

        fake1.chat.completions.create = third_one_hangs
        start_background(run_task(app1, Command(resume=subs), "t1", sm))
        await asyncio.sleep(0.5)  # 让前两个记者交稿
        await stop_background()
        middle = (await read(sm, "t1")).status

        app2, fake2 = new_graph(saver)
        async with sm() as s:  # 刚才手动跑到 confirm 时记成了 waiting_confirm；确认接口会改回 running，这里直接改
            (await s.get(ResearchTask, "t1")).status = "running"
            await s.commit()
        await resume_unfinished(app2, sm)
        await finish_background()
        return middle, await read(sm, "t1"), fake2

    middle, row, fake2 = asyncio.run(go())
    assert middle != "failed", "停服务不是任务出错，不能记成 failed"
    assert row.status == "done" and row.report.startswith("写好的报告")
    assert not any(is_planner_call(kw) for kw in fake2.calls), "不该重新拆题"
    assert {which_sub(kw) for kw in fake2.calls if is_researcher_call(kw)} == {subs[2]}, "交过稿的记者不该重查"
    assert sum(is_writer_call(kw) for kw in fake2.calls) == 1


def test_finished_but_not_recorded(tmp_path):
    """报告写完了，还没来得及记 done 就停了：补记一笔就行，不再花钱。"""
    sm, saver = make_test_db(tmp_path / "t.db"), InMemorySaver(serde=SERDE)

    async def go():
        await add_task(sm, "t1")
        app1, _ = new_graph(saver)
        await app1.ainvoke(initial_research_state(Q), config_for("t1"))
        await app1.ainvoke(Command(resume=list(SUBS)), config_for("t1"))  # 直接跑图，绕过记账
        app2, fake2 = new_graph(saver)
        await resume_unfinished(app2, sm)
        await finish_background()
        return await read(sm, "t1"), fake2

    row, fake2 = asyncio.run(go())
    assert row.status == "done" and row.report.startswith("写好的报告")
    assert fake2.calls == [], "报告已经在存档里，一次 LLM 都不该问"


# ─────────────── 接进服务的启动和关闭（main.py 的 lifespan） ───────────────


def test_restart_service(tmp_path, monkeypatch):
    """开门 → 接着跑 → 跑到一半关门（小票留在 running）→ 再开门 → 跑完。"""
    from contextlib import asynccontextmanager

    from app import main

    sm, saver = make_test_db(tmp_path / "t.db"), InMemorySaver(serde=SERDE)

    @asynccontextmanager
    async def fake_open_checkpointer(url):
        yield saver

    monkeypatch.setattr(main, "check_event_loop", lambda: None)
    monkeypatch.setattr(main, "open_checkpointer", fake_open_checkpointer)
    monkeypatch.setattr(main, "get_sessionmaker", lambda: sm)
    monkeypatch.setattr(main, "get_client", lambda: None)

    class StuckGraph(FakeGraph):
        async def ainvoke(self, graph_input, config):
            await asyncio.sleep(60)

    async def go():
        await add_task(sm, "t1")
        monkeypatch.setattr(main, "get_research_graph", lambda client, cp: StuckGraph())
        async with main.lifespan(main.app):
            await asyncio.sleep(0.1)
        after_close = (await read(sm, "t1")).status
        monkeypatch.setattr(main, "get_research_graph", lambda client, cp: FakeGraph())
        async with main.lifespan(main.app):
            await finish_background()
        return after_close, (await read(sm, "t1")).status

    assert asyncio.run(go()) == ("running", "done")
