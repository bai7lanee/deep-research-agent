"""D12 第 3 步：后台任务 run_task。假图 / 假 LLM + 临时 SQLite，不花钱，不用开 Docker。

    uv run pytest tests/test_research_tasks_run.py -x
"""

import asyncio

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.checkpoint import SERDE
from app.models import ResearchTask
from app.research_confirm import config_for
from app.research_graph import build_research_graph, initial_research_state
from app.research_tasks import run_task, update_task
from tests.db_helpers import make_test_db
from tests.test_agent_core import FakeClient
from tests.test_research_graph import Q, research_script


class FakeGraph:
    """假的图：ainvoke 要么返回事先准备好的结果，要么抛出事先准备好的异常。"""

    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = []

    async def ainvoke(self, graph_input, config):
        self.calls.append((graph_input, config))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


async def new_task(sm) -> str:
    async with sm() as s:
        task = ResearchTask(question=Q)
        s.add(task)
        await s.commit()
        return task.id


async def read(sm, task_id) -> ResearchTask:
    async with sm() as s:
        return await s.get(ResearchTask, task_id)


def run_once(tmp_path, outcome):
    """开一张小票，用假图跑一次 run_task。返回（账本上的这一行，假图，run_task 的返回值）。"""
    sm = make_test_db(tmp_path / "t.db")
    graph = FakeGraph(outcome)

    async def go():
        task_id = await new_task(sm)
        returned = await run_task(graph, "交给图的东西", task_id, sm)
        return await read(sm, task_id), returned

    row, returned = asyncio.run(go())
    return row, graph, returned


def test_done(tmp_path):
    row, _, returned = run_once(tmp_path, {"report": "写好的报告"})
    assert row.status == "done"
    assert row.report == "写好的报告"
    assert row.error is None
    assert returned is None, "run_task 没有返回值：没有人在等它"


def test_waiting_confirm(tmp_path):
    # 停在 confirm 时，托盘上的 report 是开单时放的空字符串，不是没有这一格
    row, _, _ = run_once(tmp_path, {"report": "", "__interrupt__": ["停下了"]})
    assert row.status == "waiting_confirm", "返回值里有 __interrupt__，说明图停下来等用户了"
    assert row.report is None, "报告还没写，不要往账本里记"


def test_failed(tmp_path):
    row, _, _ = run_once(tmp_path, RuntimeError("数据库断了"))
    assert row.status == "failed"
    assert row.error == "RuntimeError: 数据库断了"
    assert row.report is None


def test_passes_input_and_thread_id(tmp_path):
    row, graph, _ = run_once(tmp_path, {"report": "写好的报告"})
    assert len(graph.calls) == 1, "只跑一次图：每跑一次都要花钱"
    [(graph_input, config)] = graph.calls
    assert graph_input == "交给图的东西", "原样交给 ainvoke"
    assert config == config_for(row.id), "config 要用 config_for(task_id)，否则确认时找不到存档"


def test_real_graph_submit_then_confirm(tmp_path):
    """真的图（假 LLM）：提交 → 停下 → 确认 → 写完。两段用的是同一个 run_task。"""
    sm = make_test_db(tmp_path / "t.db")
    app = build_research_graph(
        FakeClient(research_script), "fake", need_confirm=True, checkpointer=InMemorySaver(serde=SERDE)
    )

    async def go():
        task_id = await new_task(sm)
        await run_task(app, initial_research_state(Q), task_id, sm)
        first = await read(sm, task_id)
        await update_task(sm, task_id, status="running")  # 以后由"确认计划"的接口来做
        await run_task(app, Command(resume=["子问题乙"]), task_id, sm)
        return first, await read(sm, task_id)

    first, final = asyncio.run(go())
    assert first.status == "waiting_confirm" and first.report is None
    assert final.status == "done" and final.report.startswith("写好的报告")
