"""D12 第 4 步起：/research 接口。假图 + 临时 SQLite，不花钱，不用开 Docker。

    uv run pytest tests/test_research_api.py -x

没有用 TestClient，而是用 httpx 直接连 app：接口、后台任务、测试在同一个事件循环里，才能控制"后间什么时候做完"。
"""

import asyncio

import httpx
import pytest

from app.db import get_session, get_sessionmaker
from app.llm import get_research_graph
from app.main import app
from app.models import ResearchTask
from app.research_confirm import config_for
from app.research_graph import initial_research_state
from app.research_tasks import BACKGROUND
from tests.db_helpers import all_rows, make_test_db

Q = "TiDB 和 MySQL 有什么区别？"


class SlowGraph:
    """假图：开工后一直等，测试说"可以了"（gate.set()）才做完。开工时顺便去账本上看一眼小票在不在。"""

    def __init__(self, sm):
        self.sm = sm
        self.gate = asyncio.Event()
        self.calls = []
        self.tickets_seen = []

    async def ainvoke(self, graph_input, config):
        self.calls.append((graph_input, config))
        async with self.sm() as s:
            task_id = config["configurable"]["thread_id"].removeprefix("research-")
            self.tickets_seen.append(await s.get(ResearchTask, task_id))
        await self.gate.wait()
        return {"report": "写好的报告"}


@pytest.fixture
def db(tmp_path):
    sm = make_test_db(tmp_path / "t.db")

    async def test_session():
        async with sm() as s:
            yield s

    app.dependency_overrides[get_session] = test_session
    app.dependency_overrides[get_sessionmaker] = lambda: sm
    yield sm
    app.dependency_overrides.clear()


def new_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def submit(client, question=Q):
    """提交一次。后间还没做完时，接口就应该回来；2 秒还没回来，说明它在等后间。"""
    try:
        return await asyncio.wait_for(client.post("/research", json={"question": question}), timeout=2)
    except TimeoutError:
        pytest.fail("接口一直没返回：是不是写了 await，在等后间做完？")


def test_submit_returns_ticket_before_work_is_done(db):
    async def go():
        graph = SlowGraph(db)
        app.dependency_overrides[get_research_graph] = lambda: graph
        async with new_client() as c:
            resp = await submit(c)
            await asyncio.sleep(0.1)  # 让后间有机会开工
            before = await all_rows(db, ResearchTask)
            assert len(graph.calls) == 1, "后间应该开工一次：start_background(run_task(...)) 写了吗？"
            graph.gate.set()
            await asyncio.gather(*BACKGROUND, return_exceptions=True)
            after = await all_rows(db, ResearchTask)
        return resp, before, after, graph

    resp, before, after, graph = asyncio.run(go())
    assert resp.status_code == 202
    assert graph.tickets_seen[0] is not None, "后间用自己的窗口去找小票，没找到：前台写进账本时，盖章了吗？"
    [row] = before
    assert resp.json() == {"id": row.id, "status": "running"}
    assert row.question == Q and row.status == "running", "接口返回时活还没做完，应该是 running"
    assert after[0].status == "done" and after[0].report == "写好的报告"
    assert graph.calls == [(initial_research_state(Q), config_for(row.id))]


def test_submit_twice_gives_two_tickets(db):
    """现在提交两次就是两张小票。下一步做幂等时再处理"连点两次"。"""

    async def go():
        graph = SlowGraph(db)
        graph.gate.set()
        app.dependency_overrides[get_research_graph] = lambda: graph
        async with new_client() as c:
            a, b = await submit(c), await submit(c)
            await asyncio.gather(*BACKGROUND, return_exceptions=True)
        return a.json()["id"], b.json()["id"]

    a, b = asyncio.run(go())
    assert a != b


def test_empty_question_422(db):
    async def go():
        app.dependency_overrides[get_research_graph] = lambda: SlowGraph(db)
        async with new_client() as c:
            return await submit(c, "")

    assert asyncio.run(go()).status_code == 422
    assert asyncio.run(all_rows(db, ResearchTask)) == [], "问题是空的，不应该发小票"
