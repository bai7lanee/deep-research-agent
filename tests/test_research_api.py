"""D12 第 4 步起：/research 接口。假图 + 临时 SQLite，不花钱，不用开 Docker。

    uv run pytest tests/test_research_api.py -x

没有用 TestClient，而是用 httpx 直接连 app：接口、后台任务、测试在同一个事件循环里，才能控制"后间什么时候做完"。
"""

import asyncio

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy.ext.asyncio import AsyncSession

from app.checkpoint import SERDE
from app.db import get_session, get_sessionmaker
from app.llm import get_research_graph
from app.main import app
from app.models import ResearchTask
from app.research_confirm import config_for
from app.research_graph import build_research_graph, initial_research_state
from app.research_tasks import BACKGROUND
from tests.db_helpers import all_rows, make_test_db
from tests.test_agent_core import FakeClient
from tests.test_research_graph import (
    SUBS,
    is_planner_call,
    is_researcher_call,
    is_writer_call,
    research_script,
    which_sub,
)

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


# ─────────────── 第 5 步：GET /research/{id} ───────────────


def get_after(db, **columns):
    """直接在账本上放一张小票，再用接口去查。返回（编号，响应）。"""

    async def go():
        async with db() as s:
            task = ResearchTask(question=Q, **columns)
            s.add(task)
            await s.commit()
        app.dependency_overrides[get_research_graph] = lambda: SlowGraph(db)
        async with new_client() as c:
            return task.id, await c.get(f"/research/{task.id}")

    return asyncio.run(go())


def test_get_running(db):
    task_id, resp = get_after(db)
    assert resp.status_code == 200, "查到了就是 200，哪怕活还没做完：这次【查询】是成功的"
    assert resp.json() == {"id": task_id, "status": "running", "report": None, "error": None, "plan": None}


def test_get_done_and_failed(db):
    _, done = get_after(db, status="done", report="写好的报告")
    assert done.json()["status"] == "done" and done.json()["report"] == "写好的报告"
    _, failed = get_after(db, status="failed", error="RuntimeError: 数据库断了")
    assert failed.json()["status"] == "failed" and failed.json()["error"] == "RuntimeError: 数据库断了"


def test_get_unknown_404(db):
    async def go():
        app.dependency_overrides[get_research_graph] = lambda: SlowGraph(db)
        async with new_client() as c:
            return await c.get("/research/no-such-id")

    resp = asyncio.run(go())
    assert resp.status_code == 404
    assert "no-such-id" in resp.json()["detail"]


def test_submit_then_get(db):
    """两个接口连起来：提交 → 凭编号查（在跑）→ 后间做完 → 再查（有报告）。"""

    async def go():
        graph = SlowGraph(db)
        app.dependency_overrides[get_research_graph] = lambda: graph
        async with new_client() as c:
            task_id = (await submit(c)).json()["id"]
            first = (await c.get(f"/research/{task_id}")).json()
            graph.gate.set()
            await asyncio.gather(*BACKGROUND, return_exceptions=True)
            return first, (await c.get(f"/research/{task_id}")).json()

    first, second = asyncio.run(go())
    assert first["status"] == "running" and first["report"] is None
    assert second["status"] == "done" and second["report"] == "写好的报告"


# ─────────────── 第 6 步：POST /research/{id}/confirm ───────────────


def use_real_graph() -> FakeClient:
    """真的图 + 假 LLM + 内存存档员：提交后真的会停在 confirm。返回假 LLM，能数它被问了几次。"""
    fake = FakeClient(research_script)
    graph = build_research_graph(
        fake, "fake", need_confirm=True, checkpointer=InMemorySaver(serde=SERDE)
    )
    app.dependency_overrides[get_research_graph] = lambda: graph
    return fake


async def finish_background():
    await asyncio.gather(*BACKGROUND, return_exceptions=True)


async def submit_until_waiting(c) -> str:
    """提交，等主编拆完题、图停在 confirm。返回编号。"""
    task_id = (await submit(c)).json()["id"]
    await finish_background()
    return task_id


async def confirm(c, task_id, reply="ok"):
    try:
        return await asyncio.wait_for(c.post(f"/research/{task_id}/confirm", json={"reply": reply}), timeout=2)
    except TimeoutError:
        pytest.fail("确认接口一直没返回：是不是在等后间做完？")


def test_get_shows_plan_when_waiting(db):
    async def go():
        use_real_graph()
        async with new_client() as c:
            task_id = await submit_until_waiting(c)
            return (await c.get(f"/research/{task_id}")).json()

    body = asyncio.run(go())
    assert body["status"] == "waiting_confirm" and body["plan"] == list(SUBS)


# 前半：-k guard


def test_guard_unknown_404(db):
    async def go():
        use_real_graph()
        async with new_client() as c:
            return await confirm(c, "no-such-id")

    resp = asyncio.run(go())
    assert resp.status_code == 404 and "no-such-id" in resp.json()["detail"]


@pytest.mark.parametrize("status", ["running", "done", "failed"])
def test_guard_wrong_status_409(db, status):
    async def go():
        fake = use_real_graph()
        async with db() as s:
            task = ResearchTask(question=Q, status=status)
            s.add(task)
            await s.commit()
        async with new_client() as c:
            resp = await confirm(c, task.id)
        await finish_background()
        async with db() as s:
            return resp, await s.get(ResearchTask, task.id), fake

    resp, row, fake = asyncio.run(go())
    assert resp.status_code == 409, f"小票是 {status}，不是在等确认，应该 409"
    assert status in resp.json()["detail"], "告诉用户现在是什么状态"
    assert row.status == status and fake.calls == [], "被拦下来的请求，账本不能动，图也不能跑"


# 后半：-k confirm


def run_confirm(db, *replies):
    """提交 → 停下 → 依次用 replies 确认，每次都等后间做完。返回（每次的响应，最后查到的，假 LLM）。"""

    async def go():
        fake = use_real_graph()
        async with new_client() as c:
            task_id = await submit_until_waiting(c)
            responses = []
            for reply in replies:
                responses.append(await confirm(c, task_id, reply))
                await finish_background()
            return responses, (await c.get(f"/research/{task_id}")).json(), fake

    return asyncio.run(go())


def test_confirm_ok_runs_to_done(db):
    [resp], final, fake = run_confirm(db, "ok")
    assert resp.status_code == 202
    assert resp.json() == {"id": final["id"], "status": "running"}, "接口返回时，账本应该已经改回 running"
    assert final["status"] == "done" and final["report"].startswith("写好的报告")
    assert sum(is_planner_call(kw) for kw in fake.calls) == 1, "确认之后不该再拆一次题"


def test_confirm_part_of_plan(db):
    _, final, fake = run_confirm(db, "1,3")
    subs = list(SUBS)
    assert final["status"] == "done"
    assert {which_sub(kw) for kw in fake.calls if is_researcher_call(kw)} == {subs[0], subs[2]}


def test_confirm_bad_reply_422_then_retry(db):
    """答复看不懂 → 422，账本和图都不动；换个写法再来一次就行。"""
    [bad], still, fake = run_confirm(db, "同意")
    assert bad.status_code == 422 and "同意" in bad.json()["detail"]
    assert still["status"] == "waiting_confirm" and still["plan"] == list(SUBS)
    assert not any(is_researcher_call(kw) for kw in fake.calls)

    [_, good], final, _ = run_confirm(db, "同意", "ok")
    assert good.status_code == 202 and final["status"] == "done"


def test_confirm_again_409(db):
    [first, second], final, _ = run_confirm(db, "ok", "ok")
    assert first.status_code == 202 and second.status_code == 409
    assert final["status"] == "done"


# ─────────────── 第 7 步：幂等 ───────────────


def submit_with_keys(db, *keys):
    """依次提交，每次带上对应的编号（None = 不带），每次都等后间做完。返回（每次的响应，账本，假图）。"""

    async def go():
        graph = SlowGraph(db)
        graph.gate.set()
        app.dependency_overrides[get_research_graph] = lambda: graph
        async with new_client() as c:
            responses = []
            for key in keys:
                headers = {} if key is None else {"Idempotency-Key": key}
                responses.append(await c.post("/research", json={"question": Q}, headers=headers))
                await finish_background()
        return responses, await all_rows(db, ResearchTask), graph

    return asyncio.run(go())


def test_same_key_returns_same_ticket(db):
    [first, second], rows, graph = submit_with_keys(db, "k1", "k1")
    assert first.status_code == second.status_code == 202
    assert len(rows) == 1 and rows[0].idempotency_key == "k1", "同一个编号只能有一张小票，并且编号要写进账本"
    assert second.json() == {"id": first.json()["id"], "status": "done"}, "第二次返回原来那张，状态是它现在的状态"
    assert len(graph.calls) == 1, "后间只能跑一次：每跑一次都要花钱"


def test_not_same_key_gives_new_ticket(db):
    responses, rows, graph = submit_with_keys(db, "k1", "k2")
    assert len({r.json()["id"] for r in responses}) == 2 and len(rows) == len(graph.calls) == 2


def test_no_key_is_not_same_key(db):
    """没带编号的两次提交，不能互相当成重复。"""
    responses, rows, graph = submit_with_keys(db, None, None)
    assert len({r.json()["id"] for r in responses}) == 2 and len(rows) == len(graph.calls) == 2


# 后半：-k race


def test_race_same_key_only_one_ticket(db):
    """两个带同一编号的请求同时到。用一道"栅栏"保证：两边都查完账本（都没查到），才放它们去开票。"""

    async def go():
        barrier = asyncio.Barrier(2)

        class RacingSession(AsyncSession):
            looked = False

            async def scalar(self, *args, **kwargs):
                found = await super().scalar(*args, **kwargs)
                if not self.looked:  # 只拦每个请求的第一次查询
                    self.looked = True
                    await barrier.wait()
                return found

        async def racing_session():
            async with RacingSession(db.kw["bind"], expire_on_commit=False) as s:
                yield s

        graph = SlowGraph(db)
        graph.gate.set()
        app.dependency_overrides[get_session] = racing_session
        app.dependency_overrides[get_research_graph] = lambda: graph
        async with new_client() as c:

            async def post():
                return await c.post("/research", json={"question": Q}, headers={"Idempotency-Key": "k1"})

            responses = await asyncio.wait_for(asyncio.gather(post(), post()), timeout=10)
            await finish_background()
        return responses, await all_rows(db, ResearchTask), graph

    responses, rows, graph = asyncio.run(go())
    assert [r.status_code for r in responses] == [202, 202], "后到的那个也要正常拿到小票，不能报错"
    assert len(rows) == 1 and {r.json()["id"] for r in responses} == {rows[0].id}, "两个请求拿到的是同一张"
    assert len(graph.calls) == 1, "后间只能跑一次"


# ─────────────── 第 8 步：连点两次"确认" ───────────────


def test_double_confirm_runs_once(db):
    """两个确认同时到。栅栏保证：两边都看过小票（都是 waiting_confirm），才放它们去改。"""

    async def go():
        fake = use_real_graph()
        async with new_client() as c:
            task_id = await submit_until_waiting(c)
            barrier = asyncio.Barrier(2)

            class RacingSession(AsyncSession):
                looked = False

                async def get(self, *args, **kwargs):
                    found = await super().get(*args, **kwargs)
                    if not self.looked:  # 只拦每个请求的第一次查询
                        self.looked = True
                        await barrier.wait()
                    return found

            async def racing_session():
                async with RacingSession(db.kw["bind"], expire_on_commit=False) as s:
                    yield s

            app.dependency_overrides[get_session] = racing_session
            responses = await asyncio.wait_for(
                asyncio.gather(confirm(c, task_id, "ok"), confirm(c, task_id, "ok")), timeout=10
            )
            await finish_background()
        async with db() as s:
            return responses, await s.get(ResearchTask, task_id), fake

    responses, row, fake = asyncio.run(go())
    codes = sorted(r.status_code for r in responses)
    assert codes == [202, 409], f"只能有一个成功，另一个应该是 409，现在是 {codes}"
    assert sum(is_writer_call(kw) for kw in fake.calls) == 1, "报告只能写一次"
    assert row.status == "done"
