"""D12：窗口（session）什么时候开、什么时候关。不花钱，不用开 Docker，用临时的 SQLite。

uv run python -m playground.d12_session_demo      （在项目根目录执行；要用 app 里的模型，所以是 -m 写法）
"""

import asyncio
import tempfile
import time
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI
from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.models import Base, ResearchTask

begin = 0.0


def say(who: str, text: str) -> None:
    print(f"[{time.perf_counter() - begin:.1f}s] {who}：{text}")


db = Path(tempfile.mkdtemp()) / "demo.db"
Base.metadata.create_all(create_engine(f"sqlite:///{db}"))
sm = async_sessionmaker(
    create_async_engine(f"sqlite+aiosqlite:///{db}"), expire_on_commit=False
)


async def get_session():
    """和 app/db.py 的 get_session 一样，只是多了两行打印。"""
    async with sm() as session:
        say("前台", "开窗口")
        yield session
    say("前台", "关窗口")


async def background(task_id: str) -> None:
    say("后间", "开始干活（跑图，假装要 2 秒，这时候没有窗口）")
    await asyncio.sleep(2)
    async with sm() as s:
        say("后间", "开自己的窗口")
        task = await s.get(ResearchTask, task_id)
        task.status = "done"
        await s.commit()
    say("后间", "记好 done，关窗口")


api = FastAPI()
tasks = set()


@api.post("/research", status_code=202)
async def submit(session: Annotated[AsyncSession, Depends(get_session)]):
    task = ResearchTask(question="演示")
    session.add(task)
    await session.commit()
    say("前台", "小票写进账本，交给后间")
    job = asyncio.create_task(background(task.id))
    tasks.add(job)
    return {"id": task.id}


async def main() -> None:
    global begin
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api), base_url="http://demo"
    ) as client:
        begin = time.perf_counter()
        resp = await client.post("/research")
        say("用户", f"收到 {resp.status_code}，可以走了")
        await asyncio.gather(*tasks)


asyncio.run(main())
