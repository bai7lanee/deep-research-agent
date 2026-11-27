"""测试用数据库：每个测试一个临时 SQLite 文件，不用开 Docker。

这里直接用 create_all 建表 —— 测试库用完就扔，没有"旧数据要保留"的问题，所以不需要迁移。
"""

from sqlalchemy import create_engine, event, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.models import Base


def make_test_db(path) -> async_sessionmaker[AsyncSession]:
    """建好三张表，返回"开窗口的机器"。"""
    url = f"sqlite:///{path}"
    sync_engine = create_engine(url)
    Base.metadata.create_all(sync_engine)
    sync_engine.dispose()

    # NullPool：用完就断开，不跨事件循环复用连接（每个 asyncio.run 都是一个新的事件循环）
    engine = create_async_engine(url.replace("sqlite://", "sqlite+aiosqlite://"), poolclass=NullPool)

    @event.listens_for(engine.sync_engine, "connect")
    def _fk_on(dbapi_conn, _):
        dbapi_conn.execute("PRAGMA foreign_keys=ON")   # SQLite 默认不检查外键，打开它，和 PostgreSQL 行为一致

    return async_sessionmaker(engine, expire_on_commit=False)


async def count(sm, model) -> int:
    async with sm() as s:
        return await s.scalar(select(func.count()).select_from(model))


async def all_rows(sm, model) -> list:
    async with sm() as s:
        return list(await s.scalars(select(model).order_by(model.id)))
