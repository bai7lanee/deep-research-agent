"""数据库连接（脚手架）：engine 是"总机"，session 是"办事窗口"。

    engine   整个程序只要一个。它管着一池子和 PostgreSQL 的连接（连接池），谁要用就借一条，用完还回来。
    session  每次办事开一个，用完就关。往里 add 对象 = 放进购物车；commit = 结账（一个事务，要么全成要么全不成）；
             出错没结账就关掉 = 购物车作废（自动回滚）。

为什么用 lru_cache 包起来而不是在文件顶上直接 create_async_engine？
  —— 和 get_settings 一样：第一次真正要用时才创建，测试时可以换成别的库（SQLite），import 本文件也不会去读 .env。
"""

from collections.abc import AsyncIterator
from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import get_settings


@lru_cache
def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    """造总机 + 一台"开窗口的机器"。expire_on_commit=False：结账后对象里的值还能继续读。"""
    engine = create_async_engine(get_settings().database_url)
    return async_sessionmaker(engine, expire_on_commit=False)


async def get_session() -> AsyncIterator[AsyncSession]:
    """FastAPI 依赖（和 D1 的 get_llm 一样用 Depends 注入）：每个请求开一个窗口，请求结束自动关掉。"""
    async with get_sessionmaker()() as session:
        yield session


# 依赖的"类型别名"（FastAPI 官方推荐写法）：Annotated[真实类型, Depends(谁来给)]
# 接口里写 session: SessionDep，意思是"这个参数是 AsyncSession，由 get_session 提供"。
SessionDep = Annotated[AsyncSession, Depends(get_session)]

# D12：直接要"开窗口的机器"。接口自己用不着它，是替后台任务拿的：后台任务要自己开窗口。
SessionmakerDep = Annotated[async_sessionmaker[AsyncSession], Depends(get_sessionmaker)]
