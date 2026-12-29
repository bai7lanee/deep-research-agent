"""（脚手架）LLM 客户端、存档员和 Agent 的依赖注入。

D5 遗留 D：/chat 从手写版换成【图版 + 存档员】。Agent 现在要两样东西：问题，和这条对话的 thread_id。
和 D1 一样：接口通过 Depends(get_agent) 拿到 Agent，测试时用 dependency_overrides 换成假的。
"""

from collections.abc import AsyncIterator, Awaitable, Callable
from functools import lru_cache
from typing import Annotated, Any

from fastapi import Depends, Request
from langgraph.checkpoint.base import BaseCheckpointSaver
from openai import AsyncOpenAI

from app.agent_core import AgentRun
from app.checkpoint import run_graph_turn
from app.config import get_settings
from app.db import get_sessionmaker
from app.memory import DEFAULT_USER, MemoryStore
from app.research_graph import build_research_graph
from app.stream import run_graph_turn_stream

Agent = Callable[[str, str, str], Awaitable[AgentRun]]   # "问题 + thread_id + user_id（D6-5），异步返回这一轮的 AgentRun"
StreamAgent = Callable[[str, str, str], AsyncIterator[tuple[str, Any]]]   # D6：同样三个参数，边跑边吐 ("step", 事件) / ("done", AgentRun)


@lru_cache
def get_client() -> AsyncOpenAI:
    s = get_settings()
    return AsyncOpenAI(api_key=s.deepseek_api_key, base_url=s.deepseek_base_url)


def get_checkpointer(request: Request):
    """存档员在程序启动时打开一次（main.py 的 lifespan），挂在 app.state 上，每个请求从这里借用。
    和数据库的 engine 一样：整个程序一个，不要每个请求都重新连一次。"""
    return request.app.state.checkpointer


@lru_cache
def get_memory() -> MemoryStore:
    """D6-5：档案柜。整个程序一个（它只拿着"开窗口的机器"，每次读写自己开 session）。"""
    return MemoryStore(get_sessionmaker())


# 依赖的类型别名（FastAPI 官方推荐写法）：Annotated[真实类型, Depends(谁来给)]
MemoryDep = Annotated[MemoryStore, Depends(get_memory)]
ClientDep = Annotated[AsyncOpenAI, Depends(get_client)]
CheckpointerDep = Annotated[BaseCheckpointSaver, Depends(get_checkpointer)]


def get_agent(client: ClientDep, checkpointer: CheckpointerDep, memory: MemoryDep) -> Agent:
    s = get_settings()

    async def agent(question: str, thread_id: str, user_id: str = DEFAULT_USER) -> AgentRun:
        return await run_graph_turn(
            question, thread_id, client, s.deepseek_model, s.max_agent_steps, checkpointer,
            user_id=user_id, memory=memory,
        )

    return agent


def get_stream_agent(client: ClientDep, checkpointer: CheckpointerDep, memory: MemoryDep) -> StreamAgent:
    """D6：/chat/stream 用的流式 Agent。零件（client、存档员）和 get_agent 完全一样，只是换成边跑边吐的版本。"""
    s = get_settings()

    def agent(question: str, thread_id: str, user_id: str = DEFAULT_USER) -> AsyncIterator[tuple[str, Any]]:
        return run_graph_turn_stream(
            question, thread_id, client, s.deepseek_model, s.max_agent_steps, checkpointer,
            user_id=user_id, memory=memory,
        )

    return agent


AgentDep = Annotated[Agent, Depends(get_agent)]
StreamAgentDep = Annotated[StreamAgent, Depends(get_stream_agent)]


def get_research_graph(client: ClientDep, checkpointer: CheckpointerDep):
    """D12：/research 用的编辑部图，出计划后会停下等用户确认（所以必须有存档员）。"""
    s = get_settings()
    return build_research_graph(
        client, s.deepseek_model, s.max_agent_steps, need_confirm=True, checkpointer=checkpointer
    )


ResearchGraphDep = Annotated[Any, Depends(get_research_graph)]
