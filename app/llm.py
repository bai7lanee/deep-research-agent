"""（脚手架）LLM 客户端、存档员和 Agent 的依赖注入。

D5 遗留 D：/chat 从手写版换成【图版 + 存档员】。Agent 现在要两样东西：问题，和这条对话的 thread_id。
和 D1 一样：接口通过 Depends(get_agent) 拿到 Agent，测试时用 dependency_overrides 换成假的。
"""

from collections.abc import Awaitable, Callable
from functools import lru_cache

from fastapi import Depends, Request
from openai import AsyncOpenAI

from app.agent_core import AgentRun
from app.checkpoint import run_graph_turn
from app.config import get_settings

Agent = Callable[[str, str], Awaitable[AgentRun]]   # "给一个问题 + thread_id，异步返回这一轮的 AgentRun"的函数


@lru_cache
def get_client() -> AsyncOpenAI:
    s = get_settings()
    return AsyncOpenAI(api_key=s.deepseek_api_key, base_url=s.deepseek_base_url)


def get_checkpointer(request: Request):
    """存档员在程序启动时打开一次（main.py 的 lifespan），挂在 app.state 上，每个请求从这里借用。
    和数据库的 engine 一样：整个程序一个，不要每个请求都重新连一次。"""
    return request.app.state.checkpointer


def get_agent(client: AsyncOpenAI = Depends(get_client), checkpointer=Depends(get_checkpointer)) -> Agent:
    s = get_settings()

    async def agent(question: str, thread_id: str) -> AgentRun:
        return await run_graph_turn(question, thread_id, client, s.deepseek_model, s.max_agent_steps, checkpointer)

    return agent
