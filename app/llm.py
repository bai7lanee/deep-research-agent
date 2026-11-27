"""（脚手架）LLM 客户端和 Agent 的依赖注入。D1 的 EchoLLM 已退役，/chat 现在接真正的 Agent。

和 D1 一样：接口通过 Depends(get_agent) 拿到 Agent，测试时用 dependency_overrides 换成假 Agent。
"""

from collections.abc import Awaitable, Callable
from functools import lru_cache

from openai import AsyncOpenAI

from app.agent_core import AgentRun, run_agent_detailed
from app.config import get_settings

Agent = Callable[[str], Awaitable[AgentRun]]   # "给一个问题，异步返回一份 AgentRun"的函数


@lru_cache
def get_client() -> AsyncOpenAI:
    s = get_settings()
    return AsyncOpenAI(api_key=s.deepseek_api_key, base_url=s.deepseek_base_url)


def get_agent() -> Agent:
    s = get_settings()

    async def agent(question: str) -> AgentRun:
        return await run_agent_detailed(question, get_client(), s.deepseek_model, s.max_agent_steps)

    return agent
