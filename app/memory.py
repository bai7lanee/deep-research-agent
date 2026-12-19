"""D6-5 长期记忆（脚手架）：常客档案卡的读和写。

    短期记忆（D6-3、D6-4）  跟着 thread_id 走，存在托盘里（存档员）
    长期记忆（D6-5）        跟着 user_id 走，存在 user_memories 表里，跨所有对话

user_id 从哪来（检查题 3）：浏览器 → 请求体 → ChatRequest → agent(…, user_id) →
  图的 config["configurable"]["user_id"]（和 thread_id 放在一起）→ 工位用 user_of(config) 取出来。
  LLM 只看得到 messages、只写得出纸条，config 不进 messages，remember 的参数里也没有 user_id，
  所以 LLM（以及网页里藏的注入指令）既看不到、也改不了"写到谁的档案里"。
"""

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models import UserMemory
from app.tools.registry import Tool

DEFAULT_USER = "default"


def user_of(config: RunnableConfig | None) -> str:
    """工位里取 user_id 的样板：config 是 LangGraph 交给工位的（工位函数多写一个 config 参数就能拿到）。"""
    return ((config or {}).get("configurable") or {}).get("user_id") or DEFAULT_USER


# ─────────────── 档案柜：读、写 ───────────────


class MemoryStore:
    """一个用户的记忆 = user_memories 表里 user_id 相同的那些行。每次读写开一个 session，用完就关。"""

    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession]):
        self.sessionmaker = sessionmaker

    async def load(self, user_id: str) -> list[str]:
        """按写入顺序，返回这个用户的全部记忆（只要文字）。"""
        async with self.sessionmaker() as s:
            rows = await s.scalars(
                select(UserMemory.content)
                .where(UserMemory.user_id == user_id)
                .order_by(UserMemory.id)
            )
            return list(rows)

    async def add(self, user_id: str, fact: str) -> None:
        async with self.sessionmaker() as s:  # 46：自己开一个新窗口（新 session）
            s.add(UserMemory(user_id=user_id, content=fact))  # 47：放进购物车
            await s.commit()  # 48：当场结账


# ─────────────── remember 工具 ───────────────


class RememberArgs(BaseModel):
    """把关于用户、值得长期记住的信息记进档案，以后换一个新对话也能用上。
    只记换个对话还有用的：用户的名字、身份、偏好（回答风格、语言、关注的领域）、正在做的长期事情。
    不记一次性的问题（"帮我算 23*47"）、一时的情绪、密码或证件号这类敏感信息。
    用户已经在档案里的信息不要重复记。"""

    # extra="forbid"：LLM 多写一个参数（比如 user_id）就直接验收不通过。写到谁的档案，只由代码决定。
    model_config = ConfigDict(extra="forbid")
    fact: str = Field(
        min_length=1,
        max_length=200,
        description="要记住的一条事实，用第三人称写成一句话，例如 '用户叫小明'",
    )


async def _never_called(args: RememberArgs) -> str:  # pragma: no cover
    raise RuntimeError(
        "remember 不走 run_tool：它要 user_id，由 tools_node 调 run_remember"
    )


# 只用来生成给 LLM 看的工具说明（tool_schema）。故意【不】登记进 TOOLS：
# run_tool 只拿得到工具参数，拿不到 user_id 和档案柜，所以 remember 由 tools_node 单独处理。
REMEMBER_TOOL = Tool(name="remember", args_model=RememberArgs, func=_never_called)


async def run_remember(memory: MemoryStore, user_id: str, arguments: str) -> str:
    """执行一张 remember 纸条。和 run_tool 一样：永远返回字符串、绝不抛异常（错误以"错误："开头）。"""
    try:
        args = RememberArgs.model_validate_json(arguments)
    except ValidationError as e:
        return f"错误：参数格式不正确 - {e}"
    try:
        await memory.add(user_id, args.fact)
    except Exception as e:
        return f"错误：记忆没有存进去 - {e}"
    return f"已记住：{args.fact}"
