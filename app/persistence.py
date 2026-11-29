"""记账员：把一轮对话的完整记录（AgentRun）写进数据库。

/chat 接口拿到 run_agent_detailed 的 AgentRun 后，调用 save_run 落库。
Agent 循环本身完全不碰数据库，所以测试 Agent 不需要开数据库。
"""

from sqlalchemy.ext.asyncio import AsyncSession

from app.agent_core import AgentRun
from app.models import Conversation, Message, ToolCall


async def save_run(session: AsyncSession, run: AgentRun, conversation_id: int | None = None) -> int:
    """把 run 写进三张表，返回会话的 id。整个函数只 commit 一次（一个事务）。

    步骤：
      1. conversation_id 是 None：新建一个 Conversation，add 进去，flush 拿到它的 id。
         不是 None：直接用它（接口那边已经检查过这个会话存在）。
      2. 按顺序遍历 run.messages，跳过 role 为 "system" 的那条（它每次都一样，不用存）。
         每条造一个 Message（conversation_id、role、content、tool_call_id），add 进去。
         - dict 里可能没有某个键：用 d.get("键") 取，没有就得到 None，不会报错
      3. 如果这是一条带纸条的 assistant 消息（dict 里有 "tool_calls"）：
         先 flush 拿到这条消息的 id，再对它的每张纸条，用纸条的 id 去 run.tool_logs 里找到 ToolLog，
         造一个 ToolCall（message_id = 刚拿到的 id，其余字段从 ToolLog 抄），add 进去。
         - 纸条的 id 在哪？回忆 assistant_to_dict 造出来的结构
      4. 全部 add 完，commit 一次，返回会话 id。

    用到的东西：session.add(对象)、await session.flush()、await session.commit()；
    对象 flush 之后，它的 .id 就有值了。 
    """
    
    if conversation_id is None:
       conversation = Conversation()
       session.add(conversation)
       await session.flush()
       conversation_id = conversation.id

    for message in run.messages:
       if message["role"] == "system":
          continue
       m = Message(conversation_id=conversation_id, 
                   role=message["role"], 
                   content=message.get("content"), 
                   tool_call_id=message.get("tool_call_id"),
                   reasoning_content=message.get("reasoning_content")
                   )
       session.add(m)
       if message.get("tool_calls"):
          await session.flush()
          for paper in message["tool_calls"]:
            log = run.tool_logs[paper["id"]]
            session.add(ToolCall(
                message_id=m.id,
                llm_call_id=log.llm_call_id,
                tool_name = log.tool_name,
                arguments = log.arguments,
                result = log.result,
                status = log.status,
                duration_ms = log.duration_ms
                ))

    await session.commit()
    return conversation_id