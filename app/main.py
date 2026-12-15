from collections.abc import AsyncIterable
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent
from sqlalchemy.ext.asyncio import AsyncSession

from app.checkpoint import open_checkpointer
from app.config import Settings, get_settings
from app.db import get_session
from app.llm import Agent, StreamAgent, get_agent, get_stream_agent
from app.models import Conversation
from app.persistence import save_run
from app.schemas import ChatRequest, ChatResponse
from app.serve import check_event_loop

get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """（脚手架）程序的"开门"和"关门"：yield 之前是开门准备，yield 之后是关门收拾。
    开门时打开存档员（只打开一次），挂到 app.state 上；关门时 async with 自动断开连接。
    TODO（D9 并发时再说）：现在存档员只有一条连接，同时来的请求会排队用它；以后换成连接池。"""
    check_event_loop()
    async with open_checkpointer(get_settings().database_url) as checkpointer:
        app.state.checkpointer = checkpointer
        yield


app = FastAPI(title="DeepResearch Agent", lifespan=lifespan)


@app.get("/health")
async def health(settings: Settings = Depends(get_settings)):
    return {"status": "ok", "model": settings.deepseek_model}


async def get_conversation_id(
    req: ChatRequest, session: AsyncSession = Depends(get_session)
) -> int:
    """TODO（D6-1·你来写）：把 /chat 前半段（查会话在不在 → 404；没传就造一个并 flush）搬到这里，返回会话编号。
    写好后 /chat 和 /chat/stream 都用 Depends(get_conversation_id) 拿编号，/chat 里那段就可以删了。

    为什么要搬进依赖，而不是在 chat_stream 里直接写？
      流式接口一旦开始 yield，状态码 200 和响应头就已经发出去了 —— 就像外卖 App 已经显示"商家已接单"，
      这时再发现"店不存在"，已经没法改口成 404。（实测：在生成器里 raise HTTPException(404)，前端收到的是 200 + 空内容。）
      依赖在接口函数开始之前就跑完，这里 raise 的 404 能正常送到前端。

    小知识：同一个请求里，接口和它的依赖都写了 Depends(get_session)，拿到的是【同一个】session（FastAPI 会缓存），
            所以这里 flush 的会话，和接口里 save_run 用的是同一笔没结账的账。
    """
    # 先查会话在不在，不在就 404，免得白跑一遍 Agent 再在落库时撞外键
    if (
        req.conversation_id is not None
        and await session.get(Conversation, req.conversation_id) is None
    ):
        raise HTTPException(
            status_code=404, detail=f"会话 {req.conversation_id} 不存在"
        )

    conversation_id = req.conversation_id
    if conversation_id is None:
        conversation = Conversation()
        session.add(conversation)
        await session.flush()
        conversation_id = conversation.id
    return conversation_id


@app.post("/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    agent: Agent = Depends(get_agent),
    session: AsyncSession = Depends(get_session),
    conversation_id: int = Depends(get_conversation_id),
):
    """TODO（D5 遗留 D·你来写）：换成图版 + 存档员，用会话编号当 thread_id。

    agent 现在是 await agent(问题, thread_id)，返回【这一轮新增】的 AgentRun（任务 C）。

    要按顺序做好这几件事：
      1. 传了 conversation_id：查它在不在，不在就 404（D4 写好了，保留）
      2. 没传：这是一条新对话。跑 Agent 之前就要有会话编号（thread_id 要用它），所以先造一个 Conversation。
      3. 用会话编号当 thread_id 跑 Agent。存档员的 thread_id 是文字（str），会话编号是整数（int）。
      4. save_run 落库（它最后会 commit），返回回答和会话编号。

    想清楚：第 2 步造好会话后，用 flush 还是 commit？
      假如 Agent 跑到一半出错了（比如 LLM 超时），你希望账本里留下一个"有会话、没消息"的空壳吗？
      回忆 D4：flush 是"先拿到编号、还没结账"，commit 是"结账"。请求出错时，没结账的东西会怎样？
    """
    # # 先查会话在不在，不在就 404，免得白跑一遍 Agent 再在落库时撞外键
    # if (
    #     req.conversation_id is not None
    #     and await session.get(Conversation, req.conversation_id) is None
    # ):
    #     raise HTTPException(
    #         status_code=404, detail=f"会话 {req.conversation_id} 不存在"
    #     )

    # conversation_id = req.conversation_id
    # if conversation_id is None:
    #     conversation = Conversation()
    #     session.add(conversation)
    #     await session.flush()
    #     conversation_id = conversation.id

    run = await agent(req.message, str(conversation_id))
    await save_run(session, run, conversation_id)
    return ChatResponse(answer=run.answer, conversation_id=conversation_id)


# ═══════════════════════ D6-1：流式接口 ═══════════════════════


@app.post("/chat/stream", response_class=EventSourceResponse)
async def chat_stream(
    req: ChatRequest,
    conversation_id: int = Depends(get_conversation_id),
    agent: StreamAgent = Depends(get_stream_agent),
    session: AsyncSession = Depends(get_session),
) -> AsyncIterable[ServerSentEvent]:
    """TODO（D6-1·你来写）：边跑边推。

    async for 拿 agent(问题, thread_id) 吐出来的每一样东西：
      ("step", 事件)     → yield ServerSentEvent(data=事件, event="step")
      ("done", AgentRun) → 先 save_run 落库，再 yield ServerSentEvent(data={"answer": ..., "conversation_id": ...}, event="done")

    出错怎么办？（比如 LLM 超时）
      这时 200 早就发出去了，没法再返回 500。能做的是：把整个 async for 包进 try，
      except Exception as e 时 yield 一条 event="error" 的事件，data={"message": str(e)}，让前端知道出事了。
      没 commit 的会话会怎样？（和 /chat 出错时一样，回忆 D5 的 flush vs commit）
    """
    try:
        async for kind, item in agent(req.message, str(conversation_id)):
            if kind == "step":
                yield ServerSentEvent(data=item, event="step")
            elif kind == "done":
                await save_run(session, item, conversation_id)
                yield ServerSentEvent(
                    data={"answer": item.answer, "conversation_id": conversation_id},
                    event="done",
                )
    except Exception as e:
        yield ServerSentEvent(data={"message": str(e)}, event="error")
