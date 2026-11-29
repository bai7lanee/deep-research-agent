from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.checkpoint import open_checkpointer
from app.config import Settings, get_settings
from app.db import get_session
from app.llm import Agent, get_agent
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

@app.post("/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    agent: Agent = Depends(get_agent),
    session: AsyncSession = Depends(get_session),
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
    # 先查会话在不在，不在就 404，免得白跑一遍 Agent 再在落库时撞外键
    if req.conversation_id is not None and await session.get(Conversation, req.conversation_id) is None:
        raise HTTPException(status_code=404, detail=f"会话 {req.conversation_id} 不存在")

    conversation_id = req.conversation_id
    if conversation_id is None:
        conversation = Conversation()
        session.add(conversation)
        await session.flush()
        conversation_id = conversation.id

    run = await agent(req.message, str(conversation_id))
    await save_run(session, run, conversation_id)
    return ChatResponse(answer=run.answer, conversation_id=conversation_id)
