from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.db import get_session
from app.llm import Agent, get_agent
from app.models import Conversation
from app.persistence import save_run
from app.schemas import ChatRequest, ChatResponse

get_settings()

app = FastAPI(title="DeepResearch Agent")

@app.get("/health")
async def health(settings: Settings = Depends(get_settings)):
    return {"status": "ok", "model": settings.deepseek_model}

@app.post("/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    agent: Agent = Depends(get_agent),
    session: AsyncSession = Depends(get_session),
):
    # 先查会话在不在，不在就 404，免得白跑一遍 Agent 再在落库时撞外键
    if req.conversation_id is not None and await session.get(Conversation, req.conversation_id) is None:
        raise HTTPException(status_code=404, detail=f"会话 {req.conversation_id} 不存在")
    run = await agent(req.message)
    conversation_id = await save_run(session, run, req.conversation_id)
    return ChatResponse(answer=run.answer, conversation_id=conversation_id)
