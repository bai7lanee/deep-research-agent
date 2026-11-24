import uuid
from fastapi import Depends, FastAPI
from app.config import Settings, get_settings
from app.llm import EchoLLM, get_llm
from app.schemas import ChatRequest, ChatResponse

get_settings()

app = FastAPI(title="DeepResearch Agent")

@app.get("/health")
async def health(settings: Settings = Depends(get_settings)):
    return {"status": "ok", "model": settings.deepseek_model}

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, llm: EchoLLM = Depends(get_llm)):
    answer = await llm.chat(req.message)
    return ChatResponse(answer=answer, session_id=req.session_id or str(uuid.uuid4()))