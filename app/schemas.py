from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: int | None = None   # D4：不传就新建会话；传了就记到这个会话下（上下文记忆是 D6 的事）

class ChatResponse(BaseModel):
    answer: str
    conversation_id: int
