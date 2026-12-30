from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: int | None = None   # D4：不传就新建会话；传了就记到这个会话下（上下文记忆是 D6 的事）
    # D6-5：谁在说话（长期记忆按它找）。项目没有登录，前端在浏览器里存一个固定编号；不传就是 "default"。
    # 注意：没有登录时客户端可以随便报编号，这个漏洞要等以后加登录才能补。但至少 LLM 和网页内容改不了它。
    user_id: str = Field(default="default", min_length=1, max_length=100)

class ChatResponse(BaseModel):
    answer: str
    conversation_id: int


# ─────────────── D12：研究任务 ───────────────


class ResearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class ResearchSubmitted(BaseModel):
    """取件小票：只有编号和状态，没有报告（这时候还没开始写）。"""

    id: str
    status: str


class ResearchStatus(BaseModel):
    """凭编号来查时看到的东西。没做完时 report 是空的，没出错时 error 是空的。"""

    id: str
    status: str
    report: str | None
    error: str | None
    plan: list[str] | None = None  # 只有停在 waiting_confirm 时才有：等用户确认的子问题


class ConfirmRequest(BaseModel):
    """用户对计划的答复，写法和 D11 命令行一样："ok"，或者 "1,3"。"""

    reply: str = Field(max_length=200)
