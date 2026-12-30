"""数据库表的 Python 版（ORM 模型）。一个类 = 一张表，一个类属性 = 一列。

三张表的设计见 D4 定稿：conversations、messages、tool_calls。
Alembic 会读这个文件里的类，自动生成"建表"的迁移脚本。
"""

from datetime import datetime
from uuid import uuid4

from sqlalchemy import DateTime, ForeignKey, String, Text, func, INTEGER
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """所有表的"祖宗"。每个模型类都继承它，Alembic 通过 Base.metadata 找到全部表。"""


# ════════════════ 在下面写三个类：Conversation、Message、ToolCall ════════════════
class Conversation(Base):
    __tablename__ = "conversations"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Message(Base):
    __tablename__ = "messages"
    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey("conversations.id"))
    role: Mapped[str] = mapped_column(String(20))
    content: Mapped[str | None] = mapped_column(Text)
    tool_call_id: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    reasoning_content: Mapped[str | None] = mapped_column(Text)


class ToolCall(Base):
    __tablename__ = "tool_calls"
    id: Mapped[int] = mapped_column(primary_key=True)
    message_id: Mapped[int] = mapped_column(ForeignKey("messages.id"))
    llm_call_id: Mapped[str] = mapped_column(String(100))
    tool_name: Mapped[str] = mapped_column(String(100))
    arguments: Mapped[str] = mapped_column(Text)
    result: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20))
    duration_ms: Mapped[int] = mapped_column(INTEGER)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class UserMemory(Base):
    """D6-5 长期记忆（常客档案卡）：一行 = 一个用户的一条事实。按 user_id 找，跨所有对话。"""

    __tablename__ = "user_memories"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(100), index=True)
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


# ═══════════════════════ D12：研究任务的账本 ═══════════════════════


def new_task_id() -> str:
    """（Claude 写）随机的 32 位取件编号，例如 "9f1c0c5e..."。

    为什么不用 1、2、3：编号会出现在网址里（GET /research/1），别人改成 /research/2 就能看到你的报告。
    （随机编号只是让人猜不到，不能代替登录；登录在 D14。）
    """
    return uuid4().hex


# TODO（D12 第 1 步，你来写）：class ResearchTask，表名 research_tasks。一行 = 一张取件小票。
#
#   列名（定好了）    放什么
#   id               取件编号，主键，由 new_task_id 生成
#   question         用户的原问题
#   status           running / waiting_confirm / done / failed，刚建好时是 running
#   report           写好的报告
#   error            失败的原因
#   created_at       提交时间
#
# 每一列你要决定两件事：
#   ① 用什么类型、多长？（String(n) 还是 Text；最长的 status 有几个字母，数一下）
#   ② 能不能为空？想一想任务【刚提交】的那一刻，哪几列还没有东西可放
#
# 提示：
#   - 照着上面 Message、UserMemory 的写法，可以为空的列怎么写，Message 里有例子
#   - 默认值有两种：server_default=... 由数据库填（created_at 用的就是它）；
#     default=... 由 Python 填，可以给一个值，也可以给一个函数名（不加括号，每建一行就调用一次）
#
# 测试：uv run pytest tests/test_research_task.py -x
class ResearchTask(Base):
    __tablename__ = "research_tasks"
    id: Mapped[str] = mapped_column(primary_key=True, default=new_task_id)
    question: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), default="running")
    report: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    idempotency_key: Mapped[str | None] = mapped_column(
        String(100), unique=True, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
