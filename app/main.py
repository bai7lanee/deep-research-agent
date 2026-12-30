from collections.abc import AsyncIterable
from contextlib import asynccontextmanager
from typing import Annotated
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.responses import FileResponse
from langgraph.types import Command
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from app.checkpoint import open_checkpointer
from app.config import Settings, get_settings
from app.db import SessionDep, SessionmakerDep, get_sessionmaker
from app.llm import (
    AgentDep,
    ResearchGraphDep,
    StreamAgentDep,
    get_client,
    get_research_graph,
)
from app.models import Conversation, ResearchTask
from app.persistence import save_run
from app.research_confirm import parse_reply
from app.research_graph import initial_research_state
from app.research_tasks import (
    BACKGROUND,
    read_plan,
    resume_unfinished,
    run_task,
    start_background,
    stop_background,
)
from app.schemas import (
    ChatRequest,
    ChatResponse,
    ConfirmRequest,
    ResearchRequest,
    ResearchStatus,
    ResearchSubmitted,
)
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
        # D12 第 9 步：开门时，把上次断掉的研究任务交给后间接着跑（不等它们跑完）
        await resume_unfinished(
            get_research_graph(get_client(), checkpointer), get_sessionmaker()
        )
        if BACKGROUND:
            print(f"[启动] 接着跑上次断掉的 {len(BACKGROUND)} 个研究任务")
        yield
        # 关门时：先让后间停手，再断开存档员。小票留在 running，下次开门接着跑
        await stop_background()


app = FastAPI(title="DeepResearch Agent", lifespan=lifespan)


@app.get("/health")
async def health(settings: Annotated[Settings, Depends(get_settings)]):
    return {"status": "ok", "model": settings.deepseek_model}


async def get_conversation_id(req: ChatRequest, session: SessionDep) -> int:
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


ConversationIdDep = Annotated[int, Depends(get_conversation_id)]


@app.post("/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    agent: AgentDep,
    session: SessionDep,
    conversation_id: ConversationIdDep,
):
    """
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

    run = await agent(req.message, str(conversation_id), req.user_id)
    await save_run(session, run, conversation_id)
    return ChatResponse(answer=run.answer, conversation_id=conversation_id)


# ═══════════════════════ D6-1：流式接口 ═══════════════════════


@app.post("/chat/stream", response_class=EventSourceResponse)
async def chat_stream(
    req: ChatRequest,
    conversation_id: ConversationIdDep,
    agent: StreamAgentDep,
    session: SessionDep,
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
        async for kind, item in agent(req.message, str(conversation_id), req.user_id):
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


# ═══════════════════════ D6-2：前端页面 ═══════════════════════


# TODO（D6-2·你来写）：加一个 GET / 接口，把 app/static/index.html 原样送给浏览器。
#
#   提示：
#     - 文件路径：用 Path(__file__) 找到 main.py 自己所在的文件夹（app/），再拼上 "static" / "index.html"。
#       不要写死 "D:\\agent-guide\\..." —— 换台电脑、换个目录启动就找不到了。
#     - 送文件：fastapi.responses 里有一个 FileResponse(路径)，它会按后缀 .html 自动告诉浏览器"这是网页"。
#     - 这个接口不是给程序调用的 API，不该出现在 /docs 里：装饰器里加 include_in_schema=False。
#     - 写在 /chat/stream 后面就行（这里没有谁要提前用到它）。
#
#   测试：uv run pytest tests/test_frontend.py -v
@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


# ═══════════════════════ D12：研究任务 ═══════════════════════


@app.post("/research", status_code=202, response_model=ResearchSubmitted)
async def submit_research(
    req: ResearchRequest,
    session: SessionDep,
    sm: SessionmakerDep,
    graph: ResearchGraphDep,
    idempotency_key: Annotated[str | None, Header(max_length=100)] = None,
):
    """TODO（D12 第 4 步，你来写）：收下问题，发小票，把活交给后间。对照演示 d12_session_demo.py 里的 submit。

    按顺序三件事：
      ① 开一张小票 ResearchTask，写进账本
      ② 交给后间：start_background(run_task(图, 开单, 编号, 开窗口的机器))
      ③ 返回 {"id": ..., "status": ...}（牌子上写了 status_code=202，这里不用管状态码）

    四个参数：
      req      用户交来的东西，问题是 req.question
      session  前台的窗口，① 用
      sm       开窗口的机器，② 交给 run_task，它自己开窗口
      graph    编辑部的图，② 交给 run_task

    想清楚：
      - ① 最后用 flush 还是 commit？后间会用【另一个窗口】来找这张小票
      - ② 要不要写 await？
      - 开单用 initial_research_state(问题)
    """
    # TODO（D12 第 7 步 · 前半，你来写）：带了编号，就先查账本里有没有这个编号的小票
    #   有     → 直接返回原来那张的 id 和 status，不开新票，也不交给后间
    #   没有   → 往下走，开新票；开票时把 idempotency_key 一起写上（改下面那行）
    #   没带编号（None）→ 不用查，直接开新票
    #   测试：uv run pytest tests/test_research_api.py -x -k same_key
    if idempotency_key is not None:
        task = await session.scalar(
            select(ResearchTask).where(ResearchTask.idempotency_key == idempotency_key)
        )
        if task is not None:
            return {"id": task.id, "status": task.status}
    task = ResearchTask(question=req.question, idempotency_key=idempotency_key)
    session.add(task)
    # TODO（D12 第 7 步 · 后半，你来写）：两个请求同时到，都没查到，都来开票 → 后盖章的那个会抛 IntegrityError
    #   接住它，做三件事：① await session.rollback()  ② 再查一次账本  ③ 返回查到的那张
    #   测试：uv run pytest tests/test_research_api.py -x -k race
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        existing_task = await session.scalar(
            select(ResearchTask).where(ResearchTask.idempotency_key == idempotency_key)
        )
        return {"id": existing_task.id, "status": existing_task.status}

    start_background(run_task(graph, initial_research_state(req.question), task.id, sm))
    return {"id": task.id, "status": task.status}


@app.get("/research/{task_id}", response_model=ResearchStatus)
async def get_research(task_id: str, session: SessionDep, graph: ResearchGraphDep):
    """TODO（D12 第 5 步，你来写）：凭编号查账本。

    task_id 是从网址里来的：请求 GET /research/abc，这里拿到的就是 "abc"。

      找到了    → 直接 return 这张小票（FastAPI 会按 ResearchStatus 挑出那四列）
      没找到    → 404，detail 写 f"研究任务 {task_id} 不存在"

    提示：上面的 get_conversation_id 里，两件事都写过（查一行、404）。
    """
    task = await session.get(ResearchTask, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"研究任务 {task_id} 不存在")
    # （Claude 加）停下来等确认时，把计划也给用户看，否则他不知道在确认什么
    plan = None
    if task.status == "waiting_confirm":
        plan = await read_plan(graph, task_id)
    return ResearchStatus(
        id=task.id,
        status=task.status,
        report=task.report,
        error=task.error,
        plan=plan,
    )


@app.post(
    "/research/{task_id}/confirm", status_code=202, response_model=ResearchSubmitted
)
async def confirm_research(
    task_id: str,
    req: ConfirmRequest,
    session: SessionDep,
    sm: SessionmakerDep,
    graph: ResearchGraphDep,
):
    """TODO（D12 第 6 步，你来写）：用户确认计划，让图接着跑。分两半写，前半绿了再写后半。"""

    # ── 前半：拦住不该确认的 ─────────────────────────────────
    #   ① 没有这张小票             → 404（和 get_research 一样）
    #   ② 小票不是 waiting_confirm → 409，detail 写 f"现在是 {小票的状态}，不需要确认"
    #   测试：uv run pytest tests/test_research_api.py -x -k guard
    task = await session.get(ResearchTask, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"研究任务 {task_id} 不存在")
    if task.status != "waiting_confirm":
        raise HTTPException(status_code=409, detail=f"现在是 {task.status}，不需要确认")

    # ── 后半：确认，接着跑 ───────────────────────────────────
    #   ③ 看懂用户的答复：计划用 read_plan(graph, task_id) 读出来（要 await），再交给 D11 的 parse_reply。
    #      它看不懂时会抛 ValueError → 接住，换成 422，detail 写 str(e)
    #   ④ 账本改回 running，commit
    #   ⑤ 交给后间：和 submit_research 一样，只是开单换成 Command(resume=答复)
    #   ⑥ 返回 id 和 status，和 submit_research 一样
    #   测试：uv run pytest tests/test_research_api.py -x -k confirm
    plan = await read_plan(graph, task_id)
    try:
        reply = parse_reply(req.reply, plan)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    # TODO（D12 第 8 步，你来写）：连点两次"确认"，两个请求都看到 waiting_confirm，都放行，图会跑两遍
    #   把下面这行 task.status = "running" 换成"带条件的更新"：看和改一口气做完
    #     改到 0 行 → 来晚了，409（detail 自己写一句用户看得懂的）
    #     改到 1 行 → 往下走：commit，交给后间
    #   测试：uv run pytest tests/test_research_api.py -x -k double
    result = await session.execute(
        update(ResearchTask)
        .where(ResearchTask.id == task_id, ResearchTask.status == "waiting_confirm")
        .values(status="running")
    )
    if result.rowcount == 0:
        raise HTTPException(
            status_code=409, detail=f"已经确认过了，不用再点: {task.id}"
        )
    await session.commit()
    start_background(run_task(graph, Command(resume=reply), task.id, sm))
    return {"id": task.id, "status": task.status}
