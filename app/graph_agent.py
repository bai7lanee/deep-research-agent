"""D5：用 LangGraph 实现的 Agent。和 agent_core.py 的手写版做同一件事，换一种写法。

    手写版：流程写在一个 for 循环里（"厨师脑子里的流程"）
    图版：  流程画成一张图（"墙上的流程图"），托盘 State 在工位之间流转

          ┌──(没有纸条)──────────────────→ END
START → llm ──(有纸条)──→ tools ──(步数没用完)──→ 回到 llm
                                └──(步数用完)──→ fallback → END

复用：tool_schema、run_tool、classify_status、assistant_to_dict、ToolLog、AgentRun 全部从 agent_core 拿，
      所以 D3 的注册表、容错、降级原样生效；返回值还是 AgentRun，save_run 和 /chat 不用改。

测试：    uv run pytest tests/test_graph.py -x      （和手写版"对拍"，不花钱）
真实试跑：uv run python -m app.graph_agent "现在几点？顺便算一下 23*47"
"""

import operator
import time
from typing import Annotated, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from openai import AsyncOpenAI

from app.agent_core import (
    FALLBACK_HINT,
    FALLBACK_NOTE,
    SYSTEM_PROMPT,
    AgentRun,
    LlmLog,
    ToolLog,
    assistant_to_dict,
    classify_status,
    make_llm_log,
    run_tool,
    tool_schema,
)
from app.memory import REMEMBER_TOOL, MemoryStore, run_remember, user_of  # noqa: F401  D6-5：run_remember 给 tools_node 用
from app.tools import TOOLS


# ═══════════════════════ 第 1 部分：托盘（State） ═══════════════════════


class AgentState(TypedDict):
    """托盘上的六格。

      messages   整本对话记录（list[dict]），新消息【追加】到后面
      tool_logs  工具日志（dict[str, ToolLog]，key 是纸条编号），新日志【合并】进来
      steps      已经问过几次 LLM（int），新值直接【覆盖】
      summary    （D6-4）前情提要：messages[1:summarized] 压出来的摘要（str），【覆盖】
      summarized （D6-4）书签：messages[summarized:] 是窗口，原文交给 LLM（int），【覆盖】
      llm_logs   （D8）每问一次 LLM 一张记账单（list[LlmLog]），【追加】。和 messages 一样跨轮累积，
                 所以一轮的账要用 this_turn 按"开跑前有几张"切出来

    写法：  格子名: Annotated[类型, 放法]     （覆盖的格子不用 Annotated，直接写类型）
    放法：  operator.add（列表相加）、operator.or_（字典合并）
    """

    messages: Annotated[list[dict], operator.add]
    tool_logs: Annotated[dict[str, ToolLog], operator.or_]
    steps: int
    summary: str
    summarized: int
    llm_logs: Annotated[list[LlmLog], operator.add]


# ═══════════════════════ 第 1.5 部分：滑动窗口（D6-3） ═══════════════════════


WINDOW_SIZE = 20  # 交给 LLM 时，除了 system，最多再带几条消息


def window(messages: list[dict], n: int) -> list[dict]:
    """D6-3（你来写）：从托盘的整本 messages 里"复印"出交给 LLM 的那一份。托盘本身一条都不动。

    规矩：
      ① 第 0 条 system 永远带上
      ② 其余部分只带最近 n 条（所以结果最多 n + 1 条）
      ③ system 后面的第一条不能是 tool 回执：起点往后挪，扔掉孤儿回执（检查题 3 的结论）
      ④ （D6-3 第二步，你来加）托盘里最后一条 user（这一轮的问题）必须在窗口里：
         最近 n 条里已经有它 → 什么都不加；没有 → 把它钉在 system 后面。所以结果最多 n + 2 条

    提示：
      - 先把 system 和"其余部分"分开，再从其余部分里取最后 n 条（切片取最后几个元素怎么写？）
      - 挪起点：开头那条是 tool 就去掉，直到开头不是 tool（或者去光了）为止
      - 不要改传进来的列表（它就是托盘里那一份），用切片和 + 造新列表
      - ④：从后往前找最后一条 user，记下标（检查题 4）。用下标判断它在不在窗口里，比按内容比较可靠
      - ④：托盘可能只有 system、一条 user 都没有（测试会试），这时候怎么办？
    """
    others = messages[1:]
    tail = others[-n:]
    while tail and tail[0]["role"] == "tool":
        tail = tail[1:]

    # 找不到 user 时用 1 保底：托盘 [1] 一定是第一条 user（turn_input 保证）
    last_user = 1
    for i in range(len(messages) - 1, 0, -1):
        if messages[i]["role"] == "user":
            last_user = i
            break
    if last_user >= len(messages) - len(tail):
        return [messages[0]] + tail
    return [messages[0]] + [messages[last_user]] + tail


# ═══════════════════════ 第 1.6 部分：摘要压缩的切点（D6-4 第 1 步） ═══════════════════════


SUMMARY_BATCH = 10  # K：书签之后攒够 n + K 条，就把最老的 K 条压进摘要


def compress_cut(messages: list[dict], summarized: int, n: int, k: int) -> int | None:
    """判断要不要压缩；要压，就返回新书签的位置，不压返回 None。

    messages    托盘里整本 messages（[0] 是 system）
    summarized  书签：messages[1:summarized] 已经压进了摘要，messages[summarized:] 是窗口（原文交给 LLM）
    n, k        窗口平时 n 条，攒到 n + k 条才压一次

    规矩：
      ① 书签之后不到 n + k 条 → 不压，返回 None
      ② 够了 → 切点 = 书签 + k（最老的 k 条压进摘要）
      ③ 切点不能落在 tool 回执上（检查题 3）：往后挪，让回执和它的纸条一起进摘要
      ④ （真机验收后加，Claude 写）问和答不能拆开：切点优先往后挪到下一条 user 上，
         这样每一轮的"问 + 纸条 + 回执 + 回答"整轮进摘要，摘要员不会看到问题却看不到回答。
         后面没有 user（一轮里正在连着调工具）→ 退回规矩 ③，只跳过回执。
         这时摘要员确实看不到回答，但这一轮本来就还没结束，下次压缩时回答会跟着进来，滚动摘要会补上。
         代价：一次可能压掉不止 k 条，窗口会比 n 条少（真机验收第 4 轮：切点 8 → 11，窗口只剩 1 条）。

    提示：
      - 窗口有几条，用 len(messages) 和书签怎么算？
      - 挪切点和 D6-3 去孤儿是一个套路，但这里挪的是一个下标，不是切列表；别挪出 messages 的末尾
      - 只算下标，不改 messages，也不在这里问 LLM（压缩的事下一步再接）
    """
    length_window = len(messages) - summarized
    if length_window < n + k:
        return None
    new_summarized = summarized + k

    # 规矩 ④（Claude 写）：优先切在下一条 user 上，问和答整轮进摘要
    for i in range(new_summarized, len(messages)):
        if messages[i]["role"] == "user":
            return i

    # 后面没有 user：退回规矩 ③，只跳过回执
    while new_summarized < len(messages) and messages[new_summarized]["role"] == "tool":
        new_summarized += 1
    return new_summarized


# ═══════════════════════ 第 1.7 部分：拼出交给 LLM 的那一份（D6-4 第 2 步） ═══════════════════════


# 真机验收后改过：①说明摘要只是背景，和后面原文冲突时以原文为准；②别模仿摘要的格式来回答（第 4 轮就照抄了摘要的标题和列表）
MEMORY_PREFIX = "关于这位用户，你在之前的对话里记住了这些（长期记忆）：\n"

SUMMARY_PREFIX = (
    "以下是更早对话的摘要，只作背景参考（那些消息已经压缩，不再逐条给出）。"
    "如果摘要和后面的原文对话有出入，以原文为准。回答用户时照常直接回答，不要模仿摘要的写法：\n"
)


def context(
    messages: list[dict],
    summary: str,
    summarized: int,
    memories: list[str] | None = None,
) -> list[dict]:
    """从托盘拼出交给 LLM 的那一份，托盘一条都不动。

    结果的样子：
      [ system（有摘要时，把 SUMMARY_PREFIX + 摘要接在 system 的 content 后面，中间空一行 "\n\n"）,
        钉住的问题（最后一条 user 在书签之前、被压进摘要了，才钉；否则不加）,
        messages[summarized:] ]

    为什么摘要接进 system，而不是单独再放一条 system？
      有的模型接口对"中间夹着第二条 system"支持得不好，合并进第一条最稳。效果一样：都是临时拼的，不进托盘。

    D6-5（你来加）：memories 是这个用户的长期记忆（一个字符串列表），也临时接进 system 的 content：
      system 原文
      + "\n\n" + MEMORY_PREFIX + 每条记忆一行，行首 "- "（多条之间用 "\n" 连起来）   ← 有记忆才接
      + "\n\n" + SUMMARY_PREFIX + 摘要                                               ← 有摘要才接
      记忆在摘要前面：先说"你是谁、要什么"，再说"之前聊了什么"。
      例子：memories=["用户叫小明", "回答要简短"]、summary="" →
        "sys\n\n关于这位用户…（长期记忆）：\n- 用户叫小明\n- 回答要简短"

    D6-3 的规矩还剩哪些（检查题 3）：
      ② 最近 n 条 → 不要了，窗口从书签开始，大小由 compress_cut 管
      ③ 扔孤儿回执 → 不要了，compress_cut 保证书签不落在回执上（初始书签 1 是 user）
      ④ 钉住这一轮的问题 → 还要：摘要会把原话压模糊，这一轮的问题要原文

    提示：
      - 坑：system 是托盘里那条消息（一个字典）。直接改它的 "content"，等于改了托盘！
        要造一个新字典：{"role": "system", "content": 拼好的文字}
      - 找最后一条 user 的下标：你 D6-3 window() 里写过
      - 摘要是空字符串 "" 时，不要接任何东西（system 原样）
    """
    system_message = {"role": "system", "content": messages[0]["content"]}

    if memories:
        system_message["content"] += "\n\n" + MEMORY_PREFIX
        system_message["content"] += "\n".join("- " + fact for fact in memories)

    if summary:
        system_message["content"] += "\n\n" + SUMMARY_PREFIX + summary

    last_user = None  # 这一轮的问题（最后一条 user）的下标；None = 托盘里没有 user
    for i in range(len(messages) - 1, 0, -1):
        if messages[i]["role"] == "user":
            last_user = i
            break
    if last_user is not None and last_user < summarized:
        return [system_message] + [messages[last_user]] + messages[summarized:]
    return [system_message] + messages[summarized:]


# ═══════════════════════ 第 1.8 部分：摘要员（D6-4 第 2 步，脚手架） ═══════════════════════


# 真机验收后改过：原来的"保留还没完成的任务"让摘要员把"只看到问题、没看到回答"写成了"尚未回应，待处理"。
# 现在告诉它：你看到的只是一段，后面还有；只记发生过的事，不下"没回答"的结论。
SUMMARY_SYSTEM_PROMPT = (
    "你是对话摘要员。把【旧摘要】和【新增对话】合并成一份新的摘要，供助手以后回顾。"
    "注意：【新增对话】只是整段对话里被归档的一段，后面还有内容没有给你看；"
    "在这一段里没看到回答，不代表没有回答，不要写“尚未回应”“待处理”之类的判断，只记录这一段里确实发生的事。"
    "要求：保留用户的身份、偏好和要求；保留已经确认的结论、数字和查到的关键事实；"
    "保留用户明确交代、以后还要继续做的事；去掉寒暄和工具调用的过程细节。"
    "用中文写成一段连续的文字，不要标题和列表，不超过 300 字，只输出摘要本身。"
)
SUMMARY_TOOL_CHARS = 1000  # 一条工具结果最多带多少字给摘要员（网页搜索结果可能很长）


def _as_text(m: dict) -> str:
    """把一条消息翻成摘要员读得懂的一行文字。只挑要紧的字段，reasoning_content 不要。"""
    role = m["role"]
    if role == "user":
        return f"用户：{m['content']}"
    if role == "assistant":
        lines = []
        if m.get("content"):
            lines.append(f"助手：{m['content']}")
        for c in m.get("tool_calls", []):
            lines.append(
                f"助手调用工具 {c['function']['name']}({c['function']['arguments']})"
            )
        return "\n".join(lines)
    if role == "tool":
        return f"工具结果：{(m['content'] or '')[:SUMMARY_TOOL_CHARS]}"
    return ""


async def summarize(
    client: AsyncOpenAI,
    model: str,
    old_summary: str,
    messages: list[dict],
    logs: list[LlmLog] | None = None,
) -> str:
    """滚动摘要：新摘要 = LLM(旧摘要 + 这一段消息)。单独问一次 LLM，不带工具清单，不算进 steps。

    messages 是要压进摘要的那一段，也就是 messages[旧书签:新书签]。
    LLM 万一返回空，就保留旧摘要（宁可旧一点，也不能把记忆弄丢）。
    """
    text = "\n".join(t for t in (_as_text(m) for m in messages) if t)
    start = time.perf_counter()
    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"【旧摘要】\n{old_summary or '（无）'}\n\n【新增对话】\n{text}",
            },
        ],
    )
    if logs is not None:  # D8：摘要也花钱，记一张账（logs 是调用方递进来的本子）
        logs.append(make_llm_log("summary", resp, start))
    new = resp.choices[0].message.content
    return new.strip() if new else old_summary


# ═══════════════════════ 第 2 部分：工位、分拣员、连线 ═══════════════════════


def build_graph(
    client: AsyncOpenAI,
    model: str,
    max_steps: int,
    checkpointer=None,
    window_size: int = WINDOW_SIZE,
    summary_batch: int = SUMMARY_BATCH,
    memory: MemoryStore | None = None,
):
    """造一张图并 compile 成可以运行的 app。

    为什么工位都写在这个函数【里面】？
      工位要用到 client、model、max_steps，但 LangGraph 调用工位时只会递给它一个托盘（state）。
      写在里面的函数可以直接用外层函数的变量 —— 相当于开工前先给每个工位配好工具，
      之后谁来干活都不用再递一次。（这叫"闭包"，和 D1 的依赖注入是同一个目的：工具从外面给进来。）

    window_size、summary_batch：D6-4 里就是 compress_cut 的 n 和 k（窗口平时 n 条，攒到 n+k 条压一次）。
    托盘照旧整本保留，交给 LLM 的是 context(...) 拼出来的那一份。
    memory：D6-5 的档案柜（MemoryStore）。None = 不开长期记忆（单元测试、对拍、命令行试跑都不传）。
      传了就多给 LLM 一个 remember 工具。工位用 user_of(config) 拿到这次请求的 user_id。

    工位的规矩：收到 state（托盘，像字典一样用 state["格子名"] 读），
               返回一个 dict（改单），只写【要改的格子】和【新的东西】，不要把整个托盘交回去。
    """
    tools = [tool_schema(t) for t in TOOLS.values()]  # 工具清单（菜单），和手写版一样
    if memory is not None:
        tools.append(tool_schema(REMEMBER_TOOL))  # D6-5：开了长期记忆才给 remember

    async def llm_node(state: AgentState, config: RunnableConfig) -> dict:
        """问一次 LLM（带工具清单），把回复追加进 messages，steps 加 1。

        TODO（D6-4 第 2 步，你来改）：
          1. 读出 messages、摘要、书签（老存档里可能没有后两格，用什么读？默认值各是什么？）
          2. compress_cut(messages, 书签, window_size, summary_batch)：要不要压？
          3. 要压：新摘要 = await summarize(client, model, 旧摘要, 被压的那一段)；书签挪到切点
             （被压的那一段是从哪到哪？用下标写出来）
          4. 用【局部变量】里的摘要和书签拼 context(...) 交给 LLM（工位看不到自己的改单，不能再读 state）
          5. 改单：新回复和 steps 照旧；压了的话，再加上 summary 和 summarized 两格

        TODO（D6-5，你来改）：拼 context 之前读出这个用户的记忆，作为第 4 个参数交给 context。
          user_id = user_of(config)；memory 是 None（没开长期记忆）时就当没有记忆（空列表）。
        """
        messages = state["messages"]
        summary = state.get("summary", "")
        summarized = state.get("summarized", 1)

        user_id = user_of(config)
        if memory is not None:
            memories = await memory.load(user_id)
        else:
            memories = []

        llm_logs: list[LlmLog] = []  # D8：这一步的记账单（可能有摘要 + 正式提问两张）
        cut = compress_cut(messages, summarized, window_size, summary_batch)
        if cut is not None:
            summary = await summarize(
                client, model, summary, messages[summarized:cut], logs=llm_logs
            )
            summarized = cut

        start = time.perf_counter()
        resp = await client.chat.completions.create(
            model=model,
            messages=context(messages, summary, summarized, memories),
            tools=tools,
        )
        llm_logs.append(make_llm_log("llm", resp, start))
        msg = [assistant_to_dict(resp.choices[0].message)]
        steps = state["steps"] + 1
        if cut is not None:
            return {
                "messages": msg,
                "steps": steps,
                "summary": summary,
                "summarized": summarized,
                "llm_logs": llm_logs,
            }
        return {"messages": msg, "steps": steps, "llm_logs": llm_logs}

    async def tools_node(state: AgentState, config: RunnableConfig) -> dict:
        """执行最后一条消息里的所有纸条，每张纸条：计时、run_tool、做 ToolLog、做一条 tool 消息。

        TODO（D6-5，你来改）：纸条是 remember、而且开了长期记忆（memory 不是 None）时，
          不走 run_tool，改成 await run_remember(memory, user_of(config), 参数)。其余照旧（计时、ToolLog、tool 消息都一样）。
        """
        messages = []
        tool_logs = {}
        for call in state["messages"][-1]["tool_calls"]:
            tool_name = call["function"]["name"]
            tool_args = call["function"]["arguments"]

            start = time.perf_counter()
            if tool_name == "remember" and memory is not None:
                result = await run_remember(memory, user_of(config), tool_args)
            else:
                result = await run_tool(tool_name, tool_args)

            end = time.perf_counter()
            tool_log = ToolLog(
                llm_call_id=call["id"],
                tool_name=tool_name,
                arguments=tool_args,
                result=result,
                status=classify_status(result),
                duration_ms=int((end - start) * 1000),
            )

            tool_logs[call["id"]] = tool_log
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": result}
            )
        return {"messages": messages, "tool_logs": tool_logs}

    async def fallback_node(state: AgentState, config: RunnableConfig) -> dict:
        """保险丝断了。临时拼上兜底提示 FALLBACK_HINT（一条 user 消息），再问一次 LLM（【不带】工具清单），
        回答末尾加上 FALLBACK_NOTE，作为一条 assistant 消息。

        TODO（D6-4 第 2 步，你来改）：交给 LLM 的换成 context(...) + hint。兜底这一步只拼、不压。
        TODO（D6-5，你来改）：和 llm_node 一样，把这个用户的记忆交给 context。
        """
        messages = state["messages"]
        summary = state.get("summary", "")
        summarized = state.get("summarized", 1)

        user_id = user_of(config)
        if memory is not None:
            memories = await memory.load(user_id)
        else:
            memories = []

        hint = [{"role": "user", "content": FALLBACK_HINT}]

        start = time.perf_counter()
        resp = await client.chat.completions.create(
            model=model,
            messages=context(messages, summary, summarized, memories) + hint,
        )
        log = make_llm_log("fallback", resp, start)  # D8
        # 在兜底回答的末尾加上 FALLBACK_NOTE
        final = resp.choices[0].message.content + FALLBACK_NOTE
        messages = [{"role": "assistant", "content": final}]
        return {"messages": messages, "llm_logs": [log]}

    def route_after_llm(state: AgentState) -> str:
        """分拣员 ①。llm 工位刚干完：最后一条消息有纸条 → 返回 "tools"；没有 → 返回 END。

        提示：没有纸条时，那条字典里可能根本没有 "tool_calls" 这个键（看 assistant_to_dict）。
              用 ["键"] 取会报 KeyError，用什么取不会报错？（save_run 里用过）
        """
        if not state["messages"][-1].get("tool_calls"):
            return END
        return "tools"

    def route_after_tools(state: AgentState) -> str:
        """分拣员 ②。tools 工位刚干完：步数用完 → 返回 "fallback"；没用完 → 返回 "llm"。"""
        if state["steps"] >= max_steps:
            return "fallback"
        return "llm"

    graph = StateGraph(AgentState)
    # TODO：连线。用到这几个（都是 graph 的方法）：
    #   graph.add_node("工位名", 工位函数)                          —— 把工位放上墙（三个）
    #   graph.add_edge(起点, 终点)                                  —— 普通边；START、END 是两个特殊的起点/终点
    #   graph.add_conditional_edges("工位名", 分拣函数, [可能的去向])  —— 条件边；最后的列表写分拣员可能返回的所有值
    # 工位名必须是 "llm"、"tools"、"fallback"（测试按这三个名字检查）。对照文件开头的图，一共 3 个工位 + 4 条线。
    graph.add_node("llm", llm_node)
    graph.add_node("tools", tools_node)
    graph.add_node("fallback", fallback_node)
    graph.add_edge(START, "llm")
    graph.add_edge("fallback", END)
    graph.add_conditional_edges("llm", route_after_llm, ["tools", END])
    graph.add_conditional_edges("tools", route_after_tools, ["llm", "fallback"])
    return graph.compile(checkpointer=checkpointer)


# ═══════════════════════ 脚手架：开单、取结果、试跑 ═══════════════════════


def recursion_limit(max_steps: int) -> int:
    """LangGraph 自带一根保险丝：一次运行最多经过多少个工位（默认 25），超了就抛 GraphRecursionError。
    我们的保险丝是 max_steps（问几次 LLM）。每一轮要过 llm + tools 两个工位，再加上兜底，
    所以给它留够 2 * max_steps + 余量，让【我们的】保险丝先断、走兜底出口，而不是让框架直接报错。"""
    return 2 * max_steps + 5


def initial_state(question: str) -> AgentState:
    """开单：托盘的初始样子。和手写版开头的 messages 一模一样。"""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "tool_logs": {},
        "steps": 0,
        "summary": "",  # D6-4：还没有摘要
        "summarized": 1,  # D6-4：书签在 1，什么都没压，messages[1:] 全在窗口里
        "llm_logs": [],  # D8：还没问过 LLM
    }


async def run_graph_detailed(
    question: str,
    client: AsyncOpenAI,
    model: str,
    max_steps: int = 8,
    window_size: int = WINDOW_SIZE,
) -> AgentRun:
    """和 run_agent_detailed 同样的签名、同样的返回值，所以 save_run、/chat 一行都不用改。"""
    app = build_graph(client, model, max_steps, window_size=window_size)
    final = await app.ainvoke(
        initial_state(question), {"recursion_limit": recursion_limit(max_steps)}
    )
    return AgentRun(
        answer=final["messages"][-1]["content"],
        messages=final["messages"],
        tool_logs=final["tool_logs"],
        llm_logs=final.get("llm_logs", []),
    )


async def _main() -> None:
    import sys

    from app.config import get_settings

    s = get_settings()
    client = AsyncOpenAI(api_key=s.deepseek_api_key, base_url=s.deepseek_base_url)
    question = " ".join(sys.argv[1:]) or "现在几点？顺便算一下 23*47。"
    run = await run_graph_detailed(
        question, client, s.deepseek_model, s.max_agent_steps
    )
    for log in run.tool_logs.values():
        print(
            f"[工具] {log.tool_name}({log.arguments}) {log.status} {log.duration_ms}ms -> {log.result[:100]}"
        )
    print(run.answer)


if __name__ == "__main__":
    import asyncio

    asyncio.run(_main())
