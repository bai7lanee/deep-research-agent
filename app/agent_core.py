"""Agent 核心：手写的 Tool Calling（ReAct）循环，不用框架。

工具都在 app/tools/ 里，用 @tool 装饰器自动登记进 TOOLS。这个文件只负责：
  第 1 部分  生成 Schema       tool_schema()
  第 2 部分  执行一张纸条      run_tool()
  第 3 部分  ReAct 循环        run_agent()

测试：    uv run pytest            （用假 LLM 测试，不花钱）
真实试跑：uv run python -m app.agent_core "现在几点？顺便算一下 23*47"
"""

import asyncio
import sys
import time
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI
from pydantic import ValidationError

from app.tools import TOOLS, Tool, ToolInputError
from app.tools.resilience import is_retryable
import inspect


# ═══════════════════════ 第 1 部分：生成 Schema ═══════════════════════


def tool_schema(tool: Tool) -> dict:
    """把一个工具变成 DeepSeek 要的"空白点单表格"。

    目标格式：
        {
            "type": "function",
            "function": {
                "name": ...,          # 工具名
                "description": ...,   # 给 LLM 看的说明
                "parameters": ...,    # JSON Schema
            },
        }

    提示：
      - description：参数模型的 docstring 在 tool.args_model.__doc__
      - parameters：第 2 节讲的那个方法
    """

    return {
        "type": "function",
        "function": {
            "name": tool.name,  # 工具名
            "description": tool.args_model.__doc__,  # 给 LLM 看的说明
            "parameters": tool.args_model.model_json_schema(),  # JSON Schema
        },
    }


# ═══════════════════════ 第 2 部分：执行一张纸条 ═══════════════════════


# D7：三句"下一步怎么做"（提示词，Claude 写）。run_tool 按错误的种类，在报错末尾接上其中一句。
HINT_FIX_ARGS = "请按上面的说明改好参数，再调用一次；如果用户本来就要求这样做，就不要再调用，直接向用户说明原因。"
HINT_UNAVAILABLE = "这个工具已经自动重试过几次，暂时不可用。不要再调用它：换一个合适的工具，或如实告诉用户这项服务暂时不可用。"
HINT_DONT_RETRY = "这不是参数写错导致的，改参数也解决不了。不要再用同样的方式调用它：换一个合适的工具，或如实告诉用户出了问题。"


async def run_tool(name: str, arguments: str) -> str:
    """执行一张纸条。**永远返回字符串，绝不抛异常。**

    name      —— LLM 写的工具名，例如 "calculator"
    arguments —— LLM 写的参数，是一段 JSON 字符串，例如 '{"expression": "23*47"}'

    D7 改造：报错是写给 LLM 看的，要回答"错在哪 / 正确是什么 / 下一步怎么做"，
    并且都以"错误"开头（persistence 靠这个开头判断 status）。分四类：

      1. name 不在 TOOLS 里 → 说出它写的名字和所有可用的工具名，让它从中重选
      2. 参数没通过验收（ValidationError）→ 不要把 pydantic 的原文（英文、type=、网址）直接丢给 LLM：
           - JSON 本身坏了：e.errors() 里 type 为 "json_invalid"
           - 字段问题：从 e.errors() 取出 loc（哪个字段）和 msg/type（缺了、类型不对……）
           - 附上这个工具要的字段名（tool.args_model.model_fields），最后接 HINT_FIX_ARGS
      3. 工具执行时出错，按异常种类分三桶：
           a. ToolInputError（工具说"输入不行"）→ 原样转述它的话 + HINT_FIX_ARGS
           b. is_retryable(e) 为真（已经重试过的临时故障）→ 说明出错原因 + HINT_UNAVAILABLE
           c. 其他所有异常（401、第三方库的 ValueError、代码 bug……）→ 说明出错原因 + HINT_DONT_RETRY
         b、c 也要带上 str(e)，让 LLM 能如实转告用户。

    全都正常，就返回工具函数的结果。
    """
    if name not in TOOLS:
        return f"错误：工具{name}不存在，可用的有 {list(TOOLS)}，下一步根据现有的工具进行调用"
    tool = TOOLS[name]

    try:
        args = tool.args_model.model_validate_json(arguments)
    except ValidationError as e:
        errors = e.errors()
        field_names = list(tool.args_model.model_fields)
        if any(err["type"] == "json_invalid" for err in errors):
            return f"错误：参数不是合法的 JSON。这个工具的字段有：{field_names}\n{HINT_FIX_ARGS}"

        lines = ["错误：参数没有通过检查："]
        for err in errors:
            field = ".".join(
                str(x) for x in err["loc"]
            )  # ('items', 2, 'name') → 'items.2.name'
            if err["type"] == "missing":
                lines.append(f"- 缺少字段 {field}")
            else:
                lines.append(f"- 字段 {field} 的值不对：{err['msg']}")
        lines.append(f"这个工具的字段有：{field_names}")
        lines.append(HINT_FIX_ARGS)
        return "\n".join(lines)

    try:
        if inspect.iscoroutinefunction(
            tool.func
        ):  # 这个函数是不是用 async def 定义的？ 是就返回 True
            return await tool.func(args)
        return await asyncio.to_thread(tool.func, args)
    except ToolInputError as e:
        return f"错误：输入有问题：{e}\n{HINT_FIX_ARGS}"
    except Exception as e:
        if is_retryable(e):
            return f"错误：工具暂时不可用：{e}\n{HINT_UNAVAILABLE}"
        return f"错误：工具执行时出错：{e}\n{HINT_DONT_RETRY}"


# ═══════════════════════ 第 3 部分：ReAct 循环 ═══════════════════════


# ── D4：一轮对话的"完整记录"（脚手架）。厨师做完菜交出这张单子，记账员 save_run 照着它落库。──


@dataclass
class ToolLog:
    """一次工具调用的日志，对应 tool_calls 表的一行（message_id 由 save_run 落库时再填）。"""

    llm_call_id: str  # LLM 给这张纸条的编号 call_xxx
    tool_name: str
    arguments: str  # LLM 写的原始 JSON 字符串
    result: str  # run_tool 返回的文字
    status: str  # "ok" / "error" / "degraded"，由 classify_status 判断
    duration_ms: int  # 耗时（毫秒）


@dataclass
class LlmLog:
    """D8：问一次 LLM 的记账单（脚手架，Claude 写）。评测用它算 token、成本和 LLM 耗时。

    node 是谁问的："llm"（ReAct 的一步）、"summary"（D6-4 摘要员）、"fallback"（兜底）。
    token 数来自返回值里的 resp.usage；假 LLM 没有 usage，就都记 0。
    cache_hit_tokens：输入里命中 DeepSeek 上下文缓存的部分（和前一次请求开头相同的那一段），单价更便宜。
    """

    node: str
    prompt_tokens: int  # 输入 token（整本 messages + 工具清单）
    completion_tokens: int  # 输出 token（含思考过程）
    cache_hit_tokens: int  # 输入里命中缓存的部分，已经包含在 prompt_tokens 里
    duration_ms: int  # 这一次请求的耗时（毫秒）


def make_llm_log(node: str, resp: Any, start: float) -> LlmLog:
    """从 LLM 的返回值里抄出 token 数，配上耗时，做成一张 LlmLog。start 是 time.perf_counter() 的读数。"""
    usage = getattr(resp, "usage", None)

    def count(name: str) -> int:
        return int(getattr(usage, name, 0) or 0)

    return LlmLog(
        node=node,
        prompt_tokens=count("prompt_tokens"),
        completion_tokens=count("completion_tokens"),
        cache_hit_tokens=count("prompt_cache_hit_tokens"),  # DeepSeek 专有字段，别家没有就是 0
        duration_ms=int((time.perf_counter() - start) * 1000),
    )


@dataclass
class AgentRun:
    """run_agent_detailed 的返回值。"""

    answer: str  # 最终给用户的回答
    messages: list[dict]  # 整本 messages（第 0 条是 system）
    tool_logs: dict[str, ToolLog] = field(
        default_factory=dict
    )  # key = llm_call_id，方便 save_run 按纸条编号查
    llm_logs: list[LlmLog] = field(
        default_factory=list
    )  # D8：按时间顺序，每问一次 LLM 一张。手写版不记，留空


def classify_status(result: str) -> str:
    """TODO（D4·你来写）：根据 run_tool 返回的文字判断状态，返回 "ok" / "error" / "degraded" 之一。

    提示：两个特征开头分别在哪里拼出来的？run_tool 里的错误、search_tidb_docs 里的降级。
    字符串有个方法可以判断"是不是以某段文字开头"。
    """
    if result.startswith("错误"):
        return "error"
    if result.startswith("（降级）"):
        return "degraded"
    return "ok"


# D9-0 提示词实验：只改这一个变量（来源规则），其余一概不动，和 D8 基线（p0）比。
# p0（D8 基线）："你是一个乐于助人的助手。需要计算或查询时间时，请调用工具，不要自己编。"
# p1 的三条规则来自产品决定 (b)：先查文档；文档没有要先说明；网络内容标注来源。规则 5 是 p0 原样保留的。
SYSTEM_PROMPT_VERSION = "p1"
SYSTEM_PROMPT = (
    "你是 TiDB 文档助手，用户是使用 TiDB 的开发者和运维人员。用户最怕拿到错误的答案，"
    "所以回答时要让他分得清每条信息来自哪里。请遵守以下规则：\n"
    "1. 先查文档：问题和 TiDB（包括 TiKV、PD、TiFlash、TiCDC、BR 等组件和工具）的概念、用法、配置、报错有关时，"
    "先用 search_tidb_docs 查官方文档，再决定要不要上网。TiDB 的新闻、最新动态等实时信息，"
    "以及明显与 TiDB 无关的问题（其他数据库、通用技术、新闻等），可以直接用 web_search。\n"
    "2. 文档里没有，先说明：检索到的片段回答不了问题，或只回答了一部分时，回答的第一句先写明"
    "「TiDB 官方文档中没有找到……」（只缺一部分就说清缺的是哪一部分）。不要把相关但不对题的片段当成答案。"
    "用 web_search 回答与 TiDB 无关的问题时，第一句说明「这个问题不在 TiDB 官方文档的范围内」。\n"
    "3. 网络内容要标注：来自 web_search 的内容，要写明「以下内容来自网络搜索，不是 TiDB 官方文档」，"
    "并附上来源网址；不要把网络内容说成官方文档的结论。来自文档的内容照常用 [编号] 标注引用。\n"
    "4. 文档能回答的问题，直接依据文档回答，不要加「文档中没有找到」之类的说明。\n"
    "5. 需要计算或查询时间时，请调用工具，不要自己编。"
)
FALLBACK_HINT = "工具调用步数已用完。请不要再调用工具，根据上面已经拿到的信息直接回答用户；信息不够就如实说明。"
# 兜底提醒由【代码】加在回答末尾，不靠 prompt（D2 待办）。prompt 只是请求，这句话必须保证出现。
FALLBACK_NOTE = "\n\n（提示：工具调用步数已用完，以上回答可能不完整。）"


def assistant_to_dict(msg: Any) -> dict:
    """把 LLM 的回复对象转成能追加进 messages 的字典。"""
    d: dict = {"role": "assistant", "content": msg.content}
    if msg.tool_calls:
        d["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {
                    "name": c.function.name,
                    "arguments": c.function.arguments,
                },
            }
            for c in msg.tool_calls
        ]
    reasoning = getattr(msg, "reasoning_content", None)  # DeepSeek 思考模式下要原样交回
    if reasoning:
        d["reasoning_content"] = reasoning
    return d


async def run_agent_detailed(
    question: str, client: AsyncOpenAI, model: str, max_steps: int = 8
) -> AgentRun:
    """ReAct 循环。返回完整记录 AgentRun（回答 + 整本 messages + 工具日志）。

    - 每次调用工具都计时，连同状态（classify_status）做成 ToolLog，存进 tool_logs[纸条编号]（D4）
    - 保险丝断了走兜底：兜底提示只临时拼给 LLM，不进 messages；
      兜底回答（末尾加 FALLBACK_NOTE）作为一条 assistant 消息追加进 messages（D4、D5 遗留 A）
    """
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    tools = [tool_schema(t) for t in TOOLS.values()]

    tool_logs = {}
    for step in range(max_steps):
        resp = await client.chat.completions.create(
            model=model, messages=messages, tools=tools
        )
        msg = resp.choices[0].message
        messages.append(assistant_to_dict(msg))

        if not msg.tool_calls:
            # 没有纸条了，直接返回 LLM 的回答
            return AgentRun(msg.content, messages, tool_logs)

        for call in msg.tool_calls:
            tool_name = call.function.name
            tool_args = call.function.arguments

            start = time.perf_counter()
            result = await run_tool(tool_name, tool_args)
            end = time.perf_counter()
            tool_log = ToolLog(
                llm_call_id=call.id,
                tool_name=tool_name,
                arguments=tool_args,
                result=result,
                status=classify_status(result),
                duration_ms=int((end - start) * 1000),
            )

            tool_logs[call.id] = tool_log

            print(f"[Step {step + 1}] 调用工具 {tool_name}({tool_args}) -> {result}")
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": result}
            )

    # 保险丝断了，临时拼上兜底提示，再问一次 LLM
    hint = [{"role": "user", "content": FALLBACK_HINT}]
    resp = await client.chat.completions.create(model=model, messages=messages + hint)
    # 在兜底回答的末尾加上 FALLBACK_NOTE
    final = resp.choices[0].message.content + FALLBACK_NOTE
    messages.append({"role": "assistant", "content": final})
    return AgentRun(answer=final, messages=messages, tool_logs=tool_logs)


async def run_agent(
    question: str, client: AsyncOpenAI, model: str, max_steps: int = 8
) -> str:
    """（脚手架）只要回答、不要记录时用这个。D2 的测试和命令行试跑都走这里。"""
    run = await run_agent_detailed(question, client, model, max_steps)
    return run.answer


# ═══════════════════════ 真实试跑入口 ═══════════════════════


async def _main() -> None:
    from app.config import get_settings

    s = get_settings()
    client = AsyncOpenAI(api_key=s.deepseek_api_key, base_url=s.deepseek_base_url)
    question = " ".join(sys.argv[1:]) or "现在几点？顺便算一下 23*47。"
    print(await run_agent(question, client, s.deepseek_model, s.max_agent_steps))


if __name__ == "__main__":
    asyncio.run(_main())
