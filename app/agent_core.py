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

from app.tools import TOOLS, Tool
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
                    "name": tool.name,          # 工具名
                    "description": tool.args_model.__doc__,   # 给 LLM 看的说明
                    "parameters": tool.args_model.model_json_schema(),    # JSON Schema
                },
            }


# ═══════════════════════ 第 2 部分：执行一张纸条 ═══════════════════════


async def run_tool(name: str, arguments: str) -> str:
    """执行一张纸条。**永远返回字符串，绝不抛异常。**

    name      —— LLM 写的工具名，例如 "calculator"
    arguments —— LLM 写的参数，是一段 JSON 字符串，例如 '{"expression": "23*47"}'

    要处理三种出错情况，都返回以 "错误：" 开头、说清楚错在哪的文字：
      1. name 不在 TOOLS 里（LLM 编了一个不存在的工具）
      2. 参数没通过验收：用 args_model.model_validate_json(arguments)，
         捕获 ValidationError（JSON 格式坏掉也会抛这个）
      3. 工具函数执行时出错（比如 1/0）：捕获 Exception

    全都正常，就返回工具函数的结果。
    """
    if name not in TOOLS:
        return f"错误：工具{name}不存在，可用的有 {list(TOOLS)}"
    tool = TOOLS[name]

    try:
        
        args = tool.args_model.model_validate_json(arguments)
    except ValidationError as e:
        return f"错误：参数格式不正确 - {e}"
    
    try:
        if inspect.iscoroutinefunction(tool.func):
            return await tool.func(args)
        return await asyncio.to_thread(tool.func, args)
    except Exception as e:
        return f"错误：执行工具时出错 - {e}"


# ═══════════════════════ 第 3 部分：ReAct 循环 ═══════════════════════


# ── D4：一轮对话的"完整记录"（脚手架）。厨师做完菜交出这张单子，记账员 save_run 照着它落库。──


@dataclass
class ToolLog:
    """一次工具调用的日志，对应 tool_calls 表的一行（message_id 由 save_run 落库时再填）。"""

    llm_call_id: str   # LLM 给这张纸条的编号 call_xxx
    tool_name: str
    arguments: str     # LLM 写的原始 JSON 字符串
    result: str        # run_tool 返回的文字
    status: str        # "ok" / "error" / "degraded"，由 classify_status 判断
    duration_ms: int   # 耗时（毫秒）


@dataclass
class AgentRun:
    """run_agent_detailed 的返回值。"""

    answer: str                                                    # 最终给用户的回答
    messages: list[dict]                                           # 整本 messages（第 0 条是 system）
    tool_logs: dict[str, ToolLog] = field(default_factory=dict)    # key = llm_call_id，方便 save_run 按纸条编号查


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


SYSTEM_PROMPT = "你是一个乐于助人的助手。需要计算或查询时间时，请调用工具，不要自己编。"
FALLBACK_HINT = "工具调用步数已用完。请不要再调用工具，根据上面已经拿到的信息直接回答用户；信息不够就如实说明。"
# 兜底提醒由【代码】加在回答末尾，不靠 prompt（D2 待办）。prompt 只是请求，这句话必须保证出现。
FALLBACK_NOTE = "\n\n（提示：工具调用步数已用完，以上回答可能不完整。）"


def assistant_to_dict(msg: Any) -> dict:
    """（已写好）把 LLM 的回复对象转成能追加进 messages 的字典。"""
    d: dict = {"role": "assistant", "content": msg.content}
    if msg.tool_calls:
        d["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.function.name, "arguments": c.function.arguments},
            }
            for c in msg.tool_calls
        ]
    reasoning = getattr(msg, "reasoning_content", None)  # DeepSeek 思考模式下要原样交回
    if reasoning:
        d["reasoning_content"] = reasoning
    return d


async def run_agent_detailed(question: str, client: AsyncOpenAI, model: str, max_steps: int = 8) -> AgentRun:
    """ReAct 循环。返回完整记录 AgentRun（回答 + 整本 messages + 工具日志）。

    TODO（D4·你来改，三处）：
      1. 每次 run_tool 前后计时（time.perf_counter() 返回"秒"，带小数），
         算出毫秒数，连同状态（classify_status）一起做成 ToolLog，存进 tool_logs[纸条编号]
      2. 两个 return 都改成 return AgentRun(...)
      3. 兜底出口：现在最后那次 LLM 的回答没有追加进 messages，落库时会丢。把它作为一条
         {"role": "assistant", "content": ...} 追加进去（content 用加了 FALLBACK_NOTE 的最终回答）
    """
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    tools = [tool_schema(t) for t in TOOLS.values()]

    tool_logs = {}
    for step in range(max_steps):
        resp = await client.chat.completions.create(model=model, messages=messages, tools=tools)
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
                duration_ms=int((end-start) * 1000)
                )
            
            tool_logs[call.id] = tool_log
            
            print(f"[Step {step+1}] 调用工具 {tool_name}({tool_args}) -> {result}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    
    # 保险丝断了，追加兜底提示，再问一次 LLM
    messages.append({"role": "user", "content": FALLBACK_HINT})
    resp = await client.chat.completions.create(model=model, messages=messages)
    # 在兜底回答的末尾加上 FALLBACK_NOTE
    final = resp.choices[0].message.content + FALLBACK_NOTE
    messages.append({"role": "assistant", "content": final})
    return AgentRun(answer=final,
                    messages=messages, 
                    tool_logs=tool_logs
                    )


async def run_agent(question: str, client: AsyncOpenAI, model: str, max_steps: int = 8) -> str:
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
