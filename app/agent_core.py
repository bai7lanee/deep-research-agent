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


async def run_agent(question: str, client: AsyncOpenAI, model: str, max_steps: int = 8) -> str:
    """ReAct 循环。返回最终给用户的回答。"""
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    tools = [tool_schema(t) for t in TOOLS.values()]

    for step in range(max_steps):
        resp = await client.chat.completions.create(model=model, messages=messages, tools=tools)
        msg = resp.choices[0].message
        messages.append(assistant_to_dict(msg))

        if not msg.tool_calls:
            # 没有纸条了，直接返回 LLM 的回答
            return msg.content

        for call in msg.tool_calls:
            tool_name = call.function.name
            tool_args = call.function.arguments
            result = await run_tool(tool_name, tool_args)
            print(f"[Step {step+1}] 调用工具 {tool_name}({tool_args}) -> {result}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    
    # 保险丝断了，追加兜底提示，再问一次 LLM
    messages.append({"role": "user", "content": FALLBACK_HINT})
    resp = await client.chat.completions.create(model=model, messages=messages)
    # TODO（第 5 步·D2 待办）：在兜底回答的末尾加上 FALLBACK_NOTE
    return resp.choices[0].message.content + FALLBACK_NOTE


# ═══════════════════════ 真实试跑入口 ═══════════════════════


async def _main() -> None:
    from app.config import get_settings

    s = get_settings()
    client = AsyncOpenAI(api_key=s.deepseek_api_key, base_url=s.deepseek_base_url)
    question = " ".join(sys.argv[1:]) or "现在几点？顺便算一下 23*47。"
    print(await run_agent(question, client, s.deepseek_model, s.max_agent_steps))


if __name__ == "__main__":
    asyncio.run(_main())
