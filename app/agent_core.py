"""D2：不用框架，手写 Tool Calling 循环。

文件分四部分：
  第 1 部分  两个工具（已写好）：参数模型 + 函数
  第 2 部分  工具注册表 + 生成 Schema     ← TODO 1：tool_schema()
  第 3 部分  执行一张纸条                 ← TODO 2：run_tool()
  第 4 部分  ReAct 循环                   ← TODO 3：run_agent()

写完后运行：uv run pytest            （用假 LLM 测试，不花钱）
真实试跑：  uv run python -m app.agent_core "现在几点？顺便算一下 23*47"
"""

import ast
import asyncio
import operator
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable

from openai import AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError


# ═══════════════════════ 第 1 部分：两个工具（已写好） ═══════════════════════
# 每个工具 = 一个 Pydantic 参数模型（点单表格模板）+ 一个函数（真正干活的跑腿）。
# 注意：模型的 docstring 和 Field 的 description 是写给 LLM 看的，决定它会不会选对工具。


class CalculatorArgs(BaseModel):
    """计算一个数学表达式的值。只要涉及算术就用它，不要自己心算。"""

    expression: str = Field(description="要计算的数学表达式，只能包含数字、+ - * / ** % 和括号，例如 '(3+5)*2'")


class GetCurrentTimeArgs(BaseModel):
    """获取当前的本地日期和时间。用户问现在几点、今天几号、星期几时使用。"""

    # 这个工具不需要参数，表格上一栏都没有，LLM 会交回 "{}"


# 安全计算器：只认数字和加减乘除。千万不要用 eval()——LLM 写的字符串
# 如果是 "__import__('os').system(...)"，eval 会照做。
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("指数太大")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("只支持数字、+ - * / ** % 和括号")


def calculator(args: CalculatorArgs) -> str:
    result = _eval(ast.parse(args.expression, mode="eval").body)
    return str(result)


def get_current_time(args: GetCurrentTimeArgs) -> str:
    now = datetime.now().astimezone()
    weekday = "一二三四五六日"[now.weekday()]
    return now.strftime(f"%Y-%m-%d %H:%M:%S 星期{weekday}（UTC%z）")


# ═══════════════════════ 第 2 部分：工具注册表 + Schema ═══════════════════════


@dataclass
class Tool:
    name: str
    args_model: type[BaseModel]                # 表格模板
    func: Callable[[Any], str]                 # 收到"验收过的表格"，返回文字结果


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool("calculator", CalculatorArgs, calculator),
        Tool("get_current_time", GetCurrentTimeArgs, get_current_time),
    ]
}


def tool_schema(tool: Tool) -> dict:
    """TODO 1：把一个工具变成 DeepSeek 要的"空白点单表格"。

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


# ═══════════════════════ 第 3 部分：执行一张纸条 ═══════════════════════


def run_tool(name: str, arguments: str) -> str:
    """TODO 2：执行一张纸条。**永远返回字符串，绝不抛异常。**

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
        return tool.func(args)
    except Exception as e:
        return f"错误：执行工具时出错 - {e}"


# ═══════════════════════ 第 4 部分：ReAct 循环 ═══════════════════════

SYSTEM_PROMPT = "你是一个乐于助人的助手。需要计算或查询时间时，请调用工具，不要自己编。"
FALLBACK_HINT = "工具调用步数已用完。请不要再调用工具，根据上面已经拿到的信息直接回答用户；信息不够就如实说明。"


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
    """TODO 3：ReAct 循环。返回最终给用户的回答。"""
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    tools = [tool_schema(t) for t in TOOLS.values()]

    # TODO 3：照第 3 节的骨架写 for 循环。会用到的写法：
    #
    #   调用 LLM：
    #       resp = await client.chat.completions.create(model=model, messages=messages, tools=tools)
    #       msg = resp.choices[0].message
    #   读纸条：   msg.tool_calls 是列表（没纸条时是 None），每张纸条 call 有
    #             call.id、call.function.name、call.function.arguments
    #   记下 LLM 说的话：messages.append(assistant_to_dict(msg))
    #   交回结果：messages.append({"role": "tool", "tool_call_id": ..., "content": ...})
    #
    # 循环结束后（保险丝断了）的兜底：
    #   追加一条 {"role": "user", "content": FALLBACK_HINT}，
    #   再调用一次 LLM，但这次【不要传 tools 参数】，返回它的 content。
    #
    # 选做：在循环里 print 每一步调用了什么工具、拿到什么结果，方便真实试跑时观察。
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
            result = run_tool(tool_name, tool_args)
            print(f"[Step {step+1}] 调用工具 {tool_name}({tool_args}) -> {result}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    
    # 保险丝断了，追加兜底提示，再问一次 LLM
    messages.append({"role": "user", "content": FALLBACK_HINT})
    resp = await client.chat.completions.create(model=model, messages=messages)
    return resp.choices[0].message.content


# ═══════════════════════ 真实试跑入口 ═══════════════════════


async def _main() -> None:
    from app.config import get_settings

    s = get_settings()
    client = AsyncOpenAI(api_key=s.deepseek_api_key, base_url=s.deepseek_base_url)
    question = " ".join(sys.argv[1:]) or "现在几点？顺便算一下 23*47。"
    print(await run_agent(question, client, s.deepseek_model, s.max_agent_steps))


if __name__ == "__main__":
    asyncio.run(_main())
