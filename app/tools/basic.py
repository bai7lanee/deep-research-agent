"""基础工具：计算器、当前时间（D2 写的，D3 搬到这里改成 @tool 写法）。

每个工具 = 一个 Pydantic 参数模型（点单表格模板）+ 一个函数（真正干活的跑腿）。
模型的 docstring 和 Field 的 description 是写给 LLM 看的，决定它会不会选对工具。
"""

import ast
import operator
from datetime import datetime

from pydantic import BaseModel, Field

from app.tools.registry import tool, ToolInputError


# ─────────────── 计算器 ───────────────


class CalculatorArgs(BaseModel):
    """计算一个数学表达式的值。只要涉及算术就用它，不要自己心算。"""

    expression: str = Field(
        description="要计算的数学表达式，只能包含数字、+ - * / ** % 和括号，例如 '(3+5)*2'"
    )


# 安全计算器：只认数字和加减乘除。千万不要用 eval()——LLM 写的字符串
# 如果是 "__import__('os').system(...)"，eval 会照做。
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ToolInputError("指数太大")
        try:
            result = _OPS[type(node.op)](left, right)
            return result
        except ZeroDivisionError as e:
            raise ToolInputError("除数不能出现 0")

    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ToolInputError("只支持数字、+ - * / ** % 和括号")


@tool(CalculatorArgs)
def calculator(args: CalculatorArgs) -> str:
    try:
        tree = ast.parse(args.expression, mode="eval")  # 第 1 步：把文字解析成树
    except SyntaxError:
        raise ToolInputError("表达式不完整或者括号没配对，可以参考以下格式：(3+5)*2")
    result = _eval(tree.body)  # 第 2 步：_eval 在树上算数
    return str(result)


# ─────────────── 当前时间 ───────────────


class GetCurrentTimeArgs(BaseModel):
    """获取当前的本地日期和时间。用户问现在几点、今天几号、星期几时使用。"""

    # 这个工具不需要参数，表格上一栏都没有，LLM 会交回 "{}"


@tool(GetCurrentTimeArgs)
def get_current_time(args: GetCurrentTimeArgs) -> str:
    now = datetime.now().astimezone()
    weekday = "一二三四五六日"[now.weekday()]
    return now.strftime(f"%Y-%m-%d %H:%M:%S 星期{weekday}（UTC%z）")
