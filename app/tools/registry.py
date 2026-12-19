"""工具注册表：工具名 → Tool。

新增工具时，只要在函数上面写 @tool(参数模型)，函数一被定义就会自动登记进 TOOLS，
run_agent 的循环一行都不用改。

注意：登记只在 Python【执行到那个文件】时发生。所以每个工具文件都要在
app/tools/__init__.py 里 import 一次，否则里面的 @tool 永远不会运行。
"""

from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from pydantic import BaseModel


@dataclass
class Tool:
    name: str
    args_model: type[BaseModel]   # 表格模板
    func: Callable[[Any], str | Awaitable[str]]   # 收到"验收过的表格"，返回文字结果；可以是普通函数，也可以是 async 函数


class ToolInputError(Exception):
    """D7：工具和 run_tool 之间的"暗号"——这次是 LLM 给的输入不行，改参数再调用就可能成功。

    工具发现输入有问题时 raise ToolInputError("说清楚哪里不行，例如：除数不能为 0")。
    run_tool 看到它，就把这句话原样转给 LLM，并让它改参数再试。
    第三方库抛的 ValueError 等【不算】暗号：那不一定是 LLM 的错，改参数未必有用。
    """


TOOLS: dict[str, Tool] = {}       # 花名册：工具名 → Tool


def tool(args_model: type[BaseModel]):
    """TODO：工具注册装饰器。用法：

        @tool(CalculatorArgs)
        def calculator(args: CalculatorArgs) -> str: ...

    要求：
      1. 工具名 = 函数名（func.__name__）
      2. 把 Tool(工具名, args_model, func) 登记进 TOOLS
      3. 同名工具已经存在 → 立刻 raise ValueError，并说清楚是哪个名字重复了（fail fast）
      4. 最后 return 原来的函数

    提示：这是"带参数的装饰器"，所以有两层函数：
      外层 tool(args_model) —— 第一步：记住模板，返回内层函数
      内层 ???(func)        —— 第二步：拿到函数，检查、登记，返回函数
    写完后删掉下面这行 raise。
    """
    def decorator(func: Callable[[Any], str]):
        tool_name = func.__name__
        if tool_name in TOOLS:
            raise ValueError(f"工具名'{tool_name}'已经存在")
        TOOLS[tool_name] = Tool(name=tool_name, args_model=args_model, func=func)
        return func
    
    return decorator