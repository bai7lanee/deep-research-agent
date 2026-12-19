"""工具总目录。

import 这个包时，会依次执行下面 import 的每个工具文件，里面的 @tool 就都登记好了。
新增工具文件后，在这里补一行 import。
"""

from app.tools.registry import TOOLS, Tool, ToolInputError, tool

from app.tools import basic, rag, web  # noqa: F401  只为触发登记，不直接使用

__all__ = ["TOOLS", "Tool", "ToolInputError", "tool"]
