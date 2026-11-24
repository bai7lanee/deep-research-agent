"""D3 第 1 步：检查 @tool 装饰器。"""

import pytest
from pydantic import BaseModel

from app.agent_core import run_tool, tool_schema
from app.tools import TOOLS, tool
from app.tools.basic import CalculatorArgs, calculator


class EchoArgs(BaseModel):
    """测试用：原样返回一段文字。"""

    text: str


@pytest.fixture
def clean_tools():
    """TOOLS 是全局花名册：测试里临时登记的工具，测完要撤掉，别影响其他测试。"""
    saved = dict(TOOLS)
    yield
    TOOLS.clear()
    TOOLS.update(saved)


def test_basic_tools_registered():
    """basic.py 里的两个工具，只要 import 了 app.tools 就应该自动在花名册上。"""
    assert "calculator" in TOOLS
    assert "get_current_time" in TOOLS
    assert TOOLS["calculator"].args_model is CalculatorArgs


def test_decorator_registers_new_tool(clean_tools):
    @tool(EchoArgs)
    def echo_for_test(args: EchoArgs) -> str:
        return args.text

    assert "echo_for_test" in TOOLS, "工具名应该取函数名"
    assert TOOLS["echo_for_test"].args_model is EchoArgs
    # 新工具不用改循环，run_tool 直接就能用
    assert run_tool("echo_for_test", '{"text": "hi"}') == "hi"


def test_decorator_returns_original_function(clean_tools):
    @tool(EchoArgs)
    def echo_for_test(args: EchoArgs) -> str:
        return args.text

    assert echo_for_test is not None, "装饰器忘了 return 原函数，名字变成了 None"
    assert echo_for_test(EchoArgs(text="hi")) == "hi"
    # 直接调用搬家后的计算器，也应该照常工作
    assert calculator(CalculatorArgs(expression="2+3")) == "5"


def test_duplicate_name_fails_fast(clean_tools):
    with pytest.raises(ValueError, match="calculator"):

        @tool(EchoArgs)
        def calculator(args: EchoArgs) -> str:  # 和已有工具同名
            return "冒牌货"

    # 抛异常之前不能已经把原来的工具覆盖掉
    assert TOOLS["calculator"].args_model is CalculatorArgs


def test_every_tool_has_description():
    """description 是 LLM 选工具的依据：以后每加一个工具，都不能忘了写 docstring。"""
    for name, t in TOOLS.items():
        desc = tool_schema(t)["function"]["description"]
        assert desc and desc.strip(), f"工具 {name} 的参数模型没写 docstring"
