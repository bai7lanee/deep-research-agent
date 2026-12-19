"""D7：run_tool 的报错要让 LLM 知道"错在哪、正确是什么、下一步怎么做"。

四类错误各接一句不同的"下一步"：
  参数写错 / 工具说输入不行  → HINT_FIX_ARGS     （改参数再试）
  已经重试过的临时故障        → HINT_UNAVAILABLE  （别再调这个工具）
  其他异常                    → HINT_DONT_RETRY   （改参数也没用）
"""

import asyncio
import json

import httpx
import pytest
from pydantic import BaseModel

from app.agent_core import HINT_DONT_RETRY, HINT_FIX_ARGS, HINT_UNAVAILABLE, run_tool
from app.tools import TOOLS, ToolInputError, tool


def call(name: str, arguments: str) -> str:
    return asyncio.run(run_tool(name, arguments))


def assert_only_hint(result: str, hint: str):
    """必须以"错误"开头，并且只接了指定的那一句"下一步"。"""
    assert result.startswith("错误"), f"persistence 靠开头的'错误'判断失败：{result}"
    for h in (HINT_FIX_ARGS, HINT_UNAVAILABLE, HINT_DONT_RETRY):
        if h == hint:
            assert result.count(h) == 1, f"这句提示应该【正好出现一次】：{h}\n实际：{result}"
        else:
            assert h not in result, f"接错了提示：{h}\n实际：{result}"


# ─────────────── 1. 工具名写错 ───────────────


def test_unknown_tool_lists_all_tools():
    r = call("calculater", '{"expression": "1+1"}')
    assert r.startswith("错误") and "calculater" in r
    for name in TOOLS:
        assert name in r, f"要列出可用工具 {name}"


# ─────────────── 2. 参数没通过验收 ───────────────


def test_bad_json():
    r = call("calculator", '{"expression": "1+1"')
    assert_only_hint(r, HINT_FIX_ARGS)
    assert "JSON" in r, "要说明是 JSON 格式坏了"
    assert "expression" in r, "要告诉 LLM 正确的字段名"
    assert "pydantic.dev" not in r and "input_value" not in r, "pydantic 的原文不要直接丢给 LLM"


def test_missing_field_names_the_field():
    r = call("calculator", '{"expr": "1+1"}')
    assert_only_hint(r, HINT_FIX_ARGS)
    assert "expression" in r, "要说出缺的是哪个字段"
    assert "pydantic.dev" not in r and "input_value" not in r


class TwoArgs(BaseModel):
    """测试用：两个字段"""

    query: str
    top_k: int


@pytest.fixture
def two_field_tool():
    @tool(TwoArgs)
    def two_fields(args):
        return "ok"

    yield "two_fields"
    TOOLS.pop("two_fields", None)


def test_multiple_field_errors(two_field_tool):
    """两个字段都有问题：两处都要说到，但"错误"开头和提示只出现一次。"""
    r = call(two_field_tool, '{"q": "tidb", "top_k": "很多"}')
    assert_only_hint(r, HINT_FIX_ARGS)
    assert "query" in r and "top_k" in r, "每个出问题的字段都要说到"
    assert r.count("错误") == 1, f"'错误'只在开头出现一次，不要每行都写\n实际：{r}"
    assert "FieldInfo" not in r, "字段名用列表 ['query', 'top_k'] 就够了，不要把 model_fields 的整个字典塞给 LLM"


def test_wrong_field_type():
    r = call("calculator", '{"expression": 123}')
    assert_only_hint(r, HINT_FIX_ARGS)
    assert "expression" in r, "要说出哪个字段类型不对"
    assert "FieldInfo" not in r, "不要把 model_fields 的整个字典塞给 LLM"
    assert "string" in r or "字符串" in r, "要说清楚错在哪：这个字段应该是字符串（可以用 err['msg']）"


# ─────────────── 3a. 工具说"输入不行"（ToolInputError） ───────────────


@pytest.mark.parametrize("expr, keyword", [
    ("sqrt(2)", "只支持"),
    ("2**1000", "指数太大"),
    ("1/0", "0"),
])
def test_calculator_input_errors(expr, keyword):
    r = call("calculator", json.dumps({"expression": expr}))
    assert_only_hint(r, HINT_FIX_ARGS)
    assert keyword in r, "要原样转述工具给的原因"
    assert "division by zero" not in r, "1/0 要由计算器翻译成中文的 ToolInputError"


@pytest.mark.parametrize("expr", ["1+", "(1+2", ""])
def test_calculator_syntax_error_is_input_error(expr):
    """表达式写得不完整：ast.parse 抛 SyntaxError。这是 LLM 写错了，改了就能好，要进"改参数"那一桶。"""
    r = call("calculator", json.dumps({"expression": expr}))
    assert_only_hint(r, HINT_FIX_ARGS)
    assert "invalid syntax" not in r and "was never closed" not in r, "Python 的英文报错不要直接丢给 LLM，用中文说清楚"


# ─────────────── 3b / 3c. 用临时工具模拟各种异常 ───────────────


@pytest.fixture
def raising_tool():
    """登记一个一调用就抛指定异常的临时工具，测试结束后从 TOOLS 里删掉。"""
    added = []

    def make(name: str, exc: BaseException) -> str:
        class Args(BaseModel):
            """测试用"""

        async def func(args):
            raise exc

        func.__name__ = name
        tool(Args)(func)
        added.append(name)
        return name

    yield make
    for name in added:
        TOOLS.pop(name, None)


def _status_error(code: int) -> httpx.HTTPStatusError:
    req = httpx.Request("GET", "https://example.com")
    return httpx.HTTPStatusError(f"状态码 {code}", request=req, response=httpx.Response(code, request=req))


@pytest.mark.parametrize("exc, hint", [
    (ToolInputError("关键词不能为空"), HINT_FIX_ARGS),
    (httpx.ConnectError("连不上服务器"), HINT_UNAVAILABLE),
    (httpx.ReadTimeout("读取超时"), HINT_UNAVAILABLE),
    (_status_error(503), HINT_UNAVAILABLE),
    (_status_error(429), HINT_UNAVAILABLE),
    (_status_error(401), HINT_DONT_RETRY),             # key 错了，重试多少次都一样
    (ValueError("第三方库内部出错"), HINT_DONT_RETRY),   # 不是暗号，不能让 LLM 改参数
    (RuntimeError("代码 bug"), HINT_DONT_RETRY),
], ids=["输入不行", "连不上", "超时", "503", "429", "401", "第三方ValueError", "bug"])
def test_exception_buckets(raising_tool, exc, hint):
    name = raising_tool("boom_tool", exc)
    r = call(name, "{}")
    assert_only_hint(r, hint)
    assert str(exc) in r, "要带上原始的出错原因，LLM 才能如实转告用户"
