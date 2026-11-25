"""D2 测试：用"假 LLM"按剧本回复，检查你的循环有没有把记事本记对。不调用真实 API，不花钱。"""

import asyncio
import copy
from types import SimpleNamespace as NS

import pytest

from app.agent_core import FALLBACK_NOTE, TOOLS, run_agent, run_tool, tool_schema


# ─────────────── 小工具：伪造 LLM 的回复 ───────────────


def note(id: str, name: str, arguments: str):
    """一张纸条（tool_call）。"""
    return NS(id=id, type="function", function=NS(name=name, arguments=arguments))


def reply(content=None, tool_calls=None):
    """LLM 的一次回复，结构和 openai 库返回的一样。"""
    return NS(choices=[NS(message=NS(role="assistant", content=content, tool_calls=tool_calls))])


class FakeClient:
    """假 LLM：按剧本回复，并记下每次收到的参数（包括整本 messages）。"""

    def __init__(self, script):
        self.script = script  # script(第几次调用, 本次参数) -> reply
        self.calls: list[dict] = []
        self.chat = NS(completions=NS(create=self._create))

    async def _create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        return self.script(len(self.calls), kwargs)


def ask(client, question="测试", max_steps=8):
    return asyncio.run(run_agent(question, client, model="fake", max_steps=max_steps))


# ─────────────── TODO 1：Schema ───────────────


def test_tool_schema_format():
    s = tool_schema(TOOLS["calculator"])
    assert s["type"] == "function"
    assert s["function"]["name"] == "calculator"
    assert s["function"]["description"], "description 不能为空，LLM 靠它选工具"
    params = s["function"]["parameters"]
    assert "expression" in params["properties"]
    assert params["required"] == ["expression"]


# ─────────────── TODO 2：执行纸条 ───────────────


def test_run_tool_ok():
    assert asyncio.run(run_tool("calculator", '{"expression": "23*47"}')) == "1081"
    assert "-" in asyncio.run(run_tool("get_current_time", "{}"))


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("weather", "{}"),                          # 编了一个不存在的工具
        ("calculator", '{"expr": "1+1"}'),          # 字段名写错
        ("calculator", "{oops"),                    # JSON 坏了
        ("calculator", '{"expression": "1/0"}'),    # 执行时出错
    ],
)
def test_run_tool_never_raises(name, arguments):
    result = asyncio.run(run_tool(name, arguments))  # 这一行抛异常就说明没兜住
    assert result.startswith("错误")


# ─────────────── TODO 3：ReAct 循环 ───────────────


def test_two_notes_then_answer():
    """第 1 步一次写两张纸条，第 2 步给出答案——就是第 3 节走过的那个例子。"""

    def script(n, kwargs):
        if n == 1:
            return reply(tool_calls=[
                note("call_A", "get_current_time", "{}"),
                note("call_B", "calculator", '{"expression": "23*47"}'),
            ])
        return reply(content="现在是某某时间，23×47=1081。")

    fake = FakeClient(script)
    assert ask(fake) == "现在是某某时间，23×47=1081。"
    assert len(fake.calls) == 2, "应该正好调用 LLM 两次"
    assert all(c.get("tools") for c in fake.calls), "每次调用都要带上工具清单"

    second = fake.calls[1]["messages"]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "tool", "tool"], \
        "第 2 次调用时记事本应该是：system, user, assistant(带纸条), tool, tool"
    assert second[2]["tool_calls"][0]["id"] == "call_A", "带纸条的 assistant 消息要先记下来"
    assert [m["tool_call_id"] for m in second[3:]] == ["call_A", "call_B"], "tool_call_id 要和纸条对上"
    assert second[4]["content"] == "1081"


def test_bad_arguments_are_sent_back_to_llm():
    """LLM 第一次把字段名写错，错误信息要交回给它，它改对后继续。"""

    def script(n, kwargs):
        if n == 1:
            return reply(tool_calls=[note("call_1", "calculator", '{"expr": "2+2"}')])
        if n == 2:
            return reply(tool_calls=[note("call_2", "calculator", '{"expression": "2+2"}')])
        return reply(content="等于 4")

    fake = FakeClient(script)
    assert ask(fake) == "等于 4"
    msgs = fake.calls[1]["messages"]
    assert msgs[-1]["role"] == "tool" and msgs[-1]["content"].startswith("错误"), \
        "校验失败应该变成一条 tool 消息交回去，而不是让程序崩掉"
    assert fake.calls[2]["messages"][-1]["content"] == "4"


def test_max_steps_fuse():
    """LLM 犯倔一直写纸条：MAX_STEPS=3 时，应调用 3 次 + 兜底 1 次 = 4 次。"""

    def script(n, kwargs):
        if not kwargs.get("tools"):  # 兜底那次没给工具清单，它只能总结
            return reply(content="兜底总结")
        return reply(tool_calls=[note(f"call_{n}", "get_current_time", "{}")])

    fake = FakeClient(script)
    assert ask(fake, max_steps=3) == "兜底总结" + FALLBACK_NOTE, "兜底回答末尾要由代码加上提醒"
    assert len(fake.calls) == 4, "3 步 + 1 次兜底 = 4 次"
    assert not fake.calls[-1].get("tools"), "兜底那次不要传 tools"
    tool_msgs = [m for m in fake.calls[-1]["messages"] if m["role"] == "tool"]
    assert len(tool_msgs) == 3, "工具应该执行 3 次"
