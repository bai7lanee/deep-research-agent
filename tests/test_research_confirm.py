"""D11 第 3 步：命令行里的人工确认。假 LLM + 内存存档员，不花钱，不用开 Docker。

    uv run pytest tests/test_research_confirm.py -x
"""

import asyncio

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.checkpoint import SERDE
from app.research_confirm import (
    config_for,
    parse_reply,
    resume_command,
    resume_research,
    start_command,
    start_research,
)
from app.research_graph import build_research_graph
from tests.test_agent_core import FakeClient
from tests.test_research_graph import Q, SUBS, is_planner_call, research_script

PLAN = ["隔离级别", "在线DDL", "分区表"]


# ─────────────── ① parse_reply ───────────────


@pytest.mark.parametrize("text", ["ok", "OK", " Ok "])
def test_reply_ok_keeps_plan(text):
    assert parse_reply(text, PLAN) == PLAN


@pytest.mark.parametrize(
    "text, expected",
    [
        ("1,3", ["隔离级别", "分区表"]),
        ("1，3", ["隔离级别", "分区表"]),
        (" 1 , 3 ", ["隔离级别", "分区表"]),
        ("3", ["分区表"]),
        ("2,2", ["在线DDL"]),
    ],
)
def test_reply_numbers(text, expected):
    assert parse_reply(text, PLAN) == expected


@pytest.mark.parametrize("text", ["同意", "4", "0", "-1", "", "  ", "1,,3", "1,x"])
def test_reply_bad_raises(text):
    with pytest.raises(ValueError):
        parse_reply(text, PLAN)


# ─────────────── ②③ 两次 ainvoke ───────────────


def new_app(saver):
    """每次都重新造一张图：模拟"程序退出后，重新启动的另一个程序"。只有存档员是同一个。"""
    fake = FakeClient(research_script)
    return build_research_graph(fake, "fake", need_confirm=True, checkpointer=saver), fake


def test_start_stops_then_resume_finishes():
    saver = InMemorySaver(serde=SERDE)
    config = config_for("r1")

    async def go():
        app1, _ = new_app(saver)
        first = await start_research(app1, Q, config)
        app2, fake2 = new_app(saver)
        final = await resume_research(app2, ["子问题乙"], config)
        return first, final, fake2

    first, final, fake2 = asyncio.run(go())
    assert first["__interrupt__"][0].value == {"sub_questions": list(SUBS)}
    assert [f["sub_question"] for f in final["findings"]] == ["子问题乙"]
    assert final["report"].startswith("写好的报告")
    assert not any(is_planner_call(kw) for kw in fake2.calls), "第二个程序不该再问主编"


def test_commands_end_to_end(capsys):
    saver = InMemorySaver(serde=SERDE)

    async def go():
        await start_command(new_app(saver)[0], Q, "r1")
        await resume_command(new_app(saver)[0], "同意", "r1")  # 看不懂 → 提示，图还停着
        await resume_command(new_app(saver)[0], "1,3", "r1")
        await resume_command(new_app(saver)[0], "ok", "r1")  # 已经跑完
        await resume_command(new_app(saver)[0], "ok", "r9")  # 编号不存在
        await start_command(new_app(saver)[0], Q, "r1")  # 编号用过了

    asyncio.run(go())
    out = capsys.readouterr().out
    assert "1. 子问题甲" in out and "没看懂你的答复" in out
    assert "['子问题甲', '子问题丙']" in out and "写好的报告" in out
    assert out.count("没有在等确认") == 2
    assert "已经用过了" in out
