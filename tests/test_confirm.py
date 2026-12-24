"""D11：人工确认。用假 LLM + 内存存档员，不花钱，不用开 Docker。

    uv run pytest tests/test_confirm.py -x
"""

import asyncio
import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.checkpoint import SERDE
from app.research_graph import build_research_graph, initial_research_state
from tests.test_agent_core import FakeClient, reply
from tests.test_research_graph import (
    Q,
    is_planner_call,
    is_researcher_call,
    is_writer_call,
    research_script,
    which_sub,
)

CONFIG = {"configurable": {"thread_id": "t1"}}


def start_and_resume(*replies):
    """第一次 ainvoke 开单；replies 里每有一个答复，就再 ainvoke 一次。返回（假 LLM，每次 ainvoke 的返回值）。"""
    fake = FakeClient(research_script)
    app = build_research_graph(fake, "fake", need_confirm=True, checkpointer=InMemorySaver(serde=SERDE))

    async def go():
        results = [await app.ainvoke(initial_research_state(Q), CONFIG)]
        for r in replies:
            results.append(await app.ainvoke(Command(resume=r), CONFIG))
        return results

    return fake, asyncio.run(go())


def test_first_call_stops_and_shows_plan():
    _, [first] = start_and_resume()
    assert "__interrupt__" in first, "第一次 ainvoke 应该停在 confirm，返回值里要有 __interrupt__"
    value = first["__interrupt__"][0].value
    assert value == {"sub_questions": first["sub_questions"]}, "interrupt 括号里要放 {'sub_questions': 子问题列表}"


def test_no_researcher_before_confirm():
    fake, _ = start_and_resume()
    assert not any(is_researcher_call(kw) for kw in fake.calls), "用户还没确认，记者不能开工"


def test_user_can_change_plan():
    _, [first] = start_and_resume()
    kept = first["sub_questions"][:2]
    fake, [_, final] = start_and_resume(kept)
    assert final["sub_questions"] == kept, "托盘上的 sub_questions 应该换成用户的答复"
    assert {which_sub(kw) for kw in fake.calls if is_researcher_call(kw)} == set(kept), "记者只查用户留下的子问题"
    assert final["report"], "确认之后应该一直跑到报告写完"


def test_planner_asked_only_once():
    _, [first] = start_and_resume()
    fake, _ = start_and_resume(first["sub_questions"])
    assert sum(is_planner_call(kw) for kw in fake.calls) == 1, "用户确认之后，不应该再问一次主编"


def test_confirm_needs_checkpointer():
    with pytest.raises(ValueError, match="checkpointer"):
        build_research_graph(FakeClient(research_script), "fake", need_confirm=True)


# ─────────────── 第 2 步：子问题只剩 1 个的两种来历 ───────────────


def run_plan(sub_questions, *replies):
    """主编按 sub_questions 拆题；其余请求都直接回答。返回（主编以外的 LLM 请求，每次 ainvoke 的返回值）。"""

    def script(n, kw):
        if is_planner_call(kw):
            return reply(content=json.dumps({"sub_questions": sub_questions}))
        return reply(content="Writer 的报告" if is_writer_call(kw) else "答")

    fake = FakeClient(script)
    app = build_research_graph(fake, "fake", need_confirm=True, checkpointer=InMemorySaver(serde=SERDE))

    async def go():
        results = [await app.ainvoke(initial_research_state(Q), CONFIG)]
        for r in replies:
            results.append(await app.ainvoke(Command(resume=r), CONFIG))
        return results

    results = asyncio.run(go())
    return [kw for kw in fake.calls if not is_planner_call(kw)], results


def test_a_planner_gives_one_no_confirm():
    """情况 A：主编一开始就只拆出 1 个 → 不打扰用户，单 Agent 直接回答原问题。"""
    calls, [first] = run_plan(["只有一个"])
    assert "__interrupt__" not in first, "只有 1 个子问题，不用停下来问用户"
    assert first["report"] == "答"
    assert calls[0]["messages"][-1] == {"role": "user", "content": Q}


def test_b_user_trims_to_one_goes_to_researcher():
    """情况 B：用户删到只剩 1 个 → 派记者去查【用户留下的那个】，不能拿原问题去问单 Agent。"""
    calls, [first, final] = run_plan(["隔离级别", "在线DDL", "分区表"], ["分区表"])
    assert "__interrupt__" in first
    assert [f["sub_question"] for f in final["findings"]] == ["分区表"], "应该派 1 个记者，查用户留下的子问题"
    assert final["report"].startswith("Writer 的报告")


# ─────────────── 真机试跑发现的：用户删掉的方面，被 Writer 写成"没有检索到资料" ───────────────


def test_writer_told_confirmed_scope():
    calls, _ = run_plan(["隔离级别", "在线DDL", "分区表"], ["隔离级别", "分区表"])
    [writer_call] = [kw for kw in calls if is_writer_call(kw)]
    text = writer_call["messages"][1]["content"]
    assert "- 隔离级别\n- 分区表\n" in text and "用户主动去掉的" in text
    assert "在线DDL" not in text


def test_writer_message_unchanged_without_confirm():
    """评测走的是没有人工确认的路，Writer 收到的消息要和 D10 一样，否则 D10 的数字就不能比了。"""
    fake = FakeClient(research_script)
    asyncio.run(build_research_graph(fake, "fake").ainvoke(initial_research_state(Q)))
    [writer_call] = [kw for kw in fake.calls if is_writer_call(kw)]
    assert writer_call["messages"][1]["content"].startswith(f"用户的原问题：{Q}\n\n来源类型：")
