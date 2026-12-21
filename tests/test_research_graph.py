"""D9：深度研究（多 Agent）。测试按步骤排，一步一步攻克：

    uv run pytest tests/test_research_graph.py -x

第 1 步：托盘的放法、parse_plan、主编工位（全部用假 LLM，不花钱）
"""

import asyncio
import operator
import typing

import pytest

from app.research_graph import (
    MAX_SUB_QUESTIONS,
    PLANNER_PROMPT,
    ResearchState,
    build_research_graph,
    initial_research_state,
    parse_plan,
)
from tests.test_agent_core import FakeClient, reply

Q = "原问题"


# ─────────────── 第 1 步 · 第 1 关：托盘的放法 ───────────────


def reducer_of(field: str):
    """取出某一格的放法；没写 Annotated 就返回 None。"""
    hints = typing.get_type_hints(ResearchState, include_extras=True)
    hint = hints[field]
    if typing.get_origin(hint) is typing.Annotated:
        return hint.__metadata__[0]
    return None


def test_state_has_six_fields():
    hints = typing.get_type_hints(ResearchState, include_extras=True)
    expected = {"question", "sub_questions", "findings", "report", "tool_logs", "llm_logs"}
    assert set(hints) == expected, f"托盘的格子应该是 {expected}，现在是 {set(hints)}"


@pytest.mark.parametrize(
    "field, reducer",
    [("findings", operator.add), ("llm_logs", operator.add), ("tool_logs", operator.or_)],
)
def test_parallel_fields_have_reducer(field, reducer):
    assert reducer_of(field) is reducer, (
        f"{field} 会在同一个超步里被几个记者同时写，需要放法 {reducer.__name__}（不加会 InvalidUpdateError）"
    )


@pytest.mark.parametrize("field", ["question", "sub_questions", "report"])
def test_single_writer_fields_overwrite(field):
    assert reducer_of(field) is None, (
        f"{field} 只有一个工位写一次，直接覆盖就行。"
        f"（想想 sub_questions 要是用了 operator.add，开单时的 [] 加上主编的结果，结果对不对？下次重跑会怎样？）"
    )


# ─────────────── 第 1 步 · 第 2 关：parse_plan ───────────────


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"sub_questions": ["A", "B", "C"]}', ["A", "B", "C"]),
        ('{"sub_questions": [" A ", "", "  ", "A", "B"]}', ["A", "B"]),  # 去空白、扔空的、去重
        ('{"sub_questions": ["A", 3, null, {"q": "x"}, "B"]}', ["A", "B"]),  # 不是字符串的扔掉
        ('{"sub_questions": ["1", "2", "3", "4", "5", "6"]}', ["1", "2", "3", "4"]),  # 最多 4 个
        ('{"sub_questions": ["B", "A", "B"]}', ["B", "A"]),  # 去重要保持原顺序
    ],
)
def test_parse_plan_ok(text, expected):
    assert parse_plan(text, Q, 4) == expected


@pytest.mark.parametrize(
    "text",
    [
        "我觉得应该先查事务，再查 DDL",  # 不是 JSON
        '["A", "B"]',  # 是 JSON，但不是对象
        '{"questions": ["A"]}',  # 没有这个键
        '{"sub_questions": "A"}',  # 不是列表
        '{"sub_questions": []}',  # 空列表
        '{"sub_questions": ["", "  ", 5]}',  # 清洗完一个不剩
        "",  # 空字符串
        None,  # LLM 的 content 可能是 None
    ],
)
def test_parse_plan_falls_back_to_question(text):
    assert parse_plan(text, Q, 4) == [Q], "解析不出子问题时，要退化成 [原问题]，而不是报错或返回空列表"


def test_parse_plan_does_not_change_text_inside():
    """只去掉首尾空白，中间的内容原样保留。"""
    assert parse_plan('{"sub_questions": ["  TiDB 的 DDL 是 在线 的吗？ "]}', Q, 4) == ["TiDB 的 DDL 是 在线 的吗？"]


# ─────────────── 第 1 步 · 第 3 关：主编工位（这关 Claude 写好了，前两关过了它就过） ───────────────


def run_planner(content):
    fake = FakeClient(lambda n, kw: reply(content=content))
    app = build_research_graph(fake, "fake")
    final = asyncio.run(app.ainvoke(initial_research_state(Q)))
    return final, fake


def test_planner_splits_question():
    final, fake = run_planner('{"sub_questions": ["子问题 1", "子问题 2"]}')
    assert final["sub_questions"] == ["子问题 1", "子问题 2"]
    assert len(fake.calls) == 1, "主编只问一次 LLM"
    call = fake.calls[0]
    assert not call.get("tools"), "主编只拆问题，不带工具清单"
    assert call["response_format"] == {"type": "json_object"}
    assert call["messages"] == [
        {"role": "system", "content": PLANNER_PROMPT},
        {"role": "user", "content": Q},
    ]
    assert [log.node for log in final["llm_logs"]] == ["planner"]


def test_planner_bad_output_degrades():
    final, _ = run_planner("这个问题不用拆")
    assert final["sub_questions"] == [Q]


def test_planner_prompt_mentions_json_and_limit():
    assert "json" in PLANNER_PROMPT.lower(), "DeepSeek 的 JSON 模式要求提示词里有 json 字样"
    assert str(MAX_SUB_QUESTIONS) in PLANNER_PROMPT
