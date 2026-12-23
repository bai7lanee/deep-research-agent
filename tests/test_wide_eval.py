"""D10-4：评测接入多 Agent、宽题覆盖率（全用假 LLM）。"""

import asyncio

import pytest

import eval.run_agent_eval as ev
import eval.wide_eval as wide
from app.agent_core import ToolLog
from app.research_graph import SOURCES_HEADING
from tests.test_agent_core import FakeClient, reply
from tests.test_research_graph import is_planner_call, is_writer_call


def tray(subs, report, result="[1] 来源：A.md\n甲\n\n[2] 来源：B.md\n乙"):
    logs = {"r1:c": ToolLog("c", "search_tidb_docs", "{}", result, "ok", 1)}
    return {"question": "q", "sub_questions": subs, "findings": [], "report": report, "tool_logs": logs, "llm_logs": []}


def test_adapt_team_keeps_cited_texts_only():
    run, extra = ev.adapt_research(tray(["a", "b"], "甲 [1]" + SOURCES_HEADING + "- [1] TiDB 文档：A.md\n- [2] 混进来的"))
    assert run.answer.startswith("甲 [1]")
    assert extra["route"] == "team" and extra["cited_texts"] == {1: "甲"}
    assert extra["sources"] == {"A.md": 1, "B.md": 2} and extra["cards"] == []


def test_adapt_single():
    run, extra = ev.adapt_research(tray(["a"], "回答 [1]"))
    assert run.answer == "回答 [1]"
    assert extra == {"route": "single", "sub_questions": ["a"]}


@pytest.mark.parametrize("plan, route", [('{"sub_questions": ["甲"]}', "single"), ('{"sub_questions": ["甲", "乙"]}', "team")])
def test_run_one_research(plan, route):
    def script(n, kw):
        if is_planner_call(kw):
            return reply(content=plan)
        if is_writer_call(kw):
            return reply(content="报告")
        return reply(content="回答")

    q = {"id": "t1", "category": "none", "question": "问", "expected": []}
    row = asyncio.run(ev.run_one(FakeClient(script), "fake", 8, q, "tools", "research"))
    assert row["route"] == route and "error" not in row
    assert any(log["node"] == "planner" for log in row["llm_logs"]), "主编那次 LLM 也要算进成本"


@pytest.mark.parametrize(
    "raw, want",
    [('{"hits": [3, 1, 3]}', [1, 3]), ('{"hits": []}', []), ('{"hits": [9]}', None), ('{"hits": ["1"]}', None), ("乱码", None), (None, None)],
)
def test_parse_hits(raw, want):
    assert wide.parse_hits(raw, 5) == want


def test_coverage_is_total_not_average():
    rows = [{"n_points": 8, "hits": [1, 2]}, {"n_points": 2, "hits": [1, 2]}]
    assert wide.coverage(rows)["rate"] == 0.4, "4 / 10，不是两道题的平均 (0.25 + 1) / 2"


def test_coverage_crash_counts_as_miss_but_judge_failure_does_not():
    c = wide.coverage([{"n_points": 5, "error": "X"}, {"n_points": 5, "hits": [1]}, {"n_points": 5, "hits": None}])
    assert (c["hit"], c["total"], c["judge_failed"]) == (1, 10, 1)


def test_wide_run_one_and_summary(capsys):
    q = {"id": "wide-x", "question": "问", "points": ["p1", "p2"]}

    def script(n, kw):
        system = kw["messages"][0]["content"]
        if system == wide.COVERAGE_SYSTEM:
            return reply(content='{"hits": [2]}')
        if system.startswith("你是引用核对员"):
            return reply(content='{"problems": []}')
        if is_planner_call(kw):
            return reply(content='{"sub_questions": ["甲", "乙"]}')
        return reply(content="报告" if is_writer_call(kw) else "回答")

    fake = FakeClient(script)
    rows = [asyncio.run(wide.run_one(fake, "fake", 8, q, a)) for a in wide.AGENTS]
    assert [r["hits"] for r in rows] == [[2], [2]]
    assert rows[1]["route"] == "team" and rows[1]["problems"] == []
    wide.print_summary(rows)
    assert "1/2 = 0.500" in capsys.readouterr().out


def test_wide_points_total():
    qs = ev.load_jsonl(wide.WIDE_QUESTIONS)
    assert len(qs) == 5 and sum(len(q["points"]) for q in qs) == 38


def test_forced_team_uses_old_planner(capsys):
    """补充实验：主编用 r1；汇总表里显示"编辑部"。"""
    from eval.route_check import PLANNER_R1

    def script(n, kw):
        if kw["messages"][0]["content"] == wide.COVERAGE_SYSTEM:
            return reply(content='{"hits": [1]}')
        if is_planner_call(kw) and kw["messages"][0]["content"] == PLANNER_R1:
            return reply(content='{"sub_questions": ["甲", "乙"]}')
        return reply(content='{"problems": []}' if is_planner_call(kw) else "报告")

    q = {"id": "wide-x", "question": "问", "points": ["p1", "p2"]}
    fake = FakeClient(script)
    rows = [asyncio.run(wide.run_one(fake, "fake", 8, q, a)) for a in wide.FORCED]
    assert rows[1]["route"] == "team"
    wide.print_summary(rows)
    assert "编辑部" in capsys.readouterr().out
