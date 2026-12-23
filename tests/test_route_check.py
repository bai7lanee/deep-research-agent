"""D10-3：路由练习题和打分（不调 LLM）。"""

from app.research_graph import PLANNER_PROMPT, PLANNER_PROMPT_VERSION
from eval.route_check import MIN_SINGLE, MIN_TEAM, PROMPTS, SETS, reason_of, route_of, score
from eval.run_agent_eval import EVAL_DIR, RAG_QUESTIONS, load_jsonl


def row(expect, n=None):
    return {"question": "q", "expect": expect} | ({"error": "X"} if n is None else {"sub_questions": ["a"] * n})


def test_route_same_rule_as_dispatch():
    assert [route_of(row("team", n)) for n in (1, 2, 4)] == ["single", "team", "team"]


def test_score_counts_errors_as_wrong_and_skips_either():
    s = score([row("team", 3), row("team", 1), row("single", 1), row("single"), row("either", 4)])
    assert (s["team"]["right"], s["team"]["n"]) == (1, 2)
    assert (s["single"]["right"], s["single"]["n"]) == (1, 2)
    assert not s["passed"]


def test_score_pass_line():
    good = [row("team", 2)] * MIN_TEAM + [row("team", 1)] + [row("single", 1)] * MIN_SINGLE + [row("single", 2)]
    assert score(good)["passed"]


def test_practice_does_not_overlap_eval():
    """练习题和考试题（80 道 + 5 道宽题）不能重复，否则等于先看了试卷。"""
    practice = load_jsonl(SETS["practice"])
    exam = load_jsonl(RAG_QUESTIONS) + load_jsonl(EVAL_DIR / "questions-wide.jsonl")
    assert not {q["question"] for q in practice} & {q["question"] for q in exam}
    assert not {q["id"] for q in practice} & {q["id"] for q in exam}


def test_prompt_examples_not_from_question_sets():
    """提示词里的例子也不能是练习题或考试题。"""
    for path in (*SETS.values(), EVAL_DIR / "questions-wide.jsonl"):
        for q in load_jsonl(path):
            assert q["question"] not in PLANNER_PROMPT


def test_current_prompt_registered():
    assert PROMPTS[PLANNER_PROMPT_VERSION] == PLANNER_PROMPT


def test_reason_of():
    assert reason_of('{"reason": "同一个参数", "sub_questions": ["a"]}') == "同一个参数"
    assert reason_of("乱码") == "" and reason_of("[]") == ""
