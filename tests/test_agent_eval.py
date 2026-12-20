"""D8-5：评测脚本的汇总部分（Claude 写的脚手架，用你的 metrics 函数）。不调 LLM。"""

from eval.run_agent_eval import parse_judge, question_cost, summarize


def llm(node="llm", p=1000, c=100, hit=0):
    return {"node": node, "prompt_tokens": p, "completion_tokens": c, "cache_hit_tokens": hit, "duration_ms": 10}


def test_parse_judge():
    assert parse_judge('{"correct": 1, "reason": "对"}') == {"correct": 1, "reason": "对"}
    assert parse_judge('```json\n{"correct": 0, "reason": "错"}\n```')["correct"] == 0
    assert parse_judge("我觉得是对的")["correct"] is None
    assert parse_judge(None)["correct"] is None


def test_question_cost_sums_all_logs():
    row = {"llm_logs": [llm(p=1_000_000, c=0), llm("summary", p=0, c=1_000_000)]}
    assert abs(question_cost(row) - (0.3 + 1.2)) < 1e-9


ROWS = [
    {"kind": "rag", "type": "multi", "rag_correct": [1, 0], "correct": 1, "latency_ms": 2000,
     "tools_called": ["search_tidb_docs"], "tool_status": ["ok"], "llm_logs": [llm(), llm()]},
    {"kind": "rag", "type": "multi", "rag_correct": [1, 1], "correct": None, "latency_ms": 4000,
     "tools_called": [], "tool_status": [], "llm_logs": [llm()]},
    {"kind": "rag", "type": "real", "rag_correct": [0, 0], "error": "TimeoutError: x", "latency_ms": 9000},
    {"kind": "tools", "type": "none", "expected": [], "tools_called": ["web_search"], "tool_status": ["error"],
     "latency_ms": 1000, "llm_logs": [llm(), llm()]},
    {"kind": "tools", "type": "docs", "expected": ["search_tidb_docs"], "tools_called": ["search_tidb_docs"] * 2,
     "tool_status": ["ok", "ok"], "latency_ms": 3000, "llm_logs": [llm(), llm(), llm()]},
]


def test_summarize_rag():
    s = summarize(ROWS)["rag"]
    assert s["multi"]["rag_correct"] == 0.75  # (0.5 + 1) / 2
    assert s["multi"]["agent_correct"] == 1.0  # 阅卷失败的 None 不计
    assert s["multi"]["judge_failed"] == 1
    assert s["multi"]["avg_steps"] == 1.5
    assert s["all"]["crashed"] == 1 and s["all"]["n"] == 3
    assert s["real"]["agent_correct"] is None  # 唯一一道崩了


def test_summarize_tools():
    s = summarize(ROWS)["tools"]
    assert s["none"]["no_call"] == 0 and s["none"]["recall"] is None
    assert s["docs"]["exact"] == 1
    assert s["all"]["exact"] == 0.5 and s["all"]["tool_ok"] == 2 / 3


def test_judge_v3_only_changes_unanswerable_clause():
    """v3 只改不可回答题那一段：能答的题判分标准和 v2 一字不差。"""
    from eval.run_agent_eval import JUDGE_SYSTEM, JUDGE_SYSTEM_V3, judge_version_for

    assert JUDGE_SYSTEM_V3 != JUDGE_SYSTEM
    assert "标注来自网络搜索" in JUDGE_SYSTEM_V3 and "标注来自网络搜索" not in JUDGE_SYSTEM
    head = JUDGE_SYSTEM.split("不可回答题")[0]
    assert JUDGE_SYSTEM_V3.startswith(head), "不可回答题之前的部分必须和 v2 完全一样"
    assert judge_version_for({"type": "unanswerable_far"}) == "v3"
    assert judge_version_for({"type": "real"}) == "v2"
