"""D8-4：评测指标（测你写的 eval/metrics.py）。纯函数，不花钱。

    uv run pytest tests/test_eval_metrics.py -x
"""

import pytest

from app.agent_core import LlmLog
from eval.metrics import cost, percentile, rate, tool_marks

D, W, C, T = "search_tidb_docs", "web_search", "calculator", "get_current_time"


# ─────────────── 第 1 关：tool_marks（上一轮那三道题 + 两道补充） ───────────────


@pytest.mark.parametrize(
    "expected, called, marks",
    [
        # 打招呼也上网搜了：召回不适用；多调了；不调用率记失败
        ([], [W], {"recall": None, "no_extra": 0, "exact": 0, "no_call": 0}),
        # 打招呼，什么工具都没调：全对
        ([], [], {"recall": None, "no_extra": 1, "exact": 1, "no_call": 1}),
        # 漏了 web_search；search_tidb_docs 调 2 次只算一次
        ([D, W], [D, D], {"recall": 0, "no_extra": 1, "exact": 0, "no_call": None}),
        # 完全选对
        ([T], [T], {"recall": 1, "no_extra": 1, "exact": 1, "no_call": None}),
        # 该查的查了，但多上了一次网（顺序不影响）
        ([D], [W, D], {"recall": 1, "no_extra": 0, "exact": 0, "no_call": None}),
        # 该用工具却一个都没用
        ([C], [], {"recall": 0, "no_extra": 1, "exact": 0, "no_call": None}),
    ],
)
def test_tool_marks(expected, called, marks):
    assert tool_marks(expected, called) == marks


def test_tool_marks_returns_plain_ints():
    """标记要是 0/1（int），不是 True/False，存成 JSON、算平均都更直观。"""
    m = tool_marks([T], [T])
    assert type(m["exact"]) is int and type(m["recall"]) is int


# ─────────────── 第 2 关：rate ───────────────


def test_rate_skips_none():
    assert rate([1, 0, None, 1, None]) == pytest.approx(2 / 3)


def test_rate_all_none_or_empty():
    assert rate([None, None]) is None
    assert rate([]) is None


# ─────────────── 第 3 关：percentile（对照 numpy 默认算法算好的值） ───────────────


LAT = [2, 3, 3, 4, 4, 5, 5, 6, 9, 30]


@pytest.mark.parametrize("q, value", [(50, 4.5), (90, 11.1), (0, 2), (100, 30), (25, 3.25)])
def test_percentile(q, value):
    assert percentile(LAT, q) == pytest.approx(value)


def test_percentile_unsorted_and_untouched():
    data = [30, 2, 9, 4, 3, 5, 6, 5, 4, 3]
    assert percentile(data, 50) == pytest.approx(4.5)
    assert data == [30, 2, 9, 4, 3, 5, 6, 5, 4, 3], "不要改传进来的列表"


def test_percentile_single_and_empty():
    assert percentile([7], 90) == 7
    with pytest.raises(ValueError):
        percentile([], 50)


# ─────────────── 第 4 关：cost ───────────────

PRICE = {"input_miss": 2, "input_hit": 0.2, "output": 3}  # 为测试编的单价（元 / 百万 token）


def test_cost_with_cache():
    log = LlmLog("llm", prompt_tokens=3500, completion_tokens=20, cache_hit_tokens=1000, duration_ms=1)
    assert cost(log, PRICE) == pytest.approx(0.00526)


def test_cost_without_cache():
    log = LlmLog("llm", prompt_tokens=1000, completion_tokens=30, cache_hit_tokens=0, duration_ms=1)
    assert cost(log, PRICE) == pytest.approx((1000 * 2 + 30 * 3) / 1e6)
