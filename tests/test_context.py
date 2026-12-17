"""D6-4 第 2 步（上）：turn_input 的两个新格子 + context()（纯函数，不问 LLM）。

    uv run pytest tests/test_context.py -x
"""

import copy

from app.checkpoint import turn_input
from app.graph_agent import SUMMARY_PREFIX, context
from tests.test_window import LONG_TURN, TRAY


# ─────────────── 第 1 关：开单 ───────────────


def test_new_thread_starts_with_empty_summary():
    d = turn_input("你好", is_new_thread=True)
    assert d.get("summary") == "", "新对话还没有摘要，放空字符串（不是 None：后面要拿它拼字符串）"
    assert d.get("summarized") == 1, "新对话什么都没压，书签放在 1，messages[1:] 全在窗口里"


def test_later_turn_keeps_summary_and_bookmark():
    d = turn_input("第二问", is_new_thread=False)
    assert "summary" not in d, "老对话不能传 summary：它是【覆盖】的格子，传空字符串会把攒下来的摘要清空"
    assert "summarized" not in d, "老对话不能传 summarized：传 1 会把书签打回开头，窗口变回整本历史"


# ─────────────── 第 2 关：没摘要、没压过 → 原样 ───────────────


def test_no_summary_is_whole_tray():
    assert context(TRAY, "", 1) == TRAY, "没摘要、书签在 1：交给 LLM 的就是整本托盘"


# ─────────────── 第 3 关：摘要接进 system，窗口从书签开始 ───────────────


def merged_system(tray, summary):
    return {"role": "system", "content": tray[0]["content"] + "\n\n" + SUMMARY_PREFIX + summary}


def test_summary_goes_into_system():
    got = context(TRAY, "小明问过 23*47=1081", 6)
    assert got[0] == merged_system(TRAY, "小明问过 23*47=1081"), "摘要要接在 system 的 content 后面，中间空一行"
    assert got[1:] == TRAY[6:], "书签 6：[6] 是这一轮的 user，已经在窗口里，不用钉；后面是 [6..9] 原文"


# ─────────────── 第 4 关：这一轮的问题被压进摘要了 → 钉住 ───────────────


def test_pins_question_when_compressed():
    got = context(LONG_TURN, "用户问了一个难问题，已查过两次", 6)
    assert got[0] == merged_system(LONG_TURN, "用户问了一个难问题，已查过两次")
    assert got[1] is LONG_TURN[1] or got[1] == LONG_TURN[1], "[1] 是这一轮的问题，在书签 6 之前，要钉在 system 后面"
    assert got[2:] == LONG_TURN[6:], "钉住的问题后面是 messages[6:] 原文"


def test_no_duplicate_pin():
    got = context(LONG_TURN, "摘要", 1)
    assert sum(m == LONG_TURN[1] for m in got) == 1, "书签 1 时 [1] 本来就在窗口里，不能再钉一次"


# ─────────────── 第 5 关：托盘一条不动 ───────────────


def test_does_not_modify_tray():
    tray = copy.deepcopy(TRAY)
    context(tray, "一段摘要", 6)
    assert tray == TRAY, "context 改了托盘！最容易犯的是直接改了 system 那条字典的 content"


def test_only_system_no_user():
    """托盘里一条 user 都没有（只有 system）：没有要钉的问题，不能报错。"""
    only = [TRAY[0]]
    assert context(only, "", 1) == only
    assert context(only, "一段摘要", 1)[0] == merged_system(only, "一段摘要")
