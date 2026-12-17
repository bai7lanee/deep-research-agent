"""D6-3：滑动窗口。

只测 window() 本身（纯函数，不用图），含规矩 ④：钉住这一轮的问题。
D6-4 起两个工位改用 context()，工位的测试搬到了 tests/test_summary_graph.py。
    uv run pytest tests/test_window.py -x
"""

import copy

from app.graph_agent import window


def S(c="sys"):
    return {"role": "system", "content": c}


def U(c):
    return {"role": "user", "content": c}


def A(c=None, calls=()):
    d = {"role": "assistant", "content": c}
    if calls:
        d["tool_calls"] = [{"id": i, "type": "function", "function": {"name": "calculator", "arguments": "{}"}} for i in calls]
    return d


def T(call_id, c="r"):
    return {"role": "tool", "tool_call_id": call_id, "content": c}


# 讲解里那个托盘，下标 0～9
TRAY = [
    S(),                                   # [0]
    U("我叫小明，算 23*47，再看看几点"),   # [1]
    A(calls=["call_1", "call_2"]),         # [2] 纸条
    T("call_1", "1081"),                   # [3] 回执
    T("call_2", "14:00"),                  # [4] 回执
    A("1081，现在 14 点"),                 # [5]
    U("再乘以 2"),                         # [6]
    A(calls=["call_3"]),                   # [7]
    T("call_3", "2162"),                   # [8]
    A("2162"),                             # [9]
]


# ─────────────── 第 1 关：短对话原样带上 ───────────────


def test_short_tray_unchanged():
    assert window(TRAY, 20) == TRAY, "消息不到 n 条时应该全部带上"
    assert window(TRAY, 9) == TRAY, "system 之外刚好 9 条、n=9，也应该全部带上"


# ─────────────── 第 2 关：system + 最近 n 条 ───────────────


def test_keeps_system_and_last_n():
    assert window(TRAY, 4) == [TRAY[0]] + TRAY[6:], "n=4 应该是 [0] + [6..9]"
    assert window(TRAY, 1) == [TRAY[0], TRAY[6], TRAY[9]], "n=1 应该是 [0] + [6] + [9]（规矩 ④：钉上最后一条 user）"
    assert window(TRAY, 5) == [TRAY[0]] + TRAY[5:], "n=5 应该是 [0] + [5..9]"


# ─────────────── 第 3 关：扔掉孤儿回执 ───────────────


def test_drops_orphan_receipts():
    assert window(TRAY, 6) == [TRAY[0]] + TRAY[5:], "n=6 起点落在 [4]（孤儿回执），应该往后挪到 [5]"
    assert window(TRAY, 7) == [TRAY[0]] + TRAY[5:], "n=7 起点落在 [3]，[3][4] 都是孤儿，要连着扔掉"
    assert window(TRAY, 8) == [TRAY[0]] + TRAY[2:], "n=8 起点是 [2] 纸条本身，不用挪"


# 一轮里连调 4 次工具（检查题 4 的场景），下标 0～9
LONG_TURN = [S(), U("帮我查一个难问题")]
for _k in range(1, 5):
    LONG_TURN += [A(calls=[f"call_{_k}"]), T(f"call_{_k}")]


def last_user_index(tray):
    for i in range(len(tray) - 1, 0, -1):
        if tray[i]["role"] == "user":
            return i
    return None


def test_pins_current_question():
    """规矩 ④：这一轮的问题被挤出最近 n 条时，钉在 system 后面。"""
    assert window(LONG_TURN, 6) == [LONG_TURN[0], LONG_TURN[1]] + LONG_TURN[4:], \
        "n=6：[1] 不在最近 6 条里，应该是 [0] + [1] + [4..9]"
    assert window(LONG_TURN, 3) == [LONG_TURN[0], LONG_TURN[1]] + LONG_TURN[8:], \
        "n=3：最近 3 条 [7..9] 先扔掉孤儿 [7]，再钉上 [1] → [0] + [1] + [8..9]"


def test_no_duplicate_when_question_already_in_window():
    """检查题 3：最后一条 user 已经在最近 n 条里，就不能再钉一次。"""
    w = window(TRAY, 4)
    assert w == [TRAY[0]] + TRAY[6:], "n=4 时 [6] 本来就在窗口里，应该还是 [0] + [6..9]"
    assert sum(m is TRAY[6] for m in w) == 1, "[6] 在窗口里出现了不止一次"


def test_only_system():
    assert window(TRAY[:1], 3) == [TRAY[0]], "托盘只有 system、没有 user 时，窗口就是 [system]"


def test_rules_hold_for_every_tray_and_n():
    """把两个托盘的每个前缀（模拟聊到一半的各个时刻）× n=1..10 都试一遍，检查四条规矩。"""
    for name, full in (("TRAY", TRAY), ("LONG_TURN", LONG_TURN)):
        for length in range(1, len(full) + 1):
            tray = full[:length]
            last_u = last_user_index(tray)
            for n in range(1, 11):
                w = window(tray, n)
                where = f"（{name} 前 {length} 条，n={n}）"
                assert w[0] is tray[0], "第 0 条必须是 system" + where
                assert len(w) <= n + 2, f"最多 n+2 条，实际 {len(w)} 条" + where
                body = w[1:]

                def is_tail(part):
                    return part == tray[len(tray) - len(part):]

                if last_u is not None:
                    assert sum(m is tray[last_u] for m in w) == 1, "这一轮的问题（最后一条 user）必须在窗口里，而且只出现一次" + where
                pinned_ok = last_u is not None and bool(body) and body[0] is tray[last_u] and is_tail(body[1:])
                assert is_tail(body) or pinned_ok, "system 后面必须是：托盘末尾连续的一段，或者 钉上的 user + 末尾连续的一段" + where
                ids_in_window = {c["id"] for m in w for c in m.get("tool_calls", [])}
                for m in w:
                    if m["role"] == "tool":
                        assert m["tool_call_id"] in ids_in_window, f"回执 {m['tool_call_id']} 的纸条不在窗口里" + where


# ─────────────── 第 4 关：托盘一条不动 ───────────────


def test_does_not_modify_tray():
    tray = copy.deepcopy(TRAY)
    window(tray, 3)
    window(tray, 6)
    assert tray == TRAY, "window 改了传进来的列表！托盘里那一份不能动"
