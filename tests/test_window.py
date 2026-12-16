"""D6-3：滑动窗口。

第 1～4 关只测 window() 本身（含规矩 ④：钉住这一轮的问题）（纯函数，不用图）；第 5～6 关测 llm / fallback 两个工位有没有用上窗口。
    uv run pytest tests/test_window.py -x
"""

import asyncio
import copy

from app.agent_core import FALLBACK_HINT
from app.graph_agent import build_graph, initial_state, recursion_limit, window
from tests.test_agent_core import FakeClient, note, reply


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


# ─────────────── 第 5～6 关：工位用上窗口 ───────────────


def run_graph(script, max_steps, window_size):
    fake = FakeClient(script)
    app = build_graph(fake, "fake", max_steps, window_size=window_size)
    final = asyncio.run(app.ainvoke(initial_state("测试"), {"recursion_limit": recursion_limit(max_steps)}))
    return fake, final


def test_llm_node_uses_window():
    """一轮里连调 4 次工具，第 5 次才回答。window_size=3。"""

    def script(n, kw):
        if n <= 4:
            return reply(tool_calls=[note(f"call_{n}", "calculator", '{"expression": "1+1"}')])
        return reply(content="好了")

    fake, final = run_graph(script, max_steps=8, window_size=3)
    assert len(final["messages"]) == 2 + 4 * 2 + 1, "托盘要整本保留（system、user、4×(纸条+回执)、回答），不能被裁"
    for i, call in enumerate(fake.calls, 1):
        assert call["messages"][0]["role"] == "system", f"第 {i} 次问 LLM，第一条不是 system"
        assert len(call["messages"]) <= 5, f"第 {i} 次问 LLM 发了 {len(call['messages'])} 条，window_size=3 最多 5 条"
        assert call["messages"][1] == {"role": "user", "content": "测试"}, f"第 {i} 次问 LLM 时，用户的问题不在 system 后面（规矩 ④）"
    before_last_call = final["messages"][:-1]
    assert fake.calls[-1]["messages"] == window(before_last_call, 3), "llm 工位交给 LLM 的应该是 window(托盘, window_size)"
    assert fake.calls[-1].get("tools"), "llm 工位还要带工具清单"


def test_fallback_node_uses_window():
    """每次都开纸条，max_steps=3 → 保险丝断，走兜底。window_size=3。"""
    fake, final = run_graph(
        lambda n, kw: reply(content="兜底回答") if n == 4 else reply(tool_calls=[note(f"call_{n}", "calculator", '{"expression": "1+1"}')]),
        max_steps=3,
        window_size=3,
    )
    last = fake.calls[-1]
    assert not last.get("tools"), "兜底那次不带工具清单"
    assert last["messages"][-1] == {"role": "user", "content": FALLBACK_HINT}, "兜底提示要拼在最后"
    assert last["messages"] == window(final["messages"][:-1], 3) + [{"role": "user", "content": FALLBACK_HINT}], \
        "fallback 工位交给 LLM 的应该是 window(托盘, window_size) + 兜底提示"
    assert all(m["content"] != FALLBACK_HINT for m in final["messages"]), "兜底提示不能进托盘"
