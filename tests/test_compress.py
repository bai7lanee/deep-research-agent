"""D6-4 第 1 步：压缩切点 compress_cut（纯函数，只算下标，不问 LLM）。

    uv run pytest tests/test_compress.py -x
"""

import copy

from app.graph_agent import compress_cut
from tests.test_window import A, S, T, U


def plain(total: int) -> list[dict]:
    """[0] system + 1..total 条普通消息（user / assistant 交替，没有纸条）。"""
    msgs = [S()]
    for i in range(1, total + 1):
        msgs.append(U(f"问{i}") if i % 2 else A(f"答{i}"))
    return msgs


# ─────────────── 第 1 关：够不够 n + k ───────────────


def test_not_enough_returns_none():
    assert compress_cut(plain(29), 1, 20, 10) is None, "书签 1、窗口 29 条，不到 30，不压"
    assert compress_cut(plain(39), 11, 20, 10) is None, "书签 11、窗口 29 条，不压（时间线 ③）"
    assert compress_cut(plain(5), 1, 20, 10) is None, "刚开聊，远远不够"


def test_enough_returns_new_bookmark():
    assert compress_cut(plain(30), 1, 20, 10) == 11, "时间线 ②：窗口 30 条，压 [1..10]，新书签 11"
    assert compress_cut(plain(40), 11, 20, 10) == 21, "时间线 ④：窗口 30 条，压 [11..20]，新书签 21"
    assert compress_cut(plain(35), 1, 20, 10) == 11, "窗口超过 30 条也是一次只压 k 条"


# ─────────────── 第 2 关：切点不能落在回执上 ───────────────


def with_tools_at_10() -> list[dict]:
    """检查题 3 的场景：[10] 是带 2 张纸条的 assistant，[11][12] 是回执，一共 1+30 条。"""
    msgs = plain(9)  # [0..9]
    msgs += [A(calls=["call_a", "call_b"]), T("call_a"), T("call_b")]  # [10] [11] [12]
    for i in range(13, 31):
        msgs.append(U(f"问{i}") if i % 2 else A(f"答{i}"))
    return msgs


def test_cut_moves_past_receipts():
    msgs = with_tools_at_10()
    assert len(msgs) == 31
    assert compress_cut(msgs, 1, 20, 10) == 13, "切点 11 是回执，要往后挪到 13，让 [10][11][12] 一起进摘要"


def test_cut_on_assistant_moves_to_next_user():
    msgs = with_tools_at_10()
    assert compress_cut(msgs, 1, 20, 9) == 13, "规矩 ④：k=9 时切点 [10] 是纸条，不是 user → 往后挪到下一条 user [13]"


# ─────────────── 第 3 关：规矩总检查 + 不改托盘 ───────────────


def test_rules_hold():
    msgs = with_tools_at_10()
    for summarized in (1, 2, 5):
        for n in range(1, 25):
            for k in range(1, 15):
                cut = compress_cut(msgs, summarized, n, k)
                where = f"（书签 {summarized}，n={n}，k={k}）"
                if len(msgs) - summarized < n + k:
                    assert cut is None, "不够 n+k 条应该返回 None" + where
                    continue
                assert cut is not None, "够 n+k 条应该返回新书签" + where
                start = summarized + k
                users = [i for i in range(start, len(msgs)) if msgs[i]["role"] == "user"]
                if users:
                    assert cut == users[0], f"后面有 user，应该切在第一条 user [{users[0]}] 上，实际 {cut}" + where
                else:
                    want = start
                    while want < len(msgs) and msgs[want]["role"] == "tool":
                        want += 1
                    assert cut == want, f"后面没有 user，应该退回规矩 ③（跳过回执）→ {want}，实际 {cut}" + where


def sum1_tray() -> list[dict]:
    """真机验收 sum-1 第 4 轮开始时的托盘（12 条）。"""
    return [
        S(),
        U("我叫小明…"), A("好的，小明…"),
        U("帮我算 23*47"), A(calls=["c1"]), T("c1", "1081"), A("23×47=1081…"),
        U("现在几点？"), A(calls=["c2"]), T("c2", "20:27"), A("现在是…20:27"),
        U("我叫什么？…"),
    ]


def test_real_bug_question_and_answer_stay_together():
    """真机验收第 4 轮：原来切在 8，把"现在几点？"[7] 压进摘要、回答 [10] 留在窗口 → 摘要说"尚未回应"。"""
    msgs = sum1_tray()
    cut = compress_cut(msgs, 6, 4, 2)
    assert cut == 11, f"切点 8 不是 user，应该往后挪到 [11]，实际 {cut}"
    assert msgs[7] in msgs[6:cut] and msgs[10] in msgs[6:cut], "问 [7] 和答 [10] 要一起进摘要"


def test_does_not_modify_messages():
    msgs = with_tools_at_10()
    before = copy.deepcopy(msgs)
    compress_cut(msgs, 1, 20, 10)
    assert msgs == before, "compress_cut 只算下标，不能改托盘"


def test_cut_does_not_run_past_end():
    """一轮中途（tools 工位刚干完）托盘末尾全是回执，切点往后挪会一路挪到末尾。"""
    msgs = [S(), U("q"), A(calls=["a", "b", "c"]), T("a"), T("b"), T("c")]
    assert compress_cut(msgs, 1, 2, 2) == 6, "切点 3 是回执，3、4、5 全是回执，挪到 6（= len）就该停，不能越界"
