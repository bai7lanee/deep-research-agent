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


def test_cut_on_assistant_with_calls_is_fine():
    msgs = with_tools_at_10()
    assert compress_cut(msgs, 1, 20, 9) == 10, "k=9 时切点是 [10] 纸条本身，不用挪（纸条和回执都留在窗口里）"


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
                assert summarized + k <= cut <= len(msgs), f"新书签 {cut} 应该在 书签+k 和 len(messages) 之间" + where
                if cut < len(msgs):
                    assert msgs[cut]["role"] != "tool", f"新书签 {cut} 落在了回执上" + where
                    assert cut == summarized + k or msgs[cut - 1]["role"] == "tool", "只有跳过回执时才往后挪" + where


def test_does_not_modify_messages():
    msgs = with_tools_at_10()
    before = copy.deepcopy(msgs)
    compress_cut(msgs, 1, 20, 10)
    assert msgs == before, "compress_cut 只算下标，不能改托盘"


def test_cut_does_not_run_past_end():
    """一轮中途（tools 工位刚干完）托盘末尾全是回执，切点往后挪会一路挪到末尾。"""
    msgs = [S(), U("q"), A(calls=["a", "b", "c"]), T("a"), T("b"), T("c")]
    assert compress_cut(msgs, 1, 2, 2) == 6, "切点 3 是回执，3、4、5 全是回执，挪到 6（= len）就该停，不能越界"
