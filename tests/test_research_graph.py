"""D9：深度研究（多 Agent）。测试按步骤排，一步一步攻克：

    uv run pytest tests/test_research_graph.py -x

第 1 步：托盘的放法、parse_plan、主编工位（全部用假 LLM，不花钱）
第 2 步：Send 派单、记者（单 Agent 子图）、改编号、并行、出错不连累别人
第 3 步：render_report、join 汇总
D10-1：资料卡模板、extract_sources（从工具日志抽出处）

    uv run pytest tests/test_research_graph.py -x -k sources     # 只跑 D10-1 的

D10-2：全局编号、越界检查、资料卡换编号

    uv run pytest tests/test_research_graph.py -x -k "number or check"     # 只跑你写的两个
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
    NO_FINDINGS,
    initial_research_state,
    parse_plan,
    render_report,
    researcher_question,
    source_texts,
    split_claims,
    RESEARCHER_TEMPLATE,
    BAD_CITATION,
    UNVERIFIED,
    WRITER_PROMPT,
    check_citations,
    cite_card,
    extract_sources,
    number_sources,
)
from tests.test_agent_core import FakeClient, note, reply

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


def is_planner_call(kw) -> bool:
    """主编那次请求开了 JSON 模式，记者的请求没开，靠这个区分。"""
    return "response_format" in kw


def is_writer_call(kw) -> bool:
    """D10-2：Writer 的请求，system 消息是 WRITER_PROMPT。"""
    return kw["messages"][0]["content"] == WRITER_PROMPT


def is_researcher_call(kw) -> bool:
    return not is_planner_call(kw) and not is_writer_call(kw)


def run_planner(content):
    # 第 2 步接上记者以后，记者也会问 LLM：记者一律直接回答"答"，这几关只看主编
    fake = FakeClient(lambda n, kw: reply(content=content if is_planner_call(kw) else "答"))
    app = build_research_graph(fake, "fake")
    final = asyncio.run(app.ainvoke(initial_research_state(Q)))
    return final, fake


def test_planner_splits_question():
    final, fake = run_planner('{"sub_questions": ["子问题 1", "子问题 2"]}')
    assert final["sub_questions"] == ["子问题 1", "子问题 2"]
    planner_calls = [c for c in fake.calls if is_planner_call(c)]
    assert len(planner_calls) == 1, "主编只问一次 LLM"
    call = planner_calls[0]
    assert not call.get("tools"), "主编只拆问题，不带工具清单"
    assert call["response_format"] == {"type": "json_object"}
    assert call["messages"] == [
        {"role": "system", "content": PLANNER_PROMPT},
        {"role": "user", "content": Q},
    ]
    assert [log.node for log in final["llm_logs"]].count("planner") == 1


def test_planner_bad_output_degrades():
    final, _ = run_planner("这个问题不用拆")
    assert final["sub_questions"] == [Q]


def test_planner_prompt_mentions_json_and_limit():
    assert "json" in PLANNER_PROMPT.lower(), "DeepSeek 的 JSON 模式要求提示词里有 json 字样"
    assert str(MAX_SUB_QUESTIONS) in PLANNER_PROMPT


# ═══════════════════════ 第 2 步：派单 + 记者 ═══════════════════════
#
# 假 LLM 的剧本：主编拆成 甲、乙、丙 三个子问题；每个记者先算一道题（纸条编号【都叫 call_1】，故意撞车），再回答。
# 记者是并行的，几个记者的请求会交错到达，所以剧本不能按"第几次调用"来写，要看请求内容认出是哪个记者。

SUBS = {"子问题甲": "1+1", "子问题乙": "2+2", "子问题丙": "3+3"}
PLAN = '{"sub_questions": ["子问题甲", "子问题乙", "子问题丙"]}'


def which_sub(kw) -> str:
    """从记者的请求里认出是哪个子问题（第 1 条 user 消息里带着子问题原文）。"""
    text = kw["messages"][1]["content"]
    return next(s for s in SUBS if s in text)


def research_script(n, kw):
    if is_planner_call(kw):
        return reply(content=PLAN)
    if is_writer_call(kw):
        return reply(content="写好的报告")
    sub = which_sub(kw)
    if kw["messages"][-1]["role"] == "user":  # 记者第一次问：写一张纸条
        return reply(tool_calls=[note("call_1", "calculator", f'{{"expression": "{SUBS[sub]}"}}')])
    return reply(content=f"{sub}的答案")  # 拿到回执后：回答


def run_research(script=research_script, client=None):
    fake = client or FakeClient(script)
    app = build_research_graph(fake, "fake")
    final = asyncio.run(app.ainvoke(initial_research_state(Q)))
    return final, fake


def by_index(findings):
    """按 index 排好再比，不依赖合并顺序。"""
    return sorted(findings, key=lambda f: f["index"])


# ─────────────── 第 2 步 · 第 1 关：图的形状 ───────────────


def test_research_graph_nodes():
    app = build_research_graph(FakeClient(research_script), "fake")
    nodes = set(app.get_graph().nodes) - {"__start__", "__end__"}
    assert nodes == {"planner", "single", "researcher", "writer"}, f"工位应该是 planner、single、researcher、writer，现在是 {nodes}"


# ─────────────── 第 2 步 · 第 2 关：派单（dispatch） ───────────────


def test_one_researcher_per_sub_question():
    final, fake = run_research()
    first_asks = [c for c in fake.calls if is_researcher_call(c) and c["messages"][-1]["role"] == "user"]
    assert len(first_asks) == 3, f"3 个子问题应该派出 3 个记者，实际记者开口了 {len(first_asks)} 次"


def test_card_content_reaches_researcher():
    """记者收到的 user 消息 = researcher_question(派工单)：index 从 1 数，带原问题和自己的子问题。"""
    final, fake = run_research()
    got = sorted(c["messages"][1]["content"] for c in fake.calls
                 if is_researcher_call(c) and c["messages"][-1]["role"] == "user")
    expected = sorted(
        researcher_question({"index": i, "question": Q, "sub_question": s})
        for i, s in enumerate(SUBS, start=1)
    )
    assert got == expected, "派工单的内容不对：question 应该是原问题，sub_question 是各自的子问题"


# ─────────────── 第 2 步 · 第 3 关：稿子（findings） ───────────────


def test_findings_collected_from_all_researchers():
    final, _ = run_research()
    assert len(final["findings"]) == 3, (
        f"应该收到 3 份稿子，实际 {len(final['findings'])} 份。"
        "（0 份：改单里的键是不是拼错了？托盘里没有的键会被悄悄扔掉，不报错）"
    )
    assert by_index(final["findings"]) == [
        {"index": 1, "sub_question": "子问题甲", "answer": "子问题甲的答案", "ok": True},
        {"index": 2, "sub_question": "子问题乙", "answer": "子问题乙的答案", "ok": True},
        {"index": 3, "sub_question": "子问题丙", "answer": "子问题丙的答案", "ok": True},
    ]


def test_researcher_internals_stay_in_subgraph():
    """记者托盘里的 messages、steps 等格子不该出现在编辑部托盘里。"""
    final, _ = run_research()
    assert set(final) == {"question", "sub_questions", "findings", "report", "tool_logs", "llm_logs"}


# ─────────────── 第 2 步 · 第 4 关：日志（改编号、记账） ───────────────


def test_tool_logs_renamed_no_collision():
    final, _ = run_research()
    logs = final["tool_logs"]
    assert set(logs) == {"r1:call_1", "r2:call_1", "r3:call_1"}, (
        f"3 个记者的纸条都叫 call_1，key 要改成 r{{index}}:call_1 才不会互相覆盖，现在是 {set(logs)}"
    )
    assert logs["r2:call_1"].result == "4", "r2 是子问题乙（2+2），对应关系错了"
    assert all(log.llm_call_id == "call_1" for log in logs.values()), "只改字典的 key，ToolLog 本身不动"


def test_llm_logs_include_all_researchers():
    final, _ = run_research()
    nodes = [log.node for log in final["llm_logs"]]
    assert nodes.count("planner") == 1
    assert nodes.count("llm") == 6, f"3 个记者各问 2 次 LLM，应该有 6 张 llm 账单，实际 {nodes.count('llm')} 张"


# ─────────────── 第 2 步 · 第 5 关：真的是并行 ───────────────


class SlowFake(FakeClient):
    """每次请求要等 0.05 秒（模拟网络），同时记下"最多有几个请求同时在路上"。"""

    def __init__(self, script):
        super().__init__(script)
        self.in_flight = 0
        self.max_in_flight = 0

    async def _create(self, **kwargs):
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(0.05)
        self.in_flight -= 1
        return await super()._create(**kwargs)


def test_researchers_run_in_parallel():
    slow = SlowFake(research_script)
    run_research(client=slow)
    assert slow.max_in_flight == 3, (
        f"3 个记者应该同时向 LLM 发请求，最多同时在路上的只有 {slow.max_in_flight} 个。"
        "（researcher_node 里是不是有地方没 await、或者用了同步调用？）"
    )


# ─────────────── 第 2 步 · 第 6 关：出错不连累别人；退化成一个记者 ───────────────


def test_one_researcher_fails_others_survive():
    def script(n, kw):
        if is_researcher_call(kw) and which_sub(kw) == "子问题乙":
            raise RuntimeError("模拟 LLM 接口挂了")
        return research_script(n, kw)

    final, _ = run_research(script)
    found = by_index(final["findings"])
    assert len(found) == 3, "一个记者出错，不能让整个超步失败、别人的稿子跟着丢"
    assert [f["ok"] for f in found] == [True, False, True]
    assert found[1]["sub_question"] == "子问题乙"
    assert "RuntimeError" in found[1]["answer"]
    assert set(final["tool_logs"]) == {"r1:call_1", "r3:call_1"}


def test_bad_plan_degrades_to_single():
    """主编拆不出来 → sub_questions = [原问题] → D10-3 起走单 Agent，流程照样走完。"""

    def script(n, kw):
        if is_planner_call(kw):
            return reply(content="我不想拆")
        return reply(content="直接回答")

    final, _ = run_research(script)
    assert final["sub_questions"] == [Q]
    assert final["report"] == "直接回答"


# ═══════════════════════ 第 3 步：拼报告 + 汇总 ═══════════════════════


def finding(index, sub, answer, ok=True):
    return {"index": index, "sub_question": sub, "answer": answer, "ok": ok}


# ─────────────── 第 3 步 · 第 1 关：render_report ───────────────


def test_render_report_sorted_and_formatted():
    findings = [finding(2, "乙", "B 的答案"), finding(3, "丙", "C 的答案"), finding(1, "甲", "A 的答案")]
    assert render_report(findings) == (
        "## 子问题 1：甲\n\nA 的答案\n\n"
        "## 子问题 2：乙\n\nB 的答案\n\n"
        "## 子问题 3：丙\n\nC 的答案"
    )


def test_render_report_keeps_failed():
    report = render_report([finding(1, "甲", "A 的答案"), finding(2, "乙", "（检索失败：RuntimeError）", ok=False)])
    assert "## 子问题 2：乙\n\n（检索失败：RuntimeError）" in report, "失败的稿子也要列出来，读者要知道哪部分没查到"


def test_render_report_single():
    assert render_report([finding(1, Q, "直接回答")]) == f"## 子问题 1：{Q}\n\n直接回答"


def test_render_report_empty():
    assert render_report([]) == NO_FINDINGS


def test_render_report_does_not_change_input():
    findings = [finding(2, "乙", "B"), finding(1, "甲", "A")]
    render_report(findings)
    assert [f["index"] for f in findings] == [2, 1], "传进来的列表被排了序：它是托盘里那一份，不能动（sort 还是 sorted？）"


# ─────────────── 第 3 步 · 第 2 关：汇总接进图里（D10-2 起由 writer 汇总） ───────────────


def test_report_written_after_all_researchers():
    final, fake = run_research()
    calls = [c for c in fake.calls if is_writer_call(c)]
    assert len(calls) == 1, "Writer 等 3 个记者都交稿后只运行一次"
    text = calls[0]["messages"][1]["content"]
    assert Q in text
    assert text.index("子问题甲的答案") < text.index("子问题乙的答案") < text.index("子问题丙的答案")
    assert final["report"] == "写好的报告"


def test_report_includes_failed_researcher():
    def script(n, kw):
        if is_researcher_call(kw) and which_sub(kw) == "子问题乙":
            raise RuntimeError("模拟 LLM 接口挂了")
        return research_script(n, kw)

    final, _ = run_research(script)
    assert "（检索失败：RuntimeError）" in final["report"]


# ─────────────── D10-1 · 第 1 关：资料卡模板（Claude 写的，测试防手滑） ───────────────


def test_template_asks_for_source_cards():
    text = researcher_question({"index": 1, "question": "原问题甲", "sub_question": "子问题乙"})
    assert "原问题甲" in text and "子问题乙" in text
    assert "（出处：" in RESEARCHER_TEMPLATE, "资料卡要求每条要点注明出处"
    assert "不要写 [1]" in RESEARCHER_TEMPLATE, "出处要写路径 / 网址，不写局部编号"


# ─────────────── D10-1 · 第 2 关：extract_sources ───────────────

from app.agent_core import ToolLog  # noqa: E402


def doc_result(*paths: str) -> str:
    """模仿 search_tidb_docs 的返回：[i] 来源：路径 + 正文。"""
    return "\n\n".join(f"[{i}] 来源：{p}\n{p} 的正文片段……" for i, p in enumerate(paths, 1))


def web_result(*urls: str) -> str:
    """模仿 web_search 的返回：[i] 标题 / 网址：url / 摘要。"""
    return "\n\n".join(f"[{i}] 标题 {i}\n网址：{u}\n摘要……" for i, u in enumerate(urls, 1))


def tlog(result: str, name: str = "search_tidb_docs", status: str = "ok") -> ToolLog:
    return ToolLog("call_x", name, "{}", result, status, 10)


def test_sources_example_from_lesson():
    """讲解里的例子：B.md 两次都被查到，只留一次、排第 2；网址也要抽。"""
    logs = {
        "r1:call_1": tlog(doc_result("A.md", "B.md")),
        "r1:call_2": tlog(doc_result("B.md", "C.md")),
        "r2:call_1": tlog(web_result("https://x"), "web_search"),
    }
    assert extract_sources(logs) == ["A.md", "B.md", "C.md", "https://x"]


def test_sources_dedup_across_researchers():
    """D10-1 验收：同一个文档被两个记者都查到，只出现一次。"""
    logs = {
        "r1:call_1": tlog(doc_result("pessimistic-transaction.md")),
        "r2:call_1": tlog(doc_result("mysql-compatibility.md", "pessimistic-transaction.md")),
    }
    assert extract_sources(logs) == ["pessimistic-transaction.md", "mysql-compatibility.md"]


def test_sources_only_value_without_prefix():
    got = extract_sources({"r1:a": tlog(doc_result("br/backup-and-restore-overview.md"))})
    assert got == ["br/backup-and-restore-overview.md"], "只要冒号后面那段，不要带“[1] 来源：”"


def test_sources_strip_spaces():
    got = extract_sources({"r1:a": tlog("[1] 来源：  A.md  \n正文\n\n[2] 标题\n网址： https://y \n摘要")})
    assert got == ["A.md", "https://y"], "首尾空白要去掉"


def test_sources_keep_order_inside_one_result():
    got = extract_sources({"r1:a": tlog(doc_result("Z.md", "A.md", "M.md"))})
    assert got == ["Z.md", "A.md", "M.md"], "按出现顺序，不要排序"


def test_sources_only_at_line_start():
    """正文里夹着的“来源：”“网址：”不是出处。"""
    result = "[1] 来源：A.md\n本节内容来源：社区博客。官方网址：https://fake 仅供参考\n\n[2] 来源：B.md\n正文"
    assert extract_sources({"r1:a": tlog(result)}) == ["A.md", "B.md"], "只认【行首】的出处（re.MULTILINE + ^）"


def test_sources_degraded_search_uses_urls():
    """文档检索降级成官网搜索：结果是网页格式，按“网址：”抽。"""
    result = "（降级）知识库暂时不可用 ConnectError，以下内容来自 TiDB 官网网页搜索:\n\n" + web_result("https://docs.pingcap.com/zh/a")
    assert extract_sources({"r1:a": tlog(result, status="degraded")}) == ["https://docs.pingcap.com/zh/a"]


def test_sources_no_hits_and_errors():
    logs = {
        "r1:a": tlog("没有检索到与「X」相关的内容。可以换个关键词再查一次……"),
        "r1:b": tlog("工具出错：ReadTimeout", status="error"),
        "r1:c": tlog("12", name="calculator"),
    }
    assert extract_sources(logs) == []


def test_sources_drop_blank():
    assert extract_sources({"r1:a": tlog("[1] 标题\n网址：   \n摘要")}) == [], "去完空白是空字符串的扔掉"


def test_sources_empty():
    assert extract_sources({}) == []


# ─────────────── D10-2 · 第 1 关：number_sources ───────────────


def test_number_from_one_in_order():
    got = number_sources(["B.md", "A.md", "https://x"])
    assert got == {"B.md": 1, "A.md": 2, "https://x": 3}, "从 1 开始，按列表顺序；出处当 key，编号当 value"


def test_number_empty():
    assert number_sources([]) == {}


# ─────────────── D10-2 · 第 2 关：check_citations ───────────────


def test_check_example_from_lesson():
    report = "默认是悲观事务 [1]，没有间隙锁 [2][5]，详见 [0]。"
    assert check_citations(report, 3) == [5, 0], "越界的是 [5] 和 [0]，返回 int，按出现顺序"


def test_check_all_valid():
    assert check_citations("甲 [1]，乙 [2][3]", 3) == [], "边界 [1] 和 [3] 都合法"


def test_check_dedup():
    assert check_citations("甲 [7]，乙 [4]，丙 [7]", 3) == [7, 4], "同一个越界编号只报一次"


def test_check_two_digits():
    assert check_citations("甲 [10]，乙 [12]", 11) == [12], "按数字比，不是按字符串比"


def test_check_no_citations():
    assert check_citations("没有引用的报告", 3) == []


def test_check_no_sources():
    assert check_citations("甲 [1]", 0) == [1], "总表是空的，任何编号都越界"


def test_check_ignores_json_path():
    assert check_citations("取数组第一项用 $[0]", 3) == [], "$[0] 是 JSON 路径，不是引用"


# ─────────────── D10-2 · 第 3 关：cite_card（Claude 写） ───────────────

NUMBERS = {"A.md": 1, "br/B.md": 2, "https://x.com/a": 3}


def test_card_replaces_sources():
    card = "- 默认是悲观事务（出处：A.md）\n- 没有间隙锁（出处：br/B.md；A.md）\n- MySQL 有间隙锁（出处：https://x.com/a）"
    assert cite_card(card, NUMBERS) == "- 默认是悲观事务 [1]\n- 没有间隙锁 [1][2]\n- MySQL 有间隙锁 [3]"


def test_card_unknown_source_marked():
    assert cite_card("- 某事实（出处：C.md）", NUMBERS) == f"- 某事实{UNVERIFIED}"


def test_card_partly_unknown_keeps_known():
    assert cite_card("- 某事实（出处：C.md；A.md）", NUMBERS) == "- 某事实 [1]"


def test_card_drops_local_numbers():
    """记者不听话写了局部编号 [2]：不能留，否则会被当成全局的 2 号。"""
    assert cite_card("- 某事实[2]（出处：A.md）", NUMBERS) == "- 某事实 [1]"


def test_card_tolerates_small_differences():
    assert cite_card("- 甲（出处: `/A.md` ）\n- 乙(出处：br/B.md)", NUMBERS) == "- 甲 [1]\n- 乙 [2]"


def test_card_tolerates_copied_prefix():
    """12-23 试跑：记者把"网址："也抄了进来，4 条 MySQL 要点的出处因此对不上。"""
    card = "- 甲（出处：A.md；网址：https://x.com/a）\n- 乙（出处：网址：https://x.com/a）\n- 丙（出处：来源：A.md）"
    assert cite_card(card, NUMBERS) == "- 甲 [1][3]\n- 乙 [3]\n- 丙 [1]"


def test_card_tolerates_extra_words():
    """出处里多写了书名、小节名，照样能认出网址和路径。"""
    card = "- 甲（出处：MySQL 官方手册 https://x.com/a）\n- 乙（出处：br/B.md 隔离级别；A.md，https://x.com/a）"
    assert cite_card(card, NUMBERS) == "- 甲 [3]\n- 乙 [1][2][3]"
    assert cite_card("- 丙（出处：文档A.md, https://x.com/a, br/B.md）", NUMBERS) == "- 丙 [1][2][3]"


def test_card_without_source_untouched():
    line = "- 官方文档中没有找到相关说明"
    assert cite_card(line, NUMBERS) == line


# ─────────────── D10-2 · 第 4 关：Writer 工位（Claude 写） ───────────────

import app.research_graph as rg  # noqa: E402

CARDS = {"子问题甲": "- 甲事实（出处：A.md）", "子问题乙": "- 乙事实（出处：A.md；https://x）", "子问题丙": "- 丙事实（出处：C.md）"}


def run_writer(monkeypatch, writer_replies, cards=CARDS, sources=("A.md", "https://x")):
    """跑整张图：记者直接交资料卡；出处清单固定成 sources；Writer 按 writer_replies 依次回复（异常就抛）。"""
    monkeypatch.setattr(rg, "extract_sources", lambda logs: list(sources))
    replies = iter(writer_replies)

    def script(n, kw):
        if is_planner_call(kw):
            return reply(content=PLAN)
        if is_writer_call(kw):
            r = next(replies)
            if isinstance(r, Exception):
                raise r
            return reply(content=r)
        card = cards[which_sub(kw)]
        if isinstance(card, Exception):
            raise card
        return reply(content=card)

    final, fake = run_research(script)
    return final, [c for c in fake.calls if is_writer_call(c)]


def test_writer_sees_global_numbers(monkeypatch):
    _, calls = run_writer(monkeypatch, ["甲 [1]"])
    text = calls[0]["messages"][1]["content"]
    assert "- 甲事实 [1]" in text and "- 乙事实 [1][2]" in text
    assert f"- 丙事实{UNVERIFIED}" in text
    assert "[2] 来自网络" in text
    assert "（出处：" not in text


def test_writer_source_table_only_cited(monkeypatch):
    final, calls = run_writer(monkeypatch, ["乙 [2]"])
    assert final["report"] == "乙 [2]\n\n## 参考来源\n\n- [2] 网络：https://x"
    assert len(calls) == 1, "编号都合法，不重写"
    assert [log.node for log in final["llm_logs"]].count("writer") == 1


def test_writer_rewrites_once_and_recovers(monkeypatch):
    final, calls = run_writer(monkeypatch, ["甲 [7]", "甲 [1]"])
    assert len(calls) == 2
    assert calls[1]["messages"][-2]["content"] == "甲 [7]", "重写时要让它看到自己写的第一版"
    assert "[7]" in calls[1]["messages"][-1]["content"] and "1～2" in calls[1]["messages"][-1]["content"]
    assert final["report"].startswith("甲 [1]") and BAD_CITATION not in final["report"]
    assert [log.node for log in final["llm_logs"]].count("writer") == 2, "重写也要记账"


def test_writer_still_invalid_marked_after_one_rewrite(monkeypatch):
    final, calls = run_writer(monkeypatch, ["甲 [7]", "甲 [8]，乙 [1]"])
    assert len(calls) == 2, "最多重写一次，不能一直重写"
    assert final["report"].startswith(f"甲 {BAD_CITATION}，乙 [1]")
    assert "[8]" not in final["report"]


def test_writer_rewrite_fails_keeps_first(monkeypatch):
    final, _ = run_writer(monkeypatch, ["甲 [7]，乙 [1]", RuntimeError("断网")])
    assert final["report"].startswith(f"甲 {BAD_CITATION}，乙 [1]")


@pytest.mark.parametrize("bad", [RuntimeError("断网"), None, "  "])
def test_writer_fails_falls_back_to_cards(monkeypatch, bad):
    final, _ = run_writer(monkeypatch, [bad])
    report = final["report"]
    assert report.startswith("（报告撰写失败："), "先说明失败原因"
    assert "- 甲事实 [1]" in report and "- 乙事实 [1][2]" in report, "查到的资料不能丢"
    assert "- [1] TiDB 文档：A.md" in report


def test_writer_reports_gaps(monkeypatch):
    from app.agent_core import FALLBACK_NOTE

    cards = {**CARDS, "子问题乙": RuntimeError("挂了"), "子问题丙": "- 丙事实（出处：A.md）" + FALLBACK_NOTE}
    final, _ = run_writer(monkeypatch, ["甲 [1]"], cards)
    assert "「子问题乙」没有查到资料（检索失败：RuntimeError）" in final["report"]
    assert "「子问题丙」查找步数用完" in final["report"]


def test_writer_skipped_when_all_failed(monkeypatch):
    final, calls = run_writer(monkeypatch, [], {s: RuntimeError("挂了") for s in SUBS})
    assert calls == [], "一份资料都没有，不用问 Writer"
    assert "（检索失败：RuntimeError）" in final["report"]


# ─────────────── D10-2 · 第 5 关：调优（限轮数、限条数） ───────────────


def test_researcher_step_limit():
    """记者一直要查：每人最多问 RESEARCHER_MAX_STEPS 轮，再加 1 次兜底。"""

    def script(n, kw):
        if is_planner_call(kw):
            return reply(content='{"sub_questions": ["子问题甲", "子问题乙"]}')
        if is_writer_call(kw):
            return reply(content="报告")
        if kw.get("tools"):
            return reply(tool_calls=[note(f"call_{n}", "calculator", '{"expression": "1+1"}')])
        return reply(content="- 只查到这些")

    final, _ = run_research(script)
    nodes = [log.node for log in final["llm_logs"]]
    assert nodes.count("llm") == 2 * rg.RESEARCHER_MAX_STEPS
    assert nodes.count("fallback") == 2
    assert "查找步数用完" in final["report"]


def test_template_states_limits():
    text = researcher_question({"index": 1, "question": Q, "sub_question": "甲"})
    assert f"最多查 {rg.RESEARCHER_MAX_STEPS - 1} 轮" in text, "留一轮写资料卡"
    assert f"最多 {rg.MAX_CARD_POINTS} 条要点" in text


# ─────────────── D10-2 · 第 6 关：split_claims（内容核对第 1 步） ───────────────


def test_claims_example():
    report = "## 分区表\n\n唯一键要包含分区列 [40][41]，见 [40]。\n\n支持 Hash 分区 [41]。"
    assert split_claims(report) == [
        ("唯一键要包含分区列 [40][41]，见 [40]。", [40, 41]),
        ("支持 Hash 分区 [41]。", [41]),
    ]


def test_claims_skip_lines_without_citation():
    assert split_claims("## 标题\n\n下面分节说明。\n") == []


def test_claims_each_line_own_numbers():
    got = split_claims("甲 [1]\n乙 [2]")
    assert [numbers for _, numbers in got] == [[1], [2]], "每一段只带自己的编号，不能把上一段的也带过来"


def test_claims_strip_line():
    assert split_claims("  - 甲 [3]  ") == [("- 甲 [3]", [3])]


def test_claims_empty():
    assert split_claims("") == []


# ─────────────── D10-2 · 第 7 关：source_texts（Claude 写） ───────────────


def test_texts_split_by_source():
    logs = {"r1:a": tlog("[1] 来源：A.md\n甲第一段\n\n甲第二段\n\n[2] 来源：B.md\n乙")}
    assert source_texts(logs) == {"A.md": "甲第一段\n\n甲第二段", "B.md": "乙"}


def test_texts_merge_same_source():
    logs = {
        "r1:a": tlog("[1] 来源：A.md\n片段一"),
        "r2:a": tlog("[1] 来源：A.md\n片段二\n\n[2] 来源：A.md\n片段一"),
    }
    assert source_texts(logs) == {"A.md": "片段一\n……\n片段二"}, "重复的片段只留一次"


def test_texts_web_drops_next_title():
    logs = {"r1:a": tlog(web_result("https://x", "https://y"), "web_search")}
    assert source_texts(logs) == {"https://x": "摘要……", "https://y": "摘要……"}


def test_texts_same_keys_as_sources():
    """两个函数认的出处必须一样，不然编号会找不到原文。"""
    logs = {"r1:a": tlog(doc_result("A.md", "B.md")), "r2:a": tlog(web_result("https://x"))}
    assert list(source_texts(logs)) == extract_sources(logs)


# ─────────────── D10-2 · 第 8 关：内容核对（Claude 写） ───────────────

CLAIMS = [("唯一键要包含分区列，MySQL 没有 [1]", [1]), ("支持 Hash 分区 [2]", [2])]


def test_problems_parsed():
    raw = '{"problems": [{"claim": 1, "quote": "MySQL 没有", "reason": "原文没提 MySQL"}]}'
    assert rg.parse_problems(raw, CLAIMS) == [{"claim": 1, "quote": "MySQL 没有", "reason": "原文没提 MySQL"}]


def test_problems_drop_made_up_ones():
    raw = (
        '{"problems": [{"claim": 9, "quote": "MySQL 没有"}, {"claim": 2, "quote": "段落里没有的话"},'
        ' {"claim": 1, "quote": ""}, "乱写"]}'
    )
    assert rg.parse_problems(raw, CLAIMS) == []


@pytest.mark.parametrize("raw", [None, "没问题", "[]", "{}", '{"problems": "无"}'])
def test_problems_bad_reply_is_error(raw):
    with pytest.raises(ValueError):
        rg.parse_problems(raw, CLAIMS)


def test_check_content_sends_only_cited_texts():
    fake = FakeClient(lambda n, kw: reply(content='{"problems": []}'))
    report = "甲 [2]\n\n乙没有引用" + rg.SOURCES_HEADING + "- [1] TiDB 文档：A.md\n- [2] TiDB 文档：B.md"
    claims, problems, logs = asyncio.run(rg.check_content(report, {1: "原文甲", 2: "原文乙"}, fake, "fake"))
    assert claims == [("甲 [2]", [2])], "来源表不用核对"
    text = fake.calls[0]["messages"][1]["content"]
    assert "原文乙" in text and "原文甲" not in text, "没被引用的原文不用给，省钱"
    assert problems == [] and [log.node for log in logs] == ["checker"]


def test_check_content_without_claims_costs_nothing():
    fake = FakeClient(lambda n, kw: reply(content="不该被调用"))
    assert asyncio.run(rg.check_content("没有引用", {}, fake, "fake")) == ([], [], [])
    assert fake.calls == []


def test_checker_sample_is_well_formed():
    claims = split_claims(rg.SAMPLE_REPORT)
    assert [n for _, n in claims] == [[1], [1], [2]]
    assert "MySQL 没有" in claims[0][0]


# ─────────────── D10-3：意图路由 ───────────────

ONE = '{"sub_questions": ["主编改写过的问题"]}'


def run_route(plan, single_reply="单 Agent 的回答"):
    """主编按 plan 拆；其他请求（单 Agent / 记者 / Writer）都直接回答。"""

    def script(n, kw):
        if is_planner_call(kw):
            return reply(content=plan)
        if is_writer_call(kw):
            return reply(content="Writer 的报告")
        return reply(content=single_reply)

    final, fake = run_research(script)
    return final, [c for c in fake.calls if not is_planner_call(c)]


def test_route_one_goes_single():
    final, calls = run_route(ONE)
    assert final["report"] == "单 Agent 的回答", "回答直接当报告，不套标题、不经过 Writer"
    assert final["findings"] == [], "没有派记者"
    assert len(calls) == 1 and not is_writer_call(calls[0])


def test_route_single_uses_original_question():
    """和 p1 对齐：单 Agent 收到的是原问题，不是主编改写的，也不是记者的模板。"""
    _, calls = run_route(ONE)
    assert calls[0]["messages"][-1] == {"role": "user", "content": Q}


@pytest.mark.parametrize("n", [2, 3, 4])
def test_route_many_goes_team(n):
    import json

    final, calls = run_route(json.dumps({"sub_questions": [f"子问题{i}" for i in range(n)]}))
    assert len(final["findings"]) == n
    assert sum(is_writer_call(c) for c in calls) == 1
    assert final["report"].startswith("Writer 的报告")


def test_route_single_keeps_eight_steps():
    """单 Agent 的步数上限是 8（和 p1 一样），不是记者的 5。"""

    def script(n, kw):
        if is_planner_call(kw):
            return reply(content=ONE)
        if kw.get("tools"):
            return reply(tool_calls=[note(f"call_{n}", "calculator", '{"expression": "1+1"}')])
        return reply(content="兜底回答")

    final, _ = run_research(script)
    nodes = [log.node for log in final["llm_logs"]]
    assert nodes.count("llm") == 8 and nodes.count("fallback") == 1 and nodes.count("planner") == 1
    assert len(final["tool_logs"]) == 8, "单 Agent 的工具日志也要交回来"
