"""D8-2：每问一次 LLM 记一张账（LlmLog）。用假 LLM，不花钱。

    uv run pytest tests/test_llm_logs.py -x
"""

import asyncio
from types import SimpleNamespace as NS

from langgraph.checkpoint.memory import InMemorySaver

from app.agent_core import LlmLog, make_llm_log
from app.checkpoint import SERDE
from app.graph_agent import build_graph, initial_state, recursion_limit, run_graph_detailed
from tests.test_agent_core import FakeClient, note, reply
from tests.test_checkpoint import always_one_tool, chat


def with_usage(resp, prompt, completion, hit=0):
    """给假回复加上 usage，结构和 DeepSeek 返回的一样（prompt_cache_hit_tokens 是 DeepSeek 专有字段）。"""
    resp.usage = NS(prompt_tokens=prompt, completion_tokens=completion, prompt_cache_hit_tokens=hit)
    return resp


def one_tool_then_answer(n, kw):
    """第 1 次开一张计算器纸条，第 2 次回答。输入 token 一次比一次多（messages 越滚越长）。"""
    if n == 1:
        return with_usage(reply(tool_calls=[note("call_1", "calculator", '{"expression": "23*47"}')]), 1000, 30)
    return with_usage(reply(content="1081"), 3500, 20, hit=1000)


def always_tool(n, kw):
    """只要给了工具清单就开纸条，永远不回答，逼它走到兜底；不带工具清单（兜底、摘要员）就回一句话。"""
    if not kw.get("tools"):
        return with_usage(reply(content="不带工具的回答"), 77, 7)
    return reply(tool_calls=[note(f"call_{n}", "calculator", '{"expression": "1+1"}')])


def run(script, max_steps=8):
    return asyncio.run(run_graph_detailed("测试", FakeClient(script), model="fake", max_steps=max_steps))


# ─────────────── make_llm_log ───────────────


def test_make_llm_log_reads_usage():
    log = make_llm_log("llm", with_usage(reply(content="x"), 120, 8, hit=100), start=0.0)
    assert (log.node, log.prompt_tokens, log.completion_tokens, log.cache_hit_tokens) == ("llm", 120, 8, 100)
    assert log.duration_ms >= 0


def test_make_llm_log_without_usage_is_zero():
    """假 LLM、或者别家接口没给 usage：记 0，不能报错。"""
    log = make_llm_log("llm", reply(content="x"), start=0.0)
    assert (log.prompt_tokens, log.completion_tokens, log.cache_hit_tokens) == (0, 0, 0)


# ─────────────── 图里每一步都记账 ───────────────


def test_one_log_per_llm_call():
    r = run(one_tool_then_answer)
    assert [l.node for l in r.llm_logs] == ["llm", "llm"], "问了 2 次 LLM，就该有 2 张账"
    assert [l.prompt_tokens for l in r.llm_logs] == [1000, 3500], "账要按时间顺序排"
    assert [l.completion_tokens for l in r.llm_logs] == [30, 20]
    assert r.llm_logs[1].cache_hit_tokens == 1000


def test_direct_answer_has_one_log():
    r = run(lambda n, kw: with_usage(reply(content="你好！"), 50, 5))
    assert len(r.llm_logs) == 1 and r.llm_logs[0].prompt_tokens == 50


def test_fallback_is_logged():
    """步数用完走兜底：兜底那一次也要记账，node 是 fallback。"""
    r = run(always_tool, max_steps=2)
    assert [l.node for l in r.llm_logs] == ["llm", "llm", "fallback"]


def test_summary_is_logged():
    """窗口开得很小，跑着跑着就会压缩：摘要员问的那一次也花钱，node 是 summary。"""

    app = build_graph(FakeClient(always_tool), "fake", max_steps=6, window_size=2, summary_batch=2)
    final = asyncio.run(app.ainvoke(initial_state("测试"), {"recursion_limit": recursion_limit(6)}))
    nodes = [l.node for l in final["llm_logs"]]
    assert "summary" in nodes, f"应该触发过压缩，实际记账：{nodes}"
    assert nodes.count("llm") == final["steps"], "llm 记账张数 = 步数"
    assert nodes[-1] == "fallback"
    assert all(l.prompt_tokens == 77 for l in final["llm_logs"] if l.node in ("summary", "fallback"))


# ─────────────── 多轮对话：一轮只交这一轮的账 ───────────────


def test_this_turn_only_has_this_turns_logs():
    """llm_logs 跨轮累积（追加的格子），this_turn 要按开跑前的张数切出这一轮的。"""
    runs = chat(FakeClient(always_one_tool), ["第一问", "第二问", "第三问"])
    for i, r in enumerate(runs, 1):
        assert [l.node for l in r.llm_logs] == ["llm", "llm"], f"第 {i} 轮只该有本轮的 2 张账"


def test_llm_logs_survive_reload():
    """LlmLog 存进存档再读出来，还是 LlmLog（SERDE 白名单）。"""
    fake, saver = FakeClient(always_one_tool), InMemorySaver(serde=SERDE)
    chat(fake, ["第一问", "第二问"], saver=saver)
    app = build_graph(fake, "fake", 8, checkpointer=saver)
    snapshot = asyncio.run(app.aget_state({"configurable": {"thread_id": "t1"}}))
    logs = snapshot.values["llm_logs"]
    assert len(logs) == 4 and all(isinstance(l, LlmLog) for l in logs)
