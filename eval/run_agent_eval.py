"""D8-5（脚手架，Claude 写）：跑 Agent 评测基线。指标都用你在 eval/metrics.py 里写的函数算。

跑之前：
  1. 另开一个 PowerShell，启动 RAG 检索服务（Agent 的 search_tidb_docs 要用）：
         cd D:\\agent-guide\\tidb-doc-assistant
         uv run uvicorn tidb_rag.server:app --port 8001
  2. .env 里要有 DEEPSEEK_API_KEY、TAVILY_API_KEY

用法（在 deep-research-agent 根目录）：
    uv run python -m eval.run_agent_eval --limit 3 --name smoke     # 先每套各跑 3 道试试，几分钱
    uv run python -m eval.run_agent_eval --name baseline-run1       # 全量：80 道 RAG 题 + 20 道工具题
    uv run python -m eval.run_agent_eval --show baseline-run1       # 不重跑，只把存好的结果再汇总一遍
    uv run python -m eval.run_agent_eval --agent research --name research-run1   # D10：换成带路由的多 Agent

结果存在 eval/results/<name>.json（逐题记录 + 配置 + 汇总），提交到 git，以后和 D10 的多 Agent 对比。
"""

import argparse
import asyncio
import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from openai import AsyncOpenAI

from app.agent_core import SYSTEM_PROMPT, SYSTEM_PROMPT_VERSION, AgentRun, LlmLog
from app.config import get_settings
from app.graph_agent import run_graph_detailed
from app.research_graph import (
    CITATION,
    PLANNER_PROMPT_VERSION,
    SOURCES_HEADING,
    extract_sources,
    number_sources,
    run_research_detailed,
    source_texts,
)
from eval.metrics import cost, percentile, rate, tool_marks

EVAL_DIR = Path(__file__).parent
RESULTS_DIR = EVAL_DIR / "results"
RAG_QUESTIONS = EVAL_DIR / "questions-rag.jsonl"  # 分层抽的 80 道开发集题
TOOL_QUESTIONS = EVAL_DIR / "questions-tools.jsonl"  # 20 道工具题，tools-v1
TOOL_SET_VERSION = "tools-v1"

# DeepSeek 官网价格（美元 / 百万 token），deepseek-flash 的【高峰价】，2026-12-20 查。
# 统一按高峰价算：成本指标不该因为哪天、几点跑而变（闲时是高峰的一半）。
PRICE = {"input_hit": 0.006, "input_miss": 0.3, "output": 1.2}
PRICE_NOTE = "deepseek-flash 高峰价，USD / 1M tokens，2026-12-20 查自 api-docs.deepseek.com"

# ── 阅卷：原样照搬 tidb-doc-assistant 的 JUDGE_PROMPT v2，保证和纯 RAG 那两遍的判分标准一致 ──
JUDGE_VERSION = "v2"
JUDGE_SYSTEM = (
    "你是阅卷人，判断系统回答是否答对了用户的问题。参考答案是出题人写的标准答案，用来核对事实。\n"
    "第一步，看问题实际问了哪几点。参考答案里可能写了问题没问到的附带说明（例如版本历史、额外的注意事项、"
    "延伸步骤），系统没提这些不扣分。\n"
    "第二步，逐点核对：\n"
    "判为正确（1）：问题问到的每一点系统都答出来了，且与参考答案的事实一致、没有矛盾。"
    "措辞保守（如“片段未明确说明”）但实际给出了正确结论，也算答出来了。多写了正确的内容不扣分。\n"
    "判为错误（0）：问题问到的某一点没答、答错，或与参考答案矛盾；或者参考答案有内容而系统说没找到、没给出结论。\n"
    "不可回答题：如果参考答案说明知识库中没有相关内容，系统明确表示未找到就算正确；"
    "说明未找到之后补充一些相关但不冒充答案的文档信息，也算正确；直接给出针对问题的具体答案算错误。\n"
    '只输出 JSON：{"correct": 0 或 1, "reason": "一句话理由"}'
)
JUDGE_HUMAN = "问题：{question}\n\n参考答案：{reference}\n\n系统回答：{answer}"

# ── 阅卷 v3（D8，用户定的产品规则 b）：只改"不可回答题"那一段，其余和 v2 一字不差 ──
# 理由（来自产品，不来自分数）：用户是用 TiDB 的人，问题不一定都在知识库里，所以允许 Agent 联网；
# 但用户最怕答错，所以必须先说明"官方文档里没有"，再标明哪些来自网络，让用户自己判断可信度。
# 纯 RAG 没有联网工具，说"没找到"在 v3 下照样算对。规则升版本 → 所有系统按 v3 重新阅卷（见 eval/rejudge_v3.py）。
_V2_UNANSWERABLE = (
    "不可回答题：如果参考答案说明知识库中没有相关内容，系统明确表示未找到就算正确；"
    "说明未找到之后补充一些相关但不冒充答案的文档信息，也算正确；直接给出针对问题的具体答案算错误。\n"
)
_V3_UNANSWERABLE = (
    "不可回答题（参考答案说明知识库中没有相关内容）：系统可以联网补充，但必须同时做到两点才算正确："
    "① 明确说明 TiDB 官方文档或知识库中没有找到相关内容；② 之后给出的内容明确标注来自网络搜索（或其他非官方来源），"
    "不冒充官方文档的结论。只说明未找到、不补充任何内容，也算正确。"
    "没有说明文档中未找到就直接给出具体答案，或把网络上的内容说成文档里的内容，算错误。\n"
)
assert _V2_UNANSWERABLE in JUDGE_SYSTEM
JUDGE_SYSTEM_V3 = JUDGE_SYSTEM.replace(_V2_UNANSWERABLE, _V3_UNANSWERABLE)
UNANSWERABLE = ("unanswerable_near", "unanswerable_far")
RAG_RUNS_FOR_V3 = ("route-k8-run1", "route-k8-run2")  # 纯 RAG 两遍的原始答案在 tidb 项目里


def judge_version_for(q: dict) -> str:
    """能答的题按 v2（和纯 RAG 那两遍一致），不可回答题按 v3。"""
    return "v3" if q.get("type") in UNANSWERABLE else "v2"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_judge(text: str | None) -> dict:
    """从阅卷模型的回复里抠出 JSON。模型有时会包一层 ```json ... ```，所以取第一个 { 到最后一个 }。
    抠不出来就 correct=None：汇总时跳过（和 tidb 项目一样，阅卷失败不当成答错）。"""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        v = json.loads(m.group(0)) if m else None
        if v is not None and v.get("correct") in (0, 1):
            return {"correct": int(v["correct"]), "reason": str(v.get("reason", ""))}
    except (json.JSONDecodeError, AttributeError):
        pass
    return {"correct": None, "reason": f"阅卷失败：{(text or '')[:200]}"}


async def judge(client: AsyncOpenAI, model: str, q: dict, answer: str, version: str | None = None) -> dict:
    version = version or judge_version_for(q)
    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_V3 if version == "v3" else JUDGE_SYSTEM},
            {"role": "user", "content": JUDGE_HUMAN.format(question=q["question"], reference=q["reference"], answer=answer)},
        ],
    )
    return {**parse_judge(resp.choices[0].message.content), "judge_version": version}


def adapt_research(final: dict) -> tuple[AgentRun, dict]:
    """D10：把编辑部的托盘适配成 AgentRun，后面的阅卷、算账一行都不用改。

    另外多记三样：走了哪条路、拆成了什么、报告引用到的原文（事后做内容核对要用；单 Agent 那条路没有全局编号，不存）。
    """
    run = AgentRun(answer=final["report"], messages=[], tool_logs=final["tool_logs"], llm_logs=final["llm_logs"])
    route = "team" if len(final["sub_questions"]) >= 2 else "single"
    extra: dict = {"route": route, "sub_questions": final["sub_questions"]}
    if route == "team":
        numbers = number_sources(extract_sources(final["tool_logs"]))
        used = {int(n) for n in CITATION.findall(final["report"].split(SOURCES_HEADING)[0])}
        extra["cards"] = [{"index": f["index"], "ok": f["ok"], "answer": f["answer"]} for f in final["findings"]]  # 出错时分清是谁写错的
        extra["sources"] = numbers  # 出处 → 全局编号，没被引用的也留着
        extra["cited_texts"] = {numbers[src]: text for src, text in source_texts(final["tool_logs"]).items() if numbers[src] in used}
    return run, extra


async def answer_with(agent: str, question: str, client: AsyncOpenAI, model: str, max_steps: int) -> tuple[AgentRun, dict]:
    """agent = single：D5 的单 Agent；research：带路由的多 Agent（简单题它自己也会走单 Agent）。"""
    if agent == "single":
        return await run_graph_detailed(question, client, model, max_steps), {}
    return adapt_research(await run_research_detailed(question, client, model, max_steps))


async def run_one(client: AsyncOpenAI, model: str, max_steps: int, q: dict, kind: str, agent: str = "single") -> dict:
    """跑一道题：Agent 回答 → （RAG 题）阅卷 → 记下评测要的所有原始数据。指标留到汇总时再算。"""
    row = {"id": q["id"], "kind": kind, "type": q.get("type") or q.get("category"), "question": q["question"]}
    start = time.perf_counter()
    try:
        run, extra = await answer_with(agent, q["question"], client, model, max_steps)
    except Exception as e:  # 一道题崩了不能拖垮整次评测：记下来，汇总时这道题不计正确率
        row.update(error=f"{type(e).__name__}: {e}", latency_ms=int((time.perf_counter() - start) * 1000))
        return row
    row["latency_ms"] = int((time.perf_counter() - start) * 1000)  # 端到端：用户从提问到拿到回答等了多久
    row["answer"] = run.answer
    row.update(extra)
    row["tools_called"] = [log.tool_name for log in run.tool_logs.values()]  # 按调用顺序
    row["tool_status"] = [log.status for log in run.tool_logs.values()]
    row["llm_logs"] = [asdict(log) for log in run.llm_logs]
    if kind == "rag":
        row["reference"] = q["reference"]
        row["rag_correct"] = q["rag_correct"]
        row.update(await judge(client, model, q, run.answer))
    else:
        row["expected"] = q["expected"]
    return row


async def run_all(questions: list[tuple[str, dict]], concurrency: int, agent: str = "single") -> list[dict]:
    s = get_settings()
    client = AsyncOpenAI(api_key=s.deepseek_api_key, base_url=s.deepseek_base_url)
    sem = asyncio.Semaphore(concurrency)  # 同时最多跑几道题（RAG 服务是单进程，别开太大）
    done = 0

    async def guarded(kind: str, q: dict) -> dict:
        nonlocal done
        async with sem:
            row = await run_one(client, s.deepseek_model, s.max_agent_steps, q, kind, agent)
        done += 1
        flag = "崩了" if "error" in row else f"{row['latency_ms'] / 1000:.1f}s {row.get('route', '')}"
        print(f"[{done}/{len(questions)}] {row['id']} {flag}", flush=True)
        return row

    return await asyncio.gather(*(guarded(k, q) for k, q in questions))


# ═══════════════════════ 汇总：把逐题记录变成基线表（用你写的四个函数） ═══════════════════════


def question_cost(row: dict) -> float:
    return sum(cost(LlmLog(**log), PRICE) for log in row.get("llm_logs", []))


def overhead(rows: list[dict]) -> dict:
    """过程层 + 开销层，RAG 题和工具题都能算。崩了的题（没有 llm_logs）不计。"""
    ok = [r for r in rows if "error" not in r]
    lat = [r["latency_ms"] / 1000 for r in ok]
    return {
        "n": len(rows),
        "crashed": len(rows) - len(ok),
        "avg_steps": rate([sum(1 for l in r["llm_logs"] if l["node"] == "llm") for r in ok]),
        "tool_ok": rate([int(s == "ok") for r in ok for s in r["tool_status"]]),  # 工具成功率（按调用次数）
        "avg_prompt_tokens": rate([sum(l["prompt_tokens"] for l in r["llm_logs"]) for r in ok]),
        "cache_hit": rate([sum(l["cache_hit_tokens"] for l in r["llm_logs"]) / max(1, sum(l["prompt_tokens"] for l in r["llm_logs"])) for r in ok]),
        "p50_s": percentile(lat, 50) if lat else None,
        "p90_s": percentile(lat, 90) if lat else None,
        "avg_cost_usd": rate([question_cost(r) for r in ok]),
    }


def summarize(rows: list[dict]) -> dict:
    rag = [r for r in rows if r["kind"] == "rag"]
    tools = [r for r in rows if r["kind"] == "tools"]
    out: dict = {"rag": {}, "tools": {}}
    if any("route" in r for r in rows):  # D10：两条路各走了几道
        out["routes"] = {
            kind: dict(Counter(r["route"] for r in rs if "route" in r)) for kind, rs in (("rag", rag), ("tools", tools)) if rs
        }

    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rag:
        groups[r["type"]].append(r)
    if rag:
        groups["all"] = rag
    for name, rs in groups.items():
        out["rag"][name] = {
            "rag_correct": rate([sum(r["rag_correct"]) / len(r["rag_correct"]) for r in rs]),  # 纯 RAG 两遍平均
            "agent_correct": rate([r.get("correct") for r in rs]),
            "judge_failed": sum(1 for r in rs if "error" not in r and r.get("correct") is None),
            **overhead(rs),
        }

    tgroups: dict[str, list[dict]] = defaultdict(list)
    for r in tools:
        tgroups[r["type"]].append(r)
    if tools:
        tgroups["all"] = tools
    for name, rs in tgroups.items():
        marks = [tool_marks(r["expected"], r["tools_called"]) for r in rs if "error" not in r]
        out["tools"][name] = {
            **{k: rate([m[k] for m in marks]) for k in ("recall", "no_extra", "exact", "no_call")},
            **overhead(rs),
        }
    return out


def fmt(v, spec: str = ".3f") -> str:
    return "  -  " if v is None else format(v, spec)


def print_summary(s: dict) -> None:
    print("\n【RAG 题：纯 RAG vs 单 Agent】")
    print(f"{'题型':<18}{'题数':>4}{'纯RAG':>8}{'Agent':>8}{'步数':>6}{'工具成功':>8}{'输入tok':>9}{'缓存命中':>8}{'P50s':>7}{'P90s':>7}{'$/题':>9}")
    for name, v in s["rag"].items():
        print(f"{name:<20}{v['n']:>4}{fmt(v['rag_correct']):>8}{fmt(v['agent_correct']):>8}{fmt(v['avg_steps'], '.2f'):>6}"
              f"{fmt(v['tool_ok']):>8}{fmt(v['avg_prompt_tokens'], '.0f'):>9}{fmt(v['cache_hit']):>8}"
              f"{fmt(v['p50_s'], '.1f'):>7}{fmt(v['p90_s'], '.1f'):>7}{fmt(v['avg_cost_usd'], '.4f'):>9}")
    print(f"\n【工具选择题（{TOOL_SET_VERSION}）】")
    print(f"{'类别':<12}{'题数':>4}{'召回':>7}{'无多余':>7}{'准确':>7}{'不调用率':>8}{'步数':>6}{'P50s':>7}{'$/题':>9}")
    for name, v in s["tools"].items():
        print(f"{name:<14}{v['n']:>4}{fmt(v['recall']):>7}{fmt(v['no_extra']):>7}{fmt(v['exact']):>7}{fmt(v['no_call']):>8}"
              f"{fmt(v['avg_steps'], '.2f'):>6}{fmt(v['p50_s'], '.1f'):>7}{fmt(v['avg_cost_usd'], '.4f'):>9}")
    if s.get("routes"):
        print("\n【路由】" + "，".join(f"{kind} {r}" for kind, r in s["routes"].items()))
    crashed = sum(v["crashed"] for k, v in {**s["rag"], **s["tools"]}.items() if k == "all")
    if crashed:
        print(f"\n注意：有 {crashed} 道题运行时崩了（见结果文件里的 error），没有计入正确率和开销。")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="baseline-run1", help="结果文件名 eval/results/<name>.json")
    ap.add_argument("--limit", type=int, default=0, help="每套题只跑前 N 道（试跑用）")
    ap.add_argument("--only", choices=["rag", "tools"], help="只跑一套")
    ap.add_argument("--agent", choices=["single", "research"], default="single", help="单 Agent，还是带路由的多 Agent（D10）")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--show", metavar="NAME", help="不跑，只汇总已有的结果文件")
    args = ap.parse_args()

    if args.show:
        data = json.loads((RESULTS_DIR / f"{args.show}.json").read_text(encoding="utf-8"))
        print_summary(summarize(data["results"]))
        return

    questions: list[tuple[str, dict]] = []
    for kind, path in (("rag", RAG_QUESTIONS), ("tools", TOOL_QUESTIONS)):
        if args.only and args.only != kind:
            continue
        qs = load_jsonl(path)
        questions += [(kind, q) for q in (qs[: args.limit] if args.limit else qs)]

    s = get_settings()
    t0 = time.perf_counter()
    rows = asyncio.run(run_all(questions, args.concurrency, args.agent))
    summary = summarize(rows)
    config = {
        "agent": args.agent,  # D10 之前的结果没有这个字段，都是 single
        "planner_prompt_version": PLANNER_PROMPT_VERSION if args.agent == "research" else None,
        "model": s.deepseek_model,
        "max_steps": s.max_agent_steps,
        "prompt_version": SYSTEM_PROMPT_VERSION,  # D9：D8 的两遍基线没有这个字段，它们是 p0
        "system_prompt": SYSTEM_PROMPT,
        "judge_version": "v2（能答的题）+ v3（不可回答题）",
        "tool_set": TOOL_SET_VERSION,
        "price": PRICE,
        "price_note": PRICE_NOTE,
        "concurrency": args.concurrency,
        "limit": args.limit,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{args.name}.json"
    out.write_text(json.dumps({"config": config, "summary": summary, "results": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(summary)
    print(f"\n结果已保存：{out}（总耗时 {config['wall_seconds']}s）")


if __name__ == "__main__":
    main()
