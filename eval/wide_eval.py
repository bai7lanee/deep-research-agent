"""D10-4（脚手架，Claude 写）：5 道宽题，单 Agent vs 多 Agent，看谁答得更全。

    uv run python -m eval.wide_eval --limit 1 --repeat 1 --name wide-smoke    # 先试 1 道
    uv run python -m eval.wide_eval                                           # 5 道 × 2 遍，存成 wide-run1 / wide-run2
    uv run python -m eval.wide_eval --force-team                              # 补充实验，存成 wide-forced-run1 / run2
    uv run python -m eval.wide_eval --show wide-run1                          # 不重跑，只看汇总

先另开一个 PowerShell 启动检索服务（见 run_agent_eval 开头）。

怎么打分：每道题事先写好 7～8 个要点（共 38 个，摘自官方文档，跑之前就提交了），阅卷模型数回答说到了几个。
  覆盖率 = 5 道题命中的要点总数 / 38。不逐题比：一道题只有 7～8 个点，太容易受波动影响
  标准（2026-12-21 定）：多 Agent 两遍都 > 单 Agent。题少，只看方向
阅卷模型不知道回答是谁写的。多 Agent 走的是真实流程：路由判断不拆的题，它也会走单 Agent，如实记下来。

结果（2026-12-23）：没过关。31 vs 36、34 vs 34。但 10 次回答里只有 3 次真进了编辑部，其余是单 Agent 和单 Agent 比。

补充实验 --force-team（看到上面的结果之后才加的，不改变"没过关"的结论）：
  目的：跳过路由，只比"编辑部"和"单 Agent"。做法：主编换回 D9 的旧提示词 r1（遇到宽题总会拆），其他都不变；
  两边都重新跑，保证同一时段、同一网络。看法（跑之前定）：编辑部两遍都 > 单 Agent，才说"有迹象更全"；否则就说没看出更全
  结果（2026-12-23）：没看出更全。编辑部 34/38、33/38，单 Agent 37/38、34/38；成本约 3～4.7 倍，耗时约 1.7～2.8 倍。
  编辑部漏掉的 9 个要点，检索到的原文里都有（按关键词查）：6 个记者没写进资料卡，2 个只写了一半，1 个写了但 Writer 没用

内容核对只对编辑部写的报告做（单 Agent 的编号是局部的，对不上原文），费用单独算，不计入每题成本。
"""

import argparse
import asyncio
import json
import time
from dataclasses import asdict

from openai import AsyncOpenAI

from app.config import get_settings
from app.research_graph import PLANNER_PROMPT_VERSION, SOURCES_HEADING, check_content
from eval.metrics import cost
from app.research_graph import run_research_detailed
from eval.route_check import PLANNER_R1
from eval.run_agent_eval import EVAL_DIR, PRICE, RESULTS_DIR, adapt_research, answer_with, load_jsonl, question_cost

WIDE_QUESTIONS = EVAL_DIR / "questions-wide.jsonl"
AGENTS = ("single", "research")
FORCED = ("single", "team")  # 补充实验：跳过路由
NAMES = {"single": "单 Agent", "research": "多 Agent", "team": "编辑部"}

COVERAGE_SYSTEM = (
    "你是阅卷人。给你一个问题、一份编了号的要点清单和一份回答，逐条判断回答有没有说到这个要点。\n"
    "算说到：要点的核心事实在回答里出现了，措辞不同也算；要点里括号内的补充、举例没说到不扣分。\n"
    "不算说到：没提；只提了名词，没说出要点的结论；说的和要点矛盾。\n"
    "只看有没有说到这些要点，不因为回答长、排版好或多写了别的内容加分。\n"
    '只输出 JSON：{"hits": [说到了的要点编号]}'
)


def parse_hits(raw: str | None, n_points: int) -> list[int] | None:
    """阅卷结果 → 命中的要点编号（去重、排序）。格式不对或编号越界 → None，算阅卷失败，不当成 0 分。"""
    try:
        hits = json.loads(raw)["hits"]
    except (json.JSONDecodeError, TypeError, KeyError):
        return None
    if not isinstance(hits, list) or not all(type(h) is int and 1 <= h <= n_points for h in hits):
        return None
    return sorted(set(hits))


async def judge_coverage(client: AsyncOpenAI, model: str, q: dict, answer: str) -> list[int] | None:
    points = "\n".join(f"{i}. {p}" for i, p in enumerate(q["points"], start=1))
    body = answer.split(SOURCES_HEADING)[0]  # 来源表不是回答的内容，也免得暴露是谁写的
    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": COVERAGE_SYSTEM},
            {"role": "user", "content": f"问题：{q['question']}\n\n要点清单：\n{points}\n\n回答：\n{body}"},
        ],
        response_format={"type": "json_object"},
    )
    return parse_hits(resp.choices[0].message.content, len(q["points"]))


async def run_one(client: AsyncOpenAI, model: str, max_steps: int, q: dict, agent: str) -> dict:
    row = {"id": q["id"], "agent": agent, "question": q["question"], "n_points": len(q["points"])}
    start = time.perf_counter()
    try:
        if agent == "team":
            run, extra = adapt_research(await run_research_detailed(q["question"], client, model, max_steps, PLANNER_R1))
        else:
            run, extra = await answer_with(agent, q["question"], client, model, max_steps)
    except Exception as e:
        return row | {"error": f"{type(e).__name__}: {e}"}
    row |= {
        "latency_ms": int((time.perf_counter() - start) * 1000),
        "answer": run.answer,
        "llm_logs": [asdict(log) for log in run.llm_logs],
        "n_tools": len(run.tool_logs),
        **extra,
    }
    try:
        row["hits"] = await judge_coverage(client, model, q, run.answer)
    except Exception as e:
        row |= {"hits": None, "judge_error": f"{type(e).__name__}: {e}"}
    if row.get("route") == "team":
        try:
            claims, problems, logs = await check_content(run.answer, row["cited_texts"], client, model)
            row |= {"n_claims": len(claims), "problems": problems, "check_cost": sum(cost(log, PRICE) for log in logs)}
        except Exception as e:
            row["check_error"] = f"{type(e).__name__}: {e}"
    return row


async def run_all(questions: list[dict], concurrency: int, agents: tuple[str, str] = AGENTS) -> list[dict]:
    s = get_settings()
    client = AsyncOpenAI(api_key=s.deepseek_api_key, base_url=s.deepseek_base_url)
    sem = asyncio.Semaphore(concurrency)

    async def guarded(q: dict, agent: str) -> dict:
        async with sem:
            row = await run_one(client, s.deepseek_model, s.max_agent_steps, q, agent)
        print(f"  {q['id']} {NAMES[agent]} {'崩了' if 'error' in row else '完成'}", flush=True)
        return row

    return await asyncio.gather(*(guarded(q, a) for q in questions for a in agents))


def coverage(rows: list[dict]) -> dict:
    """一组回答的总覆盖率。崩了的算一个没中（用户没拿到答案）；阅卷失败的不计，单独报数。"""
    counted = [r for r in rows if "error" in r or r.get("hits") is not None]
    hit = sum(len(r.get("hits") or []) for r in counted)
    total = sum(r["n_points"] for r in counted)
    return {"hit": hit, "total": total, "rate": hit / total if total else None, "judge_failed": len(rows) - len(counted)}


def print_summary(rows: list[dict]) -> None:
    by = {(r["id"], r["agent"]): r for r in rows}
    agents = tuple(dict.fromkeys(r["agent"] for r in rows))  # 第一个总是单 Agent
    other = agents[-1]

    def cell(r: dict) -> str:
        if "error" in r:
            return "崩了"
        return "阅卷失败" if r["hits"] is None else f"{len(r['hits'])}/{r['n_points']}"

    print(f"\n{'题':<10}{'单 Agent':>9}{NAMES[other]:>9}{'拆成':>5}   只有一边说到的要点")
    for qid in dict.fromkeys(r["id"] for r in rows):
        a, b = by[qid, "single"], by[qid, other]
        ha, hb = set(a.get("hits") or []), set(b.get("hits") or [])
        diff = f"单 {sorted(ha - hb)}  {NAMES[other][0]} {sorted(hb - ha)}"
        print(f"{qid:<10}{cell(a):>10}{cell(b):>10}{len(b.get('sub_questions', [])):>6}   {diff}")

    print(f"\n{'':<10}{'覆盖率':>14}{'平均耗时 s':>9}{'$/题':>9}{'平均字数':>7}{'工具次':>6}")
    for agent in agents:
        group = [r for r in rows if r["agent"] == agent]
        ok = [r for r in group if "error" not in r]
        c = coverage(group)
        rate = "-" if c["rate"] is None else f"{c['rate']:.3f}"
        n = max(1, len(ok))
        print(
            f"{NAMES[agent]:<9}{c['hit']:>5}/{c['total']} = {rate}{sum(r['latency_ms'] for r in ok) / n / 1000:>10.1f}"
            f"{sum(question_cost(r) for r in ok) / n:>11.4f}{sum(len(r['answer']) for r in ok) / n:>9.0f}{sum(r['n_tools'] for r in ok) / n:>8.1f}"
        )
        if c["judge_failed"]:
            print(f"  （{c['judge_failed']} 份阅卷失败，没计入覆盖率）")
    checked = [r for r in rows if "problems" in r]
    if checked:
        print(
            f"\n内容核对：{len(checked)} 份编辑部报告，共 {sum(r['n_claims'] for r in checked)} 段，"
            f"报了 {sum(len(r['problems']) for r in checked)} 处（要人工看，不全是真错）；"
            f"核对费共 ${sum(r['check_cost'] for r in checked):.4f}"
        )
        for r in checked:
            for p in r["problems"]:
                print(f"  {r['id']} 第 {p['claim']} 段「{p['quote'][:40]}」 {p['reason'][:80]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 道")
    ap.add_argument("--name", default="wide", help="结果文件名：<name>-run1.json ……")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--force-team", action="store_true", help="补充实验：跳过路由，宽题一律进编辑部")
    ap.add_argument("--show", metavar="NAME", help="不跑，只汇总已有的结果")
    args = ap.parse_args()
    if args.show:
        print_summary(json.loads((RESULTS_DIR / f"{args.show}.json").read_text(encoding="utf-8"))["results"])
        return
    agents = FORCED if args.force_team else AGENTS
    name = "wide-forced" if args.force_team and args.name == "wide" else args.name  # 别覆盖正式结果
    questions = load_jsonl(WIDE_QUESTIONS)
    if args.limit:
        questions = questions[: args.limit]
    RESULTS_DIR.mkdir(exist_ok=True)
    for i in range(1, args.repeat + 1):
        print(f"\n════ 宽题第 {i} 遍 ════")
        rows = asyncio.run(run_all(questions, args.concurrency, agents))
        config = {"model": get_settings().deepseek_model, "planner_prompt_version": "r1" if args.force_team else PLANNER_PROMPT_VERSION, "force_team": args.force_team, "price": PRICE}
        out = RESULTS_DIR / f"{name}-run{i}.json"
        out.write_text(json.dumps({"config": config, "results": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        print_summary(rows)
        print(f"结果已保存：{out}")


if __name__ == "__main__":
    main()
