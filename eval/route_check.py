"""D10-3（脚手架，Claude 写）：只问主编，看 80 道评测题各走哪条路。不查资料、不用开检索服务。

    uv run python -m eval.route_check                 # 80 道，每道问 1 次主编
    uv run python -m eval.route_check --limit 5       # 先试 5 道

只观察，不拿它来调主编的提示词：这 80 道是评测题，照着它调，D10-4 的分数就不可信了。
结果存在 eval/results/route-check.json。
"""

import argparse
import asyncio
import json
import time
from collections import Counter, defaultdict

from openai import AsyncOpenAI

from app.config import get_settings
from app.research_graph import ask_planner
from eval.metrics import cost
from eval.run_agent_eval import PRICE, RAG_QUESTIONS, RESULTS_DIR, load_jsonl


async def check_all(questions: list[dict], concurrency: int) -> list[dict]:
    s = get_settings()
    client = AsyncOpenAI(api_key=s.deepseek_api_key, base_url=s.deepseek_base_url)
    sem = asyncio.Semaphore(concurrency)

    async def one(q: dict) -> dict:
        async with sem:
            row = {"id": q["id"], "type": q["type"], "question": q["question"]}
            try:
                subs, log = await ask_planner(q["question"], client, s.deepseek_model)
            except Exception as e:
                return row | {"error": type(e).__name__}
            return row | {"sub_questions": subs, "ms": log.duration_ms, "cost": cost(log, PRICE)}

    return await asyncio.gather(*(one(q) for q in questions))


def print_table(rows: list[dict]) -> None:
    ok = [r for r in rows if "error" not in r]
    groups = defaultdict(list)
    for r in ok:
        groups[r["type"]].append(len(r["sub_questions"]))
    groups["全部"] = [len(r["sub_questions"]) for r in ok]
    print(f"\n{'题型':<20}{'题数':>4}{'单Agent':>8}{'编辑部':>7}{'编辑部占比':>8}   拆成几个")
    for name, sizes in groups.items():
        team = sum(n >= 2 for n in sizes)
        spread = "，".join(f"{n} 个×{c}" for n, c in sorted(Counter(sizes).items()))
        share = team / len(sizes) if sizes else 0
        print(f"{name:<20}{len(sizes):>6}{len(sizes) - team:>9}{team:>9}{share:>11.0%}   {spread}")
    if ok:
        print(f"\n主编：平均 {sum(r['ms'] for r in ok) / len(ok) / 1000:.1f} s，共 ${sum(r['cost'] for r in ok):.4f}")
    if len(ok) < len(rows):
        print(f"出错 {len(rows) - len(ok)} 道：{Counter(r['error'] for r in rows if 'error' in r)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只问前 N 道")
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    questions = load_jsonl(RAG_QUESTIONS)
    if args.limit:
        questions = questions[: args.limit]
    start = time.perf_counter()
    rows = asyncio.run(check_all(questions, args.concurrency))
    print_table(rows)
    print(f"用时 {time.perf_counter() - start:.0f} s")
    out = RESULTS_DIR / "route-check.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"逐题结果：{out}")


if __name__ == "__main__":
    main()
