"""D10-3（脚手架，Claude 写）：只问主编，看每道题走哪条路。不查资料、不用开检索服务。

    uv run python -m eval.route_check                    # 练习题 26 道 × 2 遍，r3 提示词，和标准答案比
    uv run python -m eval.route_check --prompt r1        # 同样的题，用旧提示词（对照）
    uv run python -m eval.route_check --set eval --repeat 1   # 80 道评测题，只看比例

两套题分工：
  练习题 questions-route.jsonl：调提示词用。18 道抽自开发集里没用过的题，8 道宽题是新写的。
      expect 由 Claude 标：team = 该进编辑部，single = 该走单 Agent，either = 两条路都行（不计分）
  评测题 questions-rag.jsonl：只观察，不照着它改提示词，否则 D10-4 的分数不可信

练习题的过关标准（2026-12-23，跑 r2 之前定）：两遍都满足
  该进编辑部的 8 道，至少 7 道进了；该走单 Agent 的 15 道，至少 14 道没进

结果（2026-12-23，第 1 遍 / 第 2 遍）：
  r1  该进 8/8、8/8    该走单 Agent 1/15、1/15      没过关
  r2  该进 6/8、6/8    该走单 Agent 14/15、13/15    没过关
  r3  该进 8/8、8/8    该走单 Agent 14/15、14/15    过关，采用
r3 是最后一轮：不再照着这 26 道改（改多了就是背答案）。r3 是看着 r2 的错改的，这个分数偏乐观
"""

import argparse
import asyncio
import json
from collections import Counter, defaultdict

from openai import AsyncOpenAI

from app.config import get_settings
from app.research_graph import MAX_SUB_QUESTIONS, PLANNER_PROMPT, ask_planner
from eval.metrics import cost
from eval.run_agent_eval import EVAL_DIR, PRICE, RAG_QUESTIONS, RESULTS_DIR, load_jsonl

SETS = {"practice": EVAL_DIR / "questions-route.jsonl", "eval": RAG_QUESTIONS}
MIN_TEAM, MIN_SINGLE = 7, 14  # 过关标准

# 旧提示词（D9），留着做对照
PLANNER_R1 = (
    "你是研究规划员，负责把用户关于 TiDB 的问题拆成几个可以分头检索的子问题，交给几位研究员同时去查。要求：\n"
    "1. 每个子问题只问一件事，能单独拿去查文档；要写完整，不能依赖原问题的上下文"
    "（写“TiDB 的乐观事务在提交时怎样检测冲突”，不要写“它怎样检测冲突”）。\n"
    "2. 子问题之间不要重复，合起来要覆盖原问题问到的每一点。\n"
    f"3. 子问题 1～{MAX_SUB_QUESTIONS} 个。原问题只问一件事，就只给 1 个（原样或稍作改写），不要为了拆而拆。\n"
    "4. 只拆分，不回答。\n"
    '只输出 JSON，格式：{"sub_questions": ["子问题 1", "子问题 2"]}'
)
PLANNER_R2 = (
    "你是研究规划员。用户会问一个关于 TiDB 的问题，你先判断它该由一位研究员从头查到尾，还是拆给几位研究员分头查。\n"
    "【默认不拆】只给 1 个子问题，照抄原问题。下面这些都不拆：\n"
    "- 围绕一个功能、一个参数、一个工具、一次报错或一个操作，哪怕带了两三个小问"
    "（怎么配置、默认值是多少、有什么限制、不满足会怎样）；\n"
    "- 排查、调优、方案咨询：现象、原因、解决办法环环相扣，拆开会丢掉上下文；\n"
    "- 后一问要先知道前一问的答案。\n"
    "【什么时候拆】两条同时满足才拆：\n"
    "- 问题本身点明了两个以上相互独立的主题（几个不同的功能、工具、组件、方面，或一件大事的几个阶段）；\n"
    "- 每个主题都要单独查一批资料，内容多到能单独写成一节。\n"
    "不要替用户补充他没问的方面。拿不准就不拆。\n"
    "【例子】\n"
    "- “tidb_mem_quota_query 的默认值是多少？超过后会怎样？”→ 不拆：同一个参数。\n"
    "- “TiDB、TiKV、PD 各自负责什么，出故障时分别怎么恢复？”→ 拆成 3 个：每个组件一个。\n"
    "【拆的时候】每个子问题要写完整，能单独拿去查文档，不依赖原问题的上下文；彼此不重复；"
    f"合起来覆盖原问题问到的每一点；最多 {MAX_SUB_QUESTIONS} 个。只拆分，不回答。\n"
    '只输出 JSON，先用一句话写判断理由，格式：{"reason": "……", "sub_questions": ["子问题 1"]}'
)
PROMPTS = {"r1": PLANNER_R1, "r2": PLANNER_R2, "r3": PLANNER_PROMPT}


async def check_all(questions: list[dict], prompt: str, concurrency: int) -> list[dict]:
    s = get_settings()
    client = AsyncOpenAI(api_key=s.deepseek_api_key, base_url=s.deepseek_base_url)
    sem = asyncio.Semaphore(concurrency)

    async def one(q: dict) -> dict:
        async with sem:
            row = {k: q[k] for k in ("id", "type", "question", "expect") if k in q}
            try:
                subs, log, raw = await ask_planner(q["question"], client, s.deepseek_model, prompt)
            except Exception as e:
                return row | {"error": type(e).__name__}
            return row | {
                "sub_questions": subs,
                "reason": reason_of(raw),
                "ms": log.duration_ms,
                "cost": cost(log, PRICE),
            }

    return await asyncio.gather(*(one(q) for q in questions))


def reason_of(raw: str) -> str:
    """主编写的判断理由，判错时看它是怎么想的。r1 没要求写，就是空的。"""
    try:
        return str(json.loads(raw).get("reason", ""))
    except (json.JSONDecodeError, AttributeError):
        return ""


def route_of(row: dict) -> str:
    """和 research_graph 的 dispatch 同一个规则：1 个走单 Agent，2 个以上进编辑部。"""
    return "team" if len(row["sub_questions"]) >= 2 else "single"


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


def score(rows: list[dict]) -> dict:
    """和标准答案比。出错的题算没判对；either 不计分。"""
    out = {}
    for want in ("team", "single"):
        group = [r for r in rows if r.get("expect") == want]
        wrong = [r for r in group if "error" in r or route_of(r) != want]
        out[want] = {"n": len(group), "right": len(group) - len(wrong), "wrong": wrong}
    out["passed"] = out["team"]["right"] >= MIN_TEAM and out["single"]["right"] >= MIN_SINGLE
    return out


def print_score(rows: list[dict]) -> None:
    s = score(rows)
    print(f"\n该进编辑部：{s['team']['right']}/{s['team']['n']} 判对（标准 ≥ {MIN_TEAM}）")
    print(f"该走单 Agent：{s['single']['right']}/{s['single']['n']} 判对（标准 ≥ {MIN_SINGLE}）")
    print("过关" if s["passed"] else "没过关")
    for want in ("team", "single"):
        for r in s[want]["wrong"]:
            got = r.get("error") or f"拆成 {len(r['sub_questions'])} 个"
            print(f"  判错 应为 {want}，{got}：{r['question'][:60]}")
            if r.get("reason"):
                print(f"      主编的理由：{r['reason']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), default="practice")
    ap.add_argument("--prompt", choices=list(PROMPTS), default="r3")
    ap.add_argument("--repeat", type=int, default=2, help="跑几遍：LLM 每次判断可能不同")
    ap.add_argument("--limit", type=int, default=0, help="只问前 N 道")
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    questions = load_jsonl(SETS[args.set])
    if args.limit:
        questions = questions[: args.limit]
    for i in range(1, args.repeat + 1):
        print(f"\n════ {args.set} 题，提示词 {args.prompt}，第 {i} 遍 ════")
        rows = asyncio.run(check_all(questions, PROMPTS[args.prompt], args.concurrency))
        print_table(rows)
        if args.set == "practice":
            print_score(rows)
        out = RESULTS_DIR / f"route-{args.set}-{args.prompt}-run{i}.json"
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
