"""D8（脚手架，Claude 写）：阅卷规则升到 v3 后，把【已有的】不可回答题答案按 v3 重新阅卷。

规矩：规则升版本 → 所有系统都按新规则重新计分。所以这里两边都重判：
  - 纯 RAG：tidb-doc-assistant 里 11 月 18 日那两遍的原始答案（route-k8-run1/run2），
            结果写回 eval/questions-rag.jsonl 的 rag_correct，旧值留在 rag_correct_v2
  - 单 Agent：eval/results/<name>.json 里的不可回答题，原地更新 correct，旧值留在 correct_v2
能答的题不动（规则没变，重判只会添噪声）。只问阅卷模型，不重跑 Agent，花不到 1 美分。

用法（deep-research-agent 根目录）：
    uv run python -m eval.rejudge_v3 --agent baseline-run1
    uv run python -m eval.rejudge_v3 --agent baseline-run1 --tidb-dir D:\\agent-guide\\tidb-doc-assistant
"""

import argparse
import asyncio
import json
from pathlib import Path

from openai import AsyncOpenAI

from app.config import get_settings
from eval.run_agent_eval import RAG_QUESTIONS, RAG_RUNS_FOR_V3, RESULTS_DIR, UNANSWERABLE, judge, load_jsonl


async def main_async(agent_names: list[str], tidb_dir: Path) -> None:
    s = get_settings()
    client = AsyncOpenAI(api_key=s.deepseek_api_key, base_url=s.deepseek_base_url)
    sem = asyncio.Semaphore(4)

    async def j(q: dict, answer: str) -> dict:
        async with sem:
            return await judge(client, s.deepseek_model, q, answer, version="v3")

    # ── 纯 RAG：两遍原始答案都按 v3 重判 ──
    questions = load_jsonl(RAG_QUESTIONS)
    targets = [q for q in questions if q["type"] in UNANSWERABLE]
    if targets and "rag_correct_v2" not in targets[0]:
        answers = []
        for run in RAG_RUNS_FOR_V3:
            data = json.loads((tidb_dir / "eval" / "results" / "v2" / f"{run}.json").read_text(encoding="utf-8"))
            answers.append({r["id"]: r["answer"] for r in data["results"]})
        verdicts = await asyncio.gather(*(j(q, a[q["id"]]) for q in targets for a in answers))
        k = len(answers)
        for i, q in enumerate(targets):
            q["rag_correct_v2"] = q["rag_correct"]
            q["rag_correct"] = [v["correct"] for v in verdicts[i * k : (i + 1) * k]]
        RAG_QUESTIONS.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions), encoding="utf-8")
        flips = sum(q["rag_correct"] != q["rag_correct_v2"] for q in targets)
        print(f"纯 RAG：{len(targets)} 道 × {k} 遍按 v3 重判，判分变了的题 {flips} 道 → {RAG_QUESTIONS.name}")
    else:
        print("纯 RAG：已经按 v3 重判过，跳过")

    # ── 单 Agent ──
    for name in agent_names:
        path = RESULTS_DIR / f"{name}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = [r for r in data["results"] if r["kind"] == "rag" and r["type"] in UNANSWERABLE
                and "error" not in r and r.get("judge_version") != "v3"]
        verdicts = await asyncio.gather(*(j(r, r["answer"]) for r in rows))
        for r, v in zip(rows, verdicts):
            r["correct_v2"], r["reason_v2"] = r.get("correct"), r.get("reason")
            r.update(v)
        by_id = {q["id"]: q for q in questions}
        for r in data["results"]:  # 纯 RAG 的判分跟着换成 v3 的
            if r["kind"] == "rag" and r["id"] in by_id:
                r["rag_correct"] = by_id[r["id"]]["rag_correct"]
        data["config"]["judge_version"] = "v2（能答的题）+ v3（不可回答题）"
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Agent {name}：{len(rows)} 道按 v3 重判，"
              f"v2 判对 {sum(r['correct_v2'] or 0 for r in rows)} 道 → v3 判对 {sum(r['correct'] or 0 for r in rows)} 道")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", nargs="*", default=["baseline-run1"], help="要重判的 Agent 结果文件名")
    ap.add_argument("--tidb-dir", default=str(Path(__file__).resolve().parents[2] / "tidb-doc-assistant"))
    args = ap.parse_args()
    asyncio.run(main_async(args.agent, Path(args.tidb_dir)))


if __name__ == "__main__":
    main()
