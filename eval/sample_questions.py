"""D8-3（脚手架，Claude 写）：从 tidb-doc-assistant 的【开发集】分层抽题，给 Agent 评测用。

- 每类题按 QUOTA 的名额，在这一类里随机抽，种子固定 → 每次抽出来都是同一批题
- 纯 RAG 的判分直接查 11 月 18 日的两遍结果（默认配置：route + top_k=8 + qwen3-rerank，阅卷 v2），
  不重跑、不花钱。两遍都记下来，算正确率时取平均
- 只从开发集抽：保留集留到阶段结束再用（为什么？见 D8 检查题）

用法（在 deep-research-agent 根目录）：
    uv run python eval/sample_questions.py
    uv run python eval/sample_questions.py --tidb-dir D:\\agent-guide\\tidb-doc-assistant
输出：eval/questions-rag.jsonl（提交到 git，评测都用这一份）
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

SEED = 20261220
# 名额：跨文档、真实问题是 Agent 理论上的优势项；不可回答题是风险项；simple 当对照组
QUOTA = {"multi": 25, "real": 25, "unanswerable_near": 12, "unanswerable_far": 8, "simple": 10}
RAG_RUNS = ("route-k8-run1", "route-k8-run2")
OUT = Path(__file__).parent / "questions-rag.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def stratified_sample(rows: list[dict], quota: dict[str, int], seed: int) -> list[dict]:
    """按题型分组，每组排好序后用固定种子抽 quota[题型] 道。先排序，是为了不受文件里行顺序的影响。"""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["type"]].append(r)
    rng = random.Random(seed)
    picked = []
    for t, n in quota.items():
        pool = sorted(groups[t], key=lambda r: r["id"])
        if len(pool) < n:
            raise ValueError(f"{t} 只有 {len(pool)} 道，不够抽 {n} 道")
        picked += sorted(rng.sample(pool, n), key=lambda r: r["id"])
    return picked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tidb-dir", default=str(Path(__file__).resolve().parents[2] / "tidb-doc-assistant"))
    args = ap.parse_args()
    tidb = Path(args.tidb_dir)

    dev = [r for r in load_jsonl(tidb / "eval" / "testset-v2.jsonl") if r["split"] == "dev"]
    runs = []
    for name in RAG_RUNS:
        data = json.loads((tidb / "eval" / "results" / "v2" / f"{name}.json").read_text(encoding="utf-8"))
        runs.append({r["id"]: r["correct"] for r in data["results"]})

    picked = stratified_sample(dev, QUOTA, SEED)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for r in picked:
            row = {
                "id": r["id"],
                "type": r["type"],
                "question": r["question"],
                "reference": r["reference"],
                "rag_correct": [run[r["id"]] for run in runs],  # 纯 RAG 两遍的判分
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 顺手打印纯 RAG 在这批题上的正确率（两遍平均），核对抽样有没有偏
    by_type: dict[str, list[float]] = defaultdict(list)
    for r in picked:
        score = sum(run[r["id"]] for run in runs) / len(runs)
        by_type[r["type"]].append(score)
        by_type["all"].append(score)
    print(f"抽了 {len(picked)} 道 → {OUT}")
    for t, scores in by_type.items():
        print(f"  {t:<18} {len(scores):>3} 道  纯 RAG 正确率 {sum(scores) / len(scores):.3f}")


if __name__ == "__main__":
    main()
