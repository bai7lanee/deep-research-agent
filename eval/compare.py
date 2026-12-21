"""D9（脚手架，Claude 写）：把两组评测结果逐题并排，按"四遍一起看"归类。

每道题：B = 第一组两遍（如基线），P = 第二组两遍（如 p1），1 对 0 错。
  B11→P11 稳定对 / B00→P00 稳定错 / B00→P11 真提升 / B11→P00 真退步 / 其他（有一遍不一样）不稳
只有"真提升 / 真退步"算到改动头上；不稳的题是波动，不归因。

用法（在 deep-research-agent 根目录）：
    uv run python -m eval.compare baseline-run1 baseline-run2 p1-run1 p1-run2              # 每类的归类计数
    uv run python -m eval.compare baseline-run1 baseline-run2 p1-run1 p1-run2 --type real  # 再列出 real 每道题
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"
LABELS = ["真提升", "真退步", "稳定对", "稳定错", "不稳"]


def load(name: str) -> dict[str, dict]:
    data = json.loads((RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    return {r["id"]: r for r in data["results"] if r["kind"] == "rag"}


def bits(*rows: dict) -> str:
    """两遍的对错拼成 "11" / "10" ……；崩了或阅卷失败记成 "?"。"""
    return "".join("?" if r.get("correct") is None else str(r["correct"]) for r in rows)


def classify(b: str, p: str) -> str:
    if b == "00" and p == "11":
        return "真提升"
    if b == "11" and p == "00":
        return "真退步"
    if b == "11" and p == "11":
        return "稳定对"
    if b == "00" and p == "00":
        return "稳定错"
    return "不稳"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs=4, metavar="RUN", help="第一组两遍、第二组两遍，如 baseline-run1 baseline-run2 p1-run1 p1-run2")
    ap.add_argument("--type", help="列出这一类每道题的明细，如 real")
    args = ap.parse_args()
    b1, b2, p1, p2 = (load(n) for n in args.runs)

    counts: dict[str, Counter] = defaultdict(Counter)
    detail = []
    for qid, r in b1.items():
        b, p = bits(r, b2[qid]), bits(p1[qid], p2[qid])
        label = classify(b, p)
        counts[r["type"]][label] += 1
        counts["all"][label] += 1
        if args.type == r["type"]:
            detail.append((qid, b, p, label, p2[qid].get("reason", "")))

    print(f"B = {args.runs[0]} + {args.runs[1]}，P = {args.runs[2]} + {args.runs[3]}\n")
    print(f"{'题型':<20}" + "".join(f"{l:>6}" for l in LABELS))
    for t, c in counts.items():
        print(f"{t:<22}" + "".join(f"{c[l]:>8}" for l in LABELS))

    if detail:
        print(f"\n【{args.type} 逐题】（最后一列：第二组第二遍的阅卷理由，只列不是「稳定对」的）")
        for qid, b, p, label, reason in sorted(detail, key=lambda x: LABELS.index(x[3])):
            line = f"{qid}  B{b} → P{p}  {label}"
            print(line if label == "稳定对" else f"{line}  | {reason[:60]}")


if __name__ == "__main__":
    main()
