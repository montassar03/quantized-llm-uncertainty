"""Rank the 57 MMLU subjects by difficulty for the full-precision model.

Difficulty = FP32 accuracy per subject (lower = harder). Also prints the level from the subject
name (elementary / high_school / college / professional / other).

Example:
    python scripts/mmlu_difficulty.py --reference results/fp/fp32 --hard-k 10
"""
import argparse
import json
from pathlib import Path

import numpy as np

LEVELS = ("elementary", "high_school", "college", "professional")


def level_of(subject):
    return next((lv for lv in LEVELS if subject.startswith(lv)), "other")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="results/fp/fp32")
    parser.add_argument("--hard-k", type=int, default=10, help="number of hardest subjects")
    parser.add_argument("--out", default="results/mmlu_difficulty.json")
    args = parser.parse_args()

    ref = np.load(Path(args.reference) / "probs.npz")
    subjects, labels, probs = ref["subjects"], ref["labels"], ref["probs"]
    correct = probs.argmax(1) == labels

    rows = []
    for s in np.unique(subjects):
        mask = subjects == s
        rows.append({"subject": str(s), "level": level_of(str(s)), "n": int(mask.sum()),
                     "fp_accuracy": float(correct[mask].mean())})
    rows.sort(key=lambda r: r["fp_accuracy"])
    hard = [r["subject"] for r in rows[:args.hard_k]]

    print(f"{'#':>3}  {'subject':40s} {'level':13s} {'n':>5}  FP acc")
    for i, r in enumerate(rows, 1):
        mark = "  <- hard" if r["subject"] in hard else ""
        print(f"{i:3d}  {r['subject']:40s} {r['level']:13s} {r['n']:5d}  {r['fp_accuracy']:.3f}{mark}")

    n_hard = sum(r["n"] for r in rows[:args.hard_k])
    acc_hard = np.mean(correct[np.isin(subjects, hard)])
    print(f"\nHard set: {args.hard_k} subjects, {n_hard} questions, FP accuracy {acc_hard:.3f} "
          f"(all MMLU {correct.mean():.3f})")
    print("\nFP accuracy by level:")
    for lv in LEVELS + ("other",):
        mask = np.array([level_of(str(s)) == lv for s in subjects])
        if mask.any():
            print(f"  {lv:13s} {mask.sum():5d} questions  acc {correct[mask].mean():.3f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"hard_k": args.hard_k, "hard_subjects": hard,
                                          "subjects": rows}, indent=2))
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()