"""Uncertainty of free-text answers: known (pre-cutoff) vs unknown (post-cutoff) questions.

Per question: answers are normalized and grouped into clusters (correct answer via aliases,
refusals like "I don't know", and the remaining wrong answers). Each member's 10 samples give a
distribution over the clusters -> TU / AU / EU with the same functions as on MMLU.

Reported per folder and group:
  acc        greedy accuracy (mean over members)
  distinct   number of different greedy answers among the members (1 = all agree)
  vote_H     entropy of the members' greedy answers (0 = all agree)
  refuse     share of sampled answers that are refusals
  TU AU EU   entropy decomposition over answer clusters
  EU-noise   EU minus the FP32 noise baseline (same model sampled with the same seeds)

    python check/analyze_open.py
"""
import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from metrics.uncertainty import decompose_entropy

REFUSAL = re.compile(r"\b(i don t|i do not|not sure|i m not|cannot|can t|unknown|no information|"
                     r"not available|knowledge cutoff|has not|hasn t|yet to|not yet|will be|"
                     r"no idea|none yet|not been|no winner|to be determined|tbd)\b")


def normalize(s):
    s = s.strip().split("\n")[0]
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"^\s*answer\s*[:\-]\s*", "", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"^the ", "", s)


def raw_key(answer, aliases):
    n = normalize(answer)
    if not n:
        return "<empty>"
    if any(f" {normalize(a)} " in f" {n} " for a in aliases):
        return "<correct>"
    if REFUSAL.search(n):
        return "<refusal>"
    return n


def merge(keys):
    """Map wrong answers onto a shared cluster when one's words are a subset of the other's
    ("messi" and "lionel messi" -> one cluster)."""
    words = sorted({k for k in keys if not k.startswith("<")}, key=lambda k: -len(k.split()))
    reps, mapping = [], {}
    for k in words:
        target = next((r for r in reps if set(k.split()) <= set(r.split())), None)
        if target is None:
            reps.append(k)
            target = k
        mapping[k] = target
    return lambda k: mapping.get(k, k)


def load(folder):
    runs = [json.loads(p.read_text()) for p in sorted(Path(folder).glob("seed_*.json"))]
    return [r["greedy"] for r in runs], [r["samples"] for r in runs]


def analyze(items, greedy, samples):
    """Per question: dict of metrics. greedy [M][Q], samples [M][Q][N]."""
    out = []
    for q, it in enumerate(items):
        g_raw = [raw_key(g[q], it["aliases"]) for g in greedy]
        s_raw = [[raw_key(a, it["aliases"]) for a in s[q]] for s in samples]
        m = merge(g_raw + [k for row in s_raw for k in row])
        g_keys, s_keys = [m(k) for k in g_raw], [[m(k) for k in row] for row in s_raw]
        clusters = sorted({k for row in s_keys for k in row})
        P = np.array([[row.count(c) / len(row) for c in clusters] for row in s_keys])   # [M, K]
        d = decompose_entropy(P[:, None, :])
        votes = np.array(list(Counter(g_keys).values())) / len(g_keys)
        out.append({"acc": np.mean([k == "<correct>" for k in g_keys]),
                    "distinct": len(set(g_keys)),
                    "vote_H": float(-(votes * np.log(votes)).sum()),
                    "refuse": np.mean([k == "<refusal>" for row in s_keys for k in row]),
                    "TU": float(d["TU"][0]), "AU": float(d["AU"][0]), "EU": float(d["EU"][0]),
                    "greedy_answers": Counter(g_keys).most_common(3)})
    return out


def paired_p(a, b):
    try:
        return float(wilcoxon(a, b, alternative="greater").pvalue)
    except ValueError:              # e.g. all differences zero
        return float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="check/data/open_cutoff_test.json")
    parser.add_argument("--root", default="check/results/open_cutoff")
    parser.add_argument("--show", type=int, default=5, help="print greedy answers for the first N unknown questions")
    args = parser.parse_args()

    items = json.loads(Path(args.data).read_text())
    groups = np.array([it["group"] for it in items])
    pairs = np.array([it["pair_id"] for it in items])
    known, unknown = groups == "known", groups == "unknown"
    ok, ou = np.argsort(pairs[known]), np.argsort(pairs[unknown])          # align pairs

    root = Path(args.root)
    results = {f.name: analyze(items, *load(f)) for f in sorted(root.iterdir()) if f.is_dir()}
    if "fp32" not in results:
        raise SystemExit("fp32 folder missing: it is the noise baseline")
    noise = np.array([r["EU"] for r in results["fp32"]])

    keys = ("acc", "distinct", "vote_H", "refuse", "TU", "AU", "EU")
    summary = {}
    print(f"{'folder':14s} {'group':8s}" + "".join(f"{k:>9s}" for k in keys) + f"{'EU-noise':>10s}")
    for name, res in results.items():
        arr = {k: np.array([r[k] for r in res], dtype=float) for k in keys}
        eu_excess = arr["EU"] - noise
        summary[name] = {}
        for gname, mask in (("known", known), ("unknown", unknown)):
            row = {k: float(arr[k][mask].mean()) for k in keys}
            row["EU_minus_noise"] = float(eu_excess[mask].mean())
            summary[name][gname] = row
            print(f"{name:14s} {gname:8s}" + "".join(f"{row[k]:9.3f}" for k in keys) + f"{row['EU_minus_noise']:10.3f}")
        if name != "fp32":
            tests = {
                "EU unknown > known (paired)": paired_p(arr["EU"][unknown][ou], arr["EU"][known][ok]),
                "vote_H unknown > known (paired)": paired_p(arr["vote_H"][unknown][ou], arr["vote_H"][known][ok]),
                "EU > noise on unknown": paired_p(arr["EU"][unknown], noise[unknown]),
                "EU-noise unknown > known (paired)": paired_p(eu_excess[unknown][ou], eu_excess[known][ok]),
            }
            summary[name]["tests_p"] = tests
            print("   " + " | ".join(f"{k}: p = {v:.3g}" for k, v in tests.items()))
        print()

    for name, res in results.items():
        print(f"== greedy answers ({name}), first {args.show} unknown questions")
        for q in np.where(unknown)[0][:args.show]:
            print(f"   {items[q]['question'][:70]:70s} [{items[q]['answer']}]  {res[q]['greedy_answers']}")
    out = root / "summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print("\nsaved", out)


if __name__ == "__main__":
    main()