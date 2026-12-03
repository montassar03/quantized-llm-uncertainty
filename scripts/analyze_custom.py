"""Compare uncertainty on 'known' (pre-cutoff) vs 'unknown' (post-cutoff) questions, per ensemble.

    python scripts/analyze_custom.py --root results/custom/cutoff_test
Expectation if EU measures missing knowledge: EU(unknown) > EU(known), pair by pair.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from metrics.uncertainty import DECOMPOSITIONS, entropy


def load(folder):
    files = sorted(Path(folder).glob("seed_*/probs.npz"))
    data = [np.load(f) for f in files]
    return np.stack([d["probs"] for d in data]), data[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/custom/cutoff_test")
    args = parser.parse_args()
    root = Path(args.root)

    fp = np.load(root / "fp32" / "probs.npz")
    groups, labels, pairs = fp["groups"], fp["labels"], fp["pair_ids"]
    known, unknown = groups == "known", groups == "unknown"
    order_k = np.argsort(pairs[known]); order_u = np.argsort(pairs[unknown])   # align pairs

    h_fp = entropy(fp["probs"])
    acc_fp = fp["probs"].argmax(1) == labels
    print(f"FP32       acc known {acc_fp[known].mean():.2f} | unknown {acc_fp[unknown].mean():.2f}   "
          f"entropy known {h_fp[known].mean():.3f} | unknown {h_fp[unknown].mean():.3f}")

    for folder in sorted(root.glob("*/int*")):
        P, _ = load(folder)
        acc = P.mean(0).argmax(1) == labels
        print(f"\n== {folder.relative_to(root)}  (M = {P.shape[0]})   "
              f"ensemble acc known {acc[known].mean():.2f} | unknown {acc[unknown].mean():.2f}")
        for name, fn in DECOMPOSITIONS.items():
            d = fn(P)
            row = " | ".join(f"{k} {d[k][known].mean():.3f} -> {d[k][unknown].mean():.3f}"
                             for k in ("TU", "AU", "EU"))
            eu_k, eu_u = d["EU"][known][order_k], d["EU"][unknown][order_u]
            higher = (eu_u > eu_k).mean()
            p = wilcoxon(eu_u, eu_k, alternative="greater").pvalue
            print(f"  {name:8s} known -> unknown:  {row}")
            print(f"  {'':8s} EU higher for the unknown item in {higher:.0%} of pairs "
                  f"(Wilcoxon one-sided p = {p:.3g})")


if __name__ == "__main__":
    main()