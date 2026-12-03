"""Sanity test for QuaRot-style rotations on the real model.

1. bits=None (rotations only): MMLU probs must equal the FP model (max diff ~1e-4 or less).
2. bits=5, same seed twice: identical (reproducible).
3. bits=5, two seeds: different members (diversity source works).
"""

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluation.mmlu import evaluate_mmlu, load_mmlu
from quantization.lpe_bsr import save_original_weights
from quantization.rotation import make_rotation_member, save_rotation_extras


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--bits", type=int, default=5)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, device_map="cuda").eval()
    originals = save_original_weights(model, device="cuda")
    extras = save_rotation_extras(model)               # must be taken before any member
    data = load_mmlu(limit=args.limit)

    def run():
        probs, _ = evaluate_mmlu(model, tok, data)
        return torch.as_tensor(probs)

    ref = run()

    t0 = time.time()
    make_rotation_member(model, originals, extras, bits=None, seed=1)
    print(f"build time {time.time() - t0:.0f} s")
    rot = run()
    print(f"[1] rotations only   max|dp| = {(rot - ref).abs().max():.2e}  "
          f"same argmax = {(rot.argmax(1) == ref.argmax(1)).float().mean():.3f}")

    make_rotation_member(model, originals, extras, bits=args.bits, seed=1)
    a = run()
    make_rotation_member(model, originals, extras, bits=args.bits, seed=1)
    b = run()
    make_rotation_member(model, originals, extras, bits=args.bits, seed=2)
    c = run()
    labels = torch.as_tensor(data["answer"])
    print(f"[2] same seed        max|dp| = {(a - b).abs().max():.2e}")
    print(f"[3] seed 1 vs 2      disagreement = {(a.argmax(1) != c.argmax(1)).float().mean():.3f}")
    for name, p in [("FP", ref), ("seed 1", a), ("seed 2", c)]:
        print(f"    acc {name:7s} = {(p.argmax(1) == labels).float().mean():.3f}")


if __name__ == "__main__":
    main()