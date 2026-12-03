"""Evaluate FP32 and rebuilt ensemble members on a small custom multiple-choice set (JSON).

Members are rebuilt from their seeds (same as the MMLU runs), so no weights are stored.
Default: LPE-BSR and Rot-RTN (seconds per member). GPTQ-SR needs ~26 min per member -> opt-in.

    python scripts/eval_custom.py --model ~/models/Meta-Llama-3-8B-Instruct \
        --data data/cutoff_test.json --modes bsr rot_rtn --num-seeds 20
Output: results/custom/<data name>/{fp32, <mode>/int<bits>/seed_XX}/probs.npz
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluation.mmlu import evaluate_mmlu
from quantization.common import restore_original_weights
from quantization.lpe_bsr import make_member, save_original_weights


def save(folder, probs, mass, items):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "probs.npz", probs=probs, mass=mass,
             labels=np.array([it["answer"] for it in items]),
             groups=np.array([it["group"] for it in items]),
             pair_ids=np.array([it["pair_id"] for it in items]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--modes", nargs="+", default=["bsr", "rot_rtn"], choices=["bsr", "rot_rtn", "gptq_sr"])
    parser.add_argument("--bits", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--num-seeds", type=int, default=20)
    parser.add_argument("--out-root", default="results/custom")
    args = parser.parse_args()

    items = json.loads(Path(args.data).read_text())
    out_root = Path(args.out_root) / Path(args.data).stem
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, device_map="cuda").eval()
    originals = save_original_weights(model, device="cuda")

    probs, mass = evaluate_mmlu(model, tok, items)
    save(out_root / "fp32", probs, mass, items)
    print("FP32 done")

    extras = calib = None
    for mode in args.modes:
        if mode == "rot_rtn":
            from quantization.rotation import make_rotation_member, save_rotation_extras
            restore_original_weights(model, originals)   # extras must be the ORIGINAL embed/norm/head
            extras = save_rotation_extras(model)
        if mode == "gptq_sr":
            from quantization.calibration import get_wikitext2_calibration
            from quantization.gptq_sr import make_gptq_member
            calib = get_wikitext2_calibration(tok, 128, 2048, 0)
        for seed in range(args.seed_start, args.seed_start + args.num_seeds):
            t0 = time.time()
            if mode == "bsr":
                make_member(model, originals, bits=args.bits, mode="bsr", seed=seed)
            elif mode == "rot_rtn":
                make_rotation_member(model, originals, extras, bits=args.bits, seed=seed, rounding="rtn")
            else:
                make_gptq_member(model, originals, calib, bits=args.bits, mode="sr", seed=seed)
            probs, mass = evaluate_mmlu(model, tok, items)
            save(out_root / mode / f"int{args.bits}" / f"seed_{seed:02d}", probs, mass, items)
            print(f"{mode} seed {seed}: {time.time() - t0:.0f} s", flush=True)
        if mode == "rot_rtn":                              # undo the rotation of embed / norms / head
            m = model.model
            m.embed_tokens.weight.copy_(extras["embed"].to(m.embed_tokens.weight.device))
            model.lm_head.weight.copy_(extras["lm_head"].to(model.lm_head.weight.device))
            m.norm.weight.copy_(extras["final_norm"].to(m.norm.weight.device))
            for i, layer in enumerate(m.layers):
                layer.input_layernorm.weight.copy_(extras[f"{i}.input_norm"].to(layer.input_layernorm.weight.device))
                layer.post_attention_layernorm.weight.copy_(
                    extras[f"{i}.post_norm"].to(layer.post_attention_layernorm.weight.device))
            restore_original_weights(model, originals)


if __name__ == "__main__":
    with torch.no_grad():
        main()