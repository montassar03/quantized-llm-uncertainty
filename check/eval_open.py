"""Free-text answers (no options) from FP32 and from rebuilt ensemble members.

For every question and every member: one greedy answer + N sampled answers (temperature 1).
FP32 is sampled the same way with seeds 1..M: these M "pseudo-members" are all the SAME model,
so their disagreement is pure sampling noise -> the noise baseline for EU.

    python check/eval_open.py --model ~/models/Meta-Llama-3-8B-Instruct --modes bsr rot_rtn
Output: check/results/open_cutoff/{fp32, bsr_int5, rot_rtn_int5}/seed_XX.json   (existing files are skipped)
Runtime: roughly 15-25 min on one A100 (58 questions x 20 members x 10 samples, short answers).
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from quantization.common import restore_original_weights
from quantization.lpe_bsr import make_member, save_original_weights

SYSTEM = ("You answer quiz questions. Reply with only the answer (a name, team, country or title), "
          "no explanation and no full sentence. If you are not sure, give your best guess.")


def encode(tok, questions, device):
    texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                      {"role": "user", "content": q}],
                                     tokenize=False, add_generation_prompt=True) for q in questions]
    return tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)


@torch.no_grad()
def answer_all(model, tok, questions, n_samples, seed, batch_size, max_new_tokens):
    eos = [tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")]
    common = dict(max_new_tokens=max_new_tokens, eos_token_id=eos, pad_token_id=tok.eos_token_id)
    greedy, samples = [], []
    for start in range(0, len(questions), batch_size):
        batch = questions[start:start + batch_size]
        enc = encode(tok, batch, model.device)
        n_in = enc["input_ids"].shape[1]
        out = model.generate(**enc, do_sample=False, temperature=None, top_p=None, top_k=None, **common)
        greedy += [s.strip() for s in tok.batch_decode(out[:, n_in:], skip_special_tokens=True)]
        torch.manual_seed(seed * 100_003 + start)              # reproducible sampling per member
        out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                             num_return_sequences=n_samples, **common)
        dec = [s.strip() for s in tok.batch_decode(out[:, n_in:], skip_special_tokens=True)]
        samples += [dec[j * n_samples:(j + 1) * n_samples] for j in range(len(batch))]
    return greedy, samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default="check/data/open_cutoff_test.json")
    parser.add_argument("--modes", nargs="+", default=["bsr", "rot_rtn"], choices=["bsr", "rot_rtn"])
    parser.add_argument("--bits", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--num-seeds", type=int, default=20)
    parser.add_argument("--n-samples", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--originals-device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--out-root", default="check/results/open_cutoff")
    args = parser.parse_args()

    items = json.loads(Path(args.data).read_text())
    questions = [it["question"] for it in items]
    seeds = list(range(args.seed_start, args.seed_start + args.num_seeds))
    root = Path(args.out_root)

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, device_map="cuda").eval()
    originals = save_original_weights(model, device=args.originals_device)

    def run(folder, seed, build=None):
        path = root / folder / f"seed_{seed:02d}.json"
        if path.exists():
            return
        t0 = time.time()
        if build:
            build(seed)
        greedy, samples = answer_all(model, tok, questions, args.n_samples, seed,
                                     args.batch_size, args.max_new_tokens)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"folder": folder, "seed": seed, "n_samples": args.n_samples,
                                    "greedy": greedy, "samples": samples}, ensure_ascii=False, indent=1))
        print(f"{folder} seed {seed}: {time.time() - t0:.0f} s   e.g. {questions[1]!r} -> {greedy[1]!r}", flush=True)

    for seed in seeds:                                          # FP32 noise baseline (unquantized model)
        run("fp32", seed)

    for mode in sorted(args.modes, key=lambda m: m == "rot_rtn"):   # rotation last (it changes embed/norms)
        restore_original_weights(model, originals)
        if mode == "bsr":
            build = lambda s: make_member(model, originals, bits=args.bits, mode="bsr", seed=s)
        else:
            from quantization.rotation import make_rotation_member, save_rotation_extras
            extras = save_rotation_extras(model)
            build = lambda s: make_rotation_member(model, originals, extras, bits=args.bits, seed=s, rounding="rtn")
        for seed in seeds:
            run(f"{mode}_int{args.bits}", seed, build)


if __name__ == "__main__":
    main()