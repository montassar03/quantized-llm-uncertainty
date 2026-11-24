"""Calibration data for GPTQ: random windows of WikiText-2 (as in Frantar et al., 2023)."""
import torch
from datasets import load_dataset


def get_wikitext2_calibration(tokenizer, n_samples: int = 128, seq_len: int = 2048,
                              seed: int = 0) -> torch.Tensor:
    """Returns token ids [n_samples, seq_len]: random windows from the WikiText-2 train split."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join(ds["text"])
    ids = tokenizer(text, return_tensors="pt").input_ids[0]          # one long token stream
    generator = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(ids) - seq_len - 1, (n_samples,), generator=generator)
    return torch.stack([ids[s:s + seq_len] for s in starts])