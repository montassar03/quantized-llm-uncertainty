"""Uncertainty decompositions of an ensemble, per input (Phase 2).

P: member probabilities [M, N, K] (M members, N questions, K = 4 options; rows sum to 1).
Each decomposition returns {"TU": total, "AU": aleatoric, "EU": epistemic}, arrays of shape [N],
with TU = AU + EU exactly. Natural log (nats).
"""
import numpy as np
from scipy.stats import rankdata

EPS = 1e-12


def entropy(p, axis=-1):
    return -(p * np.log(p + EPS)).sum(axis)


def decompose_entropy(P):
    tu = entropy(P.mean(0))
    au = entropy(P).mean(0)
    return {"TU": tu, "AU": au, "EU": tu - au}


def decompose_variance(P):
    p_bar = P.mean(0)
    tu = (p_bar * (1 - p_bar)).sum(-1)
    au = (P * (1 - P)).sum(-1).mean(0)
    eu = P.var(0).sum(-1)                  # population variance (1/M) -> TU = AU + EU exactly
    return {"TU": tu, "AU": au, "EU": eu}


DECOMPOSITIONS = {"entropy": decompose_entropy, "variance": decompose_variance}


def auroc(score, is_wrong):
    """P(score of a random wrong answer > score of a random right answer); ties count 1/2.
    0.5 = no better than chance, 1.0 = uncertainty perfectly separates wrong from right."""
    score, is_wrong = np.asarray(score, float), np.asarray(is_wrong, bool)
    n_pos, n_neg = is_wrong.sum(), (~is_wrong).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[is_wrong].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))