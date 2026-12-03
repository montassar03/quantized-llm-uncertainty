"""Phase 2: answer-choice uncertainty on MMLU for ONE quantization ensemble.

Input probabilities have shape [M, N, 4], renormalized over A/B/C/D.
This is constrained answer-choice uncertainty, not full-vocabulary or free-text
sequence-level uncertainty. Entropy- and variance-based decompositions are
imported from the existing metrics.uncertainty module; they are not redefined.

Difficulty: rank MMLU subjects by FP32 subject accuracy in the supplied JSON.
Hard/easy groups contain ALL questions from the k lowest/highest-accuracy
subjects; other subjects form the middle group.

Example (from repository root):
    PYTHONPATH=src python scripts/analyze_uncertainty.py \
      --members results/bsr/int5 \
      --reference results/fp/fp32 \
      --difficulty results/mmlu_difficulty.json --k 20

Repeat with a different --members folder to analyze each ensemble separately.
Requires numpy, scipy, and metrics.uncertainty with DECOMPOSITIONS and auroc.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from metrics.uncertainty import DECOMPOSITIONS, auroc, entropy


def load_predictions(folder: Path, max_members: int | None):
    files = sorted(folder.glob('seed_*/probs.npz'))
    if max_members is not None:
        if max_members < 1:
            raise ValueError('--max-members must be >= 1')
        files = files[:max_members]
    if not files:
        raise FileNotFoundError(f'No seed_*/probs.npz files found in {folder}')

    probabilities = []
    labels = subjects = None
    for path in files:
        with np.load(path, allow_pickle=False) as d:
            for key in ('probs', 'labels', 'subjects'):
                if key not in d:
                    raise ValueError(f'{path}: missing {key!r}')
            p = np.asarray(d['probs'], dtype=np.float64)
            y = np.asarray(d['labels'])
            s = np.asarray(d['subjects']).astype(str)
        if labels is None:
            labels, subjects = y, s
        elif not (np.array_equal(y, labels) and np.array_equal(s, subjects)):
            raise ValueError(f'Labels or subject ordering differs: {path}')
        probabilities.append(p)

    P = np.stack(probabilities, axis=0)
    validate_probabilities(P)
    if labels.ndim != 1 or subjects.ndim != 1 or len(labels) != P.shape[1]:
        raise ValueError('Unexpected labels/subjects shape')
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError('Labels must contain integer choice indices')
    if ((labels < 0) | (labels >= P.shape[-1])).any():
        raise ValueError('Labels out of range')
    return P, labels, subjects, [str(p) for p in files]


def validate_probabilities(P):
    if P.ndim != 3 or P.shape[0] < 1 or P.shape[1] < 1 or P.shape[2] != 4:
        raise ValueError('Expected nonempty [members, questions, 4] probabilities')
    if not np.isfinite(P).all():
        raise ValueError('Probabilities contain NaN or infinity')
    if (P < 0).any() or (P > 1).any():
        raise ValueError('Probabilities outside [0, 1]')
    if not np.allclose(P.sum(axis=-1), 1.0, rtol=0, atol=1e-5):
        raise ValueError('Probabilities do not sum to 1')


def read_difficulty(path: Path, subjects: np.ndarray, k: int):
    info = json.loads(path.read_text())
    ranked = [str(x['subject']) for x in info['subjects']]
    if len(ranked) != len(set(ranked)):
        raise ValueError('Difficulty ranking has duplicate subjects')
    actual = set(subjects.tolist())
    if set(ranked) != actual:
        raise ValueError(f'Difficulty ranking subjects mismatch: missing={sorted(actual-set(ranked))}, extra={sorted(set(ranked)-actual)}')
    if not (1 <= k <= (len(ranked) - 1) // 2):
        raise ValueError(f'For {len(ranked)} subjects, k must be 1..{(len(ranked)-1)//2} to retain a middle group')
    return ranked, ranked[:k], ranked[-k:]


def safe_mean(x):
    return float(np.mean(x)) if len(x) else None


def safe_auroc(scores, wrong):
    if not np.any(wrong) or np.all(wrong):
        return None
    value = float(auroc(scores, wrong))
    return value if np.isfinite(value) else None


def get_parts(P):
    result = {}
    for name, decompose in DECOMPOSITIONS.items():
        d = decompose(P)
        if set(('TU', 'AU', 'EU')) - set(d):
            raise ValueError(f'{name}: missing TU/AU/EU')
        for key in ('TU', 'AU', 'EU'):
            d[key] = np.asarray(d[key], dtype=np.float64)
            if d[key].shape != (P.shape[1],) or not np.isfinite(d[key]).all():
                raise ValueError(f'{name}.{key}: invalid shape or non-finite values')
        residual = float(np.max(np.abs(d['TU'] - d['AU'] - d['EU'])))
        if residual > 1e-8:
            raise ValueError(f'{name}: TU != AU + EU (max residual {residual})')
        result[name] = d
    return result


def summarize(mask, parts, wrong, wrong_fp, fp_entropy):
    n = int(mask.sum())
    if n == 0:
        raise ValueError('Empty difficulty subset')
    result = {
        'n_questions': n,
        'ensemble_error': float(wrong[mask].mean()),
        'fp_error': float(wrong_fp[mask].mean()),
        'fp_mean_entropy': float(fp_entropy[mask].mean()),
        'fp_entropy_auroc_against_fp_errors': safe_auroc(fp_entropy[mask], wrong_fp[mask]),
        'decompositions': {},
    }
    for name, part in parts.items():
        tu, au, eu = [part[key][mask] for key in ('TU', 'AU', 'EU')]
        w = wrong[mask]
        mean_tu = float(tu.mean())
        result['decompositions'][name] = {
            'TU_mean': mean_tu,
            'AU_mean': float(au.mean()),
            'EU_mean': float(eu.mean()),
            'EU_share_of_mean_TU': float(eu.mean() / mean_tu) if mean_tu > 0 else None,
            'EU_wrong_mean': safe_mean(eu[w]),
            'EU_right_mean': safe_mean(eu[~w]),
            'auroc_TU': safe_auroc(tu, w),
            'auroc_AU': safe_auroc(au, w),
            'auroc_EU': safe_auroc(eu, w),
        }
    return result


def correlations(per_subject, names):
    acc = np.asarray([r['fp_accuracy'] for r in per_subject], dtype=float)
    out = {}
    for name in names:
        out[name] = {}
        for key in ('TU', 'AU', 'EU'):
            vals = np.asarray([r[f'{name}_{key}'] for r in per_subject], dtype=float)
            if len(np.unique(vals)) < 2 or len(np.unique(acc)) < 2:
                out[name][key] = {'spearman_rho': None, 'p_value_two_sided': None}
            else:
                test = spearmanr(acc, vals)
                out[name][key] = {
                    'spearman_rho': float(test.statistic),
                    'p_value_two_sided': float(test.pvalue),
                }
    return out


def save_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--members', type=Path, required=True)
    parser.add_argument('--reference', type=Path, default=Path('results/fp/fp32'))
    parser.add_argument('--difficulty', type=Path, default=Path('results/mmlu_difficulty.json'))
    parser.add_argument('--k', type=int, default=20)
    parser.add_argument('--max-members', type=int, default=None)
    parser.add_argument('--out', type=Path, default=None,
                        help='Output directory (default: <members>/uncertainty_k<k>)')
    args = parser.parse_args()

    P, labels, subjects, files = load_predictions(args.members, args.max_members)
    with np.load(args.reference / 'probs.npz', allow_pickle=False) as ref:
        for key in ('probs', 'labels', 'subjects'):
            if key not in ref:
                raise ValueError(f'Reference missing {key}')
        p_fp = np.asarray(ref['probs'], dtype=np.float64)
        labels_fp = ref['labels']
        subjects_fp = ref['subjects'].astype(str)
    if not np.array_equal(labels_fp, labels) or not np.array_equal(subjects_fp, subjects):
        raise ValueError('FP reference differs in label or subject ordering')
    if p_fp.shape != (len(labels), 4):
        raise ValueError('FP reference probability shape mismatch')
    validate_probabilities(p_fp[None, :, :])

    rank, hard_subjects, easy_subjects = read_difficulty(args.difficulty, subjects, args.k)
    hard = np.isin(subjects, hard_subjects)
    easy = np.isin(subjects, easy_subjects)
    masks = {
        'all': np.ones(len(labels), dtype=bool),
        'hard': hard,
        'middle': ~(hard | easy),
        'easy': easy,
    }
    P_bar = P.mean(0)
    wrong = P_bar.argmax(axis=-1) != labels
    wrong_fp = p_fp.argmax(axis=-1) != labels
    fp_entropy = entropy(p_fp)
    parts = get_parts(P)

    report = {
        'members_folder': str(args.members),
        'reference_folder': str(args.reference),
        'difficulty_file': str(args.difficulty),
        'n_members': int(P.shape[0]),
        'n_questions': int(P.shape[1]),
        'difficulty_definition': 'FP32 per-subject accuracy; lower accuracy is harder',
        'uncertainty_level': 'constrained four-option MMLU answer-choice distribution',
        'epistemic_caveat': 'EU denotes between-quantized-member disagreement, an epistemic proxy, not verified posterior epistemic uncertainty',
        'k': args.k,
        'hard_subjects': hard_subjects,
        'easy_subjects': easy_subjects,
        'groups': {name: summarize(mask, parts, wrong, wrong_fp, fp_entropy)
                   for name, mask in masks.items()},
    }
    per_subject = []
    for subject in rank:   # preserve difficulty order
        mask = subjects == subject
        row = {
            'subject': subject,
            'group': 'hard' if subject in hard_subjects else 'easy' if subject in easy_subjects else 'middle',
            'n': int(mask.sum()),
            'fp_accuracy': float(1 - wrong_fp[mask].mean()),
            'ensemble_accuracy': float(1 - wrong[mask].mean()),
        }
        for name, d in parts.items():
            for key in ('TU', 'AU', 'EU'):
                row[f'{name}_{key}'] = float(d[key][mask].mean())
            row[f'{name}_EU_error_auroc'] = safe_auroc(d['EU'][mask], wrong[mask])
        per_subject.append(row)
    report['difficulty_correlations'] = correlations(per_subject, parts)

    per_question = []
    for i, subject in enumerate(subjects):
        row = {
            'question_index': i,  # index into the saved, consistently ordered probability files
            'subject': str(subject),
            'group': 'hard' if hard[i] else 'easy' if easy[i] else 'middle',
            'label': int(labels[i]),
            'fp_wrong': int(wrong_fp[i]),
            'ensemble_wrong': int(wrong[i]),
            'fp_entropy': float(fp_entropy[i]),
        }
        for name, d in parts.items():
            for key in ('TU', 'AU', 'EU'):
                row[f'{name}_{key}'] = float(d[key][i])
        per_question.append(row)

    out = args.out or (args.members / f'uncertainty_k{args.k}')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    save_csv(out / 'per_subject.csv', per_subject)
    save_csv(out / 'per_question.csv', per_question)

    print(f'Ensemble: {args.members}; members={P.shape[0]}, questions={P.shape[1]}')
    print(f'Hard / middle / easy question counts: {hard.sum()} / {masks["middle"].sum()} / {easy.sum()}')
    print('\nMetric         All EU      Hard EU     Middle EU   Easy EU    Spearman rho (FP acc vs EU)')
    for name in parts:
        vals = [report['groups'][grp]['decompositions'][name]['EU_mean']
                for grp in ('all', 'hard', 'middle', 'easy')]
        rho = report['difficulty_correlations'][name]['EU']['spearman_rho']
        print(f'{name:12s}  ' + '  '.join(f'{v:10.6f}' for v in vals) + f'   {rho:+.3f}')
    print('\nAUROC for detecting WRONG ensemble answers (higher uncertainty -> wrong):')
    for grp in ('all', 'hard', 'middle', 'easy'):
        print(f'  {grp:7s}: ' + ', '.join(
            f'{name} EU={report["groups"][grp]["decompositions"][name]["auroc_EU"]}'
            for name in parts))
    print(f'\nSaved: {out / "summary.json"}')
    print(f'       {out / "per_subject.csv"}')
    print(f'       {out / "per_question.csv"}')
    print('Note: labels and subjects checked; unique question IDs are not available in earlier runs.')


if __name__ == '__main__':
    main()
