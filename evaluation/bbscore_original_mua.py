"""Recomputable BBScore for the original balanced Papale TVSD MUA cohort.

The split-half operation follows bbscore_public/data/utils.py exactly:
one RandomState(42), one permutation of repetition indices per split shared
across every image and channel, with its RNG state continued from F to N.
The original published RNG state is unknown: seed 42 is our *declared*
reproduction protocol, not a claim about the private paper run.

Unlike a cached ceiling, this uses held-out *repetitions* saved alongside a
model's predictions. An optional row-format adapter reconstructs the original
[repetition, image, channel] tensor from Sinz's masked presentations.
"""
from __future__ import annotations

import numpy as np

from .evaluation_protocols import bbscore_pearson_scorer


def dense_mua_from_presentations(prediction, response, mask, image_id,
                                 repeat_index, groups, *, strict=True):
    """Return (mean_predictions, repetitions, ordered_image_ids).

    Input arrays are [presentations, channels]. Each animal can have its own
    presentation rows (as in Sinz), or share rows (as in reconstructed ZWM).
    An explicit repeat_index is REQUIRED: input-row order is not a substitute
    for the original repetition index. Raises rather than silently dropping
    conditions/channels. In strict mode require TVSD's 100 x 30 x (512+512).
    """
    p, y = np.asarray(prediction), np.asarray(response)
    m = np.asarray(mask, dtype=bool)
    ids, repeats, group = map(np.asarray, (image_id, repeat_index, groups))
    if (p.ndim != 2 or p.shape != y.shape or m.shape != y.shape or
            ids.shape != (len(y),) or repeats.shape != (len(y),) or
            group.shape != (y.shape[1],)):
        raise ValueError('MUA input axes disagree')
    if not np.issubdtype(repeats.dtype, np.integer):
        raise ValueError('repeat_index must be integer')
    if not np.isin(group, ('F', 'N')).all() or not all(np.any(group == g) for g in ('F', 'N')):
        raise ValueError('MUA requires explicit F/N neuron groups')
    widths = [int(np.sum(group == g)) for g in ('F', 'N')]
    if strict and widths != [512, 512]:
        raise ValueError(f'Original MUA must contain 512 F and 512 N channels; got {widths}')
    if not np.isfinite(y[m]).all() or not np.isfinite(p[m]).all():
        raise ValueError('Nonfinite observed prediction/response')

    conditions = np.unique(ids)
    if strict and len(conditions) != 100:
        raise ValueError(f'Original MUA requires 100 test stimuli; got {len(conditions)}')
    n_reps = None
    res = np.empty((0, len(conditions), y.shape[1]), dtype=np.float64)
    pred = np.empty((len(conditions), y.shape[1]), dtype=np.float64)
    for animal in ('F', 'N'):
        col = np.flatnonzero(group == animal)
        blocks = []
        for stim in conditions:
            rows = np.flatnonzero(ids == stim)
            observed = m[np.ix_(rows, col)]
            good = observed.any(axis=1)
            if not np.all(observed[good]):
                raise ValueError(f'Partly observed {animal} channel block on image {stim}')
            take = rows[good]
            if not len(take):
                raise ValueError(f'Missing {animal} repetitions of image {stim}')
            if n_reps is None:
                n_reps = len(take)
                if n_reps < 2 or (strict and n_reps != 30):
                    raise ValueError(f'Unexpected MUA repetition count: {n_reps}')
                res = np.empty((n_reps, len(conditions), y.shape[1]), dtype=np.float64)
            if len(take) != n_reps or not np.array_equal(np.sort(repeats[take]), np.arange(n_reps)):
                raise ValueError(f'Original repeated-test indexing disagrees: animal={animal} image={stim}')
            blocks.append(take[np.argsort(repeats[take])])
        # group labels may be noncontiguous; indices, not a 0:512 assumption.
        for i, rows in enumerate(blocks):
            res[:, i, :][:, col] = y[np.ix_(rows, col)]
            pred[i, col] = p[np.ix_(rows, col)].mean(axis=0)
    return pred, res, conditions


def original_mua_split_half(repetitions, groups, *, splits=50, seed=42):
    """Source-equivalent `split_half_consistency` for balanced test tensors.

    Index permutations are shared across channels and stimuli per split and
    consumed sequentially for F then N. No alternate per-neuron RNG streams.
    """
    reps = np.asarray(repetitions, dtype=np.float64)
    groups = np.asarray(groups)
    if reps.ndim != 3 or groups.shape != (reps.shape[2],) or reps.shape[0] < 2:
        raise ValueError('Expected repetitions [trials, images, channels]')
    if splits < 1 or not np.isfinite(reps).all():
        raise ValueError('Invalid split count or nonfinite MUA repeats')
    if not np.isin(groups, ('F', 'N')).all():
        raise ValueError('Only F/N MUA groups are supported')
    rng = np.random.RandomState(seed)
    halves = reps.shape[0] // 2
    result = np.empty(reps.shape[2], dtype=np.float64)
    for animal in ('F', 'N'):
        col = np.flatnonzero(groups == animal)
        if not len(col):
            continue
        data = reps[:, :, col]
        scores = np.zeros((splits, len(col)), dtype=np.float64)
        for s in range(splits):
            idx = rng.permutation(reps.shape[0])
            first = data[idx[:halves]].mean(axis=0)
            second = data[idx[halves:]].mean(axis=0)
            a = first - first.mean(axis=0)
            b = second - second.mean(axis=0)
            numerator = np.sum(a * b, axis=0)
            denom = np.sqrt(np.sum(a * a, axis=0) * np.sum(b * b, axis=0))
            with np.errstate(divide='ignore', invalid='ignore'):
                corr = numerator / denom
            corr = np.nan_to_num(corr)
            with np.errstate(divide='ignore', invalid='ignore'):
                scores[s] = 2. * corr / (1. + corr)
        result[col] = scores.mean(axis=0)
    return result


def original_mua_bbscore(prediction, repetitions, groups, *, splits=50, seed=42):
    """Per-channel score with original BBScore numerator and flooring.

    Scores and ceilings are intentionally computed fresh on each call.
    """
    reps = np.asarray(repetitions, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if prediction.shape != reps.shape[1:]:
        raise ValueError('Prediction must be [images, channels]')
    observed = reps.mean(axis=0)
    r = np.asarray([bbscore_pearson_scorer(observed[:, i], prediction[:, i])
                    for i in range(reps.shape[2])])
    reliability = original_mua_split_half(reps, groups, splits=splits, seed=seed)
    floor = np.maximum(reliability, 1.e-6)
    return dict(bbscore_transformed_pearson=r,
                bbscore_split_half_sb_reliability=reliability,
                bbscore_clipped_ceiling=floor,
                bbscore_noise_corrected=r / floor)
