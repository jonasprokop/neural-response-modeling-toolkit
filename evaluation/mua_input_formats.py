"""Lossless adapter: existing ZWM `exact/predictions.npz` to CPU scorer rows.

Read-only: never rewrite predictions. The model was fit and evaluated already.
This adapter makes source ZWM and Sinz use the *same* three CPU metrics.
"""
from __future__ import annotations

import numpy as np


def flatten_zwm_mua(arrays):
    required = {'prediction', 'response', 'response_repetitions', 'stimulus_ids'}
    if not required.issubset(arrays.files):
        raise ValueError(f'ZWM MUA NPZ missing {sorted(required - set(arrays.files))}')
    reps = np.asarray(arrays['response_repetitions'])
    pred = np.asarray(arrays['prediction'])
    mean = np.asarray(arrays['response'])
    ids = np.asarray(arrays['stimulus_ids'])
    if (reps.ndim != 3 or reps.shape != (30, 100, 1024)
            or pred.shape != (100, 1024) or mean.shape != pred.shape
            or ids.shape != (100,) or len(np.unique(ids)) != 100):
        raise ValueError('Unexpected ZWM original Papale MUA test dimensions')
    if not np.isfinite(reps).all() or not np.isfinite(pred).all():
        raise ValueError('Nonfinite original response or prediction')
    if not np.allclose(reps.mean(axis=0), mean, rtol=3e-4, atol=3e-4):
        raise ValueError('Saved source repetition means differ from the target response')
    rows = 30 * 100
    return dict(prediction=np.repeat(pred, 30, axis=0),
                response=reps.transpose(1, 0, 2).reshape(rows, 1024),
                mask=np.ones((rows, 1024), dtype=bool),
                image_id=np.repeat(ids, 30),
                repeat_index=np.tile(np.arange(30, dtype=np.int64), 100),
                neuron_ids=np.asarray([f'{g}/{i}' for g in ('F', 'N') for i in range(512)]),
                groups=np.asarray(['F'] * 512 + ['N'] * 512))
