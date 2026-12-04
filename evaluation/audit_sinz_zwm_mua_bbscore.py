#!/usr/bin/env python3
"""Read-only, paired Sinz MUA vs ZWM full-token BBScore audit.

Uses the SAME saved ZWM upstream-BBScore ceiling for both models, independently
checks Sinz raw responses against the 30x100x1024 source repetitions, and
(optionally) reruns the verbatim upstream split-half function. No model fits.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path

import numpy as np


def original_function(filename: Path, function: str):
    tree = ast.parse(filename.read_text(), filename=str(filename))
    matches = [node for node in tree.body if isinstance(node, ast.FunctionDef)
               and node.name == function]
    if len(matches) != 1:
        raise ValueError(f'Cannot locate original {function} in {filename}')
    namespace = {'np': np}
    exec(compile(ast.fix_missing_locations(ast.Module(body=matches, type_ignores=[])),
                 str(filename), 'exec'), namespace)
    return namespace[function]


def pearson_columns(actual: np.ndarray, predicted: np.ndarray):
    a = actual.astype(np.float64, copy=False)
    b = predicted.astype(np.float64, copy=False)
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    den = np.linalg.norm(ac, axis=0) * np.linalg.norm(bc, axis=0)
    out = np.divide((ac * bc).sum(axis=0), den,
                    out=np.full(a.shape[1], np.nan), where=den > 0)
    return np.clip(out, -1.0, 1.0)


def source_bbscore_pearson(actual: np.ndarray, predicted: np.ndarray):
    """Formula in bbscore_public/metrics/utils.py; source constant convention."""
    r = pearson_columns(actual, predicted)
    va = actual.var(axis=0)
    vp = predicted.var(axis=0)
    constant = (va < 1e-8) | (vp < 1e-8)
    out = np.divide(2*r, 1+r, out=np.full_like(r, np.nan), where=r != -1)
    out[r == 1] = 1.
    if constant.any():
        out[constant] = np.all(np.isclose(actual[:, constant], predicted[:, constant],
                                           rtol=1e-5, atol=1e-8), axis=0).astype(float)
    return out


def unpack_sinz(s: dict, ordered_z_ids):
    required = ('prediction', 'response', 'mask', 'image_id', 'repeat_index')
    missing = set(required) - set(s)
    if missing:
        raise KeyError(f'Sinz predictions.npz missing {sorted(missing)}')
    prediction, response = (np.asarray(s[name]) for name in ('prediction', 'response'))
    mask = np.asarray(s['mask'], bool)
    image_id = np.asarray(s['image_id'], int)
    repeat_index = np.asarray(s['repeat_index'], int)
    if prediction.shape != response.shape or mask.shape != response.shape or response.shape[1] != 1024:
        raise ValueError('Sinz prediction/response/mask shapes do not match 1024 MUA channels')
    numeric_z = [int(str(v).rsplit(':', 1)[-1]) for v in ordered_z_ids]
    if len(numeric_z) != 100 or set(numeric_z) != set(map(int, np.unique(image_id))):
        raise ValueError('Sinz and ZWM test stimulus ID sets disagree')
    if len(set(numeric_z)) != 100:
        raise ValueError('Duplicate ZWM test IDs')
    data = np.empty((30, 100, 1024), np.float64)
    predicted = np.empty((100, 1024), np.float64)
    max_repeated_prediction_sd = 0.
    for i, stim in enumerate(numeric_z):
        candidates = np.flatnonzero(image_id == stim)
        for lo, hi in ((0, 512), (512, 1024)):
            # A row belongs to F or N, not both. Every neuron of its animal
            # must be observed; this was guaranteed by Papale MUA import.
            rows = candidates[np.all(mask[candidates, lo:hi], axis=1)]
            if len(rows) != 30 or np.any(mask[rows, (512 if lo == 0 else 0):
                                                   (1024 if lo == 0 else 512)]):
                raise ValueError(f'Sinz test repeat/mask mismatch: image={stim}, channels={lo}:{hi}')
            repeats = repeat_index[rows]
            if not np.array_equal(np.sort(repeats), np.arange(30)):
                raise ValueError(f'Sinz repeat IDs mismatch: image={stim}, channels={lo}:{hi}')
            ordered = rows[np.argsort(repeats)]
            data[:, i, lo:hi] = response[ordered, lo:hi]
            predicted[i, lo:hi] = prediction[ordered, lo:hi].mean(axis=0)
            max_repeated_prediction_sd = max(max_repeated_prediction_sd,
                float(prediction[ordered, lo:hi].std(axis=0).max()))
    return predicted, data, max_repeated_prediction_sd


def pyfloat(x):
    return float(x) if np.isfinite(x) else None


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--sinz', required=True, type=Path, help='Sinz evaluation_recheck/predictions.npz')
    a.add_argument('--zwm', required=True, type=Path, help='ZWM spatial exact/predictions.npz')
    a.add_argument('--output', required=True, type=Path, help='New directory for audit outputs')
    a.add_argument('--bbscore-root', type=Path, help='Local original bbscore_public checkout (optional)')
    args = a.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f'Would not overwrite existing audit: {args.output}')
    with np.load(args.sinz, allow_pickle=False) as f:
        s = {k: f[k] for k in f.files if k in ('prediction','response','mask','image_id','repeat_index')}
    with np.load(args.zwm, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    for k in ('stimulus_ids', 'response', 'response_repetitions',
              'prediction', 'bbscore_pearson', 'raw_pearson',
              'noise_ceiling', 'noise_corrected_pearson', 'split_half_reliability'):
        if k not in z:
            raise KeyError(f'ZWM exact predictions missing {k}')
    if z['response'].shape != (100, 1024) or z['response_repetitions'].shape != (30, 100, 1024):
        raise ValueError('ZWM saved test data have unexpected shapes')
    if z['noise_ceiling'].shape != (1024,):
        raise ValueError('ZWM ceiling shape mismatch')
    sinz_pred, sinz_reps, pred_repeat_sd = unpack_sinz(s, z['stimulus_ids'])
    source_reps = np.asarray(z['response_repetitions'], np.float64)
    source_mean = np.asarray(z['response'], np.float64)
    rep_max_diff = float(np.max(np.abs(sinz_reps-source_reps)))
    rep_mean_diff = float(np.mean(np.abs(sinz_reps-source_reps)))
    if not np.allclose(sinz_reps, source_reps, rtol=3e-4, atol=3e-4):
        raise ValueError(f'STOP: Sinz repetitions differ from ZWM source; max_abs={rep_max_diff:.6g}')
    sinz_means = sinz_reps.mean(axis=0)
    mean_max_diff = float(np.max(np.abs(sinz_means-source_mean)))
    if not np.allclose(sinz_means, source_mean, rtol=3e-4, atol=3e-4):
        raise ValueError(f'STOP: Sinz means differ from ZWM test_MUA; max_abs={mean_max_diff:.6g}')
    upstream_ceiling_error = None
    if args.bbscore_root:
        func = original_function(args.bbscore_root/'data/utils.py', 'split_half_consistency')
        rng = np.random.RandomState(42)
        recalculated = np.concatenate([
            func(source_reps[:, :, lo:hi], n_splits=50, rng=rng)
            for lo, hi in ((0,512),(512,1024))])
        upstream_ceiling_error = float(np.max(np.abs(recalculated - z['split_half_reliability'])))
        if not np.allclose(recalculated, z['split_half_reliability'], atol=1e-11, rtol=1e-11):
            raise ValueError('STOP: saved ZWM ceiling differs from rerun of upstream BBScore at seed 42')
    zr = pearson_columns(source_mean, z['prediction'])
    sr = pearson_columns(source_mean, sinz_pred)
    sb = source_bbscore_pearson(source_mean, sinz_pred)
    zb = source_bbscore_pearson(source_mean, z['prediction'])
    if not np.allclose(zr, z['raw_pearson'], atol=1e-8, rtol=1e-8):
        raise ValueError('STOP: saved ZWM raw Pearson differs from recalculation')
    if not np.allclose(zb, z['bbscore_pearson'], atol=1e-8, rtol=1e-8):
        raise ValueError('STOP: saved ZWM BBScore numerator differs from recalculation')
    ceiling = np.asarray(z['noise_ceiling'], float)
    if not np.allclose(ceiling, np.maximum(z['split_half_reliability'], 1e-6)):
        raise ValueError('STOP: ZWM ceiling does not match BBScore floor')
    sinz_ceiled, zwm_ceiled = sb/ceiling, zb/ceiling
    if not np.allclose(zwm_ceiled, z['noise_corrected_pearson'], atol=1e-8, rtol=1e-8):
        raise ValueError('STOP: ZWM corrected score differs from saved value')
    stats = dict(
        protocol='identical saved source responses, 50-split original BBScore ceiling, seed=42, same channel ordering',
        n_channels=1024, n_images=100, n_trials=30,
        test_repetitions_max_abs_diff=rep_max_diff,
        test_repetitions_mean_abs_diff=rep_mean_diff,
        mean_response_max_abs_diff=mean_max_diff,
        sinz_prediction_repeat_max_sd=pred_repeat_sd,
        upstream_ceiling_rerun_max_abs_diff=upstream_ceiling_error,
        ceiling_nonpositive=int(np.sum(z['split_half_reliability']<=0)),
        ceiling_floored=int(np.sum(z['split_half_reliability']<=1e-6)),
        sinz_raw_pearson_median=float(np.median(sr)),
        zwm_raw_pearson_median=float(np.median(zr)),
        raw_paired_median_delta=float(np.median(sr-zr)),
        sinz_bbscore_median=float(np.median(sinz_ceiled)),
        zwm_bbscore_median=float(np.median(zwm_ceiled)),
        bbscore_paired_median_delta=float(np.median(sinz_ceiled-zwm_ceiled)),
        sinz_wins_raw=int(np.sum(sr>zr)),
        sinz_wins_bbscore=int(np.sum(sinz_ceiled>zwm_ceiled)),
        ceiling_restricted={})
    for cutoff in (0.05, 0.15, 0.3):
        sel = z['split_half_reliability'] > cutoff
        stats['ceiling_restricted'][str(cutoff)] = {
            'n':int(sel.sum()),'sinz_bbscore_median':pyfloat(np.median(sinz_ceiled[sel])) if sel.any() else None,
            'zwm_bbscore_median':pyfloat(np.median(zwm_ceiled[sel])) if sel.any() else None}
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'per_channel.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(('neuron_id','reliability_unfloored','ceiling_used',
                    'sinz_raw_r','zwm_raw_r','sinz_bbscore','zwm_bbscore','sinz_minus_zwm_raw'))
        for i in range(1024):
            w.writerow((f'{"F" if i<512 else "N"}/{i%512}',
                float(z['split_half_reliability'][i]),float(ceiling[i]),
                float(sr[i]),float(zr[i]),float(sinz_ceiled[i]),
                float(zwm_ceiled[i]),float(sr[i]-zr[i])))
    (args.output/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats,indent=2))


if __name__ == '__main__':
    main()
