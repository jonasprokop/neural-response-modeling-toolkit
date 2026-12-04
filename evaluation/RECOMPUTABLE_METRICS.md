# Recomputable evaluation protocol (v2)

Compute all model metrics from **saved test predictions and observed repeats**, not from a frozen, model-specific ceiling cache. Scoring is a separate CPU stage; no changes to models, trained weights, Gram matrices, or existing `predictions.npz` files are required.

## Primary outputs

- **Sinz correlation-to-average:** Pearson correlation of the prediction average and response average across **all** observed unique test stimuli for each neuron. The population *mean/median* turn undefined per-neuron Pearson values into zero (as in `sinz_model/analysis.py`). The per-neuron field preserves the undefined value as NaN. Key: `sinz_corr_to_average`.
- **Cadena 2024 FEVE:** `cadena_feve` with per-neuron explainable-fraction filter **strictly >0.15**; reference formula uses unbiased presentation variance (ddof=1), mean across images of within-image unbiased noise variances (ddof=1), residual MSE over presentations. `cadena2024_formula_match` covers neurons with all test images repeated; `cadena2024_tracked` labels the ragged adaptation. FEV is the *data quality* ratio, FEVE the *model score*.
- **Original BBScore on MUA:** reconstructed 30 x 100 x 1024 response tensor, split-half Spearman-Brown, 50 draws, *one shared repetition-index permutation per animal per draw*, one `np.random.RandomState(42)` consumed sequentially by F then N; transformed test Pearson `2r/(1+r)`, denominator floored at `1e-6`, median over all 1024 MUA channels. The original paper's RNG state is unknown, and 42 is our documented choice. Keys: `bbscore_zwm` and per-channel `bbscore_*` fields. Unlike a saved/reused ceiling this is reproducible and automatically recomputed for **each** model, but must give numerically matching ceilings when saved targets are the same (float32 versus float64 does not imply bitwise equality; compare with a stated tolerance).

**BBScore is the same metric on MUA and tracked neurons.** The equation, transformed Pearson numerator, Spearman–Brown correction, 50 split-half draws, flooring, and per-output score do **not** change with the cohort. What changes is the *resampling estimator of reliability*, because tracked units can have different numbers of repeats for different stimuli. On balanced MUA, the original upstream single trial-index permutation is shared across images and channels of each animal. For tracks, a separately seeded stream is used per neuron; a shared permutation is used only if the observed trials have provably aligned repeat keys, and otherwise per-image splits are used. Both are BBScore; the metadata records the sampling scheme and number of usable images. A tracked score is not a literal replay of the upstream dense MUA assembly, and cross-cohort aggregate values should not be confused with paired model comparison on the same recorded units. The other two primary metrics also retain observed-stimulus coverage in metadata.

## Run now: two completed MUA models

On skirit, after applying this patch and pulling the commit:

```bash
ROOT=$(realpath /storage/brno2/home/jonas_prokop/visual_models)
CODE="$ROOT/code/papala_tsvd_trainer"
qsub "$CODE/jobs/rescore_mua_original_cpu.pbs"
```

This produces **new**, never-overwritten per-channel NPZ + summary JSON pairs in `results/mua_original_bbscore_rescore_v2`, for:

1. Sinz MUA best checkpoint evaluation: `results/sinz_mua_v1/runs/7a703dcc-8b6d-43f1-83c4-d98747a7e90a/evaluation_recheck/predictions.npz`
2. ZWM full-token MUA layer 3: `results/zwm_v1_paper_mua_spatial_exact_mem16/exact/predictions.npz`

The first uses Sinz's saved `repeat_index` and `mask`; the second uses ZWM's saved `response_repetitions`. The same three metrics are computed for both. The input file SHA256, scorer hashes, RNG seed, and protocol label are written to the JSON provenance. The `.npz` includes per-neuron values and original ceilings.

The CPU job first runs the **read-only upstream audit** (`evaluation/audit_sinz_zwm_mua_bbscore.py`) against Sinz/ZWM stored responses and the local `bbscore_public` checkout, saving `paired_audit/summary.json`. It checks stimulus IDs, repeat-index order, source response equality and the upstream split-half source. If anything disagrees, the job fails **before** emitting new scoring results. This distinguishes a mere shared scoring algorithm from truly shared biological test targets.

## Later: tracked models and other ZWM layers

For each later saved test predictions file, run the **same** CLI:

```bash
PYTHONPATH="$CODE" "$ROOT/envs/zwm-py310/bin/python" \
  -m evaluation.compare_evaluations \
  --predictions "/path/to/finished/predictions.npz" \
  --output "/path/to/new_versioned_protocol_scores.npz" \
  --seed 42 --splits 50 --bbscore-protocol auto
```

`auto` chooses the exact upstream dense *resampling* (`original_mua`) only for the complete 512 F + 512 N MUA cohort. It **hard-fails** for any 1,024-column file whose F/N cohort cannot be verified; supply `--widths '{"F":512,"N":512}'` for the genuine Papale MUA, or `--bbscore-protocol adapted` explicitly for tracked data with 1,024 outputs. For other widths, `auto` selects the observation-aware resampling; the BBScore equation is identical. The word `adapted` refers to the sampling arrangement, **not a distinct metric**. Do not copy ceilings from other cohorts; do not pretend a ragged tracked observation matrix is a balanced original MUA assembly. Use `--reliability-export-dir` and `--prepared-root` for tracked reliability provenance when applicable, or `--measured-reliability --prepared-root` for MUA when available.

The existing source-ZWM GPU scorer (`benchmark_spatial_exact`) and tracked per-neuron scorer continue to save their original outputs for reproducibility; **the versioned CPU rescore is authoritative for cross-model comparisons.** No refitting or re-extraction is necessary.

## Trial order and statistical assumptions

- A *shared* split-half permutation is valid **only** if every image has the same
  explicitly identified repetition positions. For `original_mua`, those are
  reconstructed from `repeat_index`. For `adapted`, pass `repeat_index` or
  `session_repeat_index` (paired with `session`) in the saved predictions; the
  scorer sorts each image by these keys, checks uniqueness and matching keys,
  and then uses an upstream-style shared permutation. The complete original
  MUA scorer keeps the upstream F-then-N global RNG behavior; the adapted
  scorer isolates its RNG per neuron.
- **Session alone is not a repetition-order key.** The current tracked
  `predictions.npz` saves `session` but not `session_repeat_index`.
  Without a trustworthy within-session ordinal, the scorer explicitly uses
  `per_image_no_keys` even for equal repeat counts, rather than assuming saved
  row order corresponds across images. Per-image draws have identical
  marginal sampling distribution under exchangeable trials, but with shared
  across-image session drift they can have a different reliability estimate.
  Unkeyed values are sorted solely to make finite-draw Monte Carlo output
  invariant to arbitrary file row shuffles; no temporal alignment is inferred.
- In a ragged per-image split with odd repeat count, halves have sizes
  `floor(n/2)` and `ceil(n/2)`. Standard Spearman–Brown correction assumes
  equally sized halves; the resulting estimator therefore has an additional
  approximation/bias relative to balanced original MUA data. We record the
  per-output split scheme in `bbscore_split_scheme` and aggregate counts in
  `bbscore_zwm.split_scheme_counts`.
- For a source audit, compare computed ceilings to tolerance, not bitwise:
  the saved Sinz targets may be float32 whereas ZWM targets are float64.
