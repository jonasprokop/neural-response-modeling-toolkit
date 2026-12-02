# ZWM 170M full-token 12-layer sweep: MUA + tracked V1

This sweep evaluates **all 12 every-second-block `ln_1` layers** on both the
original Papale normalized MUA (1,024 channels) and the frozen KS4 longitudinal
tracks (1,173 units). MUA uses the original public BBScore metric and
per-target sklearn-equivalent GCV/LOOCV; tracks use the **separately adapted**
tracked noise-ceiling scorer. Do not equate the absolute scores across cohorts.

The previously completed layer **index 3 = `transformer.h.6.ln_1`** is reused:

- Features: `results/zwm_v1_paper_mua_spatial_exact_h100`
- Validated Gram / MUA score 0.937233: `results/zwm_v1_paper_mua_spatial_exact_mem16`
- Tracked result: `results/zwm_v1_tracked_spatial_exact_mem16` (complete its report first)

**Neither baseline path is modified by this sweep**, except the optional
readout-only job that adds `exact/readout.npz` to the existing layer-3 Gram
folder after verifying the recomputed predictions and selected ridge alphas
against the saved `predictions.npz`. Original summary and predictions remain
untouched. All 11 other layers live under
`results/zwm_fulltoken_12layer_v1/layer_XX/{source,gram,tracked}`.

## Storage / retention before submission

FP32 exact full-token features are **65.47 GiB/layer**, uncompressed; per-layer
FP64 train+test Gram is **3.70 GiB**, and retained panel checkpoints can add
~1.8 GiB. Additional 11-layer totals before compression: **720 GiB features,
41 GiB completed Grams, ~20 GiB panels**, plus readouts, transient files and
headroom. Aim for ~**1 TiB additional available quota**, not just `df` free
space. `.npz` compression reduces features size, but do not assume any fixed
ratio. No sweep command deletes intermediates. Preserve them for >=7 days
after the complete report, verify readouts and scores, then delete manually
only after confirming backups or a reproducible extraction process. There
is intentionally **no scheduled deletion**.

On MetaCentrum:

```bash
ROOT=$(realpath /storage/brno2/home/jonas_prokop/visual_models)
CODE="$ROOT/code/papala_tsvd_trainer"
SIF="$ROOT/containers/tvsd-bookworm.sif"
PY=/mnt/tvsd/envs/zwm-py310/bin/python
SWEEP="$ROOT/results/zwm_fulltoken_12layer_v1"
cd "$CODE"
df -h "$ROOT"
du -sh "$ROOT/results/zwm_v1_paper_mua_spatial_exact_h100" \
       "$ROOT/results/zwm_v1_paper_mua_spatial_exact_mem16" \
       "$ROOT/results/zwm_v1_tracked_spatial_exact_mem16" 2>/dev/null
# Also check USER/PROJECT quota in myMetaCentrum; df shows shared filesystem,
# not necessarily your quota. The commands below cannot see remote quota.
```

## 0. Freeze the sweep (once, inside Singularity)

Do **not** substitute a `/storage/...` path for `/mnt/tvsd/...` in this or any
subsequent stage; the tracked protocol freezes the resolved Gram root.

```bash
export SINGULARITYENV_PYTHONPATH=/project:/mnt/tvsd/code/ZWM
singularity exec --bind "$CODE:/project" --bind "$ROOT:/mnt/tvsd" \
  --pwd /project "$SIF" "$PY" \
  -m transformer_model.benchmark_spatial_layer_sweep \
  --phase init --root /mnt/tvsd/results/zwm_fulltoken_12layer_v1 \
  --config /project/configs/tvsd_zwm_paper_mua_v1.yaml \
  --bbscore-root /mnt/tvsd/code/bbscore_public \
  --mua-root /mnt/tvsd/data/papale_mua_release/TVSD \
  --base-source /mnt/tvsd/results/zwm_v1_paper_mua_spatial_exact_h100 \
  --base-gram /mnt/tvsd/results/zwm_v1_paper_mua_spatial_exact_mem16 \
  --base-tracked /mnt/tvsd/results/zwm_v1_tracked_spatial_exact_mem16 \
  --shards 4
```

`init` compares the original layer-3 protocol against current model weights,
image identities, RGB files, MUA sources and pinned BBScore source hashes. It
refuses inconsistent data. All 11 new `protocol.json` files are immutable.
Re-running `init` with identical arguments is safe.

## 1. Extract 11 missing layers in one ZWM forward pass

```bash
qsub -J '0-3%2' "$CODE/jobs/zwm_sweep_extract_gpu.pbs"
```

Four independent, resumable extraction shards. This intentionally skips layer
3; it hooks the other 11 ZWM blocks in one upstream `single_image_forward()`
per RGB image. Every `.npz` chunk is atomically written as validated FP32
features. A rerun verifies existing chunks before skipping them. Run extraction
in ZWM repo's working directory; the PBS script handles that.

## 2. Stream each new FP64 Gram and validate 300 sampled rows

**Only after all extraction subjobs finish successfully:**

```bash
qsub -J '0-10%2' "$CODE/jobs/zwm_sweep_gram_gpu.pbs"
```

Array slot `0..10` maps to layer index `[0,1,2,4,5,6,7,8,9,10,11]`.
Requests 16 GiB GPU VRAM, panel_rows=3000, FP64 tiled accumulation. Each
layer produces a train+test Gram, panel checkpoints, and `validation.json`.
Each subjob validates **>=300 rows** and all four relative-error diagnostics
at <=1e-10. Do not run MUA/tracked fits for unvalidated layers.

## 3a. MUA fit + dual readout for all 12 layers

**Only after Gram stage is complete** (it is safe to run MUA and tracked
preparation concurrently with each other):

```bash
qsub -J '0-11%2' "$CODE/jobs/zwm_sweep_mua_fit_gpu.pbs"
```

Array `0..10`: new 11 layers, fit+score+persist
`exact/{readout.npz,predictions.npz,summary.json}`. Array `11`: **original
layer 3, readout-only**; recomputes full-data dual coefficients and verifies
predictions/alphas before writing `exact/readout.npz`, without overwriting
old scores. The MUA jobs request **32 GB GPU VRAM**, avoiding the observed
~22 GiB borderline peak on 24 GiB cards.

The `readout.npz` is the actual full-data ridge readout: FP64 dual matrix
`[22248, 1024]`, per-channel alpha, intercept and frozen train stimulus IDs.
To predict novel stimuli, construct a cross-Gram using the saved training
mean `gram/exact/parts/train_mean.npy` and frozen same-layer train features.

## 3b. Prepare and fit all tracked mask groups on each layer

**After all 11 Grams validate:**

```bash
qsub -J '0-10%2' "$CODE/jobs/zwm_sweep_tracked_prepare_cpu.pbs"
```

After preparation finishes, each of 11 layers has 584 mask groups split into
8 deterministic cubic-balanced shards. Run 88 resumable subjobs:

```bash
qsub -J '0-87%4' "$CODE/jobs/zwm_sweep_tracked_fit_gpu.pbs"
```

Array index maps to `layer_slot=index//8`, `shard=index%8`; at most four GPUs
concurrently. Each worker stages its layer's immutable FP64 Gram to 10 GB
local scratch; the per-group centering and dual fitting are unchanged. GPU
VRAM minimum **24 GB**, 16 GB CPU RAM. Each group's `group_progress/XXXX.npz`
contains dual coefficients, alpha, per-group centering and test predictions.
Completed groups are checkpointed and never refitted on resume.

**After all tracked fits finish:**

```bash
qsub -J '0-10%2' "$CODE/jobs/zwm_sweep_tracked_report_cpu.pbs"
```

This produces each layer's `tracked/{scores.npz,predictions.npz,summary.json}`
without changing the original layer-3 tracked output. If layer 3's existing
tracked array is finished but its `summary.json` is missing, complete that
original `benchmark_spatial_tracked --phase report` separately.

## 4. Check status and summarize

```bash
singularity exec --bind "$CODE:/project" --bind "$ROOT:/mnt/tvsd" \
  --pwd /project "$SIF" "$PY" \
  -m transformer_model.benchmark_spatial_layer_sweep \
  --phase status --root /mnt/tvsd/results/zwm_fulltoken_12layer_v1

# Only after all 12 MUA and tracked summaries are present:
singularity exec --bind "$CODE:/project" --bind "$ROOT:/mnt/tvsd" \
  --pwd /project "$SIF" "$PY" \
  -m transformer_model.benchmark_spatial_layer_sweep \
  --phase report --root /mnt/tvsd/results/zwm_fulltoken_12layer_v1
```

`layer_sweep_summary.json` gives the full per-layer scores and the descriptive
best-layer index separately for original MUA BBScore and adapted tracked
BBScore. **Best-layer choice on the same held-out test is a model-selection
maximum**: it replicates the original benchmark reporting practice but is not
an unbiased generalization estimate. We retain all 12 scores, not just peaks.

PBS logs: `$ROOT/logs/zwm_sweep_<stage>.<PBS_JOBID>.log`. For each stage wait
until the array's subjobs are `F` and `Exit_status=0` before submitting the
next dependent stage; `B` on the parent array is *Begun*, not completed.
Do not send downstream array jobs ahead of the prerequisites unless explicit
PBS dependencies have been configured.

No existing MUA / tracked layer-3 job needs to be cancelled or rerun.
