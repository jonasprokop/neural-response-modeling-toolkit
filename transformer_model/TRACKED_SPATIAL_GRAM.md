# Full-token ZWM: reuse the MUA Gram for tracked single units

This is a **separate adapted readout**, not an alteration of the original
Papale MUA result.  The shared 22,248-by-22,248 FP64 MUA Gram and 100-by-22,248
test Gram may come from the H100 or the 16/32 GiB streamed implementation.
Only a completed `exact/gram_manifest.json` is accepted for fitting.
The PBS worker also requires `exact/validation.json` from at least 300
sampled rows.  It stages the 3.7 GiB training Gram to local scratch once per
worker, retaining the canonical MUA Gram path in the frozen protocol.  This
keeps random group-submatrix reads off NFS without needing 24+ GiB host RAM.

The tracked cohort has 1,173 F/N readouts in 584 observation-mask groups.
No individual neuron has duplicate train images.  The 44,496 presentation
rows are indexed by `stimulus_id` into the **22,248-image** shared Gram, not
used as Gram rows.  Each mask group gets its own double-centered train and
cross-Gram, FP64 eigen-GCV selection of 21 ridge alphas independently per
neuron, and test predictions.  The 100-image test never informs alpha choice.
Each group saves its dual coefficients and per-group centering values to
support a later kernel-based Classical Experiments adapter.

The scorer is the existing **adapted tracked-neuron** split-half BBScore
implementation, not Papale's dense 30-repeat split-half ceiling.  Cross-cohort
noise-normalized values must not be interpreted as directly comparable.
The selected layer is the previously pooled-MUA-selected layer `h.6.ln_1`;
this is not a full 12-layer peak search.

## After a 16 GiB streamed Gram finishes

Run the following on an allocated CPU compute node.  Do **not** run GPU fitting
on a login node.  Preparing only needs the original `protocol.json`, so it can
also be done before the Gram finishes.  Always prepare **inside the same
Singularity mount** used by the workers: the source Gram path is frozen as a
provenance field, and `/storage/...` differs from `/mnt/tvsd/...`.

```bash
ROOT=$(realpath /storage/brno2/home/jonas_prokop/visual_models)
CODE="$ROOT/code/papala_tsvd_trainer"
SIF="$ROOT/containers/tvsd-bookworm.sif"
PY=/mnt/tvsd/envs/zwm-py310/bin/python
GRAM=/mnt/tvsd/results/zwm_v1_paper_mua_spatial_exact_mem16
TRACK=/mnt/tvsd/results/zwm_v1_tracked_spatial_exact_mem16
export SINGULARITYENV_PYTHONPATH=/project:/mnt/tvsd/code/ZWM

singularity exec --bind "$CODE:/project" --bind "$ROOT:/mnt/tvsd" \
  --pwd /project "$SIF" "$PY" \
  -m transformer_model.benchmark_spatial_tracked \
  --phase prepare --config /project/configs/tvsd_zwm_paper_v1.yaml \
  --gram-root "$GRAM" --output "$TRACK" --shards 8
```

After the Gram has finished, validate it on CPU before submitting fit jobs:

```bash
singularity exec --bind "$CODE:/project" --bind "$ROOT:/mnt/tvsd" \
  --pwd /project "$SIF" "$PY" \
  -m transformer_model.benchmark_spatial_streamed --mode validate \
  --source /mnt/tvsd/results/zwm_v1_paper_mua_spatial_exact_h100 \
  --output "$GRAM" --sample-rows 300 --device cpu
```

The MUA full-token ridge fit is a **separate** job using the existing
`jobs/zwm_spatial_shared_fit_gpu.pbs`; do not submit it twice.  The tracked
readout has its own script and output directory.  First benchmark the largest
mask group on shard zero, with the checkpoint saved for resumption:

```bash
# Bounded pilot: shard zero's largest group (22,248 images)
qsub -v ZWM_TRACK_SHARD_INDEX=0,ZWM_TRACK_MAX_GROUPS=1 \
  "$CODE/jobs/zwm_spatial_tracked_fit_gpu.pbs"

# After checking the pilot's FP64 eigendecomposition, VRAM and estimated time:
# Eight cost-balanced, independently restartable shards; at most two GPUs.
qsub -J 0-7%2 "$CODE/jobs/zwm_spatial_tracked_fit_gpu.pbs"
```

The dedicated tracked PBS script currently targets `mem16` Gram/output paths
only.  For `mem32` or `h100`, explicitly update **both** paths and prepare a
different output directory; do not assume a `ZWM_GRAM_VARIANT` variable is
supported by this script.  Default requests are `gpu_mem=24gb`, `mem=16gb`,
and `scratch_local=10gb`: actual VRAM sufficiency for the largest 22,248-image
eigenproblem **must be verified on a real GPU**.  If the 24 GiB pilot runs
out of VRAM, resubmit with a `qsub -l select=...:gpu_mem=32gb:...` override.
The full-shard array uses a
PBS `-J 0-7%2` concurrency cap (supported by the same MetaCentrum PBS syntax
used for previous Optuna arrays).  Completed group checkpoints remain valid
after walltime/OOM interruptions.  Do not submit two workers for the same
shard concurrently.

## Progress and reporting

```bash
singularity exec --bind "$CODE:/project" --bind "$ROOT:/mnt/tvsd" \
  --pwd /project "$SIF" "$PY" \
  -m transformer_model.benchmark_spatial_tracked \
  --phase status --output "$TRACK"

# Run this only once all 584 group files exist, on CPU
singularity exec --bind "$CODE:/project" --bind "$ROOT:/mnt/tvsd" \
  --pwd /project "$SIF" "$PY" \
  -m transformer_model.benchmark_spatial_tracked \
  --phase report --config /project/configs/tvsd_zwm_paper_v1.yaml \
  --gram-root "$GRAM" --output "$TRACK"
```

Every completed group has its own compressed checkpoint in
`group_progress/*.npz`.  `predictions.npz` is compatible with the project's
multi-protocol evaluation handoff; `scores.npz` and `summary.json` are written
only after all groups have finished.  PBS logs show per-group CUDA memory,
stage heartbeats, and a cubic-cost-weighted ETA for each shard.
