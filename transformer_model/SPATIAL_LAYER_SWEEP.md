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

Four independent, resumable extraction shards, preserving all existing layer-3
features. **Equivalence proof v2** replaces the old invalid historical bitwise
check: the original single-hook is repeated twice on the same GPU, then its
output is compared bitwise with the bank on that GPU. Independently, the live
bank is compared with historical layer-3 features using relative L2, cosine,
and a per-image residual normalized by the median inter-image distance.
The latter requires explicit calibrated tolerances. A different GPU may change
BF16 outputs without changing the model pipeline. Existing feature chunks are
verified and skipped, including complete shards 1 and 3. Read the protocol and
PBS instructions in `SWEEP_EQUIVALENCE_V2.md` **before** restarting extraction.

## 2. Stream each new FP64 Gram and validate 300 sampled rows

**Only after all extraction subjobs finish successfully:**

```bash
qsub -J '0-10%2' "$CODE/jobs/zwm_sweep_gram_gpu.pbs"
```

Array slot `0..10` maps to layer index `[0,1,2,4,5,6,7,8,9,10,11]`.
Requests 16 GiB GPU VRAM, panel_rows=3000, FP64 tiled accumulation. Each
layer produces a train+test Gram, panel checkpoints, and `validation.json`.
Each subjob first requires all four layer-3 hook-equivalence proofs, then
validates **>=300 rows** and all four relative-error diagnostics at <=1e-10.
Do not run MUA/tracked fits for unvalidated layers.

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
These dual coefficients are retained for audit only; efficient novel-stimulus
inference uses the mandatory **primal export in step 4**. Never stream the
65 GiB training features on every novel inference batch. Before novel
inference, the first 16 stored training images are re-extracted **on the
actual inference GPU**; maximum feature drift is reported and the induced
readout-prediction drift must be <=1e-3 of saved held-out prediction SD
for every MUA channel and tracked neuron. A failing audit aborts inference.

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

## 4. Export verified primal readouts for both MUA and tracked targets

**Only after BOTH MUA fit and tracked report are finished for every layer:**

```bash
qsub -J '0-11%2' "$CODE/jobs/zwm_sweep_primal_export16_gpu.pbs"
```

This also exports **existing layer 3** (array index 3). The exporter requests
**16 GB minimum GPU VRAM**, 24 GB CPU RAM, and processes 768 output columns
at a time in FP64 (256 feature rows per GEMM update). Final centering and
intercept calculations process only 64 output rows at a time; the exporter
never materializes the full 768-by-786,432 group-mean tensor on GPU.
For every layer it loads the original 1,024 MUA duals and
584 tracked group checkpoints (1,173 neurons), computes the group means, and
streams frozen FP32 training features into a single primal model:

- `primal_readouts/layer_XX/weights_fp64.npy`: `[2197,786432]`, verified
  FP64 reference, output-major contiguous, approximately 12.9 GiB.
- `primal_readouts/layer_XX/weights_fp32.npy`: same shape, approximately
  6.4 GiB, optional accelerated inference copy.
- `intercepts_fp64.npy`, `intercepts_fp32.npy`, `validation.json` and
  `export_manifest.json`. Work is resumed by output-column checkpoint.

The exporter **requires** FP64 predictions to match the 100 held-out test
images' original MUA and tracked dual predictions with max error normalized
by prediction SD <=1e-10. FP32 weights are accepted for automatic inference
only if their separately measured maximum SD-relative test error <=1e-3.
Otherwise inference automatically uses FP64 output-slab streaming, also on a
16-GB GPU. The chosen weights are loaded **once into 24 GB host RAM** before
inference; no repeated 13-GiB NFS reads per image batch. The FP64 weight
checkpoint remains the reference, with per-output errors and ridge alphas
recorded in `validation.json` without relaxing the original FP64 gate.
Duals, Gram and source features are retained until manually approved cleanup. No 8-GB GPU variant is supported.

## 5. Novel-stimulus inference on a 16-GB GPU

Make a UTF-8 file with a list of the new RGB images, one absolute **Singularity**
path per line, e.g. `/mnt/tvsd/data/stimuli/classical_0001.png`. The original
ZWM `single_image_forward` and exactly the frozen layer hook are used for
inference; the same `ZWMLayerBank` vs single-hook equivalence proofs are
required. The default `auto` mode preloads the ~6.4 GiB FP32 readout on GPU
if the ZWM backbone leaves at least 3 GiB spare headroom. Otherwise it
streams the primal readout by output slabs. FP64-reference mode also streams
weights in slabs, never loading the ~13 GiB array alongside the backbone.
Novel images are evaluated in batches of 64 features to amortize weight I/O.

```bash
JOB=$(qsub -v 'ZWM_INFER_LAYER=3,ZWM_INFER_LIST=/mnt/tvsd/data/stimuli/classical_images.txt,ZWM_INFER_OUTPUT=/mnt/tvsd/results/zwm_classical/layer3.npz' \
  "$CODE/jobs/zwm_primal_infer16_gpu.pbs")
echo "$JOB"
```

Those are **example** paths: replace them with actual existing files. The
output `.npz` contains `prediction_mua` `[N,1024]` and
`prediction_tracked` `[N,1173]`, ordered by image-list rows. No retraining.

## 6. Check status and summarize

```bash
singularity exec --bind "$CODE:/project" --bind "$ROOT:/mnt/tvsd" \
  --pwd /project "$SIF" "$PY" \
  -m transformer_model.benchmark_spatial_layer_sweep \
  --phase status --root /mnt/tvsd/results/zwm_fulltoken_12layer_v1

# Only after all 12 MUA + tracked fits AND primal exports are verified:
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
