# ZWM 12-layer sweep: equivalence proof v2

This replaces historical bitwise equivalence with two independent checks.
Original layer-3 features/Grams/readouts are immutable. Old proof v1 markers
remain archived and do NOT count as v2 proofs.

1. On the *same* GPU run `ZWMFeatures` twice on each shard's first 16 images.
   Require bitwise repeatability.
2. Compare the same images from `ZWMLayerBank` with that single hook, bitwise.
   If either comparison fails, **stop**; do not silently apply tolerances.
3. Independently measure stored-vs-current `max_abs`, relative L2,
   minimum per-image cosine, and maximum per-image L2 residual divided by the
   median L2 distance across pairs of distinct saved images.
4. Approve a cross-hardware policy **from all four diagnostics**, never a
   hardcoded BF16 absolute threshold.

On MetaCentrum, set the usual ROOT/CODE/SIF/PY/SWEEP variables:

```bash
ROOT=$(realpath /storage/brno2/home/jonas_prokop/visual_models)
CODE="$ROOT/code/papala_tsvd_trainer"
SIF="$ROOT/containers/tvsd-bookworm.sif"
PY=/mnt/tvsd/envs/zwm-py310/bin/python
SWEEP="$ROOT/results/zwm_fulltoken_12layer_v1"
C_SWEEP=/mnt/tvsd/results/zwm_fulltoken_12layer_v1

# One GPU job diagnoses all four 16-image shards and writes NO features.
qsub "$CODE/jobs/zwm_sweep_diagnose_v2_gpu.pbs"
```

After the diagnostic job finishes, inspect JSONs under
`$SWEEP/bank_layer3_equivalence/diagnostic_shard_{0..3}.v2.json`.
Every `single_repeat_bitwise` and `single_bank_bitwise` must be `true`.
Inspect `historical_pair_ratio_max` and `historical_min_image_cosine` across
all shards. Choose tolerances with a documented margin based on the observed
distribution and acceptable effect on Gram/ridge fit. **No default tolerance.**

Then freeze the policy **once** (replace the `YOUR_...` placeholders):

```bash
export SINGULARITYENV_PYTHONPATH=/project:/mnt/tvsd/code/ZWM
singularity exec --bind "$CODE:/project" --bind "$ROOT:/mnt/tvsd" \
  --pwd /project "$SIF" "$PY" \
  -m transformer_model.benchmark_spatial_layer_sweep \
  --phase set-policy --root "$C_SWEEP" \
  --max-historical-ratio YOUR_MEASURED_THRESHOLD \
  --min-historical-cosine YOUR_MEASURED_THRESHOLD

# Resume the 4-shard array. Shards 1 and 3 only run their 16-image
# v2 proof, validate existing chunks, and stop; NO re-extraction.
# Shards 0 and 2 run proof and then extract only their missing chunks.
qsub -J '0-3%2' "$CODE/jobs/zwm_sweep_extract_gpu.pbs"
```

Optional proof-only alternative: `qsub -v PROOF_MODE=prove-shard
"$CODE/jobs/zwm_sweep_diagnose_v2_gpu.pbs"`; it writes no features.

Original chunks from completed shards 1 and 3 remain untouched. Extract
validates each existing `.npz` and only recomputes missing layer chunks. If
extraction runs on a different GPU/software stack than the proof, it reruns
same-GPU validation and archives the preceding proof JSON. GPU model,
Torch/CUDA version, hostname and PBS job id are saved for newly created chunks
in `extraction_provenance_v2/shard_N.json`. Existing pre-v2 chunks have
unknown GPU provenance unless their historical PBS logs establish it.

A proof that was created on other hardware is NOT a permanent bypass. A
nonrepeatable GPU must stop the run and use a separately justified gate.
The Gram phase requires all four version-2 proof markers.
