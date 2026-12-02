#!/bin/bash
# Shared environment for the 11 new layers; the old layer-3 products are immutable.
ROOT=$(realpath /storage/brno2/home/jonas_prokop/visual_models)
CODE="$ROOT/code/papala_tsvd_trainer"
SIF="$ROOT/containers/tvsd-bookworm.sif"
PY=/mnt/tvsd/envs/zwm-py310/bin/python
SWEEP="$ROOT/results/zwm_fulltoken_12layer_v1"
C_SWEEP=/mnt/tvsd/results/zwm_fulltoken_12layer_v1

zwm_sweep_slot_to_layer() {
  local index="$1"
  [[ "$index" =~ ^([0-9]|10)$ ]] || { echo "Invalid sweep slot: $index" >&2; return 2; }
  if (( index >= 3 )); then
    ZWM_LAYER=$((index+1))
  else
    ZWM_LAYER=$index
  fi
  printf -v ZWM_LAYER_PAD '%02d' "$ZWM_LAYER"
}

zwm_sweep_logs() {
  local stage="$1"
  : "${PBS_JOBID:?PBS job id required}"
  mkdir -p "$ROOT/logs"
  exec > "$ROOT/logs/zwm_sweep_${stage}.${PBS_JOBID}.log" 2>&1
  trap 'rc=$?; echo "EXIT $(date -Is) code=$rc"' EXIT
  echo "START $(date -Is) stage=$stage host=$(hostname) job=$PBS_JOBID"
  test -f "$SIF" || { echo 'Missing Singularity SIF' >&2; exit 3; }
  test -f "$SWEEP/sweep_protocol.json" || { echo 'Run sweep init first' >&2; exit 3; }
}

zwm_sweep_env() {
  export SINGULARITYENV_PYTHONPATH=/project:/mnt/tvsd/code/ZWM
  export SINGULARITYENV_HF_HUB_OFFLINE=1
  export SINGULARITYENV_TRANSFORMERS_OFFLINE=1
  export SINGULARITYENV_HF_HOME=/mnt/tvsd/cache/huggingface
  export SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1
  export SINGULARITYENV_OMP_NUM_THREADS=4
  export SINGULARITYENV_OPENBLAS_NUM_THREADS=4
  export SINGULARITYENV_MKL_NUM_THREADS=4
  export SINGULARITYENV_CUDA_DEVICE_ORDER=PCI_BUS_ID
  if [[ "${CUDA_VISIBLE_DEVICES:-}" == GPU-* && "$CUDA_VISIBLE_DEVICES" != *,* ]]; then
    local index
    index=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | \
      awk -F, -v uuid="$CUDA_VISIBLE_DEVICES" \
      '{gsub(/^[ \t]+|[ \t]+$/, "", $1);gsub(/^[ \t]+|[ \t]+$/, "", $2); if ($2==uuid) print $1}')
    [[ "$index" =~ ^[0-9]+$ ]] || { echo 'PBS GPU UUID not found' >&2; exit 4; }
    export SINGULARITYENV_CUDA_VISIBLE_DEVICES="$index"
  fi
}

zwm_sweep_exec_cpu() {
  singularity exec --bind "$CODE:/project" --bind "$ROOT:/mnt/tvsd" \
    --pwd /project "$SIF" "$PY" "$@"
}

zwm_sweep_exec_gpu() {
  singularity exec --nv --bind "$CODE:/project" --bind "$ROOT:/mnt/tvsd" \
    --pwd /project "$SIF" "$PY" "$@"
}

zwm_sweep_gpu_preflight() {
  zwm_sweep_exec_gpu - <<'PY'
import torch
if not torch.cuda.is_available():
    raise RuntimeError('No CUDA device available')
g = torch.cuda.get_device_properties(0)
print('Torch:', torch.__version__, 'CUDA:', torch.version.cuda,
      'GPU:', g.name, 'VRAM GiB:', round(g.total_memory/2**30, 2), flush=True)
if (g.major, g.minor) == (12, 0) and (
        torch.version.cuda is None or
        tuple(int(x) for x in torch.version.cuda.split('.')[:2]) < (12,8)):
    raise RuntimeError('Blackwell requires CUDA 12.8+ PyTorch')
a=torch.randn((64,64),device='cuda',dtype=torch.float64)
torch.linalg.eigh(a@a.T)
print('FP64 eigh preflight PASS',flush=True)
PY
}

zwm_sweep_check_validation() {
  python3 - "$1" <<'PY'
import json, math, sys
p=sys.argv[1]
v=json.load(open(p))
if int(v['sample_rows']) < 300:
    raise SystemExit('Gram needs at least 300-row validation')
for k in ('direct_relative_max','test_relative_max',
          'symmetry_relative_max','row_sum_relative_max'):
    n=float(v[k])
    if not math.isfinite(n) or not 0 <= n <= 1e-10:
        raise SystemExit(f'Gram validation failed: {k}={n}')
print('300-row FP64 Gram validation PASS',flush=True)
PY
}
