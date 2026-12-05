"""Immutable 12-layer full-token ZWM / Papale MUA + tracked sweep.

The existing, validated layer-3 extraction/Gram/readouts are REUSED, never
rewritten. Other 11 layers are extracted with ZWMLayerBank during a single
ZWM forward per stimulus, using the original exact FP32 chunk format.

Phases: init -> extract (PBS array) -> gram (external streamed implementation)
        -> MUA fit (external exact implementation)
        -> tracked prepare/fit/report (external implementation) -> report.

This orchestrator does not delete checkpoints. Source features and Grams are
retained until explicit human-approved cleanup after full verification.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
from pathlib import Path

import numpy as np
from PIL import Image

from sinz_model.runtime import load_config, sha256_file
from sinz_model.tvsd_data import TVSDTrainingBundle
from .benchmark_v1 import LAYERS, _atomic_json, _atomic_npz
from .benchmark_spatial_exact import (
    _protocol, _manifest, _chunk_spec, _read_chunk,
)
from .train import _safe_image

BASE_LAYER = 3
SWEEP_LAYERS = tuple(i for i in range(len(LAYERS)) if i != BASE_LAYER)
SCHEMA = 'zwm-12-layer-full-token-sweep-v1'


def layer_for_slot(slot):
    """The eleven PBS slots are 0..10; index 3 already exists."""
    if not 0 <= slot < len(SWEEP_LAYERS):
        raise ValueError(f'Sweep slot must be in [0,{len(SWEEP_LAYERS)})')
    return SWEEP_LAYERS[slot]


def layer_dirs(root, layer, manifest):
    """Return frozen (feature source, shared Gram, tracked output) paths."""
    if layer == BASE_LAYER:
        return tuple(Path(manifest[k]) for k in
                     ('base_source', 'base_gram', 'base_tracked'))
    layer_root = Path(root) / f'layer_{layer:02d}'
    return layer_root / 'source', layer_root / 'gram', layer_root / 'tracked'


def _frozen(root):
    path = Path(root) / 'sweep_protocol.json'
    data = json.loads(path.read_text())
    if (data.get('schema') != SCHEMA or data.get('layers') != list(LAYERS)
            or data.get('active_layers') != list(SWEEP_LAYERS)
            or not isinstance(data.get('extract_shards'), int)
            or data['extract_shards'] < 1):
        raise ValueError('Invalid or obsolete frozen sweep manifest')
    if Path(data['root']) != Path(root).resolve():
        raise ValueError('Sweep root mount changed: use the frozen Singularity path')
    base_file = Path(data['base_source']) / 'protocol.json'
    if sha256_file(str(base_file)) != data['base_protocol_sha256']:
        raise ValueError('Source layer-3 protocol has changed')
    return data


def _matching_layer_protocol(base, candidate, layer):
    expected = dict(base, layer=LAYERS[layer], layer_index=layer)
    if candidate != expected:
        raise ValueError(f'Layer {layer} extraction protocol differs from layer 3')


def _valid_validation(root, *, min_rows=300):
    """Read the numerical validation marker, not merely its existence."""
    file = Path(root) / 'exact' / 'validation.json'
    if not file.is_file():
        return False
    try:
        data = json.loads(file.read_text())
        keys = ('direct_relative_max', 'test_relative_max',
                'symmetry_relative_max', 'row_sum_relative_max')
        return (int(data['sample_rows']) >= min_rows and
                all(np.isfinite(float(data[k])) and float(data[k]) <= 1e-10
                    and float(data[k]) >= 0. for k in keys))
    except (ValueError, KeyError, TypeError):
        return False


def init(root, *, config, bbscore_root, mua_root, base_source,
         base_gram, base_tracked, shards):
    """Freeze provenance for all layers before any expensive extraction."""
    if shards < 1:
        raise ValueError('Extraction shards must be positive')
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    base_source = Path(base_source).resolve()
    base_gram = Path(base_gram).resolve()
    base_tracked = Path(base_tracked).resolve()
    source_file = base_source / 'protocol.json'
    base = json.loads(source_file.read_text())
    gram_file = base_gram / 'protocol.json'
    if sha256_file(str(source_file)) != sha256_file(str(gram_file)):
        raise ValueError('Existing layer-3 source and Gram protocols differ')
    if not (base_gram / 'exact' / 'gram_manifest.json').is_file():
        raise ValueError('Existing layer-3 Gram must be complete')
    if not _valid_validation(base_gram):
        raise ValueError('Existing layer-3 Gram needs 300-row validation')
    cfg = load_config(config)
    bundle = TVSDTrainingBundle(cfg)
    regenerated = _protocol(cfg, bundle, layer_index=BASE_LAYER,
                            chunk_size=base['chunk_size'],
                            bbscore_root=bbscore_root, mua_root=mua_root)
    if json.loads(json.dumps(regenerated)) != base:
        raise ValueError('Live source/dataset/checkpoint differs from saved layer 3')
    frozen = dict(schema=SCHEMA, root=str(root), layers=list(LAYERS),
                  active_layers=list(SWEEP_LAYERS), extract_shards=shards,
                  base_source=str(base_source), base_gram=str(base_gram),
                  base_tracked=str(base_tracked),
                  base_protocol_sha256=sha256_file(str(source_file)),
                  chunk_size=base['chunk_size'], n_train=len(base['train_ids']),
                  n_test=len(base['test_ids']),
                  retention='Manual cleanup only, after >=7 days and verification')
    manifest_path = root / 'sweep_protocol.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != frozen:
            raise ValueError('Existing sweep manifest differs; do not overwrite')
    else:
        _atomic_json(manifest_path, frozen)
    for layer in SWEEP_LAYERS:
        src, _, _ = layer_dirs(root, layer, frozen)
        src.mkdir(parents=True, exist_ok=True)
        proposed = dict(base, layer=LAYERS[layer], layer_index=layer)
        _manifest(src, proposed, create=True)
    print(f'Frozen {len(LAYERS)} layers: reuse layer {BASE_LAYER}; '
          f'extract {len(SWEEP_LAYERS)} layers, {shards} shards, '
          f'{len(base["train_ids"])+len(base["test_ids"])} stimuli', flush=True)


PROOF_SCHEMA = 'zwm-bank-single-hook-same-gpu-v2'
POLICY_SCHEMA = 'zwm-layer3-cross-hardware-policy-v2'


def _audit_dir(root):
    return Path(root) / 'bank_layer3_equivalence'


def _hardware():
    import torch
    return dict(host=socket.gethostname(), pbs_jobid=os.environ.get('PBS_JOBID'),
                torch_version=str(torch.__version__), cuda_version=str(torch.version.cuda),
                gpu_model=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None))


def _policy(root, frozen):
    path = _audit_dir(root) / 'policy_v2.json'
    if not path.is_file():
        raise FileNotFoundError(f'No calibrated cross-hardware policy: {path}; run diagnose for all shards, then set-policy')
    obj = json.loads(path.read_text())
    if (obj.get('schema') != POLICY_SCHEMA
            or obj.get('base_protocol_sha256') != frozen['base_protocol_sha256']
            or not np.isfinite(obj.get('max_historical_pair_ratio', float('nan')))
            or not 0 <= obj['max_historical_pair_ratio'] < 1
            or not np.isfinite(obj.get('min_historical_cosine', float('nan')))
            or not -1 <= obj['min_historical_cosine'] <= 1):
        raise ValueError(f'Invalid historical equivalence policy: {path}')
    for shard, expected_hash in obj.get('calibrated_diagnostics_sha256', {}).items():
        diagnostic = _audit_dir(root) / f'diagnostic_shard_{shard}.v2.json'
        if not diagnostic.is_file() or sha256_file(str(diagnostic)) != expected_hash:
            raise ValueError(f'Calibration diagnostic changed or missing: {diagnostic}')
    if len(obj.get('calibrated_diagnostics_sha256', {})) != frozen['extract_shards']:
        raise ValueError('Historical equivalence policy does not cover every shard')
    return obj, sha256_file(str(path))


def set_policy(root, *, max_ratio, min_cosine):
    """Explicit, human-calibrated tolerance. Never silently infer from two failures."""
    frozen = _frozen(root)
    if not (np.isfinite(max_ratio) and 0 <= max_ratio < 1
            and np.isfinite(min_cosine) and -1 <= min_cosine <= 1):
        raise ValueError('Require 0 <= max_ratio < 1 and -1 <= min_cosine <= 1')
    diagnostics = {}
    for shard in range(frozen['extract_shards']):
        f = _audit_dir(root) / f'diagnostic_shard_{shard}.v2.json'
        d = json.loads(f.read_text())
        if (d.get('schema') != PROOF_SCHEMA or not d.get('single_repeat_bitwise')
                or not d.get('single_bank_bitwise')
                or d.get('source_protocol_sha256') != frozen['base_protocol_sha256']):
            raise ValueError(f'Shard {shard} same-GPU diagnostics are not bitwise deterministic')
        diagnostics[str(shard)] = sha256_file(str(f))
    obj = dict(schema=POLICY_SCHEMA,
               base_protocol_sha256=frozen['base_protocol_sha256'],
               max_historical_pair_ratio=float(max_ratio),
               min_historical_cosine=float(min_cosine),
               calibrated_diagnostics_sha256=diagnostics)
    path = _audit_dir(root) / 'policy_v2.json'
    if path.exists() and json.loads(path.read_text()) != obj:
        raise ValueError('Calibration policy already exists and differs; do not silently overwrite it')
    if not path.exists():
        _atomic_json(path, obj)
    print(json.dumps(obj, indent=2), flush=True)


def _proof_reference(root, frozen, *, shard_index):
    reference = json.loads((Path(frozen['base_source']) / 'protocol.json').read_text())
    entries = list(_chunk_spec(reference))
    if not 0 <= shard_index < min(frozen['extract_shards'], len(entries)):
        raise ValueError('Invalid extraction shard for proof')
    start, ids = entries[shard_index]
    source_chunk = Path(frozen['base_source'])/'spatial_chunks'/f'{start:07d}.npz'
    return (reference, start, ids,
            dict(schema=PROOF_SCHEMA, layer_index=BASE_LAYER,
                 layer=LAYERS[BASE_LAYER], shard_index=shard_index,
                 chunk_start=start, n_images=len(ids),
                 source_protocol_sha256=frozen['base_protocol_sha256'],
                 source_chunk_sha256=sha256_file(str(source_chunk))))


def _equivalence_proof(root, frozen, *, shard_index):
    """Proof v2 requires same-GPU equality AND calibrated historical closeness.

    Original v1 proof files are intentionally ignored and preserved.
    """
    policy, policy_sha = _policy(root, frozen)
    _, _, _, expected = _proof_reference(root, frozen, shard_index=shard_index)
    expected['policy_sha256'] = policy_sha
    path = _audit_dir(root) / f'shard_{shard_index}.v2.json'
    if not path.exists():
        return False, path, expected
    saved = json.loads(path.read_text())
    if any(saved.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Stale or invalid layer-3 v2 equivalence proof: {path}')
    if not (saved.get('single_repeat_bitwise') is True
            and saved.get('single_bank_bitwise') is True
            and saved.get('historical_pair_ratio_max', float('inf')) <= policy['max_historical_pair_ratio']
            and saved.get('historical_min_image_cosine', -2.) >= policy['min_historical_cosine']):
        raise ValueError(f'Layer-3 proof metrics fail the frozen policy: {path}')
    return True, path, expected


def _cross_hardware_metrics(stored, current):
    """Scale residuals by median distance among *different* stored images."""
    if stored.shape != current.shape or stored.ndim != 2 or not np.isfinite(current).all():
        raise ValueError('Layer 3 live/stored dimensions or finiteness differ')
    x, y = stored.astype(np.float64), current.astype(np.float64)
    baseline_sq = np.sum(x * x, axis=1)
    pair_sq = np.maximum(baseline_sq[:, None] + baseline_sq[None, :] - 2 * x @ x.T, 0.)
    pair = np.sqrt(pair_sq[np.triu_indices(len(x), k=1)])
    baseline = float(np.median(pair)) if len(pair) else 0.
    residual = np.linalg.norm(y - x, axis=1)
    if baseline <= 0:
        if np.any(residual > 0):
            raise ValueError('Historical diagnostic has zero inter-image distance and nonzero residual')
        ratios = np.zeros_like(residual)
    else:
        ratios = residual / baseline
    norm_y = np.linalg.norm(y, axis=1)
    norm_x = np.linalg.norm(x, axis=1)
    dot = np.einsum('ij,ij->i', x, y)
    cosine = np.where((norm_x * norm_y) > 0, dot / np.maximum(norm_x * norm_y, 1e-300),
                      np.where((norm_x == 0) & (norm_y == 0), 1., 0.))
    return dict(historical_pairwise_median_l2=baseline,
                historical_pair_ratio_max=float(np.max(ratios)),
                historical_pair_ratio_median=float(np.median(ratios)),
                historical_min_image_cosine=float(np.min(np.clip(cosine, -1, 1))),
                historical_relative_l2=float(np.linalg.norm(y - x) / max(np.linalg.norm(x), 1e-300)),
                historical_max_abs=float(np.max(np.abs(y - x))))


def diagnose_shard(root, *, shard_index, create_proof=False):
    """Independent same-GPU single-repeat and single-hook/bank checks, 16 images.

    Never touches feature chunks, including already completed shards 1 and 3.
    """
    from .backbones import ZWMFeatures, ZWMLayerBank

    frozen = _frozen(root)
    reference, start, ids, expected = _proof_reference(root, frozen, shard_index=shard_index)
    policy = policy_sha = None
    if create_proof:
        policy, policy_sha = _policy(root, frozen)
        already, path, _ = _equivalence_proof(root, frozen, shard_index=shard_index)
        if already:
            prior = json.loads(path.read_text()).get('runtime', {})
            live = _hardware()
            fields = ('gpu_model', 'torch_version', 'cuda_version')
            if all(prior.get(k) == live.get(k) for k in fields):
                print(f'V2 PROOF ALREADY VALID shard={shard_index}: {path}', flush=True)
                return
            print(f'REVALIDATING proof on different GPU/software shard={shard_index}', flush=True)
    bc = reference['source_config']['model']['backbone']
    image_root = Path(reference['source_config']['data']['image_root'])
    single = bank = None
    first, again, multi = [], [], []
    try:
        single = ZWMFeatures(bc['model_ref'], repo_root=bc['repo_root'],
                             layer=LAYERS[BASE_LAYER], pooling='flatten')
        bank = ZWMLayerBank(bc['model_ref'], repo_root=bc['repo_root'],
                            layers=LAYERS, pooling='flatten')
        for stim in ids:
            path = _safe_image(image_root, reference['images'][stim][0])
            with Image.open(path) as src:
                image = src.convert('RGB')
                a = np.asarray(single.extract(image), dtype=np.float32)
                b = np.asarray(single.extract(image), dtype=np.float32)
                c = np.asarray(bank.extract(image)[BASE_LAYER], dtype=np.float32)
            shape = (1, reference['width'])
            if any(z.shape != shape or not np.isfinite(z).all() for z in (a, b, c)):
                raise ValueError(f'Invalid live features for stimulus {stim}')
            first.append(a[0]); again.append(b[0]); multi.append(c[0])
    finally:
        if single is not None:
            single.close()
        if bank is not None:
            bank.close()
    first, again, multi = [np.stack(items) for items in (first, again, multi)]
    original = _read_chunk(Path(frozen['base_source']) / 'spatial_chunks' / f'{start:07d}.npz',
                           ids, reference['width'])
    metrics = dict(single_repeat_bitwise=bool(np.array_equal(first, again)),
                   single_bank_bitwise=bool(np.array_equal(first, multi)),
                   single_repeat_max_abs=float(np.max(np.abs(first.astype('float64') - again))),
                   single_bank_max_abs=float(np.max(np.abs(first.astype('float64') - multi))),
                   **_cross_hardware_metrics(original, multi))
    result = dict(expected, **metrics, runtime=_hardware())
    diagnostic = _audit_dir(root) / f'diagnostic_shard_{shard_index}.v2.json'
    if create_proof and diagnostic.exists():
        # Calibration artifacts are immutable after the policy was created.
        # Other-GPU proof runs are retained separately, not silently replacing
        # the evidence used to calibrate the policy.
        history = _audit_dir(root) / 'diagnostic_history_v2'
        history.mkdir(parents=True, exist_ok=True)
        fingerprint = (result['runtime'].get('gpu_model') or 'unknown').replace(' ', '_').replace('/', '_')
        jobid = (result['runtime'].get('pbs_jobid') or 'interactive').replace('/', '_')
        extra = history / f'diagnostic_shard_{shard_index}.{fingerprint}.{jobid}.json'
        if extra.exists() and json.loads(extra.read_text()) != result:
            raise ValueError(f'Conflicting diagnostic run record: {extra}')
        if not extra.exists():
            _atomic_json(extra, result)
    else:
        _atomic_json(diagnostic, result)
    print(json.dumps(result, indent=2), flush=True)
    if create_proof:
        if not metrics['single_repeat_bitwise'] or not metrics['single_bank_bitwise']:
            raise ValueError('Same-GPU inference is not bitwise stable; calibrate a separate numerical gate')
        if (metrics['historical_pair_ratio_max'] > policy['max_historical_pair_ratio']
                or metrics['historical_min_image_cosine'] < policy['min_historical_cosine']):
            raise ValueError('Historical representation exceeds calibrated policy')
        proof = dict(result, policy_sha256=policy_sha)
        path = _audit_dir(root) / f'shard_{shard_index}.v2.json'
        if path.exists():
            previous = json.loads(path.read_text())
            if previous != proof:
                history = _audit_dir(root) / 'proof_history_v2'
                history.mkdir(parents=True, exist_ok=True)
                name = sha256_file(str(path))[:16]
                archived = history / f'shard_{shard_index}.{name}.json'
                if not archived.exists():
                    _atomic_json(archived, previous)
        _atomic_json(path, proof)
        print(f'V2 PROOF PASS shard={shard_index} images={len(ids)} file={path}', flush=True)


def verify_equivalence(root):
    """Mandatory v2 proof for each of the four frozen extraction shards."""
    frozen = _frozen(root)
    for shard in range(frozen['extract_shards']):
        exists, path, _ = _equivalence_proof(root, frozen, shard_index=shard)
        if not exists:
            raise FileNotFoundError(f'Layer-3 v2 same-GPU equivalence missing: {path}')
    print(f'Layer-3 v2 BANK equivalence verified for {frozen["extract_shards"]} shards',
          flush=True)


def _provenance_file(root, shard):
    return Path(root) / 'extraction_provenance_v2' / f'shard_{shard}.json'


def _record_chunk_provenance(root, frozen, *, shard_index, start, layers):
    """Attribute only chunks written by THIS process, not preexisting chunks."""
    path = _provenance_file(root, shard_index)
    if path.is_file():
        obj = json.loads(path.read_text())
        if (obj.get('schema') != 'zwm-sweep-chunk-origin-v2'
                or obj.get('source_protocol_sha256') != frozen['base_protocol_sha256']):
            raise ValueError(f'Incompatible chunk provenance manifest: {path}')
    else:
        obj = dict(schema='zwm-sweep-chunk-origin-v2', shard_index=shard_index,
                   source_protocol_sha256=frozen['base_protocol_sha256'], chunks={})
    runtime = _hardware()
    entry = obj['chunks'].setdefault(str(start), {})
    for layer in layers:
        key = str(layer)
        if key in entry and entry[key] != runtime:
            raise ValueError(f'Conflicting provenance for shard {shard_index}, chunk {start}, layer {layer}')
        entry[key] = runtime
    _atomic_json(path, obj)


def _validate_chunk_provenance(root, *, shard_index):
    """Old chunks without manifests are not retroactively attributed to a new GPU."""
    path = _provenance_file(root, shard_index)
    if path.is_file():
        print(f'Chunk provenance: {path}; pre-v2 chunks have unknown historical GPU', flush=True)
    else:
        print(f'Legacy shard {shard_index}: no per-chunk provenance yet; old PBS logs are authoritative',
              flush=True)


def extract(root, *, shard_index):
    """Write missing layers only; same-GPU v2 gate precedes all new extraction."""
    from .backbones import ZWMLayerBank

    root = Path(root).resolve()
    frozen = _frozen(root)
    shards = frozen['extract_shards']
    if not 0 <= shard_index < shards:
        raise ValueError(f'Extraction shard must be in [0,{shards})')
    reference = json.loads((Path(frozen['base_source']) / 'protocol.json').read_text())
    # A dedicated prove-shard job is enough for completed 1/3; don't stream
    # hundreds of gigabytes of already-valid layer chunks to regenerate proof.
    proved, _, _ = _equivalence_proof(root, frozen, shard_index=shard_index)
    if proved:
        previous = json.loads((_audit_dir(root) / f'shard_{shard_index}.v2.json').read_text())
        live = _hardware()
        keys = ('gpu_model', 'torch_version', 'cuda_version')
        proved = all(previous.get('runtime', {}).get(k) == live.get(k) for k in keys)
    if not proved:
        diagnose_shard(root, shard_index=shard_index, create_proof=True)
    sources = {}
    for layer in SWEEP_LAYERS:
        src, _, _ = layer_dirs(root, layer, frozen)
        candidate = json.loads((src / 'protocol.json').read_text())
        _matching_layer_protocol(reference, candidate, layer)
        (src / 'spatial_chunks').mkdir(parents=True, exist_ok=True)
        sources[layer] = src
    bc = reference['source_config']['model']['backbone']
    image_root = Path(reference['source_config']['data']['image_root'])
    model = None
    try:
        for chunk_number, (start, ids) in enumerate(_chunk_spec(reference)):
            if chunk_number % shards != shard_index:
                continue
            missing = []
            for layer in SWEEP_LAYERS:
                dest = sources[layer] / 'spatial_chunks' / f'{start:07d}.npz'
                if dest.exists():
                    _read_chunk(dest, ids, reference['width'])
                else:
                    missing.append(layer)
            if not missing:
                continue
            if model is None:
                model = ZWMLayerBank(bc['model_ref'], repo_root=bc['repo_root'],
                                     layers=LAYERS, pooling='flatten')
            arrays = {layer: np.empty((len(ids), reference['width']), dtype=np.float32)
                      for layer in missing}
            for row, stim in enumerate(ids):
                path = _safe_image(image_root, reference['images'][stim][0])
                with Image.open(path) as src:
                    values = model.extract(src.convert('RGB'))
                if len(values) != len(LAYERS):
                    raise ValueError('Layer bank returned an incorrect layer count')
                for layer in missing:
                    arr = np.asarray(values[layer], dtype=np.float32)
                    if arr.shape != (1, reference['width']) or not np.isfinite(arr).all():
                        raise ValueError(f'Invalid spatial activation: layer {layer}, stimulus {stim}')
                    arrays[layer][row] = arr[0]
            for layer in missing:
                dest = sources[layer] / 'spatial_chunks' / f'{start:07d}.npz'
                _atomic_npz(dest, stimulus_ids=np.asarray(ids), features=arrays[layer])
            _record_chunk_provenance(root, frozen, shard_index=shard_index,
                                     start=start, layers=missing)
            print(f'EXTRACT shard={shard_index}/{shards}, '
                  f'images={start+len(ids)}/{len(reference["train_ids"])+len(reference["test_ids"])} '
                  f'wrote_layers={missing}', flush=True)
    finally:
        if model is not None:
            model.close()
    _validate_chunk_provenance(root, shard_index=shard_index)


def status(root):
    root = Path(root).resolve()
    frozen = _frozen(root)
    result = []
    for layer in range(len(LAYERS)):
        source, gram, tracked = layer_dirs(root, layer, frozen)
        src_protocol_file = source / 'protocol.json'
        if not src_protocol_file.is_file():
            raise FileNotFoundError(src_protocol_file)
        protocol = json.loads(src_protocol_file.read_text())
        reference = json.loads((Path(frozen['base_source']) / 'protocol.json').read_text())
        _matching_layer_protocol(reference, protocol, layer)
        required = {f'{start:07d}.npz' for start, _ in _chunk_spec(protocol)}
        found = {f.name for f in (source/'spatial_chunks').glob('*.npz')}
        gram_manifest = gram / 'exact' / 'gram_manifest.json'
        completed_gram = False
        if gram_manifest.is_file():
            data = json.loads(gram_manifest.read_text())
            completed_gram = (data.get('protocol_sha256') ==
                              sha256_file(str(gram/'protocol.json')) and
                              (gram/'exact'/'gram_train.npy').is_file() and
                              (gram/'exact'/'gram_test.npy').is_file())
        mua = gram / 'exact' / 'summary.json'
        readout = gram / 'exact' / 'readout.npz'
        tracked_summary = tracked / 'summary.json'
        primal_manifest = root / 'primal_readouts' / f'layer_{layer:02d}' / 'export_manifest.json'
        result.append(dict(layer_index=layer, layer=LAYERS[layer],
                           extraction_chunks=len(found & required),
                           required_chunks=len(required),
                           gram_ready=completed_gram,
                           gram_validated=_valid_validation(gram),
                           mua_fitted=mua.is_file(),
                           mua_readout_saved=readout.is_file(),
                           tracked_prepared=(tracked/'tracked_protocol.json').is_file(),
                           tracked_fitted=tracked_summary.is_file(),
                           primal_export_verified=primal_manifest.is_file()))
    print(json.dumps(dict(schema=SCHEMA, layers=result), indent=2), flush=True)
    return result


def report(root):
    root = Path(root).resolve()
    frozen = _frozen(root)
    records = []
    for layer in range(len(LAYERS)):
        _, gram, tracked = layer_dirs(root, layer, frozen)
        if not _valid_validation(gram):
            raise ValueError(f'Layer {layer} Gram not validated')
        mua_file = gram / 'exact' / 'summary.json'
        readout_file = gram / 'exact' / 'readout.npz'
        track_file = tracked / 'summary.json'
        primal_file = root / 'primal_readouts' / f'layer_{layer:02d}' / 'export_manifest.json'
        if not primal_file.is_file():
            raise FileNotFoundError(f'Layer {layer}: 16GB primal export/verification missing')
        primal = json.loads(primal_file.read_text())
        if (primal.get('schema') != 'zwm-16g-primal-full-token-v1'
                or primal.get('layer') != layer or not primal.get('fp64_pass')):
            raise ValueError(f'Layer {layer}: primal not validated')
        if not (mua_file.is_file() and readout_file.is_file()
                and track_file.is_file()):
            raise FileNotFoundError(f'Layer {layer}: MUA readout or MUA/tracked summary missing')
        with np.load(readout_file,allow_pickle=False) as readout:
            if (str(readout['schema'].item()) != 'zwm-full-token-dual-ridge-v1'
                    or str(readout['layer'].item()) != LAYERS[layer]
                    or str(readout['protocol_sha256'].item()) !=
                        sha256_file(str(gram/'protocol.json'))
                    or readout['dual'].shape != (22248,1024)
                    or readout['alpha_per_channel'].shape != (1024,)
                    or readout['response_mean'].shape != (1024,)):
                raise ValueError(f'Layer {layer}: MUA dual readout has inconsistent provenance')
        mua = json.loads(mua_file.read_text())
        track = json.loads(track_file.read_text())
        if (mua.get('layer') != LAYERS[layer]
                or track.get('layer') != LAYERS[layer]
                or mua.get('n_channels') != 1024
                or track.get('n_neurons') != 1173):
            raise ValueError(f'Layer {layer} has mismatching score cohort/provenance')
        records.append(dict(layer_index=layer,layer=LAYERS[layer],
                            primal_fp32_accepted=bool(primal.get('fp32_pass')),
                            mua_bbscore_median=float(mua['original_bbscore_median']),
                            mua_raw_pearson_median=float(mua['raw_pearson_median']),
                            tracked_noise_corrected_median=track['noise_corrected']['median'],
                            tracked_n_valid=track['noise_corrected']['n_valid'],
                            tracked_raw_pearson_median=track['raw_pearson']['median']))
    best_mua = max(records,key=lambda item:item['mua_bbscore_median'])
    valid_tracks = [r for r in records
                    if r['tracked_noise_corrected_median'] is not None]
    if not valid_tracks:
        raise ValueError('No valid tracked scores')
    best_tracks = max(valid_tracks,key=lambda item:item['tracked_noise_corrected_median'])
    data = dict(schema=SCHEMA, layers=records,
                best_mua=dict(layer_index=best_mua['layer_index'],
                              score=best_mua['mua_bbscore_median']),
                best_tracked=dict(layer_index=best_tracks['layer_index'],
                                  score=best_tracks['tracked_noise_corrected_median']),
                caveat='Best-layer scores selected on held-out test are descriptive maxima, '
                       'not unbiased estimates of new-sample generalization. '
                       'MUA and tracked ceiling definitions are different.')
    _atomic_json(root/'layer_sweep_summary.json', data)
    print(json.dumps(data,indent=2),flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase',required=True,
                    choices=('init','extract','diagnose','set-policy','prove-shard','verify-equivalence','status','report'))
    ap.add_argument('--root',required=True,help='Sweep root within Singularity')
    ap.add_argument('--config',help='Frozen original MUA config (init only)')
    ap.add_argument('--bbscore-root',help='Pinned BBScore checkout (init only)')
    ap.add_argument('--mua-root',help='Original MUA release root (init only)')
    ap.add_argument('--base-source',help='Existing layer-3 feature source (init only)')
    ap.add_argument('--base-gram',help='Existing validated layer-3 Gram (init only)')
    ap.add_argument('--base-tracked',help='Existing layer-3 tracked output (init only)')
    ap.add_argument('--shards',type=int,default=4)
    ap.add_argument('--shard-index',type=int,default=0)
    ap.add_argument('--max-historical-ratio',type=float)
    ap.add_argument('--min-historical-cosine',type=float,default=0.)
    args = ap.parse_args(argv)
    if args.phase == 'init':
        needed = ('config','bbscore_root','mua_root','base_source',
                  'base_gram','base_tracked')
        for key in needed:
            if getattr(args,key) is None:
                ap.error(f'--{key.replace("_","-")} required for init')
        init(args.root,config=args.config,bbscore_root=args.bbscore_root,
             mua_root=args.mua_root,base_source=args.base_source,
             base_gram=args.base_gram,base_tracked=args.base_tracked,
             shards=args.shards)
    elif args.phase == 'extract':
        extract(args.root,shard_index=args.shard_index)
    elif args.phase == 'diagnose':
        diagnose_shard(args.root,shard_index=args.shard_index)
    elif args.phase == 'prove-shard':
        diagnose_shard(args.root,shard_index=args.shard_index,create_proof=True)
    elif args.phase == 'set-policy':
        if args.max_historical_ratio is None:
            ap.error('--max-historical-ratio is required for set-policy')
        set_policy(args.root,max_ratio=args.max_historical_ratio,
                   min_cosine=args.min_historical_cosine)
    elif args.phase == 'verify-equivalence':
        verify_equivalence(args.root)
    elif args.phase == 'status':
        status(args.root)
    else:
        report(args.root)


if __name__ == '__main__':
    main()
