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


def _equivalence_proof(root, frozen, *, shard_index):
    """Verify a persisted exact bank-vs-single-hook result for shard's first chunk."""
    reference = json.loads((Path(frozen['base_source'])/'protocol.json').read_text())
    entries = list(_chunk_spec(reference))
    if shard_index >= len(entries):
        raise ValueError('More shards than feature chunks')
    start, ids = entries[shard_index]
    path = Path(root)/'bank_layer3_equivalence'/f'shard_{shard_index}.json'
    expected = dict(schema='zwm-bank-single-hook-bitwise-v1',
                    layer_index=BASE_LAYER, layer=LAYERS[BASE_LAYER],
                    shard_index=shard_index, chunk_start=start,
                    n_images=len(ids),
                    source_protocol_sha256=frozen['base_protocol_sha256'],
                    source_chunk_sha256=sha256_file(str(
                        Path(frozen['base_source'])/'spatial_chunks'/f'{start:07d}.npz')))
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError(f'Stale or invalid layer-3 equivalence proof: {path}')
        return True, path, expected
    return False, path, expected


def verify_equivalence(root):
    """Mandatory for Gram construction and later novel-image inference."""
    frozen = _frozen(root)
    for shard in range(frozen['extract_shards']):
        exists, path, _ = _equivalence_proof(root, frozen, shard_index=shard)
        if not exists:
            raise FileNotFoundError(f'Layer-3 bank/single-hook equivalence missing: {path}')
    print(f'Layer-3 BANK equivalence verified for {frozen["extract_shards"]} shards',
          flush=True)


def extract(root, *, shard_index):
    """Capture 11 missing layers in one ZWM forward per stimulus.

    Also audit the FIRST chunk assigned to EACH shard against the immutable
    original ZWMFeatures layer-3 chunk, bit-for-bit. The 12-layer bank uses
    the very same upstream preprocessing/single_image_forward as training.
    """
    from .backbones import ZWMLayerBank

    root = Path(root).resolve()
    frozen = _frozen(root)
    shards = frozen['extract_shards']
    if not 0 <= shard_index < shards:
        raise ValueError(f'Extraction shard must be in [0,{shards})')
    reference = json.loads((Path(frozen['base_source']) / 'protocol.json').read_text())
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
    bank_indices = tuple(range(len(LAYERS)))
    try:
        for chunk_number, (start, ids) in enumerate(_chunk_spec(reference)):
            if chunk_number % shards != shard_index:
                continue
            first_chunk = (chunk_number == shard_index)
            needs_audit = False
            if first_chunk:
                proved, proof_path, expected_proof = _equivalence_proof(
                    root, frozen, shard_index=shard_index)
                needs_audit = not proved
            missing = []
            for layer in SWEEP_LAYERS:
                dest = sources[layer] / 'spatial_chunks' / f'{start:07d}.npz'
                if dest.exists():
                    _read_chunk(dest, ids, reference['width'])
                else:
                    missing.append(layer)
            if not missing and not needs_audit:
                continue
            if model is None:
                # Include original layer 3 in the same forward, never refit it.
                model = ZWMLayerBank(
                    bc['model_ref'], repo_root=bc['repo_root'],
                    layers=[LAYERS[i] for i in bank_indices], pooling='flatten')
            arrays = {layer: np.empty((len(ids), reference['width']),
                                      dtype=np.float32) for layer in missing}
            audited = (np.empty((len(ids), reference['width']),
                                dtype=np.float32) if needs_audit else None)
            for row, stim in enumerate(ids):
                path = _safe_image(image_root, reference['images'][stim][0])
                with Image.open(path) as image:
                    values = model.extract(image.convert('RGB'))
                if len(values) != len(bank_indices):
                    raise ValueError('Layer bank returned an incorrect layer count')
                for layer, value in zip(bank_indices, values):
                    if layer not in arrays and not (needs_audit and layer == BASE_LAYER):
                        continue
                    arr = np.asarray(value, dtype=np.float32)
                    if arr.shape != (1, reference['width']) or not np.isfinite(arr).all():
                        raise ValueError(f'Invalid spatial activation: layer {layer}, stimulus {stim}')
                    if layer == BASE_LAYER:
                        audited[row] = arr[0]
                    else:
                        arrays[layer][row] = arr[0]
            if needs_audit:
                original_chunk = Path(frozen['base_source'])/'spatial_chunks'/f'{start:07d}.npz'
                original = _read_chunk(original_chunk, ids, reference['width'])
                if not np.array_equal(audited, original):
                    difference = np.max(np.abs(audited.astype(np.float64) - original))
                    raise ValueError(f'Layer-3 ZWMLayerBank/ZWMFeatures MISMATCH on '
                                     f'shard {shard_index}, chunk {start}: max_abs={difference}; '
                                     'ABORT extraction; do not compare mixed feature pipelines')
                _atomic_json(proof_path, expected_proof)
                print(f'BITWISE LAYER-3 EQUIVALENCE PASS shard={shard_index} '
                      f'chunk={start} rows={len(ids)}', flush=True)
            for layer in missing:
                dest = sources[layer] / 'spatial_chunks' / f'{start:07d}.npz'
                _atomic_npz(dest, stimulus_ids=np.asarray(ids),
                            features=arrays[layer])
            print(f'EXTRACT shard={shard_index}/{shards}, '
                  f'images={start+len(ids)}/{len(reference["train_ids"])+len(reference["test_ids"])} '
                  f'wrote_layers={missing}', flush=True)
    finally:
        if model is not None:
            model.close()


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
                    choices=('init','extract','verify-equivalence','status','report'))
    ap.add_argument('--root',required=True,help='Sweep root within Singularity')
    ap.add_argument('--config',help='Frozen original MUA config (init only)')
    ap.add_argument('--bbscore-root',help='Pinned BBScore checkout (init only)')
    ap.add_argument('--mua-root',help='Original MUA release root (init only)')
    ap.add_argument('--base-source',help='Existing layer-3 feature source (init only)')
    ap.add_argument('--base-gram',help='Existing validated layer-3 Gram (init only)')
    ap.add_argument('--base-tracked',help='Existing layer-3 tracked output (init only)')
    ap.add_argument('--shards',type=int,default=4)
    ap.add_argument('--shard-index',type=int,default=0)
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
    elif args.phase == 'verify-equivalence':
        verify_equivalence(args.root)
    elif args.phase == 'status':
        status(args.root)
    else:
        report(args.root)


if __name__ == '__main__':
    main()
