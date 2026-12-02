"""Full-token ZWM ridge on the frozen 1,173 longitudinally tracked V1 neurons.

Reuses an *already completed* Papale MUA 22,248-image full-spatial Gram.
Each of the 584 observation-mask groups gets its own stimulus-indexed,
recentered sub-Gram, per-neuron RidgeCV eigen-GCV alphas, and held-out test
predictions.  No feature extraction or Gram construction takes place here.

Preparation works before the Gram is ready.  Fit workers can run as separate
PBS array elements, checkpointing each group atomically; ``report`` assembles
the independent results using the existing tracked-neuron test scorer.

This is a documented sparse-tracks adaptation, not the original dense MUA
BBScore implementation.  It never mutates the shared Gram or MUA results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time

import numpy as np


def _atomic_json(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', suffix='.json',
                                     prefix='.' + path.name + '.', dir=path.parent,
                                     delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(values, handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def _atomic_npz(path, **values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix='.npz', prefix='.' + path.name + '.',
                                     dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez_compressed(handle, **values)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for data in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(data)
    return digest.hexdigest()


def _array_digest(values):
    return hashlib.sha256(np.asarray(values, dtype='<i4').tobytes()).hexdigest()


def _group_signature(train_indices, neurons):
    digest = hashlib.sha256()
    digest.update(np.asarray(train_indices, dtype='<i4').tobytes())
    digest.update(b'|')
    digest.update(np.asarray(neurons, dtype='<i4').tobytes())
    return digest.hexdigest()


def _group_layout(stimulus_ids, mask, gram_train_ids):
    """Return groups in stable neuron order, with exactly one row per image.

    The source MUA Gram is indexed by stimulus *identity*, never by the
    tracked table's 44,496 F/N presentation rows.
    """
    ids = np.asarray(stimulus_ids, dtype=str)
    observed = np.asarray(mask, dtype=bool)
    frozen = list(gram_train_ids)
    if (observed.ndim != 2 or observed.shape[0] != len(ids)
            or len(frozen) != len(set(frozen))):
        raise ValueError('Invalid tracked mask or frozen Gram stimulus IDs')
    position = {stimulus: index for index, stimulus in enumerate(frozen)}
    if set(ids) != set(position):
        raise ValueError('Tracked train identities differ from the MUA Gram')
    grouped = {}
    for column in range(observed.shape[1]):
        packed = np.packbits(observed[:, column], bitorder='little').tobytes()
        grouped.setdefault(packed, []).append(column)
    result = []
    for index, columns in enumerate(grouped.values()):
        rows = np.flatnonzero(observed[:, columns[0]])
        try:
            gram_ids = np.fromiter((position[value] for value in ids[rows]),
                                   count=len(rows), dtype=np.int32)
        except KeyError as exc:
            raise ValueError(f'Tracked stimulus absent from frozen Gram: {exc}') from exc
        if len(np.unique(gram_ids)) != len(gram_ids):
            raise ValueError(f'Multiple training presentations per neuron in mask group {index}')
        order = np.argsort(gram_ids)
        gram_ids = gram_ids[order]
        rows = rows[order]
        neurons = np.asarray(columns, dtype=np.int32)
        result.append(dict(index=index, neurons=neurons,
                           train_indices=gram_ids, response_rows=rows,
                           n_images=len(gram_ids),
                           signature=_group_signature(gram_ids, neurons)))
    return result


def _assign_shards(groups, shards):
    """Largest cubic-cost mask groups first, greedy balance across workers."""
    if shards < 1:
        raise ValueError('Shards must be positive')
    work = [0] * shards
    assignments = {}
    for group in sorted(groups, key=lambda group: (-group['n_images'] ** 3,
                                                  group['index'])):
        target = min(range(shards), key=lambda shard: (work[shard], shard))
        assignments[group['index']] = target
        work[target] += group['n_images'] ** 3
    return assignments, work


def _recenter_numpy(gram, cross):
    """Reference sub-Gram centering, also used in standalone sklearn tests.

    The input Gram was centered on ALL 22,248 images.  A masked group needs
    its own mean.  The cross-kernel must use that SAME training-group mean.
    """
    kernel = np.array(gram, dtype=np.float64, copy=True)
    test = np.array(cross, dtype=np.float64, copy=True)
    if (kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1]
            or test.ndim != 2 or test.shape[1] != len(kernel)):
        raise ValueError('Incompatible sub-Gram and test cross-kernel')
    mean = kernel.mean(axis=0)
    grand = float(mean.mean())
    test -= test.mean(axis=1, keepdims=True)
    test -= mean[None, :]
    test += grand
    kernel -= mean[:, None]
    kernel -= mean[None, :]
    kernel += grand
    return kernel, test


def _read_subgram(gram, indices, *, row_block=256):
    """Bound the host-side NumPy indexing temporary to a few MiB per block."""
    ids = np.asarray(indices, dtype=np.intp)
    if ids.ndim != 1 or len(ids) == 0 or np.any(np.diff(ids) <= 0):
        raise ValueError('Sub-Gram indices must be sorted, unique and nonempty')
    result = np.empty((len(ids), len(ids)), dtype=np.float64)
    for start in range(0, len(ids), row_block):
        end = min(start + row_block, len(ids))
        result[start:end] = gram[np.ix_(ids[start:end], ids)]
    return result


def _select_train_gram(canonical, staged_path):
    """Use a node-local copy of the validated Gram without changing provenance.

    The canonical root remains the protocol identity, while the actual large
    indexed reads can come from local PBS scratch.  A few dispersed entries
    reject obvious stale/mismatched scratch files without reading the full
    3.7 GiB NFS file a second time.
    """
    if staged_path is None:
        return canonical
    local = np.load(staged_path, mmap_mode='r', allow_pickle=False)
    if local.shape != canonical.shape or local.dtype != canonical.dtype:
        raise ValueError('Staged Gram shape/dtype differs from frozen source')
    n = len(canonical)
    probes = np.unique(np.asarray([0, n // 2, n - 1], dtype=np.intp))
    if not np.array_equal(local[np.ix_(probes, probes)],
                          canonical[np.ix_(probes, probes)]):
        raise ValueError('Staged Gram differs from frozen source at probes')
    print(f'LOCAL GRAM: {staged_path}; {local.nbytes / 2**30:.2f} GiB',
          flush=True)
    return local


def _source(gram_root, *, require_completed):
    root = Path(gram_root).resolve()
    protocol_file = root / 'protocol.json'
    protocol = json.loads(protocol_file.read_text())
    if (protocol.get('schema') != 'zwm-papale-mua-exact-full-tokens-v1'
            or protocol.get('source_dataset') != 'tvsd_papale_normmua_v1'
            or protocol.get('width') != 1024 * 768):
        raise ValueError('Requires the original unpooled Papale full-token protocol')
    n = len(protocol['train_ids'])
    nt = len(protocol['test_ids'])
    if n != 22248 or nt != 100:
        raise ValueError('Unexpected Papale train/test stimulus count')
    k_train = k_test = None
    if require_completed:
        folder = root / 'exact'
        manifest = json.loads((folder / 'gram_manifest.json').read_text())
        if (manifest.get('protocol_sha256') != _sha256_file(protocol_file)
                or manifest.get('n_train') != n
                or manifest.get('n_test') != nt
                or manifest.get('dtype') != 'float64'
                or manifest.get('width') != protocol['width']):
            raise ValueError('Frozen completed Gram manifest is incompatible')
        k_train = np.load(folder / 'gram_train.npy', mmap_mode='r', allow_pickle=False)
        k_test = np.load(folder / 'gram_test.npy', mmap_mode='r', allow_pickle=False)
        if (k_train.shape != (n, n) or k_test.shape != (nt, n)
                or k_train.dtype != np.float64 or k_test.dtype != np.float64):
            raise ValueError('Incomplete or malformed FP64 shared Gram')
    return root, protocol, k_train, k_test


def _frozen_config(cfg, bundle, source_protocol, groups, *, source_path, shards):
    from .train import _images_index, _neuron_order

    if (bundle.info.get('version') != 'tvsd_tracked_neurons_masked_v3'
            or bundle.widths != {'F': 804, 'N': 369}):
        raise ValueError('Requires the frozen 1,173 tracked F/N V1 neurons')
    current_images = _images_index(bundle.df)
    expected_images = source_protocol['images']
    if set(current_images) != set(expected_images):
        raise ValueError('Tracked and original MUA image sets differ')
    for stimulus, relative in current_images.items():
        normalize = lambda value: str(value).replace('\\', '/').lstrip('./')
        if normalize(relative) != normalize(expected_images[stimulus][0]):
            raise ValueError(f'Different RGB source image for {stimulus}')
    ordered_neurons = _neuron_order(cfg, bundle)
    if len(ordered_neurons) != bundle.full.responses.shape[1]:
        raise ValueError('Frozen neuron identity count mismatch')
    assignments, cubic_work = _assign_shards(groups, shards)
    return dict(schema='zwm-tracked-full-token-gram-adaptation-v1',
                source_gram_root=str(source_path),
                source_protocol_sha256=_sha256_file(source_path / 'protocol.json'),
                source_layer=source_protocol['layer'],
                source_layer_index=source_protocol['layer_index'],
                source_width=source_protocol['width'],
                frozen_dataset_version=bundle.info['version'],
                frozen_dataset_fingerprint=bundle.fingerprint,
                frozen_split_sha256=bundle.info['split_sha256'],
                tracked_neuron_ids=ordered_neurons,
                alpha_grid=list(source_protocol['alpha_grid']),
                n_train_images=len(source_protocol['train_ids']),
                n_test_images=len(source_protocol['test_ids']),
                n_train_presentation_rows=len(bundle.full.rows),
                n_test_presentation_rows=len(bundle.test.rows),
                shards=shards, shard_cubic_work=[int(v) for v in cubic_work],
                groups=[dict(index=g['index'],neurons=g['neurons'].tolist(),
                             n_images=g['n_images'],signature=g['signature'],
                             shard=assignments[g['index']]) for g in groups],
                note=('One stimulus row per neuron, globally centered full-token Gram '
                      'double-centered on each mask group; group-specific per-target '
                      'eigen-GCV LOOCV; frozen 100-image test never enters fitting. '
                      'Tracked reliability and scorer are adapted, not original MUA.'))


def _load_bundle(config):
    from sinz_model.runtime import load_config
    from sinz_model.tvsd_data import TVSDTrainingBundle

    cfg = load_config(config)
    return cfg, TVSDTrainingBundle(cfg)


def _context(config, gram_root, output, *, shards, create, require_gram):
    source_path, source, train_gram, test_gram = _source(
        gram_root, require_completed=require_gram)
    cfg, bundle = _load_bundle(config)
    groups = _group_layout(bundle.full.rows.stimulus_id.to_numpy(),
                           bundle.full.mask, source['train_ids'])
    target = Path(output).resolve()
    target.mkdir(parents=True, exist_ok=True)
    frozen = target / 'tracked_protocol.json'
    if frozen.exists():
        previous = json.loads(frozen.read_text())
        shards = int(previous['shards'])
    elif not create:
        raise FileNotFoundError('Run --phase prepare before submitting GPU workers')
    proposed = _frozen_config(cfg, bundle, source, groups,
                              source_path=source_path, shards=shards)
    if frozen.exists():
        if previous != proposed:
            raise ValueError('Tracked frozen study changed: use a NEW output folder')
    else:
        _atomic_json(frozen, proposed)
    return proposed, groups, bundle, train_gram, test_gram


def _group_path(output, group_number):
    return Path(output) / 'group_progress' / f'{group_number:04d}.npz'


def _restored(path, group, frozen_sha, *, n_test):
    if not Path(path).exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        required = ('protocol_sha256', 'signature', 'neurons', 'train_indices',
                    'alpha', 'dual', 'response_mean', 'test_prediction',
                    'subgram_column_mean', 'subgram_grand_mean')
        if not set(required).issubset(data.files):
            raise ValueError(f'Incomplete tracked group checkpoint: {path}')
        if (str(data['protocol_sha256'].item()) != frozen_sha
                or str(data['signature'].item()) != group['signature']
                or not np.array_equal(data['neurons'], group['neurons'])
                or not np.array_equal(data['train_indices'], group['train_indices'])):
            raise ValueError(f'Stale tracked group checkpoint: {path}')
        p = len(group['neurons'])
        m = group['n_images']
        shapes = dict(alpha=(p,), dual=(m,p), response_mean=(p,),
                      test_prediction=(n_test,p), subgram_column_mean=(m,),
                      subgram_grand_mean=())
        for key, shape in shapes.items():
            if data[key].shape != shape or not np.isfinite(data[key]).all():
                raise ValueError(f'Invalid {key} in tracked checkpoint: {path}')
        return np.array(data['test_prediction'], copy=True)


class _Heartbeat:
    def __init__(self, group_number):
        self.group_number = group_number
        self.stage = 'initializing'
        self.started = time.monotonic()
        self.event = threading.Event()
        self.worker = None

    def __enter__(self):
        def watch():
            while not self.event.wait(60):
                print(f'GROUP HEARTBEAT {self.group_number}: stage={self.stage}; '
                      f'elapsed={time.monotonic()-self.started:.0f}s',flush=True)
        self.worker = threading.Thread(target=watch,daemon=True)
        self.worker.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.event.set()
        self.worker.join(timeout=1)


def _fit_group(group, bundle, train_kernel, cross_kernel, *, alphas,
               device, frozen_sha):
    import torch
    from .benchmark_spatial_exact import _loocv_select_gpu

    indices = group['train_indices']
    columns = group['neurons']
    m = group['n_images']
    if m < 3:
        raise ValueError(f'Not enough observed images in group {group["index"]}')
    with _Heartbeat(group['index']) as heartbeat:
        heartbeat.stage = 'read sub-Gram from shared FP64 mmap'
        host = _read_subgram(train_kernel, indices)
        cross = np.asarray(cross_kernel[:, indices], dtype=np.float64)
        targets = bundle.full.responses[np.ix_(group['response_rows'],columns)]
        if not (np.isfinite(host).all() and np.isfinite(cross).all()
                and np.isfinite(targets).all()):
            raise FloatingPointError('Nonfinite observed sub-Gram or response')
        heartbeat.stage = 'upload / center sub-Gram and cross-Gram'
        kernel = torch.from_numpy(host).to(device=device)
        del host
        test = torch.from_numpy(cross).to(device=device)
        del cross
        # K came from an all-images centered feature matrix.  Re-center on
        # this group's observed stimulus set: Kc = K - r - c + grand.
        colmean = kernel.mean(dim=0)
        grandmean = colmean.mean()
        test.sub_(test.mean(dim=1,keepdim=True))
        test.sub_(colmean[None,:]).add_(grandmean)
        kernel.sub_(colmean[None,:]).sub_(colmean[:,None]).add_(grandmean)
        heartbeat.stage = 'CUDA FP64 eigh'
        eigenvalues, eigenvectors = torch.linalg.eigh(kernel)
        del kernel
        highest = float(eigenvalues[-1].item())
        lowest = float(eigenvalues[0].item())
        if lowest < -max(1e-5,1e-8*highest):
            raise FloatingPointError(f'Significant negative Gram eigenvalue: {lowest}')
        eigenvalues.clamp_(min=0)
        heartbeat.stage = 'per-target eigen-GCV alpha search'
        observed = torch.from_numpy(np.asarray(targets,dtype=np.float64)).to(device)
        chosen, uy, _ = _loocv_select_gpu(eigenvalues, eigenvectors,
                                           observed, alphas)
        heartbeat.stage = 'dual readout / held-out test predictions'
        dual = eigenvectors @ (uy / (eigenvalues[:,None] + chosen[None,:]))
        mean = observed.mean(dim=0)
        predictions = test @ dual + mean
        torch.cuda.synchronize(device)
        values = dict(protocol_sha256=np.asarray(frozen_sha),
                      signature=np.asarray(group['signature']),
                      neurons=columns, train_indices=indices,
                      alpha=chosen.cpu().numpy(),dual=dual.cpu().numpy(),
                      response_mean=mean.cpu().numpy(),
                      test_prediction=predictions.cpu().numpy(),
                      subgram_column_mean=colmean.cpu().numpy(),
                      subgram_grand_mean=grandmean.cpu().numpy())
        if not all(np.isfinite(values[key]).all()
                   for key in ('alpha','dual','response_mean','test_prediction',
                               'subgram_column_mean','subgram_grand_mean')):
            raise FloatingPointError('Nonfinite tracked dual or test prediction')
        return values


def _worker(config, gram_root, output, *, shard_index, max_groups,
            local_train_gram=None):
    import torch

    protocol, groups, bundle, train, test = _context(
        config,gram_root,output,shards=1,create=False,require_gram=True)
    train = _select_train_gram(train,local_train_gram)
    shards = protocol['shards']
    if not 0 <= shard_index < shards:
        raise ValueError(f'Array index must be in [0,{shards})')
    if not torch.cuda.is_available():
        raise RuntimeError('Tracked sub-Gram eigen-GCV requires CUDA')
    dev = torch.device('cuda:0')
    print(f'TRACKED FIT: device={torch.cuda.get_device_name(dev)} '
          f'VRAM={torch.cuda.get_device_properties(dev).total_memory/2**30:.1f}GiB '
          f'shard={shard_index}/{shards}, groups={len(groups)}',flush=True)
    frozen_sha = _sha256_file(Path(output)/'tracked_protocol.json')
    selected = [group for group,record in zip(groups,protocol['groups'])
                if record['shard'] == shard_index]
    # Expensive groups first: finish meaningful work before a 48h walltime.
    selected.sort(key=lambda group:(-group['n_images'],group['index']))
    completed_work = remaining_work = total_seconds = measured_work = 0
    for group in selected:
        path = _group_path(output,group['index'])
        cost = group['n_images']**3
        if _restored(path,group,frozen_sha,n_test=len(test)) is not None:
            completed_work += cost
        else:
            remaining_work += cost
    print(f'SHARD CHECKPOINTS: existing cubic work={completed_work}, '
          f'remaining cubic work={remaining_work}',flush=True)
    processed = 0
    alpha_grid = tuple(float(alpha) for alpha in protocol['alpha_grid'])
    for group in selected:
        path = _group_path(output,group['index'])
        if path.exists():
            continue
        tick = time.monotonic()
        torch.cuda.reset_peak_memory_stats(dev)
        print(f'GROUP BEGIN {group["index"]:04d} '
              f'images={group["n_images"]} neurons={len(group["neurons"])} '
              f'gpu_free={torch.cuda.mem_get_info(dev)[0]/2**30:.1f}GiB',flush=True)
        values = _fit_group(group,bundle,train,test,alphas=alpha_grid,
                            device=dev,frozen_sha=frozen_sha)
        _atomic_npz(path,**values)
        elapsed = time.monotonic() - tick
        total_seconds += elapsed
        cost = group['n_images']**3
        completed_work += cost
        remaining_work -= cost
        # Existing cached work has unknown timing; estimate from this job only.
        measured_work += cost
        processed += 1
        print(f'GROUP DONE {group["index"]:04d} seconds={elapsed:.1f} '
              f'peak_cuda={torch.cuda.max_memory_allocated(dev)/2**30:.2f}GiB',flush=True)
        print(f'SHARD ESTIMATED REMAINING {shard_index}: '
              f'{remaining_work * total_seconds / measured_work / 3600:.2f}h '
              '(cubic work-weighted, after completed group; approximation)',
              flush=True)
        if max_groups and processed >= max_groups:
            print('PILOT ONLY: resume this shard to finish remaining groups',flush=True)
            break
        torch.cuda.empty_cache()
    else:
        print(f'SHARD COMPLETE {shard_index}/{shards}',flush=True)


def _report(config, gram_root, output):
    from .benchmark_stats import (bbscore_floor_corrected_scores,
                                  finite_summary,score_repeated_stimuli)
    from .benchmark_v1 import _save_test_predictions

    protocol, groups, bundle, _, _ = _context(
        config,gram_root,output,shards=1,create=False,require_gram=True)
    width = len(protocol['tracked_neuron_ids'])
    frozen_sha = _sha256_file(Path(output)/'tracked_protocol.json')
    source = json.loads((Path(gram_root)/'protocol.json').read_text())
    unique_prediction = np.full((len(source['test_ids']),width),np.nan,dtype=np.float64)
    missing = []
    all_alpha = np.full(width,np.nan,dtype=np.float64)
    for group in groups:
        path = _group_path(output,group['index'])
        if not path.exists():
            missing.append(group['index'])
            continue
        predictions = _restored(path,group,frozen_sha,
                                n_test=len(source['test_ids']))
        unique_prediction[:,group['neurons']] = predictions
        with np.load(path,allow_pickle=False) as data:
            all_alpha[group['neurons']] = data['alpha']
    if missing:
        raise RuntimeError(f'{len(missing)}/{len(groups)} tracked mask groups '
                           f'not fitted; first missing: {missing[:20]}')
    if not np.isfinite(unique_prediction).all():
        raise FloatingPointError('Incomplete per-neuron test predictions')
    test_order = {stimulus:i for i,stimulus in enumerate(source['test_ids'])}
    presentation_order = np.fromiter(
        (test_order[stimulus] for stimulus in bundle.test.rows.stimulus_id),
        count=len(bundle.test.rows),dtype=np.int32)
    predictions = unique_prediction[presentation_order]
    scores = score_repeated_stimuli(predictions,bundle.test.responses,
                                    bundle.test.mask,bundle.test.image_ids,
                                    splits=50,seed=42)
    floor = bbscore_floor_corrected_scores(
        scores['bbscore_pearson'],scores['split_half_reliability'])
    path = Path(output)
    # Save the lossless evaluation handoff before the summary completion marker.
    _save_test_predictions(path/'predictions.npz',source['layer'],bundle.test,
                           predictions,np.asarray(protocol['tracked_neuron_ids']))
    _atomic_npz(path/'scores.npz',alpha_per_neuron=all_alpha,
                bbscore_floor_corrected=floor,**scores)
    result = dict(schema=protocol['schema'],
                  gram_source=str(Path(gram_root).resolve()),
                  gram_protocol_sha256=protocol['source_protocol_sha256'],
                  tracked_dataset_fingerprint=protocol['frozen_dataset_fingerprint'],
                  layer=source['layer'],n_neurons=width,
                  n_mask_groups=len(groups),n_train_images=len(source['train_ids']),
                  n_test_images=len(source['test_ids']),
                  n_train_presentations=len(bundle.full.rows),
                  n_test_presentations=len(bundle.test.rows),
                  raw_pearson=finite_summary(scores['raw_pearson']),
                  noise_corrected=finite_summary(scores['noise_corrected_pearson']),
                  bbscore_floor=finite_summary(floor),
                  alpha_counts={str(a):int(np.count_nonzero(all_alpha==a))
                                for a in protocol['alpha_grid']},
                  n_nonpositive_ceiling=int(np.count_nonzero(
                      np.isfinite(scores['split_half_reliability']) &
                      (scores['split_half_reliability']<=1e-6))),
                  caveat=('Masked tracked-neuron split-half is adapted, not the '
                          'dense original MUA ceiling; cross-cohort score '
                          'magnitudes are not directly comparable. '
                          'Layer index is frozen per Gram; peak-layer selection is descriptive.'))
    _atomic_json(path/'summary.json',result)
    print(json.dumps(result,indent=2),flush=True)


def _status(output):
    frozen = Path(output)/'tracked_protocol.json'
    protocol = json.loads(frozen.read_text())
    count = int(protocol['shards'])
    shards = [dict(shard=index,groups_total=0,groups_complete=0,
                   cubic_work_total=0,cubic_work_complete=0)
              for index in range(count)]
    for group in protocol['groups']:
        summary = shards[group['shard']]
        cost = group['n_images']**3
        summary['groups_total'] += 1
        summary['cubic_work_total'] += cost
        if _group_path(output,group['index']).exists():
            summary['groups_complete'] += 1
            summary['cubic_work_complete'] += cost
    result = dict(output=str(Path(output).resolve()),
                  groups_total=len(protocol['groups']),
                  groups_complete=sum(s['groups_complete'] for s in shards),
                  cubic_work_fraction=(sum(s['cubic_work_complete'] for s in shards) /
                                       max(1,sum(s['cubic_work_total'] for s in shards))),
                  shards=shards,report_ready=(Path(output)/'summary.json').is_file())
    print(json.dumps(result,indent=2),flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',required=True,
                        choices=('prepare','fit','report','status'))
    parser.add_argument('--config',help='Frozen tracked ZWM config')
    parser.add_argument('--gram-root',help='Directory containing complete MUA Gram')
    parser.add_argument('--output',required=True)
    parser.add_argument('--shards',type=int,default=8,
                        help='Frozen number of GPU workers, fixed at prepare')
    parser.add_argument('--shard-index',type=int,default=0)
    parser.add_argument('--max-groups',type=int,default=0,
                        help='Optional bounded worker smoke test')
    parser.add_argument('--local-train-gram',
                        help='Optional node-local .npy copy for random sub-Gram reads')
    args = parser.parse_args(argv)
    if args.max_groups < 0:
        parser.error('--max-groups must be nonnegative')
    if args.phase == 'status':
        _status(args.output)
        return
    if not args.config or not args.gram_root:
        parser.error('--config and --gram-root are required for this phase')
    if args.phase == 'prepare':
        protocol,groups,_,_,_ = _context(
            args.config,args.gram_root,args.output,shards=args.shards,
            create=True,require_gram=False)
        sizes = np.asarray([group['n_images'] for group in groups])
        print(f'Frozen tracked groups={len(groups)} '
              f'neurons={len(protocol["tracked_neuron_ids"])} '
              f'min/median/P90/max={np.percentile(sizes,[0,50,90,100])} '
              f'shards={protocol["shards"]}',flush=True)
        print('Cubic costs per shard / full MUA eigh:',[
            round(cost/22248**3,2)
            for cost in protocol['shard_cubic_work']],flush=True)
    elif args.phase == 'fit':
        _worker(args.config,args.gram_root,args.output,
                shard_index=args.shard_index,max_groups=args.max_groups,
                local_train_gram=args.local_train_gram)
    else:
        _report(args.config,args.gram_root,args.output)


if __name__ == '__main__':
    main()
