"""Checkpointed, FP64 full-token Gram for GPUs that cannot hold all features.

Reads the frozen spatial chunks from an existing exact MUA extraction.  Output
has the same protocol and Gram schema as benchmark_spatial_exact, but lives in
a separate directory so a concurrently running H100 job is never overwritten.

This changes only the Gram construction.  RidgeCV still requires a separate
full-size FP64 eigensolver; successful Gram construction does not imply that
the fit will fit in the same GPU's memory.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from sinz_model.runtime import sha256_file
from .benchmark_spatial_exact import _all_chunks, _read_chunk, _atomic_npy
from .benchmark_v1 import _atomic_json


def _batches(protocol, source, first, last, batch_rows):
    """Ordered presentation rows, validated against the frozen chunk manifest."""
    if not 0 <= first <= last <= len(protocol['train_ids']) + len(protocol['test_ids']):
        raise ValueError('Invalid feature row interval')
    width = int(protocol['width'])
    if isinstance(source, np.ndarray):
        if source.shape != (len(protocol['train_ids'])+len(protocol['test_ids']),width):
            raise ValueError('Local scratch features have the wrong shape')
        if source.dtype != np.float32:
            raise ValueError('Local scratch features must preserve float32')
        for start in range(first,last,batch_rows):
            yield start, source[start:min(start+batch_rows,last)]
        return
    buffer = np.empty((batch_rows, width), dtype=np.float32)
    filled = 0
    begin = first
    for start, expected, path in _all_chunks(protocol, source):
        stop = start + len(expected)
        if stop <= first:
            continue
        if start >= last:
            break
        chunk = _read_chunk(path, expected, width)
        cursor = max(start, first)
        end = min(stop, last)
        while cursor < end:
            take = min(batch_rows - filled, end - cursor)
            buffer[filled:filled + take] = chunk[
                cursor - start:cursor - start + take]
            filled += take
            cursor += take
            if filled == batch_rows:
                yield begin, buffer
                begin += filled
                filled = 0
    if filled:
        yield begin, buffer[:filled]


def _stage_features(protocol, source, stage_path, parts, batch_rows, device):
    """Decompress once to local scratch; calculate train-only FP64 mean then."""
    import torch
    from numpy.lib.format import open_memmap

    path = Path(stage_path)
    if path.suffix != '.npy' or not path.is_absolute():
        raise ValueError('--stage-path must be an absolute .npy scratch path')
    path.parent.mkdir(parents=True,exist_ok=True)
    marker = path.with_suffix('.json')
    digest = sha256_file(str(Path(source)/'protocol.json'))
    ntrain = len(protocol['train_ids'])
    shape = (ntrain+len(protocol['test_ids']),protocol['width'])
    expected = dict(source_protocol_sha256=digest,shape=list(shape),
                    dtype='float32')
    if path.exists() or marker.exists():
        if not path.exists() or not marker.exists() or json.loads(marker.read_text()) != expected:
            raise ValueError('Scratch cache exists without matching completion metadata')
        features = np.load(path,mmap_mode='r',allow_pickle=False)
        if features.shape != shape or features.dtype != np.float32:
            raise ValueError('Scratch feature cache is invalid')
        print('Reusing validated scratch float32 feature matrix',flush=True)
        return features

    expected_bytes = shape[0]*shape[1]*4
    free = shutil.disk_usage(path.parent).free
    if free < expected_bytes + 2**30:
        raise OSError(f'Scratch needs {(expected_bytes+2**30)/2**30:.1f} GiB '
                      f'but only {free/2**30:.1f} GiB is free')
    print(f'Staging {expected_bytes/2**30:.1f} GiB decompressed features '
          'on local scratch while calculating train mean',flush=True)
    partial = path.with_name(path.name+'.partial')
    features = open_memmap(partial,mode='w+',dtype=np.float32,shape=shape)
    mean_path = parts/'train_mean.npy'
    accumulate = not mean_path.exists()
    running = (torch.zeros(protocol['width'],dtype=torch.float64,device=device)
               if accumulate else None)
    seen = 0
    started = time.monotonic()
    for index,batch in _batches(protocol,source,0,shape[0],batch_rows):
        features[index:index+len(batch)] = batch
        if accumulate and index < ntrain:
            train = batch[:min(len(batch),ntrain-index)]
            x = torch.from_numpy(train).to(device=device,dtype=torch.float64)
            running.add_(x.sum(dim=0))
        seen += len(batch)
    if seen != shape[0]:
        raise ValueError('Incomplete frozen chunks during scratch staging')
    features.flush()
    del features
    os.replace(partial,path)
    if accumulate:
        running.div_(ntrain)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        values = running.cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError('Nonfinite training feature mean')
        _atomic_npy(mean_path,values)
    _atomic_json(marker,expected)
    print(f'Finished scratch staging in {time.monotonic()-started:.1f}s',
          flush=True)
    return np.load(path,mmap_mode='r',allow_pickle=False)


def _panel(protocol, source, first, last, batch_rows, device):
    """Store one uncentered float32 row panel on the target device."""
    import torch

    result = torch.empty((last - first, protocol['width']),
                         dtype=torch.float32, device=device)
    seen = 0
    for index, chunk in _batches(protocol, source, first, last, batch_rows):
        offset = index - first
        result[offset:offset + len(chunk)] = torch.from_numpy(chunk).to(device)
        seen += len(chunk)
    if seen != last - first:
        raise ValueError('Incomplete frozen spatial feature panel')
    return result


def _train_mean(protocol, source, folder, batch_rows, device):
    """Global train-only feature mean, accumulated in double precision."""
    import torch

    path = folder / 'train_mean.npy'
    if path.exists():
        saved = np.load(path, allow_pickle=False)
        if (saved.shape != (protocol['width'],)
                or saved.dtype != np.float64 or not np.isfinite(saved).all()):
            raise ValueError('Invalid checkpointed feature mean')
        return torch.from_numpy(saved).to(device)
    mean = torch.zeros(protocol['width'], dtype=torch.float64, device=device)
    n = len(protocol['train_ids'])
    seen = 0
    started = time.monotonic()
    for _, batch in _batches(protocol, source, 0, n, batch_rows):
        x = torch.from_numpy(batch).to(device=device, dtype=torch.float64)
        mean.add_(x.sum(dim=0))
        seen += len(batch)
    if seen != n:
        raise ValueError('Missing training feature rows while computing mean')
    mean.div_(n)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    values = mean.cpu().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError('Nonfinite feature mean')
    _atomic_npy(path, values)
    print(f'Train-only FP64 mean: {seen} images, '
          f'{time.monotonic()-started:.1f}s', flush=True)
    return mean


def _kernel_panel(protocol, source, mean, *, first, last, target_first,
                  target_last, batch_rows, feature_tile, device):
    """Compute (X_panel - mean) @ (X_target - mean).T in float64."""
    import torch

    panel = _panel(protocol, source, first, last, batch_rows, device)
    n_panel = last - first
    result = torch.zeros((n_panel, target_last-target_first),
                         dtype=torch.float64, device=device)
    n_target = 0
    for index, batch in _batches(protocol, source, target_first,
                                 target_last, batch_rows):
        target = torch.from_numpy(batch).to(device=device, dtype=torch.float32)
        dest = result[:, index-target_first:index-target_first+len(batch)]
        for col in range(0, protocol['width'], feature_tile):
            right = min(col+feature_tile, protocol['width'])
            center = mean[col:right]
            a = panel[:,col:right].double() - center
            b = target[:,col:right].double() - center
            dest.addmm_(a, b.T)
        n_target += len(batch)
        del target
    if n_target != target_last-target_first:
        raise ValueError('Incomplete target feature rows')
    if not bool(torch.isfinite(result).all()):
        raise FloatingPointError('Nonfinite streamed kernel panel')
    values = result.cpu().numpy()
    del panel, result
    return values


def _valid_part(path, shape):
    if not path.exists():
        return False
    saved = np.load(path, mmap_mode='r', allow_pickle=False)
    if saved.shape != shape or saved.dtype != np.float64:
        raise ValueError(f'Corrupt checkpointed kernel panel: {path}')
    if not np.isfinite(saved).all():
        raise ValueError(f'Nonfinite checkpointed kernel panel: {path}')
    return True


def _memory_check(protocol, panel_rows, batch_rows, feature_tile, device):
    import torch

    if device.type != 'cuda':
        return
    free, total = torch.cuda.mem_get_info(device)
    n = len(protocol['train_ids'])
    width = protocol['width']
    estimated = (panel_rows*width*4 + batch_rows*width*4
                 + panel_rows*n*8
                 + (panel_rows+batch_rows)*min(feature_tile,width)*8
                 + 4*(2**30))
    if estimated > free:
        raise MemoryError(f'Streamed Gram estimated peak {estimated/2**30:.1f} '
                          f'GiB but only {free/2**30:.1f} GiB GPU memory free; '
                          'decrease --panel-rows or --batch-rows')
    print(f'GPU: {torch.cuda.get_device_name(device)}; '
          f'free={free/2**30:.1f} GiB, total={total/2**30:.1f} GiB, '
          f'estimated={estimated/2**30:.1f} GiB', flush=True)


def _assemble(folder, protocol, panel_rows):
    """Finalize exact-format Grams atomically from independent panel files."""
    from numpy.lib.format import open_memmap

    n = len(protocol['train_ids'])
    nt = len(protocol['test_ids'])
    parts = folder/'parts'
    tmp = folder/'gram_train.partial.npy'
    matrix = open_memmap(tmp, mode='w+', dtype=np.float64, shape=(n,n))
    for first in range(0,n,panel_rows):
        last = min(first+panel_rows,n)
        part = np.load(parts/f'train_{first:06d}_{last:06d}.npy',
                       mmap_mode='r',allow_pickle=False)
        if part.shape != (last-first,n-first):
            raise ValueError('Incomplete streamed training kernel checkpoint')
        matrix[first:last,first:] = part
        matrix[first:,first:last] = part.T
        # A floating-point GEMM need not be bitwise symmetric.  Force the
        # within-panel square to the same symmetric kernel used by eigh.
        width = last-first
        square = np.asarray(part[:,:width])
        matrix[first:last,first:last] = (square+square.T)*0.5
    matrix.flush()
    del matrix
    os.replace(tmp,folder/'gram_train.npy')
    cross = np.load(parts/'test.npy',mmap_mode='r',allow_pickle=False)
    if cross.shape != (nt,n):
        raise ValueError('Incomplete streamed test kernel checkpoint')
    _atomic_npy(folder/'gram_test.npy',cross)


def _selected_rows(protocol, source, indices):
    """Gather arbitrary rows without decompressing unrelated spatial chunks."""
    indices = np.asarray(indices,dtype=np.int64)
    if np.any(np.diff(indices) <= 0):
        raise ValueError('Selected indices must be sorted and unique')
    result = np.empty((len(indices),protocol['width']),dtype=np.float32)
    seen = 0
    for start,expected,path in _all_chunks(protocol,source):
        take = np.flatnonzero((indices >= start)&(indices < start+len(expected)))
        if not len(take):
            continue
        chunk = _read_chunk(path,expected,protocol['width'])
        result[take] = chunk[indices[take]-start]
        seen += len(take)
    if seen != len(indices):
        raise ValueError('Incomplete random feature sample')
    return result


def validate(protocol, source, output, *, sample_rows=300):
    """Check exact FP64 sample, symmetry, centering, and optional H100 Gram."""
    source = Path(source)
    folder = Path(output)/'exact'
    manifest = json.loads((folder/'gram_manifest.json').read_text())
    if manifest['protocol_sha256'] != sha256_file(str(Path(output)/'protocol.json')):
        raise ValueError('Gram and protocol do not match')
    train = np.load(folder/'gram_train.npy',mmap_mode='r',allow_pickle=False)
    test = np.load(folder/'gram_test.npy',mmap_mode='r',allow_pickle=False)
    mean = np.load(folder/'parts/train_mean.npy',allow_pickle=False)
    n = len(protocol['train_ids'])
    nt = len(protocol['test_ids'])
    if (train.shape != (n,n) or test.shape != (nt,n)
            or train.dtype != np.float64 or test.dtype != np.float64):
        raise ValueError('Invalid streamed Gram shape/dtype')
    if mean.shape != (protocol['width'],) or mean.dtype != np.float64:
        raise ValueError('Invalid stored training feature mean')
    if not 1 <= sample_rows <= n:
        raise ValueError('Invalid requested sample size')
    rng = np.random.default_rng(42)
    indices = np.sort(rng.choice(n,size=sample_rows,replace=False))
    x = _selected_rows(protocol,source,indices).astype(np.float64)
    x -= mean
    direct = x@x.T
    saved = np.asarray(train[np.ix_(indices,indices)])
    scale = max(float(np.max(np.abs(direct))),1.)
    direct_error = float(np.max(np.abs(saved-direct)))/scale
    symmetry_error = float(np.max(np.abs(saved-saved.T)))/scale
    sampled_rows = np.asarray(train[indices,:])
    relative_row_sums = np.abs(sampled_rows.sum(axis=1)) / np.maximum(
        np.abs(sampled_rows).sum(axis=1),1.)
    row_sum_error = float(relative_row_sums.max())

    test_indices = np.arange(min(nt,5),dtype=np.int64) + n
    x_test = _selected_rows(protocol,source,test_indices).astype(np.float64)
    x_test -= mean
    direct_test = x_test@x.T
    saved_test = np.asarray(test[np.ix_(test_indices-n,indices)])
    test_scale = max(float(np.max(np.abs(direct_test))),1.)
    test_error = float(np.max(np.abs(saved_test-direct_test)))/test_scale
    result = dict(sample_rows=sample_rows,
                  direct_relative_max=direct_error,
                  test_relative_max=test_error,
                  symmetry_relative_max=symmetry_error,
                  row_sum_relative_max=row_sum_error)
    for key in ('direct_relative_max','test_relative_max',
                'symmetry_relative_max','row_sum_relative_max'):
        if not np.isfinite(result[key]) or result[key] > 1e-10:
            raise AssertionError(f'Exact streamed Gram validation failed: {result}')

    original = source/'exact/gram_manifest.json'
    if original.exists():
        h100 = json.loads(original.read_text())
        if h100.get('protocol_sha256') != manifest['protocol_sha256']:
            raise ValueError('H100 Gram source has a different protocol')
        for key in ('train','test'):
            baseline = np.load(source/'exact'/f'gram_{key}.npy',mmap_mode='r')
            candidate = train if key == 'train' else test
            if candidate.shape != baseline.shape:
                raise ValueError('H100 and streamed Gram shapes differ')
            maximum = magnitude = 0.
            for first in range(0,len(candidate),256):
                a = np.asarray(candidate[first:first+256])
                b = np.asarray(baseline[first:first+256])
                maximum = max(maximum,float(np.max(np.abs(a-b))))
                magnitude = max(magnitude,float(np.max(np.abs(b))))
            result[f'h100_{key}_relative_max'] = maximum/max(magnitude,1.)
            if result[f'h100_{key}_relative_max'] > 1e-10:
                raise AssertionError(f'H100 comparison failed: {result}')
    _atomic_json(folder/'validation.json',result)
    print(json.dumps(result,indent=2,sort_keys=True),flush=True)
    return result


def compute(protocol, source, output, *, panel_rows, batch_rows,
            feature_tile, device, max_panels=0, stage_path=None):
    """Run/resume a streamed full-precision Gram with separate output root."""
    source = Path(source).resolve()
    output = Path(output).resolve()
    if source == output:
        raise ValueError('Streamed output must differ from the H100 source')
    if panel_rows < 1 or batch_rows < 1 or feature_tile < 1 or max_panels < 0:
        raise ValueError('Block sizes must be positive')
    if int(protocol['width']) < 1 or not protocol['train_ids']:
        raise ValueError('Invalid exact spatial extraction protocol')
    folder = output/'exact'
    parts = folder/'parts'
    parts.mkdir(parents=True,exist_ok=True)
    original = source/'protocol.json'
    target = output/'protocol.json'
    if target.exists():
        if sha256_file(str(target)) != sha256_file(str(original)):
            raise ValueError('Output belongs to a different frozen protocol')
    else:
        shutil.copyfile(original,target)
    fingerprint = sha256_file(str(target))
    requested = dict(protocol_sha256=fingerprint,
                     source=str(source), panel_rows=panel_rows,
                     batch_rows=batch_rows, feature_tile=feature_tile)
    settings = parts/'settings.json'
    if settings.exists():
        if json.loads(settings.read_text()) != requested:
            if (list(parts.glob('train_*.npy'))
                    or (parts/'test.npy').exists()):
                raise ValueError('Cannot resume with different streaming settings')
            # A preflight memory failure may leave only the source-independent
            # mean.  Allow smaller panels without discarding that work.
            _atomic_json(settings,requested)
    else:
        _atomic_json(settings,requested)
    done = folder/'gram_manifest.json'
    if done.exists():
        finished = json.loads(done.read_text())
        if finished.get('protocol_sha256') != fingerprint:
            raise ValueError('Completed Gram has another protocol')
        for key, shape in (('train',(len(protocol['train_ids']),)*2),
                           ('test',(len(protocol['test_ids']),len(protocol['train_ids'])))):
            matrix = np.load(folder/f'gram_{key}.npy',mmap_mode='r')
            if matrix.shape != shape or matrix.dtype != np.float64:
                raise ValueError('Completed Gram is damaged')
        print('Restored completed streamed FP64 Gram',flush=True)
        return

    import torch
    dev = torch.device(device)
    _memory_check(protocol,panel_rows,batch_rows,feature_tile,dev)
    torch.backends.cuda.matmul.allow_tf32 = False
    active_source = (_stage_features(protocol,source,stage_path,parts,
                                    batch_rows,dev)
                     if stage_path else source)
    mean = _train_mean(protocol,active_source,parts,batch_rows,dev)
    n = len(protocol['train_ids'])
    nt = len(protocol['test_ids'])
    started = time.monotonic()
    computed_panels = 0
    for first in range(0,n,panel_rows):
        last = min(first+panel_rows,n)
        path = parts/f'train_{first:06d}_{last:06d}.npy'
        if _valid_part(path,(last-first,n-first)):
            print(f'Restored Gram train panel {first}:{last}',flush=True)
            continue
        tick = time.monotonic()
        if dev.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(dev)
        values = _kernel_panel(protocol,active_source,mean,first=first,last=last,
                               target_first=first,target_last=n,
                               batch_rows=batch_rows,feature_tile=feature_tile,
                               device=dev)
        _atomic_npy(path,values)
        print(f'Saved Gram train panel {first}:{last}; '
              f'{time.monotonic()-tick:.1f}s',flush=True)
        if dev.type == 'cuda':
            print('CUDA peak tensor allocation: '
                  f'{torch.cuda.max_memory_allocated(dev)/2**30:.2f} GiB',
                  flush=True)
        computed_panels += 1
        if max_panels and computed_panels >= max_panels:
            print('PILOT ONLY: no full Gram or completion manifest written; '
                  'rerun without --max-panels to resume',flush=True)
            return
    test_part = parts/'test.npy'
    if not _valid_part(test_part,(nt,n)):
        tick = time.monotonic()
        values = _kernel_panel(protocol,active_source,mean,first=n,last=n+nt,
                               target_first=0,target_last=n,
                               batch_rows=batch_rows,feature_tile=feature_tile,
                               device=dev)
        _atomic_npy(test_part,values)
        print(f'Saved Gram test panel; {time.monotonic()-tick:.1f}s',flush=True)
    _assemble(folder,protocol,panel_rows)
    _atomic_json(done,dict(protocol_sha256=fingerprint,
                           n_train=n,n_test=nt,width=protocol['width'],
                           dtype='float64', block_width=feature_tile,
                           method='centered full spatial Gram, no reduction',
                           backend='streamed_fp64',panel_rows=panel_rows,
                           batch_rows=batch_rows,elapsed_s=time.monotonic()-started))
    print('Completed streamed full-spatial FP64 Gram',flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('gram','validate'),default='gram')
    parser.add_argument('--source',required=True,
                        help='Existing exact H100 output with spatial_chunks')
    parser.add_argument('--output',required=True,
                        help='Separate streamed result directory')
    parser.add_argument('--panel-rows',type=int,default=2048)
    parser.add_argument('--batch-rows',type=int,default=128)
    parser.add_argument('--feature-tile',type=int,default=4096)
    parser.add_argument('--max-panels',type=int,default=0,
                        help='Compute only N new train panels (pilot, no final Gram)')
    parser.add_argument('--stage-path',default=None,
                        help='Optional absolute scratch .npy path (~70 GiB)')
    parser.add_argument('--sample-rows',type=int,default=300)
    parser.add_argument('--device',default='cuda:0')
    args = parser.parse_args(argv)
    original = Path(args.source)/'protocol.json'
    protocol = json.loads(original.read_text())
    if args.mode == 'validate':
        validate(protocol,args.source,args.output,sample_rows=args.sample_rows)
        return
    compute(protocol,args.source,args.output,panel_rows=args.panel_rows,
            batch_rows=args.batch_rows,feature_tile=args.feature_tile,
            device=args.device,max_panels=args.max_panels,
            stage_path=args.stage_path)


if __name__ == '__main__':
    main()
