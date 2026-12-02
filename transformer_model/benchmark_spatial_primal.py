"""Frozen ZWM spatial ridge dual->primal export and 16-GiB GPU inference.

One layer's 1,024 MUA and 1,173 tracked readouts are exported together.
Their dual coefficients are indexed by frozen training stimulus *identity*.

GPU export uses blocks over output channels: X^T C and group-specific feature
means are accumulated in FP64 without placing the full weight matrix on GPU.
The FP64 primal model is verified against the original 100-image dual test
predictions. Optional FP32 weights are accepted for fast 16-GiB inference only
if their end-to-end CUDA test-prediction error passes a separate audit.

No cleanup is performed and existing dual readouts are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

from sinz_model.runtime import sha256_file
from .benchmark_spatial_exact import _read_chunk
from .benchmark_spatial_streamed import _batches
from .benchmark_v1 import _atomic_json
from .benchmark_spatial_layer_sweep import (
    LAYERS, _frozen, _valid_validation, layer_dirs, verify_equivalence,
)

N_MUA = 1024
N_TRACKED = 1173
N_TARGETS = N_MUA + N_TRACKED
SCHEMA = 'zwm-16g-primal-full-token-v1'
MIN_GPU_BYTES = 15_500_000_000  # 16-GB nominal VRAM, allowing CUDA reserve.


class Inputs(NamedTuple):
    protocol: dict
    source: Path
    gram: Path
    tracked: Path
    dual: np.ndarray
    response_mean: np.ndarray
    output_group: np.ndarray
    membership: np.ndarray
    group_counts: np.ndarray
    expected_prediction: np.ndarray
    alpha_per_output: np.ndarray
    input_digest: str


def _gpu():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU with >=16 GB physical VRAM is required')
    device = torch.device('cuda:0')
    props = torch.cuda.get_device_properties(device)
    if props.total_memory < MIN_GPU_BYTES:
        raise MemoryError(f'16-GB inference/export minimum; GPU has '
                          f'{props.total_memory / (1024 ** 3):.2f} GiB')
    torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.allow_tf32 = False
    return device


def _digest_inputs(source_protocol, tracked_protocol, mua_readout, checkpoints):
    h = hashlib.sha256()
    for path in (source_protocol, tracked_protocol, mua_readout, *checkpoints):
        h.update(str(Path(path).name).encode())
        h.update(sha256_file(str(path)).encode())
    return h.hexdigest()


def _load_inputs(root, layer):
    frozen = _frozen(root)
    if not 0 <= layer < len(LAYERS):
        raise ValueError(f'Layer must be 0..{len(LAYERS)-1}')
    verify_equivalence(root)
    source, gram, tracked = layer_dirs(root, layer, frozen)
    protocol_path = source / 'protocol.json'
    protocol = json.loads(protocol_path.read_text())
    if protocol['layer_index'] != layer or protocol['layer'] != LAYERS[layer]:
        raise ValueError('Frozen layer/source mismatch')
    if not _valid_validation(gram):
        raise ValueError('Gram must pass >=300 rows of FP64 validation before primal export')
    gram_protocol = gram/'protocol.json'
    if json.loads(gram_protocol.read_text()) != protocol:
        raise ValueError('Primal export requires exactly matching feature/Gram protocol')
    mua_file = gram/'exact'/'readout.npz'
    if not (gram/'exact'/'summary.json').is_file():
        raise FileNotFoundError('MUA fit not finished')
    if not (tracked/'summary.json').is_file():
        raise FileNotFoundError('Tracked report not finished')
    with np.load(mua_file, allow_pickle=False) as readout:
        if (str(readout['schema'].item()) != 'zwm-full-token-dual-ridge-v1'
                or str(readout['layer'].item()) != LAYERS[layer]
                or str(readout['protocol_sha256'].item()) != sha256_file(str(gram_protocol))
                or not np.array_equal(readout['train_stimulus_ids'], protocol['train_ids'])):
            raise ValueError('MUA dual provenance mismatch')
        mua_c = np.array(readout['dual'], dtype=np.float64)
        mua_mean = np.asarray(readout['response_mean'], dtype=np.float64)
        mua_alpha = np.asarray(readout['alpha_per_channel'], dtype=np.float64)
    n = len(protocol['train_ids'])
    ntest = len(protocol['test_ids'])
    if (mua_c.shape != (n, N_MUA) or mua_mean.shape != (N_MUA,)
            or mua_alpha.shape != (N_MUA,)):
        raise ValueError('MUA dual has incorrect dimensions')
    with np.load(gram/'exact'/'predictions.npz', allow_pickle=False) as data:
        expected_mua = np.asarray(data['prediction'], dtype=np.float64)
    if expected_mua.shape != (ntest, N_MUA):
        raise ValueError('MUA unique test prediction mismatch')
    frozen_path = tracked/'tracked_protocol.json'
    tracked_config = json.loads(frozen_path.read_text())
    if (tracked_config.get('source_protocol_sha256') != sha256_file(str(gram_protocol))
            or tracked_config.get('source_layer_index') != layer
            or tracked_config.get('n_train_images') != n
            or tracked_config.get('n_test_images') != ntest
            or len(tracked_config.get('tracked_neuron_ids', [])) != N_TRACKED):
        raise ValueError('Tracked dual protocol mismatch')
    groups = tracked_config['groups']
    if len(groups) != 584:
        raise ValueError(f'Expected exactly 584 tracked mask groups; found {len(groups)}')
    group_ids = [g['index'] for g in groups]
    if set(group_ids) != set(range(len(groups))):
        raise ValueError('Mask group indices are not contiguous')
    membership = np.zeros((n,len(groups)), dtype=bool)
    dual = np.zeros((n,N_TARGETS), dtype=np.float64)
    dual[:,:N_MUA] = mua_c
    response_mean = np.empty(N_TARGETS,dtype=np.float64)
    response_mean[:N_MUA] = mua_mean
    alpha = np.empty(N_TARGETS, dtype=np.float64)
    alpha[:N_MUA] = mua_alpha
    group_index = np.full(N_TARGETS,-2,dtype=np.int32)
    group_index[:N_MUA] = -1
    expected = np.empty((ntest,N_TARGETS),dtype=np.float64)
    expected[:,:N_MUA] = expected_mua
    observed_neurons = np.zeros(N_TRACKED, dtype=bool)
    checkpoint_paths = []
    sha = sha256_file(str(frozen_path))
    for group in groups:
        path = tracked/'group_progress'/f'{group["index"]:04d}.npz'
        checkpoint_paths.append(path)
        with np.load(path,allow_pickle=False) as data:
            neurons = np.asarray(data['neurons'],dtype=np.int32)
            ids = np.asarray(data['train_indices'],dtype=np.int32)
            if (str(data['protocol_sha256'].item()) != sha
                    or str(data['signature'].item()) != group['signature']
                    or not np.array_equal(neurons, group['neurons'])
                    or len(ids) != group['n_images']
                    or len(np.unique(ids)) != len(ids)
                    or np.any(ids < 0) or np.any(ids >= n)):
                raise ValueError(f'Corrupt tracked mask checkpoint {path}')
            if (np.any(neurons < 0) or np.any(neurons >= N_TRACKED)
                    or observed_neurons[neurons].any()):
                raise ValueError('Duplicated or out-of-range tracked neuron')
            c = np.asarray(data['dual'],dtype=np.float64)
            means = np.asarray(data['response_mean'],dtype=np.float64)
            group_alpha = np.asarray(data['alpha'],dtype=np.float64)
            prediction = np.asarray(data['test_prediction'],dtype=np.float64)
            if (c.shape != (len(ids),len(neurons))
                    or means.shape != (len(neurons),)
                    or group_alpha.shape != (len(neurons),)
                    or prediction.shape != (ntest,len(neurons))):
                raise ValueError('Tracked dual shapes inconsistent with group')
            dual[np.ix_(ids,N_MUA+neurons)] = c
            response_mean[N_MUA+neurons] = means
            alpha[N_MUA+neurons] = group_alpha
            expected[:,N_MUA+neurons] = prediction
            group_index[N_MUA+neurons] = group['index']
            membership[ids,group['index']] = True
            observed_neurons[neurons] = True
    if not observed_neurons.all() or (group_index < -1).any():
        raise ValueError('Incomplete tracked mask groups')
    counts = membership.sum(axis=0,dtype=np.int64)
    if np.any(counts <= 0):
        raise ValueError('Empty group in membership matrix')
    if not all(np.isfinite(a).all() for a in (dual,response_mean,expected,alpha)):
        raise FloatingPointError('Nonfinite input readout/prediction')
    input_digest = _digest_inputs(protocol_path, frozen_path, mua_file, checkpoint_paths)
    return Inputs(protocol, source, gram, tracked, dual, response_mean,
                  group_index, membership, counts, expected, alpha, input_digest)


def _primal_from_sums(u, group_means, global_mean, column_groups,
                      coefficient_sums, response_mean):
    """Pure numpy FP64 reference for group-centered primal algebra.

    ``u`` is [output, feature] equal to C.T @ X, with *raw* train features.
    """
    means = np.asarray(group_means,dtype=np.float64)
    global_mean = np.asarray(global_mean,dtype=np.float64)
    group = np.asarray(column_groups,dtype=np.int32)
    centered_on = np.vstack([global_mean if g == -1 else means[g] for g in group])
    w = np.asarray(u,dtype=np.float64) - coefficient_sums[:,None] * centered_on
    bias = np.asarray(response_mean,dtype=np.float64) - np.sum(w*centered_on,axis=1)
    return w,bias


def _output_paths(root,layer):
    path = Path(root)/'primal_readouts'/f'layer_{layer:02d}'
    path.mkdir(parents=True,exist_ok=True)
    return path


def _raw_test_features(inputs):
    n = len(inputs.protocol['train_ids'])
    length = len(inputs.protocol['test_ids'])
    width = inputs.protocol['width']
    rows = np.empty((length,width),dtype=np.float32)
    seen=0
    for start,batch in _batches(inputs.protocol,inputs.source,n,n+length,16):
        count=len(batch)
        rows[start-n:start-n+count] = batch
        seen += count
    if seen != length:
        raise ValueError('Missing held-out feature rows')
    return rows


def _checkpoint_state(path, expected, *, blocks):
    state_file=path/'export_progress.json'
    if state_file.exists():
        state=json.loads(state_file.read_text())
        if any(state.get(k)!=v for k,v in expected.items()):
            raise ValueError('Primal export provenance changed; refuse unsafe resume')
        completed=state.get('completed_blocks',[])
        if len(set(completed))!=len(completed) or not set(completed).issubset(blocks):
            raise ValueError('Invalid completed block list')
        return state
    state=dict(expected,completed_blocks=[])
    _atomic_json(state_file,state)
    return state


def _relative_error_by_output(actual, expected, scale):
    """Maximum held-out residual per output, normalized by prediction SD."""
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    scale = np.asarray(scale)
    if (actual.shape != expected.shape or actual.ndim != 2
            or scale.shape != (actual.shape[1],) or np.any(scale <= 0)):
        raise ValueError('Invalid prediction/scale dimensions')
    diff = np.abs(actual - expected) / scale[None, :]
    return np.max(diff, axis=0)


def _validate_predictions(inputs, w64, w32, bias64, bias32, *, block, device):
    import torch

    x = _raw_test_features(inputs)
    # Match the saved double-precision cross-kernel as closely as possible.
    x64=torch.from_numpy(x.astype(np.float64)).to(device)
    x32=torch.from_numpy(x).to(device)
    expected=inputs.expected_prediction
    ntest,nout=expected.shape
    sd=np.std(expected,axis=0)
    # A numerical floor only for essentially constant predicted channels.
    scale=np.maximum(sd,1e-6)
    error64=np.empty(nout,dtype=np.float64)
    error32=np.empty(nout,dtype=np.float64)
    for low in range(0,nout,block):
        high=min(nout,low+block)
        weights64=torch.from_numpy(np.asarray(w64[low:high],dtype=np.float64)).to(device)
        b64=torch.from_numpy(np.asarray(bias64[low:high],dtype=np.float64)).to(device)
        p64=(x64@weights64.T+b64).cpu().numpy()
        weights32=torch.from_numpy(np.asarray(w32[low:high],dtype=np.float32)).to(device)
        b32=torch.from_numpy(np.asarray(bias32[low:high],dtype=np.float32)).to(device)
        p32=(x32@weights32.T+b32).cpu().numpy()
        if not np.isfinite(p64).all():
            raise FloatingPointError('Nonfinite FP64 primal validation predictions')
        error64[low:high]=_relative_error_by_output(
            p64,expected[:,low:high],scale[low:high])
        if np.isfinite(p32).all():
            error32[low:high]=_relative_error_by_output(
                p32,expected[:,low:high],scale[low:high])
        else:
            error32[low:high]=1e99  # Strict JSON and FP32 inference disabled.
        del weights64,weights32,b64,b32
    max_r64=float(error64.max())
    max_r32=float(error32.max())
    worst64=int(np.argmax(error64))
    worst32=int(np.argmax(error32))
    # Persist per-output errors AND ridge alpha to diagnose near-interpolation
    # cancellation without weakening the original FP64 acceptance threshold.
    return dict(fp64_max_sd_relative_error=max_r64,
                fp32_max_sd_relative_error=max_r32,
                fp64_pass=bool(max_r64<=1e-10),
                fp32_pass=bool(max_r32<=1e-3),
                fp64_worst_output=worst64,
                fp32_worst_output=worst32,
                fp64_error_by_output=error64.tolist(),
                fp32_error_by_output=error32.tolist(),
                alpha_by_output=inputs.alpha_per_output.tolist(),
                prediction_sd_by_output=sd.tolist(),
                output_order='MUA [0:1024], tracked [1024:2197]')


def _finalize_primal_block_inplace(u, group_means, global_mean,
                                   output_groups, coefficient_sums,
                                   response_mean, *, row_chunk=64):
    """Center one output block without materializing its full mean matrix.

    ``u`` is [output, feature] and is updated in place. Only ``row_chunk``
    group-mean vectors and their FP64 product exist at any one time. This
    bounds the finalization peak independently of ``output_block``.
    """
    import torch

    if row_chunk < 1:
        raise ValueError('row_chunk must be positive')
    nout, width = u.shape
    if (len(output_groups) != nout or coefficient_sums.shape != (nout,)
            or response_mean.shape != (nout,)
            or global_mean.shape != (width,)
            or group_means.ndim != 2 or group_means.shape[1] != width):
        raise ValueError('Invalid primal output block dimensions')
    bias = torch.empty(nout, device=u.device, dtype=u.dtype)
    for r0 in range(0, nout, row_chunk):
        r1 = min(nout, r0 + row_chunk)
        mu = torch.stack([
            global_mean if group == -1 else group_means[int(group)]
            for group in output_groups[r0:r1]
        ], dim=0)
        # Fused in-place update avoids a second large FP64 product tensor.
        u[r0:r1].addcmul_(mu, coefficient_sums[r0:r1, None], value=-1.0)
        bias[r0:r1] = response_mean[r0:r1] - (u[r0:r1] * mu).sum(dim=1)
        del mu
    return bias


def export(root, layer, *, output_block=768, batch_rows=256):
    """Create and verify primal weights for one layer on a 16-GiB-or-larger GPU."""
    import torch
    from numpy.lib.format import open_memmap

    if output_block<1 or batch_rows<1 or output_block>768 or batch_rows>256:
        raise ValueError('Constrain output_block<=768 and batch_rows<=256 for 16-GB GPU')
    device = _gpu()
    inputs = _load_inputs(root,layer)
    d=inputs.protocol['width']; n=len(inputs.protocol['train_ids'])
    out=_output_paths(root,layer)
    manifest=out/'export_manifest.json'
    expected_metadata=dict(schema=SCHEMA,layer=layer,layer_name=LAYERS[layer],
                           width=d,n_train=n,n_outputs=N_TARGETS,
                           input_sha256=inputs.input_digest,
                           output_block=output_block,batch_rows=batch_rows)
    if manifest.exists():
        old=json.loads(manifest.read_text())
        if any(old.get(k)!=v for k,v in expected_metadata.items()):
            raise ValueError('Existing primal export has different provenance')
        if (out/'weights_fp64.npy').is_file() and (out/'weights_fp32.npy').is_file():
            print('RESTORED verified primal export',manifest,flush=True)
            return old
        raise ValueError('Primal success manifest exists but weights are missing')
    block_ids=list(range(0,N_TARGETS,output_block))
    state=_checkpoint_state(out,expected_metadata,blocks=set(block_ids))
    w64_path=out/'weights_fp64.partial.npy'
    w32_path=out/'weights_fp32.partial.npy'
    if not w64_path.exists() and not state['completed_blocks']:
        w64=open_memmap(w64_path,mode='w+',dtype=np.float64,shape=(N_TARGETS,d))
        w32=open_memmap(w32_path,mode='w+',dtype=np.float32,shape=(N_TARGETS,d))
    else:
        w64=np.load(w64_path,mmap_mode='r+',allow_pickle=False)
        w32=np.load(w32_path,mmap_mode='r+',allow_pickle=False)
    if (w64.shape!=(N_TARGETS,d) or w32.shape!=(N_TARGETS,d)
            or w64.dtype!=np.float64 or w32.dtype!=np.float32):
        raise ValueError('Corrupt partial primal weight files')
    intercept_path=out/'intercepts_fp64.partial.npy'
    if not intercept_path.exists() and not state['completed_blocks']:
        bias64=open_memmap(intercept_path,mode='w+',dtype=np.float64,shape=(N_TARGETS,))
    else:
        bias64=np.load(intercept_path,mmap_mode='r+',allow_pickle=False)
    group_file=out/'group_means_fp64.npy'
    if group_file.exists():
        group_means_host=np.load(group_file,mmap_mode='r',allow_pickle=False)
        if group_means_host.shape!=(inputs.membership.shape[1],d) or group_means_host.dtype!=np.float64:
            raise ValueError('Invalid cached group feature means')
        group_means=torch.from_numpy(np.array(group_means_host)).to(device)
    else:
        if state['completed_blocks']:
            raise ValueError('Completed output blocks but missing group means')
        group_means=torch.zeros((inputs.membership.shape[1],d),device=device,dtype=torch.float64)
    global_mean_host=np.load(inputs.gram/'exact'/'parts'/'train_mean.npy',allow_pickle=False)
    if global_mean_host.shape!=(d,) or global_mean_host.dtype!=np.float64:
        raise ValueError('Invalid global train mean')
    global_mean=torch.from_numpy(global_mean_host).to(device)
    sums=inputs.dual.sum(axis=0)
    for low in block_ids:
        if low in state['completed_blocks']:
            print(f'RESTORED completed primal output block {low}',flush=True)
            continue
        high=min(N_TARGETS,low+output_block)
        block_started=time.monotonic()
        u=torch.zeros((high-low,d),device=device,dtype=torch.float64)
        first_means=not group_file.exists()
        seen=0
        for start,batch in _batches(inputs.protocol,inputs.source,0,n,batch_rows):
            count=len(batch)
            x=torch.from_numpy(batch).to(device,dtype=torch.float64)
            c=torch.from_numpy(np.ascontiguousarray(inputs.dual[start:start+count,low:high].T)).to(device)
            u.addmm_(c,x)
            if first_means:
                member=torch.from_numpy(np.ascontiguousarray(
                    inputs.membership[start:start+count].T.astype(np.float64))).to(device)
                group_means.addmm_(member,x)
            seen+=count
        if seen!=n:
            raise ValueError('Missing training feature rows')
        if first_means:
            group_means.div_(torch.from_numpy(inputs.group_counts.astype(np.float64)).to(device)[:,None])
            means_numpy=group_means.cpu().numpy()
            if not np.isfinite(means_numpy).all():
                raise FloatingPointError('Nonfinite tracked feature group means')
            # Atomically publish the expensive means checkpoint before the first block.
            from .benchmark_spatial_exact import _atomic_npy
            _atomic_npy(group_file,means_numpy)
            del means_numpy  # Release the ~3.4-GiB CPU copy after checkpointing.
        # Drop the last training batch before finalizing: it otherwise holds
        # another ~1.5 GiB of FP64 features on a 16-GB GPU.
        del x, c
        if first_means:
            del member
        indices=inputs.output_group[low:high]
        csum=torch.from_numpy(sums[low:high]).to(device)
        ymean=torch.from_numpy(inputs.response_mean[low:high]).to(device)
        b=_finalize_primal_block_inplace(
            u,group_means,global_mean,indices,csum,ymean,row_chunk=64)
        if not bool(torch.isfinite(u).all() and torch.isfinite(b).all()):
            raise FloatingPointError('Nonfinite exported primal coefficients')
        # Store as [output, feature], contiguous across each neuron's feature vector.
        w64[low:high,:]=u.cpu().numpy()
        w32[low:high,:]=u.float().cpu().numpy()
        bias64[low:high]=b.cpu().numpy()
        w64.flush();w32.flush();bias64.flush()
        state['completed_blocks'].append(low)
        _atomic_json(out/'export_progress.json',state)
        print(f'PRIMAL BLOCK {low}:{high}/{N_TARGETS} saved '
              f'elapsed_s={time.monotonic()-block_started:.1f} '
              f'batch_rows={batch_rows} gpu_peak_gib='
              f'{torch.cuda.max_memory_allocated(device)/2**30:.2f}',flush=True)
        del u,csum,ymean,b
    bias32=bias64.astype(np.float32)
    print('VALIDATE primal vs original dual on all held-out test images',flush=True)
    validation=_validate_predictions(inputs,w64,w32,bias64,bias32,
                                     block=min(output_block,256),device=device)
    _atomic_json(out/'validation.json',dict(expected_metadata,**validation,
                                         test_images=len(inputs.protocol['test_ids']),
                                         metric='max absolute prediction error / max(test prediction SD,1e-6)'))
    if not validation['fp64_pass']:
        worst=validation['fp64_worst_output']
        raise FloatingPointError(
            f'FP64 primal differs from dual: worst output={worst}, '
            f'alpha={validation["alpha_by_output"][worst]:g}, '
            f'max SD-relative error={validation["fp64_max_sd_relative_error"]:.3g}; '
            f'per-output diagnostics saved to {out / "validation.json"}')
    if not np.isfinite(bias32).all():
        raise FloatingPointError('Nonfinite FP32 bias')
    from .benchmark_spatial_exact import _atomic_npy
    _atomic_npy(out/'intercepts_fp32.npy',bias32)
    w64.flush();w32.flush();bias64.flush()
    del w64,w32,bias64
    os.replace(w64_path,out/'weights_fp64.npy')
    os.replace(w32_path,out/'weights_fp32.npy')
    os.replace(intercept_path,out/'intercepts_fp64.npy')
    result=dict(expected_metadata,**validation,
                gpu_minimum='16 GB',weight_layout='output_by_flattened_feature',
                output_order='MUA channels 0:1024, tracked neurons 1024:2197',
                exact_readout='weights_fp64.npy + intercepts_fp64.npy',
                fast_readout=('weights_fp32.npy + intercepts_fp32.npy'
                              if validation['fp32_pass'] else None),
                requires_bank_equivalence=True)
    _atomic_json(manifest,result)
    print(json.dumps(result,indent=2),flush=True)
    return result


def _audit_inference_features(model, protocol, source, weight, *,
                              prediction_sd, block, device, count=16,
                              tolerance=1e-3):
    """Gate inference on re-extracted *saved training* stimuli for this layer.

    This is performed on the actual inference node and CUDA environment.
    Feature equality is reported, but the acceptance gate is the induced
    prediction error (relative to each output's saved held-out prediction SD).
    """
    import torch
    from PIL import Image
    from .benchmark_spatial_exact import _chunk_spec
    from .train import _safe_image

    start, ids = next(_chunk_spec(protocol))
    stored = _read_chunk(Path(source)/'spatial_chunks'/f'{start:07d}.npz',
                         ids, protocol['width'])
    count=min(count,len(ids))
    stored=stored[:count]
    image_root=Path(protocol['source_config']['data']['image_root'])
    current=[]
    for stim in ids[:count]:
        with Image.open(_safe_image(image_root,protocol['images'][stim][0])) as im:
            value=np.asarray(model.extract(im.convert('RGB')),dtype=np.float32)
        if value.shape!=(1,protocol['width']) or not np.isfinite(value).all():
            raise ValueError(f'Inference self-check invalid features for stimulus {stim}')
        current.append(value[0])
    current=np.stack(current)
    difference=current.astype(np.float64)-stored.astype(np.float64)
    max_feature_abs=float(np.max(np.abs(difference)))
    sd=np.asarray(prediction_sd,dtype=np.float64)
    if sd.shape != (weight.shape[0],) or not np.isfinite(sd).all():
        raise ValueError('Missing or invalid per-output SD in primal validation')
    scale=np.maximum(sd,1e-6)
    dtype=(torch.float32 if weight.dtype==np.float32 else torch.float64)
    x=torch.from_numpy(difference.astype(weight.dtype)).to(device,dtype=dtype)
    error=np.empty(weight.shape[0],dtype=np.float64)
    for low in range(0,weight.shape[0],block):
        high=min(weight.shape[0],low+block)
        w=torch.from_numpy(np.ascontiguousarray(weight[low:high])).to(device,dtype=dtype)
        residual=(x@w.T).cpu().numpy().astype(np.float64)
        error[low:high]=np.max(np.abs(residual)/scale[None,low:high],axis=0)
        del w
    max_error=float(error.max())
    worst=int(np.argmax(error))
    result=dict(checked_stimuli=count,
                feature_max_abs_difference=max_feature_abs,
                max_prediction_sd_relative_difference=max_error,
                worst_output=worst,
                tolerance=tolerance,pass_check=bool(max_error<=tolerance))
    print('INFERENCE ENVIRONMENT SELF-CHECK '+json.dumps(result),flush=True)
    if not result['pass_check']:
        raise RuntimeError(f'Inference feature drift changes predictions beyond '
                           f'{tolerance:g} of held-out SD: {result}')
    return result


def infer(root, layer, images, *, output, precision='auto', block=256,
          image_batch=64):
    """Infer new RGB stimuli using frozen upstream ZWM and a >=16 GB GPU."""
    import torch
    from PIL import Image
    from .backbones import ZWMFeatures

    if not images or block < 1 or block > 512 or image_batch < 1 or image_batch > 64:
        raise ValueError('Provide images, block<=512 and image_batch<=64')
    device=_gpu()
    frozen=_frozen(root)
    verify_equivalence(root)
    source,_,_=layer_dirs(root,layer,frozen)
    proto=json.loads((source/'protocol.json').read_text())
    readout_root=_output_paths(root,layer)
    manifest=json.loads((readout_root/'export_manifest.json').read_text())
    if manifest.get('schema')!=SCHEMA or manifest.get('layer')!=layer:
        raise ValueError('Primal export missing or for wrong layer')
    if precision=='auto':
        precision='fp32' if manifest['fp32_pass'] else 'fp64'
    if precision=='fp32' and not manifest['fp32_pass']:
        raise ValueError('FP32 inference rejected: test equivalence did not pass; use fp64')
    if precision not in ('fp32','fp64'):
        raise ValueError('Supported precision: auto,fp32,fp64')
    dtype=np.float32 if precision=='fp32' else np.float64
    # Read the selected primal weights ONCE from NFS into process-owned RAM.
    # A memmap here causes 844 rereads for a 27k-image FP64 fallback.
    # PBS requests 24 GB host RAM for the ~12.9-GB FP64 weight matrix.
    weight=np.load(readout_root/f'weights_{precision}.npy',allow_pickle=False)
    bias=np.load(readout_root/f'intercepts_{precision}.npy',allow_pickle=False)
    if weight.shape!=(N_TARGETS,proto['width']) or bias.shape!=(N_TARGETS,):
        raise ValueError('Primal checkpoint shapes changed')
    validation=json.loads((readout_root/'validation.json').read_text())
    if (validation.get('schema')!=SCHEMA or validation.get('layer')!=layer
            or len(validation.get('prediction_sd_by_output', []))!=N_TARGETS):
        raise ValueError('Primal export lacks per-output prediction SD validation')
    bc=proto['source_config']['model']['backbone']
    model=ZWMFeatures(bc['model_ref'],repo_root=bc['repo_root'],layer=LAYERS[layer],pooling='flatten')
    torch_type=torch.float32 if precision=='fp32' else torch.float64
    preds=np.empty((len(images),N_TARGETS),dtype=dtype)
    audit=None
    # Fast FP32 mode preloads all 6.4 GiB weights if >=3 GiB VRAM remain;
    # otherwise the same >=16-GB GPU streams output slabs, not training features.
    weights_device=None
    biases_device=None
    try:
        audit=_audit_inference_features(
            model,proto,source,weight,
            prediction_sd=validation['prediction_sd_by_output'],
            block=block,device=device)
        torch.cuda.empty_cache()
        if precision=='fp32':
            free,_=torch.cuda.mem_get_info(device)
            if free >= weight.nbytes + 3*(1024**3):
                weights_device=torch.from_numpy(weight).to(device=device,dtype=torch.float32)
                biases_device=torch.from_numpy(np.asarray(bias)).to(device=device,dtype=torch.float32)
                print(f'PRELOADED {weight.nbytes/2**30:.2f} GiB FP32 readout on GPU',flush=True)
        for start in range(0,len(images),image_batch):
            stop=min(start+image_batch,len(images))
            feature_rows=[]
            for image_path in images[start:stop]:
                with Image.open(image_path) as im:
                    features=model.extract(im.convert('RGB'))
                features=np.asarray(features,dtype=np.float32)
                if features.shape!=(1,proto['width']) or not np.isfinite(features).all():
                    raise ValueError(f'Invalid spatial ZWM features for {image_path}')
                feature_rows.append(features[0])
            x=torch.from_numpy(np.stack(feature_rows).astype(dtype)).to(device=device,dtype=torch_type)
            if weights_device is not None:
                preds[start:stop]=(x@weights_device.T+biases_device).cpu().numpy()
            else:
                for lo in range(0,N_TARGETS,block):
                    hi=min(N_TARGETS,lo+block)
                    w=torch.from_numpy(weight[lo:hi]).to(device=device,dtype=torch_type)
                    b=torch.from_numpy(np.asarray(bias[lo:hi])).to(device=device,dtype=torch_type)
                    preds[start:stop,lo:hi]=(x@w.T+b).cpu().numpy()
                    del w,b
            print(f'INFER {stop}/{len(images)} layer={layer} precision={precision}',flush=True)
    finally:
        model.close()
    target=Path(output)
    target.parent.mkdir(parents=True,exist_ok=True)
    from .benchmark_v1 import _atomic_npz
    _atomic_npz(target, prediction_mua=preds[:,:N_MUA],
                prediction_tracked=preds[:,N_MUA:],
                image_files=np.asarray([str(Path(p).resolve()) for p in images]),
                layer=np.asarray(LAYERS[layer]),
                precision=np.asarray(precision),
                readout_sha256=np.asarray(sha256_file(str(readout_root/'export_manifest.json'))),
                inference_audit_max_sd_error=np.asarray(
                    audit['max_prediction_sd_relative_difference']),
                inference_audit_max_feature_abs=np.asarray(
                    audit['feature_max_abs_difference']))
    print(f'Saved novel-stimulus predictions: {target}',flush=True)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase',required=True,choices=('export','infer'))
    ap.add_argument('--root',required=True)
    ap.add_argument('--layer-index',type=int,required=True)
    ap.add_argument('--output-block',type=int,default=768)
    ap.add_argument('--batch-rows',type=int,default=256)
    ap.add_argument('--image',action='append',default=[],help='Novel RGB image path; repeat')
    ap.add_argument('--image-list',help='UTF-8 file: one image path per line')
    ap.add_argument('--output',help='Novel inference .npz output')
    ap.add_argument('--precision',choices=('auto','fp32','fp64'),default='auto')
    ap.add_argument('--infer-block',type=int,default=256)
    ap.add_argument('--image-batch',type=int,default=64)
    args=ap.parse_args(argv)
    if args.phase=='export':
        export(args.root,args.layer_index,output_block=args.output_block,
               batch_rows=args.batch_rows)
    else:
        images=list(args.image)
        if args.image_list:
            images += [str(Path(line.strip())) for line in Path(args.image_list).read_text().splitlines()
                       if line.strip() and not line.lstrip().startswith('#')]
        if not args.output or not images:
            ap.error('Infer requires --image or --image-list, and --output')
        infer(args.root,args.layer_index,images,output=args.output,
              precision=args.precision,block=args.infer_block,
              image_batch=args.image_batch)


if __name__=='__main__':
    main()
