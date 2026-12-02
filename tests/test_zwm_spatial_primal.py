"""CPU-only algebra and safety checks for 16-GB ZWM primal export."""
from __future__ import annotations

from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
import numpy as np

from transformer_model.benchmark_spatial_primal import (
    MIN_GPU_BYTES, _primal_from_sums, _finalize_primal_block_inplace, _checkpoint_state, SCHEMA,
    _relative_error_by_output, _audit_inference_features, _validate_predictions,
)


class PrimalTests(unittest.TestCase):
    def test_group_centering_matches_dual_predictions(self):
        rng=np.random.default_rng(42)
        n=29
        d=15
        nt=6
        n_out=11
        train=rng.normal(size=(n,d))
        test=rng.normal(size=(nt,d))
        coeff=rng.normal(size=(n,n_out))
        global_mean=train.mean(axis=0)
        groups=[np.arange(0,14),np.arange(10,29),np.arange(5,22)]
        mu=np.stack([train[ids].mean(axis=0) for ids in groups])
        output_groups=np.array([-1]*3+[0]*3+[1]*3+[2]*2,dtype=np.int32)
        # Tracked duals vanish outside the neuron's observed set.
        for col,g in enumerate(output_groups):
            if g>=0:
                outside=np.setdiff1d(np.arange(n),groups[g])
                coeff[outside,col]=0
        mean_response=rng.normal(size=n_out)
        u=coeff.T @ train
        primal,bias=_primal_from_sums(u,mu,global_mean,output_groups,
                                     coeff.sum(axis=0),mean_response)
        actual=test @ primal.T+bias
        expected=np.empty_like(actual)
        for col,g in enumerate(output_groups):
            center=global_mean if g<0 else mu[g]
            expected[:,col]=(test-center) @ ((train-center).T@coeff[:,col])+mean_response[col]
        np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)
        self.assertEqual(MIN_GPU_BYTES,15_500_000_000)

    def test_chunked_finalize_matches_dense_centering(self):
        import torch
        from unittest.mock import patch

        rng = np.random.default_rng(873)
        nout, width, n_groups = 157, 41, 5
        u = rng.normal(size=(nout, width))
        means = rng.normal(size=(n_groups, width))
        global_mean = rng.normal(size=width)
        groups = np.array([-1]*15 + [i % n_groups for i in range(nout-15)],
                          dtype=np.int32)
        sums = rng.normal(size=nout)
        response_mean = rng.normal(size=nout)
        expected_w, expected_b = _primal_from_sums(
            u, means, global_mean, groups, sums, response_mean)
        t_u = torch.tensor(u.copy(), dtype=torch.float64)
        original_stack = torch.stack
        with patch('torch.stack', wraps=original_stack) as stack:
            t_bias = _finalize_primal_block_inplace(
                t_u, torch.tensor(means, dtype=torch.float64),
                torch.tensor(global_mean, dtype=torch.float64), groups,
                torch.tensor(sums, dtype=torch.float64),
                torch.tensor(response_mean, dtype=torch.float64), row_chunk=64)
        np.testing.assert_allclose(t_u.numpy(), expected_w, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(t_bias.numpy(), expected_b, atol=1e-12, rtol=1e-12)
        self.assertEqual(stack.call_count, 3)
        self.assertTrue(all(len(call.args[0]) <= 64 for call in stack.call_args_list))
        with self.assertRaisesRegex(ValueError,'row_chunk'):
            _finalize_primal_block_inplace(
                t_u, torch.tensor(means), torch.tensor(global_mean), groups,
                torch.tensor(sums),torch.tensor(response_mean),row_chunk=0)

    def test_resume_rejects_changed_provenance(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            frozen=dict(schema=SCHEMA,layer=2,input_sha256='abc',output_block=384)
            state=_checkpoint_state(path,frozen,blocks={0,384,768})
            self.assertEqual(state['completed_blocks'],[])
            state['completed_blocks']=[0]
            import json
            (path/'export_progress.json').write_text(json.dumps(state))
            resumed=_checkpoint_state(path,frozen,blocks={0,384,768})
            self.assertEqual(resumed['completed_blocks'],[0])
            with self.assertRaisesRegex(ValueError,'provenance'):
                _checkpoint_state(path,dict(frozen,input_sha256='changed'),blocks={0,384,768})
            with self.assertRaisesRegex(ValueError,'block'):
                _checkpoint_state(path,frozen,blocks={384,768})

    def test_per_output_prediction_error_preserves_worst_channel(self):
        expected=np.array([[0.,2.,-3.],[1.,3.,-4.]])
        actual=expected+np.array([[.02,.08,.04],[-.03,.01,-.06]])
        errors=_relative_error_by_output(actual,expected,np.array([1.,2.,.5]))
        np.testing.assert_allclose(errors,[.03,.04,.12])
        self.assertEqual(int(np.argmax(errors)),2)
        with self.assertRaises(ValueError):
            _relative_error_by_output(actual,expected,np.ones(2))

    def test_export_validation_records_alpha_and_per_channel_failures(self):
        import torch
        from types import SimpleNamespace
        from unittest.mock import patch

        x=np.array([[.2,1.3,-.4],[.3,.5,1.4],[1.2,-.4,.7]],dtype=np.float32)
        weights=np.array([[1.,-2.,.5],[.25,.5,-.4]],dtype=np.float64)
        bias=np.array([.3,-.1])
        expected=x.astype(np.float64)@weights.T+bias
        sample=SimpleNamespace(expected_prediction=expected.copy(),
                               alpha_per_output=np.array([1e-10,1e5]))
        with patch('transformer_model.benchmark_spatial_primal._raw_test_features',
                   return_value=x):
            info=_validate_predictions(
                sample,weights,weights.astype(np.float32),
                bias,bias.astype(np.float32),block=1,
                device=torch.device('cpu'))
            self.assertTrue(info['fp64_pass'])
            self.assertTrue(info['fp32_pass'])
            self.assertEqual(info['alpha_by_output'],[1e-10,1e5])
            self.assertEqual(len(info['fp64_error_by_output']),2)
            # Simulate one near-interpolation output with a cancellation mismatch.
            sample.expected_prediction[0,0]+=1e-5
            failed=_validate_predictions(
                sample,weights,weights.astype(np.float32),
                bias,bias.astype(np.float32),block=2,
                device=torch.device('cpu'))
            self.assertFalse(failed['fp64_pass'])
            self.assertEqual(failed['fp64_worst_output'],0)
            self.assertEqual(failed['alpha_by_output'][0],1e-10)

    def test_node_specific_inference_drift_gate_cpu(self):
        import torch
        from PIL import Image
        from transformer_model.benchmark_spatial_primal import _audit_inference_features

        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            ids=['stim_1','stim_2']
            images={}
            stored=[]
            for i,stem in enumerate(ids):
                pixels=np.full((2,2,3),[30+i,80+i,130+i],dtype=np.uint8)
                Image.fromarray(pixels).save(path/(stem+'.png'))
                images[stem]=[stem+'.png',0,0]
                stored.append(pixels.mean(axis=(0,1)).astype(np.float32)/255.)
            stored=np.asarray(stored,dtype=np.float32)
            source=path/'features'
            (source/'spatial_chunks').mkdir(parents=True)
            np.savez(source/'spatial_chunks'/'0000000.npz',
                     stimulus_ids=ids,features=stored)
            protocol=dict(train_ids=ids,test_ids=[],chunk_size=2,width=3,
                          images=images,
                          source_config={'data':{'image_root':str(path)}})
            class FakeModel:
                def __init__(self,delta):
                    self.delta=delta
                def extract(self,im):
                    row=np.asarray(im).mean(axis=(0,1)).astype(np.float32)/255.
                    row[0]+=self.delta
                    return row[None,:]
            weights=np.array([[1.,0.,0.],[0.,2.,0.],[0.,0.,-1.]],
                             dtype=np.float32)
            for drift,accept in ((0.,True),(.00001,True),(.02,False)):
                if accept:
                    result=_audit_inference_features(
                        FakeModel(drift),protocol,source,weights,
                        prediction_sd=[1.,1.,1.],block=2,
                        device=torch.device('cpu'),tolerance=1e-3)
                    self.assertTrue(result['pass_check'])
                else:
                    with self.assertRaisesRegex(RuntimeError,'feature drift'):
                        _audit_inference_features(
                            FakeModel(drift),protocol,source,weights,
                            prediction_sd=[1.,1.,1.],block=2,
                            device=torch.device('cpu'),tolerance=1e-3)


if __name__=='__main__':
    unittest.main()
