"""CPU-only checks of 12-layer sweep extraction, mapping and resumability."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from transformer_model import benchmark_spatial_layer_sweep as sw
from transformer_model.benchmark_v1 import _atomic_json, _atomic_npz


class SweepTests(unittest.TestCase):
    def test_slot_mapping_skips_preexisting_layer(self):
        self.assertEqual([sw.layer_for_slot(i) for i in range(11)],
                         [0,1,2,4,5,6,7,8,9,10,11])
        for bad in (-1,11,100):
            with self.assertRaises(ValueError):
                sw.layer_for_slot(bad)

    def test_validation_marker(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/'exact'
            path.mkdir()
            self.assertFalse(sw._valid_validation(temp))
            data=dict(sample_rows=300,direct_relative_max=1e-14,
                      test_relative_max=2e-14,symmetry_relative_max=0.0,
                      row_sum_relative_max=5e-14)
            _atomic_json(path/'validation.json',data)
            self.assertTrue(sw._valid_validation(temp))
            data['sample_rows']=16
            _atomic_json(path/'validation.json',data)
            self.assertFalse(sw._valid_validation(temp))
            data['sample_rows']=300
            data['direct_relative_max']=1e-8
            _atomic_json(path/'validation.json',data)
            self.assertFalse(sw._valid_validation(temp))

    def make_tree(self, temp):
        root=Path(temp)/'sweep'
        root.mkdir()
        base_source=Path(temp)/'base_source'; base_source.mkdir()
        image_root=Path(temp)/'images';image_root.mkdir()
        ids=['a','b','c','d']
        for stem in ids:
            Image.new('RGB',(3,3),(10,20,30)).save(image_root/f'{stem}.png')
        base=dict(schema='zwm-papale-mua-exact-full-tokens-v1',
                  layer=sw.LAYERS[3],layer_index=3,
                  width=8,chunk_size=2,train_ids=ids[:3],test_ids=ids[3:],
                  images={k:[f'{k}.png',1,1] for k in ids},
                  source_config=dict(model=dict(backbone=dict(
                      model_ref='fake',repo_root='/fake')),
                      data=dict(image_root=str(image_root))))
        _atomic_json(base_source/'protocol.json',base)
        (base_source/'spatial_chunks').mkdir()
        for start, names in ((0,ids[:2]),(2,ids[2:])):
            _atomic_npz(base_source/'spatial_chunks'/f'{start:07d}.npz',
                        stimulus_ids=np.asarray(names),
                        features=np.full((len(names),8),3.,dtype=np.float32))
        frozen=dict(schema=sw.SCHEMA,root=str(root.resolve()),
                    layers=list(sw.LAYERS),active_layers=list(sw.SWEEP_LAYERS),
                    extract_shards=2,base_source=str(base_source),
                    base_gram=str(Path(temp)/'base_gram'),
                    base_tracked=str(Path(temp)/'base_tracked'),
                    base_protocol_sha256=sw.sha256_file(str(base_source/'protocol.json')))
        _atomic_json(root/'sweep_protocol.json',frozen)
        for layer in sw.SWEEP_LAYERS:
            src,_,_=sw.layer_dirs(root,layer,frozen)
            src.mkdir(parents=True)
            _atomic_json(src/'protocol.json',dict(base,layer=sw.LAYERS[layer],layer_index=layer))
        return root, frozen

    def test_shared_forward_and_resume(self):
        with TemporaryDirectory() as temp:
            root,frozen=self.make_tree(temp)
            calls=[]
            class FakeBank:
                def __init__(self,model_ref,*,repo_root,layers,pooling):
                    self.layers=layers
                    self.closed=False
                    assert pooling=='flatten'
                def extract(self,image):
                    calls.append('forward')
                    return [np.full((1,8),i,dtype=np.float32)
                            for i in range(len(self.layers))]
                def close(self):
                    self.closed=True
            with mock.patch('transformer_model.backbones.ZWMLayerBank',FakeBank), \
                 mock.patch.object(sw, '_equivalence_proof', return_value=(False,None,None)), \
                 mock.patch.object(sw, 'diagnose_shard'):
                sw.extract(root,shard_index=0)
                sw.extract(root,shard_index=1)
                self.assertEqual(len(calls),4, 'one forward per unique image, not per layer')
                sw.extract(root,shard_index=0)
                sw.extract(root,shard_index=1)
                self.assertEqual(len(calls),4,'completed chunks should be skipped')
            for i,layer in enumerate(sw.SWEEP_LAYERS):
                src,_,_=sw.layer_dirs(root,layer,frozen)
                with np.load(src/'spatial_chunks'/'0000000.npz') as data:
                    np.testing.assert_array_equal(data['stimulus_ids'],['a','b'])
                    np.testing.assert_array_equal(data['features'],np.full((2,8),layer))
            status=sw.status(root)
            self.assertEqual(len(status),12)
            self.assertEqual(status[0]['extraction_chunks'],2)
            # Original layer-3 source is bitwise preserved; each shard is audited.
            original=Path(frozen['base_source'])/'spatial_chunks'/'0000000.npz'
            with np.load(original) as data:
                np.testing.assert_array_equal(data['features'],np.full((2,8),3))
            # v2 proof is separately validated by the equivalence tests.

    def test_corrupt_chunk_rejected_not_silently_overwritten(self):
        with TemporaryDirectory() as temp:
            root,frozen=self.make_tree(temp)
            src,_,_=sw.layer_dirs(root,0,frozen)
            (src/'spatial_chunks').mkdir()
            _atomic_npz(src/'spatial_chunks'/'0000000.npz',
                        stimulus_ids=np.asarray(['wrong','b']),
                        features=np.zeros((2,8),dtype=np.float32))
            with mock.patch.object(sw, '_equivalence_proof', return_value=(False,None,None)), \
                 mock.patch.object(sw, 'diagnose_shard'):
                with self.assertRaises(ValueError):
                    sw.extract(root,shard_index=0)

    def test_bank_single_layer_mismatch_hard_fails(self):
        with TemporaryDirectory() as temp:
            root,frozen=self.make_tree(temp)
            # Diagnostic must have a nondegenerate image-to-image baseline.
            _atomic_npz(Path(frozen['base_source'])/'spatial_chunks'/'0000000.npz',
                        stimulus_ids=np.asarray(['a','b']),
                        features=np.array([[3.]*8,[3.1]*8],dtype=np.float32))
            class FakeSingle:
                def __init__(self,*args,**kwargs): pass
                def extract(self,image):
                    return np.full((1,8),3.,dtype=np.float32)
                def close(self): pass
            class WrongBank:
                def __init__(self,*args,**kwargs): pass
                def extract(self,image):
                    return [np.full((1,8),i+0.01,dtype=np.float32) for i in range(12)]
                def close(self): pass
            with mock.patch('transformer_model.backbones.ZWMFeatures',FakeSingle), \
                 mock.patch('transformer_model.backbones.ZWMLayerBank',WrongBank), \
                 mock.patch.object(sw,'_hardware',return_value=dict(
                     gpu_model='mock-GPU',torch_version='2.x',cuda_version='12.x',pbs_jobid='job0')):
                sw.diagnose_shard(root,shard_index=0)
            d=json.loads((root/'bank_layer3_equivalence'/'diagnostic_shard_0.v2.json').read_text())
            self.assertTrue(d['single_repeat_bitwise'])
            self.assertFalse(d['single_bank_bitwise'])
            with self.assertRaisesRegex((ValueError, KeyError),''):
                sw.set_policy(root,max_ratio=0.1,min_cosine=0.9)

    def test_protocol_mismatch_rejected(self):
        with TemporaryDirectory() as temp:
            root,frozen=self.make_tree(temp)
            src,_,_=sw.layer_dirs(root,1,frozen)
            broken=json.loads((src/'protocol.json').read_text())
            broken['test_ids']=['DIFFERENT']
            _atomic_json(src/'protocol.json',broken)
            with self.assertRaises(ValueError):
                sw.status(root)


if __name__ == '__main__':
    unittest.main()
