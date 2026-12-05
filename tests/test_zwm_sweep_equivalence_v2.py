"""CPU-only regression tests for two-stage BF16/historical proof v2."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
import json
import unittest
import numpy as np
from PIL import Image

from transformer_model import benchmark_spatial_layer_sweep as sw
from transformer_model.benchmark_v1 import _atomic_json, _atomic_npz


class ProofV2Tests(TestCase):
    def make_tree(self, temp):
        root = Path(temp) / 'sweep'
        root.mkdir()
        original = Path(temp) / 'base_source'
        (original / 'spatial_chunks').mkdir(parents=True)
        images = Path(temp) / 'images'
        images.mkdir()
        ids = ['a', 'b', 'c', 'd']
        for i, stim in enumerate(ids):
            Image.new('RGB', (3,3), (10+i,20,30)).save(images / f'{stim}.png')
        base = dict(schema='zwm-papale-mua-exact-full-tokens-v1',
                    layer=sw.LAYERS[3], layer_index=3, width=8,
                    chunk_size=2, train_ids=ids[:3], test_ids=ids[3:],
                    images={k: [f'{k}.png',1,1] for k in ids},
                    source_config={'model': {'backbone': {'model_ref': 'fake', 'repo_root': '/fake'}},
                                   'data': {'image_root': str(images)}})
        _atomic_json(original / 'protocol.json', base)
        for start, names in ((0, ids[:2]), (2, ids[2:])):
            feats = np.array([[3. + .1*ids.index(x)]*8 for x in names], dtype=np.float32)
            _atomic_npz(original / 'spatial_chunks' / f'{start:07d}.npz',
                        stimulus_ids=np.asarray(names), features=feats)
        frozen = dict(schema=sw.SCHEMA, root=str(root.resolve()),
                      layers=list(sw.LAYERS), active_layers=list(sw.SWEEP_LAYERS),
                      extract_shards=2, base_source=str(original),
                      base_gram=str(Path(temp) / 'gram'),
                      base_tracked=str(Path(temp) / 'tracked'),
                      base_protocol_sha256=sw.sha256_file(str(original/'protocol.json')))
        _atomic_json(root/'sweep_protocol.json', frozen)
        for layer in sw.SWEEP_LAYERS:
            source, _, _ = sw.layer_dirs(root, layer, frozen)
            source.mkdir(parents=True)
            _atomic_json(source/'protocol.json',
                         dict(base, layer=sw.LAYERS[layer], layer_index=layer))
        return root, frozen

    @staticmethod
    def features(image, layer):
        r = np.asarray(image)[0, 0, 0]
        return np.full((1,8), layer+.1*(int(r)-10), dtype=np.float32)

    def test_scale_free_diagnostic(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(16,32)).astype(np.float32)
        same = sw._cross_hardware_metrics(x, x)
        self.assertEqual(same['historical_pair_ratio_max'], 0.)
        self.assertAlmostEqual(same['historical_min_image_cosine'], 1, places=12)
        y = x + 1e-3
        near = sw._cross_hardware_metrics(x, y)
        far = sw._cross_hardware_metrics(x, x[::-1])
        self.assertGreater(near['historical_pair_ratio_max'], 0)
        self.assertLess(near['historical_pair_ratio_max'], far['historical_pair_ratio_max'])
        self.assertGreater(near['historical_min_image_cosine'], far['historical_min_image_cosine'])
        with self.assertRaisesRegex(ValueError, 'zero inter-image distance'):
            sw._cross_hardware_metrics(np.ones((4,8)), np.ones((4,8))*1.001)

    def test_full_diagnose_policy_proof_and_resume(self):
        with TemporaryDirectory() as temp:
            root, frozen = self.make_tree(temp)
            calls = []
            class Single:
                def __init__(self,*args,**kwargs): pass
                def extract(self,image):
                    calls.append('single')
                    return ProofV2Tests.features(image, 3)
                def close(self): pass
            class Bank:
                def __init__(self,*args,**kwargs): pass
                def extract(self,image):
                    calls.append('bank')
                    return [ProofV2Tests.features(image, i) for i in range(12)]
                def close(self): pass
            def hardware():
                return dict(host='fake',pbs_jobid='test',
                            torch_version='2.8',cuda_version='12.8',gpu_model='L40S')
            with mock.patch('transformer_model.backbones.ZWMFeatures',Single), \
                 mock.patch('transformer_model.backbones.ZWMLayerBank',Bank), \
                 mock.patch.object(sw,'_hardware',side_effect=hardware):
                with self.assertRaises(FileNotFoundError):
                    sw.verify_equivalence(root)
                for shard in range(2):
                    sw.diagnose_shard(root, shard_index=shard)
                sw.set_policy(root,max_ratio=.1,min_cosine=.99)
                for shard in range(2):
                    sw.diagnose_shard(root,shard_index=shard,create_proof=True)
                sw.verify_equivalence(root)

                # Shard 1 complete from a prior run. Proof must not create/modify any feature chunk.
                for layer in sw.SWEEP_LAYERS:
                    source,_,_=sw.layer_dirs(root,layer,frozen)
                    _atomic_npz(source/'spatial_chunks'/'0000002.npz',
                                stimulus_ids=np.asarray(['c','d']),
                                features=np.array([[layer+.2]*8,[layer+.3]*8],dtype=np.float32))
                source,_,_=sw.layer_dirs(root,0,frozen)
                existing=source/'spatial_chunks'/'0000002.npz'
                hash_before=sw.sha256_file(str(existing))
                bank_calls_before=calls.count('bank')
                sw.extract(root, shard_index=1)
                self.assertEqual(calls.count('bank'), bank_calls_before)
                self.assertEqual(sw.sha256_file(str(existing)),hash_before)

                sw.extract(root, shard_index=0)
                self.assertTrue((source/'spatial_chunks'/'0000000.npz').is_file())
                self.assertTrue((root/'extraction_provenance_v2'/'shard_0.json').is_file())
                self.assertFalse((root/'extraction_provenance_v2'/'shard_1.json').exists())
                sw.extract(root,shard_index=0)
                sw.extract(root,shard_index=1)
                self.assertEqual(sw.sha256_file(str(existing)),hash_before)
                sw.verify_equivalence(root)
                self.assertTrue((root/'bank_layer3_equivalence'/'shard_0.v2.json').is_file())

    def test_unstable_repeat_and_bank_bug_fail_calibration(self):
        with TemporaryDirectory() as temp:
            root,_ = self.make_tree(temp)
            class BadSingle:
                calls = 0
                def __init__(self,*args,**kwargs): pass
                def extract(self,image):
                    BadSingle.calls += 1
                    return ProofV2Tests.features(image,3) + ((BadSingle.calls % 2)*.01)
                def close(self): pass
            class Bank:
                def __init__(self,*args,**kwargs): pass
                def extract(self,image):
                    return [ProofV2Tests.features(image,i) for i in range(12)]
                def close(self): pass
            with mock.patch('transformer_model.backbones.ZWMFeatures',BadSingle), \
                 mock.patch('transformer_model.backbones.ZWMLayerBank',Bank), \
                 mock.patch.object(sw,'_hardware', return_value=dict(
                     gpu_model='mockGPU',torch_version='2.x',cuda_version='12.x',pbs_jobid='job')):
                sw.diagnose_shard(root,shard_index=0)
                self.assertFalse(json.loads((root/'bank_layer3_equivalence'/
                                                'diagnostic_shard_0.v2.json').read_text())['single_repeat_bitwise'])
                with self.assertRaises((ValueError, FileNotFoundError)):
                    sw.set_policy(root,max_ratio=.1,min_cosine=.9)

    def test_existing_v1_marker_not_accepted(self):
        with TemporaryDirectory() as temp:
            root,fr=self.make_tree(temp)
            proof = root/'bank_layer3_equivalence'/'shard_0.json'
            proof.parent.mkdir()
            _atomic_json(proof, {'schema':'zwm-bank-single-hook-bitwise-v1'})
            self.assertFalse((proof.parent/'shard_0.v2.json').is_file())
            with self.assertRaises(FileNotFoundError):
                sw.verify_equivalence(root)

if __name__ == '__main__':
    unittest.main()
