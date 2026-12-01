"""Frozen stimulus mapping and sub-Gram algebra for tracked-neuron fitting."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import Ridge

from transformer_model.benchmark_spatial_tracked import (
    _assign_shards, _atomic_json, _atomic_npz, _group_layout,
    _fit_group, _read_subgram, _recenter_numpy, _restored,
    _select_train_gram,
)


class TrackedSpatialTests(unittest.TestCase):
    def test_group_by_observation_mask_and_align_by_stimulus_identity(self):
        # Two animals, same images, interleaved presentations.  Each neuron
        # sees a stimulus once; apparent duplicate IDs are cross-animal only.
        gram_ids = ['train:1','train:10','train:2','train:3']
        rows = np.array(['train:3','train:1','train:2','train:10',
                         'train:1','train:10','train:3','train:2'])
        mask = np.array([
            [1,1,0,0], [1,1,0,0], [0,0,0,0], [1,1,0,0],
            [0,0,1,0], [0,0,1,1], [0,0,1,1], [0,0,0,1],
        ],dtype=bool)
        groups = _group_layout(rows,mask,gram_ids)
        self.assertEqual(len(groups),3)
        np.testing.assert_array_equal(groups[0]['neurons'],[0,1])
        np.testing.assert_array_equal(groups[0]['train_indices'],[0,1,3])
        np.testing.assert_array_equal(groups[0]['response_rows'],[1,3,0])
        np.testing.assert_array_equal(groups[1]['neurons'],[2])
        np.testing.assert_array_equal(groups[1]['train_indices'],[0,1,3])
        np.testing.assert_array_equal(groups[1]['response_rows'],[4,5,6])
        np.testing.assert_array_equal(groups[2]['neurons'],[3])
        np.testing.assert_array_equal(groups[2]['train_indices'],[1,2,3])
        np.testing.assert_array_equal(groups[2]['response_rows'],[5,7,6])

    def test_duplicate_within_neuron_rejected_without_aggregation(self):
        with self.assertRaisesRegex(ValueError,'Multiple training presentations'):
            _group_layout(['train:1','train:1','train:2'],
                          np.ones((3,1),dtype=bool),['train:1','train:2'])

    def test_identity_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError,'identities differ'):
            _group_layout(['train:1','train:3'],np.ones((2,1),dtype=bool),
                          ['train:1','train:2'])

    def test_subset_centering_matches_direct_feature_centering_and_ridge(self):
        rng = np.random.default_rng(42)
        features = rng.normal(size=(22,36))+300.0
        test = rng.normal(size=(6,36))+300.0
        global_mean = features.mean(axis=0)
        x0 = features-global_mean
        z0 = test-global_mean
        gram = x0@x0.T
        cross = z0@x0.T
        selected = np.array([0,2,3,7,11,18,19],dtype=int)
        y = rng.normal(size=(len(selected),3))
        k_sub = _read_subgram(gram,selected,row_block=3)
        k_centered, cross_centered = _recenter_numpy(k_sub,cross[:,selected])
        x = features[selected]
        xm = x-x.mean(axis=0)
        zm = test-x.mean(axis=0)
        np.testing.assert_allclose(k_centered,xm@xm.T,rtol=1e-11,atol=1e-10)
        np.testing.assert_allclose(cross_centered,zm@xm.T,rtol=1e-11,atol=1e-10)
        np.testing.assert_allclose(k_centered.sum(axis=0),0,atol=1e-10)
        for alpha in (1e-3,0.5,50.):
            dual = np.linalg.solve(k_centered+alpha*np.eye(len(selected)),
                                   y-y.mean(axis=0))
            predicted = cross_centered@dual+y.mean(axis=0)
            expected = Ridge(alpha=alpha).fit(x,y).predict(test)
            np.testing.assert_allclose(predicted,expected,rtol=1e-9,atol=1e-9)

    def test_shard_cost_balancing_deterministic(self):
        groups = [dict(index=i,n_images=n) for i,n in enumerate(
            (1000,900,800,400,300,200,100,60,30))]
        assignments, work = _assign_shards(groups,3)
        self.assertEqual(assignments,_assign_shards(groups,3)[0])
        self.assertEqual(set(assignments),set(range(len(groups))))
        self.assertEqual(sum(work),sum(g['n_images']**3 for g in groups))
        self.assertLess(max(work)/min(work),2.0)

    def test_node_local_gram_preserves_canonical_identity(self):
        kernel = np.arange(100,dtype=np.float64).reshape((10,10))
        with tempfile.TemporaryDirectory() as temp:
            canonical_path = Path(temp)/'canonical.npy'
            staged_path = Path(temp)/'staged.npy'
            np.save(canonical_path,kernel)
            np.save(staged_path,kernel)
            canonical = np.load(canonical_path,mmap_mode='r')
            local = _select_train_gram(canonical,staged_path)
            np.testing.assert_array_equal(_read_subgram(local,[0,3,7]),
                                          kernel[np.ix_([0,3,7],[0,3,7])])
            self.assertIs(_select_train_gram(canonical,None),canonical)

            altered = kernel.copy()
            altered[-1,-1] += 1
            np.save(staged_path,altered)
            with self.assertRaisesRegex(ValueError,'differs'):
                _select_train_gram(canonical,staged_path)

            np.save(staged_path,kernel[:9,:9])
            with self.assertRaisesRegex(ValueError,'shape/dtype'):
                _select_train_gram(canonical,staged_path)

    def test_checkpoint_resume_validates_neuron_alignment_and_protocol(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'groups/0000.npz'
            group = dict(neurons=np.array([0,3],dtype=np.int32),
                         train_indices=np.array([1,4,6],dtype=np.int32),
                         n_images=3,signature='signature')
            values = dict(protocol_sha256='protocol',signature='signature',
                          neurons=group['neurons'],
                          train_indices=group['train_indices'],
                          alpha=np.array([1e-3,1.]),dual=np.ones((3,2)),
                          response_mean=np.array([0.3,1.1]),
                          test_prediction=np.ones((4,2)),
                          subgram_column_mean=np.zeros(3),
                          subgram_grand_mean=np.array(0.))
            _atomic_npz(path,**values)
            prediction = _restored(path,group,'protocol',n_test=4)
            np.testing.assert_allclose(prediction,1.)
            self.assertIsNone(_restored(path.with_name('missing.npz'),group,
                                        'protocol',n_test=4))
            with self.assertRaisesRegex(ValueError,'Stale'):
                _restored(path,group,'different-protocol',n_test=4)
            with self.assertRaisesRegex(ValueError,'Stale'):
                _restored(path,dict(group,train_indices=np.array([1,4,7])),
                          'protocol',n_test=4)
            _atomic_json(Path(temp)/'manifest.json',dict(groups=1))
            self.assertEqual((Path(temp)/'manifest.json').read_text().count('groups'),1)

    def test_gpu_group_fit_matches_sklearn_on_real_cuda_when_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch not installed')
        if not torch.cuda.is_available():
            self.skipTest('Requires a real CUDA GPU')
        from sklearn.linear_model import RidgeCV

        rng = np.random.default_rng(128)
        features = rng.normal(size=(27,38)).astype(np.float64)+200
        test = rng.normal(size=(5,38)).astype(np.float64)+200
        centered = features-features.mean(axis=0)
        kernel = centered@centered.T
        cross = (test-features.mean(axis=0))@centered.T
        selected = np.array([0,2,4,5,7,9,10,12,15,20,23,25],dtype=np.int32)
        response = features @ rng.normal(size=(38,2)) + rng.normal(
            scale=1.3,size=(27,2))
        group = dict(index=0,train_indices=selected,
                     response_rows=selected,neurons=np.array([0,1]),
                     n_images=len(selected),signature='synthetic')
        bundle = SimpleNamespace(full=SimpleNamespace(responses=response))
        alphas = np.logspace(-3,4,8)
        values = _fit_group(group,bundle,kernel,cross,alphas=alphas,
                            device=torch.device('cuda:0'),frozen_sha='synthetic')
        reference = RidgeCV(alphas=alphas,alpha_per_target=True,
                            gcv_mode='eigen').fit(features[selected],response[selected])
        np.testing.assert_array_equal(values['alpha'],reference.alpha_)
        np.testing.assert_allclose(values['test_prediction'],reference.predict(test),
                                   atol=1e-7,rtol=1e-7)


if __name__ == '__main__':
    unittest.main()
