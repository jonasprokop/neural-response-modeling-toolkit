"""Regression checks for the RTX/A100 streamed exact spatial Gram."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from transformer_model.benchmark_spatial_streamed import (
    _assemble, _batches, _selected_rows, compute, validate)


def _frozen_source(root):
    source = root/'source'
    (source/'spatial_chunks').mkdir(parents=True)
    train_ids = [f'train:{i}' for i in range(1,8)]
    test_ids = [f'test:{i}' for i in range(1,4)]
    protocol = dict(train_ids=train_ids,test_ids=test_ids,
                    width=9,chunk_size=3)
    rng = np.random.default_rng(42)
    features = rng.normal(size=(10,9)).astype(np.float32)
    all_ids = train_ids+test_ids
    for start in range(0,len(all_ids),3):
        np.savez_compressed(source/'spatial_chunks'/f'{start:07d}.npz',
                            stimulus_ids=np.asarray(all_ids[start:start+3]),
                            features=features[start:start+3])
    (source/'protocol.json').write_text(json.dumps(protocol,sort_keys=True))
    return source,protocol,features


class StreamedSpatialTests(unittest.TestCase):
    def test_row_slices_across_training_test_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            source,protocol,features = _frozen_source(Path(temp))
            rows = [(offset,data.copy()) for offset,data in
                    _batches(protocol,source,5,10,2)]
            self.assertEqual([offset for offset,_ in rows],[5,7,9])
            np.testing.assert_array_equal(
                np.concatenate([data for _,data in rows]),
                features[5:10])
            npy=Path(temp)/'raw.npy'
            np.save(npy,features)
            cache=np.load(npy,mmap_mode='r')
            staged=[(i,x.copy()) for i,x in _batches(protocol,cache,5,10,2)]
            np.testing.assert_array_equal(
                np.concatenate([data for _,data in staged]),features[5:10])
            np.testing.assert_array_equal(
                _selected_rows(protocol,source,np.array([0,5,7,9])),
                features[[0,5,7,9]])

    def test_assemble_symmetric_upper_panels(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/'exact'
            parts=folder/'parts'
            parts.mkdir(parents=True)
            protocol=dict(train_ids=list(range(5)),test_ids=list(range(2)))
            k=np.arange(25,dtype=np.float64).reshape(5,5)
            k=k+k.T
            for first in (0,2,4):
                last=min(first+2,5)
                np.save(parts/f'train_{first:06d}_{last:06d}.npy',
                        k[first:last,first:])
            cross=np.arange(10,dtype=np.float64).reshape(2,5)
            np.save(parts/'test.npy',cross)
            _assemble(folder,protocol,panel_rows=2)
            np.testing.assert_array_equal(np.load(folder/'gram_train.npy'),k)
            np.testing.assert_array_equal(np.load(folder/'gram_test.npy'),cross)

    def test_cpu_streamed_matches_direct_double_centered_gram(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest('PyTorch not installed in the test runtime')
        with tempfile.TemporaryDirectory() as temp:
            source,protocol,features = _frozen_source(Path(temp))
            target=Path(temp)/'streamed'
            scratch=Path(temp)/'scratch/features.npy'
            compute(protocol,source,target,panel_rows=3,batch_rows=2,
                    feature_tile=4,device='cpu',max_panels=1,
                    stage_path=scratch)
            self.assertTrue(scratch.exists())
            self.assertFalse((target/'exact/gram_manifest.json').exists())
            pilot=(target/'exact/parts/train_000000_000003.npy')
            self.assertTrue(pilot.exists())
            first=pilot.stat().st_mtime_ns
            compute(protocol,source,target,panel_rows=3,batch_rows=2,
                    feature_tile=4,device='cpu',stage_path=scratch)
            mean=features[:7].astype(np.float64).mean(axis=0)
            x=features.astype(np.float64)-mean
            expected_train=x[:7]@x[:7].T
            expected_test=x[7:]@x[:7].T
            root=target/'exact'
            np.testing.assert_allclose(np.load(root/'gram_train.npy'),
                                       expected_train,rtol=2e-13,atol=2e-13)
            np.testing.assert_allclose(np.load(root/'gram_test.npy'),
                                       expected_test,rtol=2e-13,atol=2e-13)
            metrics=validate(protocol,source,target,sample_rows=4)
            self.assertLess(metrics['direct_relative_max'],1e-12)
            self.assertEqual(first,pilot.stat().st_mtime_ns)
            compute(protocol,source,target,panel_rows=3,batch_rows=2,
                    feature_tile=4,device='cpu')
            self.assertEqual(first,(root/'parts/train_000000_000003.npy').stat().st_mtime_ns)
            with self.assertRaisesRegex(ValueError,'different streaming settings'):
                compute(protocol,source,target,panel_rows=2,batch_rows=2,
                        feature_tile=4,device='cpu')


if __name__ == '__main__':
    unittest.main()
