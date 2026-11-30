"""Mathematical and source-integrity checks for the no-reduction GPU probe."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge, RidgeCV

from transformer_model.benchmark_spatial_exact import (
    _loocv_select_numpy, _source_function, _atomic_npy, _score_original,
    _chunk_spec, _read_chunk)


class ExactSpatialRidgeTests(unittest.TestCase):
    def test_full_precision_chunk_order_and_no_float16_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            protocol=dict(train_ids=['train:1','train:2','train:3','train:4'],
                          test_ids=['test:1','test:2'],chunk_size=4)
            self.assertEqual(list(_chunk_spec(protocol)),[
                (0,protocol['train_ids']),(4,protocol['test_ids'])])
            path=Path(temp)/'features.npz'
            x=np.random.default_rng(0).normal(size=(4,7)).astype(np.float32)
            np.savez_compressed(path,stimulus_ids=np.asarray(protocol['train_ids']),
                                features=x)
            np.testing.assert_array_equal(_read_chunk(path,protocol['train_ids'],7),x)
            np.savez_compressed(path,stimulus_ids=np.asarray(protocol['train_ids']),
                                features=x.astype(np.float16))
            with self.assertRaisesRegex(ValueError,'Corrupt'):
                _read_chunk(path,protocol['train_ids'],7)

    def test_per_channel_gcv_loo_is_identical_to_sklearn_ridgecv(self):
        for seed, dimensions in ((11, 48), (12, 8)):
            rng = np.random.default_rng(seed)
            x = rng.standard_normal((32, dimensions))
            xt = rng.standard_normal((7, dimensions))
            y = x @ rng.standard_normal((dimensions, 4)) + rng.normal(
                scale=1.7, size=(32, 4))
            alphas = np.logspace(-3, 4, 8)
            center = x.mean(axis=0)
            kernel = (x-center) @ (x-center).T
            values, vectors = np.linalg.eigh(kernel)
            chosen = _loocv_select_numpy(values, vectors, y, alphas)
            expected = RidgeCV(alphas=alphas, alpha_per_target=True,
                               store_cv_results=True)
            expected.fit(x, y)
            np.testing.assert_allclose(chosen, expected.alpha_)
            ym = y.mean(axis=0)
            uy = vectors.T @ (y-ym)
            dual = vectors @ (uy/(np.maximum(values,0)[:,None]+chosen[None,:]))
            predicted = ((xt-center) @ (x-center).T) @ dual + ym
            np.testing.assert_allclose(predicted, expected.predict(xt),
                                       atol=1e-8, rtol=1e-8)

    def test_gpu_eigen_gcv_matches_sklearn_19(self):
        """Exercise the CUDA implementation, not just its NumPy analogue.

        sklearn 1.9 changed its intercept correction; older sklearn releases
        intentionally use a different numerical formula for tiny alphas.
        """
        import sklearn
        if tuple(map(int,sklearn.__version__.split('.')[:2])) < (1,9):
            self.skipTest('Reference requires sklearn >= 1.9 eigen-GCV')
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch is not installed')
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required to exercise _loocv_select_gpu')
        from transformer_model.benchmark_spatial_exact import _loocv_select_gpu

        alphas = np.logspace(-10,10,21)
        for seed, variant in ((11,'overparameterized'),(12,'low_rank'),
                              (13,'duplicate_rows')):
            with self.subTest(variant=variant):
                rng = np.random.default_rng(seed)
                x = rng.normal(size=(32,80))
                if variant == 'low_rank':
                    x = np.tile(x[:,:5],(1,16))
                if variant == 'duplicate_rows':
                    x[-4:] = x[:4]
                y = x @ rng.normal(size=(x.shape[1],4))
                y += rng.normal(scale=0.03,size=y.shape)
                centered = x-x.mean(axis=0)
                kernel = torch.from_numpy(centered@centered.T).to('cuda')
                eigenvalues,eigenvectors = torch.linalg.eigh(kernel)
                chosen,uy,_ = _loocv_select_gpu(
                    eigenvalues,eigenvectors,
                    torch.from_numpy(y).to('cuda'),alphas)
                expected = RidgeCV(alphas=alphas,alpha_per_target=True,
                                   gcv_mode='eigen').fit(x,y)
                np.testing.assert_array_equal(chosen.cpu().numpy(),expected.alpha_)
                selected = chosen.cpu().numpy()
                coefficient = eigenvectors @ (
                    uy/(eigenvalues[:,None]+chosen[None,:]))
                xt = rng.normal(size=(8,x.shape[1]))
                predictions = (((xt-x.mean(0))@centered.T) @
                               coefficient.cpu().numpy()+y.mean(0))
                np.testing.assert_allclose(predictions,expected.predict(xt),
                                           atol=1e-7,rtol=1e-7)

    def test_gpu_eigen_gcv_against_literal_leave_one_out(self):
        """CUDA check without assuming a particular installed sklearn version."""
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch is not installed')
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required to exercise _loocv_select_gpu')
        from transformer_model.benchmark_spatial_exact import _loocv_select_gpu

        rng = np.random.default_rng(952)
        x = rng.normal(size=(15,30))
        y = x @ rng.normal(size=(30,3))+rng.normal(scale=.3,size=(15,3))
        alphas = np.logspace(-4,4,9)
        centered = x-x.mean(0)
        values,vectors = torch.linalg.eigh(
            torch.from_numpy(centered@centered.T).to('cuda'))
        selected,uy,_ = _loocv_select_gpu(
            values,vectors,torch.from_numpy(y).to('cuda'),alphas)

        direct_errors = []
        for alpha in alphas:
            pred = np.stack([
                Ridge(alpha=float(alpha)).fit(
                    np.delete(x,i,axis=0),np.delete(y,i,axis=0)
                ).predict(x[i:i+1])[0]
                for i in range(len(x))
            ])
            direct_errors.append(((pred-y)**2).mean(axis=0))
        np.testing.assert_array_equal(
            selected.cpu().numpy(),
            alphas[np.asarray(direct_errors).argmin(axis=0)])

        xt = rng.normal(size=(5,x.shape[1]))
        dual = vectors @ (uy/(values[:,None]+selected[None,:]))
        prediction = ((xt-x.mean(0))@centered.T)@dual.cpu().numpy()+y.mean(0)
        ref = np.column_stack([
            Ridge(alpha=float(selected[i].item())).fit(x,y[:,i]).predict(xt)
            for i in range(y.shape[1])
        ])
        np.testing.assert_allclose(prediction,ref,atol=1e-7,rtol=1e-7)

    def test_original_function_is_loaded_without_executing_module_imports(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)/'original.py'
            source.write_text('import a_nonexistent_module\n'
                              'def pearson_correlation_scorer(a, b):\n'
                              '    return float(np.sum(a*b))\n')
            fn = _source_function(source, 'pearson_correlation_scorer')
            self.assertEqual(fn(np.array([1.,2.]), np.array([3.,4.])),11.)

    def test_atomic_gram_file_preserves_double_precision(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'exact/gram_train.npy'
            expected = np.arange(12,dtype=np.float64).reshape(3,4)
            _atomic_npy(path,expected)
            np.testing.assert_array_equal(np.load(path),expected)
            self.assertEqual(np.load(path).dtype,np.float64)

    def test_original_ceiling_floors_negative_reliability_instead_of_excluding(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)
            (source/'half.py').write_text(
                'def split_half_consistency(data, n_splits=50, rng=None):\n'
                '    return np.full(data.shape[-1], -0.3)\n')
            (source/'scorer.py').write_text(
                'def pearson_correlation_scorer(y_true, y_pred):\n'
                '    return 0.2\n')
            response = np.broadcast_to(np.arange(100,dtype=np.float64)[:,None],
                                       (100,1024)).copy()
            rep = np.broadcast_to(response,(30,100,1024)).copy()
            scores = _score_original({},pred=response,
                                     targets=response,reps=rep,
                                     source_paths=dict(split_half=source/'half.py',
                                                       scorer=source/'scorer.py'))
            self.assertEqual(scores['noise_corrected_pearson'].shape,(1024,))
            self.assertTrue(np.all(scores['noise_ceiling']==1.e-6))
            np.testing.assert_allclose(scores['noise_corrected_pearson'],200000.)

    def test_original_ceiling_uses_first_assembly_rng_draw(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)
            (source/'half.py').write_text(
                'def split_half_consistency(data, n_splits=50, rng=None):\n'
                '    return np.full(data.shape[-1], rng.random_sample())\n')
            (source/'scorer.py').write_text(
                'def pearson_correlation_scorer(y_true, y_pred):\n'
                '    return 0.5\n')
            target = np.broadcast_to(np.arange(100,dtype=float)[:,None],
                                     (100,1024)).copy()
            reps = np.broadcast_to(target,(30,100,1024))
            scores = _score_original({},pred=target,targets=target,reps=reps,
                                     source_paths=dict(split_half=source/'half.py',
                                                       scorer=source/'scorer.py'))
            first,second = np.random.RandomState(42).random_sample(2)
            np.testing.assert_allclose(scores['split_half_reliability'][:512],first)
            np.testing.assert_allclose(scores['split_half_reliability'][512:],second)


if __name__=='__main__':
    unittest.main()
