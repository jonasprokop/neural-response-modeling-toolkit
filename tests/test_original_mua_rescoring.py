"""Independent checks of the original BBScore, input mapping and saved model replay."""
import ast
import os
import unittest
from pathlib import Path

import numpy as np

from evaluation.bbscore_original_mua import (
    dense_mua_from_presentations, original_mua_split_half, original_mua_bbscore)
from evaluation.mua_input_formats import flatten_zwm_mua
from evaluation.evaluation_protocols import bbscore_pearson_scorer


def reference_split(data, n_splits, rng):
    """Independent transcription of upstream bbscore_public/data/utils.py."""
    n_trials, n_conditions, n_units = data.shape
    scores = np.zeros((n_splits, n_units), dtype=np.float64)
    half = n_trials // 2
    for s in range(n_splits):
        idx = rng.permutation(n_trials)
        s1 = data[idx[:half]].mean(axis=0)
        s2 = data[idx[half:]].mean(axis=0)
        mu1 = s1.mean(axis=0)
        mu2 = s2.mean(axis=0)
        c1, c2 = s1 - mu1[np.newaxis, :], s2 - mu2[np.newaxis, :]
        num = np.sum(c1*c2, axis=0)
        denom = np.sqrt(np.sum(c1*c1, axis=0)*np.sum(c2*c2, axis=0))
        corr = np.nan_to_num(num/denom)
        scores[s] = 2*corr/(1+corr)
    return scores.mean(axis=0)


class OriginalMuaTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(70)
        self.reps = (rng.normal(size=(6, 12, 8)) +
                     rng.normal(size=(1, 12, 8)))
        self.groups = np.asarray(['F']*4 + ['N']*4)
        self.p1 = self.reps.mean(axis=0) + rng.normal(size=(12, 8))*.2
        self.p2 = self.reps.mean(axis=0) + rng.normal(size=(12, 8))*.5
        self.y = self.reps.transpose(1, 0, 2).reshape(72, 8)
        self.img = np.repeat(np.arange(12), 6)
        self.repeat_index = np.tile(np.arange(6), 12)
        self.mask = np.ones_like(self.y, bool)

    def test_upstream_split_half_f_then_n_single_rng(self):
        rng = np.random.RandomState(42)
        expected = np.concatenate((
            reference_split(self.reps[:, :, :4], 13, rng),
            reference_split(self.reps[:, :, 4:], 13, rng)))
        actual = original_mua_split_half(self.reps, self.groups, splits=13, seed=42)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-15)
        # If both animals incorrectly restart RNG at 42, result changes.
        first = reference_split(self.reps[:, :, 4:], 13, np.random.RandomState(42))
        self.assertGreater(np.max(np.abs(actual[4:] - first)), 1e-4)

    def test_dense_reconstruction_survives_row_permutation(self):
        base_p = np.repeat(self.p1, 6, axis=0)
        rng = np.random.default_rng(100)
        order = rng.permutation(len(self.y))
        pred, reps, ids = dense_mua_from_presentations(
            base_p[order], self.y[order], self.mask[order],
            self.img[order], self.repeat_index[order], self.groups, strict=False)
        np.testing.assert_array_equal(reps, self.reps)
        np.testing.assert_allclose(pred, self.p1, rtol=0, atol=1e-15)
        np.testing.assert_array_equal(ids, np.arange(12))

    def test_different_model_same_data_same_ceiling(self):
        s1 = original_mua_bbscore(self.p1, self.reps, self.groups, splits=11)
        s2 = original_mua_bbscore(self.p2, self.reps, self.groups, splits=11)
        np.testing.assert_array_equal(s1['bbscore_clipped_ceiling'], s2['bbscore_clipped_ceiling'])
        expected = np.array([bbscore_pearson_scorer(self.reps.mean(0)[:, i], self.p1[:, i])
                             for i in range(8)])
        np.testing.assert_allclose(s1['bbscore_transformed_pearson'], expected)

    def test_sinz_separate_animal_rows_reconstruct_original_repetitions(self):
        rows = len(self.y)
        yy = np.zeros((2 * rows, 8), dtype=np.float64)
        pp = np.zeros_like(yy)
        mm = np.zeros_like(yy, dtype=bool)
        yy[:rows, :4], yy[rows:, 4:] = self.y[:, :4], self.y[:, 4:]
        pp[:rows, :4] = np.repeat(self.p1[:, :4], 6, axis=0)
        pp[rows:, 4:] = np.repeat(self.p1[:, 4:], 6, axis=0)
        mm[:rows, :4], mm[rows:, 4:] = True, True
        img = np.tile(self.img, 2)
        repeat = np.tile(self.repeat_index, 2)
        order = np.random.default_rng(4).permutation(2 * rows)
        pred, response, ids = dense_mua_from_presentations(
            pp[order], yy[order], mm[order], img[order], repeat[order],
            self.groups, strict=False)
        np.testing.assert_array_equal(response, self.reps)
        np.testing.assert_allclose(pred, self.p1, atol=1e-15, rtol=0)
        np.testing.assert_array_equal(ids, np.arange(12))

    def test_missing_and_duplicate_repeat_fail_hard(self):
        bad = self.repeat_index.copy()
        bad[1] = 0
        with self.assertRaisesRegex(ValueError, 'indexing disagrees'):
            dense_mua_from_presentations(np.repeat(self.p1, 6, axis=0),
                                         self.y, self.mask, self.img, bad,
                                         self.groups, strict=False)
        partial = self.mask.copy()
        partial[2, 0] = False
        with self.assertRaisesRegex(ValueError, 'Partly observed'):
            dense_mua_from_presentations(np.repeat(self.p1, 6, axis=0),
                                         self.y, partial, self.img,
                                         self.repeat_index, self.groups, strict=False)

    def test_original_mua_strict_shape_gate(self):
        with self.assertRaisesRegex(ValueError, '512 F and 512 N'):
            dense_mua_from_presentations(np.repeat(self.p1, 6, axis=0),
                                         self.y, self.mask, self.img,
                                         self.repeat_index, self.groups)

    def test_zmodel_saved_predictions_adapt_without_retraining(self):
        rng = np.random.default_rng(9)
        reps = rng.normal(size=(30, 100, 1024)).astype('float32')
        p = reps.mean(0) * .9
        class NPZ:
            files = ('response_repetitions', 'response', 'prediction', 'stimulus_ids')
            def __getitem__(self, key):
                return {'response_repetitions': reps, 'response': reps.mean(0),
                        'prediction': p, 'stimulus_ids': np.arange(100)}[key]
        flat = flatten_zwm_mua(NPZ())
        self.assertEqual(flat['prediction'].shape, (3000, 1024))
        self.assertEqual(flat['mask'].shape, (3000, 1024))
        np.testing.assert_array_equal(flat['response'].reshape(100, 30, 1024).transpose(1,0,2), reps)
        np.testing.assert_array_equal(flat['repeat_index'][:30], np.arange(30))

    def test_scoring_pipeline_overrides_only_bbscore_for_mua(self):
        from unittest.mock import patch
        from evaluation.evaluation_protocols import score_protocols
        p = np.repeat(self.p1, 6, axis=0)
        old = score_protocols(p, self.y, self.mask, self.img, splits=3)
        from evaluation import bbscore_original_mua as mod
        original = mod.dense_mua_from_presentations
        def relaxed(*args, **kwargs):
            kwargs['strict'] = False
            return original(*args, **kwargs)
        with patch.object(mod, 'dense_mua_from_presentations', side_effect=relaxed):
            new = score_protocols(p, self.y, self.mask, self.img, splits=3,
                                  repeat_index=self.repeat_index, groups=self.groups,
                                  bbscore_protocol='original_mua')
        self.assertEqual(str(new['bbscore_protocol']), 'original_mua')
        np.testing.assert_array_equal(new['cadena_feve'], old['cadena_feve'])
        np.testing.assert_array_equal(new['sinz_corr_to_average'], old['sinz_corr_to_average'])
        expected = original_mua_bbscore(self.p1, self.reps, self.groups, splits=3)
        np.testing.assert_allclose(new['bbscore_noise_corrected'],
                                   expected['bbscore_noise_corrected'], rtol=1e-12)

    def test_exact_upstream_function_when_available(self):
        source = os.environ.get('BBSCORE_ROOT')
        if source is None:
            self.skipTest('Set BBSCORE_ROOT to validate against the installed upstream checkout')
        tree = ast.parse((Path(source)/'data/utils.py').read_text())
        node, = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name == 'split_half_consistency']
        namespace = {'np': np}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                     'upstream', 'exec'), namespace)
        rng = np.random.RandomState(42)
        expected = np.concatenate((
            namespace['split_half_consistency'](self.reps[:, :, :4], n_splits=13, rng=rng),
            namespace['split_half_consistency'](self.reps[:, :, 4:], n_splits=13, rng=rng)))
        np.testing.assert_allclose(
            original_mua_split_half(self.reps, self.groups, splits=13), expected,
            rtol=0, atol=2e-15)


if __name__ == '__main__':
    unittest.main()

class SinzCorrelationCoverageTests(unittest.TestCase):
    def test_sinz_uses_all_observed_images_even_when_single_repeat(self):
        from evaluation.evaluation_protocols import score_protocols
        rng = np.random.default_rng(42)
        images = np.repeat(np.arange(21), 3)
        target = rng.normal(size=(len(images), 1))
        pred = target.copy()
        mask = np.ones_like(target, dtype=bool)
        # Only one repeat for one image; it must still count in Sinz correlation.
        mask[np.flatnonzero(images == 7)[1:], 0] = False
        result = score_protocols(pred, target, mask, images, splits=2)
        self.assertAlmostEqual(result['sinz_corr_to_average'][0], 1.0, places=12)
        # FEVE uses only fully repeated images; this is a distinct image set.
        self.assertEqual(result['n_repeated_images'][0], 20)
