"""Regression: trial identity, not saved row position, defines shared splits."""
import unittest
import numpy as np

from evaluation.evaluation_protocols import score_protocols
from evaluation.compare_evaluations import resolve_bbscore_protocol, summarize_protocols


def make_data(seed=10):
    rng = np.random.default_rng(seed)
    n_images, n_repeats = 25, 8
    signal = rng.normal(size=n_images)
    drift = np.linspace(-1.5, 1.5, n_repeats)
    y = np.array([signal[i] + drift + .2*rng.normal(size=n_repeats)
                  for i in range(n_images)]).reshape(-1, 1)
    p = np.repeat(signal[:, None], n_repeats, axis=0)
    return (p, y, np.ones_like(y, bool), np.repeat(np.arange(n_images), n_repeats),
            np.tile(np.arange(n_repeats), n_images))


class RepeatOrderTests(unittest.TestCase):
    def test_explicit_repeat_index_invariant_to_any_row_shuffle(self):
        p, y, m, image, rep = make_data()
        base = score_protocols(p,y,m,image, repeat_index=rep,
                               neuron_ids=['N/5'], splits=24)
        idx = np.random.default_rng(202).permutation(len(image))
        changed = score_protocols(p[idx], y[idx], m[idx], image[idx],
                                  repeat_index=rep[idx],
                                  neuron_ids=['N/5'], splits=24)
        self.assertEqual(base['bbscore_split_scheme'][0], 'shared_aligned')
        self.assertEqual(changed['bbscore_split_scheme'][0], 'shared_aligned')
        np.testing.assert_allclose(base['bbscore_split_half_sb_reliability'],
                                   changed['bbscore_split_half_sb_reliability'],
                                   atol=1e-14, rtol=0)
        np.testing.assert_allclose(base['bbscore_noise_corrected'],
                                   changed['bbscore_noise_corrected'],
                                   atol=1e-14, rtol=0)

    def test_session_and_session_repeat_index_align(self):
        p,y,m,image,rep = make_data()
        session = np.where(rep<4,'a','b')
        local_rep=rep%4
        score=score_protocols(p,y,m,image,neuron_ids=['F/0'],sessions=session,
                              session_repeat_index=local_rep,splits=8)
        idx=np.random.default_rng(3).permutation(len(image))
        shuffled=score_protocols(p[idx],y[idx],m[idx],image[idx],
                        sessions=session[idx],session_repeat_index=local_rep[idx],
                        neuron_ids=['F/0'],splits=8)
        self.assertEqual(score['bbscore_split_scheme'][0], 'shared_aligned')
        self.assertAlmostEqual(score['bbscore_split_half_sb_reliability'][0],
                               shuffled['bbscore_split_half_sb_reliability'][0],places=13)

    def test_session_only_cannot_claim_aligned(self):
        p,y,m,image,rep=make_data()
        session=np.where(rep<4, 'a', 'b')
        out=score_protocols(p,y,m,image,neuron_ids=['N/3'],sessions=session,splits=8)
        self.assertEqual(out['bbscore_split_scheme'][0], 'per_image_no_keys')
        self.assertEqual(str(out['bbscore_resampling']),
                         'per_neuron_shared_if_aligned_else_per_image')

    def test_no_keys_is_row_shuffle_invariant_even_when_balanced(self):
        p,y,m,image,rep=make_data()
        base=score_protocols(p,y,m,image,neuron_ids=['F/7'],splits=9)
        idx=np.random.default_rng(5).permutation(len(image))
        changed=score_protocols(p[idx],y[idx],m[idx],image[idx],neuron_ids=['F/7'],splits=9)
        self.assertEqual(base['bbscore_split_scheme'][0], 'per_image_no_keys')
        np.testing.assert_allclose(base['bbscore_split_half_sb_reliability'],
                                   changed['bbscore_split_half_sb_reliability'],atol=1e-14,rtol=0)

    def test_misaligned_keys_force_per_image(self):
        p,y,m,image,rep=make_data()
        rep[image==0] += 100
        out=score_protocols(p,y,m,image,repeat_index=rep,
                            neuron_ids=['N/8'],splits=8)
        self.assertEqual(out['bbscore_split_scheme'][0], 'per_image_unaligned')

    def test_duplicate_keys_hard_fail(self):
        p,y,m,image,rep=make_data()
        rep[1]=rep[0]
        with self.assertRaisesRegex(ValueError, 'Duplicate repetition keys'):
            score_protocols(p,y,m,image,repeat_index=rep,
                            neuron_ids=['N/8'],splits=8)

    def test_auto_never_guesses_unrecognized_mua(self):
        self.assertEqual(resolve_bbscore_protocol('auto', 1024,
                         np.array(['F']*512+['N']*512)), 'original_mua')
        for groups in [None, np.array(['U']*1024),
                       np.array(['F']*500 + ['N']*524)]:
            with self.assertRaisesRegex(ValueError,'1,024'):
                resolve_bbscore_protocol('auto', 1024, groups)
        self.assertEqual(resolve_bbscore_protocol('adapted', 1024, None), 'adapted')
        self.assertEqual(resolve_bbscore_protocol('auto', 1173, None), 'adapted')

    def test_per_neuron_scheme_count_in_summary(self):
        p,y,m,image,rep=make_data()
        scored=score_protocols(p,y,m,image,repeat_index=rep,
                               neuron_ids=['F/1'],splits=5)
        summary=summarize_protocols(scored,groups=np.array(['F']))
        self.assertEqual(summary['bbscore_zwm']['split_scheme_counts'], {'shared_aligned':1})


if __name__ == '__main__':
    unittest.main()

class TrackedPredictionMetadataTests(unittest.TestCase):
    def test_saver_uses_frozen_chronology_not_file_order(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        import pandas as pd
        from transformer_model.benchmark_v1 import _save_test_predictions
        # Within each session, images appear in mixed chronological order.
        rows = pd.DataFrame(dict(session=['F_s']*6,
                                 trial_index=[4, 1, 3, 5, 0, 2],
                                 stimulus_id=['img:a','img:b','img:b','img:a','img:a','img:b']))
        order=np.argsort(rows.trial_index.to_numpy())
        # a at trial 0,4,5 -> ranks 0,1,2; b at 1,2,3 -> 0,1,2
        expected=np.array([1,0,2,2,0,1])
        test=SimpleNamespace(rows=rows, image_ids=np.array([0,1,1,0,0,1]),
              responses=np.zeros((6,2)),mask=np.ones((6,2),bool))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'pred.npz'
            _save_test_predictions(path,'layer',test,np.zeros((6,2)),np.array(['F/0','N/0']))
            with np.load(path,allow_pickle=False) as data:
                np.testing.assert_array_equal(data['session_repeat_index'],expected)
            # Completed archived predictions are never rewritten.
            _save_test_predictions(path,'layer',test,np.zeros((6,2)),np.array(['F/0','N/0']))
            # Even old output lacking this optional key is accepted for resume,
            # without silently modifying the saved research artifact.
            legacy=Path(temp)/'legacy.npz'
            with np.load(path,allow_pickle=False) as data:
                np.savez_compressed(legacy, **{k:data[k] for k in data.files
                                               if k!='session_repeat_index'})
            before=legacy.read_bytes()
            _save_test_predictions(legacy,'layer',test,np.zeros((6,2)),np.array(['F/0','N/0']))
            self.assertEqual(legacy.read_bytes(),before)
