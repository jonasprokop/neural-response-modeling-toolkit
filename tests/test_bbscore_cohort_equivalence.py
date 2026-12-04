"""One BBScore metric across dense MUA and masked tracks.

Compare the balanced-per-unit specialization directly to the upstream
BBScore split-half function when BBSCORE_ROOT is available.
"""
import ast
import os
import unittest
from pathlib import Path

import numpy as np

from evaluation.evaluation_protocols import (
    bbscore_ragged_split_half, bbscore_pearson_scorer, neuron_seed, score_protocols,
)


def _reference_split(data, splits, seed):
    rng = np.random.RandomState(seed)
    out = []
    for _ in range(splits):
        idx = rng.permutation(data.shape[0])
        half = len(idx)//2
        a = data[idx[:half]].mean(axis=0)
        b = data[idx[half:]].mean(axis=0)
        am, bm = a-a.mean(0), b-b.mean(0)
        r = np.sum(am*bm,axis=0) / np.sqrt(np.sum(am**2,axis=0)*np.sum(bm**2,axis=0))
        r = np.nan_to_num(r)
        out.append(2*r/(1+r))
    return np.mean(out,axis=0)


class CohortBBScoreTests(unittest.TestCase):
    def test_equal_counts_upstream_split_half(self):
        rng=np.random.default_rng(16)
        data=rng.normal(size=(10, 30, 1)) + rng.normal(size=(1, 30, 1))
        neuron_id='F/1744'
        seed = (42 ^ (neuron_seed(neuron_id)&0xffffffff)) & 0xffffffff
        expected=_reference_split(data,13,seed)[0]
        got=bbscore_ragged_split_half([data[:,i,0] for i in range(30)],
                                       splits=13,seed=42,neuron_id=neuron_id,
                                       repetition_keys=[np.arange(10) for _ in range(30)])
        self.assertAlmostEqual(got, expected,places=13)

        root=os.environ.get('BBSCORE_ROOT')
        if root:
            source=ast.parse((Path(root)/'data/utils.py').read_text())
            func,=[n for n in source.body if isinstance(n,ast.FunctionDef)
                    and n.name=='split_half_consistency']
            namespace={'np':np}
            exec(compile(ast.fix_missing_locations(ast.Module(body=[func],type_ignores=[])),
                         'upstream', 'exec'),namespace)
            upstream=namespace['split_half_consistency'](
                data,n_splits=13,rng=np.random.RandomState(seed))[0]
            self.assertAlmostEqual(got, upstream,places=13)

    def test_ragged_same_formula_as_manual_half_splits(self):
        rng=np.random.default_rng(4)
        values=[rng.normal(size=r)+rng.normal() for r in (3,6,9,4,8,2,7,10,5,11,6,7,4,5,9,2,8,7,11,12)]
        unit='N/999'
        seed=(42^(neuron_seed(unit)&0xffffffff))&0xffffffff
        r=np.random.RandomState(seed)
        out=[]
        for _ in range(50):
            halves=[]
            for v in values:
                v = np.sort(v)  # canonical unknown-order fallback
                idx=r.permutation(len(v)); h=len(v)//2
                halves.append((v[idx[:h]].mean(),v[idx[h:]].mean()))
            a,b=np.array(halves).T
            ac,bc=a-a.mean(),b-b.mean()
            corr=ac@bc/(np.linalg.norm(ac)*np.linalg.norm(bc))
            out.append(2*corr/(1+corr))
        actual=bbscore_ragged_split_half(values,seed=42,neuron_id=unit,splits=50)
        self.assertAlmostEqual(actual,float(np.mean(out)),places=12)

    def test_bbscore_isolated_from_other_diagnostics_and_subsetting(self):
        rng=np.random.default_rng(22)
        counts=np.resize(np.array([2,4,3,7,6]),25)
        ids=np.concatenate([np.repeat(i,int(counts[i])) for i in range(25)])
        y=rng.normal(size=(len(ids),2)) + np.repeat(rng.normal(size=(25,2)),counts,axis=0)
        p=np.repeat(rng.normal(size=(25,2)),counts,axis=0)
        m=np.ones_like(y,bool)
        names=np.array(['F/1','N/13'])
        a=score_protocols(p,y,m,ids,neuron_ids=names,splits=6)
        # Enabling session-based reliability diagnostics consumes other RNG
        # draws, but must no longer change BBScore.
        sessions=np.arange(len(ids))%2
        b=score_protocols(p,y,m,ids,neuron_ids=names,splits=6,sessions=sessions)
        np.testing.assert_array_equal(a['bbscore_split_half_sb_reliability'],
                                      b['bbscore_split_half_sb_reliability'])
        # Scoring one output separately has identical BBScore and reliability.
        c=score_protocols(p[:,1:],y[:,1:],m[:,1:],ids,
                          neuron_ids=names[1:],splits=6)
        self.assertEqual(a['bbscore_noise_corrected'][1],c['bbscore_noise_corrected'][0])
        self.assertEqual(a['bbscore_split_half_sb_reliability'][1],
                         c['bbscore_split_half_sb_reliability'][0])
        self.assertEqual(str(c['bbscore_resampling']),
                         'per_neuron_shared_if_aligned_else_per_image')

    def test_constant_neuron_source_conventions_preserved(self):
        val=[np.ones(4)*3. for _ in range(25)]
        self.assertEqual(bbscore_ragged_split_half(val, splits=3),0.0)
        self.assertEqual(bbscore_pearson_scorer(np.ones(25)*3,np.ones(25)*3),1.0)


if __name__=='__main__':
    unittest.main()
