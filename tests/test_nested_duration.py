"""Verify outer-day isolation and fixed-duration refitting on tiny synthetic data."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from TCN.nested_duration import make_nested_plan, run_nested, select_duration


class NestedDurationTest(unittest.TestCase):
    def test_plan_is_strictly_chronological(self):
        files=[Path(f'sub_ses-{day}_behavior+ecephys.nwb')
               for day in ('20120924','20120926','20120927','20120928')]
        plan=make_nested_plan(files)
        self.assertEqual([p['outer']['val_day'] for p in plan], ['20120927','20120928'])
        for item in plan:
            for fold in item['inner']:
                self.assertLess(fold['val_day'], item['outer']['val_day'])
                self.assertTrue(all(day < fold['val_day'] for day in fold['train_days']))

    def test_choose_one_duration_across_seeds_and_break_ties(self):
        evidence=[{'0': {'scores': {'1': {'no_calibration': .3}, '2': {'no_calibration': .4}}},
                   '1': {'scores': {'1': {'no_calibration': .5}, '2': {'no_calibration': .4}}}}]
        chosen, means=select_duration(evidence,[1,2],[0,1],'no_calibration')
        self.assertEqual(chosen,1)
        self.assertEqual(means,{1:.4,2:.4})

    def test_outer_labels_do_not_change_duration(self):
        torch.set_num_threads(1)
        rng=np.random.default_rng(10)
        files=[Path(f'sub_ses-{day}_behavior+ecephys.nwb')
               for day in ('20120924','20120926','20120927','20120928')]
        sessions={p:(rng.poisson(1.,(32,64)).astype('float32'),
                     rng.normal(size=(32,16)).astype('float32'), np.ones(32,bool)) for p in files}
        settings=dict(task='m1', hidden=4,dropout=.1,weight_decay=.001,lr=.001,
                      smoothing='ema',alpha=.2,batch_size=16,device='cpu')
        results=[]
        for perturb in (False,True):
            def load(paths,*args):
                rows=[]
                for path in paths:
                    x,y,m=sessions[path]
                    if perturb and path==files[-1]:
                        y=y+100
                    rows.append((x,y,m))
                return rows
            with tempfile.TemporaryDirectory() as tmp, patch('TCN.nested_duration.load_sessions',side_effect=load), patch('TCN.cross_day_tcn.CALIBRATION_BINS',8):
                out=Path(tmp)
                runs=run_nested(files,[1,2],[0,1],'no_calibration',settings,out)
                selections=json.loads((out/'selections.json').read_text())
                results.append((runs,selections))
                for seed, folds in runs.items():
                    self.assertEqual(len(folds),2)
                    for fold in folds:
                        self.assertEqual(len(fold['train_mse']),fold['selected_epochs'])
                        self.assertEqual(fold['calibration_bins'],8)
                        self.assertEqual(fold['scored_bins'],24)
        self.assertEqual(results[0][1],results[1][1])
        self.assertNotEqual(results[0][0][0][-1]['no_calibration'],results[1][0][0][-1]['no_calibration'])


if __name__=='__main__':
    unittest.main()
