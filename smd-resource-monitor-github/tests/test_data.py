import sys
import unittest
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from src.config import load_config,PROJECT_ROOT
from src.data import (
    build_future_windows,
    discover_entities,
    inspect_cv_folds,
    make_cv_folds,
    split_bounds)


class DataTests(unittest.TestCase):
    def test_default_config_resolves_shared_dataset(self):
        config=load_config(ROOT/'configs'/'default.json')
        self.assertEqual(
            config.data_root,
            (PROJECT_ROOT/'datasets/SMD').resolve())
        self.assertEqual(config.horizons,(10,30,50))
        self.assertEqual(config.window,30)
        self.assertEqual(config.cv_folds,7)
        self.assertEqual(config.val_machine_count,4)

    def test_discover_all_smd_entities(self):
        config=load_config(ROOT/'configs'/'default.json')
        entities=discover_entities(config.data_root)
        self.assertEqual(len(entities),28)
        self.assertEqual(entities[0].name,'machine-1-1')

    def test_cv_folds_are_20_4_4_and_cover_all_machines(self):
        config=load_config(ROOT/'configs'/'default.json')
        entities=discover_entities(config.data_root)
        folds=make_cv_folds(
            entities,config.cv_folds,
            config.val_machine_count,config.machine_split_seed)
        self.assertEqual(len(folds),7)
        for fold in folds:
            self.assertEqual(
                (len(fold['train']),len(fold['val']),len(fold['test'])),
                (20,4,4))
        test_names=[
            entity.name for fold in folds for entity in fold['test']]
        self.assertEqual(len(test_names),28)
        self.assertEqual(len(set(test_names)),28)

    def test_cv_fold_inspection(self):
        config=load_config(ROOT/'configs'/'default.json')
        summary=inspect_cv_folds(
            config.data_root,config.cv_folds,config.val_machine_count,
            config.machine_split_seed,
            tuple(range(38)))
        self.assertEqual(summary['fold_count'],7)
        self.assertEqual(summary['folds'][0]['train_count'],20)
        self.assertEqual(summary['folds'][0]['val_count'],4)
        self.assertEqual(summary['folds'][0]['test_count'],4)
        self.assertGreater(summary['total_points'],700000)

    def test_split_bounds_are_chronological(self):
        self.assertEqual(
            split_bounds(100,.6,.2),
            {'train':(0,60),'val':(60,80),'test':(80,100)})

    def test_output_override(self):
        config=load_config(ROOT/'configs'/'default.json')
        changed=config.with_output('artifacts/test_run')
        self.assertEqual(
            changed.output_dir,
            (ROOT/'artifacts/test_run').resolve())

    def test_window_builder_outputs_match_spec(self):
        rng=np.random.default_rng(0)
        values=rng.normal(size=(200,2))
        values[5,0]=np.nan
        labels=np.zeros(200,dtype=np.int8)
        labels[50]=1
        labels[120]=1
        window=10;horizons=[10,30,50];stride=5
        x,mask,y,ts=build_future_windows(
            values,labels,0,200,window,horizons,stride)
        # shapes: [N,window,C], [N,window,C], [N,len(horizons)], [N]
        self.assertEqual(x.shape[1],window)
        self.assertEqual(x.shape[2],2)
        self.assertEqual(y.shape[1],3)
        self.assertEqual(x.shape[0],mask.shape[0])
        self.assertEqual(x.shape[0],y.shape[0])
        self.assertEqual(x.shape[0],ts.shape[0])
        # first origin leaves a complete history window
        self.assertGreaterEqual(ts[0],window-1)
        # last origin leaves the largest future horizon observable inside end
        self.assertLessEqual(ts[-1]+max(horizons),len(labels)-1)
        # future label matches max over (origin, origin+H]
        for i,t in enumerate(ts):
            for j,H in enumerate(horizons):
                self.assertEqual(y[i,j],int(labels[t+1:t+H+1].max()))
        # exclude_current_anomalies=True: no origin is itself anomalous
        self.assertFalse((labels[ts]!=0).any())
        # at least one window predicts a future anomaly
        self.assertGreater(y.sum(),0)
        # mask records finite values so missing cells are visible downstream
        self.assertFalse(mask[0].all())
        self.assertFalse(np.isfinite(x[0]).all())

    def test_window_builder_current_anomaly_switch(self):
        values=np.zeros((120,1))
        labels=np.zeros(120,dtype=np.int8)
        labels[50]=1
        base=(values,labels,0,120,10,[10,30,50],1)
        _,_,_,ts_excluded=build_future_windows(
            *base,exclude_current_anomalies=True)
        _,_,_,ts_included=build_future_windows(
            *base,exclude_current_anomalies=False)
        self.assertNotIn(50,ts_excluded)
        self.assertIn(50,ts_included)


if __name__=='__main__':
    unittest.main()
