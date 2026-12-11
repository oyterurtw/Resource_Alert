import sys
import unittest
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from src.preprocess import apply_normalizer,fit_normalizer


class PreprocessTests(unittest.TestCase):
    def test_zscore_uses_per_channel_mean_and_std(self):
        windows=np.array([[[1.,2.],[3.,4.]]])
        masks=np.ones_like(windows,dtype=bool)
        normalizer=fit_normalizer(windows,masks)
        np.testing.assert_allclose(normalizer.mean,[2.,3.])
        np.testing.assert_allclose(normalizer.std,[1.,1.])
        normalized,result_mask=apply_normalizer(windows,masks,normalizer)
        np.testing.assert_allclose(normalized,[[[-1.,-1.],[1.,1.]]])
        self.assertTrue(result_mask.all())

    def test_missing_values_become_zero_after_normalization(self):
        windows=np.array([[[1.,np.nan],[3.,4.]]])
        masks=np.isfinite(windows)
        normalizer=fit_normalizer(windows,masks)
        normalized,_=apply_normalizer(windows,masks,normalizer)
        self.assertEqual(normalized[0,0,1],0.)
        self.assertEqual(normalizer.std[0],1.)

    def test_constant_channel_uses_unit_std(self):
        windows=np.full((2,5,1),7.)
        masks=np.ones_like(windows,dtype=bool)
        normalizer=fit_normalizer(windows,masks)
        self.assertEqual(normalizer.mean[0],7.)
        self.assertEqual(normalizer.std[0],1.)


if __name__=='__main__':
    unittest.main()
