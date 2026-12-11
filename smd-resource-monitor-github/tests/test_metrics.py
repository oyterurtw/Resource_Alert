import sys
import unittest
from dataclasses import replace
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from src.config import load_config
from src.metrics import point_metrics,select_threshold,sigmoid


class MetricAndConfigTests(unittest.TestCase):
    def test_sigmoid(self):
        self.assertAlmostEqual(float(sigmoid([0])[0]),.5)
        self.assertGreater(float(sigmoid([4])[0]),.9)

    def test_config_rejects_bad_dropout(self):
        config=load_config(ROOT/'configs'/'default.json')
        with self.assertRaises(ValueError):
            replace(config,dropout=1.0)

    def test_threshold_selection_uses_validation_predictions(self):
        result=select_threshold([0,1],[0.1,0.9])
        self.assertAlmostEqual(result['F1'],1.0)
        self.assertGreater(result['threshold'],.1)
        self.assertLessEqual(result['threshold'],.9)

    def test_point_metrics_accept_python_lists(self):
        result=point_metrics([0,1],[0.1,0.9],.5)
        self.assertEqual(result[:4],(1,0,0,1))


if __name__=='__main__':
    unittest.main()
