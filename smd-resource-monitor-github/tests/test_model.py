import sys
import unittest
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from src.model import build_model,parameter_count


class ModelTests(unittest.TestCase):
    def test_cnn_shape(self):
        model=build_model(38,3,.1)
        output=model(torch.randn(4,30,38),torch.ones(4,30,38))
        self.assertEqual(output.shape,(4,3))


if __name__=='__main__':
    unittest.main()
