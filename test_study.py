import unittest

import numpy as np
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from common import binary_metrics, ece_binary
from study import FashionNet, prune


class ResearchPrimitiveTests(unittest.TestCase):
    def test_pruning_removes_exact_number_and_preserves_input_model(self):
            model = FashionNet(16)
            baseline = torch.cat([p.detach().flatten() for n, p in model.named_parameters() if n.endswith("weight")])
            after = prune(model, 0.5, "magnitude", 1)
            values = torch.cat([p.detach().flatten() for n, p in after.named_parameters() if n.endswith("weight")])
            self.assertEqual(int((values == 0).sum()), round(len(values) * 0.5))
            original = torch.cat([p.detach().flatten() for n, p in model.named_parameters() if n.endswith("weight")])
            self.assertTrue(torch.equal(original, baseline))


if __name__ == "__main__":
    unittest.main()
