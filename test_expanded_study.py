import unittest

import numpy as np
import torch

from expanded_study import masked_fine_tune, paired_difference
from study import FashionNet, prune, pruning_masks


class ExpandedPruningTests(unittest.TestCase):
    def test_mask_matches_pilot_pruning_and_survives_fine_tuning(self):
        torch.manual_seed(42)
        original = FashionNet(8)
        masks = pruning_masks(original, .9, "magnitude", 1)
        pruned = prune(original, .9, "magnitude", 1)
        weights = [p for name, p in pruned.named_parameters() if name.endswith("weight")]
        before = [weight.detach().clone() for weight in weights]
        x = np.random.default_rng(42).random((20, 784), dtype=np.float32)
        y = np.tile(np.arange(10, dtype=np.int64), 2)
        trained = masked_fine_tune(pruned, masks, x, y, 42, 1)
        trained_weights = [p for name, p in trained.named_parameters() if name.endswith("weight")]
        for weight, mask in zip(trained_weights, masks, strict=True):
            self.assertEqual(torch.count_nonzero(weight[mask == 0]).item(), 0)
        self.assertTrue(any(torch.any(old[mask != 0] != new[mask != 0])
                            for old, new, mask in zip(before, trained_weights, masks, strict=True)))

    def test_paired_gain_is_zero_for_identical_predictions(self):
        outcomes = np.array([True, False, True])
        result = paired_difference(outcomes, outcomes, 42)
        self.assertEqual(result["mean"], 0.)
        self.assertEqual(result["test_row_bootstrap_95"], [0., 0.])


if __name__ == "__main__":
    unittest.main()
