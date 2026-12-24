import unittest

import numpy as np

try:
    from oai.split_stability import assess
except ModuleNotFoundError as err:
    if err.name not in {"scipy", "torch", "torchvision", "threadpoolctl", "sklearn"}:
        raise
    raise unittest.SkipTest("Use the isolated development environment") from None


class Stability(unittest.TestCase):
    def test_threshold_changes_count_once(self):
        x = np.array([[0.5, 0.4, 0.7], [0.8, 0.81, 0.76], [0.1, 0.2, 0.1]])
        y = np.array([1, 1, 0])
        result = assess(x, x >= 0.5, y)
        self.assertEqual(
            (result["changed"], result["positive_changed"], result["negative_changed"]),
            (1, 1, 0),
        )
        self.assertAlmostEqual(result["median_range"], 0.1)
        with self.assertRaises(ValueError):
            assess(x[:, :2], x >= 0.5, y)
