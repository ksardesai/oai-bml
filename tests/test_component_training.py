"""Synthetic checks of matching, restricted estimands and saved predictions."""

import unittest

import numpy as np
import pandas as pd

try:
    from oai.component_training import subset
    from oai.composition_specificity import paired_rank
    from oai.measured_comparison import compare
    from oai.repeat_folds import SEEDS
except ModuleNotFoundError as err:
    if err.name not in {"torch", "torchvision", "threadpoolctl", "scipy", "sklearn"}:
        raise
    raise unittest.SkipTest("Use the isolated development environment") from None


class CompositionModel(unittest.TestCase):
    def setUp(self):
        k = np.arange(40)
        self.d = pd.DataFrame(
            {
                "id": k // 2,
                "side": np.where(k % 2, "L", "R"),
                "kl": k % 4,
                "outer": (k // 2) % 5 + 1,
                "positive": k % 4 != 0,
                "project": np.where(k % 4 == 3, "30", "22"),
            }
        )
        self.ref = self.d.copy()
        self.ref["dominant"] = pd.Series(
            np.where(k % 4 == 3, None, k % 4 == 1), dtype="boolean"
        )

    def test_matched_targets(self):
        a, mask = subset(self.d, self.ref, "size")
        b, mask2 = subset(self.d, self.ref, "dominant")
        np.testing.assert_equal(mask, mask2)
        self.assertEqual((len(a), a.positive.sum(), b.positive.sum()), (30, 20, 10))
        self.assertTrue(a[["id", "side", "outer"]].equals(b[["id", "side", "outer"]]))
        self.assertFalse(b.project.eq("30").any())
        self.assertEqual(self.d.positive.sum(), 30)
        with self.assertRaises(ValueError):
            subset(self.d, self.ref.iloc[::-1], "dominant")
        with self.assertRaises(ValueError):
            subset(self.d, self.ref, "alternative")

    def test_fixed_outcome_among_large_lesions(self):
        a, _ = subset(self.d, self.ref, "size")
        b, _ = subset(self.d, self.ref, "dominant")
        for k in "BTU":
            a[k] = a.positive.astype(float)
            b[k] = b.positive.astype(float)
        tables = {
            (seed, t): d for seed in SEEDS for t, d in (("size", a), ("dominant", b))
        }
        result = pd.DataFrame(paired_rank(tables, a.positive.to_numpy(), draws=50))
        x = result[result.model.eq("U")].set_index("training")
        self.assertEqual(x.loc["size", "auroc"], 0.5)
        self.assertEqual(x.loc["dominant", "auroc"], 1.0)
        self.assertEqual(x.loc["retraining delta", "auroc"], 0.5)
        self.assertTrue(x.positive.eq(10).all())
        self.assertTrue(x.knees.eq(20).all())

    def test_identical_training_sensitivity(self):
        a, _ = subset(self.d, self.ref, "size")
        for k in "BTU":
            a[k] = a.positive.astype(float)
        b = a.copy()
        rows = pd.DataFrame(compare(a, b, draws=20))
        self.assertTrue(rows[rows.fit.eq("change")].auroc.eq(0).all())
        b.loc[0, "outer"] = 2
        with self.assertRaises(ValueError):
            compare(a, b, draws=20)
