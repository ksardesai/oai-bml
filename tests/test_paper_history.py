"""Synthetic checks of original-split concordance and paired patient uncertainty."""

import unittest

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import roc_auc_score

    from oai import paper_history as history
except ModuleNotFoundError as e:
    if e.name not in {
        "torch",
        "torchvision",
        "scipy",
        "sklearn",
        "threadpoolctl",
        "pyreadstat",
    }:
        raise
    raise unittest.SkipTest("Requires the isolated development environment.") from None


class OriginalSplit(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            {
                "id": list("aabbccde"),
                "side": list("LRLRLRLR"),
                "outer": [1, 1, 2, 2, 3, 3, 4, 5],
                "positive": [True, False, False, True, True, False, False, True],
                "kl": [1, 1, 2, 1, 1, 3, 1, 2],
            }
        )
        for j, k in enumerate(history.MODELS):
            self.data[k] = np.roll([0.3, 0.2, 0.5, 0.7, 0.7, 0.1, 0.8, 0.5], j)

    def test_reconcile_by_keys(self):
        d = self.data
        restored = history.combine(
            d[history.KEYS + list("ABCD")], d[history.KEYS + list("BCDTU")].iloc[::-1]
        )
        self.assertTrue(
            restored.reset_index(drop=True).equals(d.iloc[::-1].reset_index(drop=True))
        )
        for key, bad in (
            ("side", "L"),
            ("outer", 3),
            ("positive", True),
            ("kl", 4),
            ("B", 0.9),
            ("D", 0.99),
        ):
            swap = d.copy()
            swap.loc[1, key] = bad
            with self.assertRaises(ValueError):
                history.combine(d, swap)

    def test_paired_bootstrap_against_resampled_rows(self):
        d = self.data
        n = 40
        result = history.summarize(d, draws=n).set_index("metric")
        rng = np.random.default_rng(history.SEED)
        ids = d.id.unique()
        deltas = []
        for _ in range(n):
            samp = d.set_index("id").loc[rng.choice(ids, size=len(ids))]
            if samp.positive.nunique() == 2:
                deltas.append(
                    roc_auc_score(samp.positive, samp.D)
                    - roc_auc_score(samp.positive, samp.B)
                )
        row = result.loc["D minus B"]
        self.assertEqual(row.valid_draws, len(deltas))
        np.testing.assert_allclose(
            [row.low, row.high], np.percentile(deltas, [2.5, 97.5]), atol=1e-12
        )
        self.assertAlmostEqual(
            result.loc["U minus B", "auroc"],
            roc_auc_score(d.positive, d.U) - roc_auc_score(d.positive, d.B),
        )

    def test_same_grade_pair_weights_ties_and_sparse_draws(self):
        d = self.data
        results = history.summarize(d, True, draws=100).set_index("metric")
        for k in history.MODELS:
            comparisons = [
                float(x > y) + 0.5 * float(x == y)
                for x, a in zip(d.loc[d.positive, k], d.kl[d.positive], strict=True)
                for y, b in zip(d.loc[~d.positive, k], d.kl[~d.positive], strict=True)
                if a == b
            ]
            self.assertEqual(results.loc[k, "pairs"], len(comparisons))
            self.assertAlmostEqual(results.loc[k, "auroc"], np.mean(comparisons))
        with self.assertRaises(ValueError):
            history.summarize(d.assign(kl=np.arange(len(d))), True, draws=10)
