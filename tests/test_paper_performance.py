"""Synthetic checks of frozen, participant-clustered operating statistics."""

import unittest

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        confusion_matrix,
        roc_auc_score,
    )

    from oai import paper_performance as pp
    from oai.compare_images import calibration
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
    raise unittest.SkipTest("Full study environment required.") from None


class Performance(unittest.TestCase):
    def test_weighted_metrics_against_replicated_rows(self):
        y = np.array([0, 1, 1, 0, 1, 0, 1, 0, 1, 0])
        p = np.array([0.2, 0.3, 0.7, 0.8, 0.7, 0.7, 0.2, 0.5, 0.9, 0.1])
        # Decisions from simulated fold-specific cutoffs may differ for identical probabilities.
        call = np.array([0, 0, 1, 1, 0, 0, 0, 1, 1, 0])
        w = np.array(
            [[1] * 10, [3, 1, 2, 0, 1, 2, 1, 1, 0, 1], [1, 0, 1, 3, 2, 1, 2, 1, 1, 1]]
        )
        result = pp.evaluate(y, p, w, call)
        for i, count in enumerate(w):
            idx = np.arange(len(y)).repeat(count)
            a, b = y[idx], p[idx]
            self.assertAlmostEqual(
                result["average_precision"][i], average_precision_score(a, b)
            )
            self.assertAlmostEqual(result["auroc"][i], roc_auc_score(a, b))
            self.assertAlmostEqual(result["brier"][i], brier_score_loss(a, b))
            self.assertAlmostEqual(result["prevalence"][i], a.mean())
            np.testing.assert_allclose(
                [result["calibration_intercept"][i], result["calibration_slope"][i]],
                calibration(a, b),
                atol=1e-7,
            )
            tn, fp, fn, tp = confusion_matrix(a, call[idx]).ravel()
            np.testing.assert_array_equal(
                [result[k][i] for k in pp.COUNTS], [tp, fp, tn, fn]
            )
            np.testing.assert_allclose(
                [result[k][i] for k in pp.RATES],
                [tp / (tp + fn), tn / (tn + fp), tp / (tp + fp), tn / (tn + fn)],
            )

    def test_bootstrap_keeps_people_and_sides_together(self):
        ids = np.array(list("aabccde"))
        a = np.concatenate(list(pp.weights(ids, 131)))
        b = np.concatenate(list(pp.weights(ids, 131)))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[:, 0], a[:, 1])
        np.testing.assert_array_equal(a[:, 3], a[:, 4])
        self.assertTrue((a[:, [0, 2, 3, 5, 6]].sum(1) == 5).all())

    def test_fold_thresholds_include_exact_equality(self):
        frame = pd.DataFrame(
            {
                "outer": list(pp.OUTER),
                **{m: [0.35, 0.5, 0.8, 0.4, 0.2] for m in pp.MODELS},
            }
        )
        cuts = {
            m: dict(zip(pp.OUTER, [0.5, 0.5, 0.6, 0.8, 0.2], strict=True))
            for m in pp.STANDALONE
        }
        result = pp.calls(frame, cuts, False)
        self.assertEqual(result.call_fusion.tolist(), [False, True, True, False, True])
        self.assertNotIn("call_clinical_fusion", result)
        self.assertNotIn("call_clinical_whole", result)
        self.assertTrue(pp.calls(result, cuts, True).equals(result))
        result.loc[0, "call_clinical"] = True
        with self.assertRaises(ValueError):
            pp.calls(result, cuts, True)
        del cuts["fusion"][5]
        with self.assertRaises(ValueError):
            pp.calls(frame, cuts, False)

    def test_stacks_never_gain_threshold_metrics(self):
        n = 300
        rng = np.random.default_rng(284)
        df = pd.DataFrame(
            {
                "id": np.arange(n) // 2,
                "positive": rng.random(n) < 0.5,
                "outer": np.arange(n) % 5 + 1,
            }
        )
        for m in pp.MODELS:
            df[m] = rng.uniform(0.05, 0.95, n)
        cuts = {m: dict.fromkeys(pp.OUTER, 0.5) for m in pp.STANDALONE}
        result = pp.performance(pp.calls(df, cuts, False), "paired", "size", 100)
        stacks = result.model.str.startswith("clinical_")
        cols = [
            *pp.COUNTS,
            *pp.RATES,
            *[k + "_low" for k in pp.RATES],
            *[k + "_high" for k in pp.RATES],
        ]
        self.assertTrue(result.loc[stacks, cols].isna().all().all())
        self.assertFalse(result.loc[~stacks, cols].isna().any().any())
        self.assertTrue(result.valid_draws.eq(100).all())
        self.assertTrue(result.people.eq(150).all())

    def test_invalid_probabilities_or_single_class_stop(self):
        with self.assertRaises(ValueError):
            pp.evaluate(np.ones(3), np.array([0.2, 0.3, 0.4]), np.ones((1, 3)))
        with self.assertRaises(ValueError):
            pp.evaluate(np.array([0, 1, 0]), np.array([0.2, 1.2, 0.4]), np.ones((1, 3)))
