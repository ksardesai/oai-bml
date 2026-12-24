"""Synthetic checks for re-scoring and plot data. No participant data used."""

import unittest

import numpy as np
import pandas as pd

try:
    from oai.paper_stats import SCORES, check_history, graph_data
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(f"Optional study environment missing {exc.name}") from exc


class TestPaperStats(unittest.TestCase):
    @staticmethod
    def predictions():
        risk = np.arange(1, 24) / 24
        return pd.DataFrame({"positive": risk > 0.6, **{s: risk for s in SCORES}})

    def test_rank_curves_and_bin_accounting(self):
        frame = self.predictions()
        pts, bins = graph_data(frame)
        bins = pd.DataFrame(bins)
        for m in SCORES:
            self.assertAlmostEqual(pts[m]["auroc"], 1)
            self.assertAlmostEqual(pts[m]["ap"], 1)
            part = bins.loc[bins.model.eq(m)]
            self.assertEqual(len(part), 10)
            self.assertEqual(part.knees.sum(), len(frame))
            self.assertEqual(part.positive.sum(), frame.positive.sum())
            self.assertAlmostEqual((part.knees * part.expected).sum(), frame[m].sum())

    def test_reject_bad_probability(self):
        for v in (np.nan, 1.0, 0.0, -1):
            frame = self.predictions()
            frame.loc[0, "fusion"] = v
            with self.assertRaisesRegex(ValueError, "Invalid risk estimates"):
                graph_data(frame)

    def test_compare_published_estimates(self):
        prior = pd.DataFrame(
            [
                {
                    "group": "All",
                    "scheme": "site",
                    "metric": "fusion",
                    "positive": 3,
                    "people": 8,
                    "knees": 9,
                    "positive_people": 3,
                    "valid_draws": 10,
                    "auroc": 0.6,
                    "low": 0.3,
                    "high": 0.8,
                    "pairs": 18,
                }
            ]
        )
        check_history(prior.copy(), prior)
        for field in ("low", "pairs", "scheme"):
            with self.assertRaises(ValueError):
                check_history(
                    prior.assign(**{field: "other" if field == "scheme" else 0}), prior
                )
