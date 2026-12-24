"""Paired discrimination against one composition endpoint."""

import unittest

import pandas as pd

try:
    from oai import combined_composition as comp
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
    raise unittest.SkipTest("Requires training environment.") from None


class Composition(unittest.TestCase):
    def setUp(self):
        case = pd.DataFrame(
            {
                "id": list("aabbcd"),
                "side": list("LRLRLL"),
                "site": list("AABBCD"),
                "outer": [1, 1, 2, 2, 3, 4],
                "kl": [0, 1, 0, 2, 3, 4],
                "frequent": [0, 1, 0, 1, 1, 0],
                "project": ["22"] * 6,
            }
        )
        self.size = case.assign(
            positive=[0, 1, 0, 1, 1, 1], fusion=[0, 0.5, 0, 0.5, 0.5, 0.5]
        )
        self.proxy = case.assign(
            positive=[0, 0, 0, 1, 0, 1], fusion=[0.2, 0.1, 0.2, 0.9, 0.1, 0.9]
        )

    def test_both_rank_against_proxy(self):
        tables = {"size": {}, "dominant": {}}
        for s in comp.stats.SCHEMES:
            tables["size"][s] = self.size
            tables["dominant"][s] = self.proxy
        est = comp.compare(tables, draws=50)
        self.assertTrue(est.knees.eq(4).all())
        self.assertTrue(est.positive.eq(2).all())
        for _, g in est.groupby("scheme"):
            self.assertEqual(g.auroc.tolist(), [0.5, 1.0, 0.5])
            self.assertEqual(g.low.tolist(), g.high.tolist())

    def test_crossed_or_non_nested_rejected(self):
        with self.assertRaises(ValueError):
            comp.restrict(self.size, self.proxy.iloc[::-1])
        self.proxy.loc[0, "positive"] = 1
        with self.assertRaises(ValueError):
            comp.restrict(self.size, self.proxy)
