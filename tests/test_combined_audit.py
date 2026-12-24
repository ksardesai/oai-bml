"""Verify that dev06 and dev10 comparisons agree by knee and fold."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

try:
    from oai import combined_audit as ca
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
    raise unittest.SkipTest("Requires development environment.") from None


class HistoricalReference(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {
                "id": list("aabb"),
                "side": list("LRLR"),
                "kl": [2, 1, 3, 2],
                "size": [1, 0, 1, 0],
                "dominant": [1, 0, 0, 0],
                "outer": [1, 1, 2, 2],
            }
        )
        self.blob = self.frame.to_csv(index=False).encode()
        self.tables = {
            k: {
                "split": self.frame.assign(positive=self.frame[k].astype(bool))
                .iloc[::-1]
                .copy()
            }
            for k in ca.TARGETS
        }
        self.hash = ca.digest(self.blob)

    def check(self):
        meta = json.dumps(
            {"inputs_sha256": {"dev06/split/more.csv": self.hash}}
        ).encode()
        with patch.object(ca.audit, "read", side_effect=[meta, self.blob]):
            ca.prior_whole(Path("test"), "split", self.tables)

    def test_accept_row_permutation_only(self):
        self.check()
        self.tables["dominant"]["split"].loc[0, "positive"] = False
        with self.assertRaises(ValueError):
            self.check()

    def test_reject_changed_partition(self):
        self.tables["size"]["split"].loc[1, "outer"] = 2
        with self.assertRaises(ValueError):
            self.check()

    def test_reject_unverified_historical_file(self):
        self.hash = "unknown"
        with self.assertRaises(ValueError):
            self.check()
