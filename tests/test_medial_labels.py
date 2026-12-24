"""Synthetic tests for the paired, region-specific MRI reference."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    from oai import medial_labels as medial
    from oai.development_folds import FILM, OUTER
except ModuleNotFoundError as error:
    if error.name not in {
        "pyreadstat",
        "torch",
        "torchvision",
        "sklearn",
        "threadpoolctl",
        "scipy",
    }:
        raise
    raise unittest.SkipTest("Use the isolated training environment.") from None


class RegionalTruth(unittest.TestCase):
    def test_matching_region_and_unknowns(self):
        sizes = [
            [2, 0, 0],
            [1, 2, 0],
            [0, 0, 3],
            [0, 1, 0],
            [3, 0, 2],
            [1, 3, 0],
            [1, 0, 0],
        ]
        fractions = [
            [3, 0, 0],
            [3, 2, 0],
            [0, 3, 0],
            [None, None, None],
            [None, 0, 3],
            [3, None, 0],
            [3, 0, 0],
        ]
        large, dominant = medial.endpoints(sizes, fractions)
        np.testing.assert_equal(large, [True, True, True, False, True, True, False])
        self.assertTrue(
            dominant.equals(
                pd.array(
                    [True, False, False, False, True, None, False], dtype="boolean"
                )
            )
        )

    def test_require_three_valid_sizes_and_valid_fraction_if_present(self):
        for a, b in [
            ([[0, 0, 0]], [[0, 0, 4]]),
            ([[0, 0, np.nan]], [[0, 0, 3]]),
            ([[0, 0, 1.5]], [[0, 0, 1]]),
            ([[0, 1, 2]], [[0, -1, 0]]),
            ([[0, 1, 2]], [[0, 1]]),
            ([[0, 1, 2, 3]], [[0, 1, 2, 3]]),
            ([1, 2, 3], [1, 2, 3]),
        ]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                medial.endpoints(a, b)

    def test_summary_counts_people_and_known_knees(self):
        ref = pd.DataFrame(
            {
                "id": ["x", "x", "y", "z"],
                "kl": [0, 1, 2, 4],
                "frequent": [1, 1, np.nan, 0],
                "project": ["22", "22", "30", "30"],
                "size": [True, True, True, False],
                "dominant": pd.array([True, False, None, False], dtype="boolean"),
            }
        )
        c = medial.summarize(ref).set_index(["project", "group"])
        total = c.loc["All", "All"]
        self.assertEqual(
            (total.people, total.knees, total.matched_people, total.matched_knees),
            (3, 4, 2, 3),
        )
        self.assertEqual(
            (total.size_positive, total.matched_size_positive, total.dominant_positive),
            (3, 2, 1),
        )
        self.assertEqual(total.missing_frequent, 1)
        self.assertEqual(c.loc[("All", "Symptomatic KL 0-2"), "knees"], 2)
        self.assertEqual(c.loc[("30", "All"), "unknown"], 1)
        self.assertAlmostEqual(total.dominant_prevalence, 1 / 3)

    def test_checks_both_matched_outcomes_and_split_membership(self):
        i = np.arange(120)
        d = pd.DataFrame({k: i.astype(str) for k in FILM})
        d["side"] = "R"
        d["positive"] = i % 2 == 0
        d["kl"] = i % 5
        d["site"] = "A"
        ref = d[["id", "side"]].copy()
        ref["size"] = d.positive
        ref["dominant"] = pd.array(i % 4 == 0, dtype="boolean")
        ref.loc[2, "dominant"] = pd.NA
        folds = ref[["id", "side"]].copy()
        folds["outer"] = i % 5 + 1
        for k in OUTER:
            folds[f"inner{k}"] = np.where(folds.outer == k, 0, i % 3 + 1)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(medial, "SEEDS", (12,)),
        ):
            root = Path(directory)
            out = root / "outputs/dev03"
            folder = root / "private/dev03/s12"
            out.mkdir(parents=True)
            folder.mkdir(parents=True)
            data = folds.to_csv(index=False).encode()
            (folder / "folds.csv").write_bytes(data)
            pd.DataFrame(
                {"seed": [12], "sha256": [hashlib.sha256(data).hexdigest()]}
            ).to_csv(out / "repeat_partitions.csv", index=False)
            balance = medial.partitions(root, d, ref)
            test = balance[balance.role == "test"]
            self.assertEqual(
                test.groupby("target").positive.sum().to_dict(),
                {"size": 59, "dominant": 30},
            )
            with self.assertRaises(ValueError):
                medial.partitions(root, d, ref.assign(dominant=False))
            (folder / "folds.csv").write_bytes(data + b"\n")
            with self.assertRaises(ValueError):
                medial.partitions(root, d, ref)
