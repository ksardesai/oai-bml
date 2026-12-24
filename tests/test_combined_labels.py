"""Synthetic checks for lateral and whole tibiofemoral MRI references."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

try:
    from oai import combined_labels as labels
except ModuleNotFoundError as exc:
    if exc.name not in {
        "torch",
        "torchvision",
        "pyreadstat",
        "scipy",
        "sklearn",
        "threadpoolctl",
        "PIL",
        "pydicom",
    }:
        raise
    raise unittest.SkipTest("Use the training environment.") from None


def sample():
    template = pd.DataFrame(
        {
            "id": ["x", "x", "y", "z", "w", "v"],
            "side": ["R", "L", "R", "L", "R", "L"],
            "kl": [0, 0, 1, 3, 2, 4],
            "project": ["22", "22", "30", "65", "30", "65"],
            "size": False,
            "dominant": pd.array([False] * 6, dtype="boolean"),
            "frequent": 0.0,
        }
    )
    lt, lf, medial = [template.copy() for _ in range(3)]
    lt.loc[[0, 2, 3], "size"] = True
    lt.loc[[0, 3], "dominant"] = True
    lt.loc[2, "dominant"] = pd.NA
    lf.loc[[1, 3], "size"] = True
    lf.loc[[1, 3], "dominant"] = True
    medial.loc[[1, 4, 5], "size"] = True
    medial.loc[1, "dominant"] = True
    medial.loc[4, "dominant"] = pd.NA
    return {"lt": lt, "lf": lf, "medial": medial}


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.rows = sample()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        a = patch.object(
            labels.source, "read", side_effect=lambda _, region: self.rows[region]
        )
        b = patch.object(
            labels.medial, "read", side_effect=lambda _: self.rows["medial"]
        )
        a.start()
        b.start()
        self.addCleanup(a.stop)
        self.addCleanup(b.stop)
        self.frames = {k: labels.merged(self.root, k) for k in labels.REGIONS}

    def test_boundaries_and_missing(self):
        lateral = self.frames["lateral"]
        whole = self.frames["whole"]
        self.assertEqual(list(lateral), labels.source.medial.COLUMNS)
        self.assertEqual(
            lateral["size"].tolist(), [True, True, True, True, False, False]
        )
        self.assertTrue(whole["size"].all())
        self.assertTrue(
            lateral.dominant.array.equals(
                pd.array([True, True, None, True, False, False], dtype="boolean")
            )
        )
        self.assertTrue(
            whole.dominant.array.equals(
                pd.array([True, True, None, True, None, False], dtype="boolean")
            )
        )
        with self.assertRaises(ValueError):
            labels.read(self.root, "unknown")

    def test_reject_mislinked_sides_or_projects(self):
        self.rows["medial"].loc[0, "side"] = "L"
        with self.assertRaises(ValueError):
            labels.merged(self.root, "whole")
        self.rows["lt"].loc[0, "project"] = "65"
        with self.assertRaises(ValueError):
            labels.merged(self.root, "lateral")

    def test_overlap_paired_counts(self):
        lateral = self.frames["lateral"]
        whole = self.frames["whole"]

        def rows(*args):
            return labels.overlap(*args).set_index(
                ["group", "target", "category"], verify_integrity=True
            )

        a = rows("lateral", self.rows["lt"], self.rows["lf"], lateral)
        b = rows("whole", self.rows["medial"], lateral, whole)
        self.assertEqual(a.loc[("All", "size", "Both"), "knees"], 1)
        self.assertEqual(a.loc[("All", "size", "Either"), "knees"], 3)
        self.assertEqual(a.loc[("KL 0-1", "dominant", "Either"), "people"], 1)
        self.assertEqual(b.loc[("All", "size", "Either"), "knees"], 4)
        self.assertEqual(b.loc[("All", "dominant", "Either"), "knees"], 3)
        self.assertEqual(b.loc[("All", "dominant", "Both"), "knees"], 1)
        self.assertEqual(b.loc[("All", "dominant", "Lateral only"), "knees"], 2)
        with self.assertRaises(ValueError):
            labels.overlap("whole", self.rows["medial"], lateral, lateral)

    def test_safe_round_trip_and_tampering(self):
        labels.save(self.root, self.frames)
        labels.save(self.root, self.frames)
        for k, expected in self.frames.items():
            self.assertTrue(labels.read(self.root, k).equals(expected))
        self.rows["medial"].loc[5, "dominant"] = True
        with self.assertRaises(ValueError):
            labels.read(self.root, "whole")
        path = self.root / labels.reference_file("lateral")
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaises(ValueError):
            labels.read(self.root, "lateral")
        with self.assertRaises(ValueError):
            labels.save(self.root, self.frames)
