"""Synthetic source and cohort checks for the five-site medial MRI outcome."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    from oai import medial_joint as joint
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
    t = pd.DataFrame(
        {
            "id": ["A", "A", "B", "C", "D", "E"],
            "side": ["R", "L", "R", "L", "R", "L"],
            "kl": [1, 1, 2, 3, 4, 0],
            "project": ["22", "22", "30", "65", "30", "65"],
            "size": [True, False, True, True, False, False],
            "dominant": pd.array(
                [True, False, None, True, False, False], dtype="boolean"
            ),
            "frequent": [0.0, 0.0, 1.0, 1.0, 0.0, np.nan],
        }
    )
    f = t.copy()
    f["size"] = [False, True, False, True, True, False]
    f["dominant"] = pd.array([False, True, False, True, None, False], dtype="boolean")
    return t, f


class JointTests(unittest.TestCase):
    def test_same_location(self):
        sizes = [
            [2, 1, 0, 0, 0],
            [0, 0, 0, 2, 0],
            [0, 0, 2, 1, 3],
            [1, 1, 1, 1, 1],
            [0, 0, 0, 0, 2],
        ]
        fractions = [
            [1, 3, 3, 3, 3],
            [None] * 5,
            [None, None, None, None, 3],
            [None] * 5,
            [0, 0, 0, 0, 0],
        ]
        y, p = joint.summarize_raw(sizes, fractions)
        self.assertEqual(y.tolist(), [True, True, True, False, True])
        self.assertTrue(
            p.equals(pd.array([False, None, True, False, False], dtype="boolean"))
        )
        for wrong in (np.nan, 0.5, 4, -1):
            with self.assertRaises(ValueError):
                joint.summarize_raw([[0, 0, 0, 0, wrong]], [[0] * 5])
        with self.assertRaises(ValueError):
            joint.summarize_raw([[0] * 5], [[0] * 4])
        with self.assertRaises(ValueError):
            joint.summarize_raw([[0] * 5], [[0, 0, 0, 0, 4]])

    def test_union(self):
        t, f = sample()
        d = joint.union(t, f)
        self.assertEqual(d["size"].tolist(), [True, True, True, True, True, False])
        self.assertTrue(
            d.dominant.array.equals(
                pd.array([True, True, None, True, None, False], dtype="boolean")
            )
        )
        f.loc[2, "dominant"] = True
        self.assertTrue(joint.union(t, f).loc[2, "dominant"])
        for changed in (
            f.iloc[::-1],
            f.assign(kl=0),
            f.assign(project="22"),
            f.assign(side="R"),
        ):
            with self.assertRaises(ValueError):
                joint.union(t, changed)

    def test_overlap_counts_knees_and_people(self):
        t, f = sample()
        data = {"mt": t, "mf": f, "medial": joint.union(t, f)}
        rows = joint.overlap(data).set_index(
            ["group", "target", "category"], verify_integrity=True
        )
        self.assertEqual(rows.loc[("All", "size", "Both"), "knees"], 1)
        self.assertEqual(rows.loc[("All", "size", "Either"), "knees"], 3)
        self.assertEqual(rows.loc[("All", "dominant", "Either"), "people"], 2)
        self.assertEqual(rows.loc[("KL 0-1", "dominant", "Either"), "knees"], 2)
        self.assertEqual(rows.loc[("KL 0-1", "dominant", "Either"), "people"], 1)
        data["medial"].loc[0, "size"] = False
        with self.assertRaises(ValueError):
            joint.overlap(data)

    def test_frozen_file_and_provenance(self):
        t, f = sample()
        data = {"mt": t, "mf": f, "medial": joint.union(t, f)}
        with (
            tempfile.TemporaryDirectory() as work,
            patch.object(joint.source, "read", side_effect=lambda _, key: data[key]),
        ):
            root = Path(work)
            joint.save(root, data)
            self.assertTrue(joint.read(root).equals(data["medial"]))
            t.loc[0, "dominant"] = False
            with self.assertRaises(ValueError):
                joint.read(root)
            t.loc[0, "dominant"] = True
            file = root / joint.REFERENCE
            file.write_bytes(file.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                joint.read(root)
