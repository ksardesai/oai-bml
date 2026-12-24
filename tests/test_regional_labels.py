"""Synthetic subregional labels and original-order round trips."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from oai import regional_labels as regions
except ModuleNotFoundError as error:
    if error.name not in {
        "pyreadstat",
        "torch",
        "torchvision",
        "sklearn",
        "threadpoolctl",
        "scipy",
        "PIL",
        "pydicom",
    }:
        raise
    raise unittest.SkipTest("Use the isolated training environment.") from None


def examples():
    d = pd.DataFrame(
        {
            "id": ["a", "a", "b", "c", "d"],
            "side": ["L", "R", "R", "L", "R"],
            "project": ["22", "22", "65", "30", "30"],
            "site": ["A", "A", "D", "B", "E"],
            "kl": [0, 1, 2, 3, 4],
            "frequent": [1.0, 0.0, 1.0, np.nan, 0.0],
            "positive": [True, True, True, True, False],
            "dominant": pd.array([True, True, False, None, False], dtype="boolean"),
        }
    )
    for area in regions.native.REGIONS:
        d["size_" + area] = 0
        d["fraction_" + area] = [0.0, 0.0, 0.0, np.nan, np.nan]
    for n, s in ((0, "LTA"), (1, "LTP"), (1, "MFC"), (2, "MTP"), (3, "LFP")):
        d.loc[n, "size_" + s] = 2
        if n < 2:
            d.loc[n, "fraction_" + s] = 3
    d.loc[2, "fraction_MTA"] = 3
    d.loc[2, "size_MTA"] = 1
    return d


class RegionTests(unittest.TestCase):
    def test_regions_and_missingness(self):
        d = examples()
        frames = {k: regions.regional(d, k) for k in regions.REGIONS}
        regions.validate_union(frames, d)
        self.assertEqual(
            frames["mf"]["size"].tolist(), [False, True, False, False, False]
        )
        self.assertFalse(frames["mt"].dominant.any())
        self.assertTrue(frames["mt"].at[2, "size"])
        self.assertTrue(pd.isna(frames["lf"].at[3, "dominant"]))
        self.assertFalse(frames["lt"].at[3, "dominant"])
        self.assertEqual(frames["lt"].dominant.sum(), 2)
        frames["mf"].loc[4, "size"] = True
        with self.assertRaises(ValueError):
            regions.validate_union(frames, d)
        with self.assertRaises(ValueError):
            regions.regional(d, "patella")
        d.loc[3, "fraction_LFP"] = 0
        with self.assertRaises(ValueError):
            regions.regional(d, "lf")

    def test_two_femoral_fields(self):
        y, z = regions.endpoints(
            [[1, 2], [2, 1], [3, 2], [0, 0]],
            [[3, 0], [None, 3], [None, 3], [None, None]],
        )
        np.testing.assert_equal(y, [True, True, True, False])
        self.assertTrue(z.equals(pd.array([False, None, True, False], dtype="boolean")))
        for s, f in [
            ([[0]], [[0]]),
            ([[3, 2]], [[3]]),
            ([[1, 4]], [[0, 0]]),
            ([[1, 0.5]], [[1, 0]]),
            ([[2, 1]], [[4, 0]]),
            ([[np.nan, 1]], [[1, 1]]),
        ]:
            with self.assertRaises(ValueError):
                regions.endpoints(s, f)

    def test_site_project_coverage(self):
        d = examples()
        a = regions.coverage(regions.regional(d, "lt"), d.site, "lt").set_index(
            ["site", "project", "group"], verify_integrity=True
        )
        b = a.loc["A", "All", "KL 0-1"]
        self.assertEqual(
            (b.people, b.knees, b.dominant_positive, b.dominant_positive_people),
            (1, 2, 2, 1),
        )
        self.assertEqual(a.loc[("All", "22", "All"), "matched_knees"], 2)
        self.assertEqual(a.loc[("C", "All", "All"), "knees"], 0)
        self.assertTrue(pd.isna(a.loc[("C", "All", "All"), "dominant_prevalence"]))

    def test_round_trip_and_digest(self):
        d = regions.regional(examples(), "lf")
        data = d.loc[np.arange(2016) % len(d)].reset_index(drop=True)
        data["id"] = [f"{i % 1752:07d}" for i in data.index]
        data["side"] = np.where(data.index < 1752, "R", "L")
        buf = data.to_csv(index=False).encode()
        record = {
            "areas": regions.REGIONS["lf"],
            "sha256": hashlib.sha256(buf).hexdigest(),
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = regions.reference_file("lf")
            regions.publish(
                root, {path: buf, regions.MANIFEST: json.dumps({"lf": record}).encode()}
            )
            self.assertTrue(regions.read(root, "lf").equals(data))
            (root / path).write_bytes(buf + b"\n")
            with self.assertRaises(ValueError):
                regions.read(root, "lf")
