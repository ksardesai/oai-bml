"""Synthetic projections only. Do not use real film keys here."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from audit.audit import sizes
from oai.cohort_archive import Stop
from oai.projection_check import archive_forms, scenarios


class ProjectionCheck(unittest.TestCase):
    def setUp(self):
        self.plan = [
            {"id": i, "pa_barcode": "bar" + i, "pa_date": "2000-01-01", "sides": s}
            for i, s in [("a", "RL"), ("b", "L")]
        ]
        self.data = pd.DataFrame(
            [
                {
                    **r,
                    "side": s,
                    "visit": "V00",
                    "positive": s == "R",
                    "hold_acquisition": False,
                    **dict.fromkeys(sizes, 0),
                    sizes[-1]: 2 if s == "R" else 1,
                }
                for r in self.plan
                for s in r["sides"]
            ]
        )

    def test_link_by_study_side(self):
        before = self.data.copy(deep=True)
        result = scenarios(self.data, self.plan, {("a", "bara")})
        self.assertEqual(len(result["planned"]), 3)
        self.assertEqual(
            set(result), {"planned", "ap_tagged", "sensitivity_without_ap_tags"}
        )
        self.assertEqual(result["planned"].positive.sum(), 1)
        self.assertEqual(len(result["ap_tagged"]), 2)
        self.assertEqual(result["ap_tagged"].positive.sum(), 1)
        self.assertEqual(len(result["sensitivity_without_ap_tags"]), 1)
        self.assertFalse(result["sensitivity_without_ap_tags"].positive.any())
        pd.testing.assert_frame_equal(self.data, before)

    def test_reject_bad_link_and_grade(self):
        with self.assertRaises(Stop):
            scenarios(self.data, self.plan, {("a", "barb")})
        for key, value in [(sizes[0], 4), ("positive", False), ("side", "L")]:
            changed = self.data.copy()
            changed.loc[0, key] = value
            with self.assertRaises(Stop):
                scenarios(changed, self.plan, {("a", "bara")})

    def test_preserve_saved_revisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp)
            for data in (b"first", b"first", b"second"):
                archive_forms(private, {"ap60": data})
            snapshots = list(private.rglob("ap60.csv"))
            self.assertEqual(len(snapshots), 2)
            self.assertEqual({p.read_bytes() for p in snapshots}, {b"first", b"second"})
            self.assertTrue(all(not p.stat().st_mode & 0o077 for p in snapshots))
