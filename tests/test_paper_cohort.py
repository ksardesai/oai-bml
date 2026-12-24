"""Synthetic participant- and knee-level checks for the manuscript cohort table."""

import unittest

import pandas as pd

from oai import paper_cohort as c


def sample():
    return pd.DataFrame(
        {
            "id": list("aabc"),
            "side": list("LRLR"),
            "age": [60, 60, 70, 80],
            "bmi": [None, None, 25.0, 30.0],
            "sex": list("FFMM"),
            "kl": [0, 4, 0, 2],
            "jsn_m": [0, 1, 0, 2],
            "jsn_l": [1, 2, 0, 0],
            "womac": [0, 4, 0, 6],
            "frequent": [None, 1, 0, 1],
            "days_to_mri_proxy": [5, 10, 2, 31],
            "positive": [False, True, False, True],
        }
    )


def screening():
    return sample().assign(
        visit="V00",
        pa_linked=True,
        pa_exams=1,
        replacement_flag=False,
        xr_replacement=0,
        xr_project=15,
        pa_failed=[False, False, True, False],
        technical_flag=[False, False, True, False],
        mri_source_failure=[False, False, True, False],
        days_to_mri_proxy=[5, 10, None, -2],
        series_rows=5,
        mri_series_types=5,
        mri_date_count=1,
        hold_acquisition=[False, False, True, True],
        pa_date="2020-02-01",
        mri_date=["2020-02-06", "2020-02-11", None, "2020-01-30"],
    )


class Cohort(unittest.TestCase):
    def test_distinct_participants_with_discordant_knees(self):
        d = c.summarize(sample()).set_index("characteristic")
        self.assertEqual(d.loc["Participants"].tolist(), ["3", "2", "2"])
        self.assertEqual(d.loc["Knees"].tolist(), ["4", "2", "2"])
        self.assertEqual(
            d.loc["Female sex"].tolist(), ["1 (33.3)", "1 (50.0)", "1 (50.0)"]
        )
        self.assertEqual(d.loc["Age, years", "overall"], "70.0 (10.0)")
        self.assertEqual(d.loc["Frequent knee symptoms", "overall"], "2 (66.7)")
        self.assertEqual(d.loc["Missing BMI", "overall"], "1")
        self.assertEqual(d.loc["WOMAC pain (0–20)", "overall"], "2 [0–4.5]")
        self.assertEqual(d.loc["Interval ≤30 days", "overall"], "3 (75.0)")

    def test_inconsistent_person_fields_or_repeated_knee_fail(self):
        d = sample()
        for k, bad in [
            ("sex", "M"),
            ("age", 59),
            ("bmi", 30),
            ("side", "R"),
            ("kl", 6),
            ("womac", -1),
        ]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                error = d.copy()
                error.loc[0, k] = bad
                c.describe(error)

    def test_overlapping_holds_counted_once(self):
        keep, holds = c.select(screening())
        self.assertEqual(len(keep), 2)
        self.assertEqual(sum(holds.values()), 2)
        self.assertEqual(list(holds.values()), [1, 0, 0, 0, 1])

    def test_changed_holds_dates_visits_and_linkage_rejected(self):
        for k, bad in [
            ("days_to_mri_proxy", 4),
            ("series_rows", 6),
            ("hold_acquisition", True),
            ("visit", "V01"),
            ("replacement_flag", True),
            ("pa_linked", False),
        ]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                d = screening()
                d.loc[0, k] = bad
                c.select(d)
