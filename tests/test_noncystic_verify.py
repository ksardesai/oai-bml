"""No OAI rows. Synthetic composition and release checks."""

import unittest

import numpy as np
import pandas as pd

from oai import noncystic_verify as verify


class Reference(unittest.TestCase):
    def test_same_site_including_unknowns(self):
        # Fraction elsewhere, known positive plus unknown, near-miss plus unknown,
        # no large region, measured zero, and noncystic grade 3 with large size.
        s = np.zeros((6, 10))
        f = np.full((6, 10), np.nan)
        s[:, 0] = [2, 2, 2, 1, 3, 2]
        s[:3, 1] = [1, 3, 2]
        f[:, 0] = [2, 3, 2, np.nan, 0, 3]
        f[0, 1] = 3
        positive, result = verify.endpoints(s, f)
        self.assertEqual(positive.tolist(), [True, True, True, False, True, True])
        self.assertTrue(
            result.equals(
                pd.array([False, True, pd.NA, False, False, True], dtype="boolean")
            )
        )

    def test_grade_validity(self):
        valid = np.zeros((1, 10))
        for value in (np.nan, 0.5, -1, 4):
            bad = valid.copy()
            bad[0, 0] = value
            with self.assertRaises(ValueError):
                verify.endpoints(bad, valid)
            if np.isfinite(value):
                with self.assertRaises(ValueError):
                    verify.endpoints(valid, bad)
        with self.assertRaises(ValueError):
            verify.endpoints(valid[:, :9], valid[:, :9])

    def test_read_order(self):
        table = pd.DataFrame(np.zeros((3, 20)), columns=verify.SIZES + verify.FRACTIONS)
        table["id"], table["side"], table["project"] = "abc", "R", ["22", "30", "65"]
        table.loc[1, verify.FRACTIONS] = np.nan
        table.loc[0, verify.FRACTIONS[0]] = np.nan
        self.assertEqual(verify.choose(table).project.iloc[0], "65")
        table.loc[0, verify.FRACTIONS[0]] = 1
        self.assertEqual(verify.choose(table).project.iloc[0], "22")
        table.loc[[0, 2], verify.SIZES[1]] = np.nan
        self.assertEqual(verify.choose(table).project.iloc[0], "30")
        with self.assertRaises(ValueError):
            verify.choose(pd.concat([table, table]))
        table.loc[1, verify.FRACTIONS[0]] = 0
        with self.assertRaises(ValueError):
            verify.choose(table)

    def test_missing_frequency_categories(self):
        body = (
            "TEST Frequency Percent\nCumulative\nFrequency\nCumulative\nPercent\n"
            ".: Missing Form 1 10.00 1 10.00\n"
            ".M: Missing 2 20.00 3 30.00\n"
            ".U: Unable 3 30.00 6 60.00\n"
            "0: None 4 40.00 10 100.00\n"
        )
        self.assertEqual(
            verify.frequencies(body, "TEST"), {".": 1, ".M": 2, ".U": 3, "0": 4}
        )
        with self.assertRaises(ValueError):
            verify.frequencies(body.replace("3 30.00 6", "3 30.00 5"), "TEST")


if __name__ == "__main__":
    unittest.main()
