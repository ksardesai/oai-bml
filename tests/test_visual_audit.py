"""Selection never uses labels or clinical judgements."""

import unittest

from oai.screening_zip import Stop
from oai.visual_audit import select


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"filename": str(n), "pilot": str(int(n < 10))} for n in range(1752)
        ]
        self.pilot = {str(n): f"PA{n + 1:03d}" for n in range(10)}
        self.first = {str(n): f"PA{n + 1:03d}" for n in range(10, 50)}

    def test_fixed_quota(self):
        got = select(self.rows, self.pilot, self.first)
        self.assertEqual(len({v[0] for v in got}), 1752)
        self.assertEqual(sum(v[2] == "random" for v in got), 171)
        self.assertFalse(any(v[2] == "random" for v in got[:50]))
        for row in self.rows:
            row["flags"] = "changed"
            row["outcome"] = True
        self.assertEqual(got, select(self.rows, self.pilot, self.first))

    def test_mismatched_first_batch(self):
        self.rows[10], self.rows[51] = self.rows[51], self.rows[10]
        with self.assertRaises(Stop):
            select(self.rows, self.pilot, self.first)
