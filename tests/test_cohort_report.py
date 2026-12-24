"""Consistency checks on synthetic plans, receipts, failed loads and patient sides."""

import csv
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from oai.cohort_archive import Stop, store, write_plan
from oai.cohort_report import check_bytes, reconcile, strata
from tests.test_cohort_archive import fixture


class VerifyTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        row, self.data, _ = fixture()
        self.row = {**row, "pa_date": "2000-01-01", "sides": "L"}
        self.plan = [self.row]
        write_plan(self.root, self.plan)
        base = self.root / "private/baseline04"
        base.mkdir()
        (base / "pilot_receipts.jsonl").touch()
        self.dest = self.root / "data/raw" / self.row["filename"]
        self.log = self.root / "private/cohort01/header_qc.csv"
        self.qcfile()

    def qcfile(self, **fix):
        record = {
            k: self.row[k] for k in ["id", "filename", "pa_barcode", "pa_date", "pilot"]
        }
        record.update(state="read", decoded=1, exact_match=1, dynamic_range=1, flags="")
        record.update(fix)
        with self.log.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=record.keys())
            writer.writeheader()
            writer.writerow(record)

    def test_pending_and_verified(self):
        row = reconcile(self.root, self.plan, False)[0]
        self.assertEqual(row["state"], "pending")
        self.assertEqual(row["decoded"], 0)
        store(self.root, self.row, self.data)
        ok = reconcile(self.root, self.plan, True)[0]
        self.assertEqual(ok["state"], "received")
        self.assertEqual(ok["sha256"], hashlib.sha256(self.data).hexdigest())
        self.assertEqual(ok["decoded"], 1)
        self.dest.write_bytes(bytes(len(self.data)))
        with self.assertRaises(Stop):
            reconcile(self.root, self.plan, True)

    def test_bad_digest_and_held_identity(self):
        self.row["id"] = "0000002"
        self.qcfile(id="0000002")
        self.assertFalse(store(self.root, self.row, self.data))
        result = reconcile(self.root, self.plan, True)[0]
        self.assertEqual(result["state"], "held")
        self.assertEqual(result["header_match"], 0)
        self.assertEqual(result["decoded"], 0)
        held = self.root / "private/cohort01/holds" / self.dest.name
        with self.assertRaises(Stop):
            check_bytes(held, self.row, "0" * 64)

    def test_stale_header_and_missing_receipt(self):
        self.qcfile(pa_barcode="016600000002")
        with self.assertRaises(Stop):
            reconcile(self.root, self.plan, False)
        self.qcfile()
        self.dest.write_bytes(self.data)
        with self.assertRaises(ValueError):
            reconcile(self.root, self.plan, True)

    def test_keyed_sides_and_preserved_hold(self):
        text = (
            "id,side,visit,pa_barcode,pa_date,project,hold_acquisition,positive\n"
            + "".join(
                f"0000001,{side},V00,016600000001,2000-01-01,22,{hold},True\n"
                for side, hold in [("L", "False"), ("R", "True")]
            )
        )
        with patch("oai.cohort_report.stratify", side_effect=lambda x: x):
            sets = strata(io.StringIO(text), self.plan)
            self.assertEqual(list(sets["acquisition"].side), ["L"])
            self.assertEqual(list(sets["held_back"].side), ["R"])
            with self.assertRaises(Stop):
                strata(io.StringIO(text), [{**self.row, "sides": "LR"}])
