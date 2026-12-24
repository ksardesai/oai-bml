"""Synthetic checks of the viewer's saved responses."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from oai.next_review import AP_FORM, FORM
from oai.projection_check import archive_forms
from oai.review_progress import (
    CLEAR,
    QUALITY_ONLY,
    check_forms,
    clarified_status,
    snapshot_id,
)
from oai.screening_zip import Stop
from oai.visual_audit import encoded


class ReviewProgress(unittest.TestCase):
    def setUp(self):
        self.screen = [
            {
                **dict.fromkeys(FORM, ""),
                "review_code": "PA011",
                "reviewer": "test",
                "side": s,
                **CLEAR,
            }
            for s in "RL"
        ]
        self.ap = [{**dict.fromkeys(AP_FORM, ""), "review_code": "QA0001"}]

    def result(self):
        status, view = check_forms(self.screen, self.ap, {"PA011"}, {"QA0001"})
        return status["PA011"], view["QA0001"]

    def test_projection_is_separate(self):
        self.assertEqual(self.result(), ("all_clear", "pending"))
        self.ap[0]["projection"] = "PA"
        self.assertEqual(self.result()[1], "pending")
        self.ap[0].update(reviewer="test", projection="indeterminate")
        self.assertEqual(self.result(), ("all_clear", "indeterminate"))

    def test_missing_uncertain_and_conflicting(self):
        self.screen[0]["native"] = ""
        self.assertEqual(self.result()[0], "incomplete")
        self.screen[0]["notes"] = "[Native status unresolved]"
        self.assertEqual(self.result()[0], "other_or_uncertain")
        self.screen[1]["hardware"] = "arthroplasty"
        self.assertEqual(self.result()[0], "conflict")

    def test_changed_keys_and_duplicates_rejected(self):
        self.screen[0]["side"] = "L"
        with self.assertRaises(Stop):
            self.result()
        self.screen[0]["side"] = "R"
        self.ap[0]["review_code"] = "QA0002"
        with self.assertRaises(Stop):
            self.result()


class QualityClarification(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.private = Path(tmp.name)
        self.path = self.private / "ap60/clarification.json"
        self.path.parent.mkdir()
        rows = [
            {
                "review_code": f"QA{i:04d}",
                "reviewer": "test",
                "projection": "AP",
                "notes": "",
            }
            for i in range(1, 61)
        ]
        self.views = {r["review_code"]: r["projection"] for r in rows}
        self.form = encoded(rows)
        self.manifest = b"synthetic manifest"
        forms = {"review40": b"screening", "ap60": self.form}
        archive_forms(self.private, forms)
        self.data = {
            "schema": "ap60-clarification-v1",
            "source": "study_lead_clarification",
            "recorded_at_utc": "2000-01-01T00:00:00+00:00",
            "recorded_by": "test",
            "scope": "all_films_in_bound_manifest",
            "films": 60,
            "original_choice": "AP",
            "meaning": "visual_quality_approved",
            "projection": "unknown",
            "clarification": "Synthetic quality-only approval.",
            "manifest_sha256": hashlib.sha256(self.manifest).hexdigest(),
            "review_sha256": hashlib.sha256(self.form).hexdigest(),
            "snapshot": snapshot_id(forms),
        }
        self.path.write_text(json.dumps(self.data))

    def apply(self):
        return clarified_status(self.private, self.views, self.form, self.manifest)

    def test_quality_only_and_no_original_changes(self):
        original = self.path.read_bytes()
        self.assertEqual(self.apply(), dict.fromkeys(self.views, QUALITY_ONLY))
        self.assertEqual(QUALITY_ONLY, "visual_quality_approved_projection_unknown")
        self.assertEqual(set(self.views.values()), {"AP"})
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(self.apply(), dict.fromkeys(self.views, QUALITY_ONLY))

    def test_require_exact_original_batch(self):
        for field in ("form", "manifest"):
            before = getattr(self, field)
            setattr(self, field, before + b"changed")
            with self.assertRaises(Stop):
                self.apply()
            setattr(self, field, before)
        self.views["QA0001"] = "pending"
        with self.assertRaises(Stop):
            self.apply()
        del self.views["QA0001"]
        with self.assertRaises(Stop):
            self.apply()

    def test_reject_changed_meaning_and_missing_record(self):
        for key, value in [
            ("projection", "PA"),
            ("projection", "AP"),
            ("meaning", "eligible"),
            ("scope", "another_batch"),
            ("snapshot", "../other"),
            ("films", 59),
        ]:
            self.path.write_text(json.dumps({**self.data, key: value}))
            with self.assertRaises(Stop):
                self.apply()
        self.path.unlink()
        with self.assertRaises(Stop):
            self.apply()

    def test_reject_changed_checkpoint(self):
        checkpoint = next(self.private.rglob("ap60.csv"))
        checkpoint.write_bytes(b"changed")
        with self.assertRaises(Stop):
            self.apply()
