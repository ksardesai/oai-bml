"""Synthetic offline tests of the AP-tagged review queue."""

import tempfile
import unittest
import zlib
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from pydicom import dcmread

from oai import next_review
from oai.cohort_image_qc import run as scan
from oai.pilot_qc import csv_rows
from tests.test_cohort_image_qc import film
from tests.test_next_review import write


class APReview(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        private = self.root / "private"
        folder = private / "cohort01"
        self.dest = private / "ap60"
        self.qc = folder / "header_qc.csv"
        self.allocation = folder / "audit_allocation.csv"
        link = private / "baseline04/knee_linkage.csv"
        raw = self.root / "data/raw"
        for path in (folder, link.parent, raw / "pa", raw / "pa_cohort"):
            path.mkdir(parents=True)

        rows, links = [], []
        for i in range(1, 53):
            pilot = i <= 10
            name = (
                f"pa/screening_{i:02d}.dcm" if pilot else f"pa_cohort/film_{i:04d}.dcm"
            )
            pid, barcode = f"{i:07d}", f"0166{i:08d}"
            view = "AP" if i > 50 else "PA"
            data = film(PatientID=pid, AccessionNumber=barcode, ViewPosition=view)
            if i == 51:
                # Change the file-meta UID only. Preserve the dataset UID.
                uid = dcmread(BytesIO(data)).SOPInstanceUID.encode("ascii")
                tail = b"1" if uid[-1:] != b"1" else b"2"
                data = data.replace(uid, uid[:-1] + tail, 1)
            # Toggle one bit in the final synthetic pixel to put both AP films
            # after the first 40 in actual CRC order, without changing any tags.
            if (zlib.crc32(data) >= 2**31) != (view == "AP"):
                data = data[:-1] + bytes([data[-1] ^ 2])
            (raw / name).write_bytes(data)
            fields = {"id": pid, "pa_barcode": barcode, "pa_date": "2004-01-02"}
            rows.append(
                dict(
                    fields,
                    filename=name,
                    pilot=int(pilot),
                    crc32=zlib.crc32(data),
                    offset=i * 2048,
                    bytes=len(data),
                )
            )
            links.append(dict(fields, side="R", visit="V00"))
        rows.sort(key=lambda r: (r["crc32"], r["offset"]))
        assignments = []
        for i, row in enumerate(rows, 1):
            if i <= 50:
                pilot = row["pilot"]
                allocation = "pilot" if pilot else "first40"
                code = f"PA{i:03d}"
            else:
                allocation = "random" if i == 51 else "other"
                code = f"QA{53 - i:04d}"
            assignments.append(
                {
                    "filename": row["filename"],
                    "review_code": code,
                    "allocation": allocation,
                }
            )
        self.expected = [("QA0001", rows[-1]["id"]), ("QA0002", rows[-2]["id"])]
        write(folder / "plan.csv", rows)
        write(link, links)
        write(self.allocation, assignments)
        scan(self.root, decode=True)
        constants = patch.multiple(next_review, AP_COHORT_SIZE=52, AP_COUNT=2)
        constants.start()
        self.addCleanup(constants.stop)

    def test_preview_build_and_preserve_review(self):
        preview = next_review.run(self.root, ap_tagged=True)
        self.assertTrue(preview["ready"], preview)
        self.assertEqual(preview["selected"], 2)
        self.assertFalse(self.dest.exists())
        result = next_review.run(self.root, ap_tagged=True, build=True)
        self.assertGreater(result["built_bytes"], 0)
        manifest = csv_rows(self.dest / "manifest.csv")
        self.assertEqual(sum("sop_uid_mismatch" in r["flags"] for r in manifest), 1)
        self.assertEqual(
            [(r["review_code"], r["id"]) for r in manifest],
            self.expected,
        )
        review = self.dest / "review.csv"
        self.assertEqual(
            csv_rows(review),
            [
                {"review_code": code, "reviewer": "", "projection": "", "notes": ""}
                for code in ("QA0001", "QA0002")
            ],
        )
        self.assertEqual(
            sorted(p.name for p in (self.dest / "review_images").glob("*.png")),
            ["QA0001.png", "QA0002.png"],
        )
        page = (self.dest / "review.html").read_text()
        self.assertIn("AP-tagged films", page)
        self.assertIn("indeterminate", page)
        self.assertNotIn("sop_uid_mismatch", page)
        for code in ("QA0001", "QA0002"):
            self.assertIn(code, page)
        for token in ("PRIVATE^SUBJECT", "film_0051", "0000052", "016600000051"):
            self.assertNotIn(token, page)
        review.write_text("preserve reviewer decisions")
        with self.assertRaises(FileExistsError):
            next_review.run(self.root, ap_tagged=True, build=True)
        self.assertEqual(review.read_text(), "preserve reviewer decisions")

    def test_stale_view_outside_selected_group(self):
        rows = csv_rows(self.qc)
        next(r for r in rows if r["view"] == "PA")["view"] = ""
        write(self.qc, rows)
        with self.assertRaisesRegex(ValueError, "Stale view"):
            next_review.run(self.root, ap_tagged=True, build=True)
        self.assertFalse(self.dest.exists())

    def test_lateral_film_cannot_fill_ap_quota(self):
        path = self.root / "data/raw/pa_cohort/film_0051.dcm"
        path.write_bytes(
            film(PatientID="0000051", AccessionNumber="016600000051", ViewPosition="LL")
        )
        scan(self.root, decode=True)
        with self.assertRaisesRegex(ValueError, "AP-tagged count"):
            next_review.run(self.root, ap_tagged=True, build=True)
        self.assertFalse(self.dest.exists())

    def test_changed_pixels_block_entire_publication(self):
        path = self.root / "data/raw/pa_cohort/film_0051.dcm"
        data = path.read_bytes()
        path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        result = next_review.run(self.root, ap_tagged=True, build=True)
        self.assertFalse(result["ready"])
        code = next(code for code, pid in self.expected if pid == "0000051")
        self.assertEqual(result["blocked"], {code: ["source_crc"]})
        self.assertFalse(self.dest.exists())

    def test_duplicate_code_or_wrong_allocation(self):
        rows = csv_rows(self.allocation)
        for change in (
            {"review_code": rows[-2]["review_code"]},
            {"review_code": "PA051"},
            {"allocation": "first40"},
        ):
            with self.subTest(change=change):
                write(self.allocation, [*rows[:-1], dict(rows[-1], **change)])
                with self.assertRaises(ValueError):
                    next_review.run(self.root, ap_tagged=True, build=True)
                self.assertFalse(self.dest.exists())
