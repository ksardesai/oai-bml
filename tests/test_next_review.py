"""First-50 review helper using only synthetic studies and temporary folders."""

import csv
import json
import re
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from oai.cohort_image_qc import run as scan
from oai.next_review import run
from oai.pilot_qc import csv_rows
from tests.test_cohort_image_qc import film


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class FirstFifty(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.raw = self.root / "data/raw"
        self.private = self.root / "private"
        self.cohort = self.private / "cohort01"
        self.dest = self.private / "review40"
        self.pilot = self.private / "pilot02/review.csv"
        self.plan = self.cohort / "plan.csv"
        self.qc = self.cohort / "header_qc.csv"
        link = self.private / "baseline04/knee_linkage.csv"
        for path in (
            self.raw / "pa",
            self.raw / "pa_cohort",
            self.cohort,
            link.parent,
            self.pilot.parent,
        ):
            path.mkdir(parents=True)
        self.pilot.write_text("previous review")
        rows, links = [], []
        for i in range(51):
            pid = f"{i + 1:07d}"
            barcode = f"0166{i + 1:08d}"
            name = (
                f"pa/screening_{i + 1:02d}.dcm"
                if i < 10
                else f"pa_cohort/film_{i:04d}.dcm"
            )
            data = film(PatientID=pid, AccessionNumber=barcode, ViewPosition="")
            (self.raw / name).write_bytes(data)
            fields = {"id": pid, "pa_barcode": barcode, "pa_date": "2004-01-02"}
            rows.append(
                dict(
                    fields,
                    filename=name,
                    pilot=int(i < 10),
                    crc32=zlib.crc32(data),
                    offset=i * 2048,
                    bytes=len(data),
                    side="L",
                    outcome="sensitive",
                )
            )
            links.append(dict(fields, side="L", visit="V00"))
        rows.sort(key=lambda r: (r["crc32"], r["offset"]))
        self.new = [r for r in rows if not r["pilot"]]
        write(self.plan, rows)
        write(link, links)
        scan(self.root, decode=True)

    def test_preview_and_immutable_local_build(self):
        saved = {p: p.read_bytes() for p in (self.pilot, self.qc, self.plan)}
        with patch("oai.next_review.build_viewer") as render:
            check = run(self.root)
            render.assert_not_called()
        self.assertTrue(check["ready"], check)
        self.assertEqual(check["selected"], 40)
        self.assertEqual(check["built_bytes"], 0)
        self.assertEqual(len(check["review_flags"]), 40)
        self.assertFalse(self.dest.exists())
        result = run(self.root, build=True)
        self.assertGreater(result["built_bytes"], 0)
        self.assertLess(result["built_bytes"], check["estimated_bytes"])
        codes = [f"PA{i:03d}" for i in range(11, 51)]
        manifest = csv_rows(self.dest / "manifest.csv")
        self.assertEqual([r["id"] for r in manifest], [r["id"] for r in self.new[:40]])
        review = csv_rows(self.dest / "review.csv")
        self.assertEqual(
            [(r["review_code"], r["side"]) for r in review],
            [(code, side) for code in codes for side in "RL"],
        )
        for r in review:
            self.assertFalse(
                any(v for k, v in r.items() if k not in {"review_code", "side"})
            )
        page = (self.dest / "review.html").read_text()
        self.assertEqual(json.loads(re.search("const codes=(.*?);", page)[1]), codes)
        for word in (
            "sensitive",
            "PRIVATE^SUBJECT",
            "pa_cohort",
            "film_",
            manifest[0]["id"],
            manifest[0]["accession"],
        ):
            self.assertNotIn(word, page)
            self.assertNotIn(word, (self.dest / "review.csv").read_text())
        self.assertNotIn("sensitive", (self.dest / "manifest.csv").read_text())
        images = sorted((self.dest / "review_images").iterdir())
        self.assertEqual([p.stem for p in images], codes)
        for p in images:
            with Image.open(p) as image:
                self.assertEqual(image.size, (32, 16))
                self.assertEqual(image.info, {})
        for p in [self.dest, *self.dest.rglob("*")]:
            self.assertEqual(p.stat().st_mode & 0o077, 0)
        for p, data in saved.items():
            self.assertEqual(p.read_bytes(), data)
        (self.dest / "review.csv").write_text("preserve")
        with self.assertRaises(FileExistsError):
            run(self.root, build=True)
        self.assertEqual((self.dest / "review.csv").read_text(), "preserve")

    def test_missing_acquisition_date_retained_only_with_verified_study_date(self):
        row = self.new[0]
        file = self.raw / row["filename"]
        for day, ready in (("20040102", True), ("20040103", False)):
            data = film(
                PatientID=row["id"],
                AccessionNumber=row["pa_barcode"],
                AcquisitionDate="",
                StudyDate=day,
            )
            file.write_bytes(data)
            planned = csv_rows(self.plan)
            for item in planned:
                if item["filename"] == row["filename"]:
                    item["bytes"] = len(data)
            write(self.plan, planned)
            scan(self.root, decode=True)
            result = run(self.root)
            self.assertEqual(result["ready"], ready)
            if ready:
                self.assertIn(
                    "acquisition_date_missing", result["review_flags"]["PA011"]
                )

    def test_no_replacement_or_partial_publication(self):
        (self.raw / self.new[3]["filename"]).unlink()
        result = run(self.root, build=True)
        self.assertEqual(list(result["blocked"]), ["PA014"])
        self.assertEqual(result["selected"], 40)
        self.assertFalse(self.dest.exists())

    def test_wrong_header_linkage_dates_dimensions_polarity_and_uids(self):
        rows = csv_rows(self.qc)
        index = {r["filename"]: r for r in rows}
        for i, field in enumerate(
            (
                "patient_id",
                "accession",
                "study_date",
                "acquisition_date",
                "study_match",
                "series_match",
                "columns",
                "rows",
                "polarity",
                "image_uid",
                "decoded",
                "dynamic_range",
                "id",
                "pa_date",
            )
        ):
            index[self.new[i]["filename"]][field] = ""
        index[self.new[14]["filename"]]["study_uid"] = index[self.new[40]["filename"]][
            "study_uid"
        ]
        write(self.qc, rows)
        result = run(self.root, build=True)
        self.assertEqual(set(result["blocked"]), {f"PA{i:03d}" for i in range(11, 26)})
        self.assertFalse(self.dest.exists())

    def test_requires_pixel_checks(self):
        scan(self.root)
        result = run(self.root, build=True)
        self.assertEqual(len(result["blocked"]), 40)
        self.assertFalse(self.dest.exists())

    def test_crc_recheck_and_size_limit(self):
        with patch("oai.next_review.build_viewer") as render:
            result = run(self.root, build=True, max_mib=1)
            self.assertFalse(result["ready"])
            render.assert_not_called()
        target = self.raw / self.new[39]["filename"]
        data = bytearray(target.read_bytes())
        data[-1] ^= 1
        target.write_bytes(data)
        result = run(self.root, build=True)
        self.assertEqual(result["blocked"], {"PA050": ["source_crc"]})
        self.assertFalse(self.dest.exists())

    def test_no_staging_left_after_failure(self):
        before = set(self.private.iterdir())
        with (
            patch("oai.next_review.build_viewer", side_effect=ValueError("failure")),
            self.assertRaises(ValueError),
        ):
            run(self.root, build=True)
        self.assertEqual(set(self.private.iterdir()), before)
        self.assertFalse(self.dest.exists())

    def test_plan_reordered(self):
        write(self.plan, list(reversed(csv_rows(self.plan))))
        with self.assertRaises(ValueError):
            run(self.root, build=True)
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
