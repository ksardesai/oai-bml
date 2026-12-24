"""Offline viewer integration with generated DICOM, never participant images."""

import csv
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from oai.pilot_qc import run
from oai.pilot_viewer import build, display_png
from tests.test_pilot_qc import encoded, example


class ViewerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pa = self.root / "data/raw/pa"
        self.base = self.root / "private/baseline04"
        self.out = self.root / "private/pilot02"
        self.page = self.out / "review.html"
        self.images = self.out / "review_images"
        for folder in [self.pa, self.base]:
            folder.mkdir(parents=True)
        (self.base / "pilot_ids.csv").write_text("id\n0000012\n")
        (self.base / "knee_linkage.csv").write_text(
            "id,side,visit,pa_barcode,pa_date\n0000012,R,V00,000000012345,2004-01-02\n"
        )
        for i in (1, 2):
            (self.pa / f"secret_{i}.dcm").write_bytes(
                encoded(
                    PatientName="PRIVATE^TEST",
                    StudyDescription="protected diagnosis",
                    PhotometricInterpretation=f"MONOCHROME{i}",
                )
            )
        run(self.root, run="pilot02")

    def test_empty_scale_and_incomplete_scale(self):
        empty = example(RescaleSlope=None, RescaleIntercept=None)
        with display_png(empty) as actual, display_png(example()) as reference:
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(reference))
        self.assertIsNone(empty.RescaleSlope)
        with self.assertRaises(ValueError):
            display_png(example(RescaleSlope=2, RescaleIntercept=None))

    def test_full_size_and_blinded(self):
        before = {p: p.read_bytes() for p in [*self.out.iterdir(), *self.pa.iterdir()]}
        self.assertEqual(build(self.root, "pilot02"), 2)
        for p, content in before.items():
            self.assertEqual(p.read_bytes(), content)
        text = self.page.read_text()
        self.assertEqual(
            json.loads(re.search("const codes=(.*?);", text)[1]), ["PA001", "PA002"]
        )
        self.assertIn("default-src 'none'", text)
        for word in [
            "0000012",
            "000000012345",
            "secret_",
            ".dcm",
            "protected diagnosis",
            "PRIVATE^TEST",
            "http:",
            "https:",
            "localStorage",
            "fetch(",
        ]:
            self.assertNotIn(word, text)
        for key in [
            "prev",
            "next",
            "fit",
            "actual",
            "plus",
            "minus",
            "contrast",
            "reset",
        ]:
            self.assertIn(f'id="{key}"', text)
        self.assertEqual(
            sorted(p.name for p in self.images.iterdir()), ["PA001.png", "PA002.png"]
        )
        for p in [self.images, self.page, *self.images.iterdir()]:
            self.assertEqual(p.stat().st_mode & 0o077, 0)
        frames = []
        for p in sorted(self.images.iterdir()):
            with Image.open(p) as image:
                self.assertEqual(image.size, (32, 16))
                self.assertEqual(image.info, {})
                frames.append(np.asarray(image, dtype=int))
        self.assertEqual(frames[1][0, 0], 0)
        self.assertEqual(frames[1][-1, -1], 65535)
        np.testing.assert_allclose(frames[0] + frames[1], 65535, atol=1)
        with self.assertRaises(FileExistsError):
            build(self.root, "pilot02")

    def test_changed_file_never_publishes_partial_page(self):
        (self.pa / "secret_2.dcm").write_bytes(encoded(PatientID="0000001"))
        with self.assertRaises(ValueError) as ex:
            build(self.root, "pilot02")
        self.assertNotIn("secret_", str(ex.exception))
        self.assertFalse(self.images.exists())
        self.assertFalse(self.page.exists())

    def test_reject_bad_manifest(self):
        path = self.out / "manifest.csv"
        with path.open() as f:
            rows = list(csv.DictReader(f))
        for field, value in [
            ("review_code", "../test"),
            ("source", "../test.dcm"),
            ("review_code", "PA002"),
        ]:
            with self.subTest(field=field, value=value):
                with path.open("w") as f:
                    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows([{**rows[0], field: value}, rows[1]])
                with self.assertRaises(ValueError):
                    build(self.root, "pilot02")
                self.assertFalse(self.page.exists())
                self.assertFalse(self.images.exists())


if __name__ == "__main__":
    unittest.main()
