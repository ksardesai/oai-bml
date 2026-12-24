"""Synthetic checks for extending the pilot localizer to the provisional cohort."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from oai.pilot_qc import save_csv
from tests.test_pilot_qc import example

try:
    from oai.crop_cohort import generate, select, verify_pilot
    from oai.crop_pilot import read_film
except ModuleNotFoundError as exc:
    if exc.name != "scipy":
        raise
    raise unittest.SkipTest(
        "Use the isolated development environment for crop tests"
    ) from None


class CohortCropTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.plan = self.base / "private/cohort01"
        self.links = self.base / "private/baseline04/knee_linkage.csv"
        self.path = self.base / "data/raw/pa/fake.dcm"
        self.dest = self.base / "private/dev02/crops"
        for folder in (self.plan, self.links.parent, self.path.parent, self.dest):
            folder.mkdir(parents=True)
        # Synthetic bilateral film. Different study and acquisition dates are deliberate.
        y, x = np.ogrid[:720, :1080]
        data = np.zeros((720, 1080), dtype=np.float32)
        for cx in (315, 760):
            data += (np.abs(x - cx) < 90) * (
                1024 - 300 * np.exp(-0.02 * (y - 348) ** 2)
            )
        ds = example(
            PixelSpacing=[0.35, 0.35],
            Rows=720,
            Columns=1080,
            AcquisitionDate="20040101",
            PixelData=data.astype("<u2").tobytes(),
        )
        ds.save_as(self.path, enforce_file_format=True)
        details = {
            "filename": "pa/fake.dcm",
            "id": ds.PatientID,
            "pa_date": "2004-01-02",
            "pa_barcode": ds.AccessionNumber,
            "pilot": "1",
            "sides": "LR",
        }
        common = dict(
            details, decoded="1", dynamic_range="1", flags="acquisition_date_mismatch"
        )
        self.header = dict(
            common,
            patient_id=ds.PatientID,
            accession=ds.AccessionNumber,
            state="read",
            study_date=ds.StudyDate,
            acquisition_date=ds.AcquisitionDate,
            timepoint_p01="1",
            study_uid=ds.StudyInstanceUID,
            series_uid=ds.SeriesInstanceUID,
            image_uid=ds.SOPInstanceUID,
            polarity=ds.PhotometricInterpretation,
            rows="720",
            columns="1080",
            pixel_spacing_available="1",
        )
        receipt = dict(
            common,
            state="received",
            sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),
        )
        for name, values in (
            ("plan", details),
            ("header_qc", self.header),
            ("verified_files", receipt),
        ):
            save_csv(self.plan / (name + ".csv"), list(values), [values])
        rows = [dict(details, side=s, visit="V00") for s in "LR"]
        save_csv(self.links, list(rows[0]), rows)

    def test_date_exception_is_explicit_and_specific(self):
        row, day = self.header, "20040102"
        with self.assertRaises(ValueError):
            read_film(self.path, row, day)
        for header, expected, allowed in (
            (dict(row, flags=""), day, "20040101"),
            (dict(row, acquisition_date="20040103"), day, "20040101"),
            (row, day, "20040103"),
            (row, "20040103", "20040101"),
        ):
            with self.assertRaises(ValueError):
                read_film(self.path, header, expected, flagged_acquisition=allowed)
        arr, sy, sx = read_film(self.path, row, day, flagged_acquisition="20040101")
        self.assertEqual((arr.shape, sy, sx), ((720, 1080), 0.35, 0.35))

    def test_preserve_sides_and_separate_flags(self):
        with self.assertRaises(ValueError):
            select(self.base, 1, 2, 0)
        (job,) = select(self.base, 1, 2, 1)
        records = generate(job, self.dest)
        self.assertEqual(
            {(r["side"], r["flipped"]) for r in records}, {("L", 1), ("R", 0)}
        )
        for row in records:
            self.assertEqual(row["source_flags"], "acquisition_date_mismatch")
            self.assertNotIn("acquisition_date_mismatch", row["flags"])
            self.assertEqual(row["image_uid"], self.header["image_uid"])
            path = self.dest.parent / row["path"]
            self.assertEqual(
                row["sha256"], hashlib.sha256(path.read_bytes()).hexdigest()
            )
        self.path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "source hash"):
            generate(job, self.dest)
        self.links.write_text(self.links.read_text().replace(",L,V00", ",R,V00"))
        with self.assertRaises(ValueError):
            select(self.base, 1, 2, 1)

    def test_pilot_comparison_checks_geometry_and_pixels(self):
        pilot = self.base / "private/dev01"
        (pilot / "crops").mkdir(parents=True)
        (job,) = select(self.base, 1, 2, 1)
        records = generate(job, self.dest)
        prior = [dict(r, review_code="other") for r in records]
        for row in prior:
            (pilot / row["path"]).write_bytes(
                (self.dest.parent / row["path"]).read_bytes()
            )
        save_csv(pilot / "crop_index.csv", list(prior[0]), prior)
        verify_pilot(pilot, self.dest.parent, records, 2)
        with self.assertRaisesRegex(ValueError, "geometry"):
            verify_pilot(pilot, self.dest.parent, [dict(r, x0=-1) for r in records], 2)
        with Image.new("L", (512, 512), color=1) as replacement:
            replacement.save(pilot / prior[0]["path"])
        with self.assertRaisesRegex(ValueError, "pixels"):
            verify_pilot(pilot, self.dest.parent, records, 2)


if __name__ == "__main__":
    unittest.main()
