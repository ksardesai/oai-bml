"""Local synthetic radiograph checks. No study files or network required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from oai.cohort_image_qc import run, table
from tests.test_pilot_qc import encoded


def film(second=False, **tags):
    fields = {
        "ClinicalTrialTimePointID": "P01",
        "StudyDescription": "OAI^XRAY^SCREENING VISIT^KNEE",
        "SeriesDescription": "BILATERAL PA  FIXED FLEXION Knee",
        "PixelSpacing": [0.2, 0.2],
        "PatientName": "PRIVATE^SUBJECT",
    }
    if second:
        fields.update(PatientID="0000013", AccessionNumber="000000012346")
    return encoded(**(fields | tags))


class CohortTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.private = self.root / "private/cohort01"
        self.out = self.root / "outputs/cohort01"
        self.plan = self.private / "plan.csv"
        self.details = self.private / "header_qc.csv"
        self.base = self.root / "private/baseline04/knee_linkage.csv"
        self.pilot = self.root / "data/raw/pa/screening_01.dcm"
        self.next = self.root / "data/raw/pa_cohort/film_0001.dcm"
        for p in (self.plan, self.base, self.pilot, self.next):
            p.parent.mkdir(parents=True)
        self.plan.write_text(
            "filename,id,pa_barcode,pa_date,pilot,clinical\n"
            "pa/screening_01.dcm,0000012,000000012345,2004-01-02,1,private-value\n"
            "pa_cohort/film_0001.dcm,0000013,000000012346,2004-01-02,0,private-value\n"
        )
        self.base.write_text(
            "id,side,visit,pa_barcode,pa_date\n"
            "0000012,R,V00,000000012345,2004-01-02\n"
            "0000012,L,V00,000000012345,2004-01-02\n"
            "0000013,L,V00,000000012346,2004-01-02\n"
        )

    def test_refresh_and_privacy(self):
        review = self.private / "review.csv"
        review.write_text("untouched")
        original = film()
        self.pilot.write_bytes(original)
        (self.pilot.parent / "unused.dcm").write_bytes(original)
        with patch("oai.cohort_image_qc.pixel_array") as pixel:
            counts = run(self.root)
            pixel.assert_not_called()
        self.assertEqual(counts["planned"], 2)
        self.assertEqual(counts["pending"], 1)
        self.assertEqual(counts["header_read"], 1)
        self.assertEqual(counts["decoded"], 0)
        self.assertIn("Pending", (self.out / "header_qc.md").read_text())
        self.next.write_bytes(
            film(
                True,
                PhotometricInterpretation="MONOCHROME1",
                ImagerPixelSpacing=[0.2, 0.3],
                PixelPaddingValue=0,
            )
        )
        counts = run(self.root, decode=True)
        for key in (
            "header_read",
            "exact_match",
            "study_date_match",
            "acquisition_date_match",
            "unique_image_uid",
            "unflagged_headers",
            "decoded",
            "dynamic_range",
            "pixel_spacing_available",
            "tag_pa",
            "study_and_series_match",
            "image_bilateral",
            "radiographic",
            "modality_CR",
            "knee_tag",
        ):
            self.assertEqual(counts[key], 2, key)
        for key in (
            "monochrome1",
            "monochrome2",
            "imager_spacing_available",
            "planned_pilot",
        ):
            self.assertEqual(counts[key], 1, key)
        self.assertEqual(counts["pending"], 0)
        self.assertEqual(counts["planned_linked_knees"], 3)
        self.assertEqual(counts["exact_match_linked_knees"], 3)
        first, second = table(self.details)
        self.assertEqual((first["knees"], second["knees"]), ("2", "1"))
        self.assertEqual((second["stored_min"], second["stored_max"]), ("1", "511"))
        self.assertEqual(review.read_text(), "untouched")
        self.assertEqual(self.pilot.read_bytes(), original)
        self.assertEqual(
            {f.name for f in self.out.iterdir()}, {"header_qc.csv", "header_qc.md"}
        )
        self.assertFalse(list(self.root.rglob("*.png")))
        self.assertEqual(self.details.stat().st_mode & 0o077, 0)
        for token in (
            "pa_ok",
            "native",
            "clinical",
            "private-value",
            "PRIVATE^SUBJECT",
        ):
            self.assertNotIn(token, self.details.read_text())
        for artifact in self.out.iterdir():
            for token in (
                "0000012",
                "000000012345",
                self.pilot.name,
                first["study_uid"],
                "private-value",
                "PRIVATE^SUBJECT",
            ):
                self.assertNotIn(token, artifact.read_text())

    def test_wrong_timepoint_and_missing_timepoint(self):
        self.pilot.write_bytes(film(ClinicalTrialTimePointID="V00"))
        self.next.write_bytes(film(True, ClinicalTrialTimePointID=""))
        m = run(self.root)
        self.assertEqual(m["timepoint_p01"], 0)
        self.assertEqual(m["flag_timepoint_p01_conflict"], 1)
        self.assertEqual(m["flag_timepoint_p01_missing"], 1)

    def test_duplicate_and_mismatch(self):
        data = film()
        self.pilot.write_bytes(data)
        self.next.write_bytes(data)
        result = run(self.root, decode=True)
        for key in ("patient_id", "accession", "study_uid", "series_uid", "image_uid"):
            self.assertEqual(result["duplicate_" + key + "_groups"], 1)
            self.assertEqual(result["flag_duplicate_" + key], 2)
        self.assertEqual(result["flag_patient_id_mismatch"], 1)
        self.assertEqual(result["flag_accession_mismatch"], 1)
        self.assertEqual(result["exact_match"], 1)
        self.assertEqual(result["exact_match_linked_knees"], 2)
        self.assertEqual(result["decoded"], 1)
        self.assertEqual(result["flag_decode_held"], 1)
        self.assertEqual(result["unflagged_headers"], 0)

    def test_flags_and_invalid_geometry(self):
        self.pilot.write_bytes(
            film(
                StudyDate="20040101",
                AcquisitionDate="",
                StudyDescription="",
                SeriesDescription="PRIVATE^SUBJECT",
                Modality="MR",
                ViewPosition="AP",
                ImageLaterality="R",
                PixelSpacing=[0.2, 0.0],
                PhotometricInterpretation="RGB",
            )
        )
        self.next.write_bytes(
            film(
                True,
                NumberOfFrames=2,
                ViewPosition="",
                PatientID="",
                AccessionNumber="",
            )
        )
        with patch("oai.cohort_image_qc.pixel_array") as pixel:
            counts = run(self.root, decode=True)
            pixel.assert_not_called()
        for flag in (
            "study_date_mismatch",
            "acquisition_date_missing",
            "study_match_missing",
            "series_match_conflict",
            "radiographic_conflict",
            "tag_pa_conflict",
            "tag_pa_missing",
            "image_laterality_conflict",
            "invalid_spacing",
            "spacing_missing",
            "unsupported_polarity",
            "unsupported_geometry",
            "patient_id_missing",
            "accession_missing",
        ):
            self.assertEqual(counts["flag_" + flag], 1, flag)
        self.assertEqual(counts["flag_decode_held"], 2)

    def test_decode_failure_and_constant(self):
        self.pilot.write_bytes(film(PixelData=bytes(1024), PixelPaddingValue=0))
        self.next.write_bytes(film(True, PixelData=bytes(12)))
        counts = run(self.root, decode=True)
        self.assertEqual(counts["header_read"], 2)
        self.assertEqual(counts["flag_empty_or_constant_pixels"], 1)
        self.assertEqual(counts["flag_decode_failed"], 1)
        self.assertEqual(counts["decoded"], 1)
        self.assertEqual(counts["dynamic_range"], 0)

    def test_bad_input_and_linkage_conflicts(self):
        self.pilot.write_bytes(b"not a dicom")
        self.next.symlink_to(self.pilot)
        self.base.write_text(self.base.read_text().replace(",R,V00", ",L,V00"))
        counts = run(self.root)
        for flag in ("unreadable_header", "unsafe_path", "baseline_conflict"):
            self.assertEqual(counts["flag_" + flag], 1)
        self.assertEqual(counts["held"], 2)
        self.assertEqual(counts["exact_match"], 0)
        self.base.unlink()
        counts = run(self.root)
        self.assertEqual(counts["flag_baseline_link_missing"], 2)

    def test_reject_invalid_plan(self):
        plan = self.plan.read_text()
        for a, b in (
            ("pa/", "pa/../"),
            ("0000013", "0000012"),
            ("2004-01-02", "2004-02-30"),
        ):
            self.plan.write_text(plan.replace(a, b))
            with self.assertRaises(ValueError):
                run(self.root)
        self.assertFalse(self.details.exists())


if __name__ == "__main__":
    unittest.main()
