"""Synthetic DICOM pilot tests. Only generated pixels and identifiers are used."""

import csv
import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import (
    ComputedRadiographyImageStorage,
    ExplicitVRLittleEndian,
    generate_uid,
)

from oai.pilot_qc import csv_rows, run, thumbnail


def example(**changes):
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=bytes(128))
    ds.SOPClassUID = ComputedRadiographyImageStorage
    ds.SOPInstanceUID = generate_uid()
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.PatientID = "0000012"
    ds.AccessionNumber = "000000012345"
    ds.StudyDate = ds.AcquisitionDate = "20040102"
    ds.Modality = "CR"
    ds.BodyPartExamined = "KNEE"
    ds.ViewPosition = "PA"
    ds.ImageLaterality = "B"
    ds.Rows, ds.Columns = 16, 32
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.SamplesPerPixel = 1
    ds.PixelRepresentation = 0
    ds.PixelData = np.arange(512, dtype="<u2").tobytes()
    for key, value in changes.items():
        setattr(ds, key, value)
    return ds


def encoded(**changes):
    out = io.BytesIO()
    example(**changes).save_as(out, enforce_file_format=True)
    return out.getvalue()


def series_archive(compress=True):
    out = io.BytesIO()
    data = encoded()
    with tarfile.open(fileobj=out, mode="w:gz" if compress else "w:") as tar:
        for name in ("./series/IM0001", "../escape.dcm", "/absolute", r"C:\unsafe"):
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
        for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
            member = tarfile.TarInfo("link")
            member.type = kind
            member.linkname = "./series/IM0001"
            tar.addfile(member)
    return out.getvalue()


class PilotChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pa = self.root / "data/raw/pa"
        self.base = self.root / "private/baseline04"
        self.private = self.root / "private/pilot01"
        self.out = self.root / "outputs/pilot01"
        for folder in [self.pa, self.base]:
            folder.mkdir(parents=True)
        (self.base / "pilot_ids.csv").write_text("id\n0000012\n")
        (self.base / "knee_linkage.csv").write_text(
            "id,side,visit,pa_barcode,pa_date\n"
            "0000012,R,V00,000000012345,2004-01-02\n"
            "0000012,L,V00,000000012345,2004-01-02\n"
            "0000013,L,V00,000000012346,2004-01-02\n"
        )

    def test_one_bilateral_film_nested_zip(self):
        inner = io.BytesIO()
        with ZipFile(inner, "w") as z:
            z.writestr("synthetic-no-extension", encoded())
            z.writestr("../synthetic-no-extension", encoded())
        with ZipFile(self.pa / "pilot.zip", "w") as z:
            z.writestr("series.zip", inner.getvalue())
        totals = run(self.root)
        self.assertEqual(totals["expected_knees"], 2)
        self.assertEqual(totals["matched_accessions"], 1)
        self.assertEqual(totals["flagged_records"], 0)
        self.assertEqual(totals["review_images"], 1)
        self.assertFalse((self.root / "data/synthetic-no-extension").exists())
        self.assertEqual(csv_rows(self.private / "manifest.csv")[0]["sides"], "RL")
        review = csv_rows(self.private / "review.csv")
        self.assertEqual(len(review), 2)
        for row in review:
            self.assertEqual(row["pa_ok"] + row["native"], "")
            self.assertNotIn("id", row)
        for file in self.out.iterdir():
            for value in ("0000012", "000000012345", "synthetic-no-extension"):
                self.assertNotIn(value, file.read_text())
        for file in self.private.iterdir():
            self.assertEqual(file.stat().st_mode & 0o077, 0)
        with Image.open(self.private / "contact_sheet.png") as im:
            self.assertEqual(im.mode, "L")
        with self.assertRaises(ValueError):
            run(self.root)

    def test_tar_series(self):
        for idx, suffix in enumerate((".tgz", ".tar.gz", ".tar")):
            with self.subTest(suffix=suffix):
                path = self.pa / ("series" + suffix)
                path.write_bytes(series_archive(compress=suffix != ".tar"))
                totals = run(self.root, run=f"tar{idx}")
                self.assertEqual(totals["inputs"], 1)
                self.assertEqual(totals["review_images"], 1)
                self.assertEqual(totals["flagged_records"], 0)
                self.assertFalse((self.pa.parent / "escape.dcm").exists())
                self.assertEqual(list(self.pa.iterdir()), [path])
                path.unlink()

    def test_tgz_inside_zip(self):
        with ZipFile(self.pa / "series.zip", "w") as z:
            z.writestr("folder/series.TGZ", series_archive())
        totals = run(self.root)
        self.assertEqual(totals["review_images"], 1)
        self.assertEqual(totals["flagged_records"], 0)

    def test_tar_size_limits_and_invalid_stream(self):
        path = self.pa / "series.tgz"
        path.write_bytes(series_archive())
        for setting, limit in [("MAX_ARCHIVE", 5000), ("MAX_MEMBER", 64)]:
            with self.subTest(setting=setting), patch("oai.pilot_qc." + setting, limit):
                totals = run(self.root, run=setting)
                self.assertEqual(totals["unreadable_input"], 1)
                self.assertEqual(totals["review_images"], 0)
        path.write_bytes(b"invalid")
        self.assertEqual(run(self.root)["unreadable_input"], 1)

    def test_missing_conflicting_repeats(self):
        raw = encoded(
            StudyDate="20040103",
            AcquisitionDate="20040103",
            ViewPosition="AP",
            ImageLaterality="L",
            PatientID="",
        )
        for name in ["a", "b.dcm"]:
            (self.pa / name).write_bytes(raw)
        totals = run(self.root)
        for flag in [
            "ambiguous_repeat",
            "repeated_sop_uid",
            "date_mismatch",
            "view_conflict",
            "image_laterality_not_bilateral",
            "id_absent",
        ]:
            self.assertEqual(totals[flag], 2)
        self.assertEqual(totals["matched_accessions"], 1)
        self.assertEqual(totals["unique_accessions"], 0)
        self.assertEqual(totals["review_images"], 2)
        self.assertEqual(totals["decoded_accessions"], 1)
        self.assertEqual(totals["unique_decoded_accessions"], 0)
        self.assertEqual(totals["unflagged_accessions"], 0)

    def test_different_exam_for_same_person_is_not_a_repeat(self):
        (self.pa / "a").write_bytes(encoded())
        (self.pa / "b").write_bytes(encoded(AccessionNumber="000000099999"))
        totals = run(self.root)
        self.assertNotIn("ambiguous_repeat", totals)
        self.assertEqual(totals["accession_unmatched"], 1)
        for key in (
            "unique_accessions",
            "decoded_accessions",
            "unique_decoded_accessions",
            "unflagged_accessions",
        ):
            self.assertEqual(totals[key], 1)

    def test_screening_description_and_missing_laterality(self):
        (self.pa / "a").write_bytes(
            encoded(
                StudyDescription="OAI^XRAY^SCREENING^KNEE",
                ImageLaterality="",
                Laterality="L",
                AcquisitionDate="",
            )
        )
        totals = run(self.root)
        self.assertEqual(totals["matched_study_description"], 1)
        self.assertEqual(totals["series_laterality_left"], 1)
        self.assertEqual(totals["review_acquisition_date_matches"], 0)
        self.assertEqual(totals["image_laterality_blank"], 1)
        self.assertNotIn("image_laterality_not_bilateral", totals)
        self.assertEqual(totals["unflagged_accessions"], 0)

    def test_series_tag_does_not_imply_image_error(self):
        for series, image in [("L", ""), ("", ""), ("L", "B"), ("R", "B")]:
            with self.subTest(series=series, image=image):
                (self.pa / "a").write_bytes(
                    encoded(Laterality=series, ImageLaterality=image)
                )
                name = "tags_" + series + "_" + image
                totals = run(self.root, run=name)
                self.assertEqual(totals["flagged_records"], 0)
                self.assertEqual(totals["review_tag_bilateral"], int(image == "B"))
                manifest = csv_rows(self.root / "private" / name / "manifest.csv")[0]
                self.assertEqual(manifest["series_laterality"], series)
                self.assertEqual(manifest["image_laterality"], image)
                for side in csv_rows(self.root / "private" / name / "review.csv"):
                    self.assertFalse(side["pa_ok"] or side["native"])

    def test_description_counts_are_exact_distinct_and_private(self):
        series = "bilateral   PA Fixed FLEXION  knee"
        study = "OAI ^ xray ^ screening  VISIT ^ Knee"
        for name in ("one", "two"):
            (self.pa / name).write_bytes(
                encoded(SeriesDescription=series, StudyDescription=study)
            )
        totals = run(self.root)
        self.assertEqual(totals["matched_series_description"], 1)
        self.assertEqual(totals["matched_study_description"], 1)
        for file in [*self.private.glob("*.csv"), *self.out.iterdir()]:
            self.assertNotIn(series, file.read_text())
            self.assertNotIn(study, file.read_text())

    def test_partial_descriptions_and_conflicting_id_do_not_count(self):
        series = "Bilateral PA Fixed Flexion Knee"
        study = "OAI^XRAY^SCREENING VISIT^KNEE"
        (self.pa / "a").write_bytes(
            encoded(
                SeriesDescription=series + " EXTRA", StudyDescription="NOT " + study
            )
        )
        (self.pa / "b").write_bytes(
            encoded(
                PatientID="0000013", SeriesDescription=series, StudyDescription=study
            )
        )
        totals = run(self.root)
        self.assertEqual(totals["matched_series_description"], 0)
        self.assertEqual(totals["matched_study_description"], 0)
        self.assertEqual(totals["unique_accessions"], 0)
        self.assertEqual(totals["unflagged_accessions"], 0)

    def test_rejected_files(self):
        (self.pa / "x").write_bytes(encoded(PatientID="0000013"))
        (self.pa / "y").write_bytes(encoded(AccessionNumber="000000012346"))
        (self.pa / "z").write_bytes(
            encoded(PatientID="0000013", AccessionNumber="000000012346")
        )
        (self.pa / "bad.zip").write_bytes(b"malformed")
        totals = run(self.root)
        for flag in [
            "id_mismatch",
            "outside_pilot",
            "unreadable_input",
            "pilot_missing",
        ]:
            self.assertEqual(totals[flag], 1)
        self.assertEqual(totals["review_images"], 0)
        self.assertFalse((self.private / "contact_sheet.png").exists())

    def test_study_date_fallback_and_decode_failure(self):
        (self.pa / "x").write_bytes(
            encoded(AcquisitionDate="", PixelData=b"bad pixels")
        )
        totals = run(self.root)
        self.assertEqual(totals["acquisition_date_missing"], 1)
        self.assertEqual(totals["decode_failed"], 1)
        self.assertEqual(totals["unique_accessions"], 1)
        self.assertEqual(totals["decoded_accessions"], 0)
        self.assertEqual(totals["unflagged_accessions"], 0)
        self.assertNotIn("date_mismatch", totals)

    def test_polarity_and_dimensions(self):
        a = np.asarray(thumbnail(example()))
        b = np.asarray(thumbnail(example(PhotometricInterpretation="MONOCHROME1")))
        self.assertEqual(a.shape, (16, 32))
        np.testing.assert_allclose(a.astype(int) + b.astype(int), 255, atol=1)
        self.assertLess(a[0, 0], a[-1, -1])

    def test_no_inputs(self):
        totals = run(self.root)
        self.assertEqual(totals["pilot_missing"], 1)
        self.assertEqual(totals["inputs"], 0)

    def test_bad_linkage(self):
        with (self.base / "knee_linkage.csv").open("a") as fh:
            csv.writer(fh).writerow(
                ["0000012", "L", "V00", "000000012340", "2004-01-02"]
            )
        with self.assertRaises(ValueError):
            run(self.root)


if __name__ == "__main__":
    unittest.main()
