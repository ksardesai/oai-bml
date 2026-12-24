"""Offline tests using bilateral synthetic intensity profiles or generated DICOM."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.test_pilot_qc import example

try:
    from oai.crop_pilot import centers, crop, overview, read_film
except ModuleNotFoundError as e:
    if e.name != "scipy":
        raise
    raise unittest.SkipTest(
        "Crop tests require the isolated development environment"
    ) from None


class Localizer(unittest.TestCase):
    def test_profiles(self):
        y, x = np.ogrid[:340, :440]
        data = np.zeros((340, 440), dtype=np.float32)
        for cx, cy in ((114, 160), (321, 173)):
            data += (np.abs(x - cx) < 37) * (0.95 - 0.6 * np.exp(-0.13 * (y - cy) ** 2))
        data[:60, :60] = 2
        data[320:, 400:] = 2
        r, l = centers(data)
        for item, side, x0, y0 in ((r, "R", 114, 160), (l, "L", 321, 173)):
            self.assertEqual(item[0], side)
            self.assertLessEqual(abs(item[1] - x0), 5)
            self.assertLessEqual(abs(item[2] - y0), 2)
            self.assertNotIn("weak_joint_line", item[-1])

    def test_uncertain_gap(self):
        data = np.zeros((330, 425), dtype=np.float32)
        data[:, 95:155] = 1
        data[:, 280:345] = 1
        for point in centers(data):
            self.assertIn("weak_joint_line", point[-1])
        with self.assertRaises(ValueError):
            overview(np.ones_like(data), 0.2, 0.2)

    def test_nominal_mm_anisotropy_mask_and_flip(self):
        data = np.indices((900, 1500), dtype="float32")[1]
        r, box, _ = crop(data, 0.25, 0.15, 110, 110, "R")
        l, _, _ = crop(data, 0.25, 0.15, 110, 110, "L")
        with r, l:
            self.assertAlmostEqual((box[2] - box[0]) * 0.15, 140, delta=0.16)
            self.assertAlmostEqual((box[3] - box[1]) * 0.25, 140, delta=0.26)
            self.assertEqual(r.size, (512, 512))
            self.assertEqual(r.mode, "L")
            self.assertEqual(r.getpixel((500, 450)), 0)
            self.assertLess(r.getpixel((125, 256)), r.getpixel((375, 256)))
            np.testing.assert_array_equal(np.fliplr(np.asarray(r)), np.asarray(l))
        with self.assertRaises(ValueError):
            crop(data, 0.25, 0.15, 10, 50, "R")

    def test_blank_rescale_missing_acquisition_and_padding(self):
        ds = example(
            PixelSpacing=[0.101, 0.101],
            PhotometricInterpretation="MONOCHROME1",
            RescaleSlope=None,
            RescaleIntercept=None,
            AcquisitionDate="",
            PixelPaddingValue=0,
        )
        row = {
            "id": ds.PatientID,
            "pa_barcode": ds.AccessionNumber,
            "rows": "16",
            "columns": "32",
            "study_uid": ds.StudyInstanceUID,
            "series_uid": ds.SeriesInstanceUID,
            "image_uid": ds.SOPInstanceUID,
            "polarity": ds.PhotometricInterpretation,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.dcm"
            ds.save_as(path, enforce_file_format=True)
            pixels, sy, sx = read_film(path, row, "20040102")
            self.assertEqual((sy, sx), (0.101, 0.101))
            self.assertTrue(np.isnan(pixels[0, 0]))
            self.assertLess(pixels[0, 2], pixels[0, 1])
            with self.assertRaises(ValueError):
                read_film(path, row, "20040103")
            with self.assertRaises(ValueError):
                read_film(path, dict(row, id="0000001"), "20040102")
            ds.RescaleSlope = 2
            ds.save_as(path, enforce_file_format=True)
            with self.assertRaises(ValueError):
                read_film(path, row, "20040102")


if __name__ == "__main__":
    unittest.main()
