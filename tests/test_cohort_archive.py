"""Offline tests for cohort extraction and recovery using synthetic DICOM headers."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from pydicom.dataset import Dataset
from pydicom.filewriter import dcmwrite

from oai import cohort_archive as archive


def fixture():
    ds = Dataset()
    ds.PatientID = "0000001"
    ds.AccessionNumber = "016600000001"
    ds.Modality = "CR"
    encoded = io.BytesIO()
    dcmwrite(encoded, ds, implicit_vr=True, little_endian=True)
    raw = encoded.getvalue()
    member = "dummy/0000001/20000101/00000001/001"
    stream = io.BytesIO()
    # Level zero emits a DEFLATE block whose last byte can be changed without
    # breaking the stream structure, exercising the checksum check itself.
    with ZipFile(stream, "w", ZIP_DEFLATED, compresslevel=0) as z:
        z.writestr(member, raw)
        info = z.getinfo(member)
        block = stream.getvalue()
    row = {
        "id": ds.PatientID,
        "pa_barcode": ds.AccessionNumber,
        "filename": "pa_cohort/film_0001.dcm",
        "pilot": 0,
        "member": member,
        "offset": info.header_offset,
        "compressed": info.compress_size,
        "bytes": info.file_size,
        "crc32": info.CRC,
    }
    return row, raw, block


class UnpackTest(unittest.TestCase):
    def test_extract_exact_member(self):
        row, raw, block = fixture()
        self.assertEqual(archive.unpack(block, row), raw)

    def test_truncated_or_corrupt_member(self):
        row, _, block = fixture()
        with self.assertRaises(archive.Stop):
            archive.unpack(block[:-1], row)
        with self.assertRaisesRegex(archive.Stop, "checksum"):
            archive.unpack(block[:-1] + bytes([block[-1] ^ 1]), row)

    def test_wrong_member_with_identical_payload(self):
        row, _, block = fixture()
        with self.assertRaises(archive.Stop):
            archive.unpack(block.replace(b"/001", b"/002", 1), row)


class ResumeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.row, self.raw, _ = fixture()
        archive.write_plan(self.root, [self.row])
        self.dest, self.hold, self.log = archive.locations(self.root, self.row)

    def test_interrupt_after_file_before_receipt(self):
        original = archive.atomic

        def interrupt_receipt(path, data):
            if path == self.log:
                raise KeyboardInterrupt
            original(path, data)

        with (
            patch.object(archive, "atomic", side_effect=interrupt_receipt),
            self.assertRaises(KeyboardInterrupt),
        ):
            archive.store(self.root, self.row, self.raw)
        self.assertEqual(self.dest.read_bytes(), self.raw)
        self.assertFalse(self.log.exists())
        pending = dict(self.row, filename="pa_cohort/film_0002.dcm")
        for _ in range(2):
            self.assertEqual(
                archive.resume(self.root, [self.row, pending]), ([pending], 1, 0)
            )
        self.assertEqual(
            json.loads(self.log.read_bytes())["sha256"],
            hashlib.sha256(self.raw).hexdigest(),
        )

    def test_mismatched_accession_is_held_on_resume(self):
        row = dict(self.row, pa_barcode="016600000002")
        self.assertFalse(archive.store(self.root, row, self.raw))
        self.assertFalse(self.dest.exists())
        self.assertEqual(self.hold.read_bytes(), self.raw)
        self.assertFalse(json.loads(self.log.read_bytes())["verified_identity"])
        self.assertEqual(archive.resume(self.root, [row]), ([], 0, 1))

    def test_corrupt_saved_file_stops_resume(self):
        archive.store(self.root, self.row, self.raw)
        receipt = self.log.read_bytes()
        self.dest.write_bytes(bytes(len(self.raw)))
        with self.assertRaises(archive.Stop):
            archive.resume(self.root, [self.row])
        self.assertEqual(self.log.read_bytes(), receipt)

    def test_receipt_without_file_stops_resume(self):
        archive.store(self.root, self.row, self.raw)
        self.dest.unlink()
        with self.assertRaises(archive.Stop):
            archive.resume(self.root, [self.row])

    def test_changed_receipt_stops_resume(self):
        archive.store(self.root, self.row, self.raw)
        receipt = json.loads(self.log.read_bytes())
        receipt["sha256"] = "0" * 64
        self.log.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(archive.Stop, "receipt verification"):
            archive.resume(self.root, [self.row])
