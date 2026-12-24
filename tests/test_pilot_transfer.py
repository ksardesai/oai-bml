"""Synthetic multi-exam package with OAI-style paths for testing only."""

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from oai.pilot_qc import run
from oai.screening_zip import MIB, Remote, Stop, fetch, index, pick
from oai.verify_transfer import verify
from tests.test_pilot_qc import encoded
from tests.test_screening_zip import RangeServer


class TransferTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "private/synthetic"
        self.base.mkdir(parents=True)
        self.raw = self.root / "data/raw/pa"
        self.pilot = {f"{i:07d}": (f"0166{i:08d}", "20040102") for i in range(10)}

    def server(
        self, bad_header=False, duplicate=False, wrong_path=False, wrong_date=False
    ):
        buf = io.BytesIO()
        with ZipFile(buf, "w", compression=ZIP_DEFLATED) as z:
            for i, (pid, (code, stamp)) in enumerate(self.pilot.items()):
                folder = code[4:]
                if not i and wrong_date:
                    stamp = "20040103"
                if i == 0 and wrong_path:
                    folder = "02000000"
                rec = encoded(
                    PatientID=pid,
                    AccessionNumber=code if i or not bad_header else "1234",
                    SeriesDescription="Bilateral PA Fixed Flexion Knee",
                    ClinicalTrialTimePointID="P01",
                    Rows=256,
                    Columns=256,
                    PixelData=bytes(131072),
                )
                z.writestr(f"P001/{pid}/{stamp}/{folder}/001", rec)
                z.writestr(f"P001/{pid}/{stamp}/{folder}_1X1.jpg", bytes(90000))
                if not i and duplicate:
                    z.writestr(f"P001/{pid}/20040102/{folder}/002", rec)
            z.writestr("P001/0999999/20040102/01000001/001", bytes(200000))
        server = RangeServer(buf.getvalue())
        return Remote(len(server.data), server.request, 16 * MIB)

    def test_exactly_ten_and_no_reread(self):
        remote = self.server()
        with ZipFile(remote) as z, redirect_stdout(io.StringIO()):
            index(z, self.base)
            fetch(z, self.pilot, self.root, "synthetic")
            n = remote.used
            self.assertEqual(len(list(self.raw.iterdir())), 10)
            fetch(z, self.pilot, self.root, "synthetic")
            self.assertEqual(remote.used, n)
            with next(self.raw.iterdir()).open("ab") as f:
                f.write(b"incorrect")
            with self.assertRaises(Stop):
                fetch(z, self.pilot, self.root, "synthetic")

    def test_receipt_verification_and_corruption(self):
        with (self.base / "pilot_ids.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id"])
            w.writerows([[k] for k in self.pilot])
        with (self.base / "knee_linkage.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "pa_barcode", "visit", "side", "pa_date"])
            w.writerows(
                [
                    [k, code, "V00", "R", "2004-01-02"]
                    for k, (code, _) in self.pilot.items()
                ]
            )
        with ZipFile(self.server()) as z, redirect_stdout(io.StringIO()):
            index(z, self.base)
            fetch(z, self.pilot, self.root, "synthetic")
            run(self.root, "synthetic", "pilot")
            verify(self.root, "synthetic", "pilot")
            self.assertIn(
                "10 distinct", (self.root / "outputs/pilot/transfer.md").read_text()
            )
            dest = next(self.raw.iterdir())
            payload = dest.read_bytes()
            dest.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
            with self.assertRaises(ValueError):
                verify(self.root, "synthetic", "pilot")

    def test_hold_before_transfer(self):
        for mode in ("duplicate", "wrong_path", "wrong_date"):
            remote = self.server(**{mode: True})
            with ZipFile(remote) as z, redirect_stdout(io.StringIO()):
                n = remote.used
                with self.assertRaises(Stop):
                    pick(z, self.pilot)
                self.assertEqual(remote.used, n)

    def test_unexpected_dicom_halts_after_one(self):
        remote = self.server(bad_header=True)
        with (
            ZipFile(remote) as z,
            redirect_stdout(io.StringIO()),
            self.assertRaises(Stop),
        ):
            fetch(z, self.pilot, self.root, "synthetic")
        self.assertTrue((self.base / "pilot_unresolved.bin").is_file())
        self.assertEqual(len(list(self.raw.iterdir())), 0)
