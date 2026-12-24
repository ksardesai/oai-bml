"""Batch approval keeps the prior checkpoint and technical review states intact."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from oai import regional_signoff as sign
except ModuleNotFoundError as exc:
    if exc.name not in {
        "pyreadstat",
        "torch",
        "torchvision",
        "scipy",
        "sklearn",
        "PIL",
        "threadpoolctl",
        "pydicom",
    }:
        raise
    raise unittest.SkipTest("Use the isolated training environment.") from None


class RegionalSignOff(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        live = self.live = root / sign.CURRENT
        live.parent.mkdir(mode=0o700, parents=True)
        live.parent.parent.chmod(0o700)
        state = {
            "queue": "sample",
            "knees": 1,
            "pool": 9,
            "reviewed": 3,
            "alerts": 1,
            "regions": {
                r: {"random": 1, "additional_alerts": 0, "reviewed": 1, "pool": 3}
                for r in sign.regions.NAMES
            },
        }
        mock = patch.object(sign, "snapshot", return_value=({"x", "y", "z"}, state))
        mock.start()
        self.addCleanup(mock.stop)

    def write(self, decisions, queue="sample"):
        raw = (
            json.dumps({"queue": queue, "decisions": decisions}, indent=4).encode()
            + b"\n"
        )
        self.live.write_bytes(raw)
        self.live.chmod(0o600)
        return raw

    def test_archive_and_existing_recheck(self):
        before = self.write({"x": "approved", "z": "recheck"})
        with self.assertRaises(ValueError):
            sign.run(self.root)
        sign.run(self.root, True)
        saved = (self.root / sign.RECORD).read_bytes()
        state = json.loads(saved)
        self.assertEqual(state["saved_individual"], 2)
        self.assertEqual(state["saved_recheck"], 1)
        self.assertNotIn("decisions", state)
        self.assertEqual((self.root / sign.BEFORE).read_bytes(), before)
        self.assertEqual(self.live.read_bytes(), before)
        sign.run(self.root)
        sign.run(self.root, True)
        self.assertEqual((self.root / sign.RECORD).read_bytes(), saved)
        new = self.write({"x": "recheck"})
        with self.assertRaises(ValueError):
            sign.run(self.root, True)
        self.assertEqual(self.live.read_bytes(), new)
        self.assertEqual((self.root / sign.BEFORE).read_bytes(), before)

    def test_empty_checkpoint(self):
        before = self.write({})
        sign.run(self.root, True)
        self.assertEqual(before, self.live.read_bytes())
        self.assertEqual(
            json.loads((self.root / sign.RECORD).read_bytes())["saved_individual"], 0
        )
        self.assertIn(
            "6 of the 9 generated regional crops were outside",
            (self.root / sign.REPORT).read_text(),
        )

    def test_invalid_progress(self):
        for choices, q in [
            ({"extra": "approved"}, "sample"),
            ({"x": "invalid"}, "sample"),
            ({}, "wrong"),
        ]:
            old = self.write(choices, q)
            with self.assertRaises(ValueError):
                sign.run(self.root, True)
            self.assertEqual(self.live.read_bytes(), old)
            self.assertFalse((self.root / sign.RECORD).exists())

    def test_conflicting_archive(self):
        before = self.write({})
        sign.run(self.root, True)
        archive = self.root / sign.BEFORE
        archive.write_bytes(b"{}")
        with self.assertRaises(ValueError):
            sign.run(self.root)
        self.assertEqual(self.live.read_bytes(), before)
        self.assertEqual(archive.read_bytes(), b"{}")
