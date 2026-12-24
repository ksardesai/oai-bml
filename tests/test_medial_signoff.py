"""Ensure the medial cohort approval preserves the viewer and scope."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from oai import medial_signoff as sign
except ModuleNotFoundError as error:
    if error.name not in {
        "pyreadstat",
        "torch",
        "torchvision",
        "sklearn",
        "threadpoolctl",
        "scipy",
        "PIL",
        "pydicom",
    }:
        raise
    raise unittest.SkipTest("Use the isolated training environment.") from None


class MedialSignOff(unittest.TestCase):
    def setUp(self):
        place = tempfile.TemporaryDirectory()
        self.addCleanup(place.cleanup)
        self.root = Path(place.name)
        self.live = self.root / sign.CURRENT
        self.live.parent.mkdir(mode=0o700, parents=True)
        self.live.parent.parent.chmod(0o700)
        state = {"queue": "mock", "random": 2, "pool": 4, "alerts": 2, "reviewed": 3}
        mock = patch.object(sign, "snapshot", return_value=({"a", "b", "c"}, state))
        mock.start()
        self.addCleanup(mock.stop)

    def write(self, choices, signature="mock"):
        data = json.dumps({"queue": signature, "decisions": choices}, indent=2).encode()
        self.live.write_bytes(data)
        self.live.chmod(0o600)
        return data

    def test_separate_approval(self):
        before = self.write({"a": "approved", "b": "recheck"})
        with self.assertRaises(ValueError):
            sign.run(self.root)
        sign.run(self.root, True)
        saved = (self.root / sign.RECORD).read_bytes()
        self.assertEqual(self.live.read_bytes(), before)
        self.assertEqual((self.root / sign.BEFORE).read_bytes(), before)
        receipt = json.loads(saved)
        self.assertEqual(receipt["saved_individual"], 2)
        self.assertEqual(receipt["saved_recheck"], 1)
        self.assertNotIn("decisions", receipt)
        sign.run(self.root)
        sign.run(self.root, True)
        self.assertEqual((self.root / sign.RECORD).read_bytes(), saved)
        now = self.write({"a": "approved"})
        with self.assertRaises(ValueError):
            sign.run(self.root, True)
        self.assertEqual(self.live.read_bytes(), now)
        self.assertEqual((self.root / sign.BEFORE).read_bytes(), before)

    def test_viewer_mismatch(self):
        for choices, q in [
            ({}, "unknown"),
            ({"z": "approved"}, "mock"),
            ({"a": True}, "mock"),
        ]:
            before = self.write(choices, q)
            with self.assertRaises(ValueError):
                sign.run(self.root, True)
            self.assertEqual(self.live.read_bytes(), before)
            self.assertFalse((self.root / sign.RECORD).exists())

    def test_no_invented_records(self):
        old = self.write({})
        sign.run(self.root, True)
        self.assertEqual(self.live.read_bytes(), old)
        self.assertEqual(
            json.loads((self.root / sign.RECORD).read_bytes())["saved_individual"], 0
        )
