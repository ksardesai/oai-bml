"""Synthetic checkpoint preservation and conflict handling."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from oai import extra_signoff as sign
except ModuleNotFoundError as exc:
    if exc.name not in {
        "torch",
        "torchvision",
        "sklearn",
        "threadpoolctl",
        "scipy",
        "pyreadstat",
        "PIL",
        "pydicom",
    }:
        raise
    raise unittest.SkipTest("Use the development environment.") from None


class ExtraSignOff(unittest.TestCase):
    def setUp(self):
        place = tempfile.TemporaryDirectory()
        self.addCleanup(place.cleanup)
        self.root = Path(place.name)
        self.folder = self.root / sign.PREFIX
        self.folder.mkdir(mode=0o700, parents=True)
        self.folder.parent.chmod(0o700)
        self.current = self.folder / sign.PROGRESS
        self.old = self.folder / sign.BEFORE
        self.receipt = self.folder / sign.RECORD
        cards = [{"code": str(n), "group": "random"} for n in range(60)]
        mock = patch.object(
            sign, "snapshot", side_effect=lambda root: (cards, {"queue": "test"})
        )
        mock.start()
        self.addCleanup(mock.stop)

    def write(self, decisions, queue="test"):
        data = json.dumps({"queue": queue, "decisions": decisions}, indent=2).encode()
        self.current.write_bytes(data)
        self.current.chmod(0o600)
        return data

    def test_record_and_verify(self):
        original = self.write({"2": "approved"})
        with self.assertRaises(ValueError):
            sign.run(self.root)
        sign.run(self.root, True)
        saved = self.receipt.read_bytes()
        self.assertEqual(self.old.read_bytes(), original)
        self.assertEqual(json.loads(saved)["saved_before"], 1)
        self.assertEqual(
            json.loads(self.current.read_bytes())["decisions"],
            {str(i): "approved" for i in range(60)},
        )
        sign.run(self.root)
        sign.run(self.root, True)
        self.assertEqual(saved, self.receipt.read_bytes())
        changed = self.write({"3": "recheck"})
        with self.assertRaises(ValueError):
            sign.run(self.root, True)
        self.assertEqual(changed, self.current.read_bytes())
        self.assertEqual(original, self.old.read_bytes())

    def test_unresolved_or_unrecognized_progress_never_overwritten(self):
        for d, q in [
            ({"0": "recheck"}, "test"),
            ({"x": "approved"}, "test"),
            ({}, "other"),
        ]:
            previous = self.write(d, q)
            with self.assertRaises(ValueError):
                sign.run(self.root, True)
            self.assertEqual(previous, self.current.read_bytes())
            self.assertFalse(self.old.exists())
            self.assertFalse(self.receipt.exists())
