"""Synthetic checks of crop batch scope and checkpoint preservation."""

import json
import tempfile
import unittest
from pathlib import Path

try:
    from oai.crop_signoff import reconcile, save_progress
except ModuleNotFoundError as err:
    if err.name != "scipy":
        raise
    raise unittest.SkipTest("Requires the development environment") from None


class BatchReview(unittest.TestCase):
    def setUp(self):
        self.cards = [
            {"group": g, "code": g[0]} for g in ("random", "warning", "technical")
        ]

    def resolve(self, decisions, signature="a"):
        source = json.dumps({"queue": signature, "decisions": decisions}).encode()
        return json.loads(reconcile(self.cards, "a", source))["decisions"]

    def test_requested_only(self):
        self.assertEqual(self.resolve({}), {"r": "approved", "w": "approved"})
        self.assertEqual(
            self.resolve({"r": "approved", "t": "recheck"}),
            {"r": "approved", "w": "approved", "t": "recheck"},
        )

    def test_reject_ambiguous(self):
        for d in [{"w": "recheck"}, {"x": "approved"}, {"r": "unknown"}]:
            with self.assertRaises(ValueError):
                self.resolve(d)
        with self.assertRaises(ValueError):
            self.resolve({}, "other")

    def test_no_stale_writes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint"
            path.write_bytes(b"live")
            with self.assertRaises(ValueError):
                save_progress(path, b"stale", b"effective")
            self.assertEqual(path.read_bytes(), b"live")
            save_progress(path, b"live", b"effective")
            save_progress(path, b"live", b"effective")
            self.assertEqual(path.read_bytes(), b"effective")
            self.assertFalse(path.stat().st_mode & 0o077)
