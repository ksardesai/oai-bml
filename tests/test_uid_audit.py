"""Synthetic UID collision and mismatch tests."""

import unittest

from oai.uid_audit import compare


class UIDTest(unittest.TestCase):
    def setUp(self):
        self.a = {
            "filename": "first",
            "image": "1.2.1",
            "media": "1.2.1",
            "study": "1.3.1",
            "series": "1.4.1",
            "file_class": "1.6.1",
            "image_class": "1.6.1",
        }
        self.b = {
            **self.a,
            "filename": "second",
            "image": "1.2.2",
            "media": "1.2.2",
            "study": "1.3.2",
            "series": "1.4.2",
        }

    def test_unshared_mismatch(self):
        self.assertEqual(compare([self.a, self.b]), [])
        self.a["media"] = "1.5.7"
        self.assertEqual(compare([self.a, self.b])[0]["flags"], "file_uid_differs")

    def test_crosslink_and_duplicate(self):
        self.a["media"] = self.b["image"]
        flags = compare([self.a, self.b])
        self.assertIn("other_dataset_link", flags[0]["flags"])
        self.assertIn("reused_file_uid", flags[1]["flags"])
        self.a["series"] = self.b["study"]
        self.assertTrue(
            all(
                "shared_dataset_uid" in item["flags"]
                for item in compare([self.a, self.b])
            )
        )
