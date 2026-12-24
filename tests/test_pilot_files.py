"""Synthetic listings only. No NIH connection or link resolution."""

import unittest

from oai.pilot_files import select


class ListingTest(unittest.TestCase):
    def setUp(self):
        self.ids = {f"{i:07d}": f"{i:012d}" for i in range(10)}
        self.rows = [
            {
                "download_alias": f"{pid}/{code}.dcm",
                "nda_s3_url": f"s3://test/{pid}/{code}.dcm",
                "file_size": "1234567",
                "package_file_id": str(i),
            }
            for i, (pid, code) in enumerate(self.ids.items())
        ]

    def test_exact_ten(self):
        stats, items = select(self.rows, self.ids)
        self.assertEqual(len(items), 10)
        self.assertEqual(stats["selected_bytes"], 12345670)

    def test_partial_or_ambiguous(self):
        self.assertFalse(select(self.rows[:-1], self.ids)[1])
        duplicate = dict(self.rows[2], package_file_id="200")
        duplicate["download_alias"] += ".copy"
        duplicate["nda_s3_url"] += ".copy"
        self.assertFalse(select([*self.rows, duplicate], self.ids)[1])

    def test_bad_alias_size_or_shared_link(self):
        for change in (
            {"download_alias": "../bad"},
            {"file_size": "50000000000"},
            {"nda_s3_url": self.rows[5]["nda_s3_url"]},
            {"package_file_id": "5"},
        ):
            rows = [*self.rows]
            rows[0] = dict(rows[0], **change)
            with self.assertRaises(ValueError):
                select(rows, self.ids)

    def test_id_alone_and_embedded_code_rejected(self):
        self.rows[0].update(
            download_alias="0000000/scan.dcm", nda_s3_url="s3://test/7000000000000"
        )
        self.assertFalse(select(self.rows, self.ids)[1])

    def test_swapped_barcode_rejected(self):
        self.rows[0].update(
            download_alias="0000000/000000000005.dcm",
            nda_s3_url="s3://test/0000000/000000000005.dcm",
        )
        self.assertFalse(select(self.rows, self.ids)[1])
