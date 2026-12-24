"""Synthetic edge cases only. No access to participant data."""

import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from audit.audit import outcomes, parts, sizes
from oai.cohort import grades, images, knee_keys, link, resolve
from oai.reader import discover, parse
from oai.run import analyze, run


def read(person="0000001", side=1, project="22", **changes):
    row = dict.fromkeys(sizes + parts, 0)
    row.update(id=person, side=side, project=project, technical="")
    row.update(changes)
    return row


def df(rows):
    return pd.DataFrame(rows).assign(record=range(1, len(rows) + 1))


def plain_xr(side=1, project="15", **changes):
    row = {
        "id": "0000001",
        "side": side,
        "project": project,
        "kl": 2,
        "jsn_m": 1,
        "jsn_l": 0,
        "xr_barcode": "000000000123",
    }
    row.update(changes)
    return row


class ParserTests(unittest.TestCase):
    def test_archive_and_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            with ZipFile(Path(tmp) / "bundle.zip", "w") as z:
                z.writestr("Enrollees.txt", b'ID|X|Y\r\n0000001|"a|b"|NA\r\n')
                z.writestr("subdir/AllClinical01.txt", b"not baseline")
            members, _ = discover(Path(tmp))
            self.assertEqual(len(members), 1)
            parsed, fmt = parse(members[0].read(), ".txt")
            self.assertEqual(fmt, "pipe")
            self.assertEqual(parsed.iloc[0].tolist(), ["0000001", "a|b", "NA"])

    def test_query_description_requires_positive_match(self):
        text = b"example\t01\r\nid\tvar\nSource ID\tDescription\n01\t\n"
        opts = {
            "preamble": "example\t01",
            "description_row": True,
            "columns": {"id": "id"},
            "id_description": "Source ID",
        }
        parsed, fmt = parse(text, ".tsv", opts)
        self.assertEqual((fmt, parsed.iloc[0].tolist()), ("tab", ["01", ""]))
        opts["id_description"] = "wrong label"
        with self.assertRaises(ValueError):
            parse(text, ".tsv", opts)

    def test_bad_header_or_width(self):
        for b in [
            b"ID|id\n1|2",
            b"ID|a\n1|2|3",
            b"ID|a\nID|a",
            b"1|2\n1|2",
            b"ID|a,b\n1|2",
        ]:
            with self.assertRaises(ValueError):
                parse(b, ".txt")

    def test_no_data(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "data/raw").mkdir(parents=True)
            run(root, "pending")
            self.assertIn("Pending", (root / "outputs/feasibility.md").read_text())
            self.assertFalse((root / "outputs/pending/counts.csv").exists())
            with self.assertRaises(ValueError):
                run(root, "pending")


class IngestionTests(unittest.TestCase):
    def test_grades(self):
        for col, v in [
            ("kl", 5),
            ("jsn_l", 1.5),
            ("size_MTP", -1),
            ("fraction_LTP", 4),
        ]:
            with self.assertRaises(ValueError):
                grades(pd.DataFrame({col: [v]}), [col], [])
        d = pd.DataFrame({"kl": ["P", "T", None, 0, 4]})
        grades(d, ["kl"], ["P", "T"])
        self.assertEqual(d.kl.isna().sum(), 3)
        with self.assertRaises(ValueError):
            knee_keys(df([read(side=3)]))

    def test_no_patchwork_and_conflict(self):
        a = read(size_MTA=2, fraction_MTA=3, size_LFP=np.nan)
        b = read(project="65", fraction_MTA=np.nan)
        pick, log = resolve(knee_keys(df([a, b])), "mri")
        self.assertEqual(pick.iloc[0].project, "65")
        self.assertTrue(pd.isna(pick.iloc[0].fraction_MTA))
        self.assertIn("size_MTA", log.iloc[0].discrepant_regions)
        a["size_LFP"] = 0
        pick, log = resolve(knee_keys(df([b, a])), "mri")
        self.assertTrue(log.iloc[0].threshold_conflict)
        self.assertEqual(pick.iloc[0].project, "22")
        b["adjudicated"] = True
        a["adjudicated"] = False
        self.assertEqual(resolve(knee_keys(df([b, a])), "mri")[0].iloc[0].project, "65")
        with self.assertRaises(ValueError):
            resolve(knee_keys(df([read(), read(size_LTC=2)])), "mri")

    def test_same_region(self):
        a = df(
            [
                read(size_MTC=2, fraction_MTC=0, fraction_LFP=3),
                read(size_MTC=2, fraction_MTC=np.nan),
                read(size_MTC=2, fraction_MTC=np.nan, size_LFP=3, fraction_LFP=3),
            ]
        )
        y = outcomes(a.assign(kl=np.nan, age=np.nan, sex="", bmi=25))
        self.assertFalse(y.dominant.iloc[0])
        self.assertTrue(pd.isna(y.dominant.iloc[1]))
        self.assertTrue(y.dominant.iloc[2])
        self.assertTrue(y.early.isna().all())
        a.loc[0, "size_MTA"] = np.nan
        with self.assertRaises(ValueError):
            outcomes(a)

    def test_linkage(self):
        d = knee_keys(df([plain_xr(), plain_xr(2)]))
        with self.assertRaises(ValueError):
            link(d, pd.DataFrame({"id": ["0000001"] * 2}), ["id"])
        pa = df(
            [
                {
                    "id": "0000001",
                    "pa_exam": "Bilateral PA Fixed Flexion Knee",
                    "pa_side": "3: Bilateral",
                    "pa_complete": "1: Yes",
                    "pa_date": "02/15/2004",
                    "pa_rating": "'YD': accepted by default",
                    "pa_barcode": "000000000123",
                }
            ]
        )
        mri = {
            "id": "0000001",
            "side": "1: Right",
            "mri_exam": "R SAG IW TSE FS",
            "mri_complete": "1: Yes",
            "mri_barcode": "001",
            "mri_date": "02/18/2004",
            "mri_rating": "Y",
        }
        with tempfile.TemporaryDirectory() as tmp:
            x = images(
                d,
                {"pa": pa, "mrmeta": df([mri, dict(mri, mri_barcode="002")])},
                Path(tmp),
            )
            self.assertTrue(x.pa_linked.all())
            self.assertTrue(x.mri_date.isna().all())
            self.assertEqual(x.mri_exams.iloc[0], 2)
            x = images(d, {"pa": pa.assign(pa_barcode="other")}, Path(tmp))
            self.assertTrue(x.barcode_mismatch.all())
            with self.assertRaises(ValueError):
                images(d, {"mrmeta": df([dict(mri, side="2: Left")])}, Path(tmp))

    def test_end_to_end(self):
        reads = df(
            [
                read(size_MTA=2, fraction_MTA=3),
                read(side=2, size_LFP=2, fraction_LFP=None),
                read(person="0000002", size_MTC="U"),
                read(person="0000003", project="63A", size_MTA=3),
                read(person="0000004", project="46", fraction_MTC=4),
                read(project="65", size_MTA=1),
                read(person="0000005", project="30"),
            ]
        )
        xr = df(
            [
                plain_xr(),
                plain_xr(2, jsn_m="T"),
                plain_xr(project="37", kl=3),
                plain_xr(project="43", kl=4),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            private = path / "private"
            private.mkdir()
            analyze({"mri": reads, "xr": xr}, private, path)
            a = pd.read_csv(path / "counts.csv")
            overall = a[a.stratum.eq("overall")].set_index("cohort")
            self.assertEqual(
                overall.loc[
                    "labeled",
                    [
                        "knees",
                        "people",
                        "positives",
                        "positive_people",
                        "dominant_unknown",
                    ],
                ].tolist(),
                [3, 2, 2, 1, 1],
            )
            self.assertEqual(overall.loc["paired", "knees"], 1)
            self.assertEqual(len(a[a.stratum.eq("kl")]), 12)
            y = pd.read_csv(private / "labeled.csv", dtype=str, keep_default_na=False)
            self.assertTrue(y.pa_ok.eq("").all() and y.native.eq("").all())
            self.assertEqual(set(y.kl), {"2.0", ""})
            self.assertEqual(list(pd.read_csv(private / "acquisition_ids.csv")), ["id"])
            self.assertTrue(
                all("0000001" not in f.read_text() for f in path.glob("*.csv"))
            )

    def test_mri_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "private").mkdir()
            analyze({"mri": df([read()])}, path / "private", path)
            counts = pd.read_csv(path / "counts.csv")
            self.assertEqual(
                counts.loc[counts.stratum.eq("overall"), "knees"].tolist(), [1, 0]
            )


if __name__ == "__main__":
    unittest.main()
