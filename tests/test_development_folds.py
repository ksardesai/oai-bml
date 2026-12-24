"""Offline, synthetic checks for provisional nested participant splits."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from oai import development_folds as dev


def fixture():
    pairs, films, headers = [], [], []
    for i in range(60):
        person = f"{i:07d}"
        barcode = f"0166{i:08d}"
        sides = "LR" if i % 6 == 0 else "LR"[i % 2]
        film = {
            "id": person,
            "filename": f"film_{i}.dcm",
            "pa_barcode": barcode,
            "pa_date": "2005-01-01",
        }
        films.append(dict(film, sides=sides, member=f"member{i}", offset=str(i * 10)))
        headers.append(
            dict(
                film,
                patient_id=person,
                accession=barcode,
                study_date="20050101",
                timepoint_p01="1",
                knees=str(len(sides)),
                state="read",
                view="AP" if i % 4 == 0 else "PA",
                flags="sop_uid_mismatch" if i == 0 else "",
                study_uid=f"2.25.1.{i}",
                series_uid=f"2.25.2.{i}",
                image_uid=f"2.25.3.{i}",
            )
        )
        for side in sides:
            idx = len(pairs)
            grade = idx % 4
            scores = dict.fromkeys(dev.sizes, "0")
            scores[dev.sizes[idx % 10]] = str(grade)
            pairs.append(
                dict(
                    scores,
                    id=person,
                    side=side,
                    visit="V00",
                    pa_barcode=barcode,
                    xr_barcode=barcode,
                    xr_project="15",
                    mri_record=f"mr{idx}",
                    xr_record=f"xr{idx}",
                    pa_date="2005-01-01",
                    mri_date="2005-01-15",
                    hold_acquisition="False",
                    grade=str(grade),
                    positive=str(grade >= 2),
                    site="ABCDE"[i % 5],
                    kl=str(idx % 5),
                    jsn_m="1",
                    jsn_l="0",
                    mri_source_visit="enrollment (00 table)",
                    xr_source_visit="screening (00 table)",
                    pa_source_visit="screening (protocol)",
                )
            )
    paired = pd.DataFrame(pairs)
    return paired[dev.LINK].copy(), paired, pd.DataFrame(films), pd.DataFrame(headers)


class DevelopmentFolds(unittest.TestCase):
    def setUp(self):
        self.tables = fixture()
        constants = patch.multiple(dev, PEOPLE=60, KNEES=70)
        constants.start()
        self.addCleanup(constants.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "private").mkdir(mode=0o700)
        self.private = self.root / "private/dev01/folds.csv"
        self.output = self.root / "outputs/dev01"

    def write_inputs(self, shuffle=False):
        for file, data in zip(dev.SOURCES, self.tables, strict=True):
            path = self.root / "private" / file
            path.parent.mkdir(exist_ok=True)
            if shuffle:
                data = data.sample(frac=1, random_state=7)
            data.to_csv(path, index=False)

    def test_run_balanced_nested_folds_and_permutation_invariance(self):
        self.write_inputs()
        result = dev.run(self.root)
        folds = pd.read_csv(self.private, dtype={"id": str})
        self.assertEqual(
            list(folds),
            ["id", "side", "outer", "inner1", "inner2", "inner3", "inner4", "inner5"],
        )
        self.assertEqual(len(folds), 70)
        expected = dev.load(self.root)
        self.assertTrue(expected[["id", "side"]].equals(folds[["id", "side"]]))
        self.assertEqual(expected["view"].eq("AP").sum(), 20)
        self.assertEqual(expected.positive.sum(), 34)
        self.assertTrue(folds.groupby("id").nunique().drop(columns="side").eq(1).all().all())
        self.assertEqual(result.role.value_counts().to_dict(), {
            "train": 20, "validation": 15, "test": 5,
        })
        self.assertTrue((result[["positive", "negative"]] > 0).all().all())
        self.assertTrue(result.filter(regex="^kl").sum(axis=1).eq(result.knees).all())
        self.assertTrue(result.filter(regex="^site_").sum(axis=1).eq(result.knees).all())
        tests = result[result.role.eq("test")]
        self.assertEqual(tests.people.tolist(), [12] * 5)
        self.assertEqual(tests.positive.sum(), 34)
        self.assertEqual(tests.knees.sum(), 70)
        for i in dev.OUTER:
            outer_test = folds.outer.eq(i)
            inner = folds[f"inner{i}"]
            self.assertTrue(inner.eq(0).equals(outer_test))
            for j in dev.INNER:
                validation = inner.eq(j)
                train = ~outer_test & ~validation
                self.assertEqual(folds.loc[validation, "id"].nunique(), 16)
                for field in dev.FILM:
                    held = set(expected.loc[validation, field])
                    self.assertTrue(held.isdisjoint(expected.loc[train | outer_test, field]))
        paths = [self.private, self.output / "folds.csv", self.output / "folds.md"]
        before = [path.read_bytes() for path in paths]
        for path in paths:
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(path.parent.stat().st_mode & 0o777, 0o700)
        self.assertFalse(set(dev.FILM) & set(result))
        self.write_inputs(shuffle=True)
        dev.run(self.root)
        self.assertEqual(before, [path.read_bytes() for path in paths])

    def test_invalid_frozen_linkage_or_outcome_rejected(self):
        for table, field, value in [
            (0, "side", "R"),
            (0, "xr_record", "changed"),
            (1, "hold_acquisition", "True"),
            (1, "grade", "1"),
            (1, "positive", "True"),
            (1, "kl", "5"),
            (1, "jsn_l", ""),
            (1, "site", "B"),
            (1, dev.sizes[-1], ""),
            (1, dev.sizes[0], "1.5"),
            (1, dev.sizes[3], "4"),
            (2, "member", "member1"),
            (2, "sides", "L"),
            (3, "study_uid", "2.25.1.1"),
            (3, "series_uid", "2.25.3.1"),
            (3, "image_uid", "2.25.3.1"),
            (3, "patient_id", "0000001"),
            (3, "accession", "016600000001"),
            (3, "study_date", "20050102"),
        ]:
            with self.subTest(table=table, field=field, value=value):
                data = [x.copy() for x in self.tables]
                data[table].loc[0, field] = value
                with self.assertRaises(ValueError):
                    dev.validate(*data)

    def test_independent_leakage_and_class_checks(self):
        data = dev.validate(*self.tables)
        folds = dev.split(data)
        for field in ("id", "filename", "image_uid"):
            with self.subTest(field=field):
                changed = data.copy()
                first = folds.outer.eq(1)
                changed.loc[first, field] = data.loc[~first, field].iloc[0]
                with self.assertRaises(ValueError):
                    dev.verify(changed, folds)
        corrupt = folds.copy()
        corrupt.loc[folds.outer.eq(1), "inner1"] = 1
        with self.assertRaisesRegex(ValueError, "Outer test"):
            dev.verify(data, corrupt)
        with self.assertRaisesRegex(ValueError, "Missing outcome class"):
            dev.verify(data.assign(positive=False), folds)

    def test_conflict_fails_before_publication(self):
        self.write_inputs()
        (self.root / "outputs").mkdir(mode=0o700)
        self.output.mkdir(mode=0o700)
        report = self.output / "folds.md"
        report.write_text("preserve")
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            dev.run(self.root)
        self.assertEqual(report.read_text(), "preserve")
        self.assertFalse(self.private.exists())
        self.assertFalse((self.output / "folds.csv").exists())
