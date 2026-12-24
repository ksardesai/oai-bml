"""Offline synthetic checks for the extended BU data and center holdouts."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    from oai import expanded_data as exp
    from oai.repeat_folds import partitions
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "torchvision", "sklearn", "scipy", "threadpoolctl"}:
        raise
    raise unittest.SkipTest("Requires the isolated development environment.") from None


def fixture():
    data, labels, reads, people = [], [], [], []
    for i in range(150):
        person = f"{i:07d}"
        site = "ABCDE"[i % 5]
        people.append({"id": person, "site": site})
        for side in "LR" if i % 10 == 0 else "R":
            idx = len(data) + 1
            skipped = i % 17 == 0
            kl = 0 if skipped else idx % 5
            positive = bool(i % 2)
            unknown = positive and i % 13 == 0
            record = {
                "id": person,
                "xr_barcode": f"barcode-{i}",
                "kl": kl,
                "jsn_m": idx % 4,
                "jsn_l": 0,
            }
            data.append(
                dict(
                    record,
                    side=side,
                    site=site,
                    xr_record=f"{idx}.0",
                    xr_project="15",
                    positive=positive,
                )
            )
            scores = {
                k: "A" if skipped else float(idx % v) for k, v in exp.EXTRA.items()
            }
            reads.append(
                dict(
                    record,
                    side=1 if side == "R" else 2,
                    project="15",
                    record=idx,
                    **scores,
                )
            )
            labels.append(
                dict(
                    scores,
                    id=person,
                    side=side,
                    project="30" if unknown else "22",
                    dominant=None if unknown else positive and i % 11 != 0,
                )
            )
    base, ref, xr, enrollees = map(pd.DataFrame, (data, labels, reads, people))
    for field in (
        "filename",
        "pa_barcode",
        "member",
        "offset",
        "accession",
        "study_uid",
        "series_uid",
        "image_uid",
    ):
        base[field] = field + base.id
    ref["dominant"] = ref.dominant.astype("boolean")
    return base, ref, xr, enrollees


class ExpandedTests(unittest.TestCase):
    def test_source_and_codes(self):
        base, ref, xr, people = fixture()
        d = exp.attach(base, ref, xr.iloc[::-1], people)
        self.assertEqual(len(exp.EXTRA), 12)
        self.assertEqual(sum(n == 2 for n in exp.EXTRA.values()), 4)
        self.assertEqual(
            set(exp.EXTRA), set(exp.release_map().internal_field) & set(exp.EXTRA)
        )
        self.assertTrue(d[base.columns].equals(base))
        self.assertTrue(d.loc[ref.xrosfl.eq("A"), list(exp.EXTRA)].isna().all().all())
        for col, value in [
            ("id", "other"),
            ("side", 7),
            ("record", 9999),
            ("xr_barcode", "bad"),
            ("kl", 4),
            ("xrcytm", 2),
            ("project", "37"),
        ]:
            bad = xr.copy()
            bad.loc[0, col] = value
            with self.subTest(field=col), self.assertRaises(ValueError):
                exp.attach(base, ref, bad, people)
        with self.assertRaises(ValueError):
            exp.attach(base, ref, xr, people.assign(site="D"))
        with self.assertRaises(ValueError):
            exp.attach(base, ref.iloc[::-1], xr, people)

    def test_missing_and_nonstandard_grades(self):
        row = {k: 0 for k in exp.EXTRA}
        for field, val in [
            ("xrcyfl", 2),
            ("xrosfm", 3.5),
            ("xrscfl", "P"),
            ("xrscfl", "A"),
            ("xrcyfl", "T"),
            ("xrcyfl", np.nan),
        ]:
            with self.subTest(field=field, value=val), self.assertRaises(ValueError):
                exp.grades(pd.DataFrame([{**row, field: val, "kl": 0}]))
        with self.assertRaises(ValueError):
            exp.grades(pd.DataFrame([{**dict.fromkeys(exp.EXTRA, "A"), "kl": 2}]))

    def test_training_only_center_assignment(self):
        d = fixture()[0]
        a = exp.center_folds(d)
        d.loc[d.site.eq("A"), "positive"] = False
        b = exp.center_folds(d)
        self.assertTrue(a.inner1.equals(b.inner1))
        self.assertTrue(a.outer.equals(d.site.map(exp.CODES)))
        self.assertTrue(a.groupby("id")[exp.FOLDS[2:]].nunique().eq(1).all().all())
        d.loc[0, "site"] = "B"
        with self.assertRaises(ValueError):
            exp.center_folds(d)

    def test_masks_and_preserved_splits(self):
        base, ref, xr, people = fixture()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        info = []
        repeats = {}
        for seed in exp.SEEDS:
            folds = partitions(base, seed)
            scheme = f"s{seed}"
            repeats[scheme] = folds
            path = root / f"private/dev03/{scheme}/folds.csv"
            path.parent.mkdir(parents=True)
            folds.to_csv(path, index=False)
            info.append(
                {"seed": seed, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            )
        base[exp.FOLDS] = repeats[exp.SCHEMES[0]]
        manifest = root / "outputs/dev03/repeat_partitions.csv"
        manifest.parent.mkdir(parents=True)
        pd.DataFrame(info).to_csv(manifest, index=False)
        expected = {}
        for name in exp.TARGETS:
            selected = ref.xrosfl.ne("A")
            if name != "size":
                selected &= ref.dominant.notna()
            y = ref.dominant if name == "dominant" else base.positive
            expected[name] = (
                int(selected.sum()),
                base.loc[selected, "id"].nunique(),
                int(y[selected].sum()),
            )
        with (
            patch.object(exp, "checked_data", return_value=base),
            patch.object(exp, "labels", return_value=ref),
            patch.object(exp, "confirm"),
            patch.object(exp, "source_tables", return_value=(xr, people)),
            patch.object(exp, "EXPECTED", expected),
        ):
            original, assignments = exp.datasets(root)
            self.assertEqual(len(assignments), 12)
            for (name, scheme), (frame, mask) in assignments.items():
                self.assertEqual(mask.dtype, bool)
                self.assertTrue(
                    frame.id.equals(original.loc[mask, "id"].reset_index(drop=True))
                )
                self.assertTrue(frame[list(exp.EXTRA)].notna().all().all())
                if scheme != "site":
                    self.assertTrue(
                        frame[exp.FOLDS].equals(
                            repeats[scheme].loc[mask].reset_index(drop=True)
                        )
                    )
                if name == "matched":
                    dom, dom_mask = assignments["dominant", scheme]
                    self.assertTrue(dom[exp.FOLDS].equals(frame[exp.FOLDS]))
                    np.testing.assert_array_equal(mask, dom_mask)
                    self.assertGreater(frame.positive.sum(), dom.positive.sum())
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "Changed repeated folds"):
                exp.datasets(root)
