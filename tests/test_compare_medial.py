"""Synthetic paired knee data for the medial field and tuning-depth comparisons."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import roc_auc_score

    from oai import compare_medial as cmp
    from oai.development_folds import FILM
except ModuleNotFoundError as exc:
    if exc.name not in {
        "scipy",
        "sklearn",
        "torch",
        "torchvision",
        "threadpoolctl",
        "pyreadstat",
    }:
        raise
    raise unittest.SkipTest("Use the project development interpreter.") from None


def synthetic():
    i = np.arange(180)
    j = i // 2
    rng = np.random.default_rng(47)
    base = pd.DataFrame(
        {
            "id": j.astype(str),
            "side": np.where(i % 2, "L", "R"),
            "outer": j % 5 + 1,
            "kl": (j // 3) % 5,
            "site": np.array(list("ABCDE"))[j % 5],
            "age": 52 + j % 12,
            "sex": np.where(j % 2, "M", "F"),
            "bmi": rng.normal(26, 3, len(i)),
            "jsn_m": rng.integers(0, 4, len(i)),
            "jsn_l": rng.integers(0, 4, len(i)),
            "frequent": (j % 7 > 2).astype(int),
            "positive": i % 2 == 0,
        }
    )
    for v in set(FILM) - {"id"}:
        base[v] = v + "_" + base.id
    for fold in cmp.OUTER:
        base[f"inner{fold}"] = np.where(base.outer == fold, 0, j % 3 + 1)
    ref = base[[*cmp.KEYS, "kl", "frequent"]].copy()
    ref["size"] = i % 2 == 0
    ref["project"] = np.where(j % 13 == 0, "30", np.where(j % 3 == 0, "22", "65"))
    ref["dominant"] = (ref["size"] & (j % 4 != 0)).astype("boolean")
    ref.loc[ref["size"] & ref.project.eq("30"), "dominant"] = pd.NA
    extra = pd.DataFrame([{"id": "extra", "side": "L", "image_uid": "extra_film"}])
    crops = pd.concat([base[[*cmp.KEYS, "image_uid"]], extra], ignore_index=True)
    crops["flag"] = crops.index % 7 == 0
    return base, ref, crops, extra, base[cmp.FOLDS].copy()


def predictions(d, seed):
    rng = np.random.default_rng(seed)
    export = d[[*cmp.KEYS, "outer", "kl", "size", "dominant"]].copy()
    for t in cmp.TARGETS:
        p = rng.integers(1, 10, len(d)) / 10
        export["p_" + t] = p
        export["call_" + t] = p >= 0.3
    export[cmp.KL] = rng.dirichlet(np.ones(5), len(d))
    return export


def sample():
    d = cmp.cohort(*synthetic())
    d["positive"] = d.dominant
    for i, m in enumerate(cmp.MODELS):
        d[m] = predictions(d, i).p_dominant
    return d


class MedialComparison(unittest.TestCase):
    def test_matching_unknowns_and_leakage(self):
        b, r, c, e, f = synthetic()
        d = cmp.cohort(b, r, c, e, f)
        self.assertEqual(len(d), len(r) - r.dominant.isna().sum())
        self.assertFalse(d.loc[d.project.eq("30"), "size"].any())
        np.testing.assert_array_equal(d.flag, c.flag.iloc[: len(r)][r.dominant.notna()])
        for args in [
            (b, r, c.iloc[::-1], e, f),
            (b, r.iloc[1:], c, e, f),
            (b, r, c, e, f.iloc[::-1]),
            (b, r.assign(dominant=r.dominant.fillna(False)), c, e, f),
            (b, r, c.assign(flag=2), e, f),
        ]:
            with self.assertRaises(ValueError):
                cmp.cohort(*args)
        b.loc[2, "outer"] = 1
        with self.assertRaises(ValueError):
            cmp.cohort(b, r, c, e, b[cmp.FOLDS])

    def test_bootstrap_contrasts_match_explicit_person_resampling(self):
        d = sample()
        ids, person = np.unique(d.id, return_inverse=True)
        draws = 11
        rows = pd.DataFrame(cmp.boot(d, draws=draws, chunk=4)).set_index("metric")
        rng = np.random.default_rng(cmp.SEED)
        actual = []
        for _ in range(draws):
            ix = np.concatenate(
                [
                    np.flatnonzero(person == j)
                    for j in rng.integers(len(ids), size=len(ids))
                ]
            )
            sample_scores = d.iloc[ix]
            actual.append(
                {
                    m: roc_auc_score(sample_scores.positive, sample_scores[m])
                    for m in cmp.MODELS
                }
            )
        actual = pd.DataFrame(actual)
        for change in cmp.COMPARISONS:
            a, b = change.split(" minus ")
            self.assertAlmostEqual(
                rows.at[change, "auroc"], rows.at[a, "auroc"] - rows.at[b, "auroc"]
            )
            np.testing.assert_allclose(
                rows.loc[change, ["low", "high"]].to_numpy(float),
                np.percentile(actual[a] - actual[b], [2.5, 97.5]),
                atol=1e-12,
            )
            self.assertEqual(rows.at[change, "valid_draws"], draws)

    def test_exact_grade_with_ties_and_single_class(self):
        d = sample()
        pos = d[d.positive]
        neg = d[~d.positive]
        same = pos.kl.to_numpy()[:, None] == neg.kl.to_numpy()[None, :]
        rows = pd.DataFrame(cmp.boot(d, within=True, draws=6)).set_index("metric")
        for m in cmp.MODELS:
            delta = pos[m].to_numpy()[:, None] - neg[m].to_numpy()[None, :]
            self.assertEqual(rows.at[m, "pairs"], same.sum())
            self.assertAlmostEqual(
                rows.at[m, "auroc"], ((delta > 0) + 0.5 * (delta == 0))[same].mean()
            )
        rows = cmp.boot(d.assign(positive=False), draws=5)
        self.assertTrue(
            all(np.isnan(v["auroc"]) and not v["valid_draws"] for v in rows)
        )

    def test_clinical_prediction_ignores_test_labels(self):
        d = sample()
        held = d.outer.eq(1)
        p, call, _, _ = cmp.nested(d, "B")
        d.loc[held, "positive"] = ~d.loc[held, "positive"]
        other, choice, _, _ = cmp.nested(d, "B")
        np.testing.assert_array_equal(p[held], other[held])
        np.testing.assert_array_equal(call[held], choice[held])

    def test_aggregate_export_and_mismatch_detection(self):
        b, r, c, e, f = synthetic()
        d = cmp.cohort(b, r, c, e, f)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(cmp, "checked_data", return_value=b),
            patch.object(cmp.medial_labels, "labels", return_value=r),
            patch.object(cmp.medial_crop, "read", return_value=c),
            patch.object(cmp.extra_knees, "read", return_value=(e, None, None)),
            patch.object(cmp, "DRAWS", 6),
        ):
            root = Path(tmp)
            priv = root / "private/dev07"
            priv.mkdir(parents=True)
            folds = root / f"private/dev03/s{cmp.SEED}/folds.csv"
            folds.parent.mkdir(parents=True)
            f.to_csv(folds, index=False)
            meta = root / "outputs/dev03/repeat_partitions.csv"
            meta.parent.mkdir(parents=True)
            pd.DataFrame(
                [{"seed": cmp.SEED, "sha256": cmp.digest(folds.read_bytes())}]
            ).to_csv(meta, index=False)
            for i, m in enumerate(cmp.ARMS):
                preds = predictions(d, i)
                preds.iloc[::-1].to_csv(priv / (m + ".csv"), index=False)
            cmp.run(root)
            folder = root / "outputs/dev07"
            grid = pd.read_csv(folder / "contrasts.csv")
            self.assertTrue(set(cmp.FIELDS) == set(grid.metric))
            self.assertEqual(len(pd.read_csv(folder / "outer_metrics.csv")), 2 * 5 * 5)
            self.assertNotIn("id", grid)
            self.assertTrue(
                grid[grid.group.eq(cmp.UNFLAGGED)].knees.eq((~d.flag).sum()).all()
            )
            self.assertEqual(set(grid.target), set(cmp.TARGETS))
            self.assertIn("Within KL", (folder / "comparison.md").read_text())
            info = json.loads((folder / "evaluation.json").read_text())
            self.assertEqual(info["matched_flagged"], int(d.flag.sum()))
            preds.loc[0, "outer"] = 9
            preds.to_csv(priv / (m + ".csv"), index=False)
            with self.assertRaises(ValueError):
                cmp.load(root)
