"""Synthetic patient grouping, stacked validation, and paired regional AUROC tests."""

import unittest

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import roc_auc_score

    from oai import regional_compare as compare
    from oai import regional_fit as run
    from oai import regional_scores as scores
    from oai.development_folds import FILM
except ModuleNotFoundError as exc:
    if exc.name not in {
        "sklearn",
        "scipy",
        "threadpoolctl",
        "torch",
        "torchvision",
        "pyreadstat",
    }:
        raise
    raise unittest.SkipTest("Use the training environment.") from None


def sample():
    ix = np.arange(180)
    levels = ix % 5
    base = pd.DataFrame(
        {
            "id": ["synthetic-" + str(i) for i in ix],
            "side": "R",
            "site": np.array(list("ABCDE"))[levels],
            "kl": ix // 5 % 5,
            "positive": ix % 2 == 1,
            "frequent": ix % 3 == 0,
            "age": 40 + ix % 30,
            "sex": np.where(ix % 2 == 1, "F", "M"),
            "bmi": 24 + ix % 13,
            "jsn_m": ix % 4,
            "jsn_l": ix % 3,
        }
    )
    for k in set(FILM) - {"id"}:
        base[k] = k + base.id
    folds = base[["id", "side"]].copy()
    folds["outer"] = levels + 1
    for i in run.OUTER:
        folds[f"inner{i}"] = np.where(folds.outer.eq(i), 0, ix // 5 % 3 + 1)
    ref = base[["id", "side", "kl", "frequent"]].assign(
        project="65",
        size=base.positive,
        dominant=pd.array((ix % 4 == 1), dtype="boolean"),
    )
    ref.loc[1, "dominant"] = pd.NA
    extra = base.loc[:14, run.extra_knees.COLS].assign(side="L")
    return base, ref, extra, folds


def example_tables():
    rng = np.random.default_rng(804)
    d = sample()[0].assign(project="65")
    d["id"] = np.repeat(d.id.to_numpy()[::2], 2)
    d["side"] = np.tile(["R", "L"], len(d) // 2)
    d["positive"] = rng.random(len(d)) < 0.35
    return {
        s: d.assign(**{k: rng.integers(0, 6, len(d)) / 6 for k in compare.MODELS})
        for s in compare.SCHEMES
    }


class Regional(unittest.TestCase):
    def test_mask_and_film_partition(self):
        base, ref, extra, folds = sample()
        d = run.cohort(base, ref, extra, folds)
        self.assertEqual(len(d), 195)
        self.assertEqual(d.scored.sum(), 179)
        self.assertTrue(d.loc[~d.scored, ["size", "dominant"]].eq(-1).all().all())
        self.assertTrue(d.groupby("id")["outer"].nunique().eq(1).all())
        extra.loc[1, "image_uid"] = extra.loc[3, "image_uid"]
        with self.assertRaises(ValueError):
            run.cohort(base, ref, extra, folds)

    def test_holdout_cannot_change_training(self):
        base, ref, extra, folds = sample()
        d = run.cohort(base, ref, extra, folds)
        f = scores.design(base, ref, folds, d)
        train = f.outer.ne(1)
        inner = (
            f.loc[train, ["id", "side", "inner1"]]
            .rename(columns={"inner1": "inner"})
            .reset_index(drop=True)
        )
        inner["size"] = np.sin(inner.index)
        inner["dominant"] = np.cos(inner.index)
        book = {
            "fold": 1,
            "cal": {
                "size": {
                    "center": [0.0],
                    "median": [0.0],
                    "scale": [1.0],
                    "coef": [1.0],
                    "intercept": 0.0,
                }
            },
        }

        def estimate():
            return scores.add_image(
                f, "size", 1, 1.0, inner, book, np.linspace(0.1, 0.9, (~train).sum())
            )

        pred, state = estimate()
        f.loc[~train, "size"] = ~f.loc[~train, "size"]
        pred2, state2 = estimate()
        self.assertEqual(state, state2)
        np.testing.assert_array_equal(pred, pred2)
        inner.loc[1, "id"] = f.id[0]
        with self.assertRaises(ValueError):
            estimate()

    def test_exact_pairs_and_repeats(self):
        tables = example_tables()
        boot = compare.bootstrap(tables, ("kl", "site"), draws=50)
        meanrow = next(
            u for u in boot if u["metric"] == "region" and u["scheme"] == compare.MEAN
        )
        points = []
        for s, d in tables.items():
            credit = []
            for _, pairs in d.groupby(["kl", "site"]):
                p = pairs[pairs.positive].region.to_numpy()
                n = pairs[~pairs.positive].region.to_numpy()
                diff = p[:, None] - n
                credit.extend(((diff > 0) + 0.5 * (diff == 0)).ravel())
            row = next(u for u in boot if u["metric"] == "region" and u["scheme"] == s)
            self.assertAlmostEqual(np.mean(credit), row["auroc"])
            self.assertEqual(row["pairs"], len(credit))
            if s != "site":
                points.append(row["auroc"])
        self.assertAlmostEqual(meanrow["auroc"], np.mean(points))
        self.assertEqual(meanrow["people"], 90)
        self.assertEqual(meanrow["valid_draws"], 50)
        tables["site"].loc[1, "kl"] = 4
        with self.assertRaises(ValueError):
            compare.bootstrap(tables, (), draws=2)

    def test_sparse(self):
        d = example_tables()["site"]
        d["positive"] = False
        out = compare.bootstrap({"site": d}, (), draws=20)
        self.assertTrue(
            all(np.isnan(r["auroc"]) and r["valid_draws"] == 0 for r in out)
        )
        d.loc[0, "positive"] = True
        row = compare.bootstrap({"site": d}, (), draws=100)[0]
        self.assertGreater(row["valid_draws"], 0)
        self.assertLess(row["valid_draws"], 100)
        self.assertAlmostEqual(row["auroc"], roc_auc_score(d.positive, d.whole))
