"""Synthetic checks for selected BU grades and the fixed image-logit comparison."""

import unittest

import numpy as np
import pandas as pd

try:
    from oai import combined_expanded as e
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
    raise unittest.SkipTest("Use the model training environment.") from None


def sample():
    n = 360
    j = np.arange(n) // 2
    rng = np.random.default_rng(109)
    y = rng.integers(0, 10, n)
    df = pd.DataFrame(
        {
            "id": ["synthetic-" + str(i) for i in j],
            "side": np.tile(["L", "R"], n // 2),
            "site": np.array(list("ABCDE"))[j % 5],
            "kl": rng.integers(0, 5, n),
            "jsn_m": rng.integers(0, 4, n),
            "jsn_l": rng.integers(0, 4, n),
            "age": rng.uniform(45, 78, n)[j],
            "sex": np.where(j % 2, "F", "M"),
            "bmi": rng.uniform(20, 40, n)[j],
            "outer": j % 5 + 1,
            "size": y < 5,
            "dominant": y < 3,
            **{
                name: rng.integers(0, k, n).astype(float)
                for name, k in e.ed.EXTRA.items()
            },
        }
    )
    for k in FILM:
        if k != "id":
            df[k] = df.id + "-" + k
    df.loc[0, "kl"] = 1
    df.loc[0, list(e.ed.EXTRA)] = np.nan
    for t in e.cc.TARGETS:
        df["p_" + t] = rng.uniform(0.01, 0.99, n)
    states = {}
    for i in e.OUTER:
        key = f"inner{i}"
        df[key] = np.where(df.outer == i, 0, 1 + j % 3)
        train = df.loc[df.outer.ne(i)]
        inner = (
            train[["id", "side", key]]
            .rename(columns={key: "inner"})
            .reset_index(drop=True)
        )
        cal = {}
        for t in e.cc.TARGETS:
            inner[t] = rng.normal(size=len(train))
            cal[t], _ = e.ff.calibrate(train[t].to_numpy(int), inner[t].to_numpy(float))
        states[i] = ({"fold": i, "cal": cal}, inner)
    return df, states


class ExpandedTest(unittest.TestCase):
    def test_complete_cases_only(self):
        df, st = sample()
        d, reduced = e.restrict(df, st)
        self.assertEqual(len(d), len(df) - 1)
        self.assertTrue(
            d[e.ed.FOLDS].equals(df.iloc[1:][e.ed.FOLDS].reset_index(drop=True))
        )
        for i in e.OUTER:
            inner = reduced[i][1]
            self.assertEqual(len(inner), d.outer.ne(i).sum())
            self.assertEqual(len(st[i][1]) - len(inner), int(i != 1))
        for err in ["partial", "higher", "inner", "fold", "range"]:
            df, st = sample()
            if err == "partial":
                df.loc[0, next(iter(e.ed.EXTRA))] = 0
            if err == "higher":
                df.loc[0, "kl"] = 2
            if err == "inner":
                st[1][1].loc[0, "inner"] = 0
            if err == "fold":
                df.loc[0, "outer"] = 2
            if err == "range":
                df.loc[3, next(iter(e.ed.EXTRA))] = 7
            with self.subTest(error=err), self.assertRaises(ValueError):
                e.restrict(df, st)

    def test_coefficients_refit_and_held_out_invariance(self):
        d, states = e.restrict(*sample())
        scores, models = e.estimate(d, states, "dominant")
        raw = scores.to_csv(index=False).encode()
        verified = e.replay(d, states, "dominant", raw, e.json_bytes(models))
        self.assertTrue(np.array_equal(verified.fusion, d.p_dominant))
        self.assertEqual(
            len(models["1"]["E"]["columns"]) - len(models["1"]["B"]["columns"]),
            sum(e.ed.EXTRA.values()),
        )
        for i in e.OUTER:
            for name in ("B", "E"):
                baseline = models[str(i)][name]["fit"]
                stack = models[str(i)][name + "_fusion"]["fit"]
                self.assertAlmostEqual(stack["center"][2], states[i][1].dominant.mean())
                self.assertEqual(stack["alpha"], baseline["alpha"])
        held = d.outer.eq(1)
        d.loc[held, "dominant"] = ~d.loc[held, "dominant"]
        altered, changed = e.estimate(d, states, "dominant")
        self.assertEqual(changed["1"], models["1"])
        self.assertTrue(
            altered.loc[held, list(e.MODELS)].equals(scores.loc[held, list(e.MODELS)])
        )
        d.loc[held, "dominant"] = ~d.loc[held, "dominant"]
        models["1"]["E_fusion"]["fit"]["intercept"] += 5
        with self.assertRaises(ValueError):
            e.replay(d, states, "dominant", raw, e.json_bytes(models))

    def test_paired_cluster_intervals_and_ties(self):
        d, _ = sample()
        d["positive"] = d["size"]
        rng = np.random.default_rng(45)
        for name in e.MODELS:
            d[name] = rng.integers(1, 10, len(d)) / 10
        d["E_fusion"] = d["E"]
        rows = {r["metric"]: r for r in e.bootstrap(d, draws=146)}
        delta = rows["E_fusion minus E"]
        self.assertEqual(delta["people"], 180)
        self.assertEqual([delta[k] for k in ("auroc", "low", "high")], [0, 0, 0])
        ids, who = np.unique(d.id, return_inverse=True)
        indices = np.random.default_rng(e.SEED).integers(len(ids), size=(146, len(ids)))
        values = []
        for draw in indices:
            w = np.bincount(draw, minlength=len(ids))[who]
            values.append(
                e.roc_auc_score(d.positive, d.E, sample_weight=w)
                - e.roc_auc_score(d.positive, d.B, sample_weight=w)
            )
        np.testing.assert_allclose(
            np.percentile(values, [2.5, 97.5]),
            [rows["E minus B"][k] for k in ("low", "high")],
            atol=1e-12,
        )
