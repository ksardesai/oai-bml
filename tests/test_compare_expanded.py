"""Synthetic expanded-grade comparisons, including clustered site-rank checks."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import roc_auc_score

    from oai import compare_expanded as cmp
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
    raise unittest.SkipTest(
        "Use the development environment for score evaluation tests."
    ) from None


def synthetic():
    rng = np.random.default_rng(75)
    i = np.arange(120)
    d = pd.DataFrame(
        {
            "id": (i // 2).astype(str),
            "side": np.where(i % 2, "L", "R"),
            "kl": (i // 10) % 5,
            "site": np.asarray(list(cmp.CODES))[(i // 2) % 5],
            "positive": i % 3 == 0,
        }
    )
    tables = {}
    for scheme in cmp.SCHEMES:
        f = d.copy()
        f["outer"] = (
            d.site.map(cmp.CODES)
            if scheme == "site"
            else np.repeat(rng.permutation(60) % 5 + 1, 2)
        )
        for m in cmp.MODELS:
            f[m] = rng.integers(1, 12, size=len(d)) / 12
            f["call_" + m] = f[m] >= 0.4
        tables[scheme] = f
    return tables


class Expanded(unittest.TestCase):
    def test_alignment_rejects_mismatched_reference_or_assignment(self):
        data = synthetic()
        d = data["site"]
        good = cmp.align(d, d.iloc[::-1], "site")
        np.testing.assert_array_equal(good.E, d.E)
        for col, value in [
            ("side", "L"),
            ("positive", False),
            ("site", "C"),
            ("kl", 4),
            ("outer", 3),
            ("B", np.nan),
            ("E", 1.1),
            ("U", -1),
        ]:
            bad = d.copy()
            bad.loc[0, col] = value
            with self.subTest(col=col), self.assertRaises(ValueError):
                cmp.align(d, bad, "site")
        with self.assertRaises(ValueError):
            cmp.align(d, d.iloc[:-1], "site")
        with self.assertRaises(ValueError):
            cmp.align(d, d.assign(call_V=~d.call_V), "site")
        shuffled = data[cmp.SCHEMES[0]]
        with self.assertRaises(ValueError):
            cmp.align(shuffled, shuffled, "site")
        broken = shuffled.copy()
        broken.loc[1, "outer"] = broken.loc[1, "outer"] % 5 + 1
        with self.assertRaises(ValueError):
            cmp.align(broken, broken, cmp.SCHEMES[0])

    def test_weighted_ranker_matches_explicit_same_group_pairs(self):
        rng = np.random.default_rng(44)
        y = np.array([1, 0, 1, 1, 0, 0, 0, 1])
        p = np.array([0.5, 0.6, 0.5, 0.9, 0.4, 0.5, 0.7, 0.2])
        strata = np.array(list("BABAABCD"))
        a, b = np.where(
            (y[:, None] == 1) & (y[None, :] == 0) & (strata[:, None] == strata[None, :])
        )
        w = rng.integers(0, 4, size=(20, len(y)))
        w[0] = 0
        result = cmp.ranker(y, p, strata)(w)
        scores = (p[a] > p[b]) + 0.5 * (p[a] == p[b])
        for index, row in enumerate(w):
            counts = row[a] * row[b]
            if counts.sum():
                self.assertAlmostEqual(
                    result[index], np.average(scores, weights=counts)
                )
            else:
                self.assertTrue(np.isnan(result[index]))

    def test_shared_participant_resampling_and_site_shift(self):
        tables = synthetic()
        people, person = np.unique(tables["site"].id, return_inverse=True)
        draws = 10
        rng = np.random.default_rng(cmp.SEED)
        runs = []
        for _ in range(draws):
            ix = np.concatenate(
                [
                    np.flatnonzero(person == j)
                    for j in rng.integers(len(people), size=len(people))
                ]
            )
            stats = []
            for scheme in cmp.SCHEMES:
                sample = tables[scheme].iloc[ix]
                e = roc_auc_score(sample.positive, sample.E)
                v = roc_auc_score(sample.positive, sample.V)
                stats.append([v, v - e])
            means = np.mean(stats[:-1], axis=0)
            runs.append(
                [
                    stats[-1][0] - means[0],
                    stats[-1][1],
                    means[1],
                    stats[-1][1] - means[1],
                ]
            )
        a = pd.DataFrame(cmp.bootstrap(tables, draws=draws, chunk=3))
        b = pd.DataFrame(cmp.bootstrap(tables, draws=draws, chunk=draws))
        pd.testing.assert_frame_equal(a, b)
        ci = a.set_index(["scheme", "metric"])
        for k, key in enumerate(
            [
                (cmp.SHIFT, "V"),
                ("site", "V minus E"),
                (cmp.RANDOM, "V minus E"),
                (cmp.SHIFT, "V minus E"),
            ]
        ):
            row = ci.loc[key]
            self.assertEqual(row.valid_draws, draws)
            np.testing.assert_allclose(
                [row.low, row.high],
                np.percentile(np.asarray(runs)[:, k], [2.5, 97.5]),
                atol=1e-12,
            )

    def test_matched_pairs_weighting_and_missing_outcomes(self):
        tables = synthetic()
        for within in ("site", "kl"):
            rows = pd.DataFrame(cmp.bootstrap(tables, draws=6, within=within))
            got = rows[(rows.scheme == "site") & (rows.metric == "U")].iloc[0]
            n, values = [], []
            for _, s in tables["site"].groupby(within):
                n.append(s.positive.sum() * (~s.positive).sum())
                values.append(roc_auc_score(s.positive, s.U))
            self.assertEqual(got.pairs, sum(n))
            self.assertAlmostEqual(got.auroc, np.average(values, weights=n))
        negative = {s: data[~data.positive] for s, data in tables.items()}
        empty = cmp.bootstrap(negative, draws=4)
        self.assertTrue(
            all(r["valid_draws"] == 0 and np.isnan(r["auroc"]) for r in empty)
        )
        tables["site"] = tables["site"].iloc[::-1]
        with self.assertRaises(ValueError):
            cmp.bootstrap(tables, draws=5)

    def test_partial_evaluation_is_private_and_separate(self):
        tables = synthetic()
        assignments = {("size", k): (v, None) for k, v in tables.items()}
        small = cmp.evaluate
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(cmp, "datasets", return_value=(None, assignments)),
            patch.object(cmp, "evaluate", side_effect=lambda x: small(x, draws=6)),
            patch.object(cmp, "DRAWS", 6),
        ):
            root = Path(directory)
            for scheme, d in tables.items():
                path = root / "private/dev05/size" / scheme / "oof.csv"
                path.parent.mkdir(parents=True)
                d.iloc[::-1].to_csv(path, index=False)
            folder = root / "outputs/dev05/size"
            folder.parent.mkdir(parents=True, mode=0o700)
            cmp.run(root, "size")
            self.assertFalse((folder.parent / "comparison.md").exists())
            text = (folder / "comparison.md").read_text()
            self.assertIn("BML E / V", text)
            self.assertNotIn("Matched BML E / V", text)
            self.assertIn("KL 2", text)
            scores = pd.read_csv(folder / "metrics.csv")
            self.assertNotIn("id", scores.columns)
            self.assertIn("calibration_slope", scores.columns)
            self.assertIn("sensitivity", scores.columns)
            intervals = pd.read_csv(folder / "contrasts.csv")
            self.assertEqual(set(intervals.target), {"size"})
            self.assertIn(cmp.CENTER, intervals.group.values)
            self.assertIn(cmp.WITHIN, intervals.group.values)
            self.assertIn("Site E", intervals.group.values)
            self.assertEqual((folder / "comparison.md").stat().st_mode & 0o777, 0o600)

    def test_full_evaluation_combines_targets_without_averaging_probabilities(self):
        tables = synthetic()
        stats = cmp.evaluate(tables, draws=5)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(cmp, "datasets", return_value=(None, {})),
            patch.object(cmp, "load", return_value=(tables, {})),
            patch.object(cmp, "evaluate", return_value=stats),
            patch.object(cmp, "DRAWS", 5),
        ):
            root = Path(directory)
            cmp.run(root)
            folder = root / "outputs/dev05"
            text = (folder / "comparison.md").read_text()
            for label in ("Matched BML E / V", "BME proxy E / V", "BML E / V"):
                self.assertIn(label, text)
            ci = pd.read_csv(folder / "contrasts.csv")
            self.assertEqual(set(ci.target), set(cmp.TARGETS))
            v = ci[(ci.group == "All") & (ci.metric == "V") & (ci.scheme == cmp.RANDOM)]
            each = [
                roc_auc_score(tables[s].positive, tables[s].V) for s in cmp.SCHEMES[:-1]
            ]
            np.testing.assert_allclose(v.auroc, np.mean(each))
            self.assertEqual(len(v), len(cmp.TARGETS))

    def test_composition_uses_only_the_measured_or_large_lesion_subset(self):
        from oai import expanded_sensitivity as sensitivity

        size = synthetic()
        component = {
            k: d.assign(positive=d.positive & (d.index % 2 == 0))
            for k, d in size.items()
        }
        tables = {"matched": size, "dominant": component}
        ref = component["site"].copy()
        ref["project"] = np.where(ref.index % 3 == 1, "30", "22")
        estimates = sensitivity.evaluate(tables, ref, draws=10)
        selected = estimates[(estimates.scheme == "site") & (estimates.metric == "V")]
        self.assertEqual(list(selected.knees), [80, 80, 40, 40])
        self.assertEqual(list(selected.positive), [40, 20, 20, 20])
        large = ref[size["site"].positive]
        self.assertAlmostEqual(
            selected.auroc.iloc[2], roc_auc_score(large.positive, large.V)
        )
        self.assertIn("same KL", sensitivity.report(estimates))
        with self.assertRaises(ValueError):
            sensitivity.evaluate(tables, ref.assign(project="30"), draws=5)
        with self.assertRaises(ValueError):
            sensitivity.evaluate(tables, ref.iloc[::-1], draws=5)

    def test_aggregate_view_has_no_knee_keys_and_handles_missing_intervals(self):
        import itertools
        import json

        from oai import expanded_view as view

        df = pd.DataFrame(
            itertools.product(view.TARGETS, view.GROUPS, view.SCHEMES, view.MODELS),
            columns=["target", "group", "scheme", "metric"],
        )
        df = df.assign(
            auroc=0.5, low=0.1, high=0.9, people=5, knees=6, positive=3, id="private"
        )
        df.loc[0, "low"] = np.nan
        payload = view.extract(df)
        self.assertNotIn("private", payload)
        self.assertEqual(
            json.loads(payload)["size"]["All"][view.SCHEMES[0]]["B"], [0.5, None, 0.9]
        )
        with self.assertRaises(ValueError):
            view.extract(pd.concat([df, df]))
