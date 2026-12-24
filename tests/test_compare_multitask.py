"""Synthetic two-knee examples for the shared-model comparison."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import roc_auc_score

    from oai import compare_multitask as cmp
except ModuleNotFoundError as error:
    if error.name not in {
        "sklearn",
        "scipy",
        "torch",
        "torchvision",
        "threadpoolctl",
        "pyreadstat",
    }:
        raise
    raise unittest.SkipTest("Use the isolated development environment.") from None


def generated():
    i = np.arange(100)
    rng = np.random.default_rng(8)
    tables, raw = {}, {}
    for seed in cmp.SEEDS:
        common = pd.DataFrame(
            {
                "id": (i // 2).astype(str),
                "side": np.where(i % 2, "R", "L"),
                "outer": np.repeat(
                    np.random.default_rng(seed).permutation(50) % 5 + 1, 2
                ),
                "kl": i % 5,
                "project": np.where(i % 7 == 0, "30", "22"),
                "frequent": i % 4 != 0,
            }
        )
        size = (i % 3 != 0) & common.project.ne("30")
        dominant = size & (i % 2 == 0)
        for target, y in zip(cmp.TARGETS, (size, dominant), strict=True):
            p = rng.integers(1, 10, len(i)) / 10
            tables[seed, target] = common.assign(positive=y, T=p, call_T=p > 0.35)
        for arm in cmp.ARMS:
            predictions = common.assign(size=size, dominant=dominant)
            for target in cmp.TARGETS:
                p = rng.integers(1, 10, len(i)) / 10
                predictions["p_" + target] = p
                predictions["call_" + target] = p >= 0.6
                tables[seed, target][arm] = p
                tables[seed, target]["call_" + arm] = p >= 0.6
            if arm != "dual":
                predictions[cmp.KL] = rng.dirichlet(np.ones(5), len(i))
            raw[seed, arm] = predictions
    return tables, raw


class JointEvaluation(unittest.TestCase):
    def test_detects_reference_probability_and_fold_corruption(self):
        tables, raw = generated()
        size, dominant = [tables[cmp.SEED, t] for t in cmp.TARGETS]
        data = cmp.reference(size, dominant)
        p = raw[cmp.SEED, "joint"]
        check = cmp.align(data, p.iloc[::-1], "joint")
        np.testing.assert_array_equal(check.p_size, p.p_size)
        for key, value in [
            ("id", "invalid"),
            ("side", "R"),
            ("outer", 9),
            ("kl", 9),
            ("size", True),
            ("dominant", True),
            ("p_size", 1.1),
            ("p_dominant", np.nan),
            ("call_dominant", 3),
            ("p_kl3", -0.1),
            ("p_kl2", 1),
        ]:
            test = p.copy()
            if key == "call_dominant":
                test[key] = test[key].astype(int)
            test.loc[0, key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                cmp.align(data, test, "joint")
        for test in (
            p.iloc[1:],
            pd.concat([p.iloc[1:], p.iloc[[1]]]),
            p.assign(call_size=~p.call_size),
        ):
            with self.assertRaises(ValueError):
                cmp.align(data, test, "joint")
        broken = size.copy()
        for d in (broken, dominant):
            d.loc[0, "outer"] = (d.loc[0, "outer"] % 5) + 1
        with self.assertRaises(ValueError):
            cmp.reference(broken, dominant)

    def test_paired_changes_use_whole_people_and_average_ranks(self):
        tables, _ = generated()
        seeds = cmp.SEEDS
        items = {s: tables[s, "dominant"] for s in seeds}
        first = items[cmp.SEED]
        ids, which = np.unique(first.id, return_inverse=True)
        models = ("T", *cmp.ARMS)
        draws = 10
        rng = np.random.default_rng(cmp.SEED)
        simulated = []
        for _ in range(draws):
            sample = rng.integers(len(ids), size=len(ids))
            ix = np.concatenate([np.flatnonzero(which == j) for j in sample])
            simulated.append(
                np.mean(
                    [
                        [
                            roc_auc_score(d.positive.iloc[ix], d[m].iloc[ix])
                            for m in models
                        ]
                        for d in items.values()
                    ],
                    axis=0,
                )
            )
        rank = np.asarray(simulated)
        result = pd.DataFrame(cmp.boot(items, models, draws=draws, chunk=4)).set_index(
            ["seed", "metric"]
        )
        for a, b in [
            ("joint", "T"),
            ("dual", "T"),
            ("more", "T"),
            ("more", "joint"),
            ("joint", "dual"),
        ]:
            row = result.loc["mean", a + " minus " + b]
            expected = rank[:, models.index(a)] - rank[:, models.index(b)]
            np.testing.assert_allclose(
                [row.low, row.high], np.percentile(expected, [2.5, 97.5]), atol=1e-12
            )
            self.assertEqual(row.valid_draws, draws)
        wrong = items.copy()
        wrong[seeds[-1]] = first.iloc[::-1]
        with self.assertRaises(ValueError):
            cmp.boot(wrong, models, draws=4)

    def test_same_grade_pair_counts_and_no_positive_controls(self):
        tables, _ = generated()
        items = {s: tables[s, "size"] for s in cmp.SEEDS}
        first = items[cmp.SEED]
        pos = first[first.positive]
        neg = first[~first.positive]
        delta = pos.joint.to_numpy()[:, None] - neg.joint.to_numpy()[None, :]
        same = pos.kl.to_numpy()[:, None] == neg.kl.to_numpy()[None, :]
        models = ("T", *cmp.DEFAULT)
        rows = pd.DataFrame(cmp.boot(items, models, within=True, draws=4)).set_index(
            ["seed", "metric"]
        )
        row = rows.loc[cmp.SEED, "joint"]
        self.assertEqual(row.pairs, same.sum())
        self.assertAlmostEqual(
            row.auroc, ((delta > 0) + 0.5 * (delta == 0))[same].mean()
        )
        empty = cmp.boot(
            {s: d.assign(positive=False) for s, d in items.items()}, models, draws=4
        )
        self.assertTrue(
            all(x["valid_draws"] == 0 and np.isnan(x["auroc"]) for x in empty)
        )

    def test_output_uses_aggregates_and_rejects_changed_inputs(self):
        tables, raw = generated()
        baseline = {
            k: t.drop(columns=[name for m in cmp.ARMS for name in (m, "call_" + m)])
            for k, t in tables.items()
        }

        def source(root):
            return {k: t.copy() for k, t in baseline.items()}, None, {"test": "fixed"}

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(cmp.ref, "load", source),
            patch.object(cmp, "DRAWS", 5),
        ):
            root = Path(temp)
            meta = root / "outputs/dev04/evaluation.json"
            meta.parent.mkdir(parents=True)
            meta.write_text(json.dumps({"inputs_sha256": {"test": "fixed"}}))
            for (s, arm), d in raw.items():
                path = root / f"private/dev06/s{s}/{arm}.csv"
                path.parent.mkdir(parents=True, exist_ok=True)
                d.iloc[::-1].to_csv(path, index=False)
            for arms, folder in [(cmp.ARMS, "more"), (cmp.DEFAULT, "main")]:
                cmp.run(root, arms)
                out = root / "outputs/dev06" / folder
                rows = pd.read_csv(out / "contrasts.csv")
                self.assertNotIn("id", rows)
                self.assertIn("joint minus dual", set(rows.metric))
                self.assertEqual(
                    "more minus joint" in set(rows.metric), folder == "more"
                )
                self.assertEqual(
                    len(pd.read_csv(out / "kl.csv")), len(cmp.SEEDS) * (len(arms) - 1)
                )
                large = rows[rows.group.eq(cmp.BML)]
                self.assertEqual(set(large.target), {"dominant"})
                self.assertTrue(
                    large.knees.eq(tables[cmp.SEED, "size"].positive.sum()).all()
                )
                self.assertIn("KL 0-1", (out / "comparison.md").read_text())
            meta.write_text(json.dumps({"inputs_sha256": {}}))
            with self.assertRaises(ValueError):
                cmp.load(root, cmp.DEFAULT)

    def test_masked_early_mri_contrasts(self):
        from oai import compare_early as early

        tables, raw = generated()
        early_files = {s: raw[s, "more"].query("kl<=1").copy() for s in cmp.SEEDS}
        data = early.restrict(tables, early_files)
        self.assertTrue(all(len(d) == 40 and d.kl.le(1).all() for d in data.values()))
        intervals, _ = early.evaluate(data, draws=8)
        change = intervals[intervals.metric.eq("early minus more")]
        self.assertEqual(len(change), 2 * 4 * 5)
        self.assertTrue(change.auroc.eq(0).all())
        self.assertIn("KL 0–1", early.report(intervals))
        early_files[cmp.SEED] = raw[cmp.SEED, "more"]
        with self.assertRaises(ValueError):
            early.restrict(tables, early_files)
