"""Offline grouped validation and repeated-partition summaries on generated cases."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import roc_auc_score

    from oai import compare_tuning as cmp
except ModuleNotFoundError as exc:
    if exc.name not in {"scipy", "sklearn", "threadpoolctl", "torch", "torchvision"}:
        raise
    raise unittest.SkipTest(
        "Use the development environment for model evaluation tests."
    ) from None


def example():
    i = np.arange(60)
    data = pd.DataFrame(
        {
            "id": (i // 2).astype(str),
            "side": np.where(i % 2, "L", "R"),
            "positive": (i % 2) == 0,
            "kl": (i * 3) % 5,
            "site": np.array(list("ABCDE"))[(i // 2) % 5],
            "view": np.where(i < 6, "AP", "PA"),
            "flags": np.where(i >= 58, "acquisition_date_mismatch", "other"),
            "frequent": i % 3 != 2,
            "days_to_mri_proxy": i - 2,
            "person_fnih": i % 4 < 2,
        }
    )
    for key in set(cmp.grouped.FILM) - {"id"}:
        data[key] = key + "-" + data.id
    return data


def artifacts(data, seed):
    folds = cmp.partitions(data, seed)
    scores = data[cmp.REFERENCE].copy()
    scores["outer"] = folds.outer
    rng = np.random.default_rng(seed)
    for model in cmp.MODELS:
        scores[model] = rng.integers(1, 12, len(data)) / 12
        scores["call_" + model] = scores[model] >= 0.3
    frozen = scores.drop(columns=["T", "U", "call_T", "call_U"])
    tune = scores[cmp.PRED_KEYS + ["T", "U", "call_T", "call_U"]].copy()
    tune["positive"] = tune.positive.astype(int)
    return folds, frozen, tune


def repeats():
    d = example()
    return {seed: cmp.align(d, *artifacts(d, seed)) for seed in cmp.SEEDS}


class CompareTuning(unittest.TestCase):
    def test_alignment_and_rejection(self):
        d = example()
        folds, frozen, tune = artifacts(d, cmp.SEED)
        result = cmp.align(d, folds, frozen.iloc[::-1], tune.iloc[::-1])
        np.testing.assert_array_equal(result.U, tune.U)
        for col, value in [
            ("side", "L"),
            ("outer", 7),
            ("positive", 0),
            ("kl", 3),
            ("U", 1.1),
            ("T", np.nan),
        ]:
            changed = tune.copy()
            changed.loc[0, col] = value
            with self.subTest(col=col), self.assertRaises(ValueError):
                cmp.align(d, folds, frozen, changed)
        with self.assertRaises(ValueError):
            cmp.align(d, folds, frozen.iloc[:-1], tune)
        with self.assertRaises(ValueError):
            cmp.align(d, folds, frozen, pd.concat([tune, tune.iloc[[1]]]))
        with self.assertRaises(ValueError):
            cmp.align(d, folds, frozen, tune.assign(call_T=~tune.call_T))

    def test_shared_participant_draws_match_explicit_sampling(self):
        tables = repeats()
        rng = np.random.default_rng(cmp.SEED)
        ids, person = np.unique(tables[cmp.SEED].id, return_inverse=True)
        draws = 15
        deltas = []
        for _ in range(draws):
            ix = np.concatenate(
                [
                    np.flatnonzero(person == j)
                    for j in rng.integers(len(ids), size=len(ids))
                ]
            )
            ranks = []
            for frame in tables.values():
                sampled = frame.iloc[ix]
                ranks.append(
                    roc_auc_score(sampled.positive, sampled.U)
                    - roc_auc_score(sampled.positive, sampled.B)
                )
            deltas.append(ranks)
        ci, spread = cmp.bootstrap(tables, draws)
        ci = pd.DataFrame(ci).set_index(["seed", "metric"])
        for j, seed in enumerate(cmp.SEEDS):
            row = ci.loc[(seed, "U minus B")]
            self.assertEqual(row.valid_draws, draws)
            np.testing.assert_allclose(
                [row.low, row.high],
                np.percentile(np.asarray(deltas)[:, j], [2.5, 97.5]),
            )
        summary = pd.DataFrame(spread).set_index("metric").loc["U minus B"]
        np.testing.assert_allclose(
            [summary.low, summary.high],
            np.percentile(np.mean(deltas, axis=1), [2.5, 97.5]),
        )
        expected = []
        for d in tables.values():
            expected.append(
                roc_auc_score(d.positive, d.U) - roc_auc_score(d.positive, d.B)
            )
        np.testing.assert_allclose(
            [summary.mean_auroc, summary.min_auroc, summary.max_auroc],
            [np.mean(expected), min(expected), max(expected)],
        )
        first = tables[cmp.SEED]
        averaged = np.mean([d.U for d in tables.values()], axis=0)
        self.assertNotAlmostEqual(
            roc_auc_score(first.positive, averaged),
            np.mean([roc_auc_score(d.positive, d.U) for d in tables.values()]),
        )

    def test_same_kl_and_invalid_repeats(self):
        tables = repeats()
        ci, _ = cmp.bootstrap(tables, draws=6, within="kl")
        d = tables[cmp.SEED]
        known = []
        for _, group in d.groupby("kl"):
            a = group.loc[group.positive, "T"].to_numpy()[:, None]
            b = group.loc[~group.positive, "T"].to_numpy()[None, :]
            known.extend(((a > b) + 0.5 * (a == b)).ravel())
        found = next(r for r in ci if r["metric"] == "T" and r["seed"] == cmp.SEED)
        self.assertAlmostEqual(found["auroc"], np.mean(known))
        empty = {k: frame[frame.positive] for k, frame in tables.items()}
        missing, _ = cmp.bootstrap(empty, draws=5)
        self.assertTrue(
            all(r["valid_draws"] == 0 and np.isnan(r["low"]) for r in missing)
        )
        tables[cmp.SEEDS[-1]] = d.iloc[::-1]
        with self.assertRaises(ValueError):
            cmp.bootstrap(tables, draws=2)

    def test_each_seed_uses_its_own_test_groups(self):
        tables = repeats()
        ci, _ = cmp.bootstrap(tables, draws=5, within="outer")
        for seed, d in tables.items():
            a, b = d[d.positive], d[~d.positive]
            matched = a.outer.to_numpy()[:, None] == b.outer.to_numpy()[None, :]
            delta = a.U.to_numpy()[:, None] - b.U.to_numpy()[None, :]
            estimate = ((delta > 0) + 0.5 * (delta == 0))[matched].mean()
            observed = next(r for r in ci if r["metric"] == "U" and r["seed"] == seed)
            self.assertAlmostEqual(observed["auroc"], estimate)

    def test_original_and_repeat_metrics(self):
        tables = repeats()
        scores, ci, spread, folds = cmp.evaluate(tables, draws=6)
        self.assertEqual(len(folds), len(cmp.MODELS) * 5 * len(cmp.SEEDS))
        self.assertEqual(len(ci), len(spread) * len(cmp.SEEDS))
        for group in ("KL 2", "KL 0-2", "Symptomatic KL 0-2", "Within KL"):
            self.assertTrue(ci.group.eq(group).any())
        self.assertEqual(scores[scores.group.eq("Exclude AP tag")].knees.iloc[0], 54)
        self.assertEqual(
            scores[scores.group.eq("Recorded 0-30 days")].knees.iloc[0], 31
        )
        report = cmp.report(scores, ci, spread, 6)
        for seed in cmp.SEEDS:
            self.assertIn(str(seed), report)
        self.assertNotIn("acquisition_date_mismatch", report)
        self.assertIn("U minus D", report)

    def test_files_recheck_sources_folds_and_seeds(self):
        d = example()
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(cmp.grouped, "load", return_value=d),
        ):
            root = Path(temporary)
            base = root / "private"
            for seed in cmp.SEEDS:
                folder = base / "dev03" / f"s{seed}"
                folder.mkdir(parents=True)
                for name, part in zip(
                    ("folds", "frozen", "tune"), artifacts(d, seed), strict=True
                ):
                    part.to_csv(folder / (name + ".csv"), index=False)
            paired = base / "baseline04/paired.csv"
            paired.parent.mkdir()
            d.to_csv(paired, index=False)
            original = base / "dev01/folds.csv"
            original.parent.mkdir()
            original.write_bytes(
                (base / "dev03" / f"s{cmp.SEED}" / "folds.csv").read_bytes()
            )
            meta = root / "outputs/dev01/run.json"
            meta.parent.mkdir(parents=True)
            meta.write_text(
                json.dumps(
                    {
                        "folds_sha256": hashlib.sha256(
                            original.read_bytes()
                        ).hexdigest(),
                        "paired_sha256": hashlib.sha256(
                            paired.read_bytes()
                        ).hexdigest(),
                    }
                )
            )
            recovered, _ = cmp.load(root)
            self.assertEqual(set(recovered), set(cmp.SEEDS))
            for seed in cmp.SEEDS:
                self.assertEqual(recovered[seed].id.nunique(), d.id.nunique())
            last = base / "dev03" / f"s{cmp.SEEDS[-1]}" / "folds.csv"
            last.write_bytes(original.read_bytes())
            with self.assertRaisesRegex(ValueError, "Partition seed mismatch"):
                cmp.load(root)
            changed = cmp.partitions(d, cmp.SEEDS[-1])
            changed.loc[0, "outer"] = changed.loc[0, "outer"] % 5 + 1
            changed.to_csv(last, index=False)
            with self.assertRaisesRegex(ValueError, "leakage"):
                cmp.load(root)
