"""Generated regional grades and predictions for matched-target comparisons."""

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

    from oai import compare_components as cmp
except ModuleNotFoundError as exc:
    if exc.name not in {"scipy", "sklearn", "torch", "torchvision", "threadpoolctl"}:
        raise
    raise unittest.SkipTest(
        "Use the development environment for comparison tests."
    ) from None


def source():
    i = np.arange(120)
    d = pd.DataFrame(
        {
            "id": (i // 2).astype(str),
            "side": np.where(i % 2, "L", "R"),
            "mri_record": i.astype(str),
            "kl": i % 5,
            "positive": i % 2 == 0,
            "site": np.array(list("ABCDE"))[(i // 2) % 5],
        }
    )
    for key in set(cmp.grouped.FILM) - {"id"}:
        d[key] = key + "-" + d.id
    d[cmp.sizes] = "0"
    d.loc[d.positive, cmp.sizes[0]] = "2"
    paired = d[[*cmp.KEYS, "mri_record"]].copy()
    paired["project"] = np.where(i < 8, "30", np.where(i >= 40, "65", "22"))
    paired["frequent"] = i % 3 != 2
    paired[cmp.parts] = np.nan
    paired.loc[(i >= 8) & d.positive, cmp.parts[0]] = np.where(
        i[(i >= 8) & d.positive] % 6 == 0, 2, 3
    )
    paired["dominant"] = paired[cmp.parts[0]].eq(3).astype("boolean")
    paired.loc[(i < 8) & d.positive, "dominant"] = pd.NA
    return d, paired


def fake_predictions(ref, folds, seed, target):
    mask = ref.dominant.notna()
    scores = ref.loc[mask, [*cmp.KEYS, "kl", "positive"]].copy()
    scores["outer"] = folds.outer[mask]
    if target == "dominant":
        scores["positive"] = ref.dominant[mask].astype(bool)
    rng = np.random.default_rng(seed + int(target == "dominant"))
    for m in cmp.MODELS:
        scores[m] = rng.integers(1, 19, size=len(scores)) / 20
        scores["call_" + m] = scores[m] >= 0.25
    return scores.reset_index(drop=True)


def scores_only():
    d, paired = source()
    ref = cmp.references(d, paired)
    tables = {}
    for seed in cmp.SEEDS:
        folds = cmp.partitions(d, seed)
        for t in cmp.TARGETS:
            scores = fake_predictions(ref, folds, seed, t)
            tables[seed, t] = scores
    return tables


class Components(unittest.TestCase):
    def test_same_region_and_unknowns(self):
        d, paired = source()
        # A high fraction in a different, small region cannot qualify a large lesion.
        d.loc[12, cmp.sizes[1]] = "1"
        paired.loc[12, cmp.parts[1]] = 3.0
        # An unknown among multiple regions leaves a known positive intact.
        d.loc[8, cmp.sizes[3]] = "3"
        # A missing grade at a large site with no known positive leaves status unknown.
        d.loc[18, cmp.sizes[3]] = "2"
        paired.loc[18, "dominant"] = pd.NA
        ref = cmp.references(d, paired)
        self.assertFalse(ref.dominant.iloc[12])
        self.assertTrue(ref.dominant.iloc[8])
        self.assertTrue(pd.isna(ref.dominant.iloc[18]))
        self.assertFalse(ref.dominant.iloc[1])
        info = cmp.coverage(ref).set_index("group")
        self.assertEqual(info.loc["All", "dominant_unknown"], 5)
        self.assertEqual(info.loc["Project 30", "matched_size_positive"], 0)
        self.assertEqual(info.loc["Project 30", "matched_knees"], 4)
        self.assertEqual(info.loc[cmp.PROJECTS, "matched_knees"], 111)

    def test_invalid_reference_or_export(self):
        d, paired = source()
        for row, col, value in [
            (2, cmp.parts[0], 0),
            (8, cmp.parts[0], 4),
            (4, "dominant", False),
            (8, "dominant", False),
            (2, "mri_record", "999"),
        ]:
            changed = paired.copy()
            changed.loc[row, col] = value
            with self.subTest(row=row, col=col), self.assertRaises(ValueError):
                cmp.references(d, changed)
        ref = cmp.references(d, paired)
        folds = cmp.partitions(d, cmp.SEED)
        scores = fake_predictions(ref, folds, cmp.SEED, "size")
        for field, value in [
            ("side", "R"),
            ("positive", True),
            ("kl", 4),
            ("outer", 0),
            ("B", np.nan),
        ]:
            changed = scores.copy()
            changed.loc[0, field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                cmp.align(ref, folds, changed, "size")
        with self.assertRaises(ValueError):
            cmp.align(ref, folds, scores, "dominant")

    def test_paired_draws_across_targets_and_splits(self):
        tables = scores_only()
        rng = np.random.default_rng(cmp.SEED)
        first = tables[cmp.SEED, "size"]
        ids, person = np.unique(first.id, return_inverse=True)
        draws = 10
        simulated = []
        for _ in range(draws):
            ix = np.concatenate(
                [
                    np.flatnonzero(person == j)
                    for j in rng.integers(len(ids), size=len(ids))
                ]
            )
            changes = []
            for seed in cmp.SEEDS:
                size = tables[seed, "size"].iloc[ix]
                strict = tables[seed, "dominant"].iloc[ix]
                changes.append(
                    [
                        roc_auc_score(strict.positive, strict.U)
                        - roc_auc_score(size.positive, size.U),
                        roc_auc_score(strict.positive, strict.U)
                        - roc_auc_score(strict.positive, strict.B),
                    ]
                )
            simulated.append(np.mean(changes, axis=0))
        rows = pd.DataFrame(cmp.bootstrap(tables, draws)).set_index(
            ["seed", "target", "metric"]
        )
        for i, (target, metric) in enumerate(
            [(cmp.DIFFERENCE, "U"), ("dominant", cmp.ADDED)]
        ):
            got = rows.loc[("mean", target, metric)]
            self.assertEqual(got.valid_draws, draws)
            np.testing.assert_allclose(
                [got.low, got.high],
                np.percentile(np.asarray(simulated)[:, i], [2.5, 97.5]),
            )
        for key in (cmp.SEED, "mean"):
            self.assertAlmostEqual(
                rows.loc[(key, cmp.DIFFERENCE, "B"), "auroc"],
                rows.loc[(key, "dominant", "B"), "auroc"]
                - rows.loc[(key, "size", "B"), "auroc"],
            )

    def test_within_grade_and_missing_class(self):
        tables = scores_only()
        strict = tables[cmp.SEED, "dominant"]
        a, b = strict[strict.positive], strict[~strict.positive]
        same = a.kl.to_numpy()[:, None] == b.kl.to_numpy()[None, :]
        delta = a["T"].to_numpy()[:, None] - b["T"].to_numpy()[None, :]
        expected = ((delta > 0) + 0.5 * (delta == 0))[same].mean()
        rows = pd.DataFrame(cmp.bootstrap(tables, 8, within=True)).set_index(
            ["seed", "target", "metric"]
        )
        self.assertAlmostEqual(rows.loc[(cmp.SEED, "dominant", "T"), "auroc"], expected)
        for seed in cmp.SEEDS:
            tables[seed, "dominant"]["positive"] = False
        rows = pd.DataFrame(cmp.bootstrap(tables, 8)).set_index(
            ["seed", "target", "metric"]
        )
        self.assertEqual(rows.loc[("mean", cmp.DIFFERENCE, "T"), "valid_draws"], 0)
        self.assertEqual(rows.loc[("mean", "size", "T"), "valid_draws"], 8)

    def test_replay_synthetic_files(self):
        d, paired = source()
        ref = cmp.references(d, paired)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(cmp.grouped, "load", return_value=d),
            patch.object(cmp, "KNOWN", 116),
        ):
            root = Path(tmp)
            hashes = {}

            def save(name, frame):
                path = root / "private" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                frame.to_csv(path, index=False)
                hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()

            save("baseline04/paired.csv", paired)
            for seed in cmp.SEEDS:
                folds = cmp.partitions(d, seed)
                save(f"dev03/s{seed}/folds.csv", folds)
                save(f"dev04/s{seed}/folds.csv", folds[ref.dominant.notna()])
                for target in cmp.TARGETS:
                    preds = fake_predictions(ref, folds, seed, target)
                    save(f"dev04/s{seed}/{target}.csv", preds.iloc[::-1])
            meta = root / "outputs/dev03/evaluation.json"
            meta.parent.mkdir(parents=True)
            meta.write_text(json.dumps({"inputs_sha256": hashes}))
            tables, info, _ = cmp.load(root)
            scores, ci, outer = cmp.evaluate(tables, draws=5)
            self.assertEqual(len(outer), 3 * 2 * 5 * 3)
            self.assertEqual(scores[scores.group.eq(cmp.PROJECTS)].knees.iloc[0], 112)
            self.assertEqual(scores[scores.group.eq("All")].knees.iloc[0], 116)
            text = cmp.report(info, ci, 5)
            for marker in [
                "Within KL",
                "KL 2",
                "Symptomatic KL 0-2",
                "Projects 22 and 65",
            ]:
                self.assertIn(marker, text)
            save(f"dev03/s{seed}/folds.csv", cmp.partitions(d, cmp.SEED))
            with self.assertRaisesRegex(ValueError, "partition changed"):
                cmp.load(root)
