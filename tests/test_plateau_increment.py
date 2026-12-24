"""Synthetic tests for the clinical-plus-image medial tibial analysis."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import roc_auc_score

    from oai import plateau_increment as inc
    from oai.image_cohort import calibrate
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
        "Use the development interpreter for the combined model."
    ) from None


def fake():
    rng = np.random.default_rng(19)
    i = np.arange(180)
    j = i // 2
    d = pd.DataFrame(
        {
            "id": j.astype(str),
            "image_uid": "image_" + pd.Series(j).astype(str),
            "side": np.where(i % 2, "R", "L"),
            "outer": j % 5 + 1,
            "kl": j // 4 % 5,
            "project": np.where(j % 2, "22", "65"),
            "frequent": i % 3 != 0,
            "age": 45 + j % 30,
            "bmi": rng.normal(26, 4, len(i)),
            "sex": np.where(j % 3, "M", "F"),
            "jsn_m": rng.integers(0, 4, len(i)),
            "jsn_l": rng.integers(0, 4, len(i)),
            "size": i % 2 == 0,
            "dominant": (i % 2 == 0) & (j % 4 != 2),
        }
    )
    for fold in inc.OUTER:
        d[f"inner{fold}"] = np.where(d.outer == fold, 0, j % 3 + 1)
    return d


def fold_data(d, i, arm):
    rng = np.random.default_rng(19 + i + 20 * inc.ARMS.index(arm))
    training = d[d.outer != i]
    inner = (
        training[["id", "side", f"inner{i}"]]
        .rename(columns={f"inner{i}": "inner"})
        .reset_index(drop=True)
    )
    book = {"fold": i, "seed": inc.SEED + 100 * i, "epoch": 1, "cal": {}, "cut": {}}
    y = training[list(inc.TARGETS)].to_numpy(int)
    z = rng.normal(0, 1.2, y.shape) + 0.7 * y
    for k, t in enumerate(inc.TARGETS):
        inner[t] = z[:, k]
        book["cal"][t], book["cut"][t] = calibrate(y[:, k], z[:, k])
    book["losses"] = [float(np.mean(np.logaddexp(0.0, z) - y * z))]
    return inner, book


class Increment(unittest.TestCase):
    def test_inverts_standardized_logits_both_signs(self):
        x = np.linspace(-3, 4, 30)
        for sign in (-1.0, 1.0):
            state = {
                "center": [1.4],
                "scale": [2.5],
                "coef": [sign * 1.25],
                "intercept": -1.5,
                "median": [1.0],
            }
            p = inc.predict(state, x[:, None])
            np.testing.assert_allclose(inc.uncalibrate(p, state), x, atol=1e-12)
            for bad in [0.0, 1.0, np.nan]:
                with self.assertRaises(ValueError):
                    inc.uncalibrate(np.array([bad]), state)
            with self.assertRaises(ValueError):
                inc.uncalibrate(p, {**state, "coef": [0.0]})

    def test_test_labels_and_in_sample_scores_cannot_change_combined_fit(self):
        d = fake()
        a = inc.ARMS[0]
        tr, book = fold_data(d, 1, a)
        d[a] = np.linspace(0.1, 0.9, len(d))
        tag = d.outer == 1
        p, state = inc.combine(d, a, "size", 1, 10.0, tr, book)
        self.assertEqual(state["alpha"], 10.0)
        self.assertAlmostEqual(state["center"][2], tr["size"].mean())
        d.loc[tag, "size"] = ~d.loc[tag, "size"]
        d.loc[~tag, a] = np.nan
        reordered, check = inc.combine(d, a, "size", 1, 10.0, tr, book)
        np.testing.assert_array_equal(p, reordered)
        self.assertEqual(state, check)
        for corrupt in [
            tr.iloc[::-1],
            tr.iloc[:-1],
            tr.assign(inner=0),
            tr.assign(size=np.nan),
        ]:
            with self.assertRaises(ValueError):
                inc.combine(d, a, "size", 1, 10.0, corrupt, book)

    def test_original_clinical_replay_and_changed_probability(self):
        d = fake()
        d["positive"] = d["size"]
        d["clinical"], _, _, states = inc.nested(d, "B")
        self.assertEqual(
            inc.control(d), {i: states[str(i)]["alpha"] for i in inc.OUTER}
        )
        d.loc[0, "clinical"] += 0.01
        with self.assertRaises(ValueError):
            inc.control(d)

    def test_complete_run_with_fake_scores(self):
        d = fake()
        tables = {t: d.assign(positive=d[t]) for t in inc.TARGETS}
        for t, frame in tables.items():
            frame["clinical"] = inc.nested(frame, "B")[0]
        folds = d[[*inc.audit.KEY, "image_uid", *inc.audit.PARTITION, "kl"]].assign(
            scored=True
        )
        raw_folds = folds.to_csv(index=False).encode()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            private = root / inc.PRIVATE
            public = root / inc.PUBLIC
            private.mkdir(parents=True, mode=0o700)
            public.mkdir(parents=True, mode=0o700)
            (private / "folds.csv").write_bytes(raw_folds)
            for arm in inc.ARMS:
                area, depth = arm.split("_")
                for i in inc.OUTER:
                    inner, book = fold_data(d, i, arm)
                    raw = inner.to_csv(index=False).encode()
                    book["inner_digest"] = inc.digest(raw)
                    book["provenance"] = {
                        "arm": arm,
                        "crop": area,
                        "depth": depth,
                        "folds": inc.digest(raw_folds),
                        "source": "test",
                    }
                    (private / f"{arm}_{i}.json").write_text(json.dumps(book))
                    (private / f"{arm}_{i}_inner.csv").write_bytes(raw)
                    selected = d.outer == i
                    for t, frame in tables.items():
                        raw_logits = np.linspace(-1, 1, selected.sum())
                        frame.loc[selected, arm] = inc.predict(
                            book["cal"][t], raw_logits[:, None]
                        )
            prior = []
            for t, frame in tables.items():
                for label, group in [*inc.study.strata(frame), (inc.WITHIN, frame)]:
                    if label in inc.GROUPS and len(group):
                        prior.extend(
                            {"target": t, "group": label, **row}
                            for row in inc.study.boot(
                                group, within=label == inc.WITHIN, draws=7
                            )
                        )
            pd.DataFrame(prior).to_csv(public / "contrasts.csv", index=False)
            meta = {
                "inputs_sha256": {"reconstructed_reference": "test"},
                "draws": 7,
                "split_seed": inc.SEED,
            }
            (public / "evaluation.json").write_text(json.dumps(meta))

            def fake_load(root):
                return tables, None, meta["inputs_sha256"].copy(), 0

            with (
                patch.object(inc.study, "load", side_effect=fake_load),
                patch.object(inc, "DRAWS", 7),
            ):
                inc.run(root)
                inc.run(root)
                scores = pd.read_csv(private / "increment/size.csv")
                summary = pd.read_csv(public / "increment.csv")
                self.assertNotIn("id", summary)
                self.assertTrue(set(inc.GROUPS) <= set(summary.group))
                block = summary[
                    (summary.target == "size") & (summary.group == "All")
                ].set_index("metric")
                for arm in inc.ARMS:
                    change = roc_auc_score(
                        scores.positive, scores["clinical_" + arm]
                    ) - roc_auc_score(scores.positive, scores.clinical)
                    self.assertAlmostEqual(
                        change,
                        block.at["clinical + " + arm + " minus clinical", "auroc"],
                    )
                corrupt = private / (inc.ARMS[0] + "_1_inner.csv")
                corrupt.write_bytes(corrupt.read_bytes() + b"\n")
                with self.assertRaises(ValueError):
                    inc.run(root)
