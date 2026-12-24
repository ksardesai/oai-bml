"""Synthetic alignment, control selection and case-count checks."""

import unittest

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import roc_auc_score

    from oai import fusion_overlap as module
except ModuleNotFoundError as exc:
    if exc.name not in {
        "torch",
        "torchvision",
        "pydicom",
        "PIL",
        "pyreadstat",
        "scipy",
        "sklearn",
        "threadpoolctl",
    }:
        raise
    raise unittest.SkipTest("Use the training environment.") from None


def synthetic():
    ix = np.arange(120)
    code = ix % 8
    labels = {
        "mt": {"size": np.isin(code, [1, 3, 4, 5]), "dominant": np.isin(code, [1, 3])},
        "mf": {"size": np.isin(code, [2, 3, 4, 6]), "dominant": np.isin(code, [2, 3])},
    }
    keys = pd.DataFrame(
        {
            "id": ["case" + str(i // 2) for i in ix],
            "side": np.where(ix % 2, "R", "L"),
            "kl": ix % 5,
            "project": "22",
            "frequent": ix % 2,
            "site": np.array(list("ABCDE"))[(ix // 2) % 5],
            "outer": (ix // 2) % 5 + 1,
        }
    )
    ref = keys[module.medial_joint.KEYS].copy()
    tables = {r: {} for r in module.REGIONS}
    rng = np.random.default_rng(517)
    for t in module.score.TARGETS:
        ref[t] = labels["mt"][t] | labels["mf"][t]
        for r in module.REGIONS:
            columns = {m: rng.integers(0, 6, len(ix)) / 5 for m in module.score.SINGLE}
            frame = keys.assign(positive=labels[r][t], **columns)
            tables[r][t] = {"site": frame.sample(frac=1, random_state=35)}
    ref["dominant"] = ref.dominant.astype("boolean")
    ref.loc[1, "dominant"] = pd.NA
    return tables, ref


class OverlapTests(unittest.TestCase):
    def test_comparable_cases(self):
        tables, ref = synthetic()
        data = module.align(tables, ref)
        results = module.evaluate(data, draws=40)
        self.assertEqual(len(results), 24)
        for r in module.REGIONS:
            opposite = "mt" if r == "mf" else "mf"
            for t in module.score.TARGETS:
                d = data[r][t]
                self.assertEqual(len(d), 119)
                self.assertTrue(
                    d[module.score.KEYS].equals(
                        ref[ref.dominant.notna()][module.score.KEYS].reset_index(
                            drop=True
                        )
                    )
                )
                out = results[results.target.eq(t) & results.region.eq(r)]
                for group in module.CASES:
                    rows = out[out.group.eq(group)].set_index("metric")
                    opp = data[opposite][t].positive
                    mask = ~opp if group == "other_negative" else d.positive.eq(opp)
                    self.assertEqual(
                        rows.loc["single", "negative"], 30 if t == "size" else 75
                    )
                    for m in ["fusion", "single"]:
                        self.assertAlmostEqual(
                            rows.loc[m, "auroc"],
                            roc_auc_score(d.loc[mask, "positive"], d.loc[mask, m]),
                        )
                    self.assertAlmostEqual(
                        rows.loc["fusion minus single", "auroc"],
                        rows.loc["fusion", "auroc"] - rows.loc["single", "auroc"],
                    )

    def test_mismatch_detected(self):
        for field, value in [
            ("site", "E"),
            ("outer", 2),
            ("project", "65"),
            ("kl", 4),
            ("positive", True),
        ]:
            tables, ref = synthetic()
            tables["mt"]["dominant"]["site"].loc[0, field] = value
            with self.assertRaises(ValueError):
                module.align(tables, ref)
        tables, ref = synthetic()
        tables["mt"]["size"]["site"] = tables["mt"]["size"]["site"].drop(0)
        with self.assertRaises(ValueError):
            module.align(tables, ref)

    def test_duplicate_and_union(self):
        tables, ref = synthetic()
        d = tables["mt"]["size"]["site"]
        tables["mt"]["size"]["site"] = pd.concat([d, d.iloc[:1]])
        with self.assertRaises(ValueError):
            module.align(tables, ref)
        tables, ref = synthetic()
        ref.loc[0, "size"] = True
        with self.assertRaises(ValueError):
            module.align(tables, ref)
