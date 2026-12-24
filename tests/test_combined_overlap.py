"""Synthetic paired AUROCs, composition eligibility and site assignment checks."""

import unittest

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import roc_auc_score

    from oai import combined_overlap as module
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
    subjects = pd.DataFrame(
        {
            "id": ["test" + str(i // 2) for i in ix],
            "side": np.where(ix % 2, "R", "L"),
            "kl": ix % 5,
            "project": "22",
            "frequent": ix % 2,
            "site": np.array(list("ABCDE"))[(ix // 2) % 5],
            "outer": (ix // 2) % 5 + 1,
        }
    )
    subjects.loc[1, "project"] = "30"
    common = subjects[module.medial_joint.KEYS]
    a = common.assign(
        size=np.isin(code, [1, 3, 4, 5]),
        dominant=pd.array(np.isin(code, [1, 3]), dtype="boolean"),
    )
    b = common.assign(
        size=np.isin(code, [2, 3, 4, 6]),
        dominant=pd.array(np.isin(code, [2, 3]), dtype="boolean"),
    )
    a.loc[1, "dominant"] = pd.NA
    ref = module.medial_joint.union(a, b)
    ok = ref.dominant.notna()
    tables = {}
    rng = np.random.default_rng(872)
    for t in module.score.TARGETS:
        cols = {
            m: rng.integers(0, 6, ok.sum()) / 5 for m in module.score.MODELS["whole"]
        }
        d = subjects.loc[ok].assign(positive=ref.loc[ok, t].astype(bool), **cols)
        tables[t] = {"site": d.sample(frac=1, random_state=518)}
    return tables, a, b, ref


class IsolatedOutcomeTests(unittest.TestCase):
    def test_subsets_and_roc(self):
        example = synthetic()
        data = module.align(*example)
        frame = module.evaluate(data, draws=60)
        self.assertEqual(len(frame), 36)
        _, a, b, ref = example
        cross = module.labels.overlap("whole", a, b, ref)
        module.check_counts(frame, cross)
        cross.loc[cross.category.eq("Neither"), "knees"] += 1
        with self.assertRaises(ValueError):
            module.check_counts(frame, cross)
        for t, d in data.items():
            self.assertEqual(len(d), 119)
            for group, choose in zip(
                module.GROUPS,
                (~d.lateral_case, ~d.medial_case, d.medial_case.eq(d.lateral_case)),
                strict=True,
            ):
                stats = frame[frame.target.eq(t) & frame.category.eq(group)].set_index(
                    "metric"
                )
                self.assertEqual(
                    stats.loc["fusion", "negative"], 30 if t == "size" else 75
                )
                for m in module.IMAGES:
                    self.assertAlmostEqual(
                        stats.loc[m, "auroc"],
                        roc_auc_score(d.loc[choose, "positive"], d.loc[choose, m]),
                    )
                for k in module.COMPARATORS:
                    self.assertAlmostEqual(
                        stats.loc["fusion minus " + k, "auroc"],
                        stats.loc["fusion", "auroc"] - stats.loc[k, "auroc"],
                    )
        md = module.report(frame)
        self.assertEqual(md.count("| Lateral only |"), 2)
        self.assertIn("post hoc", md)

    def test_reference_and_site_alignment(self):
        for field, new in [
            ("positive", True),
            ("site", "E"),
            ("outer", 2),
            ("project", "65"),
            ("kl", 3),
            ("fusion", np.nan),
        ]:
            tables, a, b, ref = synthetic()
            tables["dominant"]["site"].loc[0, field] = new
            with self.assertRaises(ValueError):
                module.align(tables, a, b, ref)
        tables, a, b, ref = synthetic()
        tables["size"]["site"] = tables["size"]["site"].drop(0)
        with self.assertRaises(ValueError):
            module.align(tables, a, b, ref)

    def test_unknown_case_and_mismatch(self):
        tables, a, b, ref = synthetic()
        ref.loc[0, "size"] = True
        with self.assertRaises(ValueError):
            module.align(tables, a, b, ref)
        tables, a, b, ref = synthetic()
        a.loc[3, "dominant"] = pd.NA
        with self.assertRaises(ValueError):
            module.align(tables, a, b, ref)

    def test_reject_relabeling(self):
        data = module.align(*synthetic())
        data["size"].loc[0, "medial_case"] = True
        with self.assertRaises(ValueError):
            module.evaluate(data, draws=10)
