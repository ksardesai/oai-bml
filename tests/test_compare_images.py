"""Synthetic verification of aggregate paired image comparisons. No study files."""

import unittest

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import roc_auc_score

    from oai import compare_images as cmp
except ModuleNotFoundError as exc:
    if exc.name not in {"scipy", "sklearn", "threadpoolctl"}:
        raise
    raise unittest.SkipTest(
        "Use the development environment for comparison tests."
    ) from None


def example():
    i = np.arange(60)
    d = pd.DataFrame(
        {
            "id": (i // 2).astype(str),
            "side": np.where(i % 2, "L", "R"),
            "positive": (i % 3) == 0,
            "outer": i // 12 + 1,
            "kl": (i // 2) % 5,
            "frequent": (i % 7) < 4,
            "view": np.where(i < 2, "AP", "PA"),
            "flags": np.where(
                i > 57, "x|acquisition_date_mismatch|y", "acquisition_date_missing"
            ),
            "days_to_mri_proxy": i - 4,
            "person_fnih": (i % 4) > 1,
            "age": 50 + i % 25,
            "bmi": 20 + i % 7,
            "sex": np.where(i % 2, "F", "M"),
            "jsn_m": i % 4,
            "jsn_l": i % 4,
        }
    )
    ab = d[["id", "side", "outer", "positive"]].copy()
    img = ab.copy()
    img["positive"] = img.positive.astype(int)
    img["kl"] = d.kl
    for k, m in enumerate(cmp.MODELS):
        p = (1 + ((k + 2) * i) % 13) / 14
        if m in ("A", "B"):
            ab[m] = p
            ab["call_" + m] = p >= 0.2
        else:
            img[m.lower()] = p
            img[m.lower() + "_threshold"] = d.outer / 10
    return d, ab, img


class CompareImages(unittest.TestCase):
    def test_alignment_order_and_rejections(self):
        d, ab, img = example()
        observed = cmp.align(d, ab.iloc[::-1], img.iloc[::-1])
        np.testing.assert_array_equal(observed.call_C, img.c >= img.c_threshold)
        np.testing.assert_array_equal(observed.B, ab.B)
        for col, value in [
            ("side", "R"),
            ("positive", 1),
            ("kl", 4),
            ("outer", 4),
            ("d", np.nan),
            ("c", 1.01),
            ("d_joint_threshold", -1),
            ("c_joint_threshold", 0.31),
        ]:
            x = img.copy()
            x.loc[1, col] = value
            with self.subTest(col=col), self.assertRaises(ValueError):
                cmp.align(d, ab, x)
        with self.assertRaises(ValueError):
            cmp.align(d, ab.iloc[:-1], img)
        with self.assertRaises(ValueError):
            cmp.align(d, ab, pd.concat([img, img.iloc[[0]]]))

    def test_original_coefficients_and_cutoffs(self):
        d = cmp.align(*example())
        states = {}
        for m in ("A", "B"):
            cols = list(cmp.features(d, m))
            saved = {
                "columns": cols,
                "median": [0] * len(cols),
                "coef": [0] * len(cols),
                "center": [0] * len(cols),
                "scale": [1] * len(cols),
                "intercept": 0,
                "threshold": 0.5,
            }
            states[m] = {str(i): saved for i in cmp.OUTER}
            d[m] = 0.5
            d["call_" + m] = True
        cmp.check_tabular(d, states)
        d.loc[2, "call_A"] = False
        with self.assertRaises(ValueError):
            cmp.check_tabular(d, states)

    def test_joint_calibration_and_separation(self):
        y = np.array([0, 1, 0, 0, 1, 1, 1, 0])
        p = np.repeat([0.25, 0.75], 4)
        np.testing.assert_allclose(cmp.calibration(y, p), [0, 1], atol=1e-8)
        for scores in [p * 0 + 0.1, y * 0.8 + 0.1, y, p * 0]:
            self.assertTrue(np.isnan(cmp.calibration(y, scores)).all())
        self.assertTrue(np.isnan(cmp.calibration(y * 0, p)).all())

    def test_paired_bootstrap_replicates_explicit_person_sampling(self):
        d = cmp.align(*example())
        rng = np.random.default_rng(cmp.SEED)
        ids, person = np.unique(d.id, return_inverse=True)
        draws = 15
        contrasts = []
        for _ in range(draws):
            ix = np.concatenate(
                [
                    np.flatnonzero(person == j)
                    for j in rng.integers(len(ids), size=len(ids))
                ]
            )
            sample = d.iloc[ix]
            contrasts.append(
                roc_auc_score(sample.positive, sample.D)
                - roc_auc_score(sample.positive, sample.B)
            )
        ci = pd.DataFrame(cmp.bootstrap(d, draws)).set_index("metric")
        got = ci.loc["D minus B"]
        self.assertEqual(got.valid_draws, draws)
        np.testing.assert_allclose(
            [got.low, got.high], np.percentile(contrasts, [2.5, 97.5])
        )
        same = d.assign(D=d.B)
        tied = pd.DataFrame(cmp.bootstrap(same, draws)).set_index("metric")
        self.assertTrue(tied.loc["D minus B", ["auroc", "low", "high"]].eq(0).all())

    def test_within_grade_reweights_ties_and_absent_grades(self):
        kl = np.array([0, 0, 1, 1, 1, 2])
        y = np.array([0, 1, 0, 0, 1, 0])
        p = np.array([0.3, 0.6, 0.6, 0.8, 0.6, 0.4])
        auc = cmp.matched_auc(y, p, kl)
        self.assertEqual(auc(np.ones(len(y))), 0.5)
        self.assertEqual(auc(np.array([1, 0, 2, 2, 1, 1])), 0.25)
        self.assertTrue(np.isnan(auc(np.array([1, 0, 2, 2, 0, 1]))))

    def test_missing_class_and_aggregate_report(self):
        d = cmp.align(*example())
        invalid = cmp.bootstrap(d[~d.positive], draws=5)
        self.assertTrue(
            all(not r["valid_draws"] and np.isnan(r["low"]) for r in invalid)
        )
        scores, ci, folds = cmp.evaluate(d, draws=5)
        self.assertEqual(len(folds), 5 * len(cmp.MODELS))
        self.assertEqual(scores[scores.group.eq("Exclude AP tag")].knees.iloc[0], 58)
        self.assertEqual(
            scores[scores.group.eq("Recorded 0-30 days")].knees.iloc[0], 31
        )
        self.assertEqual(
            scores[scores.group.eq("Exclude acquisition date conflict")].knees.iloc[0],
            58,
        )
        report = cmp.report(scores, ci, 5)
        self.assertIn("Within KL", report)
        self.assertIn("KL 2", report)
        self.assertIn("D_joint minus B", report)
        self.assertNotIn("acquisition_date_mismatch", report)
