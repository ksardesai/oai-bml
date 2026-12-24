"""Synthetic checks for the expanded benchmark and identical-input image stacks."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    import torch
    from torchvision.models import convnext_tiny

    from oai import expanded_fit as fit
    from oai import feature_groups
    from oai.development import nested
    from oai.expanded_data import EXTRA
except ModuleNotFoundError as error:
    if error.name not in {
        "torch",
        "torchvision",
        "threadpoolctl",
        "scipy",
        "sklearn",
        "pyreadstat",
    }:
        raise
    raise unittest.SkipTest("Use the development environment") from None


def cohort():
    rng = np.random.default_rng(571)
    i = np.arange(120)
    people = i // 2
    data = pd.DataFrame(
        {
            "id": people.astype(str),
            "site": np.array(list("ABCDE"))[people % 5],
            "side": np.where(i % 2 == 1, "R", "L"),
            "image_uid": people.astype(str),
            "kl": rng.integers(0, 5, len(i)),
            "jsn_m": rng.integers(0, 4, len(i)),
            "jsn_l": rng.integers(0, 4, len(i)),
            "sex": np.where(people % 2, "M", "F"),
            "bmi": rng.uniform(17, 38, len(i)),
            "age": rng.integers(46, 77, len(i)),
            "positive": (i % 7 < 3),
            "outer": people % 5 + 1,
        }
    )
    for fold in fit.OUTER:
        data[f"inner{fold}"] = np.where(data.outer == fold, 0, people % 3 + 1)
    for k, v in EXTRA.items():
        data[k] = rng.integers(v, size=len(i))
    return data


class Extended(unittest.TestCase):
    def setUp(self):
        self.d = cohort()
        torch.set_num_threads(1)

    def test_features(self):
        design = fit.designs(self.d, EXTRA)
        self.assertEqual(design["E"].shape[1] - design["B"].shape[1], 40)
        self.assertTrue(
            design["E"].drop(columns=design["B"].columns).sum(axis=1).eq(12).all()
        )
        changed = self.d.copy()
        changed["id"] = "bad"
        changed["positive"] = ~changed.positive
        changed["site"] = "Q"
        self.assertTrue(fit.designs(changed, EXTRA)["E"].equals(design["E"]))
        for invalid in (np.nan, 2, -1, 0.5):
            bad = self.d.copy()
            bad["xrcytm"] = invalid
            with self.assertRaises(ValueError):
                fit.designs(bad, EXTRA)

    def test_feature_families(self):
        for key in feature_groups.PARTS:
            frame = feature_groups.additions(self.d, key)
            for code, prefix in feature_groups.FAMILIES.items():
                self.assertEqual(any(k.startswith(prefix) for k in frame), code in key)

    def test_baseline_and_no_center_leakage(self):
        ref, call, _, _ = nested(self.d, "B")
        initial, saved = fit.baseline(self.d, EXTRA)
        np.testing.assert_allclose(initial.B, ref)
        np.testing.assert_array_equal(initial.call_B, call)
        changed = self.d.copy()
        hold = changed.site == "A"
        changed.loc[hold, "positive"] = ~changed.loc[hold, "positive"]
        rerun, book = fit.baseline(changed, EXTRA)
        self.assertEqual(saved["1"], book["1"])
        np.testing.assert_array_equal(
            initial.loc[hold, ["B", "E"]], rerun.loc[hold, ["B", "E"]]
        )

    def test_training_and_replay(self):
        torch.manual_seed(42)
        tail = fit.tune_cache.Tail(convnext_tiny(weights=None))
        original = tail.proj.weight.detach().clone()
        x = torch.randn(len(self.d), 3, fit.tune_cache.WIDTH)
        with torch.no_grad():
            ref = tail(x.flatten(0, 1)).reshape(len(self.d), 3, -1)
        train = self.d.outer.ne(1).to_numpy()
        with patch.multiple(fit.tm, WARM=1, FIXED=1, STEPS=2):
            book, data, inner, model = fit.training(
                tail, ref[train], x[train], self.d[train], 1, EXTRA, "cpu"
            )
        self.assertTrue(torch.equal(original, tail.proj.weight))
        fit.audit_inner(book, inner, self.d[train], 1, EXTRA)
        test = self.d.loc[~train].copy()
        raw, out = fit.score(tail, data, book, x[~train, 0], test, EXTRA)
        np.testing.assert_array_equal(raw, fit.tm.score(model, x[~train, 0]))
        test["positive"] = ~test.positive
        test["xrostm"] = (test.xrostm + 1) % 4
        _, other = fit.score(tail, data, book, x[~train, 0], test, EXTRA)
        np.testing.assert_array_equal(out[["T", "U"]], other[["T", "U"]])
        self.assertFalse(np.array_equal(out.V, other.V))
