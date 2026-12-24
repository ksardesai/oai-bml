"""Additional size-score evaluation must keep the original fold and MRI mask."""

import unittest

import numpy as np
import pandas as pd

try:
    from oai import combined_size as cs
except ModuleNotFoundError as e:
    if e.name not in {
        "torch",
        "torchvision",
        "scipy",
        "sklearn",
        "threadpoolctl",
        "pyreadstat",
    }:
        raise
    raise unittest.SkipTest("Requires training environment.") from None


class SizeOnly(unittest.TestCase):
    def setUp(self):
        self.base = pd.DataFrame(
            {
                "id": list("aabbc"),
                "side": list("LRLRL"),
                "image_uid": list("11223"),
                "site": list("AABBC"),
                "kl": [0, 1, 2, 3, 4],
                "frequent": [0, 0, 1, 1, 1],
            }
        )
        self.ref = self.base[["id", "side", "kl"]].assign(
            project=["30", "30", "22", "65", "65"],
            size=[False, True, False, True, True],
            dominant=pd.Series([0, pd.NA, 0, 1, 1], dtype="Int64"),
        )
        self.study = self.base.assign(
            outer=[1, 1, 2, 2, 3], scored=self.ref.dominant.notna()
        )
        for i in range(1, 6):
            self.study[f"inner{i}"] = self.study.outer.ne(i).astype(int)
        self.folds = self.study[cs.ff.basefit.FOLDS].copy()
        d = self.study.assign(project=self.ref.project, positive=self.ref["size"])
        self.paired = d.loc[d.scored, cs.KEYS].reset_index(drop=True)
        for m in cs.stats.MODELS["lateral"]:
            self.paired[m] = [0.7, 0.8, 0.5, 0.4]

    def make(self):
        return cs.population(
            self.base, self.ref, self.folds, self.study, self.paired, "lateral"
        )

    def test_add_only_unknowns(self):
        d, keep = self.make()
        self.assertEqual(d.positive.sum(), 3)
        self.assertTrue(d.fusion.isna().equals(~keep))
        ix = np.array([0, 1])
        cs.check_and_extend(d, keep, ix, "fusion", np.array([0.7, 0.42]))
        self.assertEqual(d.fusion.tolist(), [0.7, 0.42, 0.8, 0.5, 0.4])
        with self.assertRaises(ValueError):
            cs.check_and_extend(d, keep, ix, "fusion", np.array([0.7, 0.42]))

    def test_must_preserve_all_original_scores(self):
        d, keep = self.make()
        for preds in [[0.3, 0.2], [0.7, 1.1], [0.7, np.nan]]:
            with self.assertRaises(ValueError):
                cs.check_and_extend(
                    d, keep, np.array([0, 1]), "fusion", np.array(preds)
                )
        self.assertTrue(d.fusion.isna().equals(~keep))

    def test_cannot_rewrite_size_or_change_partitions(self):
        self.ref.loc[1, "size"] = False
        with self.assertRaises(ValueError):
            self.make()
        self.ref.loc[1, "size"] = True
        self.folds.loc[1, "outer"] = 5
        with self.assertRaises(ValueError):
            self.make()

    def test_crossed_sides_or_displaced_known_labels_rejected(self):
        self.paired.loc[0, "side"] = "R"
        with self.assertRaises(ValueError):
            self.make()
        self.paired.loc[0, "side"] = "L"
        self.study["scored"] = True
        with self.assertRaises(ValueError):
            self.make()
