"""Model and split checks on generated cases, without study files or downloads."""

import unittest

import numpy as np
import pandas as pd

try:
    import torch
    from sklearn.metrics import roc_auc_score

    from oai.development import features, fit, nested, predict, weighted_auc
    from oai.image_development import pilot_folds, train_head
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "torchvision", "scipy", "sklearn"}:
        raise
    raise unittest.SkipTest(
        "Use the development environment for training tests."
    ) from None


class Development(unittest.TestCase):
    def test_allowlist(self):
        d = pd.DataFrame(
            {
                "age": [55, 65],
                "sex": ["M", "F"],
                "bmi": [26.0, 28.0],
                "kl": [0, 4],
                "jsn_m": [2, 0],
                "jsn_l": [3, 1],
                "positive": [False, True],
                "id": ["a", "b"],
                "site": ["C", "A"],
                "size_MTA": [0, 3],
            }
        )
        self.assertEqual(list(features(d, "A")), ["age", "bmi", "sex_M"])
        x = features(d, "B")
        self.assertEqual(x.shape, (2, 16))
        self.assertTrue(x.iloc[:, 3:].sum(axis=1).eq(3).all())
        d["positive"] = ~d.positive
        d["size_MTA"] = 2
        pd.testing.assert_frame_equal(x, features(d, "B"))

    def test_imputation_and_ties(self):
        x = np.array([[51.0, 21.0], [53, np.nan], [67, 26], [70, 31]])
        y = np.array([0, 1, 0, 1])
        state = fit(x, y, 1.0)
        self.assertEqual(state["median"], [60.0, 26.0])
        self.assertTrue(np.isfinite(predict(state, np.array([[110.0, np.nan]]))).all())
        scores = np.array([0.4, 0.4, 0.5, 0.7])
        w = np.array([1, 1, 2, 1])
        self.assertAlmostEqual(
            weighted_auc(y, scores)(w), roc_auc_score(y, scores, sample_weight=w)
        )

    def test_outer_response_cannot_change_its_fit(self):
        d = pd.DataFrame(
            {
                "outer": np.repeat(np.arange(1, 6), 12),
                "age": np.arange(60) + 40,
                "bmi": np.tile([23.0, 26.0, 32.0], 20),
                "sex": np.tile(["M", "F", "F"], 20),
                "positive": np.tile([True, False], 30),
            }
        )
        for i in range(1, 6):
            d[f"inner{i}"] = np.where(d.outer == i, 0, (np.arange(len(d)) // 2) % 3 + 1)
        first = nested(d, "A")
        held = d.outer.eq(1)
        d.loc[held, "positive"] = ~d.loc[held, "positive"]
        second = nested(d, "A")
        self.assertEqual(first[-1]["1"], second[-1]["1"])
        np.testing.assert_array_equal(first[0][held], second[0][held])

    def test_pilot_groups_and_leakage(self):
        data = pd.DataFrame(
            {
                "outer": [1, 1, 2, 3, 3],
                "positive": [0, 1, 0, 0, 1],
                "id": list("abcde"),
                "image_uid": list("abcde"),
                "review_code": list("abcde"),
            }
        )
        self.assertEqual(pilot_folds(data).tolist(), [1, 1, 3, 3, 3])
        data.loc[4, "image_uid"] = "a"
        with self.assertRaises(ValueError):
            pilot_folds(data)

    def test_auxiliary_is_target_only(self):
        x = torch.arange(32, dtype=torch.float32).reshape(8, 4) / 32
        y = torch.tensor([0.0, 1.0] * 4)
        grade = torch.tensor([0, 2, 3, 1] * 2)
        a, _ = train_head(x, y, grade, False, 4)
        b, _ = train_head(x, y, 4 - grade, False, 4)
        c, _ = train_head(x, y, grade, True, 4)
        self.assertTrue(torch.equal(a(x)[0], b(x)[0]))
        self.assertFalse(torch.equal(a.shared[0].weight, c.shared[0].weight))
