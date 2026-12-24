"""Offline checks on optimizer isolation, train-only stacking and checkpoint replay."""

import io
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    import torch
    from torchvision.models import convnext_tiny

    from oai import tune_model as m
except ModuleNotFoundError as error:
    if error.name not in {"torch", "torchvision", "scipy", "sklearn", "threadpoolctl"}:
        raise
    raise unittest.SkipTest("Requires the separate development environment") from None


class TunedTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(512)
        self.group = np.repeat([1, 2, 3], 16)
        self.y = np.arange(48) % 2
        self.rng = np.random.default_rng(20261221)

    def test_fold_has_no_path_to_its_own_image_logits(self):
        # A changed outcome in j also changes fits on j but cannot change the score of j.
        x = self.rng.normal(size=(48, 7))
        scores = self.rng.normal(size=(3, m.STEPS, 48))
        pairs = self.rng.normal(size=(m.STEPS, 48))
        for j in (1, 2, 3):
            scores[j - 1][:, self.group == j] = np.nan
        held = self.group == 1
        with patch.object(m, "ALPHAS", (0.1,)):
            a = m.select(scores, pairs, self.group, x, self.y)
            scores[0] += 100
            pairs[:, ~held] += 100
            b = m.select(
                scores, pairs, self.group, x, np.where(held, 1 - self.y, self.y)
            )
        np.testing.assert_array_equal(a[0][held], b[0][held])
        np.testing.assert_array_equal(a[1][held], b[1][held])
        scores[1, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            m.select(scores, pairs, self.group, x, self.y)

    def test_updates_and_replay(self):
        model = convnext_tiny(weights=None).requires_grad_(False)
        tail = m.tune_cache.Tail(model)
        del model
        x = torch.randn(48, 3, m.tune_cache.WIDTH)
        with torch.no_grad():
            ref = tail(x.flatten(0, 1)).reshape(48, 3, 768)
        data = pd.DataFrame(
            {
                "outer": 2,
                "inner1": self.group,
                "id": np.arange(48) // 2,
                "side": np.where(self.y, "L", "R"),
                "image_uid": np.arange(48) // 2,
                "age": self.rng.normal(60, 5, 48),
                "bmi": self.rng.normal(26, 3, 48),
                "sex": np.where(np.arange(48) % 4 < 2, "F", "M"),
                "kl": np.arange(48) % 5,
                "jsn_m": np.arange(48) % 4,
                "jsn_l": np.arange(48) % 3,
                "positive": self.y,
            }
        )
        test = data[:6].copy()
        test["outer"] = 1
        z = torch.randn(6, m.tune_cache.WIDTH)
        before = {k: v.clone() for k, v in tail.state_dict().items()}
        with patch.multiple(m, WARM=1, STEPS=2, FIXED=1):
            book, buf, inner, tuned = m.train(tail, ref, x, data, 1, "cpu")
        self.assertEqual(len(inner), len(data))
        self.assertGreater(book["max_projection_change"], 0)
        for key, v in tail.state_dict().items():
            self.assertTrue(torch.equal(before[key], v))
            self.assertFalse(torch.equal(v, tuned[0].state_dict()[key]))
        self.assertTrue(
            torch.load(io.BytesIO(buf), map_location="cpu", weights_only=True)
        )
        raw, out = m.fold_results(tail, buf, book, z, test)
        np.testing.assert_array_equal(raw, m.score(tuned, z))
        test["positive"] = 1 - test.positive
        test["kl"] = 4 - test.kl
        changed, other = m.fold_results(tail, buf, book, z, test)
        np.testing.assert_array_equal(raw, changed)
        np.testing.assert_array_equal(out["T"], other["T"])
        self.assertTrue(out["U"].between(0, 1).all())

    def test_disjoint(self):
        idx = np.arange(48)
        shared = idx.copy()
        shared[5] = shared[21]
        with self.assertRaises(ValueError):
            m.check_inner(self.group, idx, shared, self.y)
