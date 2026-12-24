"""Small synthetic tests for held-out logits, replay, threshold and augmentation."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

try:
    import torch

    from oai import crop_approval as a
    from oai import encode_cohort as e
    from oai import image_cohort as m
except ModuleNotFoundError as err:
    if err.name not in ("scipy", "sklearn", "torch", "torchvision"):
        raise
    raise unittest.SkipTest("Use the separate development environment.") from None


class ImageTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(1701)
        self.x = torch.tensor(rng.normal(size=(96, 3, 10)), dtype=torch.float32)
        self.inner = np.repeat([1, 2, 3], 32)
        self.y = np.arange(96) % 2
        self.grade = np.arange(96) % 5
        self.data = pd.DataFrame(
            {
                "age": rng.uniform(46, 78, 96),
                "bmi": rng.uniform(19, 37, 96),
                "sex": np.where(self.y, "F", "M"),
                "kl": self.grade,
                "jsn_m": np.arange(96) % 4,
                "jsn_l": rng.integers(0, 4, 96),
                "id": np.arange(96) // 2,
                "side": np.where(self.y, "R", "L"),
                "inner1": self.inner,
                "positive": self.y,
                "image_uid": np.arange(96) // 2,
            }
        )
        self.clin = m.features(self.data, "B").to_numpy(float)

    def test_splits(self):
        people = self.data.id.to_numpy()
        m.check_inner(self.inner, people, people, self.y)
        bad = people.copy()
        bad[0] = bad[35]
        for keys in ((bad, people), (people, bad)):
            with self.assertRaises(ValueError):
                m.check_inner(self.inner, *keys, self.y)

    def test_patience_and_thresh(self):
        path = np.arange(9)[:, None] * np.ones((1, len(self.y)))
        epoch, curve = m.choose(self.y, path)
        self.assertEqual((epoch, len(curve)), (1, 6))
        scores = np.sin(np.arange(len(self.y)))
        cal, cut = m.calibrate(self.y, scores)
        probs = m.predict(cal, scores[:, None])[self.y == 1]
        self.assertGreaterEqual(np.mean(probs >= cut), 0.90)
        self.assertLess(np.mean(probs > cut), 0.90)

    def test_inner_crossfit(self):
        # Perturb a whole inner fold's BML and KL labels. Its image logits and D
        # logits at fixed alpha must be invariant, even when the other folds change.
        held = self.inner == 1
        with (
            patch.object(m, "EPOCHS", 3),
            patch.object(m, "FIXED", 2),
            patch.object(m, "ALPHAS", (1.0,)),
        ):

            def trial(y, grade):
                return m.select(self.x, self.clin, y, grade, self.inner, 123, True)

            orig = trial(self.y, self.grade)
            changed = trial(
                np.where(held, 1 - self.y, self.y), np.where(held, 0, self.grade)
            )
            for i in (0, 1):
                np.testing.assert_array_equal(orig[i][held], changed[i][held])

    def test_stored_head(self):
        xtest = torch.randn(5, 10)
        with patch.object(m, "EPOCHS", 3), patch.object(m, "FIXED", 2):
            params, buf, expected, _ = m.train(self.data, self.x, xtest, 1, False, "c")
            actual, p, q = m.score(params, buf, xtest, self.clin[:5])
        np.testing.assert_array_equal(actual, expected)
        for s in (p, q):
            self.assertTrue(np.all((s >= 0) & (s <= 1)))

    def test_training_views(self):
        b = io.BytesIO()
        im = np.arange(512 * 512, dtype=np.uint8).reshape(512, 512)
        Image.fromarray(im).save(b, format="PNG")
        v = e.views(b.getvalue(), 0)
        np.testing.assert_array_equal(v[0], im)
        np.testing.assert_array_equal(v, e.views(b.getvalue(), 0))
        self.assertFalse(np.array_equal(v[1], v[0]))
        self.assertFalse(np.array_equal(v[1:], e.views(b.getvalue(), 1)[1:]))

    def test_approval_is_separate_and_persistent(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(a, "snapshot", return_value={"key": 42}),
        ):
            r = Path(tmp)
            with self.assertRaises(ValueError):
                a.verify(r)
            a.record_approval(r)
            a.verify(r)
            with patch.object(a, "snapshot", return_value={"key": 43}):
                with self.assertRaises(ValueError):
                    a.verify(r)
                with self.assertRaises(ValueError):
                    a.record_approval(r)
