"""Synthetic checks for MRI masking, grouping, selection and checkpoint replay."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    import torch
    from torch.nn import functional as F

    from oai import multitask as mt
    from oai import multitask_audit as audit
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
    raise unittest.SkipTest("Requires the isolated training environment.") from None


def study():
    p = np.arange(60)
    d = pd.DataFrame(
        {
            "id": p.astype(str),
            "side": "L",
            "image_uid": p.astype(str),
            "kl": p % 5,
            "outer": p % 5 + 1,
            "size": (p % 4 < 2).astype(int),
            "dominant": (p % 4 == 0).astype(int),
            "scored": True,
        }
    )
    for i in mt.OUTER:
        d[f"inner{i}"] = np.where(d.outer == i, 0, p % 3 + 1)
    extra = d.iloc[:25].copy()
    extra["side"] = "R"
    extra["scored"] = False
    extra[["size", "dominant"]] = -1
    return pd.concat([d, extra], ignore_index=True)


class Learning(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)

    def test_loss_mask_and_gradients(self):
        scores = torch.randn(4, 7, requires_grad=True)
        y = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [-1.0, -1.0]])
        grade = torch.tensor([1, 2, 3, 4])
        lesion = F.binary_cross_entropy_with_logits(scores[:3, :2], y[:3])
        joint = mt.objective(scores, y, grade, True)
        self.assertTrue(
            torch.allclose(joint, lesion + F.cross_entropy(scores[:, 2:], grade))
        )
        joint.backward()
        self.assertEqual(float(scores.grad[-1, :2].abs().sum()), 0)
        self.assertTrue((scores.grad[:, 2:].abs().sum(dim=1) > 0).all())
        self.assertTrue((scores.grad[:-1, :2].abs() > 0).all())
        self.assertTrue(torch.allclose(mt.objective(scores, y, grade, False), lesion))
        self.assertTrue(
            torch.allclose(
                mt.objective(scores[-1:], y[-1:], grade[-1:], True),
                F.cross_entropy(scores[-1:, 2:], grade[-1:]),
            )
        )

    def test_fold_integrity_including_kl_only(self):
        d = study()
        folds = d.loc[
            d.scored, ["id", "side", "outer", *(f"inner{i}" for i in mt.OUTER)]
        ]
        mt.validate_folds(d, folds)
        audit.check_folds(d[mt.FOLD_KEYS])
        for k, value in [
            ("image_uid", "2"),
            ("side", "L"),
            ("outer", 4),
            ("inner2", 2),
        ]:
            changed = d.copy()
            changed.loc[60, k] = value
            with self.subTest(k=k), self.assertRaises(ValueError):
                mt.validate_folds(changed, folds)

    def test_inner_epoch_selection_omits_held_block(self):
        rng = np.random.default_rng(99)
        inner = np.repeat([1, 2, 3], 12)
        y = rng.integers(0, 2, (len(inner), 2))
        paths = rng.normal(size=(3, mt.STEPS, len(inner), 2))
        for j in mt.INNER:
            paths[j - 1, :, inner == j] = np.nan
        pairs = rng.normal(size=(mt.STEPS, len(inner), 2))
        p, _, log = mt.select((paths, pairs), y, inner)
        y[inner == 2] = 1 - y[inner == 2]
        q, _, changed = mt.select((paths, pairs), y, inner)
        self.assertEqual(log[1], changed[1])
        np.testing.assert_array_equal(p[inner == 2], q[inner == 2])
        bad = paths.copy()
        bad[0, 0, 13] = np.nan
        with self.assertRaises(ValueError):
            mt.select((bad, pairs), y, inner)

    def test_small_fit_and_replay(self):
        class Tail(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(8, 768)

            def forward(self, x):
                return self.proj(x)

        d = study()
        tail = Tail()
        x = torch.randn(len(d), 3, 8)
        first = tail(x).detach()
        test = d.outer.eq(1).to_numpy()
        known = d.scored.to_numpy()
        with patch.object(mt, "WARM", 1), patch.object(mt, "STEPS", 2):
            book, buf, inner, model = mt.train(
                tail, first[~test], x[~test], d.loc[~test], 1, "cpu", True
            )
        z, result = mt.replay(tail, buf, book, inner, d, x, 1, "more")
        np.testing.assert_array_equal(z, mt.infer(model, x[test & known, 0]))
        self.assertEqual(len(result), int((test & known).sum()))
        changed = d.copy()
        changed.loc[test, ["kl", "size", "dominant"]] = 0
        z2, result2 = mt.replay(tail, buf, book, inner, changed, x, 1, "more")
        np.testing.assert_array_equal(z, z2)
        self.assertTrue(result.filter(like="p_").equals(result2.filter(like="p_")))
        with self.assertRaises(ValueError):
            mt.train(tail, first, x, d, 1, "cpu", True)
        bad = d.copy()
        bad.loc[~bad.scored, "size"] = 1
        with self.assertRaises(ValueError):
            mt.train(tail, first[~test], x[~test], bad.loc[~test], 1, "cpu", True)

    def test_masked_training_keeps_kl_targets_and_removes_mri_labels(self):
        from oai.multitask_early import mask

        d = study()
        d["kl"] = np.where(d.id.astype(int) < 36, 1, 2)
        e = mask(d)
        self.assertTrue(e.kl.equals(d.kl))
        self.assertTrue(e.outer.equals(d.outer))
        self.assertEqual(e.scored.sum(), 36)
        self.assertTrue((e.loc[~e.scored, list(mt.TARGETS)] == -1).all().all())
        self.assertTrue(
            e.loc[e.scored, list(mt.TARGETS)].equals(d.loc[e.scored, list(mt.TARGETS)])
        )
        with self.assertRaises(ValueError):
            mask(d.assign(kl=3))
