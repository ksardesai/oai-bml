"""Check paired ordering, feature gradients, masks and exact single-input parity."""

import copy
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    import torch
    from torchvision.models import convnext_tiny

    from oai import fusion_fit as f
    from oai import plateau_fit as original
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
    raise unittest.SkipTest("Requires the study training environment.") from None


def fake_inputs(area):
    rows = 6
    keys = pd.DataFrame(
        {
            "id": list("aabbcc"),
            "side": list("LR") * 3,
            "image_uid": list("112233"),
            "sha256": [area + str(i) for i in range(rows)],
        }
    )
    return (
        keys,
        torch.randn((rows, 3, f.tune_cache.WIDTH)),
        torch.randn((rows, 3, f.DIM)),
        area,
    )


class Fusion(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(988)

    def test_pair_requires_exact_keys_and_keeps_view_order(self):
        t, b = fake_inputs("mt"), fake_inputs("mf")
        _, x, h, meta = f.align([t, b], "fusion")
        self.assertEqual(meta, {"mt": "mt", "mf": "mf"})
        self.assertTrue(torch.equal(x[:, :, f.tune_cache.WIDTH :], b[1]))
        self.assertTrue(torch.equal(h[:, :, : f.DIM], t[2]))
        with self.assertRaises(ValueError):
            f.align([t, t], "fusion")
        for k in ("id", "image_uid", "side"):
            bad = b[0].copy()
            bad.loc[0, k] = "wrong"
            with self.assertRaises(ValueError):
                f.align([t, (bad, *b[1:])], "fusion")

    def test_weight_sharing_and_gradients(self):
        net = convnext_tiny(weights=None)
        tail = f.PairedTail(net)
        control = f.tune_cache.Tail(copy.deepcopy(net))
        h = torch.randn((3, 2 * f.tune_cache.WIDTH), requires_grad=True)
        x = h.detach().clone().requires_grad_()
        paired = tail(h)
        separate = torch.cat([control(v) for v in x.chunk(2, dim=1)], dim=1)
        torch.testing.assert_close(paired, separate, atol=2e-6, rtol=2e-5)
        w = torch.randn_like(paired)
        (paired * w).sum().backward()
        (separate * w).sum().backward()
        torch.testing.assert_close(h.grad, x.grad, atol=1e-5, rtol=1e-4)
        for a, b in zip(tail.parameters(), control.parameters(), strict=True):
            torch.testing.assert_close(a.grad, b.grad, atol=1e-4, rtol=1e-4)

    def test_single_image_training_matches_prior_experiment(self):
        tail = f.tune_cache.Tail(convnext_tiny(weights=None))
        _, x, h, _ = fake_inputs("mt")
        args = (
            tail,
            h,
            x,
            np.arange(5),
            np.array([[0, 0], [1, 1], [1, 0], [0, 0], [-1, -1]]),
            np.arange(5),
            975,
            1,
            "cpu",
            np.array([5]),
        )
        with patch.object(f, "WARM", 1), patch.object(original, "WARM", 1):
            a, pa, _ = f.optimize(*args)
            b, pb, _ = original.optimize(*args)
        np.testing.assert_array_equal(pa, pb)
        for name, v in a.state_dict().items():
            self.assertTrue(torch.equal(v, b.state_dict()[name]))

    def test_fit_rejects_overlap(self):
        t, b = fake_inputs("mt"), fake_inputs("mf")
        _, x, h, _ = f.align([t, b], "fusion")
        tail = f.PairedTail(convnext_tiny(weights=None))
        y = np.array([[0, 0], [1, 1], [1, 0], [0, 0], [-1, -1]])
        with self.assertRaises(ValueError):
            f.optimize(
                tail, h, x, np.arange(5), y, np.arange(5), 975, 1, "cpu", np.array([4])
            )
        with patch.object(f, "WARM", 1):
            net, trace, _ = f.optimize(
                tail, h, x, np.arange(5), y, np.arange(5), 975, 1, "cpu", np.array([5])
            )
        self.assertEqual(trace.shape, (1, 1, 2))
        self.assertEqual(net.head.shared[0].in_features, 1536)
        self.assertEqual(f.logits(net, x, np.array([5]), "cpu").shape, (1, 7))
