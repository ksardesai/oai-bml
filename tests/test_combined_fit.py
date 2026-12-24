"""Four-branch model concordance, image integrity and numerical checks."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    import torch
    from torchvision.models import convnext_tiny

    from oai import combined_fit as f
    from oai import fusion_audit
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
    raise unittest.SkipTest("Study training environment required.") from None


def fake(name):
    rows = pd.DataFrame(
        {
            "id": list("aabbcd"),
            "side": list("LRLRLL"),
            "image_uid": list("112234"),
            "sha256": [name + str(i) for i in range(6)],
        }
    )
    return (
        rows,
        torch.randn((6, 3, f.tune_cache.WIDTH)),
        torch.randn((6, 3, f.DIM)),
        name,
    )


class Combined(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(578)
        torch.set_num_threads(1)
        self.parts = {k: fake(k) for k in ("mt", "mf", "lt", "lf")}

    def test_anatomical_order_and_controls(self):
        self.assertEqual(f.inputs_for("lateral", "fusion"), ("lt", "lf"))
        self.assertEqual(f.inputs_for("whole", "whole"), ("whole",))
        self.assertEqual(f.inputs_for("whole", "fusion"), ("mt", "mf", "lt", "lf"))
        self.assertEqual(f.inputs_for("whole", "lateral"), ("lt", "lf"))
        self.assertEqual(f.inputs_for("whole", "medial"), ("mt", "mf"))
        with self.assertRaises(ValueError):
            f.inputs_for("whole", "tibia")
        with self.assertRaises(ValueError):
            f.align(dict(reversed(self.parts.items())), "whole", "fusion")
        _, x, h, meta = f.align(self.parts, "whole", "fusion")
        self.assertEqual(list(meta), list(self.parts))
        for a, b, p in zip(
            x.chunk(4, 2), h.chunk(4, 2), self.parts.values(), strict=True
        ):
            self.assertTrue(torch.equal(a, p[1]) and torch.equal(b, p[2]))

    def test_reject_crossed_branches_or_duplicate_crop(self):
        for key in ("id", "side", "image_uid", "sha256"):
            d = self.parts["lf"][0].copy()
            d.loc[0, key] = (
                "wrong" if key != "sha256" else self.parts["mf"][0].loc[0, key]
            )
            bad = {**self.parts, "lf": (d, *self.parts["lf"][1:])}
            with self.assertRaises(ValueError):
                f.align(bad, "whole", "fusion")

    def test_shared_tail(self):
        net = convnext_tiny(weights=None)
        for count, cls in [(1, f.tune_cache.Tail), (2, f.fusion_fit.PairedTail)]:
            z = torch.randn((6, count * f.tune_cache.WIDTH))
            torch.testing.assert_close(cls(net)(z), f.SharedTail(net, count)(z))
        four = f.SharedTail(net, 4)
        z = torch.randn((6, 4 * f.tune_cache.WIDTH), requires_grad=True)
        expected = torch.cat([f.tune_cache.Tail(net)(v) for v in z.chunk(4, 1)], dim=1)
        torch.testing.assert_close(four(z), expected, atol=1e-5, rtol=1e-5)
        four(z).square().sum().backward()
        self.assertTrue(all((v != 0).any() for v in z.grad.chunk(4, 1)))
        with self.assertRaises(ValueError):
            four(z[:, : 2 * f.tune_cache.WIDTH])

    def test_independent_score_replay_and_mask(self):
        _, x, h, _ = f.align(self.parts, "whole", "fusion")
        tail = f.SharedTail(convnext_tiny(weights=None), 4)
        y = np.array([[0, 0], [1, 1], [1, 0], [0, 0], [-1, -1]])
        with patch.object(f.fusion_fit, "WARM", 1):
            model, trace, _ = f.fusion_fit.optimize(
                tail, h, x, np.arange(5), y, np.arange(5), 975, 1, "cpu", np.array([5])
            )
        self.assertEqual(trace.shape, (1, 1, 2))
        self.assertEqual(model.head.shared[0].in_features, 3072)
        idx = np.array([0, 5])
        expected = f.logits(model, x, idx, "cpu")
        got = fusion_audit.direct(model.state_dict(), self.parts, idx)
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)
