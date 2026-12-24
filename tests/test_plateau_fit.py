"""Synthetic training and spatial equivalence checks for the medial comparison."""

import copy
import io
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

try:
    import torch
    from torchvision.models import convnext_tiny

    from oai import plateau_cache as cache
    from oai import plateau_fit as f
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
    raise unittest.SkipTest("Requires the isolated training environment") from None


class Plateau(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(44)

    def test_views_are_deterministic_and_unwarped(self):
        for region, n in [("whole", 512), ("medial", 224)]:
            m = np.zeros((n, n), dtype=np.uint8)
            m[n // 4 : n // 2, n // 2 : 3 * n // 4] = 200
            out = io.BytesIO()
            Image.fromarray(m).save(out, format="PNG")
            raw = out.getvalue()
            a = cache.pixel_views(raw, 0, region)
            self.assertEqual(a.shape, (3, 224, 224))
            np.testing.assert_array_equal(a, cache.pixel_views(raw, 0, region))
            self.assertEqual(a[0, 84, 140], 200)
            self.assertEqual(a[0, 84, 84], 0)
            self.assertFalse(
                np.array_equal(a[1:], cache.pixel_views(raw, 1, region)[1:])
            )
            with self.assertRaises(ValueError):
                cache.pixel_views(raw, 1, "medial" if region == "whole" else "whole")

    def test_full_tail_forward_and_backward_match_spatial_network(self):
        net = convnext_tiny(weights=None).eval()
        tail = f.FullTail(net)
        # Give the branch a substantial scale and use independent parameters.
        with torch.no_grad():
            tail.scale.fill_(0.4)
        block = copy.deepcopy(net.features[-1][-1])
        norm = copy.deepcopy(net.classifier[0])
        with torch.no_grad():
            block.layer_scale.fill_(0.4)
        x = torch.randn(3, 7, 7, 768, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        a = tail(x)
        z = block(y.permute(0, 3, 1, 2))
        b = norm(z.mean((2, 3), keepdim=True)).flatten(1)
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
        grad = torch.randn_like(a)
        a.backward(grad)
        b.backward(grad)
        torch.testing.assert_close(x.grad, y.grad, atol=3e-5, rtol=3e-5)
        for h, k in [
            (tail.dw, block.block[0]),
            (tail.pre, block.block[2]),
            (tail.expand, block.block[3]),
            (tail.proj, block.block[5]),
            (tail.norm, norm),
        ]:
            torch.testing.assert_close(
                h.weight.grad, k.weight.grad, atol=5e-5, rtol=5e-5
            )
        torch.testing.assert_close(
            tail.scale.grad, block.layer_scale.grad.flatten(), atol=3e-5, rtol=3e-5
        )

    def test_disjoint_training_and_full_restore(self):
        class SmallTail(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(9, 768)

            def forward(self, x):
                return self.proj(x)

        n = 54
        a = np.arange(n)
        d = pd.DataFrame(
            {
                "id": a.astype(str),
                "side": "L",
                "image_uid": a.astype(str),
                "outer": np.where(a >= 45, 1, 2),
                "inner1": np.where(a >= 45, 0, a % 3 + 1),
                "kl": a % 5,
                "scored": a % 7 != 3,
                "size": (a % 4 < 2).astype(int),
                "dominant": (a % 4 == 0).astype(int),
            }
        )
        d.loc[~d.scored, list(f.TARGETS)] = -1
        tail = SmallTail()
        train = d[d.outer.ne(1)]
        x = torch.randn(n, 3, 9)
        emb = tail(x).detach()
        with patch.object(f, "WARM", 1), patch.object(f, "STEPS", 2):
            book, buf, inner, model = f.fit(tail, emb, x, train, 1, "cpu")
            with self.assertRaises(ValueError):
                f.fit(tail, emb, x, d, 1, "cpu")
            x2 = x.clone()
            x2[45:] = 42
            _, _, second, net = f.fit(tail, emb, x2, train, 1, "cpu")
        self.assertEqual(inner, second)
        for key, v in model.state_dict().items():
            torch.testing.assert_close(v, net.state_dict()[key], rtol=0, atol=0)
        z, result = f.restore(tail, x, d, 1, book, buf, inner)
        np.testing.assert_array_equal(
            z, f.logits(model, x, result.index.to_numpy(), "cpu")
        )
        self.assertTrue(result.index.equals(d.index[d.scored & d.outer.eq(1)]))
        eval_d = d.copy()
        eval_d.loc[eval_d.outer.eq(1), ["kl", "size", "dominant"]] = 0
        _, result2 = f.restore(tail, x, eval_d, 1, book, buf, inner)
        self.assertTrue(result.filter(like="p_").equals(result2.filter(like="p_")))
        with self.assertRaises(ValueError):
            f.optimize(
                tail, emb, x, a[:12], np.zeros((12, 2)), a[:12] % 5, 0, 1, "cpu", a[2:5]
            )
