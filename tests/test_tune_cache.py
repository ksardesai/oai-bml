"""Check pooled training against torchvision on synthetic inputs, without weights I/O."""

import copy
import unittest

try:
    import torch
    from torch import nn
    from torchvision.models import convnext_tiny
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "torchvision"}:
        raise
    raise unittest.SkipTest(
        "Torch and torchvision require the development environment."
    ) from None

from oai.tune_cache import DIM, WIDTH, Tail, pooled, prefix


class TailEquivalence(unittest.TestCase):
    def test_full_and_cached_projection(self):
        # Limit CPU usage and leave other tests' threading and RNG state intact.
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(97)
        net = convnext_tiny(weights=None).eval().requires_grad_(False)
        net.classifier[-1] = nn.Identity()
        block, norm = net.features[-1][-1], net.classifier[0]
        self.assertFalse(block.stochastic_depth.training)
        # Standard initialization makes this branch almost zero. Exercise channel
        # scaling, offsets and the final norm with nontrivial values instead.
        block.layer_scale.uniform_(-0.7, 0.7)
        block.block[5].bias.uniform_(-0.1, 0.1)
        norm.weight.uniform_(0.6, 1.4)
        norm.bias.uniform_(-0.2, 0.2)
        # Tail initially references the model's projection. Separate the copies
        # so each path can take its own optimizer step without sharing updates.
        tail = copy.deepcopy(Tail(net)).train()
        params = {
            "proj.weight": block.block[5].weight,
            "proj.bias": block.block[5].bias,
            "scale": block.layer_scale,
            "norm.weight": norm.weight,
            "norm.bias": norm.bias,
        }
        actual = dict(tail.named_parameters())
        self.assertEqual(set(actual), set(params))
        self.assertEqual(tail.norm.eps, norm.eps)
        for name, ref in params.items():
            ref.requires_grad_(True)
            self.assertTrue(actual[name].requires_grad)
            torch.testing.assert_close(actual[name], ref.reshape_as(actual[name]))
        self.assertEqual(
            {p for p in net.parameters() if p.requires_grad}, set(params.values())
        )

        # End-to-end smoke test on small asymmetric inputs checks both the
        # stage cut and spatial reduction axes. No pretrained download.
        parts = prefix(net)
        with torch.no_grad():
            x = torch.randn(2, 3, 64, 96).contiguous(memory_format=torch.channels_last)
            torch.testing.assert_close(
                tail(pooled(parts, x)), net(x), rtol=1e-5, atol=1e-5
            )

        # A 512-square input reaches the last residual block at 16 by 16.
        # Use the real torchvision block with drop path disabled as reference.
        skip = torch.randn(2, DIM, 16, 16).contiguous(memory_format=torch.channels_last)
        with torch.no_grad():
            cache = pooled((nn.Identity(), nn.Identity(), parts[-1]), skip)
        self.assertEqual(cache.shape, (2, WIDTH))
        self.assertFalse(cache.requires_grad)
        upstream = torch.randn(2, DIM) / DIM

        def reference():
            return net.classifier(net.avgpool(block(skip)))

        full, reduced = reference(), tail(cache)
        torch.testing.assert_close(reduced, full, rtol=1e-5, atol=1e-5)
        full.backward(upstream)
        reduced.backward(upstream)
        with torch.no_grad():
            for name, ref in params.items():
                with self.subTest(parameter=name):
                    param = actual[name]
                    self.assertIsNotNone(param.grad)
                    self.assertIsNotNone(ref.grad)
                    self.assertGreater(ref.grad.abs().max().item(), 1e-6)
                    torch.testing.assert_close(
                        param.grad, ref.grad.reshape_as(param), rtol=2e-5, atol=1e-7
                    )
                    ref.add_(ref.grad, alpha=-0.1)
                    param.add_(param.grad, alpha=-0.1)
            # The exact same activation cache must work after weights change.
            torch.testing.assert_close(tail(cache), reference(), rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
