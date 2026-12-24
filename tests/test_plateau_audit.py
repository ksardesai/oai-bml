"""Synthetic medial tibia replay tests with no study images or downloads."""

import copy
import unittest

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
    from torchvision.models.convnext import CNBlock, LayerNorm2d

    from oai import plateau_audit as pa
    from oai import plateau_fit as training
    from oai.image_cohort import calibrate, loss
except ModuleNotFoundError as exc:
    if exc.name not in {
        "torch",
        "torchvision",
        "sklearn",
        "scipy",
        "threadpoolctl",
        "pyreadstat",
    }:
        raise
    raise unittest.SkipTest("Requires the isolated training environment.") from None


def data():
    idx = np.arange(60)
    base = pd.DataFrame(
        {
            "id": idx.astype(str),
            "side": "L",
            "image_uid": idx.astype(str),
            "outer": idx % 5 + 1,
            "kl": idx % 5,
            "scored": idx != 0,
        }
    )
    for i in pa.OUTER:
        base[f"inner{i}"] = np.where(base.outer.eq(i), 0, idx % 3 + 1)
    labels = base[["id", "side", "kl"]].assign(size=idx % 4 < 2, dominant=idx % 4 == 0)
    labels["dominant"] = labels.dominant.astype("boolean")
    labels.loc[0, "dominant"] = pd.NA
    extra = base.iloc[:12].assign(side="R", scored=False)
    return base, labels, extra, pd.concat([base, extra], ignore_index=True)


class Audit(unittest.TestCase):
    def test_reference_denies_auxiliary_leakage(self):
        base, labels, extra, folds = data()
        d = pa.reference(base, labels, extra, folds)
        self.assertEqual(int(d.scored.sum()), 59)
        self.assertTrue((d.loc[~d.scored, pa.TARGETS] == -1).all().all())
        for name, value in [
            ("outer", 3),
            ("inner2", 2),
            ("image_uid", "999"),
            ("scored", True),
            ("side", "L"),
        ]:
            bad = folds.copy()
            bad.loc[len(base), name] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                pa.reference(base, labels, extra, bad)

    def test_alignment_recovers_original_pixel_rows_and_rejects_changed_reference(self):
        d = pa.reference(*data())
        frame = d[d.scored][[*pa.KEY, "outer", "kl", *pa.TARGETS]].copy()
        frame[pa.audit.GRADES] = np.full((len(frame), 5), 0.2)
        for t in pa.TARGETS:
            frame["p_" + t] = 0.4
            frame["call_" + t] = True
        out = pa.align(d, frame.iloc[::-1])
        np.testing.assert_array_equal(out.row, d[d.scored].index)
        for col, value in [
            ("kl", 4),
            ("outer", 4),
            ("dominant", 1),
            ("p_kl1", 0.4),
            ("p_size", 1.1),
        ]:
            bad = frame.copy()
            bad.loc[1, col] = value
            with self.subTest(col=col), self.assertRaises(ValueError):
                pa.align(d, bad)

    def test_calibration_detects_changed_training_inputs_or_threshold(self):
        d = pa.reference(*data())
        train = d[d.scored & d.outer.ne(1)]
        scores = (
            train[[*pa.KEY, "inner1"]]
            .rename(columns={"inner1": "inner"})
            .reset_index(drop=True)
        )
        y = train[pa.TARGETS].to_numpy(int)
        z = np.random.default_rng(72).normal(size=y.shape)
        scores[pa.TARGETS] = z
        book = {"losses": [loss(y, z)], "epoch": 1, "cal": {}, "cut": {}}
        for j, t in enumerate(pa.TARGETS):
            book["cal"][t], book["cut"][t] = calibrate(y[:, j], z[:, j])
        pa.calibration(d, 1, scores, book)
        with self.assertRaises(ValueError):
            pa.calibration(d, 1, scores.iloc[::-1], book)
        book["cut"]["size"] += 0.1
        with self.assertRaises(ValueError):
            pa.calibration(d, 1, scores, book)

    @torch.no_grad()
    def test_both_tail_depths_replay_spatial_block(self):
        # Isolate the final torchvision block. Earlier layers stay frozen in both arms.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(31)
            net = nn.Module()
            net.features = nn.Sequential(nn.Sequential(CNBlock(768, 0.04, 0)))
            net.classifier = nn.Sequential(
                LayerNorm2d(768, eps=1e-6), nn.Flatten(1), nn.Identity()
            )
            x = torch.randn(3, 768, 7, 7)
            for deep in (False, True):
                full = copy.deepcopy(net)
                trained = training.Model(
                    (training.FullTail if deep else pa.tune_cache.Tail)(net),
                    training.MultiHead(),
                ).eval()
                for p in trained.tail.parameters():
                    p.add_(torch.randn_like(p) * 0.002)
                z = x.permute(0, 2, 3, 1)
                if not deep:
                    branch = net.features[-1][-1].block[:5](x)
                    z = torch.cat([z.mean((1, 2)), branch.mean((1, 2))], 1)
                pa.prepare(full, trained.state_dict(), deep)
                observed = full.classifier(full.features(x).mean((2, 3), keepdim=True))
                torch.testing.assert_close(observed, trained(z), atol=2e-6, rtol=1e-5)
                with self.assertRaises(ValueError):
                    pa.prepare(full, trained.state_dict(), not deep)
