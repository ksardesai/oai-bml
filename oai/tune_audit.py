"""Independent replay through spatial ConvNeXt and per-outer-training stack checks."""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from threadpoolctl import threadpool_limits
from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights

from .crop_approval import digest
from .development import features, fit, predict
from .development_folds import OUTER, SEED, publish, require
from .encode_cohort import checked_data
from .image_cohort import KEYS, calibrate, json_bytes, stack
from .repeat_folds import SEEDS, read_scores
from .tune_cache import pretrained
from .tune_model import loaded


def reconstruct(book, inner, frame, i):
    fields = frame[["id", "side", f"inner{i}"]].rename(columns={f"inner{i}": "inner"})
    require(
        inner[list(fields)].equals(fields.reset_index(drop=True))
        and inner.inner.isin((1, 2, 3)).all(),
        "Training keys disagree.",
    )
    y = frame.positive.to_numpy(int)
    for key, col in (("T", "image_logit"), ("U", "stack_logit")):
        cal, threshold = calibrate(y, inner[col].to_numpy())
        require(
            np.isclose(book[key + "_cut"], threshold, atol=1e-11, rtol=1e-10)
            and np.allclose(
                book[key + "_cal"]["coef"], cal["coef"], atol=1e-11, rtol=1e-10
            )
            and np.isclose(
                book[key + "_cal"]["intercept"],
                cal["intercept"],
                atol=1e-11,
                rtol=1e-10,
            ),
            "Outer-training calibration changed.",
        )
    design = stack(features(frame, "B").to_numpy(float), inner.image_logit.to_numpy())
    actual = book["stack"]
    other = fit(design, y, actual["alpha"], continuous=3)
    require(
        all(
            np.allclose(actual[k], v, atol=1e-11, rtol=1e-10) for k, v in other.items()
        ),
        "Outer-training stack changed.",
    )


def prepare(net, params):
    block = net.features[-1][-1]
    block.block[5].weight.copy_(params["0.proj.weight"])
    block.block[5].bias.copy_(params["0.proj.bias"])
    block.layer_scale.copy_(params["0.scale"][:, None, None])
    norm = net.classifier[0]
    norm.weight.copy_(params["0.norm.weight"])
    norm.bias.copy_(params["0.norm.bias"])
    head = nn.Sequential(nn.Linear(768, 32), nn.GELU(), nn.Linear(32, 1))
    for layer, key in ((head[0], "1.0"), (head[-1], "2")):
        layer.weight.copy_(params[key + ".weight"])
        layer.bias.copy_(params[key + ".bias"])
    net.classifier[-1] = head.to(block.layer_scale.device)
    net.requires_grad_(False).eval()


def pixels(root, sample):
    folder = root / "private/dev02"
    samples = []
    for path, expected in zip(sample.path, sample.sha256, strict=True):
        f = folder / path
        require(not f.is_symlink() and not f.parent.is_symlink(), "Unsafe crop.")
        png = f.read_bytes()
        require(digest(png) == expected, "Crop digest mismatch.")
        with Image.open(io.BytesIO(png)) as im:
            samples.append(np.asarray(im, dtype=np.float32) / 255.0)
    x = torch.from_numpy(np.stack(samples)).unsqueeze(1)
    norm = ConvNeXt_Tiny_Weights.IMAGENET1K_V1.transforms()
    return (
        (x - torch.tensor(norm.mean)[None, :, None, None])
        / torch.tensor(norm.std)[None, :, None, None]
    ).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def run(root, device):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    base = checked_data(root)
    net = pretrained(root).to(device, memory_format=torch.channels_last)
    errors = []
    trace = []
    for seed in SEEDS:
        prefix, d = loaded(root, base, seed)
        folder = root / prefix
        oof = read_scores(folder / "tune.csv")
        require(oof[KEYS].equals(d[KEYS]), "Scores are misaligned.")
        for i in OUTER:
            f = folder / f"tune_{i}.pt"
            book = json.loads(f.with_suffix(".json").read_bytes())
            inner = read_scores(folder / f"tune_{i}_inner.csv")
            require(
                digest(f.read_bytes()) == book["checkpoint"],
                "Checkpoint hash mismatch.",
            )
            reconstruct(book, inner, d[d.outer.ne(i)], i)
            params = torch.load(f, weights_only=True, map_location="cpu")
            prepare(net, params)
            # Choose without outcomes, exactly one crop per patient in this spot check.
            sample = (
                d[d.outer.eq(i)].drop_duplicates("id").sample(4, random_state=seed + i)
            )
            raw = (
                net(pixels(root, sample).to(device)).cpu().numpy().ravel().astype(float)
            )
            design = stack(features(sample, "B").to_numpy(float), raw)
            z = book["stack"]
            clinical = (
                np.where(np.isnan(design), z["median"], design) - z["center"]
            ) / z["scale"]
            combo = clinical @ z["coef"] + z["intercept"]
            for k, val in (("T", raw), ("U", combo)):
                p = predict(book[k + "_cal"], val[:, None])
                error = np.abs(p - oof.loc[sample.index, k].to_numpy())
                require(
                    np.isfinite(error).all() and error.max() < 1e-4,
                    "Spatial replay discrepancy.",
                )
                errors.extend(error.tolist())
            trace.append(
                {
                    "seed": seed,
                    "outer": i,
                    "checkpoint": book["checkpoint"],
                    "epoch": book["epoch"],
                    "trained_on": len(inner),
                }
            )
        print(
            "Verified spatial predictions and reconstructed five stacks for",
            seed,
            flush=True,
        )
    source = [
        "tune_model.py",
        "tune_cache.py",
        "repeat_folds.py",
        "compare_tuning.py",
        "tune_audit.py",
        "image_cohort.py",
        "image_development.py",
        "encode_cohort.py",
        "development.py",
        "development_folds.py",
    ]
    meta = {
        "sha256_code": {
            p: digest(Path(__file__).with_name(p).read_bytes()) for p in source
        },
        "device": device,
        "checkpoint_verification": trace,
        "spatial_probabilities": len(errors),
        "max_spatial_abs_error": max(errors),
        "torch": torch.__version__,
    }
    report = f"""# Independent checks of the tuned predictions

All {len(trace)} outer training sets reproduced the ridge stack coefficients, recalibration coefficients and cutoffs using the saved inner predictions. The training key checks exclude the outer test identities and verify the inner assignments. The comparison uses the original cohort regardless of review progress.

For each saved checkpoint, four held-out participants were sampled using only the split seed and fold number. The full torchvision network was rebuilt with the learned weights. Each original crop went through the spatial network from its grayscale pixels, independently of the cached pooled tensors. All {len(errors)} image and combined probabilities matched the saved predictions within 0.0001. Maximum absolute difference was {max(errors):.3g}. This technical check does not provide external validation.

[Code and checkpoint digests](audit.json) · [Performance](comparison.md)
"""
    publish(
        root,
        {
            "outputs/dev03/audit.json": json_bytes(meta),
            "outputs/dev03/audit.md": report.encode(),
        },
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--device", choices=["mps", "cpu"], default="cpu")
    opts = cli.parse_args()
    with threadpool_limits(limits=1):
        run(opts.root, opts.device)
