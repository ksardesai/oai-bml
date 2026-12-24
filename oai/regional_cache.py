"""Freeze pooled ConvNeXt-Tiny features at the previously selected training depth."""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import multitask_audit as audit
from . import plateau_cache as pc
from . import regional_crops, tune_cache
from .crop_approval import digest
from .development_folds import SEED, publish, require
from .image_cohort import json_bytes

AREAS = ("lt", "mf", "lf")
WIDTHS = {"pooled": tune_cache.WIDTH, "original": pc.DIM}


def listing(root, region):
    require(region in AREAS, "Unexpected region.")
    d = regional_crops.read(root, region)[pc.FIELDS].reset_index(drop=True)
    require(
        len(d) == 2607
        and d.sha256.is_unique
        and d.path.is_unique
        and not d.duplicated(["id", "side"]).any(),
        "Regional image cache keys.",
    )
    inputs = pc.input_info(d, region)
    inputs.update(
        shape=[len(d), pc.VIEWS],
        widths=WIDTHS,
        cache_code=digest(Path(__file__).read_bytes()),
    )
    return d, inputs


def read(root, region):
    d, inputs = listing(root, region)
    prefix = root / f"private/dev08/{region}"
    raw = audit.read(prefix / "cache.json")
    record = json.loads(raw)
    require(
        inputs == record["inputs"] and 0 <= record["max_error"] < 0.001,
        "Cache provenance mismatch.",
    )
    data = []
    for key, width in WIDTHS.items():
        file = prefix / (key + ".npy")
        require(
            not file.is_symlink() and pc.checksum(file) == record[key],
            "Changed features.",
        )
        a = np.load(file, mmap_mode="c", allow_pickle=False)
        require(
            a.dtype == np.float32
            and a.shape == (len(d), pc.VIEWS, width)
            and np.isfinite(a).all(),
            "Invalid feature array.",
        )
        data.append(torch.from_numpy(a))
    return d, *data, raw


@torch.inference_mode()
def encode(root, region, device):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    prefix = f"private/dev08/{region}/"
    if (root / prefix / "cache.json").exists():
        read(root, region)
        print("Checked existing cache", region, flush=True)
        return
    d, inputs = listing(root, region)
    net = tune_cache.pretrained(root).to(device, memory_format=torch.channels_last)
    net.classifier[-1] = torch.nn.Identity()
    pre, stage, _ = tune_cache.prefix(net)
    block = net.features[-1][-1]
    branch = block.block[:5]
    tail = tune_cache.Tail(net).eval().to(device)
    data = {
        k: np.empty((len(d), pc.VIEWS, w), dtype=np.float32) for k, w in WIDTHS.items()
    }
    max_error = 0.0
    for start in range(0, len(d), 8):
        stop = min(len(d), start + 8)
        x = pc.pixels(root, d, "medial", range(start, stop)).to(device)
        skip = stage(pre(x))
        pooled = torch.cat([skip.mean((2, 3)), branch(skip).mean((1, 2))], dim=1)
        original = net.classifier(net.avgpool(block(skip)))
        error = float((tail(pooled) - original).abs().max())
        require(error < 0.001, "Invalid frozen feature reconstruction.")
        max_error = max(error, max_error)
        for k, val in zip(WIDTHS, (pooled, original), strict=True):
            data[k][start:stop] = val.cpu().numpy().reshape(stop - start, pc.VIEWS, -1)
        if start % 800 == 0:
            print(region, "encoded", stop, "of", len(d), flush=True)
    stats = {
        "inputs": inputs,
        "max_error": max_error,
        "device": device,
        "torch": str(torch.__version__),
    }
    files = {}
    for key, array in data.items():
        buf = io.BytesIO()
        np.save(buf, array, allow_pickle=False)
        files[prefix + key + ".npy"] = buf.getvalue()
        stats[key] = digest(buf.getvalue())
    files[prefix + "cache.json"] = json_bytes(stats)
    publish(root, files)
    read(root, region)
    print("Verified cache", region, "maximum error", max_error, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--regions", nargs="+", choices=AREAS, default=AREAS)
    cli.add_argument("--device", choices=["mps", "cpu"], required=True)
    a = cli.parse_args()
    for area in a.regions:
        encode(a.root, area, a.device)
