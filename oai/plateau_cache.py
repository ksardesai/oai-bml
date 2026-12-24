"""Local 224-pixel input pairs and frozen spatial activations for the last CNBlock."""

import argparse
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.models import ConvNeXt_Tiny_Weights
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import affine

from . import extra_knees, tune_cache
from .crop_approval import digest
from .development_folds import SEED, publish, require
from .encode_cohort import DIM, VIEWS, checked_data
from .image_cohort import json_bytes
from .image_development import CHECKSUM

AREAS = ("whole", "medial")
N = 224
SPATIAL = (7, 7, DIM)
FOLDER = "private/dev07"
KEYS = ["id", "side", "image_uid"]
FIELDS = KEYS + ["path", "sha256"]


def source(root, area):
    base = checked_data(root)
    additional, _ = extra_knees.checked(root, base)
    original = base[FIELDS].copy()
    original["path"] = "private/dev02/" + original.path
    second = additional[FIELDS].copy()
    second["path"] = extra_knees.PREFIX + "/" + second.path
    listing = pd.concat([original, second], ignore_index=True)
    if area == "medial":
        from . import medial_crop

        region = medial_crop.read(root, base, additional[extra_knees.COLS].copy())
        require(
            listing[KEYS].equals(region[KEYS].reset_index(drop=True)),
            "Regional image order changed.",
        )
        listing = region[FIELDS].copy().reset_index(drop=True)
    require(
        area in AREAS
        and len(listing) == 2607
        and not listing.duplicated(["id", "side"]).any()
        and listing.path.is_unique
        and listing.sha256.is_unique,
        "Invalid images or region.",
    )
    return listing


def pixel_views(blob, idx, area):
    with Image.open(io.BytesIO(blob)) as im:
        side = 512 if area == "whole" else N
        require(
            im.mode == "L" and im.size == (side, side) and im.format == "PNG",
            "Invalid input crop.",
        )
        if side != N:
            im = im.resize((N, N), Image.Resampling.LANCZOS)
        a = np.asarray(im)
        require(a.std() > 0, "Blank input.")
        imgs = [a]
        rng = np.random.default_rng([SEED, idx])
        for _ in range(VIEWS - 1):
            augmented = affine(
                im,
                float(rng.uniform(-3, 3)),
                rng.integers(-4, 5, size=2).tolist(),
                1.0,
                [0.0, 0.0],
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            )
            b = np.asarray(augmented, dtype=np.float32)
            imgs.append(
                (b * rng.uniform(0.94, 1.06)).round().clip(0, 255).astype("uint8")
            )
    return np.stack(imgs)


def pixels(root, d, area, indices):
    arrays = []
    for idx in indices:
        path = root / d.path.iat[idx]
        require(
            path.is_relative_to(root / "private")
            and ".." not in path.parts
            and not path.is_symlink()
            and not path.parent.is_symlink(),
            "Unsafe knee image.",
        )
        blob = path.read_bytes()
        require(digest(blob) == d.sha256.iat[idx], "Changed source crop bytes.")
        arrays.append(pixel_views(blob, idx, area))
    norm = ConvNeXt_Tiny_Weights.IMAGENET1K_V1.transforms()
    a = torch.from_numpy(np.concatenate(arrays)).float()[:, None] / 255
    return (
        (a - torch.tensor(norm.mean)[None, :, None, None])
        / torch.tensor(norm.std)[None, :, None, None]
    ).contiguous(memory_format=torch.channels_last)


def input_info(d, area):
    return {
        "area": area,
        "n": len(d),
        "order": digest(d[FIELDS].to_csv(index=False).encode()),
        "weights": CHECKSUM,
        "seed": SEED,
        "shape": [len(d), VIEWS, *SPATIAL],
        "views": VIEWS,
        "resolution": N,
        "code": digest(Path(__file__).read_bytes()),
    }


def checksum(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(root, d, area):
    prefix = root / FOLDER / area
    meta = prefix.with_suffix(".json")
    require(meta.is_file() and not meta.is_symlink(), "Missing activation record.")
    book = json.loads(meta.read_bytes())
    require(book["inputs"] == input_info(d, area), "Stale activation record.")
    result = []
    for key, shape in [
        ("spatial", SPATIAL),
        ("pooled", (tune_cache.WIDTH,)),
        ("original", (DIM,)),
    ]:
        file = prefix.with_suffix("." + key + ".npy")
        require(
            not file.is_symlink() and file.is_file() and checksum(file) == book[key],
            "Activation hash mismatch.",
        )
        a = np.load(file, mmap_mode="c", allow_pickle=False)
        require(
            a.shape == (len(d), VIEWS, *shape) and a.dtype == np.float32,
            "Invalid cache.",
        )
        result.append(torch.from_numpy(a))
    return result


@torch.inference_mode()
def encode(root, area, device):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    d = source(root, area)
    base = root / FOLDER
    base.mkdir(exist_ok=True, mode=0o700)
    require(
        not base.is_symlink() and not base.stat().st_mode & 0o077,
        "Unsafe study location.",
    )
    if (base / (area + ".json")).exists():
        read(root, d, area)
        print("Verified existing", area, "activations.")
        return
    net = tune_cache.pretrained(root).to(device, memory_format=torch.channels_last)
    net.classifier[-1] = torch.nn.Identity()
    pre, stage, _ = tune_cache.prefix(net)
    block = net.features[-1][-1]
    branch = block.block[:5]
    tail = tune_cache.Tail(net).eval().to(device)
    max_delta = 0.0
    stats = {
        "inputs": input_info(d, area),
        "device": device,
        "torch": torch.__version__,
    }
    with tempfile.TemporaryDirectory(dir=base, prefix=".activations_") as tmp:
        files = {}
        paths = {}
        for key, shape in [
            ("spatial", SPATIAL),
            ("pooled", (tune_cache.WIDTH,)),
            ("original", (DIM,)),
        ]:
            paths[key] = Path(tmp) / (area + "." + key + ".npy")
            files[key] = np.lib.format.open_memmap(
                paths[key], mode="w+", dtype=np.float32, shape=(len(d), VIEWS, *shape)
            )
        step = 8
        for start in range(0, len(d), step):
            stop = min(start + step, len(d))
            inp = pixels(root, d, area, range(start, stop)).to(device)
            skip = stage(pre(inp))
            pooled = torch.cat([skip.mean((2, 3)), branch(skip).mean((1, 2))], dim=1)
            emb = net.classifier(net.avgpool(block(skip)))
            err = float((tail(pooled) - emb).abs().max())
            max_delta = max(max_delta, err)
            require(
                err < 0.001 and np.isfinite(err), "Invalid projection reconstruction."
            )
            for name, val in zip(
                ("spatial", "pooled", "original"),
                (skip.permute(0, 2, 3, 1), pooled, emb),
                strict=True,
            ):
                files[name][start:stop] = (
                    val.cpu().numpy().reshape(files[name][start:stop].shape)
                )
            if start % 400 == 0 or stop == len(d):
                print(area, "encoded", stop, "of", len(d), flush=True)
        for key, file in paths.items():
            files[key].flush()
            stats[key] = checksum(file)
            dest = base / file.name
            if dest.exists():
                require(
                    not dest.is_symlink() and checksum(dest) == stats[key],
                    "Different existing activation.",
                )
            else:
                os.link(file, dest)
    stats["max_error"] = max_delta
    publish(root, {FOLDER + "/" + area + ".json": json_bytes(stats)})
    read(root, d, area)
    print("Verified", area, "max reconstruction error", max_delta, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--area", choices=AREAS, required=True)
    cli.add_argument("--device", choices=["mps", "cpu"], required=True)
    a = cli.parse_args()
    encode(a.root, a.area, a.device)
