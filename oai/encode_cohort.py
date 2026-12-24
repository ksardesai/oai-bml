"""Cache immutable ImageNet features. Original views for scoring. Jitter only for fitting."""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import affine

from .crop_approval import digest, verify
from .development import development_data
from .development_folds import SEED, publish, require
from .image_development import CHECKSUM, weights

VIEWS = 3
DIM = 768
CACHE = "private/dev02/embeddings.npy"
MANIFEST = "private/dev02/encoder.json"


def checked_data(root):
    verify(root)
    d = development_data(root)
    folder = root / "private/dev02"
    index = folder / "crop_index.csv"
    require(not index.is_symlink() and not folder.is_symlink(), "Unsafe crop index.")
    crop = pd.read_csv(index, keep_default_na=False, dtype=str)
    key = ["id", "side", "image_uid"]
    matched = d.merge(
        crop[key + ["path", "flipped", "sha256", "source_flags"]],
        on=key,
        validate="one_to_one",
    )
    require(
        len(matched) == len(d) == len(crop)
        and d[key].equals(matched[key])
        and matched.source_flags.eq(matched["flags"]).all()
        and matched.flipped.eq(matched.side.eq("L").astype(int).astype(str)).all()
        and matched.path.is_unique
        and matched.sha256.is_unique
        and matched.path.str.fullmatch(r"crops/C[0-9]{4}_[LR]\.png").all()
        and matched.path.str[-5].eq(matched.side).all(),
        "Mismatched images, flags or sides.",
    )
    return matched


def views(png, idx):
    with Image.open(io.BytesIO(png)) as im:
        require(
            im.mode == "L" and im.size == (512, 512) and im.format == "PNG",
            "Invalid crop.",
        )
        arr = np.asarray(im)
        require(arr.std() > 0, "Flat crop.")
        result = [arr]
        rng = np.random.default_rng([SEED, idx])
        for _ in range(VIEWS - 1):
            jittered = affine(
                im,
                angle=rng.uniform(-3, 3),
                translate=rng.integers(-8, 9, 2).tolist(),
                scale=1.0,
                shear=0,
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            )
            a = np.asarray(jittered, dtype=np.float32)
            gain = rng.uniform(0.94, 1.06)
            adjusted = ((a - 127.5) * gain + 127.5).clip(0, 255)
            adjusted[a == 0] = 0
            result.append(adjusted.round().astype("uint8"))
        return np.stack(result)


def provenance(root, d):
    return {
        "index": digest((root / "private/dev02/crop_index.csv").read_bytes()),
        "order": digest(
            d[["id", "side", "image_uid", "sha256"]].to_csv(index=False).encode()
        ),
        "weights": CHECKSUM,
        "seed": SEED,
        "shape": [len(d), VIEWS, DIM],
        "augment": "two seeded views, up to 3 degrees, 8 pixels each axis, gain 0.94 to 1.06, black background preserved",
    }


def reload_cache(root, d):
    file = root / CACHE
    meta = root / MANIFEST
    require(not file.is_symlink() and not meta.is_symlink(), "Unsafe feature file.")
    record = json.loads(meta.read_bytes())
    contents = file.read_bytes()
    require(
        record["sha256"] == digest(contents)
        and record["inputs"] == provenance(root, d),
        "Feature provenance changed.",
    )
    arr = np.load(io.BytesIO(contents), allow_pickle=False)
    require(
        arr.dtype == np.float32
        and list(arr.shape) == record["inputs"]["shape"]
        and np.isfinite(arr).all(),
        "Invalid features.",
    )
    return torch.from_numpy(arr)


@torch.inference_mode()
def run(root, device):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    d = checked_data(root)
    if (root / CACHE).exists():
        reload_cache(root, d)
        print("Verified the frozen feature cache.")
        return
    checkpoint = weights(root, False)
    net = convnext_tiny(weights=None)
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    net.classifier[-1] = nn.Identity()
    net.requires_grad_(False).eval().to(memory_format=torch.channels_last)
    norm = ConvNeXt_Tiny_Weights.IMAGENET1K_V1.transforms()
    mu = torch.tensor(norm.mean).view(1, 3, 1, 1)
    sd = torch.tensor(norm.std).view(1, 3, 1, 1)
    folder = root / "private/dev02"
    require(not (folder / "crops").is_symlink(), "Unsafe crop folder.")
    embeddings = np.empty((len(d), VIEWS, DIM), dtype=np.float32)
    batch = 4
    for start in range(0, len(d), batch):
        arrays = []
        for i in range(start, min(start + batch, len(d))):
            file = folder / d.path.iat[i]
            require(file.is_file() and not file.is_symlink(), "Missing crop.")
            png = file.read_bytes()
            require(digest(png) == d.sha256.iat[i], "Unexpected crop digest.")
            arrays.append(views(png, i))
        x = (
            torch.from_numpy(np.concatenate(arrays, axis=0)).float()[:, None, :, :]
            / 255.0
        )
        z = ((x - mu) / sd).contiguous(memory_format=torch.channels_last)
        if start == 0:
            reference = net(z[:1])
            net.to(device)
        encoded = net(z.to(device)).cpu()
        if start == 0:
            max_error = (encoded[:1] - reference).abs().max().item()
            require(max_error < 0.001, "Encoder CPU reference mismatch.")
            print(
                "CPU reference passed. Encoding", len(d), "knees on", device, flush=True
            )
        embeddings[start : start + len(arrays)] = encoded.numpy().reshape(
            len(arrays), VIEWS, DIM
        )
        if (start + batch) % 400 == 0:
            print("Encoded", start + batch, "knees.", flush=True)
    require(
        np.isfinite(embeddings).all()
        and np.all(embeddings.std(axis=-1) > 0)
        and np.unique(embeddings[:, 0], axis=0).shape[0] == len(d),
        "Feature check failed.",
    )
    buf = io.BytesIO()
    np.save(buf, embeddings, allow_pickle=False)
    data = buf.getvalue()
    meta = {
        "inputs": provenance(root, d),
        "sha256": digest(data),
        "device": device,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cpu_max_abs_diff_first_crop": max_error,
        "dtype": "float32",
    }
    publish(
        root,
        {
            CACHE: data,
            MANIFEST: (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode(),
        },
    )
    require(
        np.array_equal(reload_cache(root, d).numpy(), embeddings),
        "Cache reload failed.",
    )
    print(
        "Saved and checked",
        len(d),
        "original feature vectors and",
        len(d) * (VIEWS - 1),
        "training-only variants.",
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--device", choices=["mps", "cpu"], default="cpu")
    opts = cli.parse_args()
    run(opts.root, opts.device)
