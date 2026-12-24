"""Sufficient activations for exact last ConvNeXt projection fine-tuning."""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from .crop_approval import digest
from .development_folds import SEED, publish, require
from .encode_cohort import DIM, VIEWS, checked_data, provenance, reload_cache, views
from .image_cohort import json_bytes
from .image_development import weights

NAME = "private/dev03/tail.npy"
INFO = "private/dev03/tail.json"
WIDTH = 5 * DIM


def pretrained(root):
    model = convnext_tiny(weights=None)
    model.load_state_dict(
        torch.load(weights(root, False), map_location="cpu", weights_only=True)
    )
    return model.eval().requires_grad_(False)


class Tail(nn.Module):
    """Last 3072→768 projection, channel scales, residual addition and final norm."""

    def __init__(self, net):
        super().__init__()
        block = net.features[-1][-1]
        self.proj = block.block[5]
        self.scale = nn.Parameter(block.layer_scale.detach().reshape(-1).clone())
        self.norm = nn.LayerNorm(DIM, eps=net.classifier[0].eps)
        self.norm.load_state_dict(net.classifier[0].state_dict())
        self.requires_grad_(True)

    def forward(self, z):
        return self.norm(z[:, :DIM] + self.proj(z[:, DIM:]) * self.scale)


def prefix(net):
    return net.features[:-1], net.features[-1][:-1], net.features[-1][-1].block[:5]


def pooled(parts, z):
    pre, stage, final = parts
    skip = stage(pre(z))
    # The last linear map acts independently at each location. Average the
    # post-GELU tensor, never a pre-nonlinearity tensor. Drop path remains off.
    branch = final(skip)
    return torch.cat((skip.mean((2, 3)), branch.mean((1, 2))), dim=1)


def read(root, d):
    meta_path = root / INFO
    file = root / NAME
    require(
        not file.is_symlink() and not meta_path.is_symlink(), "Unsafe activation files."
    )
    meta = json.loads(meta_path.read_bytes())
    buf = file.read_bytes()
    require(
        digest(buf) == meta["sha256"] and meta["inputs"] == provenance(root, d),
        "Activation inputs changed.",
    )
    arr = np.load(io.BytesIO(buf), allow_pickle=False)
    require(
        arr.dtype == np.float32
        and arr.shape == (len(d), VIEWS, WIDTH)
        and np.isfinite(arr).all(),
        "Invalid activations.",
    )
    return torch.from_numpy(arr)


@torch.inference_mode()
def run(root, device):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    d = checked_data(root)
    ref = reload_cache(root, d)
    if (root / NAME).exists():
        read(root, d)
        print("Verified cached activations.")
        return
    net = pretrained(root).to(device, memory_format=torch.channels_last)
    parts = prefix(net)
    tail = Tail(net).to(device).eval()
    norm = ConvNeXt_Tiny_Weights.IMAGENET1K_V1.transforms()
    mean = torch.tensor(norm.mean).view(1, 3, 1, 1)
    sd = torch.tensor(norm.std).view(1, 3, 1, 1)
    data = torch.empty(len(d), VIEWS, WIDTH)
    batch = 4
    mx = 0.0
    base = root / "private/dev02"
    require(not (base / "crops").is_symlink(), "Invalid crop folder.")
    for start in range(0, len(d), batch):
        group = []
        for i in range(start, min(start + batch, len(d))):
            f = base / d.path.iat[i]
            require(not f.is_symlink(), "Invalid crop path.")
            blob = f.read_bytes()
            require(digest(blob) == d.sha256.iat[i], "Modified crop.")
            group.append(views(blob, i))
        x = torch.from_numpy(np.concatenate(group)).float()[:, None, :, :] / 255.0
        z = ((x - mean) / sd).contiguous(memory_format=torch.channels_last)
        v = pooled(parts, z.to(device))
        pred = tail(v).cpu().reshape(-1, VIEWS, DIM)
        err = (pred - ref[start : start + len(group)]).abs().max().item()
        mx = max(mx, err)
        require(
            np.isfinite(err) and err < 0.002, "Frozen feature reconstruction failed."
        )
        data[start : start + len(group)] = v.cpu().reshape(-1, VIEWS, WIDTH)
        if start == 0 or (start + batch) % 400 == 0:
            print(
                "Matched frozen features through",
                start + len(group),
                "knees. Max error",
                f"{mx:.2g}",
                flush=True,
            )
    stream = io.BytesIO()
    np.save(stream, data.numpy(), allow_pickle=False)
    buf = stream.getvalue()
    meta = {
        "sha256": digest(buf),
        "inputs": provenance(root, d),
        "max_error": mx,
        "device": device,
        "torch": torch.__version__,
    }
    publish(root, {NAME: buf, INFO: json_bytes(meta)})
    require(torch.equal(read(root, d), data), "Activation replay error.")
    print("Checked pooled activations for", len(d) * VIEWS, "views.")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    options = parser.parse_args()
    run(options.root, options.device)
