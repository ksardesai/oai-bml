"""Image training rehearsal on the preselected reviewed subset. No clinical sign-off."""

import argparse
import hashlib
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from .crop_pilot import selected
from .development import development_data
from .development_folds import SEED, publish, require

CHECKSUM = "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d"
EPOCHS = 12
RATE = 1e-3


def weights(root, download):
    spec = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
    dest = root / "tools/torch/hub/checkpoints" / Path(spec.url).name
    if not dest.exists() and download:
        dest.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        torch.hub.download_url_to_file(
            spec.url, str(dest), hash_prefix=CHECKSUM, progress=False
        )
    require(
        dest.is_file()
        and not dest.is_symlink()
        and hashlib.sha256(dest.read_bytes()).hexdigest() == CHECKSUM,
        "Expected verified ConvNeXt-Tiny weights. Use --fetch-weights to retrieve a missing checkpoint.",
    )
    return dest


def eligible_for_rehearsal(d, root):
    base = root / "private/dev01"
    crop = pd.read_csv(
        base / "crop_index.csv", keep_default_na=False, dtype={"id": str}
    )
    expected = {
        (r["id"], s, r["review_code"])
        for _, r, sides, _ in selected(root)
        for s in sides
    }
    require(
        len(expected) == len(crop) == len(crop.path.unique())
        and set(crop[["id", "side", "review_code"]].itertuples(index=False, name=None))
        == expected
        and crop.flipped.eq(crop.side.eq("L")).all(),
        "Check private crop links and orientation.",
    )
    study = d.merge(
        crop, on=["id", "side"], validate="one_to_one", suffixes=("_source", "")
    )
    require(len(study) == len(crop), "Missing study sides.")
    # A blank algorithmic flag is an engineering filter only. Never change PA or native status.
    trial = study[study["flags"].eq("")].copy().reset_index(drop=True)
    require(len(trial) > 0, "No unflagged pilot crops.")
    return trial


def pilot_folds(trial):
    # Merge adjacent blocks for the rehearsal only when an entire class is absent.
    fold = trial.outer.to_numpy(copy=True)
    while True:
        blocks = np.unique(fold)
        require(len(blocks) >= 2, "Insufficient pilot folds.")
        incomplete = [
            g for g in blocks if trial.loc[fold == g, "positive"].nunique() < 2
        ]
        if not incomplete:
            break
        block = incomplete[0]
        j = list(blocks).index(block)
        fold[fold == block] = blocks[j + 1 if j < len(blocks) - 1 else j - 1]
    for g in blocks:
        for k in ("id", "image_uid", "review_code"):
            require(
                set(trial.loc[fold == g, k]).isdisjoint(trial.loc[fold != g, k]),
                "Grouped split failure.",
            )
    return fold


def pixels(root, path):
    base = root / "private/dev01"
    file = base / path
    require(
        not file.is_symlink()
        and file.parent == base / "crops"
        and not file.parent.is_symlink()
        and file.suffix == ".png",
        "Unsafe crop reference.",
    )
    with Image.open(file) as im:
        require(
            im.size == (512, 512) and im.mode == "L",
            "Unexpected crop dimensions or mode.",
        )
        arr = np.array(im, dtype=np.float32) / 255.0
    require(arr.std() > 0 and np.isfinite(arr).all(), "Invalid grayscale range.")
    return torch.from_numpy(arr).expand(3, -1, -1)


@torch.no_grad()
def encode(root, paths, checkpoint):
    net = convnext_tiny(weights=None)
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    net.classifier[-1] = nn.Identity()
    net.requires_grad_(False).eval()
    net.to(memory_format=torch.channels_last)
    norm = ConvNeXt_Tiny_Weights.IMAGENET1K_V1.transforms()
    mean = torch.tensor(norm.mean).view(1, 3, 1, 1)
    sd = torch.tensor(norm.std).view(1, 3, 1, 1)
    batches = []
    for start in range(0, len(paths), 4):
        x = torch.stack([pixels(root, f) for f in paths[start : start + 4]])
        batches.append(
            net(((x - mean) / sd).contiguous(memory_format=torch.channels_last))
        )
    features = torch.cat(batches)
    require(
        features.shape == (len(paths), 768) and torch.isfinite(features).all().item(),
        "Feature extraction failed.",
    )
    return features


class Heads(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(dim, 32), nn.GELU(), nn.Dropout(0.2))
        self.lesion = nn.Linear(32, 1)
        self.grade = nn.Linear(32, 5)

    def forward(self, x):
        z = self.shared(x)
        return self.lesion(z).flatten(), self.grade(z)


def train_head(x, y, kl, auxiliary, seed):
    # Targets for held-out knees are never passed to this function.
    torch.manual_seed(seed)
    model = Heads(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=1e-4)
    log = []
    for epoch in range(EPOCHS):
        opt.zero_grad(set_to_none=True)
        logits, grades = model(x)
        lesion = nn.functional.binary_cross_entropy_with_logits(logits, y)
        loss = lesion + nn.functional.cross_entropy(grades, kl) if auxiliary else lesion
        require(torch.isfinite(loss).item(), "Nonfinite optimization loss.")
        loss.backward()
        require(
            sum(p.grad.abs().sum().item() for p in model.shared.parameters()) > 0,
            "No shared gradient.",
        )
        opt.step()
        log.append(
            {"epoch": epoch + 1, "train_loss": loss.item(), "bml_loss": lesion.item()}
        )
    return model.eval(), log


def run(root, download=False):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    checkpoint = weights(root, download)
    d = eligible_for_rehearsal(development_data(root), root)
    d["pilot_group"] = pilot_folds(d)
    print(
        "Verified rehearsal subset:",
        len(d),
        "knees,",
        d.id.nunique(),
        "participants,",
        d.pilot_group.nunique(),
        "test blocks.",
        flush=True,
    )
    x = encode(root, d.path.to_list(), checkpoint)
    y = torch.tensor(d.positive.to_numpy(), dtype=torch.float32)
    kl = torch.tensor(d.kl.to_numpy(), dtype=torch.long)
    log = []
    model_files = {}
    for name in ("bml_only", "joint"):
        oof = np.full(len(d), np.nan)
        for group in sorted(d.pilot_group.unique()):
            test = d.pilot_group.eq(group).to_numpy()
            model, record = train_head(
                x[~test], y[~test], kl[~test], name == "joint", SEED + int(group)
            )
            with torch.no_grad():
                prob = model(x[test])[0].sigmoid().numpy()
            oof[test] = prob
            stream = io.BytesIO()
            torch.save(model.state_dict(), stream)
            # Verify that the private checkpoint reproduces held-out inference.
            restored = Heads(x.shape[1]).eval()
            restored.load_state_dict(
                torch.load(
                    io.BytesIO(stream.getvalue()), map_location="cpu", weights_only=True
                )
            )
            with torch.no_grad():
                require(
                    np.array_equal(prob, restored(x[test])[0].sigmoid().numpy()),
                    "Checkpoint mismatch.",
                )
            model_files[f"private/dev01/pilot_{name}_{group}.pt"] = stream.getvalue()
            log.extend(
                {
                    "head": name,
                    "group": group,
                    "train_knees": int((~test).sum()),
                    "test_knees": int(test.sum()),
                    **r,
                }
                for r in record
            )
        require(
            np.isfinite(oof).all() and ((oof > 0) & (oof < 1)).all(),
            "Incomplete pilot probabilities.",
        )
        d[name] = oof
    counts = d.groupby("pilot_group")["outer"].unique()
    mapping = ", ".join("+".join(map(str, sorted(x))) for x in counts)
    report = f"""# Image model training rehearsal

**Engineering test only.** The workflow trained a BML classifier and a second version with auxiliary KL supervision. This small, selected subset cannot establish image performance or the benefit of adding KL supervision.

- The [crop check](crops.md) started from 63 preselected knees on the first 50 reviewed films. The rehearsal set aside {63 - len(d)} crops with automatic warnings and used {len(d)} crops from {d.id.nunique()} people, including {d.positive.sum()} positive knees. None of these crops has crop-level visual sign-off.
- A frozen ImageNet ConvNeXt-Tiny encoded 512 × 512 masked grayscale crops replicated over three channels. Only normalized pixels entered the encoder. Grade was a training target in the joint version, never an input. The shared 32-unit layer and output layers were trained locally. No backbone fine-tuning, augmentation, tuning or early stopping.
- Fixed {EPOCHS} full-batch AdamW updates per fit, learning rate {RATE}, weight decay 0.0001 and dropout 0.2. Matched initialization for both versions. BML uses binary cross-entropy. The joint version adds equal-weight five-class KL cross-entropy. The outer assignment supplies the seed offset from {SEED}.
- One original test block lacked a positive knee after restricting to the pilot. The rehearsal used {len(counts)} disjoint blocks of original folds ({mapping}). The full study retains all five folds. Every fit had both classes and no patient or film overlap.
- Both versions produced one held-out probability per crop. Reopening all {len(model_files)} checkpoints reproduced those probabilities. Private predictions and weights stay local. The pilot is excluded from any confirmatory comparison. [Training traces](pilot_training.csv) describe optimization only.

Next, inspect joint placement, retained markers and knee margins in the [local crop review](../../private/dev01/crop_review.html). Refine the localizer without using outcomes. Use the same study knees and the original grouped folds for the subsequent test of the added value of pixels.

PyTorch {torch.__version__} and torchvision {torchvision.__version__}. Public weight SHA-256 `{CHECKSUM}`.
"""
    result = d[
        ["id", "side", "outer", "pilot_group", "positive", "bml_only", "joint"]
    ].to_csv(index=False)
    publish(
        root,
        {
            **model_files,
            "private/dev01/pilot_oof.csv": result.encode(),
            "outputs/dev01/pilot_training.csv": pd.DataFrame(log)
            .to_csv(index=False)
            .encode(),
            "outputs/dev01/image_pilot.md": report.encode(),
        },
    )
    print("Training and checkpoint checks passed.")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--fetch-weights", action="store_true")
    args = cli.parse_args()
    run(args.root, args.fetch_weights)
