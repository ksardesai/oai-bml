"""Leakage-controlled BML fine-tuning of pretrained ConvNeXt final projection."""

import argparse
import copy
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from . import tune_cache
from .crop_approval import digest
from .development import ALPHAS, features, fit, predict
from .development_folds import INNER, OUTER, SEED, publish, require, verify
from .encode_cohort import checked_data, reload_cache
from .image_cohort import (
    BATCH,
    KEYS,
    calibrate,
    check_inner,
    choose,
    heads,
    json_bytes,
    linear,
    loss,
    stack,
)
from .image_development import Heads
from .repeat_folds import SEEDS, partitions

WARM = 12
STEPS = 13
FIXED = 6
LR = 1e-5
LR_HEAD = 1e-4


def build(tail, head=None):
    if head is None:
        head = Heads(768)
    return nn.Sequential(copy.deepcopy(tail), head.shared, head.lesion)


@torch.no_grad()
def score(model, z):
    return model.eval()(z).view(-1).cpu().numpy().astype(float)


def train_tail(tail, original, x, y, valid, seed, epochs, device, trace):
    """Warm up the BML head only. Reset AdamW to train the pretrained tail and head."""
    require(
        len(x) == len(y) == len(original) and len(np.unique(y)) == 2,
        "Invalid training subset.",
    )
    # Warm-up sees training features only. No grade target in this arm.
    _, head = heads(
        original,
        y,
        np.zeros(len(y), dtype=int),
        original[:1, 0],
        seed,
        False,
        WARM,
        trace=False,
    )
    model = build(tail, head).to(device)
    torch.manual_seed(seed + 20_000)
    opt = torch.optim.AdamW(
        [
            {"params": model[0].parameters(), "lr": LR},
            {
                "params": list(model[1].parameters()) + list(model[2].parameters()),
                "lr": LR_HEAD,
            },
        ],
        weight_decay=1e-4,
        fused=(device == "mps"),
    )
    generator = torch.Generator().manual_seed(seed + 10_000)
    # Continue the same minibatch order and view choices as the frozen comparator.
    for _ in range(WARM):
        torch.randperm(len(y), generator=generator)
        torch.randint(x.shape[1], (len(y),), generator=generator)
    ylabel = torch.as_tensor(y, dtype=torch.float32)
    scores = []
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(y), generator=generator)
        view = torch.randint(x.shape[1], (len(y),), generator=generator)
        xx = x[order, view].to(device)
        yy = ylabel[order].to(device)
        for b in range(0, len(y), BATCH):
            opt.zero_grad(set_to_none=True)
            z = model(xx[b : b + BATCH]).view(-1)
            obj = F.binary_cross_entropy_with_logits(z, yy[b : b + BATCH])
            obj.backward()
            opt.step()
        if trace:
            scores.append(score(model.cpu() if device == "cpu" else model, valid))
    model = model.cpu().eval()
    change = float(
        (model[0].proj.weight.detach() - tail.proj.weight.detach()).abs().max()
    )
    require(0 < change < 1 and np.isfinite(scores).all(), "Invalid parameter update.")
    return np.asarray(scores), model, change


def inner_paths(tail, original, x, y, labels, seed, device):
    paths = np.full((3, STEPS, len(y)), np.nan)
    pairs = np.full((STEPS, len(y)), np.nan)
    for j in INNER:
        one = labels == j
        for train, offset, output in [(one, j, paths[j - 1]), (~one, j + 10, pairs)]:
            output[:, ~train] = train_tail(
                tail,
                original[train],
                x[train],
                y[train],
                x[~train, 0].to(device),
                seed + offset,
                STEPS,
                device,
                True,
            )[0]
    return paths, pairs


def select(paths, pairs, labels, clinical, y):
    """For held-out j, choose epochs and train the stack using only the other two blocks."""
    cross = np.full(len(y), np.nan)
    preds = np.full((len(ALPHAS), len(y)), np.nan)
    logs = []
    for j in INNER:
        val = labels == j
        train = ~val
        smaller = paths[[h - 1 for h in INNER if h != j]][:, :, train]
        require(
            (np.isfinite(smaller).sum(axis=0) == 1).all(), "Secondary cross-fit failed."
        )
        curve = np.nansum(smaller, axis=0)
        epoch, losses = choose(y[train], curve)
        cross[val] = pairs[epoch - 1, val]
        a = stack(clinical[train], curve[FIXED - 1])
        b = stack(clinical[val], cross[val])
        for i, alpha in enumerate(ALPHAS):
            preds[i, val] = linear(fit(a, y[train], alpha, continuous=3), b)
        logs.append({"inner": j, "epoch": epoch, "losses": losses})
    require(
        np.isfinite(cross).all() and np.isfinite(preds).all(),
        "Missing inner predictions.",
    )
    epoch, losses = choose(y, pairs)
    logs.append({"inner": 0, "epoch": epoch, "losses": losses})
    ridge_loss = [loss(y, s) for s in preds]
    best = int(np.argmin(ridge_loss))
    return cross, preds[best], ALPHAS[best], epoch, logs, ridge_loss


def train(tail, original, x, d, i, device):
    labels = d[f"inner{i}"].to_numpy()
    y = d.positive.to_numpy(int)
    check_inner(labels, d.id.to_numpy(), d.image_uid.to_numpy(), y)
    clinical = features(d, "B").to_numpy(float)
    seed = SEED + 100 * i
    one, two = inner_paths(tail, original, x, y, labels, seed, device)
    c, s, alpha, epoch, history, losses = select(one, two, labels, clinical, y)
    state = fit(stack(clinical, c), y, alpha, continuous=3)
    ccal, ct = calibrate(y, c)
    scal, st = calibrate(y, s)
    _, model, change = train_tail(
        tail, original, x, y, None, seed + 20, epoch, device, False
    )
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    book = {
        "fold": i,
        "seed": seed,
        "epoch": epoch,
        "stack": state,
        "T_cal": ccal,
        "U_cal": scal,
        "T_cut": ct,
        "U_cut": st,
        "max_projection_change": change,
        "selection": history,
        "stack_losses": losses,
    }
    inner = d[["id", "side"]].copy()
    inner["inner"] = labels
    inner["image_logit"] = c
    inner["stack_logit"] = s
    return book, stream.getvalue(), inner, model


def fold_results(tail, checkpoint, book, x, d):
    model = build(tail)
    model.load_state_dict(
        torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)
    )
    raw = score(model, x)
    combo = linear(book["stack"], stack(features(d, "B").to_numpy(float), raw))
    out = d[KEYS].copy()
    for key, z in (("T", raw), ("U", combo)):
        p = predict(book[key + "_cal"], z[:, None])
        require(
            np.isfinite(p).all() and ((p > 0) & (p < 1)).all(), "Invalid probability."
        )
        out[key] = p
        out["call_" + key] = p >= book[key + "_cut"]
    return raw, out


def loaded(root, d, seed):
    prefix = f"private/dev03/s{seed}/"
    path = root / prefix / "folds.csv"
    require(
        not path.is_symlink() and not path.parent.is_symlink(), "Unsafe fold input."
    )
    folds = pd.read_csv(path, dtype={"id": str})
    verify(d, folds)
    require(folds.equals(partitions(d, seed)), "Changed split.")
    data = d.copy()
    data[folds.columns] = folds
    return prefix, data


def fit_seed(root, base, seed, tail, original, x, device, replay):
    prefix, d = loaded(root, base, seed)
    provenance = {
        "folds": digest((root / prefix / "folds.csv").read_bytes()),
        "tail": digest((root / tune_cache.INFO).read_bytes()),
        "paired": digest((root / "private/baseline04/paired.csv").read_bytes()),
        "seed": seed,
        "warm": WARM,
        "steps": STEPS,
        "fixed": FIXED,
        "lr": LR,
        "lr_head": LR_HEAD,
        "batch": BATCH,
        "device": device,
        "torch": torch.__version__,
        "alpha": list(ALPHAS),
    }
    parts = []
    logs = []
    for i in OUTER:
        name = prefix + f"tune_{i}"
        manifest = root / (name + ".json")
        test = d.outer.eq(i).to_numpy()
        require(
            np.array_equal(test, d[f"inner{i}"].eq(0).to_numpy()), "Invalid inner mask."
        )
        expected = None
        if not manifest.exists():
            require(not replay, "Missing tuned fold.")
            book, buf, inner, model = train(
                tail, original[~test], x[~test], d[~test], i, device
            )
            expected = score(model, x[test, 0])
            data = inner.to_csv(index=False).encode()
            book.update(
                provenance=provenance, checkpoint=digest(buf), inner_digest=digest(data)
            )
            publish(
                root,
                {
                    name + ".pt": buf,
                    name + "_inner.csv": data,
                    name + ".json": json_bytes(book),
                },
            )
        book = json.loads(manifest.read_bytes())
        buf = (root / (name + ".pt")).read_bytes()
        inner_bytes = (root / (name + "_inner.csv")).read_bytes()
        require(
            book["fold"] == i
            and book["provenance"] == provenance
            and book["checkpoint"] == digest(buf)
            and book["inner_digest"] == digest(inner_bytes),
            "Checkpoint provenance mismatch.",
        )
        raw, out = fold_results(tail, buf, book, x[test, 0], d[test])
        if expected is not None:
            require(np.array_equal(raw, expected), "Checkpoint replay failed.")
        parts.append(out)
        logs.append(
            {
                "split_seed": seed,
                "fold": i,
                "warmup": WARM,
                "tuning_epochs": book["epoch"],
                "stack_alpha": book["stack"]["alpha"],
                "max_projection_change": book["max_projection_change"],
                "T_cut": book["T_cut"],
                "U_cut": book["U_cut"],
            }
        )
        print(
            "Verified tuned predictions",
            seed,
            "fold",
            i,
            "tuning epochs",
            book["epoch"],
            flush=True,
        )
    final = pd.concat(parts).sort_index()
    require(final[KEYS].equals(d[KEYS]), "Incomplete outer predictions.")
    files = {
        prefix + "tune.csv": final.to_csv(index=False).encode(),
        f"outputs/dev03/tune_{seed}.csv": pd.DataFrame(logs)
        .to_csv(index=False)
        .encode(),
    }
    if not replay:
        publish(root, files)
    require(
        all((root / k).read_bytes() == v for k, v in files.items()),
        "Saved predictions changed.",
    )


def run(root, device, replay):
    torch.set_num_threads(1)
    base = checked_data(root)
    original = reload_cache(root, base)
    x = tune_cache.read(root, base)
    tail = tune_cache.Tail(tune_cache.pretrained(root)).eval()
    for seed in SEEDS:
        fit_seed(root, base, seed, tail, original, x, device, replay)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--verify", action="store_true")
    opts = parser.parse_args()
    with threadpool_limits(limits=1):
        run(opts.root, opts.device, opts.verify)
