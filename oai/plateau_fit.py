"""Matched whole-knee and medial tibial experiments at two fine-tuning depths."""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from . import extra_knees, medial_labels, multitask, tune_cache
from . import plateau_cache as cache
from .crop_approval import digest
from .development import predict
from .development_folds import INNER, OUTER, SEED, publish, require, verify
from .encode_cohort import checked_data
from .image_cohort import BATCH, RATE, calibrate, choose, json_bytes
from .multitask import COLS, FOLD_KEYS, TARGETS, Model, MultiHead, objective
from .tune_model import LR, LR_HEAD, WARM

STEPS = 8
SCALE = 128.0
ARM_NAMES = tuple(f"{a}_{b}" for a in cache.AREAS for b in ("shallow", "deep"))
PREFIX = cache.FOLDER + "/"


class FullTail(tune_cache.Tail):
    """Execute the whole spatial residual block with stochastic depth disabled."""

    def __init__(self, net):
        super().__init__(net)
        block = net.features[-1][-1].block
        self.dw = block[0]
        self.pre = block[2]
        self.expand = block[3]
        self.requires_grad_(True)

    def forward(self, x):
        skip = x.mean((1, 2))
        b = self.dw(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        b = F.gelu(self.expand(self.pre(b))).mean((1, 2))
        return self.norm(skip + self.proj(b) * self.scale)


def population(root, listing):
    base = checked_data(root)
    extra, _ = extra_knees.checked(root, base)
    full = medial_labels.labels(root, base)
    require(
        full.to_csv(index=False).encode()
        == (root / medial_labels.REFERENCE).read_bytes(),
        "Different medial reference.",
    )
    known = full.dominant.notna()
    keys = ["id", "side", "outer", *(f"inner{i}" for i in OUTER)]
    folds = pd.read_csv(root / f"private/dev03/s{SEED}/folds.csv", dtype={"id": str})
    require(base[keys].equals(folds), "Original split differs.")
    verify(base, folds)
    d = base[[*keys, "kl", "image_uid"]].copy()
    d["scored"] = known
    for t in TARGETS:
        f = base.loc[known].copy().reset_index(drop=True)
        f["positive"] = full.loc[known, t].to_numpy(bool)
        verify(f, f[keys])
        d[t] = -1
        d.loc[known, t] = full.loc[known, t].to_numpy(int)
    require(
        (
            len(f),
            f.id.nunique(),
            d.loc[known, "size"].sum(),
            d.loc[known, "dominant"].sum(),
        )
        == (1981, 1727, 245, 182),
        "Unexpected regional cohort.",
    )
    link = d[["id", "image_uid", *keys[2:]]].drop_duplicates()
    added = extra[extra_knees.COLS].merge(
        link, on=["id", "image_uid"], how="left", sort=False, validate="one_to_one"
    )
    added = added.assign(size=-1, dominant=-1, scored=False)
    d = pd.concat([d, added[list(d)]], ignore_index=True)
    require(
        len(d) == 2607
        and d[cache.KEYS].equals(listing[cache.KEYS])
        and d.loc[~d.scored, list(TARGETS)].eq(-1).all().all(),
        "Unaligned or unmasked training cases.",
    )
    multitask.validate_folds(d, folds.loc[known].reset_index(drop=True))
    return d


@torch.no_grad()
def logits(net, x, indices, device):
    net.eval()
    result = []
    for b in range(0, len(indices), 32):
        group = indices[b : b + 32]
        data = x[group, 0].to(device)
        result.append(net(data).float().cpu())
    scores = torch.cat(result).numpy().astype(float)
    require(
        scores.shape == (len(indices), 7) and np.isfinite(scores).all(),
        "Invalid held-out scores.",
    )
    return scores


def optimize(tail, orig, x, train, y, grade, seed, epochs, device, valid=None):
    """Train only on specified rows. Only inputs are used for held-out scoring."""
    require(
        len(train) == len(grade) == len(y)
        and np.unique(train).size == len(train)
        and y.shape == (len(train), 2)
        and np.isin(y, [-1, 0, 1]).all()
        and np.array_equal(y[:, 0] == -1, y[:, 1] == -1)
        and (y[:, 0] >= y[:, 1]).all()
        and (y == 0).any(axis=0).all()
        and (y == 1).any(axis=0).all()
        and np.isin(grade, range(5)).all()
        and (valid is None or len(np.intersect1d(valid, train)) == 0),
        "Invalid optimization rows.",
    )
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 10_000)
    head = MultiHead()
    targets = torch.as_tensor(y, dtype=torch.float32)
    levels = torch.as_tensor(grade, dtype=torch.long)
    indices = torch.as_tensor(train, dtype=torch.long)

    def step(net, opt, data, where):
        net.train()
        order = torch.randperm(len(train), generator=rng)
        view = torch.randint(cache.VIEWS, (len(train),), generator=rng)
        # Load just one view of each training example into GPU memory each epoch.
        xx = data[indices[order], view].to(where)
        yy = targets[order].to(where)
        gg = levels[order].to(where)
        mixed = where == "mps"
        scale = SCALE if mixed else 1.0
        for b in range(0, len(train), BATCH):
            s = slice(b, b + BATCH)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=where, dtype=torch.float16, enabled=mixed):
                out = net(xx[s])
            loss = objective(out.float(), yy[s], gg[s], True)
            (loss * scale).backward()
            if mixed:
                torch._foreach_mul_(
                    [p.grad for p in net.parameters() if p.grad is not None],
                    1.0 / scale,
                )
            opt.step()

    opt = torch.optim.AdamW(head.parameters(), lr=RATE, weight_decay=1e-4, foreach=True)
    for _ in range(WARM):
        step(head, opt, orig, "cpu")
    net = Model(tail, head).to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        [
            {"params": net.tail.parameters(), "lr": LR},
            {"params": net.head.parameters(), "lr": LR_HEAD},
        ],
        weight_decay=1e-4,
        fused=device == "mps",
    )
    torch.manual_seed(seed + 20_000)
    path = []
    for _ in range(epochs):
        step(net, opt, x, device)
        if valid is not None:
            path.append(logits(net, x, valid, device)[:, :2])
    net = net.cpu().eval()
    require(
        all(torch.isfinite(p).all().item() for p in net.parameters()),
        "Nonfinite parameters.",
    )
    shifts = {
        k: float((v.detach() - tail.state_dict()[k]).abs().max())
        for k, v in net.tail.named_parameters()
        if k.endswith("weight") or k == "scale"
    }
    require(
        all(0 < delta < 1 for delta in shifts.values()),
        "Trainable layer failed to update.",
    )
    return net, np.asarray(path), shifts


def fit(tail, original, x, d, i, device):
    require(d.outer.ne(i).all() and d.index.is_unique, "Outer test row in training.")
    inner = d[f"inner{i}"]
    train = d.index.to_numpy()
    known = d[d.scored]
    y = known[list(TARGETS)].to_numpy(int)
    for k in ["id", "image_uid"]:
        require(d.groupby(k)[f"inner{i}"].nunique().eq(1).all(), "Inner leakage.")
    require(
        set(inner) == set(INNER)
        and known[list(TARGETS)].isin([0, 1]).all().all()
        and d.loc[~d.scored, list(TARGETS)].eq(-1).all().all(),
        "Invalid outcome mask.",
    )
    rng_seed = SEED + 100 * i
    curves = np.full((STEPS, len(known), 2), np.nan)
    for j in INNER:
        fitting = d.loc[inner.ne(j)]
        test = known[f"inner{i}"].eq(j).to_numpy()
        require(
            (y[test] == 1).any(axis=0).all() and (y[test] == 0).any(axis=0).all(),
            "Single-class inner validation.",
        )
        _, trace, _ = optimize(
            tail,
            original,
            x,
            fitting.index.to_numpy(),
            fitting[list(TARGETS)].to_numpy(int),
            fitting.kl.to_numpy(int),
            rng_seed + j + 10,
            STEPS,
            device,
            known.index.to_numpy()[test],
        )
        curves[:, test, :] = trace
    require(np.isfinite(curves).all(), "Missing inner predictions.")
    epoch, losses = choose(y, curves)
    held = known[["id", "side"]].copy()
    held["inner"] = known[f"inner{i}"]
    book = {
        "fold": i,
        "seed": rng_seed,
        "epoch": epoch,
        "losses": losses,
        "cal": {},
        "cut": {},
    }
    for k, t in enumerate(TARGETS):
        held[t] = curves[epoch - 1, :, k]
        book["cal"][t], book["cut"][t] = calibrate(y[:, k], held[t].to_numpy())
    final, _, book["changes"] = optimize(
        tail,
        original,
        x,
        train,
        d[list(TARGETS)].to_numpy(int),
        d.kl.to_numpy(int),
        rng_seed + 20,
        epoch,
        device,
    )
    stream = io.BytesIO()
    torch.save(final.state_dict(), stream)
    return book, stream.getvalue(), held.to_csv(index=False).encode(), final


def restore(tail, x, d, i, book, buf, held_bytes):
    model = Model(tail, MultiHead())
    model.load_state_dict(
        torch.load(io.BytesIO(buf), map_location="cpu", weights_only=True)
    )
    training = d.loc[d.scored & d.outer.ne(i)]
    test = d.loc[d.scored & d.outer.eq(i)]
    held = pd.read_csv(
        io.BytesIO(held_bytes), dtype={"id": str}, float_precision="round_trip"
    )
    key = training[["id", "side", f"inner{i}"]].rename(columns={f"inner{i}": "inner"})
    require(
        key.reset_index(drop=True).equals(held[list(key)]), "Changed inner assignments."
    )
    raw = logits(model, x, test.index.to_numpy(), "cpu")
    result = test[COLS].copy()
    for k, t in enumerate(TARGETS):
        state, cut = calibrate(training[t].to_numpy(int), held[t].to_numpy())
        require(
            np.isclose(book["cut"][t], cut)
            and all(np.allclose(state[q], v) for q, v in book["cal"][t].items()),
            "Calibration mismatch.",
        )
        p = predict(book["cal"][t], raw[:, [k]])
        result["p_" + t] = p
        result["call_" + t] = p >= book["cut"][t]
    result[[f"p_kl{z}" for z in range(5)]] = softmax(raw[:, 2:], axis=1)
    return raw, result


def run_arm(root, d, area, depth, device, verify_only):
    arm = area + "_" + depth
    require(arm in ARM_NAMES, "Unknown training arm.")
    spatial, pooled, orig = cache.read(root, cache.source(root, area), area)
    deep = depth == "deep"
    net = tune_cache.pretrained(root)
    tail = FullTail(net) if deep else tune_cache.Tail(net)
    x = spatial if deep else pooled
    prefix = PREFIX + arm
    folds = PREFIX + "folds.csv"
    fold_data = d[FOLD_KEYS].to_csv(index=False).encode()
    if not verify_only and not (root / folds).exists():
        publish(root, {folds: fold_data})
    require((root / folds).read_bytes() == fold_data, "Training partition corruption.")
    provenance = {
        "arm": arm,
        "device": device,
        "seed": SEED,
        "torch": torch.__version__,
        "crop": area,
        "depth": depth,
        "batch": BATCH,
        "warm": WARM,
        "steps": STEPS,
        "weights": cache.CHECKSUM,
        "lr": [LR, LR_HEAD],
        "loss_scale": SCALE if device == "mps" else 1,
        "folds": digest(fold_data),
        "targets": digest(d[list(TARGETS)].to_csv(index=False).encode()),
        "encodings": digest((root / (PREFIX + area + ".json")).read_bytes()),
        "source": digest((root / medial_labels.REFERENCE).read_bytes()),
        "code": digest(Path(__file__).read_bytes()),
        "tail_parameters": sum(p.numel() for p in tail.parameters() if p.requires_grad),
    }
    outputs = []
    logs = []
    print(
        "Running",
        arm,
        "trainable backbone parameters",
        provenance["tail_parameters"],
        flush=True,
    )
    for i in OUTER:
        name = prefix + "_" + str(i)
        manifest = root / (name + ".json")
        expected = None
        test = d.outer.eq(i)
        require(test.equals(d[f"inner{i}"].eq(0)), "Bad test mask.")
        if not manifest.exists():
            require(not verify_only, "Missing regional checkpoint.")
            book, buf, inner, model = fit(tail, orig, x, d.loc[~test], i, device)
            expected = logits(model, x, d.index[test & d.scored].to_numpy(), "cpu")
            book.update(
                provenance=provenance,
                checkpoint=digest(buf),
                inner_digest=digest(inner),
            )
            publish(
                root,
                {
                    name + ".pt": buf,
                    name + "_inner.csv": inner,
                    name + ".json": json_bytes(book),
                },
            )
        require(
            all(
                not (root / (name + ext)).is_symlink()
                for ext in (".pt", ".json", "_inner.csv")
            ),
            "Unsafe checkpoint.",
        )
        book = json.loads(manifest.read_bytes())
        buf = (root / (name + ".pt")).read_bytes()
        inner = (root / (name + "_inner.csv")).read_bytes()
        require(
            book["fold"] == i
            and book["provenance"] == provenance
            and book["checkpoint"] == digest(buf)
            and book["inner_digest"] == digest(inner),
            "Changed checkpoint.",
        )
        raw, result = restore(tail, x, d, i, book, buf, inner)
        require(
            expected is None or np.allclose(raw, expected, rtol=1e-5, atol=1e-5),
            "Full model disagrees with restored scores.",
        )
        outputs.append(result)
        logs.append(
            {
                "fold": i,
                "arm": arm,
                "epoch": book["epoch"],
                "device": device,
                "training": int((~test).sum()),
                "kl_only": int((~test & ~d.scored).sum()),
                "testing": len(result),
                "params": provenance["tail_parameters"],
                **book["changes"],
            }
        )
        print("Verified", arm, "outer fold", i, "epoch", book["epoch"], flush=True)
    final = pd.concat(outputs).sort_index()
    require(final[COLS].equals(d.loc[d.scored, COLS]), "Incomplete comparison scores.")
    files = {
        prefix + ".csv": final.to_csv(index=False).encode(),
        f"outputs/dev07/training_{arm}.csv": pd.DataFrame(logs)
        .to_csv(index=False)
        .encode(),
    }
    if not verify_only:
        publish(root, files)
    require(
        all((root / k).read_bytes() == v for k, v in files.items()),
        "Score replay failure.",
    )


def run(root, arms, device, verify_only):
    torch.set_num_threads(1)
    listing = cache.source(root, "whole")
    d = population(root, listing)
    for arm in arms:
        area, depth = arm.split("_")
        run_arm(root, d, area, depth, device, verify_only)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--device", choices=["cpu", "mps"], required=True)
    cli.add_argument("--arms", nargs="+", choices=ARM_NAMES, default=ARM_NAMES)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        run(args.root, args.arms, args.device, args.verify)
