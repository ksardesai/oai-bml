"""Paired medial tibial and femoral features with a shared trainable ConvNeXt tail."""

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

from . import multitask_audit as audit
from . import plateau_cache as cache
from . import regional_fit as basefit
from . import regional_labels, tune_cache
from .crop_approval import digest
from .development import predict
from .development_folds import INNER, OUTER, SEED, publish, require
from .image_cohort import BATCH, RATE, calibrate, choose, json_bytes
from .multitask import COLS, FOLD_KEYS, TARGETS, Model, MultiHead, objective
from .plateau_fit import SCALE, STEPS, logits
from .tune_model import LR, LR_HEAD, WARM

VIEWS = {"fusion": ("mt", "mf"), "tibia": ("mt",), "femur": ("mf",)}
REGIONS = ("mt", "mf", "joint")
SCHEMES = basefit.SCHEMES
DIM = cache.DIM


class PairedTail(tune_cache.Tail):
    """Shared projection and normalization, then ordered feature concatenation."""

    def forward(self, z):
        h = super().forward(z.reshape(-1, tune_cache.WIDTH))
        return h.reshape(z.shape[0], 2 * DIM)


def reference(root, region):
    if region == "joint":
        from . import medial_joint

        return medial_joint.read(root)
    require(region in REGIONS, "Unknown medial endpoint.")
    return regional_labels.read(root, region)


def align(frames, model):
    keys = cache.KEYS
    for d, x, h, _ in frames:
        require(
            len(d) > 0
            and not d.duplicated(basefit.KEY).any()
            and d[keys].equals(frames[0][0][keys])
            and x.shape == (len(d), cache.VIEWS, tune_cache.WIDTH)
            and h.shape == (len(d), cache.VIEWS, DIM),
            "Feature pair mismatch.",
        )
    require(len(frames) == len(VIEWS[model]), "Incorrect image count.")
    if model == "fusion":
        require(frames[0][0].sha256.ne(frames[1][0].sha256).all(), "Duplicated crop.")
        x = torch.cat([f[1] for f in frames], dim=2)
        h = torch.cat([f[2] for f in frames], dim=2)
    else:
        x, h = frames[0][1:3]
    return (
        [f[0] for f in frames],
        x,
        h,
        {r: f[3] for r, f in zip(VIEWS[model], frames, strict=True)},
    )


# Retain the exact dev07 minibatch schedule and loss. Only the input width to
# MultiHead changes. The two crops always use the same augmentation index.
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
    head = MultiHead(orig.shape[-1])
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
    model = Model(tail, MultiHead(2 * DIM if isinstance(tail, PairedTail) else DIM))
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


@torch.no_grad()
def spatial(root, device, net, sources, buf, book, out):
    """Rebuild the full uncached spatial model directly from the learned parameters."""
    state = torch.load(io.BytesIO(buf), map_location="cpu", weights_only=True)
    parts = net.features[-1][-1]
    parts.block[5].load_state_dict(
        {k: state["tail.proj." + k] for k in ["weight", "bias"]}
    )
    parts.layer_scale.copy_(state["tail.scale"][:, None, None])
    net.classifier[0].load_state_dict(
        {k: state["tail.norm." + k] for k in ["weight", "bias"]}
    )
    head = MultiHead(DIM * len(sources))
    head.load_state_dict({k[5:]: t for k, t in state.items() if k.startswith("head.")})
    head = head.to(device).eval()
    sample = out.drop_duplicates("id").sample(3, random_state=SEED + book["fold"])
    idx = sample.index.to_list()
    vectors = []
    for frame in sources:
        require(
            frame.iloc[idx][basefit.KEY].equals(sample[basefit.KEY]),
            "Spatial sample keys changed.",
        )
        pixels = cache.pixels(root, frame, "medial", idx)[:: cache.VIEWS]
        vectors.append(
            net(pixels.contiguous(memory_format=torch.channels_last).to(device))
        )
    z = head(torch.cat(vectors, dim=1)).cpu()
    return audit.verify_predictions(out, sample, z, book)


def train(root, region, scheme, model, d, source, data, tail, net, device, verify_only):
    sources, x, h, enc = data
    require(
        all(f[cache.KEYS].equals(d[cache.KEYS]) for f in sources),
        "Feature rows differ from cohort.",
    )
    folder = f"private/dev09/{region}/{scheme}"
    name = folder + "/" + model
    folds = d[FOLD_KEYS].to_csv(index=False).encode()
    if not verify_only:
        publish(root, {folder + "/folds.csv": folds})
    require(audit.read(root / folder / "folds.csv") == folds, "Changed folds.")
    if region != "joint":
        require(
            folds == audit.read(root / f"private/dev08/{region}/{scheme}/folds.csv"),
            "Unpaired comparator.",
        )
    signature = {
        "region": region,
        "scheme": scheme,
        "model": model,
        "inputs": list(VIEWS[model]),
        "depth": "shallow",
        "seed": SEED,
        "device": device,
        "torch": str(torch.__version__),
        "folds": digest(folds),
        "targets": digest(d[list(TARGETS)].to_csv(index=False).encode()),
        "source": source,
        "encodings": enc,
        "weights": cache.CHECKSUM,
        "code": digest(Path(__file__).read_bytes()),
        "embedding": h.shape[2],
        "lr": [LR, LR_HEAD],
        "warmup": WARM,
        "steps": STEPS,
        "batch": BATCH,
    }
    outputs, checks = [], []
    for i in OUTER:
        prefix = name + "_" + str(i)
        meta = prefix + ".json"
        expected = None
        if not (root / meta).exists():
            require(not verify_only, "Missing checkpoint.")
            train_index = d.outer.ne(i)
            book, buf, inner, fitted = fit(tail, h, x, d.loc[train_index], i, device)
            expected = logits(
                fitted, x, d.index[~train_index & d.scored].to_numpy(), "cpu"
            )
            book.update(
                provenance=signature, checkpoint=digest(buf), inner_digest=digest(inner)
            )
            publish(
                root,
                {
                    prefix + ".pt": buf,
                    prefix + "_inner.csv": inner,
                    meta: json_bytes(book),
                },
            )
        raw = audit.read(root / meta)
        book = json.loads(raw)
        buf = audit.read(root / (prefix + ".pt"))
        inner = audit.read(root / (prefix + "_inner.csv"))
        require(
            book["fold"] == i
            and book["seed"] == SEED + 100 * i
            and book["checkpoint"] == digest(buf)
            and book["inner_digest"] == digest(inner)
            and book["provenance"] == signature,
            "Model provenance mismatch.",
        )
        basefit.replay.calibration(d, i, audit.csv(inner), book)
        z, out = restore(tail, x, d, i, book, buf, inner)
        require(
            expected is None or np.allclose(z, expected, atol=1e-5, rtol=1e-5),
            "Checkpoint replay mismatch.",
        )
        errors = spatial(root, device, net, sources, buf, book, out)
        checks.append(
            {
                "fold": i,
                "epoch": book["epoch"],
                "tested": len(out),
                "training": int(d.outer.ne(i).sum()),
                "manifest": digest(raw),
                "max_error": errors,
            }
        )
        outputs.append(out)
        print(region, model, scheme, "verified", i, "epoch", book["epoch"], flush=True)
    scores = pd.concat(outputs).sort_index()
    require(scores[COLS].equals(d.loc[d.scored, COLS]), "Missing test outcomes.")
    payload = scores.to_csv(index=False).encode()
    dest = f"outputs/dev09/{region}/{scheme}_{model}.json"
    report = json_bytes({**signature, "scores": digest(payload), "replay": checks})
    files = {name + ".csv": payload, dest: report}
    if not verify_only:
        publish(root, files)
    require(
        all(audit.read(root / k) == v for k, v in files.items()), "Prediction mismatch."
    )


def run(root, regions, schemes, models, device, verify_only=False):
    torch.set_num_threads(1)
    base = basefit.checked_data(root)
    extra, _ = basefit.extra_knees.checked(root, base)
    partitions = {s: basefit.assignments(root, base, s) for s in schemes}
    net = tune_cache.pretrained(root).to(device, memory_format=torch.channels_last)
    net.classifier[-1] = torch.nn.Identity()
    cache_by = {r: basefit.inputs(root, r, "region") for r in ("mt", "mf")}
    for region in regions:
        ref = reference(root, region)
        source = digest(ref.to_csv(index=False).encode())
        sets = {s: basefit.cohort(base, ref, extra, partitions[s]) for s in schemes}
        selected = models or (list(VIEWS) if region == "joint" else ["fusion"])
        for model in selected:
            data = align([cache_by[r] for r in VIEWS[model]], model)
            tail = (PairedTail if model == "fusion" else tune_cache.Tail)(
                tune_cache.pretrained(root)
            )
            for s, d in sets.items():
                train(
                    root,
                    region,
                    s,
                    model,
                    d,
                    source,
                    data,
                    tail,
                    net,
                    device,
                    verify_only,
                )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--regions", nargs="+", choices=REGIONS, default=REGIONS)
    cli.add_argument(
        "--schemes", nargs="+", choices=SCHEMES, default=["site", *SCHEMES[:-1]]
    )
    cli.add_argument("--models", nargs="+", choices=VIEWS)
    cli.add_argument("--device", choices=["mps", "cpu"], required=True)
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    with threadpool_limits(limits=1):
        run(a.root, a.regions, a.schemes, a.models, a.device, a.verify)
