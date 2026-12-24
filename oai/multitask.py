"""Joint learning of knee-level BML size, noncystic lesions and radiographic KL."""

import argparse
import copy
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from . import component_training as comp
from . import tune_cache, tune_model
from .crop_approval import digest
from .development import predict
from .development_folds import INNER, OUTER, SEED, publish, require, verify
from .encode_cohort import checked_data, reload_cache
from .image_cohort import BATCH, RATE, calibrate, check_inner, choose, json_bytes
from .image_development import CHECKSUM, Heads
from .repeat_folds import SEEDS
from .tune_model import LR, LR_HEAD, STEPS, WARM

ARMS = ("joint", "dual", "more")
TARGETS = ("size", "dominant")
COLS = ["id", "side", "outer", "kl", *TARGETS]
FOLD_KEYS = [
    "id",
    "side",
    "image_uid",
    "outer",
    *(f"inner{i}" for i in OUTER),
    "kl",
    "scored",
]


class MultiHead(Heads):
    def __init__(self, dim=768):
        super().__init__(dim)
        self.noncystic = nn.Linear(32, 1)

    def forward(self, h):
        hidden = self.shared(h)
        return torch.cat(
            (self.lesion(hidden), self.noncystic(hidden), self.grade(hidden)), dim=1
        )


class Model(nn.Module):
    def __init__(self, tail, head):
        super().__init__()
        self.tail = copy.deepcopy(tail)
        self.head = head

    def forward(self, x):
        return self.head(self.tail(x))


def objective(logits, targets, grade, include_kl):
    # A negative sentinel masks an entire KL-only row. Both lesion labels must be known otherwise.
    mask = targets >= 0
    binary = F.binary_cross_entropy_with_logits(
        logits[:, :2], targets.clamp_min(0), reduction="none"
    )
    mri = (binary * mask).sum() / mask.sum().clamp_min(1)
    if include_kl:
        return mri + F.cross_entropy(logits[:, 2:], grade)
    return mri


@torch.no_grad()
def infer(net, x):
    return net.eval()(x).detach().cpu().numpy().astype(float)


def fit_network(tail, original, x, y, kl, valid, seed, epochs, device, include_kl):
    require(
        len(x) == len(y) == len(original) == len(kl)
        and y.shape == (len(kl), 2)
        and np.isin(kl, range(5)).all()
        and np.isin(y, [-1, 0, 1]).all()
        and ((y[:, 0] < 0) == (y[:, 1] < 0)).all()
        and (y[:, 1] <= y[:, 0]).all()
        and (y == 1).any(axis=0).all()
        and (y == 0).any(axis=0).all()
        and (include_kl or (y >= 0).all()),
        "Invalid multi-task training labels.",
    )
    torch.manual_seed(seed)
    head = MultiHead(original.shape[2])
    rng = torch.Generator().manual_seed(seed + 10_000)
    targets = torch.tensor(y, dtype=torch.float32)
    grade = torch.tensor(kl, dtype=torch.long)

    def step(net, optimizer, data, where):
        net.train()
        order = torch.randperm(len(y), generator=rng)
        view = torch.randint(data.shape[1], (len(y),), generator=rng)
        xx = data[order, view].to(where)
        yy = targets[order].to(where)
        gg = grade[order].to(where)
        for b in range(0, len(y), BATCH):
            s = slice(b, b + BATCH)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(net(xx[s]), yy[s], gg[s], include_kl)
            loss.backward()
            optimizer.step()

    opt = torch.optim.AdamW(head.parameters(), lr=RATE, weight_decay=1e-4, foreach=True)
    for _ in range(WARM):
        step(head, opt, original, "cpu")
    net = Model(tail, head).to(device)
    torch.manual_seed(seed + 20_000)
    opt = torch.optim.AdamW(
        [
            {"params": net.tail.parameters(), "lr": LR},
            {"params": net.head.parameters(), "lr": LR_HEAD},
        ],
        weight_decay=1e-4,
        fused=device == "mps",
    )
    trace = []
    if valid is not None:
        valid = valid.to(device)
    for _ in range(epochs):
        step(net, opt, x, device)
        if valid is not None:
            trace.append(infer(net, valid)[:, :2])
    net = net.cpu().eval()
    delta = float(
        (net.tail.proj.weight.detach() - tail.proj.weight.detach()).abs().max()
    )
    require(0 < delta < 1 and np.isfinite(trace).all(), "Invalid projection or logits.")
    return np.asarray(trace), net, delta


def select(curves, y, inner):
    """Selection and calibration use only training subjects with known MRI labels."""
    one, pairs = curves
    require(
        pairs.shape == (STEPS, len(y), 2)
        and np.isfinite(pairs).all()
        and np.isin(y, [0, 1]).all(),
        "Invalid inner predictions.",
    )
    cross = np.full(y.shape, np.nan)
    history = []
    for j in INNER:
        val = inner == j
        smaller = one[[h - 1 for h in INNER if j != h]][:, :, ~val, :]
        require((np.isfinite(smaller).sum(axis=0) == 1).all(), "Invalid nested masks.")
        epoch, losses = choose(y[~val], np.nansum(smaller, axis=0))
        history.append(dict(inner=j, epoch=epoch, losses=losses))
        cross[val] = pairs[epoch - 1, val]
    epoch, losses = choose(y, pairs)
    require(np.isfinite(cross).all(), "Incomplete cross-fit predictions.")
    return cross, epoch, [*history, dict(inner=0, epoch=epoch, losses=losses)]


def train(tail, original, x, d, i, device, include_kl):
    require(d.outer.ne(i).all(), "Test record in training.")
    inner = d[f"inner{i}"].to_numpy(int)
    known = d.scored.to_numpy(bool)
    y = d[list(TARGETS)].to_numpy(int)
    grade = d.kl.to_numpy(int)
    require(
        np.array_equal(known, (y >= 0).all(axis=1)) and (y[~known] == -1).all(),
        "Unscored rows must carry no MRI labels.",
    )
    for key in ["id", "image_uid"]:
        require(
            d.groupby(key)[f"inner{i}"].nunique().eq(1).all(), "Shared inner group."
        )
    for k in range(2):
        check_inner(
            inner[known],
            d.id.to_numpy()[known],
            d.image_uid.to_numpy()[known],
            y[known, k],
        )
    seed = SEED + 100 * i
    one = np.full((3, STEPS, known.sum(), 2), np.nan)
    pairs = np.full((STEPS, known.sum(), 2), np.nan)
    for j in INNER:
        block = inner == j
        for take, offset, out in [(block, j, one[j - 1]), (~block, j + 10, pairs)]:
            out[:, ~take[known], :] = fit_network(
                tail,
                original[take],
                x[take],
                y[take],
                grade[take],
                x[~take & known, 0],
                seed + offset,
                STEPS,
                device,
                include_kl,
            )[0]
    cross, epoch, history = select((one, pairs), y[known], inner[known])
    book = dict(fold=i, seed=seed, epoch=epoch, history=history, cal={}, cut={})
    held = d.loc[known, ["id", "side"]].copy()
    held["inner"] = inner[known]
    for k, target in enumerate(TARGETS):
        held[target] = cross[:, k]
        book["cal"][target], book["cut"][target] = calibrate(y[known, k], cross[:, k])
    _, net, change = fit_network(
        tail, original, x, y, grade, None, seed + 20, epoch, device, include_kl
    )
    book["max_projection_change"] = change
    buf = io.BytesIO()
    torch.save(net.state_dict(), buf)
    return book, buf.getvalue(), held.to_csv(index=False).encode(), net


def replay(tail, buf, book, inner_bytes, d, x, i, arm):
    known = d.scored.to_numpy(bool)
    test = d.outer.eq(i).to_numpy()
    training = d.loc[~test & known]
    inner = pd.read_csv(
        io.BytesIO(inner_bytes), dtype={"id": str}, float_precision="round_trip"
    )
    keys = training[["id", "side", f"inner{i}"]].rename(columns={f"inner{i}": "inner"})
    require(
        keys.reset_index(drop=True).equals(inner[list(keys)]),
        "Inner scores misaligned.",
    )
    net = Model(tail, MultiHead())
    net.load_state_dict(
        torch.load(io.BytesIO(buf), map_location="cpu", weights_only=True)
    )
    raw = infer(net, x[test & known, 0])
    result = d.loc[test & known, COLS].copy()
    for k, t in enumerate(TARGETS):
        state, cut = calibrate(training[t].to_numpy(int), inner[t].to_numpy())
        require(
            np.isclose(cut, book["cut"][t])
            and all(np.allclose(state[z], v) for z, v in book["cal"][t].items()),
            "Calibration replay failure.",
        )
        p = predict(book["cal"][t], raw[:, [k]])
        result["p_" + t] = p
        result["call_" + t] = p >= book["cut"][t]
    if arm != "dual":
        result[[f"p_kl{k}" for k in range(5)]] = softmax(raw[:, 2:], axis=1)
    require(np.isfinite(raw).all(), "Invalid prediction.")
    return raw, result


def validate_folds(d, matched):
    known = d.scored.to_numpy(bool)
    require(
        not d.duplicated(["id", "side"]).any()
        and d.kl.isin(range(5)).all()
        and d.outer.isin(OUTER).all()
        and not d[FOLD_KEYS].isna().any().any()
        and d.loc[known, list(matched)].reset_index(drop=True).equals(matched),
        "Broken matched partition or repeated knee.",
    )
    require(
        d.groupby("image_uid").id.nunique().eq(1).all()
        and d.groupby("id").image_uid.nunique().eq(1).all(),
        "Subject and film mismatch.",
    )
    for key in ("id", "image_uid"):
        require(
            d.groupby(key)[["outer", *(f"inner{i}" for i in OUTER)]]
            .nunique()
            .eq(1)
            .all()
            .all(),
            "Subject or film crosses test partitions.",
        )
    for i in OUTER:
        inner = d[f"inner{i}"]
        require(
            inner.eq(0).equals(d.outer.eq(i)) and inner.isin([0, *INNER]).all(),
            "Outer split mismatch.",
        )


def population(root, base, table, seed, arm, orig, x, extra=None):
    _, full = tune_model.loaded(root, base, seed)
    cohort, keep = comp.subset(full, table, "size")
    positive, _ = comp.subset(full, table, "dominant")
    fold_file = root / f"private/dev04/s{seed}/folds.csv"
    folds = pd.read_csv(fold_file, dtype={"id": str})
    for frame in [cohort, positive]:
        verify(frame, folds)
        require(frame[list(folds)].equals(folds), "Different patient assignments.")
    require(
        len(cohort) == 1917
        and cohort.positive.sum() == 387
        and positive.positive.sum() == 296,
        "Unexpected MRI cohort.",
    )
    cohort = cohort.assign(
        scored=True,
        size=cohort.positive.astype(int),
        dominant=positive.positive.astype(int),
    )
    d = cohort[[*FOLD_KEYS, *TARGETS]].copy()
    first = orig[keep]
    last = x[keep]
    if arm == "more":
        extra_d, extra_orig, extra_x = extra
        require(
            not extra_d.duplicated(["id", "image_uid"]).any()
            and len(extra_orig) == len(extra_x) == len(extra_d) > 0,
            "Invalid additional encodings.",
        )
        # The source film fixes every outer and inner assignment for the other knee.
        both = ["id", "image_uid"]
        link = full[both + ["outer", *(f"inner{i}" for i in OUTER)]].drop_duplicates()
        added = extra_d[both + ["side", "kl"]].merge(
            link, how="left", on=both, validate="one_to_one", sort=False
        )
        require(
            added[both + ["side"]].equals(
                extra_d[both + ["side"]].reset_index(drop=True)
            ),
            "Contralateral cache order changed.",
        )
        unknown = full.loc[~keep].assign(scored=False, size=-1, dominant=-1)
        added = added.assign(scored=False, size=-1, dominant=-1)
        d = pd.concat([d, unknown[list(d)], added[list(d)]], ignore_index=True)
        first = torch.cat([first, orig[~keep], extra_orig])
        last = torch.cat([last, x[~keep], extra_x])
    validate_folds(d, folds)
    require(
        len(d) == len(first) == len(last)
        and first.shape[1:] == (3, 768)
        and last.shape[1:] == (3, 3840),
        "Invalid training tensor shape.",
    )
    return d, first, last


def run_arm(root, arm, seed, d, original, x, tail, device, audit):
    prefix = f"private/dev06/s{seed}/{arm}"
    folds = d[FOLD_KEYS].to_csv(index=False).encode()
    path = prefix + "_folds.csv"
    if not audit:
        publish(root, {path: folds})
    require((root / path).read_bytes() == folds, "Published assignments changed.")
    provenance = {
        "split": seed,
        "arm": arm,
        "device": device,
        "torch": torch.__version__,
        "folds": digest(folds),
        "weights": CHECKSUM,
        "code": digest(Path(__file__).read_bytes()),
        "inputs": {
            k: digest((root / k).read_bytes())
            for k in [
                comp.LABELS,
                tune_cache.INFO,
                "private/dev02/encoder.json",
                f"private/dev04/s{seed}/folds.csv",
            ]
        },
        "targets": digest(d[list(TARGETS)].to_csv(index=False).encode()),
        "first": digest(original.numpy().tobytes()),
        "last": digest(x.numpy().tobytes()),
        "warmup": WARM,
        "max_epochs": STEPS,
        "batch": BATCH,
        "lr": [LR, LR_HEAD],
    }
    parts = []
    summary = []
    for i in OUTER:
        name = f"{prefix}_{i}"
        manifest = root / (name + ".json")
        test = d.outer.eq(i).to_numpy()
        expected = None
        if not manifest.exists():
            require(not audit, "Missing multi-task checkpoint.")
            book, buf, inner, net = train(
                tail, original[~test], x[~test], d.loc[~test], i, device, arm != "dual"
            )
            expected = infer(net, x[test & d.scored.to_numpy(bool), 0])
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
                not (root / (name + k)).is_symlink()
                for k in (".pt", ".json", "_inner.csv")
            ),
            "Unsafe checkpoint.",
        )
        book = json.loads(manifest.read_bytes())
        buf = (root / (name + ".pt")).read_bytes()
        inner = (root / (name + "_inner.csv")).read_bytes()
        require(
            book["provenance"] == provenance
            and book["fold"] == i
            and digest(buf) == book["checkpoint"]
            and digest(inner) == book["inner_digest"],
            "Multi-task checkpoint mismatch.",
        )
        raw, result = replay(tail, buf, book, inner, d, x, i, arm)
        require(
            expected is None or np.array_equal(raw, expected),
            "Reloaded predictions differ.",
        )
        parts.append(result)
        summary.append(
            dict(
                arm=arm,
                split=seed,
                fold=i,
                device=device,
                training_knees=int((~test).sum()),
                kl_only=int((~test & ~d.scored.to_numpy(bool)).sum()),
                tested=len(result),
                epochs=book["epoch"],
                projection_change=book["max_projection_change"],
                cutoff_size=book["cut"]["size"],
                cutoff_dominant=book["cut"]["dominant"],
            )
        )
        print("Verified", arm, seed, "fold", i, "epochs", book["epoch"], flush=True)
    final = pd.concat(parts).sort_index()
    require(final[COLS].equals(d.loc[d.scored, COLS]), "Incomplete held-out cohort.")
    files = {
        prefix + ".csv": final.to_csv(index=False).encode(),
        f"outputs/dev06/training_{arm}_{seed}.csv": pd.DataFrame(summary)
        .to_csv(index=False)
        .encode(),
    }
    if not audit:
        publish(root, files)
    require(
        all((root / k).read_bytes() == v for k, v in files.items()),
        "Saved results differ.",
    )


def run(root, device, arms, seeds, audit):
    torch.set_num_threads(1)
    require(
        device == "cpu" or torch.backends.mps.is_available(), "Unavailable MPS device."
    )
    base = checked_data(root)
    table = comp.labels(root, base)
    comp.confirm(root, base, table)
    original = reload_cache(root, base)
    x = tune_cache.read(root, base)
    tail = tune_cache.Tail(tune_cache.pretrained(root)).eval()
    extra = None
    if "more" in arms:
        from . import extra_knees

        extra = extra_knees.read(root, base)
    for seed in seeds:
        for arm in arms:
            d, orig, z = population(root, base, table, seed, arm, original, x, extra)
            print(
                "Starting",
                arm,
                seed,
                "known",
                int(d.scored.sum()),
                "KL only",
                int((~d.scored).sum()),
                flush=True,
            )
            run_arm(root, arm, seed, d, orig, z, tail, device, audit)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--device", choices=("mps", "cpu"), required=True)
    cli.add_argument("--arms", nargs="+", choices=ARMS, default=["joint", "dual"])
    cli.add_argument("--seeds", nargs="+", choices=SEEDS, type=int, default=SEEDS)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        run(args.root, args.device, args.arms, args.seeds, args.verify)
