"""Frozen-encoder C and cross-fitted D. The outer test rows never enter selection."""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from .crop_approval import digest
from .development import ALPHAS, features, fit, predict
from .development_folds import INNER, OUTER, SEED, publish, require
from .encode_cohort import CACHE, MANIFEST, checked_data, reload_cache
from .image_development import Heads

EPOCHS, PATIENCE, FIXED = 25, 5, 12
RATE, BATCH = 1e-4, 16
ARMS = ("c", "c_joint")
KEYS = ["id", "side", "outer", "positive", "kl"]


def loss(y, score):
    return float(np.mean(np.logaddexp(0.0, score) - y * score))


def choose(y, path):
    """First minimum before five consecutive pooled validation non-improvements."""
    losses, best = [], 0
    for index, scores in enumerate(path):
        value = loss(y, scores)
        require(np.isfinite(value), "Invalid training trace.")
        losses.append(value)
        if value < losses[best]:
            best = index
        if index - best >= PATIENCE:
            break
    return best + 1, losses


def linear(state, x):
    z = (np.where(np.isnan(x), state["median"], x) - state["center"]) / state["scale"]
    return z @ state["coef"] + state["intercept"]


def stack(x, score):
    # B is ordered age, BMI, then indicators. Standardize the logit after BMI.
    return np.column_stack((x[:, :2], score, x[:, 2:]))


def calibrate(y, score):
    # Near-unpenalized logistic recalibration on cross-fitted training predictions.
    state = fit(score[:, None], y, 1.0e-6, continuous=1)
    p = predict(state, score[:, None])
    pos = np.sort(p[y == 1])
    cutoff = float(pos[len(pos) // 10])
    require((pos >= cutoff).mean() >= 0.90, "Incorrect training operating point.")
    return state, cutoff


def heads(x, y, grade, valid, seed, auxiliary, epochs, trace=True):
    """Inputs contain training rows only. Validation consists of original embeddings."""
    require(
        len(x) == len(y) == len(grade) and len(np.unique(y)) == 2,
        "Invalid training subset.",
    )
    torch.manual_seed(seed)
    model = Heads(x.shape[-1])
    opt = torch.optim.AdamW(
        model.parameters(), lr=RATE, weight_decay=1e-4, foreach=True
    )
    ylabel = torch.as_tensor(y, dtype=torch.float32)
    klabel = torch.as_tensor(grade, dtype=torch.long)
    scores = []
    generator = torch.Generator().manual_seed(seed + 10_000)
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(y), generator=generator)
        view = torch.randint(x.shape[1], (len(y),), generator=generator)
        xx = x[order, view]
        for b in range(0, len(y), BATCH):
            rows = order[b : b + BATCH]
            opt.zero_grad(set_to_none=True)
            z, g = model(xx[b : b + BATCH])
            obj = F.binary_cross_entropy_with_logits(z, ylabel[rows])
            if auxiliary:
                obj = obj + F.cross_entropy(g, klabel[rows])
            obj.backward()
            opt.step()
        if trace or epoch == epochs:
            with torch.no_grad():
                scores.append(model.eval()(valid)[0].numpy().astype(float))
    require(np.isfinite(scores).all(), "Nonfinite image predictions.")
    return np.array(scores), model


def check_inner(inner, people, uid, y):
    require(set(inner) == set(INNER), "Unexpected inner labels.")
    for j in INNER:
        a = inner == j
        for key in (people, uid):
            require(set(key[a]).isdisjoint(key[~a]), "Overlapping inner groups.")
        require(len(np.unique(y[a])) == 2, "Missing inner class.")


def select(x, clinical, y, grade, inner, seed, aux):
    """Fit on one or two of three inner blocks, never on an inner target's own block."""
    # A single block predicts both others. For held-out j, training scores on k
    # must come from h alone, and vice versa. Neither direction can see j.
    singles = np.full((3, EPOCHS, len(y)), np.nan)
    pairs = np.full((EPOCHS, len(y)), np.nan)
    for j in INNER:
        one = inner == j
        singles[j - 1][:, ~one] = heads(
            x[one], y[one], grade[one], x[~one, 0], seed + j, aux, EPOCHS
        )[0]
        pairs[:, one] = heads(
            x[~one], y[~one], grade[~one], x[one, 0], seed + 10 + j, aux, EPOCHS
        )[0]
    cross = np.full(len(y), np.nan)
    d_scores = np.full((len(ALPHAS), len(y)), np.nan)
    details = []
    for j in INNER:
        val = inner == j
        train = ~val
        smaller = singles[[h - 1 for h in INNER if h != j]][:, :, train]
        require((np.isfinite(smaller).sum(axis=0) == 1).all(), "Bad secondary split.")
        subpath = np.nansum(smaller, axis=0)
        epoch, curve = choose(y[train], subpath)
        cross[val] = pairs[epoch - 1, val]
        # The deepest two-block training scores use a fixed epoch, avoiding any
        # dependence on their own labels. This gives a clean D validation path.
        train_x = stack(clinical[train], subpath[FIXED - 1])
        val_x = stack(clinical[val], cross[val])
        for a, alpha in enumerate(ALPHAS):
            d_scores[a, val] = linear(
                fit(train_x, y[train], alpha, continuous=3), val_x
            )
        details.append({"inner": j, "epoch": epoch, "losses": curve})
    require(
        np.isfinite(cross).all() and np.isfinite(d_scores).all(),
        "Incomplete inner scores.",
    )
    epoch, curve = choose(y, pairs)
    details.append({"inner": 0, "epoch": epoch, "losses": curve})
    losses = [loss(y, s) for s in d_scores]
    index = int(np.argmin(losses))
    return cross, d_scores[index], ALPHAS[index], epoch, details, losses


def train(d, x, xtest, fold, aux, arm):
    """One outer training partition. No test labels, covariates or grades are passed."""
    inner = d[f"inner{fold}"].to_numpy()
    y = d.positive.to_numpy(int)
    check_inner(inner, d.id.to_numpy(), d.image_uid.to_numpy(), y)
    grade = d.kl.to_numpy(int)
    clinical = features(d, "B").to_numpy(float)
    seed = SEED + 100 * fold
    c, d_oof, alpha, epoch, details, losses = select(
        x, clinical, y, grade, inner, seed, aux
    )
    state = fit(stack(clinical, c), y, alpha, continuous=3)
    c_cal, ct = calibrate(y, c)
    d_cal, dt = calibrate(y, d_oof)
    scores, model = heads(x, y, grade, xtest, seed + 20, aux, epoch, trace=False)
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    params = {
        "arm": arm,
        "fold": fold,
        "seed": seed,
        "epoch": epoch,
        "stack": state,
        "c_cal": c_cal,
        "d_cal": d_cal,
        "c_threshold": ct,
        "d_threshold": dt,
        "inner_epoch_selection": details,
        "stack_losses": losses,
        "columns": list(features(d, "B").columns[:2])
        + ["image_logit"]
        + list(features(d, "B").columns[2:]),
    }
    training = d[["id", "side"]].copy()
    training["outer_training_for"] = fold
    training["inner"] = inner
    training["arm"] = arm
    training["c_logit"] = c
    training["d_logit"] = d_oof
    return params, stream.getvalue(), scores[0], training


def score(state, checkpoint, original, clinical):
    model = Heads(original.shape[-1])
    model.load_state_dict(
        torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)
    )
    with torch.no_grad():
        base = model.eval()(original)[0].numpy().astype(float)
    added = linear(state["stack"], stack(clinical, base))
    return (
        base,
        predict(state["c_cal"], base[:, None]),
        predict(state["d_cal"], added[:, None]),
    )


def checkpoint_path(arm, fold):
    return f"private/dev02/{arm}_{fold}.pt"


def json_bytes(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def replay(root, d, x):
    oof = pd.read_csv(
        root / "private/dev02/image_oof.csv",
        dtype={"id": str},
        float_precision="round_trip",
    )
    book = json.loads((root / "private/dev02/fits.json").read_bytes())
    require(
        oof[KEYS].equals(d[KEYS]) and len(book) == len(ARMS) * len(OUTER),
        "Saved key mismatch.",
    )
    for item in book:
        arm, fold = item["arm"], item["fold"]
        combo = arm.replace("c", "d", 1)
        mask = d.outer.eq(fold).to_numpy()
        _, a, b = score(
            item,
            (root / checkpoint_path(arm, fold)).read_bytes(),
            x[mask, 0],
            features(d[mask], "B").to_numpy(float),
        )
        for k, p, t in ((arm, a, "c_threshold"), (combo, b, "d_threshold")):
            require(
                np.allclose(oof.loc[mask, k], p, atol=1e-12, rtol=1e-12)
                and oof.loc[mask, k + "_threshold"].eq(item[t]).all(),
                "Prediction mismatch on replay.",
            )
    require(
        {(r["arm"], r["fold"]) for r in book} == {(a, f) for a in ARMS for f in OUTER},
        "Missing checkpoint.",
    )
    print(
        "All 10 checkpoints reproduced image and stacked held-out probabilities.",
        flush=True,
    )


def run(root, verify_only=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d = checked_data(root)
    x = reload_cache(root, d)
    if verify_only:
        replay(root, d, x)
        return
    out = d[KEYS].copy()
    files, book, training, summary = {}, [], [], []
    for fold in OUTER:
        test = d.outer.eq(fold).to_numpy()
        require(
            np.array_equal(test, d[f"inner{fold}"].eq(0).to_numpy()),
            "Invalid test keys.",
        )
        for arm in ARMS:
            params, checkpoint, expected, inner = train(
                d[~test], x[~test], x[test, 0], fold, arm == "c_joint", arm
            )
            base, p, q = score(
                params, checkpoint, x[test, 0], features(d[test], "B").to_numpy(float)
            )
            require(np.array_equal(base, expected), "Checkpoint mismatch.")
            combo = arm.replace("c", "d", 1)
            for k, s, t in ((arm, p, "c_threshold"), (combo, q, "d_threshold")):
                require(
                    np.isfinite(s).all() and ((s > 0) & (s < 1)).all(),
                    "Invalid predicted values.",
                )
                out.loc[test, k] = s
                out.loc[test, k + "_threshold"] = params[t]
            files[checkpoint_path(arm, fold)] = checkpoint
            book.append(params)
            training.append(inner)
            summary.append(
                {
                    "outer": fold,
                    "head": arm,
                    "train_knees": int((~test).sum()),
                    "test_knees": int(test.sum()),
                    "epochs": params["epoch"],
                    "stack_alpha": params["stack"]["alpha"],
                    "C_cutoff": params["c_threshold"],
                    "D_cutoff": params["d_threshold"],
                }
            )
            print(
                "Fold", fold, arm, "trained for", params["epoch"], "epochs.", flush=True
            )
    require(
        not out.isna().any().any() and len(training) == 10,
        "Incomplete cohort training.",
    )
    files.update(
        {
            "private/dev02/image_oof.csv": out.to_csv(index=False).encode(),
            "private/dev02/fits.json": json_bytes(book),
            "private/dev02/train_oof.csv": pd.concat(training)
            .to_csv(index=False)
            .encode(),
            "outputs/dev02/training.csv": pd.DataFrame(summary)
            .to_csv(index=False)
            .encode(),
        }
    )
    inputs = [
        CACHE,
        MANIFEST,
        "private/dev01/folds.csv",
        "private/baseline04/paired.csv",
        "private/dev02/crop_index.csv",
        "private/dev01/crop_approval.json",
    ]
    code = [
        "image_cohort.py",
        "image_development.py",
        "development.py",
        "development_folds.py",
        "encode_cohort.py",
    ]
    files["outputs/dev02/training.json"] = json_bytes(
        {
            "seed": SEED,
            "epochs_max": EPOCHS,
            "patience": PATIENCE,
            "deepest_fixed": FIXED,
            "batch": BATCH,
            "lr": RATE,
            "alphas": ALPHAS,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "hashes": {p: digest((root / p).read_bytes()) for p in inputs}
            | {k: digest(v) for k, v in files.items()}
            | {p: digest(Path(__file__).with_name(p).read_bytes()) for p in code},
        }
    )
    publish(root, files)
    replay(root, d, x)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--verify", action="store_true")
    options = cli.parse_args()
    with threadpool_limits(limits=1):
        run(options.root, options.verify)
