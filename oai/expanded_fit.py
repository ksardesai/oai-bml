"""Participant-grouped and center-held-out refits with a richer radiograph comparator."""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from threadpoolctl import threadpool_limits

from . import tune_cache
from . import tune_model as tm
from .crop_approval import digest
from .development import ALPHAS, features, fit, predict
from .development_folds import INNER, OUTER, SEED, publish, require, verify
from .encode_cohort import reload_cache
from .image_cohort import calibrate, check_inner, json_bytes, linear, loss, stack
from .image_development import CHECKSUM

KEYS = ["id", "side", "outer", "site", "kl", "positive"]
MODELS = ["B", "E", "T", "U", "V"]


def designs(d, fields):
    """No grade availability indicators. Every extended feature must be observed."""
    b = features(d, "B")
    more = {}
    for field, levels in fields.items():
        require(
            d[field].isin(range(levels)).all(), "Unscored or invalid extended grade."
        )
        for level in range(levels):
            more[f"{field}_{level}"] = d[field].eq(level).astype(float)
    return {"B": b, "E": pd.concat([b, pd.DataFrame(more, index=b.index)], axis=1)}


def ridge(x, y, group):
    trials = []
    for alpha in ALPHAS:
        scores = np.full(len(y), np.nan)
        for j in INNER:
            test = group == j
            state = fit(x[~test], y[~test], alpha)
            scores[test] = linear(state, x[test])
        require(np.isfinite(scores).all(), "Incomplete ridge selection.")
        trials.append((loss(y, scores), alpha, scores))
    _, penalty, z = min(trials, key=lambda t: t[0])
    state = fit(x, y, penalty)

    positive = np.sort(expit(z[y == 1]))
    cut = float(positive[len(positive) // 10])
    require(np.mean(positive >= cut) >= 0.9, "Ridge training threshold error.")
    return {"fit": state, "cut": cut, "losses": [v[0] for v in trials]}, z


def baseline(d, fields):
    y = d.positive.to_numpy(int)
    designs_by_name = designs(d, fields)
    saved = {}
    results = d[KEYS].copy()
    for i in OUTER:
        test = d.outer.eq(i).to_numpy()
        groups = d[f"inner{i}"].to_numpy()
        require(np.array_equal(groups == 0, test), "Invalid outer test mask.")
        states = {}
        for model, design in designs_by_name.items():
            x = design.to_numpy(float)
            book, _ = ridge(x[~test], y[~test], groups[~test])
            book.update(columns=list(design))
            p = predict(book["fit"], x[test])
            results.loc[test, model] = p
            results.loc[test, "call_" + model] = p >= book["cut"]
            states[model] = book
        saved[str(i)] = states
    for k in ("B", "E"):
        results["call_" + k] = results["call_" + k].astype(bool)
    require(not results.isna().any().any(), "Missing benchmark predictions.")
    return results, saved


def benchmark(root, sets, fields, replay):
    tables = {}
    for (target, scheme), (d, _) in sets.items():
        folder = f"private/dev05/{target}/{scheme}/"
        f = root / folder / "folds.csv"
        supplied = pd.read_csv(f, dtype={"id": str})
        require(
            supplied.equals(d[supplied.columns]),
            "Fold file differs from analysis frame.",
        )
        verify(d, supplied)
        if scheme == "site":
            require(
                d.site.map(dict(zip("ABCDE", OUTER, strict=True))).eq(d.outer).all(),
                "Site holdout mismatch.",
            )
        results, saved = baseline(d, fields)
        files = {
            folder + "benchmark.csv": results.to_csv(index=False).encode(),
            folder + "ridge.json": json_bytes(saved),
        }
        if not replay:
            publish(root, files)
        require(
            all((root / k).read_bytes() == v for k, v in files.items()),
            "Ridge replay differs.",
        )
        tables[target, scheme] = results
        print(
            "Replayed" if replay else "Fit",
            "clinical benchmarks",
            target,
            scheme,
            flush=True,
        )
    return tables


def training(tail, orig, x, d, i, fields, device):
    """Receive only outer training cases. Use identical image predictions for each stack."""
    labels = d[f"inner{i}"].to_numpy()
    y = d.positive.to_numpy(int)
    check_inner(labels, d.id.to_numpy(), d.image_uid.to_numpy(), y)
    seed = SEED + 100 * i
    one, two = tm.inner_paths(tail, orig, x, y, labels, seed, device)
    book = {"fold": i, "seed": seed}
    inner = d[["id", "side"]].copy()
    inner["inner"] = labels
    matrix = designs(d, fields)
    for k, name in [("B", "U"), ("E", "V")]:
        arr = matrix[k].to_numpy(float)
        img, combined, alpha, epoch, history, losses = tm.select(
            one, two, labels, arr, y
        )
        if name == "U":
            inner["T"] = img
            cal, cut = calibrate(y, img)
            book.update(epoch=epoch, selection=history, T={"cal": cal, "cut": cut})
        else:
            require(
                np.array_equal(img, inner["T"].to_numpy()) and book["epoch"] == epoch,
                "Image path differs between benchmark designs.",
            )
        state = fit(stack(arr, img), y, alpha, continuous=3)
        cal, cut = calibrate(y, combined)
        book[name] = {
            "cal": cal,
            "cut": cut,
            "fit": state,
            "losses": losses,
            "columns": list(matrix[k]),
        }
        inner[name] = combined
    _, net, delta = tm.train_tail(
        tail, orig, x, y, None, seed + 20, book["epoch"], device, False
    )
    buffer = io.BytesIO()
    torch.save(net.state_dict(), buffer)
    book["projection_change"] = delta
    return book, buffer.getvalue(), inner, net


def score(tail, buf, book, x, d, fields):
    model = tm.build(tail)
    model.load_state_dict(
        torch.load(io.BytesIO(buf), map_location="cpu", weights_only=True)
    )
    raw = tm.score(model, x)
    z = {"T": raw}
    matrix = designs(d, fields)
    for k, name in [("B", "U"), ("E", "V")]:
        require(list(matrix[k]) == book[name]["columns"], "Column ordering changed.")
        z[name] = linear(book[name]["fit"], stack(matrix[k].to_numpy(float), raw))
    result = d[KEYS].copy()
    for name, logits in z.items():
        result[name] = predict(book[name]["cal"], logits[:, None])
        result["call_" + name] = result[name] >= book[name]["cut"]
    return raw, result


def audit_inner(book, inner, d, i, fields):
    keys = d[["id", "side", f"inner{i}"]].rename(columns={f"inner{i}": "inner"})
    require(
        keys.reset_index(drop=True).equals(inner[list(keys)].reset_index(drop=True)),
        "Inner prediction keys changed.",
    )
    y = d.positive.to_numpy(int)
    for name in ("T", "U", "V"):
        cal, cut = calibrate(y, inner[name].to_numpy())
        require(
            np.isclose(book[name]["cut"], cut)
            and all(np.allclose(book[name]["cal"][k], v) for k, v in cal.items()),
            "Training calibration mismatch.",
        )
    for k, design in designs(d, fields).items():
        name = "U" if k == "B" else "V"
        state = book[name]["fit"]
        recheck = fit(
            stack(design.to_numpy(float), inner["T"].to_numpy()),
            y,
            state["alpha"],
            continuous=3,
        )
        require(
            all(np.allclose(state[k], v) for k, v in recheck.items()),
            "Training stack mismatch.",
        )


def fit_set(
    root,
    target,
    scheme,
    d,
    tail,
    orig,
    x,
    benchmark_table,
    fields,
    common,
    device,
    replay,
):
    folder = f"private/dev05/{target}/{scheme}/"
    provenance = {
        **common,
        "target": target,
        "scheme": scheme,
        "folds": digest((root / folder / "folds.csv").read_bytes()),
        "benchmark": digest((root / folder / "benchmark.csv").read_bytes()),
    }
    results = []
    log = []
    for i in OUTER:
        name = folder + f"fit_{i}"
        manifest = root / (name + ".json")
        test = d.outer.eq(i).to_numpy()
        expected = None
        if not manifest.exists():
            require(not replay, "Missing outer fit.")
            book, buf, inner, model = training(
                tail, orig[~test], x[~test], d[~test], i, fields, device
            )
            expected = tm.score(model, x[test, 0])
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
        data = (root / (name + "_inner.csv")).read_bytes()
        require(
            book["fold"] == i
            and book["provenance"] == provenance
            and book["checkpoint"] == digest(buf)
            and book["inner_digest"] == digest(data),
            "Changed fit or input.",
        )
        inner = pd.read_csv(
            io.BytesIO(data), dtype={"id": str}, float_precision="round_trip"
        )
        audit_inner(book, inner, d[~test], i, fields)
        raw, out = score(tail, buf, book, x[test, 0], d[test], fields)
        if expected is not None:
            require(np.array_equal(raw, expected), "Tuned checkpoint mismatch.")
        results.append(out)
        log.append(
            {
                "target": target,
                "scheme": scheme,
                "fold": i,
                "epochs": book["epoch"],
                "train": int((~test).sum()),
                "test": int(test.sum()),
                "U_alpha": book["U"]["fit"]["alpha"],
                "V_alpha": book["V"]["fit"]["alpha"],
                "projection_change": book["projection_change"],
            }
        )
        print("Verified", target, scheme, "fold", i, flush=True)
    final = pd.concat(results).sort_index()
    require(final[KEYS].equals(benchmark_table[KEYS]), "Benchmark mismatch.")
    final = final.join(
        benchmark_table[["B", "E", "call_B", "call_E"]], validate="one_to_one"
    )
    final = final[KEYS + MODELS + ["call_" + k for k in MODELS]]
    require(
        not final.isna().any().any()
        and ((final[MODELS] > 0) & (final[MODELS] < 1)).all().all(),
        "Missing or invalid probabilities.",
    )
    files = {
        folder + "oof.csv": final.to_csv(index=False).encode(),
        f"outputs/dev05/training_{target}_{scheme}.csv": pd.DataFrame(log)
        .to_csv(index=False)
        .encode(),
    }
    if not replay:
        publish(root, files)
    require(
        all((root / k).read_bytes() == v for k, v in files.items()),
        "Saved predictions differ.",
    )


def run(root, device, replay, subset, benchmark_only):
    from .expanded_data import EXTRA, FOLDS, SCHEMES, TARGETS, datasets

    torch.set_num_threads(1)
    base, sets = datasets(root)
    choices = [k for k in TARGETS if subset is None or k == subset]
    active = {(t, s): sets[t, s] for s in SCHEMES for t in choices}
    for (t, s), (d, mask) in active.items():
        f = f"private/dev05/{t}/{s}/folds.csv"
        require(
            base.loc[mask, ["id", "side", "image_uid"]]
            .reset_index(drop=True)
            .equals(d[["id", "side", "image_uid"]]),
            "Cache order changed.",
        )
        if not (root / f).exists():
            require(not replay, "Missing folds.")
            publish(root, {f: d[FOLDS].to_csv(index=False).encode()})
    tables = benchmark(root, active, EXTRA, replay)
    if benchmark_only:
        return
    original = reload_cache(root, base)
    x = tune_cache.read(root, base)
    tail = tune_cache.Tail(tune_cache.pretrained(root)).eval()
    common = {
        "torch": torch.__version__,
        "device": device,
        "seed": SEED,
        "pretrained": CHECKSUM,
        "batch": tm.BATCH,
        "warmup": tm.WARM,
        "steps": tm.STEPS,
        "fixed": tm.FIXED,
        "lr": tm.LR,
        "head_lr": tm.LR_HEAD,
        "alphas": list(ALPHAS),
        "sha256": {
            k: digest((root / k).read_bytes())
            for k in [
                tune_cache.INFO,
                "private/baseline04/paired.csv",
                "private/dev02/crop_index.csv",
                "private/dev04/reference.csv",
            ]
        },
        "training_code": digest(Path(tm.__file__).read_bytes()),
        "fields": EXTRA,
    }
    for (t, s), (d, mask) in active.items():
        fit_set(
            root,
            t,
            s,
            d,
            tail,
            original[mask],
            x[mask],
            tables[t, s],
            EXTRA,
            common,
            device,
            replay,
        )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    cli.add_argument("--target", choices=["size", "dominant", "matched"])
    cli.add_argument("--benchmark-only", action="store_true")
    cli.add_argument("--verify", action="store_true")
    options = cli.parse_args()
    with threadpool_limits(limits=1):
        run(
            options.root,
            options.device,
            options.verify,
            options.target,
            options.benchmark_only,
        )
