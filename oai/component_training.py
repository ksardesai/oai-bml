"""Matched noncystic and size target refits, preserving the original folds."""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from audit.audit import outcomes, parts, sizes

from . import tune_cache
from . import tune_model as tm
from .crop_approval import digest
from .development import features, nested, predict
from .development_folds import OUTER, publish, require, verify
from .encode_cohort import checked_data, reload_cache
from .image_cohort import KEYS, json_bytes
from .repeat_folds import SEEDS
from .tune_audit import reconstruct
from .tune_model import (
    ALPHAS,
    BATCH,
    FIXED,
    LR,
    LR_HEAD,
    STEPS,
    WARM,
    fold_results,
    score,
    train,
)

ENDPOINTS = ("dominant", "size")
LABELS = "private/dev04/reference.csv"


def labels(root, d):
    path = root / "private/baseline04/paired.csv"
    prior = json.loads((root / "outputs/dev01/run.json").read_bytes())
    require(
        digest(path.read_bytes()) == prior["paired_sha256"], "Acquisition data changed."
    )
    raw = pd.read_csv(path, dtype={"id": str, "project": str, "mri_record": str})
    raw = raw[~raw.hold_acquisition]
    fields = ["id", "side", "mri_record", "kl", "positive"]
    raw = d[fields].merge(raw, on=fields, how="left", validate="one_to_one", sort=False)
    require(
        len(raw) == len(d)
        and raw.project.isin(["22", "30", "65"]).all()
        and raw[sizes].isin([0, 1, 2, 3]).all().all()
        and (raw[parts].isna() | raw[parts].isin([0, 1, 2, 3])).all().all(),
        "Invalid regional scores.",
    )
    y = outcomes(raw)
    require(
        y.positive.equals(d.positive)
        and y.dominant.equals(raw.dominant.astype("boolean")),
        "Target reconstruction failed.",
    )
    require(
        y.dominant.isna().equals(raw.project.eq("30") & y.positive)
        and raw.loc[raw.project.eq("30"), parts].isna().all().all()
        and not raw.loc[raw.project.ne("30"), parts].isna().any().any(),
        "Check composition missingness.",
    )
    return y


def subset(data, table, endpoint):
    require(endpoint in ENDPOINTS, "Invalid target.")
    keep = table.dominant.notna().to_numpy()
    require(
        data[["id", "side"]].equals(table[["id", "side"]]), "Outcome order mismatch."
    )
    frame = data.loc[keep].copy().reset_index(drop=True)
    if endpoint == "dominant":
        frame["positive"] = table.loc[keep, "dominant"].to_numpy(dtype=bool)
    return frame, keep


def confirm(root, d, table):
    source = root / LABELS
    require(
        source.is_file() and not source.is_symlink(),
        "Independent source verification missing.",
    )
    ref = pd.read_csv(source, dtype={"id": str, "project": str})
    keys = ["id", "side", "outer", "kl", "positive"]
    valid = d[keys].copy()
    valid["project"] = table.project
    valid["dominant"] = table.dominant
    ref = ref.sort_values(["id", "side"]).reset_index(drop=True)
    require(
        len(ref) == len(d)
        and ref.dominant.astype("boolean").equals(valid.dominant)
        and all(ref[k].eq(valid[k]).all() for k in keys + ["project"]),
        "Independent source verification mismatch.",
    )


def partitions(root, d, table):
    assignments = {}
    logs = []
    for seed in SEEDS:
        _, full = tm.loaded(root, d, seed)
        for endpoint in ENDPOINTS:
            sub, keep = subset(full, table, endpoint)
            keys = ["id", "side", "outer", *[f"inner{i}" for i in OUTER]]
            folds = sub[keys]
            summary = verify(sub, folds)
            summary.insert(0, "target", endpoint)
            summary.insert(0, "seed", seed)
            logs.append(summary)
            assignments[seed, endpoint] = sub
            require(
                len(sub) == 1917
                and int(sub.positive.sum()) == (296 if endpoint == "dominant" else 387),
                "Unexpected target coverage.",
            )
            publish(
                root,
                {
                    f"private/dev04/s{seed}/folds.csv": folds.to_csv(
                        index=False
                    ).encode()
                },
            )
    balance = pd.concat(logs)
    publish(root, {"outputs/dev04/balance.csv": balance.to_csv(index=False).encode()})
    print(
        "Verified positive knees per test fold, min-max by target.",
        balance[balance.role.eq("test")]
        .groupby("target")
        .positive.agg(["min", "max"])
        .to_dict(),
        flush=True,
    )
    return assignments, keep


def train_one(
    root, d, seed, tail, original, x, device, replay, target, run_name="dev04"
):
    require(
        run_name in {"dev04", "dev04_measured"} and target in ENDPOINTS,
        "Unknown training cohort.",
    )
    prefix = f"private/{run_name}/s{seed}/"
    prob, call, history, states = nested(d, "B")
    provenance = {
        "target": target,
        "source": digest((root / LABELS).read_bytes()),
        "train_code": digest(Path(tm.__file__).read_bytes()),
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
        name = prefix + f"{target}_{i}"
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
        inner = pd.read_csv(
            io.BytesIO(inner_bytes), dtype={"id": str}, float_precision="round_trip"
        )
        reconstruct(book, inner, d[~test], i)
        state = states[str(i)]
        require(
            np.allclose(
                predict(state, features(d[test], "B").to_numpy(float)), prob[test]
            )
            and np.array_equal(prob[test] >= state["threshold"], call[test]),
            "Baseline replay failed.",
        )
        out["B"] = prob[test]
        out["call_B"] = call[test]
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
            "Verified",
            target,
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
        prefix + target + "_baseline.json": json_bytes(
            {"log": history, "states": states, "meta": provenance}
        ),
        prefix + target + ".csv": final[
            KEYS + ["B", "T", "U", "call_B", "call_T", "call_U"]
        ]
        .to_csv(index=False)
        .encode(),
        f"outputs/{run_name}/{target}_{seed}.csv": pd.DataFrame(logs)
        .to_csv(index=False)
        .encode(),
    }
    if not replay:
        publish(root, files)
    require(
        all((root / k).read_bytes() == v for k, v in files.items()),
        "Saved predictions changed.",
    )


def run(root, device, replay, plan):
    torch.set_num_threads(1)
    base = checked_data(root)
    table = labels(root, base)
    if plan:
        print("Known", table.dominant.notna().sum(), "positive", table.dominant.sum())
        return
    confirm(root, base, table)
    assignments, keep = partitions(root, base, table)
    original = reload_cache(root, base)[keep]
    x = tune_cache.read(root, base)[keep]
    tail = tune_cache.Tail(tune_cache.pretrained(root)).eval()
    for (seed, target), d in assignments.items():
        train_one(root, d, seed, tail, original, x, device, replay, target)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--plan", action="store_true")
    opts = parser.parse_args()
    with threadpool_limits(limits=1):
        run(opts.root, opts.device, opts.verify, opts.plan)
