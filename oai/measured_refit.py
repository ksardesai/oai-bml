"""Original-split sensitivity. Remove the project without fractions before all fitting."""

import argparse
import os
from pathlib import Path

import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from . import tune_cache
from .component_training import ENDPOINTS, confirm, labels, subset, train_one
from .development_folds import OUTER, SEED, publish, require, verify
from .encode_cohort import checked_data, reload_cache
from .repeat_folds import read_scores
from .tune_model import loaded

NAME = "dev04_measured"


def run(root, device, replay):
    torch.set_num_threads(1)
    base = checked_data(root)
    table = labels(root, base)
    confirm(root, base, table)
    _, full = loaded(root, base, SEED)
    mask = table.project.isin(["22", "65"]).to_numpy()
    require(
        mask.sum() == 1584 and table.loc[mask, "dominant"].notna().all(),
        "Unknown measured outcome.",
    )
    x = tune_cache.read(root, base)[mask]
    original = reload_cache(root, base)[mask]
    tail = tune_cache.Tail(tune_cache.pretrained(root)).eval()
    folder = f"private/{NAME}/s{SEED}"
    rows = []
    for target in ENDPOINTS:
        d, known = subset(full.loc[mask], table.loc[mask], target)
        require(known.all(), "Lost a fully measured knee.")
        folds = d[["id", "side", "outer", *[f"inner{i}" for i in OUTER]]]
        checks = verify(d, folds)
        checks.insert(0, "target", target)
        rows.append(checks)
        publish(root, {f"{folder}/folds.csv": folds.to_csv(index=False).encode()})
        train_one(
            root, d, SEED, tail, original, x, device, replay, target, run_name=NAME
        )
        saved = read_scores(root / folder / (target + ".csv"))
        require(
            saved[["id", "side", "outer", "positive"]].equals(
                d[["id", "side", "outer", "positive"]]
            ),
            "Invalid full-coverage predictions.",
        )
    publish(
        root,
        {f"outputs/{NAME}/balance.csv": pd.concat(rows).to_csv(index=False).encode()},
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.root, args.device, args.verify)
