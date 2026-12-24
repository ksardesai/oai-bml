"""Restrict MRI training to KL 0–1, retaining the full KL-only training pool."""

import argparse
import os
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from . import extra_knees
from . import multitask as mt
from . import multitask_audit as audit
from .development_folds import INNER, OUTER, require
from .repeat_folds import SEEDS


def mask(d):
    out = d.copy()
    out["scored"] = d.scored & d.kl.le(1)
    out.loc[~out.scored, list(mt.TARGETS)] = -1
    audit.check_folds(out[mt.FOLD_KEYS])
    early = out[out.scored]
    for t in mt.TARGETS:
        require(
            early[t].isin([0, 1]).all() and (out.loc[~out.scored, t] == -1).all(),
            "Unmasked supervision.",
        )
        for fold in OUTER:
            train = early[early.outer.ne(fold)]
            valid = early[early.outer.eq(fold)]
            require(
                valid[t].nunique() == 2
                and train[t].nunique() == 2
                and all(
                    train.loc[train[f"inner{fold}"].eq(j), t].nunique() == 2
                    for j in INNER
                ),
                "Sparse outcome in an early-KL partition.",
            )
    return out


def run(root, device, seeds, verify):
    torch.set_num_threads(1)
    base = mt.checked_data(root)
    table = mt.comp.labels(root, base)
    mt.comp.confirm(root, base, table)
    original = mt.reload_cache(root, base)
    x = mt.tune_cache.read(root, base)
    tail = mt.tune_cache.Tail(mt.tune_cache.pretrained(root)).eval()
    extra = extra_knees.read(root, base)
    for seed in seeds:
        d, orig, z = mt.population(root, base, table, seed, "more", original, x, extra)
        selected = mask(d)
        scores = selected[selected.scored]
        require(
            (len(scores), int(scores["size"].sum()), int(scores.dominant.sum()))
            == (887, 46, 25),
            "Unexpected early MRI cohort.",
        )
        print(
            "Early MRI training",
            seed,
            "MRI eligible",
            len(scores),
            "KL only",
            len(d) - len(scores),
            flush=True,
        )
        mt.run_arm(root, "early", seed, selected, orig, z, tail, device, verify)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--device", choices=["mps", "cpu"], required=True)
    cli.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    cli.add_argument("--verify", action="store_true")
    opts = cli.parse_args()
    with threadpool_limits(limits=1):
        run(opts.root, opts.device, opts.seeds, opts.verify)
