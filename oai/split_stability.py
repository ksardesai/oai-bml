"""Describe sensitivity of knee-level probability and threshold decisions to splitting."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .compare_tuning import MODELS, load
from .development_folds import SEED, publish, require
from .repeat_folds import SEEDS


def assess(scores, calls, y):
    require(
        scores.shape == calls.shape == (len(y), len(SEEDS))
        and np.isfinite(scores).all()
        and ((scores >= 0) & (scores <= 1)).all()
        and np.isin(calls, [0, 1]).all()
        and np.isin(y, [0, 1]).all(),
        "Invalid split scores.",
    )
    breadth = scores.max(axis=1) - scores.min(axis=1)
    change = calls.max(axis=1) != calls.min(axis=1)
    result = {
        "knees": len(y),
        "positive": int(y.sum()),
        "changed": int(change.sum()),
        "fraction_changed": float(change.mean()),
        "positive_changed": int(change[y == 1].sum()),
        "negative_changed": int(change[y == 0].sum()),
        "median_range": float(np.median(breadth)),
        "p90_range": float(np.percentile(breadth, 90)),
    }
    require(
        result["changed"] == result["positive_changed"] + result["negative_changed"],
        "Decision count mismatch.",
    )
    return result


def run(root):
    data, _ = load(root)
    origin = data[SEED]
    rows = []
    keys = ["id", "side", "positive", "kl"]
    require(
        all(data[k][keys].equals(origin[keys]) for k in SEEDS),
        "Reference order mismatch.",
    )
    for name, sub in (
        ("All", origin),
        ("KL 2", origin[origin.kl == 2]),
        ("KL 0-2", origin[origin.kl <= 2]),
        ("Symptomatic KL 0-2", origin[(origin.kl <= 2) & (origin.frequent == 1)]),
    ):

        def matrix(field, idx=sub.index):
            return np.column_stack([data[k].loc[idx, field].to_numpy() for k in SEEDS])

        for m in MODELS:
            result = assess(matrix(m), matrix("call_" + m), sub.positive.to_numpy(int))
            rows.append({"group": name, "model": m, **result})
    frame = pd.DataFrame(rows)
    report = [
        "# How often does changing the split change the classification?",
        "",
        "Each knee has three held-out scores from the same model design fitted on different groups of participants. For each knee we measured the highest minus the lowest probability and counted whether the binary result changed at least once. The fold-specific cutoffs were selected using training data to target at least 90% sensitivity. Both the scores and the cutoffs can change between fits.",
        "",
        "B uses clinical factors, KL and joint-space narrowing. C and T use only images with frozen and fine-tuned encoders, respectively. D and U add the corresponding image scores to the clinical and grade variables.",
        "",
        "| Group | Model | Knees | Median range (percentage points) | 90th percentile range (points) | Classification changed |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in frame.itertuples(index=False):
        report.append(
            f"| {r.group} | {r.model} | {r.knees:,} | {100 * r.median_range:.2f} | {100 * r.p90_range:.2f} | {r.changed:,} ({r.fraction_changed:.1%}) |"
        )
    report.extend(
        [
            "",
            "All three runs use the same cohort. A stable decision may still be incorrect. No outcome or threshold was modified for this summary.",
            "",
            "[Paired performance and uncertainty](comparison.md) · [Counts by reference outcome](decision_stability.csv)",
            "",
        ]
    )
    publish(
        root,
        {
            "outputs/dev03/decision_stability.md": "\n".join(report).encode(),
            "outputs/dev03/decision_stability.csv": frame.to_csv(index=False).encode(),
        },
    )
    print("Verified repeated classifications for", len(origin), "knees.")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    run(cli.parse_args().root)
