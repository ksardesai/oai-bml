"""Check the paired ranking independently and vary fold calibration symmetrically."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from .compare_images import load
from .development import features, fit, predict
from .development_folds import INNER, OUTER, publish, require
from .image_cohort import calibrate, linear


def rank_pairs(y, score, group):
    """Direct pair count with half credit for ties, optionally within strata."""
    pos = y.astype(bool)
    a, b = score[pos, None], score[~pos]
    same = group[pos, None] == group[~pos]
    return float(((a > b) + 0.5 * (a == b))[same].mean())


def run(root):
    d, _ = load(root)
    base = root / "private/dev01"
    full = root / "private/dev02"
    saved = json.loads((base / "ab_fits.json").read_bytes())["B"]
    states = json.loads((full / "fits.json").read_bytes())
    x = features(d, "B").to_numpy(float)
    y = d.positive.to_numpy(int)
    b_cal = np.full(len(y), np.nan)
    d_raw = np.full(len(y), np.nan)
    for i in OUTER:
        val = d.outer.eq(i).to_numpy()
        group = d[f"inner{i}"].to_numpy()
        inner = np.full(len(y), np.nan)
        for j in INNER:
            tr = (group != 0) & (group != j)
            model = fit(x[tr], y[tr], saved[str(i)]["alpha"])
            inner[group == j] = linear(model, x[group == j])
        require(
            np.isnan(inner[val]).all() and np.isfinite(inner[~val]).all(),
            "Bad calibration rows.",
        )
        cal, _ = calibrate(y[~val], inner[~val])
        b_cal[val] = predict(cal, linear(saved[str(i)], x[val])[:, None])
        state = next(r for r in states if r["arm"] == "c" and r["fold"] == i)
        adjust = state["d_cal"]
        require(
            adjust["coef"][0] > 0 and cal["coef"][0] > 0,
            "Calibration changed ordering.",
        )
        p = d.D.to_numpy()[val]
        raw = (np.log(p / (1 - p)) - adjust["intercept"]) * adjust["scale"][0] / adjust[
            "coef"
        ][0] + adjust["center"][0]
        require(
            np.allclose(predict(adjust, raw[:, None]), p),
            "Inverse calibration mismatch.",
        )
        d_raw[val] = expit(raw)
    b = d.B.to_numpy()
    added = d.D.to_numpy()
    out = root / "outputs/dev02"
    intervals = pd.read_csv(out / "intervals.csv").set_index(["group", "metric"])
    rows = []
    for name, index, strata in (
        ("All", np.ones(len(y), bool), np.zeros(len(y))),
        ("Same test fold", np.ones(len(y), bool), d.outer.to_numpy()),
        ("Within KL", np.ones(len(y), bool), d.kl.to_numpy()),
        ("KL 2", d.kl.eq(2).to_numpy(), np.zeros(len(y))),
    ):

        def metric(s, index=index, strata=strata):
            return rank_pairs(y[index], s[index], strata[index])

        main = metric(added) - metric(b)
        if name != "Same test fold":
            require(
                abs(main - intervals.loc[(name, "D minus B"), "auroc"]) < 1e-10,
                "Paired check failed.",
            )
        rows.append(
            (name, main, metric(d_raw) - metric(b), metric(added) - metric(b_cal))
        )
    diffs = []
    for i in OUTER:
        ix = d.outer.eq(i).to_numpy()
        pair = [
            rank_pairs(y[ix], s[ix], np.zeros(ix.sum()))
            for s in (b, b_cal, added, d_raw)
        ]
        require(
            pair[0] == pair[1] and pair[2] == pair[3], "Within-fold ranking changed."
        )
        diffs.append(pair[2] - pair[0])
    lines = [
        "# Does calibration explain the difference?",
        "",
        (
            "This post hoc check holds the image and stack predictions fixed. The original comparison "
            "uses the saved baseline probabilities and training-calibrated combined scores. To compare like with like, "
            "we also remove the combined score calibration or apply the same logistic recalibration procedure to B. "
            "Each recalibration uses only inner predictions at the selected penalty within the corresponding training set."
        ),
        "",
        "| Pairs | Original D minus B | Neither recalibrated | Both recalibrated |",
        "|---|---:|---:|---:|",
        *[f"| {name} | {a:+.4f} | {b:+.4f} | {c:+.4f} |" for name, a, b, c in rows],
        "",
        (
            f"Direct counting of all positive–negative pairs reproduced the original [rank comparisons](comparison.md). "
            f"The combined model ranked better in {sum(v > 0 for v in diffs)} of five test folds. "
            f"AUROC differences by fold were {', '.join(format(v, '+.4f') for v in diffs)}. "
            "Only pairs from a common test fold contribute to the second row. "
            "This prevents between-fold probability shifts from changing their order. "
            "The folds share training participants, so the five differences are dependent. "
            "All checks are exploratory and use the same split."
        ),
        "",
    ]
    publish(root, {"outputs/dev02/calibration_check.md": "\n".join(lines).encode()})
    print("Direct pair counts and within-fold calibration checks passed.")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(cli.parse_args().root)
