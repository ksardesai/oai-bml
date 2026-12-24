"""Check removal of project 30 from both fitting and scoring on the original split."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .compare_components import MODELS, TARGETS, load
from .development import DRAWS, weighted_auc
from .development_folds import SEED, publish, require
from .measured_refit import NAME
from .repeat_folds import read_scores


def compare(d, refit, draws=DRAWS):
    keys = ["id", "side", "kl", "outer", "positive"]
    require(
        d[keys].equals(refit[keys]) and not d.duplicated(["id", "side"]).any(),
        "Held-out refit mismatch.",
    )
    people, person = np.unique(d.id, return_inverse=True)
    y = d.positive.to_numpy(int)
    functions = [weighted_auc(y, t[m].to_numpy()) for t in (d, refit) for m in MODELS]

    def ranks(w):
        a = np.array([fn(w) for fn in functions]).reshape(2, len(MODELS))
        a = np.column_stack((a, a[:, 2] - a[:, 0]))
        return np.vstack((a, a[1] - a[0]))

    rng = np.random.default_rng(SEED)
    point = ranks(np.ones(len(d)))
    runs = np.empty((draws, *point.shape))
    for i in range(draws):
        counts = np.bincount(
            rng.integers(len(people), size=len(people)), minlength=len(people)
        )
        runs[i] = ranks(counts[person])
    lo, hi = np.nanpercentile(runs, [2.5, 97.5], axis=0)
    return [
        {
            "fit": name,
            "model": k,
            "knees": len(d),
            "positive": int(y.sum()),
            "auroc": point[i, j],
            "low": lo[i, j],
            "high": hi[i, j],
        }
        for i, name in enumerate(("known", "measured", "change"))
        for j, k in enumerate((*MODELS, "U minus B"))
    ]


def run(root):
    tables, _, _ = load(root)
    rows = []
    for t in TARGETS:
        d = tables[SEED, t]
        d = d[d.project.isin(["22", "65"])].reset_index(drop=True)
        test = read_scores(root / f"private/{NAME}/s{SEED}/{t}.csv")
        require(
            len(test) == 1584 and test.id.nunique() == 1417, "Incomplete sensitivity."
        )
        for key, where in (("All", d.kl.between(0, 4)), ("KL 2", d.kl.eq(2))):
            rows.extend(
                {"group": key, "target": t, **r} for r in compare(d[where], test[where])
            )
    data = pd.DataFrame(rows)
    by = data.set_index(["group", "target", "fit", "model"])
    lines = [
        "# Training without the project that lacks composition scores",
        "",
        (
            "Sensitivity analysis on the original five-fold split only. The same 1,584 knees from 1,417 participants in projects 22 and 65 are evaluated in both columns. "
            "The first fit included 333 additional knees below the size threshold in project 30. "
            "The second excluded all of project 30 before training, model selection, recalibration and evaluation. "
            "All folds and training schedules were preserved. Removing a knee never moved the other knee across folds."
        ),
        "",
        "| Sample | Target | Model | Including size-negative knees in training | Only projects 22 and 65 in training | Difference (95% interval) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for group in ("All", "KL 2"):
        for target, label in (
            ("size", "Size only"),
            ("dominant", "Predominantly noncystic"),
        ):
            for model, title in (
                ("B", "Clinical + grades"),
                ("T", "X-ray"),
                ("U", "Combined"),
                ("U minus B", "Added X-ray value"),
            ):
                a, b, c = [
                    by.loc[(group, target, fit, model)]
                    for fit in ("known", "measured", "change")
                ]
                lines.append(
                    f"| {group} | {label} | {title} | {a.auroc:.4f} | {b.auroc:.4f} | {c.auroc:+.4f} ({c.low:+.4f} to {c.high:+.4f}) |"
                )
    lines.extend(
        [
            "",
            "AUROC differences use 2,000 paired participant bootstrap draws conditional on the saved scores. This is an internal sensitivity analysis. Restricting to scored projects also changes the population of interest.",
            "",
            "[Model intervals](measured.csv) · [Three-split comparison](comparison.md)",
            "",
        ]
    )
    publish(
        root,
        {
            "outputs/dev04/measured.md": "\n".join(lines).encode(),
            "outputs/dev04/measured.csv": data.to_csv(index=False).encode(),
        },
    )
    print("Verified composition-measured-only refit against matched evaluation scores.")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(cli.parse_args().root)
