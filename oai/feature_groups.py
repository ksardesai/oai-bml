"""Exploratory additions and leave-one-family-out checks on the same scoring population."""

import argparse
import os
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .development import DRAWS, predict, weighted_auc
from .development_folds import OUTER, SEED, publish, require
from .expanded_data import EXTRA, SCHEMES, TARGETS, datasets
from .expanded_fit import KEYS, designs, ridge
from .image_cohort import json_bytes
from .repeat_folds import read_scores

FAMILIES = {"O": "xros", "S": "xrsc", "C": "xrcy"}
NAMES = {"O": "Osteophytes", "S": "Sclerosis", "C": "Cysts"}
FULL = "OSC"
PARTS = [*FAMILIES, *("".join(p) for p in combinations(FAMILIES, 2))]


def additions(d, group):
    require(group in PARTS, "Unexpected grade subset.")
    extra = {
        k: v
        for k, v in EXTRA.items()
        if k.startswith(tuple(FAMILIES[i] for i in group))
    }
    require(len(extra) == 4 * len(group), "Unexpected feature family.")
    return designs(d, extra)["E"]


def refit(d, group):
    design = additions(d, group)
    x = design.to_numpy(float)
    y = d.positive.to_numpy(int)
    p = np.full(len(y), np.nan)
    book = {}
    for i in OUTER:
        test = d.outer.eq(i).to_numpy()
        inner = d[f"inner{i}"].to_numpy()
        require(np.array_equal(test, inner == 0), "Changed patient groups.")
        state, _ = ridge(x[~test], y[~test], inner[~test])
        state["columns"] = list(design)
        book[str(i)] = state
        p[test] = predict(state["fit"], x[test])
    require(np.isfinite(p).all(), "Incomplete grade comparison.")
    return p, book


def results(root, d, target, scheme):
    prefix = f"private/dev05/{target}/{scheme}/"
    standard = read_scores(root / prefix / "benchmark.csv")
    require(standard[KEYS].equals(d[KEYS]), "Wrong benchmark cohort.")
    output = standard[KEYS + ["B", "E"]].copy().rename(columns={"E": FULL})
    file = root / prefix / "groups.csv"
    if not file.exists():
        fits = {}
        for group in PARTS:
            output[group], fits[group] = refit(d, group)
        publish(
            root,
            {
                prefix + "group_states.json": json_bytes(fits),
                prefix + "groups.csv": output.to_csv(index=False).encode(),
            },
        )
    import json

    scores = read_scores(file)
    fits = json.loads((root / prefix / "group_states.json").read_bytes())
    require(
        scores[KEYS + ["B", FULL]].equals(output[KEYS + ["B", FULL]]),
        "Changed predictions.",
    )
    for group in PARTS:
        design = additions(d, group)
        for i in OUTER:
            ix = d.outer.eq(i)
            state = fits[group][str(i)]
            require(
                list(design) == state["columns"]
                and np.allclose(
                    scores.loc[ix, group],
                    predict(state["fit"], design.loc[ix].to_numpy(float)),
                    rtol=1e-12,
                    atol=1e-12,
                ),
                "Feature group replay failed.",
            )
    return scores


def evaluate(tables, draws=DRAWS):
    ref = tables[0]
    keys = ["id", "side", "positive", "kl"]
    models = ["B", *PARTS, FULL]
    y = ref.positive.to_numpy(int)
    people, person = np.unique(ref.id, return_inverse=True)
    require(all(t[keys].equals(ref[keys]) for t in tables), "Knee mismatch.")
    functions = [weighted_auc(y, t[m].to_numpy()) for t in tables for m in models]

    def value(w):
        vals = (
            np.array([f(w) for f in functions])
            .reshape(len(tables), len(models))
            .mean(axis=0)
        )
        lookup = dict(zip(models, vals, strict=True))
        return np.array(
            [
                [
                    lookup["B"],
                    lookup[g],
                    lookup[g] - lookup["B"],
                    lookup[FULL.replace(g, "")],
                    lookup[FULL],
                    lookup[FULL] - lookup[FULL.replace(g, "")],
                ]
                for g in FAMILIES
            ]
        )

    point = value(np.ones(len(ref)))
    require(
        np.isclose(point[0, 0], np.mean([roc_auc_score(y, t.B) for t in tables])),
        "Benchmark ranking mismatch.",
    )
    rng = np.random.default_rng(SEED)
    runs = []
    for _ in range(draws):
        counts = np.bincount(
            rng.integers(len(people), size=len(people)), minlength=len(people)
        )
        runs.append(value(counts[person]))
    lo, hi = np.nanpercentile(runs, [2.5, 97.5], axis=0)
    return [
        {
            "feature": NAMES[g],
            "knees": len(ref),
            "base": point[j, 0],
            "with_one": point[j, 1],
            "one_minus_base": point[j, 2],
            "one_low": lo[j, 2],
            "one_high": hi[j, 2],
            "without_one": point[j, 3],
            "full": point[j, 4],
            "full_minus_without": point[j, 5],
            "last_low": lo[j, 5],
            "last_high": hi[j, 5],
        }
        for j, g in enumerate(FAMILIES)
    ]


def run(root):
    _, sets = datasets(root)
    rows = []
    for target in TARGETS:
        tables = [results(root, sets[target, s][0], target, s) for s in SCHEMES]
        for scheme, frames in [("Participant", tables[:-1]), ("Center", tables[-1:])]:
            rows.extend(
                {"target": target, "validation": scheme, **r} for r in evaluate(frames)
            )
        print("Replayed all feature subsets for", target, flush=True)
    data = pd.DataFrame(rows)
    lines = [
        "# Which radiographic grades help?",
        "",
        (
            "The starting model uses age, sex, BMI, KL and both JSN grades. Each family contributes four regional scores. "
            "Adding one family to the starting model shows its stand-alone contribution. Adding it after both other families tests how much it adds beyond them. "
            "The models share cases and folds. Each has its own ridge penalty selected within the training set. Changes can overlap across correlated grades and should not be summed."
        ),
        "",
        "| Target | Validation | Added family | AUROC with this family alone added | Change from starting model (95% interval) | Change if added last (95% interval) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in data.itertuples():
        target = {"size": "Size", "dominant": "Noncystic", "matched": "Matched size"}[
            r.target
        ]
        lines.append(
            f"| {target} | {r.validation} | {r.feature} | {r.with_one:.3f} | {r.one_minus_base:+.4f} ({r.one_low:+.4f} to {r.one_high:+.4f}) | {r.full_minus_without:+.4f} ({r.last_low:+.4f} to {r.last_high:+.4f}) |"
        )
    lines += [
        "",
        (
            "Participant results average AUROCs across the three five-fold splits. Center results pool predictions from holding out each OAI center code once. "
            "Size uses all 1,659 completely graded knees. Matched size and predominantly noncystic results use the same 1,563 knees. "
            "Paired 95% intervals use 2,000 participant resamples and condition on fitted predictions. These are secondary exploratory comparisons without adjustment for multiple tests."
        ),
        "",
        "[Detailed values](feature_groups.csv) · [Main analysis](comparison.md)",
        "",
    ]
    publish(
        root,
        {
            "outputs/dev05/feature_groups.csv": data.to_csv(index=False).encode(),
            "outputs/dev05/feature_groups.md": "\n".join(lines).encode(),
        },
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args().root)
