"""Audit positive-case counts and conditional sampling uncertainty by KL band."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from . import compare_multitask as source
from . import medial_labels
from .development import DRAWS
from .development_folds import INNER, OUTER, SEED, publish, require

BANDS = ("KL 0–1", "KL 3–4")
SCOPE = ("All pairs", "Same grade")


def counts(d, target):
    positives = d.loc[d[target]]
    return len(d), d.id.nunique(), len(positives), positives.id.nunique()


def grouped_scores(tables, *, seeds=source.SEEDS, column="more"):
    """Exact positive-negative pair credit averaged over the supplied rankings."""
    first = tables[seeds[0], "size"]
    grades = first.kl.to_numpy()
    eligible = grades != 2
    ids, who = np.unique(first.id.to_numpy()[eligible], return_inverse=True)
    grades = grades[eligible]
    summary, pairs = {}, {}
    for t in source.TARGETS:
        d = tables[seeds[0], t]
        keys = [*source.KEYS, "kl"]
        require(
            d[keys].equals(first[keys])
            and all(
                tables[s, t][[*keys, "positive"]].equals(d[[*keys, "positive"]])
                for s in seeds
            ),
            "Inconsistent reference or order across splits.",
        )
        y = d.positive.to_numpy(bool)[eligible]
        for band, mask in zip(BANDS, (grades < 2, grades > 2), strict=True):
            sub = d.loc[eligible].loc[mask].rename(columns={"positive": "observed"})
            summary[t, band] = counts(sub, "observed")
            pos, neg = np.flatnonzero(mask & y), np.flatnonzero(mask & ~y)
            credit = np.zeros((len(pos), len(neg)))
            same = grades[pos, None] == grades[neg]
            for seed in seeds:
                p = tables[seed, t][column].to_numpy()[eligible]
                diff = p[pos, None] - p[neg]
                scores = (diff > 0) + 0.5 * (diff == 0)
                require(
                    np.isclose(scores.mean(), roc_auc_score(y[mask], p[mask])),
                    "Pair comparison mismatch.",
                )
                exact = 0.0
                for grade in np.unique(grades[mask]):
                    ix = grades == grade
                    n = int(y[ix].sum()) * int((~y[ix]).sum())
                    if n:
                        exact += n * roc_auc_score(y[ix], p[ix])
                require(
                    np.isclose(scores[same].mean(), exact / same.sum()),
                    "Within-grade AUROC mismatch.",
                )
                credit += scores / len(seeds)
            pairs[t, band] = (who[pos], who[neg], credit, same.astype(float))
    return len(ids), summary, pairs


def intervals(tables, draws=DRAWS, *, seeds=source.SEEDS, column="more"):
    n, summary, pairs = grouped_scores(tables, seeds=seeds, column=column)
    # One shared draw preserves all knees, both outcomes and every split.
    rng = np.random.default_rng(SEED)
    scores = {k: np.full((draws + 1, 2), np.nan) for k in pairs}
    for begin in range(0, draws + 1, 125):
        m = min(125, draws + 1 - begin)
        sample = rng.integers(n, size=(m, n)) + n * np.arange(m)[:, None]
        w = np.bincount(sample.ravel(), minlength=m * n).reshape(m, n).astype(float)
        if begin + m == draws + 1:
            w[-1] = 1.0
        for k, (ix, jx, matrix, same) in pairs.items():
            a, b = w[:, ix], w[:, jx]
            numer = np.stack(
                [((a @ mat) * b).sum(axis=1) for mat in (matrix, matrix * same)], axis=1
            )
            denom = np.stack(
                [a.sum(1) * b.sum(1), ((a @ same) * b).sum(axis=1)], axis=1
            )
            scores[k][begin : begin + m] = np.divide(
                numer, denom, out=np.full_like(numer, np.nan), where=denom > 0
            )
    result = {}
    for t in source.TARGETS:
        low, high = (scores[t, b] for b in BANDS)
        for j, scope in enumerate(SCOPE):
            for name, observed in zip(
                (*BANDS, "Difference"), (low, high, high - low), strict=True
            ):
                arr = observed[:, j]
                require(np.isfinite(arr).all(), "Undefined bootstrap AUROC.")
                a, b = np.percentile(arr[:-1], [2.5, 97.5])
                result[t, scope, name] = (arr[-1], a, b)
    return summary, result


def medial_sample(root):
    base = medial_labels.checked_data(root)
    ref = medial_labels.labels(root, base)
    require(
        (root / medial_labels.REFERENCE).read_bytes()
        == ref.to_csv(index=False).encode(),
        "Reference file changed.",
    )
    path = root / f"private/dev03/s{SEED}/folds.csv"
    manifest = pd.read_csv(root / "outputs/dev03/repeat_partitions.csv").set_index(
        "seed", verify_integrity=True
    )
    require(
        hashlib.sha256(path.read_bytes()).hexdigest() == manifest.at[SEED, "sha256"],
        "Unexpected patient assignment.",
    )
    folds = pd.read_csv(path, dtype={"id": str})
    require(folds.equals(base[folds.columns]), "Original assignments differ.")
    keep = ref.dominant.notna()
    for t in source.TARGETS:
        rows = (
            base.loc[keep]
            .assign(positive=ref.loc[keep, t].astype(bool))
            .reset_index(drop=True)
        )
        medial_labels.verify(rows, folds.loc[keep].reset_index(drop=True))
    return ref.loc[keep].merge(folds, on=source.KEYS, validate="one_to_one")


def fold_support(d, t):
    groups = {
        "Outer training": [],
        "Outer test": [],
        "Inner training": [],
        "Inner validation": [],
    }
    for i in OUTER:
        held = d.outer == i
        groups["Outer training"].append(counts(d[~held], t))
        groups["Outer test"].append(counts(d[held], t))
        for j in INNER:
            valid = d[f"inner{i}"] == j
            groups["Inner training"].append(counts(d[~held & ~valid], t))
            groups["Inner validation"].append(counts(d[valid], t))
    return groups


def report(summary, results, medial, draws):
    def fmt(v, signed=False):
        fmt = "+.3f" if signed else ".3f"
        a, b, c = (format(x, fmt) for x in v)
        return f"{a} ({b} to {c})"

    lines = [
        "# How many early-grade knees have a positive MRI?",
        "",
        (
            "Early grades include many knees and few positive cases. Fewer positive training examples may limit learning. "
            "Fewer positive test examples reduce precision. The available results cannot separate training scarcity from "
            "differences in radiographic appearance, disease severity, project selection or model limitations."
        ),
        "",
        "## Positive knees and people in the matched cohorts",
        "",
        "| Region | KL | Knees | People | BML knees (people) | BME proxy knees (people) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for region in ("Tibiofemoral", "Medial tibial"):
        for i, b in enumerate(BANDS):
            g = medial[medial.kl < 2] if not i else medial[medial.kl > 2]
            a, c = (
                summary[t, b] if region == "Tibiofemoral" else counts(g, t)
                for t in source.TARGETS
            )
            lines.append(
                f"| {region} | {b} | {a[0]:,} | {a[1]:,} | {a[2]} ({a[3]}) | {c[2]} ({c[3]}) |"
            )
    lines.extend(
        [
            "",
            (
                "The two cohorts each require known composition status for their own region. A large lesion with missing composition "
                "can exclude a knee from one comparison while leaving it eligible for the other. The proxy requires size ≥2 and "
                "a noncystic share above 66% in the same region. A person with knees in different bands counts in both."
            ),
            "",
            "## Whole-knee X-ray model for tibiofemoral outcomes",
            "",
            "| Outcome | Pairs | KL 0–1 AUROC | KL 3–4 AUROC | Higher minus lower KL |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for t in source.TARGETS:
        for scope in SCOPE:
            values = [
                fmt(results[t, scope, b], b == "Difference")
                for b in (*BANDS, "Difference")
            ]
            lines.append("| " + " | ".join([source.LABELS[t], scope, *values]) + " |")
    lines.extend(
        [
            "",
            (
                "The extended image-only model learned both lesion outcomes and KL grade, with extra knees for KL training. "
                "All pairs allows comparisons across different grades in each band. Same grade restricts positive–negative "
                "pairs to a single KL grade and gives each eligible pair equal weight. KL 2 is outside both bands. "
                "The groups differ in disease spectrum as well as case counts."
            ),
            "",
            (
                f"AUROCs average the three patient-grouped five-fold splits after ranking in each. The 95% intervals use {draws:,} "
                "paired participant bootstrap resamples from the union of both bands, preserving bilateral knees, outcomes, splits "
                "and any overlap between bands. These intervals condition on the fitted scores. They omit uncertainty from "
                "retraining and cannot estimate how much a larger training sample would help."
            ),
            "",
            "## Medial tibial outcomes in the original KL 0–1 folds",
            "",
            "| Outcome | Partition | Folds | Positive knees per fold | Positive people per fold | Folds with zero positives |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for t in source.TARGETS:
        for name, values in fold_support(medial[medial.kl < 2], t).items():
            m = np.array(values)
            lines.append(
                f"| {source.LABELS[t]} | {name} | {len(values)} | {m[:, 2].min()}–{m[:, 2].max()} | {m[:, 3].min()}–{m[:, 3].max()} | {(m[:, 2] == 0).sum()} |"
            )
    lines.extend(
        [
            "",
            (
                "The medial counts restrict each fold to matched KL 0–1 knees. The model also sees higher grades. "
                "An empty positive cell for this subgroup does not mean the full fold lacks positive cases. "
                "Repeated splits reuse participants and add no independent cases."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def run(root):
    tables, _, hashes = source.load(root, ("more",))
    prior = json.loads((root / "outputs/dev06/more/evaluation.json").read_bytes())[
        "inputs_sha256"
    ]
    require(
        all(prior[k] == v for k, v in hashes.items()), "Original score files changed."
    )
    summary, results = intervals(tables)
    medial = medial_sample(root)
    markdown = report(summary, results, medial, DRAWS)
    publish(root, {"outputs/dev07/low_kl_support.md": markdown.encode()})
    print(markdown)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(cli.parse_args().root)
