"""Evaluate frozen and tuned models across locked participant partitions."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import development_folds as grouped
from .compare_images import KEYS, WITHIN, matched_auc, metrics, strata
from .development import DRAWS, weighted_auc
from .development_folds import SEED, publish, require
from .repeat_folds import SEEDS, partitions

MODELS = ("B", "C", "D", "T", "U")
CONTRASTS = (("U", "B"), ("U", "D"), ("T", "C"), ("D", "B"))
LABELS = (*MODELS, *(f"{a} minus {b}" for a, b in CONTRASTS))
REFERENCE = [*KEYS, "positive", "kl"]
PRED_KEYS = [*REFERENCE, "outer"]
PAIR_GROUPS = {WITHIN: "kl", "Same test fold": "outer"}


def align(d, folds, frozen, tune):
    """Reconcile frozen and tuned held-out predictions on the same reference knees."""
    joined = d.merge(folds[KEYS + ["outer"]], on=KEYS, validate="one_to_one")
    require(len(joined) == len(d) == len(folds), "Unexpected fold keys.")
    for source, names in ((frozen, MODELS[:3]), (tune, MODELS[3:])):
        keep = [*PRED_KEYS, *names, *("call_" + m for m in names)]
        scores = source[keep].copy()
        require(
            len(scores) == len(d)
            and not scores.duplicated(KEYS).any()
            and scores.positive.isin([0, 1]).all(),
            "Expected a unique prediction for each study knee.",
        )
        scores["positive"] = scores.positive.astype(bool)
        joined = joined.merge(scores, on=PRED_KEYS, validate="one_to_one")
        require(len(joined) == len(d), "Prediction fold, reference or KL mismatch.")
    for m in MODELS:
        call = "call_" + m
        require(
            joined[m].between(0, 1).all() and joined[call].isin([0, 1]).all(),
            "Invalid probability or binary call.",
        )
        joined[call] = joined[call].astype(bool)
        # Check consistency only. Never derive a threshold from the held-out outcomes.
        for _, group in joined.groupby("outer"):
            yes = group[call]
            if yes.any() and not yes.all():
                require(
                    group.loc[yes, m].min() > group.loc[~yes, m].max(),
                    "Operating calls conflict with a single cutoff per fold.",
                )
    return joined


def load(root):
    hashes = {}

    def read(name, **kwargs):
        path = root / "private" / name
        require(
            path.is_file() and not path.is_symlink() and not path.parent.is_symlink(),
            "Missing or unsafe evaluation input.",
        )
        raw = path.read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        return pd.read_csv(
            io.BytesIO(raw), dtype={"id": str}, float_precision="round_trip", **kwargs
        )

    data = grouped.load(root)
    original = read("dev01/folds.csv")
    extra = read(
        "baseline04/paired.csv",
        usecols=[*KEYS, "frequent", "person_fnih", "days_to_mri_proxy"],
    )
    meta = json.loads((root / "outputs/dev01/run.json").read_bytes())
    require(
        hashes["dev01/folds.csv"] == meta["folds_sha256"]
        and hashes["baseline04/paired.csv"] == meta["paired_sha256"],
        "The original acquisition data or assignments changed.",
    )
    cohort = data[REFERENCE + ["view", "flags"]].merge(
        extra, on=KEYS, how="left", validate="one_to_one"
    )
    require(cohort.person_fnih.isin([0, 1]).all(), "Missing project membership.")
    tables = {}
    for seed in SEEDS:
        prefix = f"dev03/s{seed}/"
        folds = read(prefix + "folds.csv")
        grouped.verify(data, folds)
        require(folds.equals(partitions(data, seed)), "Partition seed mismatch.")
        if seed == SEED:
            require(folds.equals(original), "Original assignment changed.")
        tables[seed] = align(
            cohort, folds, read(prefix + "frozen.csv"), read(prefix + "tune.csv")
        )
    return tables, hashes


def bootstrap(tables, draws=DRAWS, within=None):
    """Draw the same participants in all repeats. Average AUROCs only after ranking."""
    first = tables[SEED]
    y = first.positive.to_numpy(int)
    people, person = np.unique(first.id, return_inverse=True)
    functions = []
    for seed in SEEDS:
        frame = tables[seed]
        require(
            frame[REFERENCE].equals(first[REFERENCE]), "Inconsistent repeated cohort."
        )
        functions.append(
            [
                matched_auc(y, frame[m].to_numpy(), frame[within].to_numpy())
                if within
                else weighted_auc(y, frame[m].to_numpy())
                for m in MODELS
            ]
        )

    def values(weights):
        rows = []
        for functions_for_seed in functions:
            ranks = {
                m: fn(weights) for m, fn in zip(MODELS, functions_for_seed, strict=True)
            }
            rows.append([*ranks.values(), *(ranks[a] - ranks[b] for a, b in CONTRASTS)])
        return np.asarray(rows)

    point = values(np.ones(len(y)))
    runs = np.full((draws, len(SEEDS), len(LABELS)), np.nan)
    if np.isfinite(point).all():
        rng = np.random.default_rng(SEED)
        for draw in range(draws):
            counts = np.bincount(
                rng.integers(len(people), size=len(people)), minlength=len(people)
            )
            runs[draw] = values(counts[person])
    valid = runs[np.isfinite(runs).all(axis=(1, 2))]

    def bounds(samples):
        if len(samples):
            return np.percentile(samples, [2.5, 97.5], axis=0)
        return np.full((2, *samples.shape[1:]), np.nan)

    lo, hi = bounds(valid)
    # The resampling unit is the participant, never the seed or fold.
    mean_lo, mean_hi = bounds(valid.mean(axis=1))
    intervals = [
        {
            "seed": seed,
            "metric": label,
            "auroc": point[j, k],
            "low": lo[j, k],
            "high": hi[j, k],
            "valid_draws": len(valid),
        }
        for j, seed in enumerate(SEEDS)
        for k, label in enumerate(LABELS)
    ]
    stability = [
        {
            "metric": label,
            "mean_auroc": point[:, k].mean(),
            "min_auroc": point[:, k].min(),
            "max_auroc": point[:, k].max(),
            "low": mean_lo[k],
            "high": mean_hi[k],
            "valid_draws": len(valid),
        }
        for k, label in enumerate(LABELS)
    ]
    return intervals, stability


def evaluate(tables, draws=DRAWS):
    scores, intervals, stability = [], [], []
    for g, group in [
        *strata(tables[SEED]),
        *((name, tables[SEED]) for name in PAIR_GROUPS),
    ]:
        if group.empty:
            continue
        subset = {seed: tables[seed].loc[group.index] for seed in SEEDS}
        ci, spread = bootstrap(subset, draws, within=PAIR_GROUPS.get(g))
        intervals.extend({"group": g, **row} for row in ci)
        stability.extend({"group": g, **row} for row in spread)
        if g in PAIR_GROUPS:
            continue
        for row in ci:
            seed, m = row["seed"], row["metric"]
            if m in MODELS:
                result = metrics(subset[seed], m)
                require(
                    np.isclose(result["auroc"], row["auroc"], equal_nan=True),
                    "Inconsistent ranking calculation.",
                )
                scores.append({"seed": seed, "group": g, **result})
    folds = [
        {"seed": seed, "outer": i, **metrics(group, m)}
        for seed in SEEDS
        for i, group in tables[seed].groupby("outer")
        for m in MODELS
    ]
    return tuple(pd.DataFrame(items) for items in (scores, intervals, stability, folds))


def report(scores, intervals, stability, draws):
    info = scores[scores.seed.eq(SEED) & scores.model.eq("B")].set_index("group")
    all_rows = info.loc["All"]
    ci = intervals.set_index(["seed", "group", "metric"])
    summary = stability.set_index(["group", "metric"])

    def fmt(x, spec=".3f"):
        return format(x, spec) if np.isfinite(x) else "—"

    def change(seed, group, name):
        row = ci.loc[(seed, group, name)]
        return f"{fmt(row.auroc, '+.4f')} ({fmt(row.low, '+.4f')} to {fmt(row.high, '+.4f')})"

    def spread(group, name):
        row = summary.loc[(group, name)]
        return f"{fmt(row.min_auroc, '+.4f')} to {fmt(row.max_auroc, '+.4f')}"

    lines = [
        "# Frozen and fine-tuned radiograph models",
        "",
        (
            f"Three patient-grouped five-fold evaluations used the same {int(all_rows.knees):,} "
            f"knees in {int(all_rows.people):,} people. {int(all_rows.positive):,} knees "
            f"({all_rows.prevalence:.1%}) had at least one MOAKS size grade ≥2 "
            "in ten tibiofemoral regions, including cysts. Eligibility is provisional."
        ),
        "",
        (
            "B uses age, sex, BMI, KL grade and both joint-space narrowing grades. "
            "C uses a frozen ConvNeXt-Tiny encoder. T fine-tunes the last projection, channel scales and final normalization. "
            "D adds C’s image score to the clinical and grade variables. U adds T’s score."
        ),
        "",
        (
            f"On the original split, adding the tuned image score changed AUROC by "
            f"**{change(SEED, 'All', 'U minus B')}** overall and "
            f"**{change(SEED, 'KL 2', 'U minus B')}** within KL 2. "
            "Parentheses give paired 95% intervals."
        ),
        "",
        "## Overall AUROC by split",
        "",
        "| Split seed | B | C | D | T | U | U minus B | U minus D | T minus C | D minus B |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed in SEEDS:
        row = [str(seed)]
        row.extend(fmt(ci.loc[(seed, "All", m), "auroc"]) for m in MODELS)
        row.extend(
            fmt(ci.loc[(seed, "All", f"{a} minus {b}"), "auroc"], "+.4f")
            for a, b in CONTRASTS
        )
        lines.append("| " + " | ".join(row) + " |")
    lines.extend(
        [
            "",
            "## Added value across the three splits",
            "",
            "| Group | Positive / knees | U minus B mean (95% interval) | U minus B range | U minus D range | D minus B range |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for g in ("All", *PAIR_GROUPS, "KL 2", "KL 0-2", "Symptomatic KL 0-2", "KL 0-1"):
        if g not in PAIR_GROUPS and g not in info.index:
            continue
        count = "Same-grade pairs" if g == WITHIN else "Same-fold pairs"
        if g not in PAIR_GROUPS:
            count = f"{int(info.loc[g, 'positive']):,} / {int(info.loc[g, 'knees']):,}"
        row = summary.loc[(g, "U minus B")]
        avg = f"{fmt(row.mean_auroc, '+.4f')} ({fmt(row.low, '+.4f')} to {fmt(row.high, '+.4f')})"
        fields = [
            g,
            count,
            avg,
            *(spread(g, k) for k in ("U minus B", "U minus D", "D minus B")),
        ]
        lines.append("| " + " | ".join(fields) + " |")
    lines.extend(
        [
            "",
            (
                "Ranges show minimum and maximum observed differences. The three splits reuse "
                "the same participants and cannot establish independent replication. Within KL "
                "compares positive and negative knees of identical grade, weighted by their "
                "number of pairs in each draw. Same test fold restricts comparisons to knees scored by the same model fit. Symptomatic denotes ipsilateral frequent "
                "screening symptoms."
            ),
            "",
            "## Original split operating points and calibration",
            "",
            "| Model | Average precision | Brier | Calibration intercept | Slope | Sensitivity | Specificity | PPV | NPV |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in scores[scores.seed.eq(SEED) & scores.group.eq("All")].itertuples():
        values = [
            r.average_precision,
            r.brier,
            r.calibration_intercept,
            r.calibration_slope,
        ]
        rates = [r.sensitivity, r.specificity, r.ppv, r.npv]
        fields = [r.model, *map(fmt, values), *(fmt(x, ".1%") for x in rates)]
        lines.append("| " + " | ".join(fields) + " |")
    lines.extend(
        [
            "",
            (
                "Each fold uses the training-selected cutoff targeting ≥90% sensitivity. "
                "The table reports sensitivity achieved in held-out knees. Joint logistic "
                "calibration intercepts and slopes describe the held-out probabilities. "
                "A dash indicates an undefined estimate."
            ),
            "",
            (
                f"Each subgroup used {draws:,} paired participant bootstrap draws. Each person’s "
                "eligible knees, models and split predictions travel together. We averaged the "
                "three split-specific AUROC differences in each draw, keeping scores separate. "
                "Percentile intervals condition on these predictions and partitions, omitting "
                "uncertainty from refitting or choosing further splits. Small subgroups may be "
                "imprecise. Comparisons are exploratory without multiplicity adjustment."
            ),
            "",
            (
                "[Metrics](metrics.csv) · [Intervals by split](intervals.csv) · "
                "[Mean contrasts and spread](stability.csv) · [Outer folds](outer_metrics.csv) · "
                "[Inputs and bootstrap settings](evaluation.json)"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def run(root):
    tables, hashes = load(root)
    scores, intervals, stability, folds = evaluate(tables)
    meta = {
        "split_seeds": SEEDS,
        "bootstrap_seed": SEED,
        "draws": DRAWS,
        "inputs_sha256": hashes,
    }
    outputs = {
        "metrics.csv": scores.to_csv(index=False),
        "intervals.csv": intervals.to_csv(index=False),
        "stability.csv": stability.to_csv(index=False),
        "outer_metrics.csv": folds.to_csv(index=False),
        "evaluation.json": json.dumps(meta, indent=2, sort_keys=True) + "\n",
        "comparison.md": report(scores, intervals, stability, DRAWS),
    }
    publish(
        root, {f"outputs/dev03/{k}": value.encode() for k, value in outputs.items()}
    )
    print(
        "Verified frozen and tuned predictions across", len(tables), "patient splits."
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    with threadpool_limits(limits=1):
        run(parser.parse_args().root)
