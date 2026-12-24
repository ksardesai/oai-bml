"""Evaluate locked out-of-fold knee probabilities. No model or threshold selection."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import root as solve
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from .development import (
    DRAWS,
    development_data,
    features,
    groups,
    measure,
    predict,
    weighted_auc,
)
from .development_folds import OUTER, SEED, publish, require

IMAGES = ("C", "D", "C_joint", "D_joint")
MODELS = ("A", "B", *IMAGES)
CONTRASTS = (("D", "B"), ("D_joint", "B"), ("D_joint", "D"), ("C_joint", "C"))
KEYS = ["id", "side"]
WITHIN = "Within KL"
FILES = {
    "baseline": "private/baseline04/paired.csv",
    "folds": "private/dev01/folds.csv",
    "coefficients": "private/dev01/ab_fits.json",
    "tabular": "private/dev01/ab_oof.csv",
    "images": "private/dev02/image_oof.csv",
    "headers": "private/cohort01/header_qc.csv",
}


def align(d, ab, images):
    """Require an exact one-to-one match, including every test label and fold."""
    joined = d.copy()
    fields = ["A", "B", "call_A", "call_B"]
    for source, extra, cols in (
        (ab, [], fields),
        (images, ["kl"], [m.lower() + s for m in IMAGES for s in ("", "_threshold")]),
    ):
        keys = [*KEYS, "outer", "positive", *extra]
        data = source[keys + cols].copy()
        require(
            not data.duplicated(KEYS).any()
            and len(data) == len(d)
            and data.positive.isin([0, 1]).all(),
            "Expected one prediction per knee and binary reference labels.",
        )
        data["positive"] = data.positive.astype(bool)
        joined = joined.merge(data, on=keys, validate="one_to_one")
        require(len(joined) == len(d), "Prediction, fold, label or KL mismatch.")
    for m in IMAGES:
        field = m.lower()
        threshold = field + "_threshold"
        require(
            joined[threshold].between(0, 1).all()
            and joined.groupby("outer")[threshold].nunique().eq(1).all(),
            "Expected one training threshold per outer fold for each image model.",
        )
        joined[m] = joined.pop(field)
        joined["call_" + m] = joined[m].ge(joined[threshold])
    for m in MODELS:
        require(
            joined[m].between(0, 1).all() and joined["call_" + m].isin([0, 1]).all(),
            "Invalid probability or operating point.",
        )
        joined["call_" + m] = joined["call_" + m].astype(bool)
    return joined


def check_tabular(d, saved):
    """Reproduce existing held-out clinical and grade predictions, without fitting."""
    for m in ("A", "B"):
        for i in OUTER:
            s = d[d.outer == i]
            fit = saved[m][str(i)]
            x = features(s, m)
            p = predict(fit, x.to_numpy(float))
            require(
                len(s) > 0
                and list(x) == fit["columns"]
                and np.allclose(p, s[m], rtol=1e-12, atol=1e-14)
                and np.array_equal(p >= fit["threshold"], s["call_" + m]),
                "Stored baseline predictions disagree with the trained coefficients.",
            )


def load(root):
    paths = {k: root / name for k, name in FILES.items()}
    hashes = {}
    for key, path in paths.items():
        require(path.is_file() and not path.is_symlink(), "Unexpected input path.")
        hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    meta = json.loads((root / "outputs/dev01/run.json").read_text())
    require(
        hashes["baseline"] == meta["paired_sha256"]
        and hashes["folds"] == meta["folds_sha256"],
        "Baseline data or assignments changed.",
    )

    def read(k, **kwargs):
        return pd.read_csv(
            paths[k], dtype={"id": str}, float_precision="round_trip", **kwargs
        )

    d = development_data(root)
    extra = read("baseline", usecols=[*KEYS, "days_to_mri_proxy", "person_fnih"])
    d = d.merge(extra, on=KEYS, how="left", validate="one_to_one")
    require(d.person_fnih.isin([0, 1]).all(), "Invalid project membership.")
    joined = align(d, read("tabular"), read("images"))
    check_tabular(joined, json.loads(paths["coefficients"].read_text()))
    return joined, hashes


def strata(d):
    yield from groups(d)
    yield "Recorded 0-30 days", d[d.days_to_mri_proxy.between(0, 30)]
    yield "Exclude AP tag", d[d["view"].ne("AP")]
    mismatch = (
        d["flags"]
        .str.split("|", regex=False)
        .map(lambda flags: "acquisition_date_mismatch" in flags)
    )
    yield "Exclude acquisition date conflict", d[~mismatch]
    yield "Exclude project 22 people", d[d.person_fnih.eq(0)]


def calibration(y, p):
    """Joint logistic calibration parameters for description only, never for inference."""
    # With a constant predictor or complete/quasi-separation no finite unique pair exists.
    missing = (np.nan, np.nan)
    if len(np.unique(y)) != 2 or np.min(p) <= 0 or np.max(p) >= 1:
        return missing
    a, b = p[y == 0], p[y == 1]
    if a.max() <= b.min() or b.max() <= a.min():
        return missing
    x = logit(p)
    mu, sd = x.mean(), x.std()
    z = np.column_stack((np.ones(len(y)), (x - mu) / sd))

    def equations(theta):
        prob = expit(z @ theta)
        return z.T @ (prob - y), (z.T * (prob * (1 - prob))) @ z

    result = solve(equations, [logit(y.mean()), 0.0], jac=True)
    if not np.isfinite(result.x).all() or np.max(np.abs(result.fun)) > 1e-7:
        return missing
    slope = result.x[1] / sd
    return result.x[0] - slope * mu, slope


def metrics(s, m):
    row = measure(s, m)
    y, p = s.positive.to_numpy(int), s[m].to_numpy(float)
    row["calibration_intercept"], row["calibration_slope"] = calibration(y, p)
    return row


def matched_auc(y, score, kl):
    """Reweight each same-grade AUROC by its positive-negative pair count per draw."""
    terms = []
    for grade in np.unique(kl):
        ix = np.flatnonzero(kl == grade)
        if 0 < y[ix].sum() < len(ix):
            terms.append((ix, y[ix], weighted_auc(y[ix], score[ix])))

    def evaluate(w):
        total, pairs = 0.0, 0.0
        for ix, outcome, auc in terms:
            weights = w[ix]
            pos = weights @ outcome
            n = pos * (weights.sum() - pos)
            if n:
                total += n * auc(weights)
                pairs += n
        return total / pairs if pairs else np.nan

    return evaluate


def bootstrap(s, draws=DRAWS, within=False):
    """One draw resamples people with both sides and every model kept together."""
    y = s.positive.to_numpy(int)
    people, person = np.unique(s.id, return_inverse=True)
    functions = {
        m: matched_auc(y, s[m].to_numpy(), s.kl.to_numpy())
        if within
        else weighted_auc(y, s[m].to_numpy())
        for m in MODELS
    }

    def values(w):
        v = {m: fn(w) for m, fn in functions.items()}
        for a, b in CONTRASTS:
            v[f"{a} minus {b}"] = v[a] - v[b]
        return v

    point = values(np.ones(len(s)))
    runs = np.full((draws, len(point)), np.nan)
    if np.isfinite(point["B"]):
        rng = np.random.default_rng(SEED)
        for k in range(draws):
            counts = np.bincount(
                rng.integers(len(people), size=len(people)), minlength=len(people)
            )
            runs[k] = list(values(counts[person]).values())
    valid = np.isfinite(runs).all(axis=1)
    bounds = (
        np.percentile(runs[valid], [2.5, 97.5], axis=0)
        if valid.any()
        else np.full((2, len(point)), np.nan)
    )
    return [
        {
            "metric": label,
            "auroc": value,
            "low": bounds[0, i],
            "high": bounds[1, i],
            "valid_draws": int(valid.sum()),
        }
        for i, (label, value) in enumerate(point.items())
    ]


def evaluate(d, draws=DRAWS):
    scores, intervals = [], []
    for group, s in strata(d):
        if s.empty:
            continue
        rows = {m: metrics(s, m) for m in MODELS}
        scores.extend({"group": group, **row} for row in rows.values())
        for row in bootstrap(s, draws):
            if row["metric"] in MODELS:
                require(
                    np.isclose(
                        row["auroc"], rows[row["metric"]]["auroc"], equal_nan=True
                    ),
                    "Pair count and ranking disagree.",
                )
            intervals.append({"group": group, **row})
    intervals.extend(
        {"group": WITHIN, **row} for row in bootstrap(d, draws, within=True)
    )
    folds = [
        {"outer": i, **metrics(s, m)} for i, s in d.groupby("outer") for m in MODELS
    ]
    return pd.DataFrame(scores), pd.DataFrame(intervals), pd.DataFrame(folds)


def report(scores, intervals, draws):
    ci = intervals.set_index(["group", "metric"])
    all_scores = scores[scores.group == "All"]
    overall = all_scores.iloc[0]

    def fmt(number, spec=".3f"):
        return format(number, spec) if np.isfinite(number) else "—"

    def delta(g, key):
        r = ci.loc[(g, key)]
        if not np.isfinite(r.auroc):
            return "—"
        return f"{r.auroc:+.4f} ({r.low:+.4f} to {r.high:+.4f})"

    lines = [
        "# Can radiographs improve BML discrimination beyond clinical and OA grades?",
        "",
        (
            f"Exploratory five-fold internal evaluation on {overall.knees:,} knees from "
            f"{overall.people:,} people. {overall.positive:,} knees ({overall.prevalence:.1%}) "
            "had at least one MOAKS size grade of 2 or 3 in ten tibiofemoral regions, "
            "including cysts. Final eligibility and image audit remain provisional."
        ),
        "",
        (
            f"The primary contrast, D minus B, was **{delta('All', 'D minus B')}** "
            "in AUROC with a paired 95% interval. For KL 2 alone the difference was "
            f"**{delta('KL 2', 'D minus B')}**."
        ),
        "",
        (
            "A uses age, sex and BMI. B adds KL and both joint-space narrowing grades. "
            "C uses image features from frozen ConvNeXt-Tiny. D adds the image score to B. "
            "C_joint and D_joint use an image head trained with auxiliary KL supervision. "
            "Each knee has one held-out probability per model. Both knees from a person "
            "share the same test fold."
        ),
        "",
        "## Held-out performance",
        "",
        "| Model | AUROC | Average precision | Brier | Calibration intercept | Slope | Sensitivity | Specificity | PPV | NPV |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in all_scores.itertuples():
        stats = [
            row.auroc,
            row.average_precision,
            row.brier,
            row.calibration_intercept,
            row.calibration_slope,
        ]
        rates = [row.sensitivity, row.specificity, row.ppv, row.npv]
        values = [row.model, *map(fmt, stats), *(fmt(x, ".1%") for x in rates)]
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            (
                "Operating points use each fold’s training-selected threshold targeting at "
                "least 90% sensitivity. The table reports achieved sensitivity. Calibration "
                "uses a joint intercept and slope for observed outcome versus the logit "
                "of held-out probability. These summaries leave predictions unchanged. "
                "A dash denotes an undefined estimate. Compare average precision with prevalence."
            ),
            "",
            "## Paired comparisons",
            "",
            "| Subgroup | Positive / knees | B | C | D | D minus B (95% interval) | C_joint | D_joint | D_joint minus B (95% interval) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for group in intervals.group.unique():
        count = "Same-grade pairs"
        if group != WITHIN:
            row = scores[scores.group.eq(group)].iloc[0]
            count = f"{row.positive:,} / {row.knees:,}"
        auc = {m: fmt(ci.loc[(group, m), "auroc"]) for m in MODELS}
        lines.append(
            f"| {group} | {count} | {auc['B']} | {auc['C']} | {auc['D']} | "
            f"{delta(group, 'D minus B')} | {auc['C_joint']} | {auc['D_joint']} | "
            f"{delta(group, 'D_joint minus B')} |"
        )
    lines.extend(
        [
            "",
            (
                f"Adding KL supervision changed image-only AUROC by {delta('All', 'C_joint minus C')} "
                f"and stacked AUROC by {delta('All', 'D_joint minus D')}. "
                "These secondary comparisons are exploratory."
            ),
            "",
            (
                f"All comparisons use {draws:,} paired participant bootstrap resamples "
                f"within each subgroup (seed {SEED}). Both knees and all scores travel together. "
                "Percentile intervals condition on the saved predictions and omit variation "
                "from refitting, split selection and other development choices. Intervals "
                "spanning zero leave the direction of the difference uncertain. "
                "Small strata have limited precision. No multiplicity adjustment was made."
            ),
            "",
            (
                "Within KL compares only positive and negative knees of identical KL grade, "
                "weighting by the number of eligible pairs in each draw. Symptomatic means "
                "ipsilateral frequent screening symptoms. The recorded 0–30 day sensitivity "
                "uses the existing five-series screening-to-MRI date proxy. Date offsets "
                "remain unverified. The AP sensitivity concerns the DICOM view tag. "
                "The acquisition-date sensitivity omits documented date mismatches only. "
                "Project 22 indicates FNIH participation. Each restriction is applied "
                "to the evaluation set alone, with the original predictions and cutoffs."
            ),
            "",
            (
                "[All subgroup metrics](metrics.csv) · [Paired AUROC intervals and valid draws]"
                "(intervals.csv) · [Outer fold metrics](outer_metrics.csv) · "
                "[Input digests and bootstrap settings](evaluation.json)"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def run(root):
    d, hashes = load(root)
    scores, intervals, folds = evaluate(d)
    metadata = {"inputs_sha256": hashes, "seed": SEED, "draws": DRAWS}
    publish(
        root,
        {
            "outputs/dev02/metrics.csv": scores.to_csv(index=False).encode(),
            "outputs/dev02/intervals.csv": intervals.to_csv(index=False).encode(),
            "outputs/dev02/outer_metrics.csv": folds.to_csv(index=False).encode(),
            "outputs/dev02/evaluation.json": (
                json.dumps(metadata, indent=2, sort_keys=True) + "\n"
            ).encode(),
            "outputs/dev02/comparison.md": report(scores, intervals, DRAWS).encode(),
        },
    )
    print("Verified predictions and paired AUROC comparisons across", len(d), "knees.")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    with threadpool_limits(limits=1):
        run(cli.parse_args().root)
