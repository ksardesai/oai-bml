"""Test both sets of held-out predictions against one fixed composition endpoint."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit.audit import parts, sizes

from .compare_components import MODELS, TARGETS, load
from .compare_images import matched_auc
from .development import DRAWS, weighted_auc
from .development_folds import SEED, publish, require
from .repeat_folds import SEEDS, read_scores

METRICS = ("B", "T", "U", "U minus B")


def paired_rank(frames, mask, match=None, draws=DRAWS):
    """A fixed observed outcome for every model and every split."""
    base = frames[SEED, "dominant"].loc[mask].reset_index(drop=True)
    y = base.positive.to_numpy(int)
    require(np.unique(y).size == 2, "Missing composition class.")
    people, person = np.unique(base.id, return_inverse=True)
    strata = None if match is None else np.asarray(match)[mask]
    functions = []
    keys = ["id", "side"]
    for seed in SEEDS:
        for target in TARGETS:
            frame = frames[seed, target].loc[mask].reset_index(drop=True)
            require(
                frame[keys].equals(base[keys])
                and (target != "dominant" or frame.positive.equals(base.positive))
                and frame.outer.equals(
                    frames[seed, "dominant"].loc[mask].reset_index(drop=True).outer
                ),
                "Different held-out sets.",
            )
            for m in MODELS:
                scores = frame[m].to_numpy()
                functions.append(
                    weighted_auc(y, scores)
                    if strata is None
                    else matched_auc(y, scores, strata)
                )

    def evaluate(w):
        a = np.array([f(w) for f in functions]).reshape(len(SEEDS), 2, 3).mean(axis=0)
        full = np.column_stack((a, a[:, 2] - a[:, 0]))
        return np.vstack((full, full[1] - full[0]))

    point = evaluate(np.ones(len(y)))
    rng = np.random.default_rng(SEED)
    runs = []
    for _ in range(draws):
        weights = np.bincount(
            rng.integers(len(people), size=len(people)), minlength=len(people)
        )
        runs.append(evaluate(weights[person]))
    valid = np.asarray(runs)
    valid = valid[np.isfinite(valid).all(axis=(1, 2))]
    require(
        len(valid) > 0 and np.isfinite(point).all(),
        "Unavailable composition comparison.",
    )
    lo, hi = np.percentile(valid, [2.5, 97.5], axis=0)
    return [
        {
            "training": t,
            "model": m,
            "people": len(people),
            "knees": len(y),
            "positive": int(y.sum()),
            "auroc": point[i, k],
            "low": lo[i, k],
            "high": hi[i, k],
            "valid_draws": len(valid),
        }
        for i, t in enumerate((*TARGETS, "retraining delta"))
        for k, m in enumerate(METRICS)
    ]


def run(root):
    frames, _, _ = load(root)
    ref = frames[SEED, "size"]
    large = ref.positive.to_numpy(bool)
    strict = frames[SEED, "dominant"].positive.to_numpy(bool)
    raw = read_scores(root / "private/baseline04/paired.csv")
    paired = ref[["id", "side"]].merge(
        raw[["id", "side", *sizes, *parts]],
        on=["id", "side"],
        validate="one_to_one",
        how="left",
    )
    grade = paired[sizes].max(axis=1).to_numpy(int)
    fraction = np.where(
        paired[sizes].to_numpy() >= 2, paired[parts].to_numpy(), -1
    ).max(axis=1)
    require(
        np.array_equal(grade >= 2, large)
        and np.array_equal(fraction == 3, strict)
        and np.isfinite(fraction).all(),
        "Regional scoring mismatch.",
    )
    counts = np.bincount(fraction[large].astype(int), minlength=4)
    match = ref.kl.to_numpy()
    sets = [
        ("All", np.ones(len(large), bool), None),
        ("Projects 22 and 65", ref.project.isin(["22", "65"]).to_numpy(), None),
        ("Size-positive", large, None),
        ("Size-positive, same KL", large, match),
        ("Size-positive, same KL and maximum size grade", large, 10 * match + grade),
    ]
    records = []
    for name, mask, strata in sets:
        records.extend({"sample": name, **r} for r in paired_rank(frames, mask, strata))
    data = pd.DataFrame(records)
    index = data.set_index(["sample", "training", "model"])

    def value(group, arm, m):
        r = index.loc[(group, arm, m)]
        return f"{r.auroc:.3f} ({r.low:.3f} to {r.high:.3f})"

    lines = [
        "# Does the X-ray distinguish lesion composition?",
        "",
        (
            "Every column is evaluated against the same predominantly noncystic MRI endpoint. "
            "The first model learned the size-only label. The second learned the stricter same-region label. "
            "The change measures whether explicitly training for composition improves discrimination for that fixed target."
        ),
        "",
        (
            f"Among {large.sum():,} knees with a size grade ≥2 and known composition, {strict.sum():,} met the stricter threshold. "
            f"The highest noncystic fraction grade in a large region was 0 in {counts[0]}, 1 in {counts[1]}, "
            f"2 in {counts[2]} and 3 in {counts[3]} knees. Most size-positive controls had a mixed lesion. "
            "This comparison cannot establish the ability to separate pure cysts from edema."
        ),
        "",
        "| Evaluation group | Predictors | Size-trained | Composition-trained | Change |",
        "|---|---|---:|---:|---:|",
    ]
    for name, _, _ in sets:
        for k, label in zip(
            METRICS,
            (
                "Clinical + grades",
                "X-ray",
                "Combined",
                "Combined minus clinical + grades",
            ),
            strict=True,
        ):
            cells = [value(name, a, k) for a in (*TARGETS, "retraining delta")]
            lines.append("| " + " | ".join([name, label, *cells]) + " |")
    lines += [
        "",
        (
            "The restricted comparisons use MRI information only to define evaluation groups. No MRI feature was supplied as a predictor. "
            "Within the size-positive group, a successful ranking pairs a knee with a predominantly noncystic large lesion above one with a large lesion of lower noncystic fraction. "
            "The last two groups use only pairs with equal KL, then equal KL and equal maximum MOAKS size. These are descriptive checks on the original held-out scores, with no subgroup retraining or recalibration."
        ),
        "",
        (
            "Values are mean AUROCs or differences across three patient-grouped five-fold splits. Parentheses give paired 95% percentile intervals from 2,000 common participant resamples, conditional on the predictions. "
            "Both knees are kept together. These exploratory comparisons share patients and have no multiplicity correction."
        ),
        "",
        "[Detailed values](specificity.csv) · [Main comparison](comparison.md)",
        "",
    ]
    publish(
        root,
        {
            "outputs/dev04/specificity.md": "\n".join(lines).encode(),
            "outputs/dev04/specificity.csv": data.to_csv(index=False).encode(),
        },
    )
    print("Checked identical composition reference across all trained scores.")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(cli.parse_args().root)
