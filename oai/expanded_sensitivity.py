"""Check the role of project coverage and lesion composition using fixed predictions."""

import argparse
import os
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from .compare_expanded import DRAWS, RANDOM, REF, SCHEMES, bootstrap, load
from .development_folds import publish, require
from .expanded_data import datasets

SUBSETS = (
    ("Projects 22 and 65", "matched", None),
    ("Projects 22 and 65", "dominant", None),
    ("BML-positive knees", "dominant", None),
    ("BML-positive knees", "dominant", "kl"),
)


def evaluate(tables, reference, draws=DRAWS):
    """Restrict only after matching cohort order, site assignments and outcomes."""
    keys = [k for k in REF if k != "positive"]
    for scheme in SCHEMES:
        m = tables["matched"][scheme]
        d = tables["dominant"][scheme]
        require(
            d[keys].equals(reference[keys])
            and m[keys + ["outer"]].equals(d[keys + ["outer"]])
            and d.positive.equals(reference.positive)
            and (m.positive | ~d.positive).all(),
            "Mismatched cohorts, assignments or outcomes.",
        )
    measured = reference.project.isin(["22", "65"])
    lesion = tables["matched"]["site"].positive
    require(
        (measured | reference.project.eq("30")).all() and not lesion[~measured].any(),
        "Unexpected project or composition coverage.",
    )
    rows = []
    for group, target, within in SUBSETS:
        mask = lesion if group == "BML-positive knees" else measured
        part = {s: t.loc[mask] for s, t in tables[target].items()}
        for row in bootstrap(part, draws=draws, within=within):
            rows.append(
                dict(group=group, target=target, pairs_within=within or "all", **row)
            )
    return pd.DataFrame(rows)


def report(df):
    lines = [
        "# Does the score distinguish lesion composition?",
        "",
        (
            "The first two analyses exclude project 30 at evaluation because it has no noncystic scores. "
            "In the main matched comparison its eligible knees are all size-negative. "
            "The next two analyses keep only knees with a size grade of at least 2. "
            "They test whether the BME proxy models can distinguish predominantly noncystic lesions from "
            "the other size-positive cases. The last analysis compares knees at the same KL grade, "
            "weighting each grade by its number of positive–negative pairs."
        ),
        "",
        "| Evaluation subset | Outcome | Positive / knees | Validation | Original | Expanded | Image | Expanded + image | Image gain (95% interval) |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for group, target, within in SUBSETS:
        sub = df[
            (df.group == group)
            & (df.target == target)
            & (df.pairs_within == (within or "all"))
        ]
        for scheme in (RANDOM, "site"):
            scores = sub[sub.scheme == scheme].set_index("metric")
            delta = scores.loc["V minus E"]
            label = "BML" if target == "matched" else "BME proxy"
            validation = "Patient splits" if scheme == RANDOM else "Held-out sites"
            values = [
                group + (", same KL" if within else ""),
                label,
                f"{int(delta.positive):,} / {int(delta.knees):,}",
                validation,
            ]
            values.extend(f"{scores.at[k, 'auroc']:.3f}" for k in ("B", "E", "T", "V"))
            values.append(f"{delta.auroc:+.4f} ({delta.low:+.4f} to {delta.high:+.4f})")
            lines.append("| " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            (
                "These are exploratory restrictions of the held-out predictions. Training is unchanged. "
                "The last two analyses require MRI information for selection and cannot be used to screen patients. "
                "Lesion size, number and location can still vary. The proxy is defined by size ≥2 and noncystic "
                "fraction grade 3 in the same region. It does not identify pure edema. "
                f"Intervals use {DRAWS:,} paired resamples of participants with predictions held fixed."
            ),
            "",
            "[All intervals](sensitivity.csv) · [Main results](comparison.md)",
            "",
        ]
    )
    return "\n".join(lines)


def run(root):
    _, assignments = datasets(root)
    tables = {k: load(root, assignments, k)[0] for k in ("matched", "dominant")}
    results = evaluate(tables, assignments["dominant", "site"][0])
    publish(
        root,
        {
            "outputs/dev05/sensitivity.csv": results.to_csv(index=False).encode(),
            "outputs/dev05/sensitivity.md": report(results).encode(),
        },
    )
    print("Verified project and composition analyses.")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args().root)
