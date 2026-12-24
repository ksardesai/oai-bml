"""Post hoc whole-knee discrimination by MRI compartment on held-out OAI sites."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from . import combined_compare as score
from . import combined_labels as labels
from . import medial_joint
from .development_folds import publish, require

IMAGES = ("whole", "medial", "lateral", "fusion")
COMPARATORS = ("whole", "medial")
METRICS = (*IMAGES, *("fusion minus " + k for k in COMPARATORS))
GROUPS = ("Medial only", "Lateral only", "Both")
OUTPUT = "outputs/dev10/"


def align(tables, medial, lateral, whole):
    """Check the original ten-subregion target, side, site and eligibility for both tasks."""
    require(
        medial_joint.union(medial, lateral).equals(whole)
        and set(score.ARMS["whole"]) == set(IMAGES)
        and set(tables) == set(score.TARGETS),
        "Whole-knee definition or model list changed.",
    )
    keep = whole.dominant.notna()
    ref = whole[keep].reset_index(drop=True)
    require(
        all(
            part.loc[keep, "dominant"].notna().all()
            and (part["size"] | ~part.dominant.fillna(False)).all()
            for part in (medial, lateral)
        ),
        "Unknown compartment assignment or inconsistent composition.",
    )
    data = {}
    for t in score.TARGETS:
        d = tables[t]["site"]
        require(
            len(d) == len(ref)
            and not d.duplicated(score.KEYS).any()
            and d.positive.isin([True, False]).all()
            and all(d[m].between(0, 1).all() for m in score.MODELS["whole"]),
            "Invalid or incomplete site scores.",
        )
        aligned = ref[score.KEYS].merge(
            d, on=score.KEYS, how="left", sort=False, validate="one_to_one"
        )
        require(
            aligned[medial_joint.KEYS].equals(ref[medial_joint.KEYS])
            and aligned.positive.equals(ref[t].astype(bool))
            and aligned.site.map(score.CODES).equals(aligned.outer)
            and set(aligned.site) == set(score.CODES)
            and aligned.groupby("id").site.nunique().eq(1).all(),
            "Mismatched knee, MRI target or enrollment code.",
        )
        for field, part in [("medial_case", medial), ("lateral_case", lateral)]:
            aligned[field] = part.loc[keep, t].to_numpy(bool)
        data[t] = aligned
    same = [k for k in score.COHORT if k != "positive"]
    require(
        data["size"][same].equals(data["dominant"][same]),
        "Paired test assignments differ.",
    )
    return data


def evaluate(data, draws=score.DRAWS):
    """Subset fixed predictions, preserving an identical set of controls per endpoint."""
    rows = []
    for t in score.TARGETS:
        d = data[t]
        a, b = d.medial_case, d.lateral_case
        control = ~a & ~b
        require((~d.positive).equals(control), "Incorrect reference controls.")
        for category, case in zip(GROUPS, (a & ~b, ~a & b, a & b), strict=True):
            sample = d.loc[case | control]
            require(sample.positive.nunique() == 2, "Missing MRI cases or controls.")
            for row in score.bootstrap({"site": sample}, "whole", draws=draws):
                if row["metric"] in METRICS:
                    rows.append(
                        {
                            "target": t,
                            "category": category,
                            "negative": int(control.sum()),
                            "negative_people": d.loc[control, "id"].nunique(),
                            **row,
                        }
                    )
    frame = pd.DataFrame(rows)
    index = ["target", "category", "metric"]
    require(
        len(frame) == len(METRICS) * len(score.TARGETS) * len(GROUPS)
        and not frame.duplicated(index).any()
        and frame.groupby("target").negative.nunique().eq(1).all()
        and frame.valid_draws.gt(0).all(),
        "Incomplete paired estimates.",
    )
    pivot = frame.pivot(index=index[:-1], columns="metric", values="auroc")
    for key in COMPARATORS:
        require(
            np.allclose(pivot.fusion - pivot[key], pivot["fusion minus " + key]),
            "Inconsistent AUROC difference.",
        )
    # With identical controls, the three case counts give exact weights for
    # reconstructing each full AUROC from the three mutually exclusive groups.
    for t, d in data.items():
        for key in IMAGES:
            r = frame[frame.target.eq(t) & frame.metric.eq(key)]
            require(
                r.positive.sum() == d.positive.sum()
                and np.isclose(
                    np.average(r.auroc, weights=r.positive),
                    roc_auc_score(d.positive, d[key]),
                    atol=1e-12,
                    rtol=1e-12,
                ),
                "Case groups do not reproduce the full whole-knee AUROC.",
            )
    return frame


def check_counts(frame, overlap):
    expected = overlap[overlap.region.eq("whole") & overlap.group.eq("All")].set_index(
        ["target", "category"], verify_integrity=True
    )
    for row in frame[frame.metric.eq("whole")].itertuples():
        for group, knees, people in (
            (row.category, row.positive, row.positive_people),
            ("Neither", row.negative, row.negative_people),
        ):
            require(
                expected.loc[(row.target, group), "knees"] == knees
                and expected.loc[(row.target, group), "people"] == people,
                "Cases or controls disagree with verified MRI counts.",
            )


def report(frame):
    lines = [
        "# Whole-knee performance by MRI lesion location",
        "",
        "This secondary post hoc analysis uses fixed image-only scores from models trained for the same ten-subregion tibiofemoral MRI outcome. Each model saw one standard whole-knee crop, the two medial crops, the two lateral crops or all four regional crops. Predictions are pooled across the five OAI enrollment codes, each held out in turn.",
        "",
        "A case meets the selected MRI threshold in the medial compartment alone, the lateral compartment alone or both. All three comparisons for each outcome use every knee negative in both compartments for that outcome as controls. MRI location is used only to select the evaluation subset. The model scores, calibration and target definitions are unchanged.",
        "",
    ]
    for t in score.TARGETS:
        lines.extend(
            [
                "## " + score.NAMES[t],
                "",
                "| Positive compartment | Positive knees (people) | Negative knees | Standard crop | Medial pair | Lateral pair | Four crops | Four minus standard (95% interval) | Four minus medial (95% interval) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for group in GROUPS:
            r = frame[frame.target.eq(t) & frame.category.eq(group)].set_index(
                "metric", verify_integrity=True
            )
            base = r.loc["whole"]
            cells = [
                group,
                f"{int(base.positive):,} ({int(base.positive_people):,})",
                f"{int(base.negative):,}",
                *[f"{r.loc[k, 'auroc']:.3f}" for k in IMAGES],
            ]
            for key in COMPARATORS:
                change = r.loc["fusion minus " + key]
                cells.append(
                    f"{change.auroc:+.4f} ({change.low:+.4f} to {change.high:+.4f})"
                )
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend(
        [
            "BML requires a MOAKS size grade of at least 2, including cysts. The BME proxy additionally requires a noncystic fraction above 66% at the same subregion. A compartment negative for this proxy can still have a size-positive lesion. Smaller lesions are possible in both control groups. The paired cohort excludes knees with unknown proxy status.",
            "",
            f"The 95% intervals use {score.DRAWS:,} paired participant bootstrap draws within each subset, preserving a person's eligible knees and scores together. Draws with no case-control pairs are omitted. Intervals condition on fitted scores and sites, without adjustment for repeated comparisons, training variation or sampling of new sites.",
            "",
            "Each full AUROC was recovered by averaging the three subgroup AUROCs in proportion to the number of positive knees. The groups share controls, and case mix may differ. These comparisons provide no localization test and cannot establish which anatomy the network used. Results for knees meeting the threshold in both compartments are particularly sparse.",
            "",
            "[All estimates and intervals](overlap.csv) · [MRI counts and definitions](labels.md)",
            "",
        ]
    )
    return "\n".join(lines)


def run(root):
    tables, _ = score.load(root, "whole", ["site"])
    data = align(
        tables,
        medial_joint.read(root),
        labels.read(root, "lateral"),
        labels.read(root, "whole"),
    )
    frame = evaluate(data)
    check_counts(frame, pd.read_csv(root / (OUTPUT + "label_overlap.csv")))
    publish(
        root,
        {
            OUTPUT + "overlap.csv": frame.to_csv(index=False).encode(),
            OUTPUT + "overlap.md": report(frame).encode(),
        },
    )
    print(
        "Verified post hoc whole-knee AUROCs by MRI compartment and all pooled estimates."
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(cli.parse_args().root)
