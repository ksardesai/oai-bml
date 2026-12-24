"""Post hoc held-out site comparison by MRI status of the other medial bone."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import fusion_compare as score
from . import medial_joint
from .development_folds import publish, require

REGIONS = ("mt", "mf")
METRICS = ("single", "fusion", "fusion minus single")
CASES = ("other_negative", "both_or_neither")


def align(tables, ref):
    """Intersect by knee and side, checking the original MRI and held-out labels."""
    reference = ref[ref.dominant.notna()].reset_index(drop=True)
    same = [k for k in score.COHORT if k != "positive"]
    result = {}
    match = None
    for r in REGIONS:
        result[r] = {}
        for t in score.TARGETS:
            d = tables[r][t]["site"]
            require(
                not d.duplicated(score.KEYS).any()
                and d.positive.isin([True, False]).all(),
                "Invalid site predictions.",
            )
            joined = reference[score.KEYS].merge(
                d, on=score.KEYS, how="left", sort=False, validate="one_to_one"
            )
            require(
                joined.positive.notna().all()
                and joined.site.map(score.CODES).equals(joined.outer)
                and joined.groupby("id").site.nunique().eq(1).all()
                and joined[medial_joint.KEYS].equals(reference[medial_joint.KEYS]),
                "Missing or misaligned knee.",
            )
            if match is None:
                match = joined[same]
            require(
                match.equals(joined[same]),
                "Participant or site assignments disagree across outcomes or models.",
            )
            result[r][t] = joined
        require(
            result[r]["size"].positive.ge(result[r]["dominant"].positive).all(),
            "Proxy without corresponding size.",
        )
    for t in score.TARGETS:
        combined = result["mt"][t].positive | result["mf"][t].positive
        require(
            combined.equals(reference[t].astype(bool)),
            "Joint and regional labels disagree.",
        )
    return result


def evaluate(data, draws=score.DRAWS):
    """Keep every original score and outcome and subset evaluation only."""
    rows = []
    for t in score.TARGETS:
        for r, other in [("mt", "mf"), ("mf", "mt")]:
            d = data[r][t]
            opposite = data[other][t].positive
            masks = (~opposite, d.positive.eq(opposite))
            require(
                (~d.positive & ~opposite).equals(masks[0] & masks[1]),
                "Incorrect control group.",
            )
            for group, mask in zip(CASES, masks, strict=True):
                sample = d.loc[mask]
                require(
                    sample.positive.nunique() == 2, "A case or control group is absent."
                )
                estimates = score.bootstrap({"site": sample}, r, draws=draws)
                for row in estimates:
                    if row["metric"] in METRICS:
                        rows.append(
                            {
                                "target": t,
                                "region": r,
                                "other": other,
                                "group": group,
                                "negative": int((~sample.positive).sum()),
                                **row,
                            }
                        )
    frame = pd.DataFrame(rows)
    index = ["target", "region", "group", "metric"]
    require(
        not frame.duplicated(index).any()
        and len(frame) == 24
        and frame.groupby("target").negative.nunique().eq(1).all(),
        "Paired diagnoses or negative controls differ.",
    )
    p = frame.pivot(index=index[:-1], columns="metric", values="auroc")
    require(
        np.allclose(p["fusion"] - p["single"], p["fusion minus single"]),
        "Inconsistent delta.",
    )
    return frame


def report(frame):
    lines = [
        "# Does the image pair help when only one medial bone meets the MRI definition?",
        "",
        "This post hoc check uses the original site-held-out predictions for the two location-specific targets. Each single-input model receives its target bone’s crop. Its paired counterpart receives both medial crops. Every score comes from a model that excluded that participant’s enrollment site. The five held-out sites are pooled.",
        "",
        "We limited evaluation to the paired compartment cohort with known status at both bones. For each MRI outcome the same controls are negative at both bones. Only the evaluation subset changes. All trained parameters, calibration steps, test labels and scores remain fixed.",
        "",
        "BML requires size grade ≥2 at any qualifying subregion. The BME proxy additionally requires noncystic fraction grade 3 in that same subregion. A bone negative for this proxy may still have a size-positive lesion. Neither definition rules out smaller lesions.",
        "",
    ]
    descriptions = [
        (
            "Only the target bone is positive",
            "A positive knee meets the selected MRI definition on the target bone alone. The other bone is negative for that outcome in every evaluated knee.",
        ),
        (
            "Both bones positive versus both negative",
            "These comparisons use the same positive knees for both target models. The model for each bone was still trained on its original target. The paired-site cases and controls form a selected disease spectrum.",
        ),
    ]
    for key, (title, text) in zip(CASES, descriptions, strict=True):
        lines.extend(
            [
                "## " + title,
                "",
                text,
                "",
                "| MRI outcome | Predicted bone | Positive knees (people) | Negative knees | Single AUROC | Both crops AUROC | Change (95% interval) |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for t in score.TARGETS:
            for r in REGIONS:
                s = frame[
                    frame.group.eq(key) & frame.target.eq(t) & frame.region.eq(r)
                ].set_index("metric", verify_integrity=True)
                v = s.loc["fusion minus single"]
                lines.append(
                    f"| {score.NAMES[t]} | {medial_joint.NAMES[r]} | {int(v.positive)} ({int(v.positive_people)}) | {int(v.negative):,} | {s.loc['single', 'auroc']:.3f} | {s.loc['fusion', 'auroc']:.3f} | {v.auroc:+.3f} ({v.low:+.3f} to {v.high:+.3f}) |"
                )
        lines.append("")
    lines.extend(
        [
            f"Changes subtract the single-crop AUROC from the two-crop AUROC. The 95% intervals use {score.DRAWS:,} paired participant bootstrap resamples within each subset, keeping both knees of a person together when present. Intervals condition on the fitted scores and five site codes. They omit uncertainty from model selection, retraining and sampling sites. No correction was made for multiple comparisons.",
            "",
            "The MRI-based selection is retrospective and cannot be used when interpreting an X-ray alone. Differences between these tables can reflect disease severity, selection and case mix. They cannot identify which features the models learned. Comparing differences across the two tables would require a separate statistical contrast.",
            "",
            "[All estimates](overlap.csv) · [Compartment counts and definitions](labels.md)",
            "",
        ]
    )
    return "\n".join(lines)


def run(root):
    ref = medial_joint.read(root)
    tables = {r: score.load(root, r, ["site"])[0] for r in REGIONS}
    data = align(tables, ref)
    frame = evaluate(data)
    previous = pd.read_csv(root / "outputs/dev09/label_overlap.csv")
    expected = previous[previous.group.eq("All")].set_index(
        ["target", "category"], verify_integrity=True
    )
    for v in frame[frame.metric.eq("single")].itertuples():
        category = (
            "Both"
            if v.group == "both_or_neither"
            else {"mt": "Tibia only", "mf": "Femur only"}[v.region]
        )
        require(
            expected.loc[(v.target, category), "knees"] == v.positive
            and expected.loc[(v.target, category), "people"] == v.positive_people
            and expected.loc[(v.target, "Neither"), "knees"] == v.negative,
            "Unexpected original compartment counts.",
        )
    publish(
        root,
        {
            "outputs/dev09/overlap.csv": frame.to_csv(index=False).encode(),
            "outputs/dev09/overlap.md": report(frame).encode(),
        },
    )
    print(
        "Verified post hoc MRI overlap estimates from the original site-held-out scores."
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args().root)
