"""Build a local AUROC comparison using only verified aggregate tables."""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import combined_compare as stats
from .crop_approval import digest
from .development import DRAWS
from .development_folds import SEED, publish, require
from .multitask_audit import read

OUT = "outputs/dev10/"
AREAS = {"lateral": "Lateral compartment", "whole": "Whole knee"}
ARMS = {
    "lateral": {
        "tibia": "Lateral tibia",
        "femur": "Lateral femur",
        "fusion": "Both lateral crops",
    },
    "whole": {
        "whole": "One whole-knee crop",
        "medial": "Two medial crops",
        "lateral": "Two lateral crops",
        "fusion": "All four crops",
    },
}
SETS = ("site", stats.MEAN, *stats.SCHEMES[:-1])
INDEX = ["target", "group", "scheme", "metric"]
COUNTS = ["positive", "knees", "people", "positive_people", "pairs", "valid_draws"]
EST = ["auroc", "low", "high"]


def load(root, region):
    base = f"{OUT}{region}/"
    meta = json.loads(read(root / (base + "comparison.json")))
    require(
        meta["region"] == region
        and meta["bootstrap"] == DRAWS
        and meta["seed"] == SEED
        and meta["models"] == list(stats.MODELS[region])
        and meta["labels"] == list(stats.LABELS[region])
        and meta["schemes"] == list(stats.SCHEMES),
        "Unexpected validation plan.",
    )
    for s in stats.SCHEMES:
        doc = read(root / (base + s + "_models.json"))
        require(digest(doc) == meta["inputs"][s], "Model inputs changed.")

    def checked(filename):
        path = base + filename
        raw = read(root / path)
        require(digest(raw) == meta["outputs"][path], "Aggregate changed.")
        return raw

    checked("metrics.csv")
    return pd.read_csv(
        io.BytesIO(checked("contrasts.csv")), float_precision="round_trip"
    )


def number(x):
    return float(x) if np.isfinite(x) else None


def extract(frame, r):
    """Check each displayed model against paired changes, split means and counts."""
    require(
        set(frame.columns) == {*INDEX, *COUNTS, *EST}
        and not frame[INDEX + COUNTS].isna().any().any()
        and not frame.duplicated(INDEX).any()
        and set(frame.target) == set(stats.TARGETS)
        and set(frame.scheme) == {*SETS, stats.SHIFT}
        and set(frame.metric) == set(stats.LABELS[r]),
        "Unexpected aggregate layout.",
    )
    data = {}
    for (g, t), d in frame.groupby(["group", "target"], sort=False):
        require(
            len(d) == len(stats.LABELS[r]) * (len(SETS) + 1)
            and d[COUNTS].nunique().eq(1).all(),
            "Missing models or unmatched counts.",
        )
        rec = {k: int(d.iloc[0][k]) for k in COUNTS}
        require(
            0 < rec["people"] <= rec["knees"] <= 2 * rec["people"]
            and 0 <= rec["positive_people"] <= rec["people"]
            and rec["positive_people"] <= rec["positive"] <= rec["knees"]
            and rec["positive"] <= 2 * rec["positive_people"]
            and 0 <= rec["pairs"] <= rec["positive"] * (rec["knees"] - rec["positive"])
            and 0 <= rec["valid_draws"] <= DRAWS,
            "Inconsistent study counts.",
        )
        grid = d.pivot(index="metric", columns="scheme", values="auroc")
        for left, right in stats.CONTRASTS[r]:
            require(
                np.allclose(
                    grid.loc[left] - grid.loc[right],
                    grid.loc[left + " minus " + right],
                    equal_nan=True,
                    rtol=0,
                    atol=1e-12,
                ),
                "Paired estimates disagree.",
            )
        require(
            np.allclose(
                grid[list(stats.SCHEMES[:-1])].mean(axis=1),
                grid[stats.MEAN],
                equal_nan=True,
                rtol=0,
                atol=1e-12,
            )
            and np.allclose(
                grid.site - grid[stats.MEAN],
                grid[stats.SHIFT],
                equal_nan=True,
                rtol=0,
                atol=1e-12,
            ),
            "Split summaries disagree.",
        )
        visible = d[d.scheme != stats.SHIFT]
        require(
            np.isfinite(visible.auroc).all()
            if rec["pairs"]
            else visible.auroc.isna().all(),
            "Rankable pairs disagree with estimates.",
        )
        require(
            (visible.low <= visible.high).all()
            if rec["valid_draws"]
            else visible[["low", "high"]].isna().all().all(),
            "Bootstrap limits disagree.",
        )
        models = visible[visible.metric.isin(stats.MODELS[r])]
        require(
            models[EST].stack().between(0, 1).all()
            and visible[EST].stack().between(-1, 1).all(),
            "Invalid AUROC or interval.",
        )
        rec["scores"] = {
            s: {
                v.metric: [number(v.auroc), number(v.low), number(v.high)]
                for v in x.itertuples()
            }
            for s, x in visible.groupby("scheme", sort=False)
        }
        data.setdefault(g, {})[t] = rec
    for group in data.values():
        require(
            set(group) == set(stats.TARGETS)
            and all(
                group["size"][k] == group["dominant"][k] for k in ["knees", "people"]
            )
            and all(
                group["dominant"][k] <= group["size"][k]
                for k in ["positive", "positive_people"]
            ),
            "The MRI outcomes use different knees or inconsistent positive counts.",
        )
    return data


def render(tables):
    data = {r: extract(d, r) for r, d in tables.items()}
    require(
        data and all(set(z) == set(next(iter(data.values()))) for z in data.values()),
        "Subgroups differ.",
    )
    payload = {
        "areas": {r: AREAS[r] for r in data},
        "arms": {r: ARMS[r] for r in data},
        "splits": SETS,
        "values": data,
    }
    template = Path(__file__).with_suffix(".html").read_text()
    require(template.count("__RESULTS__") == 1, "Unexpected viewer template.")
    text = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return template.replace("__RESULTS__", text)


def estimate(v, delta=False):
    if not np.isfinite(v.auroc):
        return "—"
    if not delta:
        return f"{v.auroc:.3f}"
    limits = f" ({v.low:+.4f} to {v.high:+.4f})" if np.isfinite(v.low) else ""
    return f"{v.auroc:+.4f}" + limits


def summary(tables):
    def row(fields):
        return "| " + " | ".join(fields) + " |"

    index = {
        r: d.set_index(INDEX, verify_integrity=True).sort_index()
        for r, d in tables.items()
    }
    lines = [
        "# Lateral and whole-knee prediction from X-rays",
        "",
        "[Interactive comparison](results.html) · [MRI counts](labels.md) · [Validation](audit.md) · [Crop review](../dev09/regional_signoff.md)",
        "",
        "The lateral target covers both bones in the lateral compartment. The whole-knee target includes both tibiofemoral compartments and excludes the patellofemoral joint. For each target, every comparison uses the same MRI criteria, test knees and splits. The two target populations overlap and can differ in size.",
        "",
        "BML requires MOAKS size grade 2 or 3 in at least one qualifying subregion. The BME proxy additionally requires more than 66% noncystic tissue in that same subregion and can include cysts. Both outcomes use knees with known proxy status. A knee counts once even when multiple subregions qualify.",
        "",
        "## Image-only AUROC",
        "",
        "Site holdout pools scores from five OAI enrollment codes held out in turn. The patient mean averages three five-fold AUROCs using the same patients in different assignments. Each image model was trained for the indicated MRI target, including the models restricted to one compartment.",
    ]
    for r, q in index.items():
        lines += [
            "",
            "### " + AREAS[r],
            "",
            row(["Validation", "Outcome", "Positive / knees", *ARMS[r].values()]),
            row(["---", "---", *(["---:"] * (1 + len(ARMS[r])))]),
        ]
        for s, title in (("site", "Site holdout"), (stats.MEAN, "Patient mean")):
            for t, outcome in stats.NAMES.items():
                d = q.loc[t, "All", s]
                v = d.loc["fusion"]
                lines.append(
                    row(
                        [
                            title,
                            outcome,
                            f"{v.positive:,.0f} / {v.knees:,.0f}",
                            *(estimate(d.loc[k]) for k in ARMS[r]),
                        ]
                    )
                )
    lines += [
        "",
        "## Paired changes on held-out sites",
        "",
        "Changes subtract the comparator from the combined model. Positive values favor combining crops. The last column compares the same image approaches after adding each image score to the conventional model.",
        "",
        "| Target | Outcome | Comparator | Image change (95% interval) | Change with conventional grading (95% interval) |",
        "|---|---|---|---:|---:|",
    ]
    for r, q in index.items():
        for t, outcome in stats.NAMES.items():
            d = q.loc[t, "All", "site"]
            for k, label in ARMS[r].items():
                if k != "fusion":
                    lines.append(
                        row(
                            [
                                AREAS[r],
                                outcome,
                                label,
                                estimate(d.loc["fusion minus " + k], True),
                                estimate(
                                    d.loc["clinical_fusion minus clinical_" + k], True
                                ),
                            ]
                        )
                    )
    lines += [
        "",
        "## Adding the combined image score to conventional grading",
        "",
        "The conventional model uses age, sex, BMI, KL and medial and lateral joint-space narrowing. The combined score uses both lateral crops for the lateral target and all four crops for the whole-knee target.",
        "",
        "| Target | Outcome | Conventional | With crops | Site change (95% interval) | Patient mean change (95% interval) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r, q in index.items():
        for t, outcome in stats.NAMES.items():
            d = q.loc[t, "All", "site"]
            diff = "clinical_fusion minus clinical"
            lines.append(
                row(
                    [
                        AREAS[r],
                        outcome,
                        estimate(d.loc["clinical"]),
                        estimate(d.loc["clinical_fusion"]),
                        estimate(d.loc[diff], True),
                        estimate(q.loc[t, "All", stats.MEAN, diff], True),
                    ]
                )
            )
    lines += [
        "",
        "## Early disease and grade matching",
        "",
        "These held-out site comparisons use the lateral tibial crop for the lateral target and the single whole-knee crop for the whole-knee target. The same-grade analysis restricts each positive–negative pair to the same KL grade and enrollment code. Counts precede pair matching.",
        "",
        "| Knees | Target | Outcome | Positive / knees | Single crop | Combined | Paired change (95% interval) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for g, title in [("KL 0-1", "KL 0–1"), ("Within site and KL", "Same KL and site")]:
        for r, q in index.items():
            k = next(iter(ARMS[r]))
            for t, outcome in stats.NAMES.items():
                d = q.loc[t, g, "site"]
                v = d.loc["fusion"]
                lines.append(
                    row(
                        [
                            title,
                            AREAS[r],
                            outcome,
                            f"{v.positive:,.0f} / {v.knees:,.0f}",
                            estimate(d.loc[k]),
                            estimate(v),
                            estimate(d.loc["fusion minus " + k], True),
                        ]
                    )
                )
    lines += [
        "",
        "## Interpretation",
        "",
        "All results are exploratory and internal to OAI. Project 30 lacks composition scores and contributes only negatives to the paired cohorts. The interactive report can restrict testing to projects 22 and 65. The models also differ in classifier input width, so the comparisons cannot isolate the effect of anatomy alone.",
        "",
        "The 95% intervals use 2,000 paired participant bootstrap samples. Both knees, all models and all splits remain together. Draws without eligible pairs are omitted. Dashes indicate unavailable estimates. The intervals condition on fitted predictions and sites, exclude variability from retraining and model selection, and have no adjustment for multiple comparisons. Sparse subgroups warrant caution.",
        "",
        "[BML sensitivity analysis on all 2,016 knees](all_size.md) includes knees with unknown cyst composition. [Isolated and overlapping lesions](overlap.md) compares whole-knee predictions for knees with medial, lateral or both compartments positive against knees negative in both.",
        "",
        "[BME proxy among BML-positive knees](composition.md) compares both image scores against the same composition outcome. [Expanded benchmark](expanded.md) tests the combined image score alongside osteophyte, sclerosis and cyst readings in knees with complete grades.",
        "",
        "[Previous medial experiment](../dev09/comparison.md)",
        "",
    ]
    for r in index:
        lines.append(
            f"- {AREAS[r]} · [AUROCs and intervals]({r}/contrasts.csv) · [Performance and calibration]({r}/metrics.csv)"
        )
    return "\n".join(lines) + "\n"


def run(root):
    tables = {r: load(root, r) for r in AREAS}
    publish(
        root,
        {
            OUT + "results.html": render(tables).encode(),
            OUT + "comparison.md": summary(tables).encode(),
        },
    )
    print("Published verified lateral and whole-knee comparisons.")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    run(cli.parse_args().root)
