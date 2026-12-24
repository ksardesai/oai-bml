"""Build an offline comparison of the paired-crop experiment from aggregates alone."""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import fusion_compare as stats
from .crop_approval import digest
from .development import DRAWS
from .development_folds import publish, require
from .multitask_audit import read

OUT = "outputs/dev09/"
AREAS = {
    "mt": "Medial tibial plateau",
    "mf": "Medial femoral condyle",
    "joint": "Either medial bone",
}
SETS = ("site", stats.MEAN, *stats.SCHEMES[:-1])
INDEX = ["target", "group", "scheme", "metric"]
COUNTS = ["positive", "knees", "people", "positive_people", "pairs", "valid_draws"]


def load(root, r):
    prefix = OUT + r + "/"
    meta = json.loads(read(root / (prefix + "comparison.json")))
    require(
        meta["region"] == r
        and meta["bootstrap"] == DRAWS
        and meta["labels"] == list(stats.LABELS[r])
        and meta["schemes"] == list(stats.SCHEMES),
        "Changed evaluation.",
    )
    for scheme in stats.SCHEMES:
        require(
            digest(read(root / (prefix + scheme + "_models.json")))
            == meta["inputs"][scheme],
            "Source models changed.",
        )
    raw = read(root / (prefix + "contrasts.csv"))
    require(
        digest(raw) == meta["outputs"][prefix + "contrasts.csv"], "Comparison changed."
    )
    return pd.read_csv(io.BytesIO(raw))


def number(v):
    return round(float(v), 9) if np.isfinite(v) else None


def extract(frame, r):
    require(
        set(frame.target) == set(stats.TARGETS)
        and not frame.duplicated(INDEX).any()
        and set(frame.scheme) == {*SETS, stats.SHIFT}
        and set(frame.metric) == set(stats.LABELS[r]),
        "Missing or duplicate results.",
    )
    data = {}
    for (g, t), d in frame.groupby(["group", "target"], sort=False):
        require(
            len(d) == len(stats.LABELS[r]) * (len(SETS) + 1)
            and d[COUNTS].nunique().eq(1).all(),
            "Mismatched denominators.",
        )
        rec = {k: int(d.iloc[0][k]) for k in COUNTS}
        rec["scores"] = {}
        for s, x in d.groupby("scheme", sort=False):
            vals = x.set_index("metric").auroc
            for a, b in stats.CONTRASTS[r]:
                require(
                    np.isclose(
                        vals[a] - vals[b], vals[a + " minus " + b], equal_nan=True
                    ),
                    "Incorrect paired contrast.",
                )
            if s != stats.SHIFT:
                rec["scores"][s] = {
                    v.metric: [number(v.auroc), number(v.low), number(v.high)]
                    for v in x.itertuples()
                }
                if rec["pairs"]:
                    require(
                        vals[list(stats.MODELS[r])].between(0, 1).all(),
                        "Invalid discrimination.",
                    )
        grid = d.pivot(index="metric", columns="scheme", values="auroc")
        require(
            np.allclose(
                grid[list(stats.SCHEMES[:-1])].mean(axis=1),
                grid[stats.MEAN],
                equal_nan=True,
            )
            and np.allclose(
                grid.site - grid[stats.MEAN], grid[stats.SHIFT], equal_nan=True
            ),
            "Split summaries disagree.",
        )
        data.setdefault(g, {})[t] = rec
    for group in data.values():
        require(
            set(group) == set(stats.TARGETS)
            and all(
                group["size"][k] == group["dominant"][k] for k in ["knees", "people"]
            )
            and group["dominant"]["positive"] <= group["size"]["positive"],
            "Unpaired MRI endpoints.",
        )
    return data


def render(tables):
    data = {r: extract(d, r) for r, d in tables.items()}
    require(
        data and all(list(z) == list(next(iter(data.values()))) for z in data.values()),
        "Subgroups differ.",
    )
    payload = json.dumps(
        {"areas": {r: AREAS[r] for r in tables}, "splits": SETS, "values": data},
        allow_nan=False,
        separators=(",", ":"),
    )
    template = Path(__file__).with_suffix(".html").read_text()
    require(template.count("__RESULTS__") == 1, "Unexpected interactive template.")
    return template.replace("__RESULTS__", payload)


def summary(tables):
    idx = {
        r: d.set_index(INDEX, verify_integrity=True).sort_index()
        for r, d in tables.items()
    }

    def value(row, interval=False, signed=False):
        def fmt(x):
            if not np.isfinite(x):
                return "—"
            return format(x, "+.4f" if signed else ".3f")

        est = fmt(row.auroc)
        if interval and np.isfinite(row.low):
            est += f" ({fmt(row.low)} to {fmt(row.high)})"
        return est

    def table(items):
        return "| " + " | ".join(items) + " |"

    lines = [
        "# Does using both medial crops improve MRI prediction?",
        "",
        "[Interactive comparison](results.html) · [Reference grades](labels.md) · [Validation checks](audit.md) · [Review](regional_signoff.md)",
        "",
        "The paired model combines features from the medial tibial plateau and medial femoral condyle of one knee. It predicts two MRI outcomes. BML means size grade 2 or 3, including cysts. The BME proxy additionally requires more than 66% noncystic tissue in the same qualifying subregion. The proxy can include cysts.",
        "",
        "## Predicting each bone separately",
        "",
        "The single-crop model sees the bone being predicted. The paired model sees both. Each row uses the same MRI definition, test knees and fold assignments for both models. Site validation pools predictions from five held-out enrollment codes. The patient estimate averages AUROCs over three five-fold assignments.",
        "",
        "| MRI location | Outcome | Positive / knees | Site, single | Site, both | Site, change (95% interval) | Patient, single | Patient, both | Patient, change (95% interval) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ("mt", "mf"):
        if r not in idx:
            continue
        for t, endpoint in stats.NAMES.items():
            row = [AREAS[r], endpoint]
            for s in ("site", stats.MEAN):
                d = idx[r].loc[t, "All", s]
                m = d.loc["fusion"]
                if s == "site":
                    row.append(f"{m.positive:.0f} / {m.knees:,.0f}")
                row.extend(
                    [
                        value(d.loc["single"]),
                        value(m),
                        value(d.loc["fusion minus single"], True, True),
                    ]
                )
            lines.append(table(row))
    if "joint" in idx:
        lines.extend(
            [
                "",
                "## Predicting a lesion in either medial bone",
                "",
                "All three models below were trained for this broader outcome across the five medial subregions. A knee with a lesion in both bones counts once. This endpoint has a different case mix from either single-bone endpoint.",
                "",
                "| Validation | Outcome | Positive / knees | Tibia alone | Femur alone | Both crops | Change vs tibia (95% interval) | Change vs femur (95% interval) |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for s, title in [("site", "Site holdout"), (stats.MEAN, "Patient splits")]:
            for t, endpoint in stats.NAMES.items():
                d = idx["joint"].loc[t, "All", s]
                m = d.loc["fusion"]
                lines.append(
                    table(
                        [
                            title,
                            endpoint,
                            f"{m.positive:.0f} / {m.knees:,.0f}",
                            *(value(d.loc[k]) for k in ("tibia", "femur", "fusion")),
                            *(
                                value(d.loc["fusion minus " + k], True, True)
                                for k in ("tibia", "femur")
                            ),
                        ]
                    )
                )
    for group, title in [
        ("Within site", "Same held-out site"),
        ("Within site and KL", "Same held-out site and KL grade"),
        ("KL 0-1", "Early knees, KL 0–1"),
    ]:
        lines.extend(
            [
                "",
                "## " + title,
                "",
                "Each estimate uses held-out sites. A tibial target uses the tibial crop as the reference and a femoral target uses the femoral crop. Both single-crop comparators are shown for the broader endpoint. Counts indicate eligible knees before restricting pairs.",
                "",
                "| Target | Outcome | Positive / knees | Reference crop | Single | Both | Change (95% interval) |",
                "|---|---|---:|---|---:|---:|---:|",
            ]
        )
        for r, q in idx.items():
            for t, endpoint in stats.NAMES.items():
                d = q.loc[t, group, "site"]
                m = d.loc["fusion"]
                for k in ["tibia", "femur"] if r == "joint" else ["single"]:
                    label = (
                        k.title()
                        if r == "joint"
                        else ("Tibia" if r == "mt" else "Femur")
                    )
                    lines.append(
                        table(
                            [
                                AREAS[r],
                                endpoint,
                                f"{m.positive:.0f} / {m.knees:,.0f}",
                                label,
                                value(d.loc[k]),
                                value(m),
                                value(d.loc["fusion minus " + k], True, True),
                            ]
                        )
                    )
    lines.extend(
        [
            "",
            "## Combining imaging and clinical information",
            "",
            "The conventional benchmark includes age, sex, BMI, KL and both joint-space narrowing grades. The other columns add a single cross-fitted image logit to that benchmark. Each model is evaluated on the held-out sites. The last column tests whether the second crop adds information when conventional grades are already available.",
            "",
            "| Location | Outcome | Conventional | Plus one crop | Plus both crops | Change vs conventional (95% interval) | Change vs conventional with one crop (95% interval) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r, q in idx.items():
        for t, endpoint in stats.NAMES.items():
            d = q.loc[t, "All", "site"]
            lines.append(
                table(
                    [
                        AREAS[r],
                        endpoint,
                        value(d.loc["clinical"]),
                        value(d.loc["clinical_single"]) if r != "joint" else "—",
                        value(d.loc["clinical_fusion"]),
                        value(d.loc["clinical_fusion minus clinical"], True, True),
                        value(
                            d.loc["clinical_fusion minus clinical_single"], True, True
                        )
                        if r != "joint"
                        else "—",
                    ]
                )
            )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "These are exploratory internal OAI comparisons. The reader grade, clinical variables and participant identity do not enter image-only predictions. The five V00SITE codes are enrollment categories. A pooled AUROC includes some pairs scored by different held-out models. Same-site analyses restrict comparisons to patients scored by a single model. Same-grade results weight eligible positive–negative pairs equally.",
            "",
            "Within a target, both outcomes require known composition status or no qualifying lesion. Project 30 contributes only negatives to that paired cohort. The three anatomical groups overlap. The interactive viewer includes a restriction to projects 22 and 65, which recorded composition. All reviewed images were retained, including lower-contrast joint lines.",
            "",
            "The 95% intervals use 2,000 paired participant bootstrap resamples. Both knees, all methods and all splits remain together in each draw. Draws with no eligible pairs are omitted. Intervals condition on these patients’ fitted scores and sites. They exclude variability from retraining, new sites and exploratory model selection. Comparisons have no adjustment for multiplicity. Sparse early strata are particularly uncertain. Dashes indicate unavailable estimates or a comparison outside the design.",
            "",
            "The image models use matched 224 × 224 crops and a shared trainable final projection, channel scales and normalization. Concatenating two 768-feature vectors doubles the classifier input width. Both views can include parts of the same joint line. This experiment cannot isolate the contribution of extra head parameters or localize what the model used.",
            "",
            "[Post hoc analysis of isolated lesions](overlap.md) · [Prior single-crop comparison](../dev08/comparison.md)",
            "",
        ]
    )
    for r in tables:
        lines.append(
            f"- {AREAS[r]} · [AUROCs and paired intervals]({r}/contrasts.csv) · [Performance and calibration]({r}/metrics.csv)"
        )
    return "\n".join(lines) + "\n"


def run(root):
    dfs = {r: load(root, r) for r in AREAS}
    publish(
        root,
        {
            OUT + "results.html": render(dfs).encode(),
            OUT + "comparison.md": summary(dfs).encode(),
        },
    )
    print("Published verified paired-crop results.")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    run(cli.parse_args().root)
