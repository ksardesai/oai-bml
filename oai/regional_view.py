"""Local aggregate viewer and reproducible regional validation summary."""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .crop_approval import digest
from .development_folds import publish, require
from .multitask_audit import read
from .regional_compare import DRAWS, LABELS, MEAN, NAMES, SCHEMES, SHIFT
from .regional_labels import NAMES as AREAS

SETS = (*SCHEMES, MEAN)
OUTPUT = "outputs/dev08/"
INDEX = ["target", "group", "scheme", "metric"]


def read_table(root, region):
    path = OUTPUT + region + "/"
    settings = json.loads(read(root / path / "comparison.json"))
    require(
        settings["region"] == region
        and settings["schemes"] == list(SCHEMES)
        and settings["bootstrap"] == DRAWS,
        "Incompatible validation settings.",
    )
    for scheme in SCHEMES:
        require(
            settings["inputs"][scheme]
            == digest(read(root / (path + scheme + "_models.json"))),
            "Changed cohort.",
        )
    for name, sha in settings["outputs"].items():
        require(
            name in [path + "contrasts.csv", path + "metrics.csv"]
            and digest(read(root / name)) == sha,
            "Different aggregate inputs.",
        )
    return pd.read_csv(io.BytesIO(read(root / (path + "contrasts.csv"))))


def rounded(x):
    return None if pd.isna(x) else round(float(x), 8)


def prepare(table):
    require(
        not table.duplicated(INDEX).any()
        and set(table.target) == set(NAMES)
        and set(table.scheme) == {*SETS, SHIFT}
        and set(table.metric) == set(LABELS),
        "Incomplete or duplicated comparison.",
    )
    payload = {}
    for (t, g), frame in table.groupby(["target", "group"], sort=False):
        cols = [
            "knees",
            "positive",
            "people",
            "positive_people",
            "pairs",
            "valid_draws",
        ]
        require(
            frame[cols].nunique().eq(1).all()
            and len(frame) == len(LABELS) * (len(SETS) + 1),
            "Different numbers of cases.",
        )
        first = frame.iloc[0]
        obs = {c: int(first[c]) for c in cols}
        obs["pred"] = {}
        grid = frame.set_index(["scheme", "metric"])
        for scheme in SETS:
            current = grid.loc[scheme]
            obs["pred"][scheme] = {
                m: [rounded(getattr(v, k)) for k in ("auroc", "low", "high")]
                for m, v in zip(current.index, current.itertuples(), strict=True)
            }
            a = current.auroc
            for m in LABELS:
                if " minus " in m:
                    left, right = m.split(" minus ")
                    require(
                        np.isclose(a[m], a[left] - a[right], equal_nan=True),
                        "Inconsistent difference.",
                    )
            require(
                (obs["pairs"] == 0 and a.isna().all())
                or (
                    obs["pairs"] > 0
                    and current.loc[list(LABELS[:5]), "auroc"].between(0, 1).all()
                ),
                "Undefined pair comparison.",
            )
        for metric in LABELS:
            preds = grid.xs(metric, level="metric").auroc
            require(
                np.isclose(
                    preds[MEAN], preds[list(SCHEMES[:-1])].mean(), equal_nan=True
                )
                and np.isclose(
                    preds[SHIFT], preds["site"] - preds[MEAN], equal_nan=True
                ),
                "Invalid patient mean or site contrast.",
            )
        payload.setdefault(t, {})[g] = obs
    return payload


def build(tables):
    payload = {}
    groups = None
    for region, table in tables.items():
        payload[region] = {"name": AREAS[region], "targets": prepare(table)}
        for cells in payload[region]["targets"].values():
            if groups is None:
                groups = list(cells)
            require(list(cells) == groups, "Inconsistent population selection.")
    data = json.dumps(
        {"areas": payload, "groups": groups, "splits": list(SCHEMES[:-1])},
        allow_nan=False,
        separators=(",", ":"),
    )
    template = Path(__file__).with_suffix(".html").read_text()
    require(template.count("__REGIONAL__") == 1, "Invalid comparison template.")
    return template.replace("__REGIONAL__", data).encode()


def summary(tables):
    def value(r, ci=False, signed=False):
        def f(x):
            if pd.isna(x):
                return "—"
            return format(x, "+.3f" if signed else ".3f")

        return f(r.auroc) + (f" ({f(r.low)} to {f(r.high)})" if ci and r.pairs else "")

    lines = [
        "# Regional prediction of MRI bone marrow lesions from screening radiographs",
        "",
        "[Open interactive comparisons](results.html) · [Review decisions](medial_signoff.md) · [MRI reference](labels.md) · [Additional cases](access.md)",
        "",
        "Original-depth ConvNeXt-Tiny models use a 224 × 224 regional crop or the whole knee. Both predict the same MRI outcome within each comparison. Each test knee received a score from a model that excluded that participant. A patient-split estimate averages AUROCs from three five-fold assignments. The site estimate pools five held-out enrollment codes. Both are internal OAI evaluations.",
        "",
        "A BML requires MOAKS size ≥2, including cysts. The BME proxy additionally requires a noncystic fraction above 66% in the same subregion. It may contain some cystic tissue. Only knees with known regional composition status or no qualifying lesion enter the paired analysis. Regional populations differ and overlap. Compare methods within each row.",
        "",
        "## Image-only AUROC",
        "",
        "| Target | Region | Positive / knees | Patient splits, crop | Site, whole knee | Site, crop (95% interval) | Site, crop gain (95% interval) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    grid = {
        r: d.set_index(INDEX, verify_integrity=True).sort_index()
        for r, d in tables.items()
    }
    for t, name in NAMES.items():
        for region, q in grid.items():
            points = q.loc[t, "All", "site"]
            row = points.loc["region"]
            mean = q.loc[t, "All", MEAN, "region"]
            lines.append(
                f"| {name} | {AREAS[region]} | {int(row.positive)} / {int(row.knees):,} | {value(mean)} | {value(points.loc['whole'])} | {value(row, True)} | {value(points.loc['region minus whole'], True, True)} |"
            )
    lines.extend(
        [
            "",
            "## Ranking knees from the same held-out site",
            "",
            "Each positive knee is compared only with negative knees scored by the same held-out model. This avoids ranking predictions from separately calibrated models against each other. Codes A–E are the literal V00SITE categories. The data do not establish five independent geographic centers.",
            "",
            "| Target | Region | Whole knee | Crop (95% interval) | Crop gain (95% interval) |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for t, name in NAMES.items():
        for region, q in grid.items():
            p = q.loc[t, "Within site", "site"]
            lines.append(
                f"| {name} | {AREAS[region]} | {value(p.loc['whole'])} | {value(p.loc['region'], True)} | {value(p.loc['region minus whole'], True, True)} |"
            )
    lines.extend(
        [
            "",
            "## Does the regional image add to conventional grading?",
            "",
            "All columns use held-out sites. The conventional ridge model includes age, sex, BMI, KL grade and both joint-space narrowing grades. The combined model adds the corresponding regional logit. A same-site and same-KL comparison ranks a positive knee against negative knees sharing both the enrollment code and KL grade. Each eligible pair carries equal weight.",
            "",
            "| Target | Region | Conventional | Combined | Gain (95% interval) | Same site and KL, conventional | Same site and KL, combined | Gain (95% interval) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for t, name in NAMES.items():
        for region, q in grid.items():
            record = [name, AREAS[region]]
            for g in ("All", "Within site and KL"):
                p = q.loc[t, g, "site"]
                record.extend(
                    [
                        value(p.loc["clinical"]),
                        value(p.loc["clinical_region"]),
                        value(p.loc["clinical_region minus clinical"], True, True),
                    ]
                )
            lines.append("| " + " | ".join(record) + " |")
    lines.extend(
        [
            "",
            "## Early knees",
            "",
            "The following image-only scores use held-out sites. A few patients can materially change estimates in these groups. Bootstrap samples with no eligible pairs have undefined AUROC and leave the interval calculation. Interpret the counts before comparing scores.",
            "",
            "| Target | Region | KL 0–1 positive / knees | KL 0–1 crop AUROC (95% interval) | KL 2 positive / knees | KL 2 crop AUROC (95% interval) |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for t, name in NAMES.items():
        for region, q in grid.items():
            record = [name, AREAS[region]]
            for g in ("KL 0-1", "KL 2"):
                row = q.loc[t, g, "site", "region"]
                record.extend(
                    [f"{int(row.positive)} / {int(row.knees):,}", value(row, True)]
                )
            lines.append("| " + " | ".join(record) + " |")
    lines.extend(
        [
            "",
            "## Interpretation and provenance",
            "",
            "The original 2,016 development knees retain all pre-existing eligibility rules. Additional opposite knees and observations with unknown composition contribute only to KL training. Every medial crop was retained, including technical alerts. The new regions remain exploratory pending separate visual review. The posteroanterior projection superimposes anterior and posterior anatomy, and each crop includes part of the adjacent joint.",
            "",
            "Each enrollment code A–E was held out once. Three training-only inner folds selected the image epoch, calibrated predictions and set cutoffs. Inner validation scores also entered the combined model. The clinical penalty selected by inner validation was reused for the combined fit. Estimates of added value apply to this six-variable benchmark. The expanded radiographic benchmark from dev05 uses a different population.",
            "",
            "Intervals use 2,000 patient bootstrap samples with bilateral knees, splits and methods kept together. They condition on fitted models and omit retraining, site sampling, and model selection uncertainty. No multiple-testing adjustment was made. These exploratory results do not establish clinical utility or external validity. The project 22 and 65 subset addresses the inclusion of only size-negative knees from project 30 during evaluation.",
            "",
            "The performance files include calibration, Brier score and average precision. Image and conventional models also report operating characteristics at cutoffs targeting at least 90% sensitivity in training. Combined-model evaluation uses continuous scores only. A dash means no estimate was available.",
            "",
        ]
    )
    for region in tables:
        lines.append(
            f"- {AREAS[region]} · [AUROCs and differences]({region}/contrasts.csv) · [Performance]({region}/metrics.csv)"
        )
    return "\n".join(
        [*lines, "", "[Quality checks](audit.md) · [New crop methods](crops.md)", ""]
    )


def run(root):
    tables = {r: read_table(root, r) for r in AREAS}
    publish(
        root,
        {
            OUTPUT + "results.html": build(tables),
            OUTPUT + "comparison.md": summary(tables).encode(),
        },
    )
    print("Verified all four regional comparisons and published local reports.")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    run(cli.parse_args().root)
