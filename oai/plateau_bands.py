"""Compare early and advanced KL bands with a paired participant bootstrap."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import compare_medial as source
from .development import DRAWS
from .development_folds import SEED, publish, require
from .low_kl_support import BANDS, SCOPE, intervals


def omit_one(d, model):
    """Range after removing each early positive participant, including their other knee."""
    early = d.loc[d.kl.lt(2)]
    pos = early[early.positive.astype(bool)]
    neg = early[~early.positive.astype(bool)]
    credit = pos[model].to_numpy()[:, None] - neg[model].to_numpy()
    credit = (credit > 0) + 0.5 * (credit == 0)
    values = []
    for who in pos.id.unique():
        p = pos.id.ne(who).to_numpy()
        n = neg.id.ne(who).to_numpy()
        require(p.any() and n.any(), "Insufficient patients for case deletion.")
        values.append(credit[np.ix_(p, n)].mean())
    return min(values), max(values)


def analyze(tables, model, draws=DRAWS):
    frames = {(SEED, t): d for t, d in tables.items()}
    counts, values = intervals(frames, draws, seeds=(SEED,), column=model)
    rows = []
    for t in source.TARGETS:
        for scope in SCOPE:
            record = {"model": model, "target": t, "pairs": scope}
            for name, key in zip(
                (*BANDS, "Difference"), ("early", "advanced", "gap"), strict=True
            ):
                point, lo, hi = values[t, scope, name]
                record.update({key: point, key + "_low": lo, key + "_high": hi})
                if name in BANDS:
                    record[key + "_positive_people"] = counts[t, name][-1]
            if scope == "All pairs":
                record["omit_min"], record["omit_max"] = omit_one(tables[t], model)
            rows.append(record)
    return pd.DataFrame(rows)


def report(data, restriction=None):
    def fmt(r, key):
        spec = "+.3f" if key == "gap" else ".3f"
        a, b, c = (format(r[key + suffix], spec) for suffix in ("", "_low", "_high"))
        return f"{a} ({b} to {c})"

    lines = [
        "# How well does the medial crop separate cases at comparable grades?",
        "",
        "These held-out scores use the medial image with the original tuning depth. We selected this model after comparing four configurations. The CSV covers all four. Each model predicts the same medial tibial MRI outcomes.",
        "",
        "| Outcome | Pairs | KL 0–1 AUROC | KL 3–4 AUROC | Advanced minus early |",
        "|---|---|---:|---:|---:|",
    ]
    if restriction:
        lines[0] = "# Early and advanced knees in MRI projects 22 and 65"
        lines[3:3] = [restriction, ""]
    focus = data[data.model == "medial_shallow"]
    for _, r in focus.iterrows():
        line = [
            source.LABELS[r.target],
            r.pairs,
            *(fmt(r, k) for k in ("early", "advanced", "gap")),
        ]
        lines.append("| " + " | ".join(line) + " |")
    lines.extend(
        [
            "",
            "All pairs compares a positive knee with every negative knee in the band. Same grade only compares knees with exactly the same KL grade, weighting each pair equally. KL 2 is outside both bands. The groups can differ in other aspects of disease severity.",
            "",
            "## Influence of one early positive patient",
            "",
        ]
    )
    for _, r in focus[focus.pairs == "All pairs"].iterrows():
        lines.append(
            f"- {source.LABELS[r.target]} had {r.early_positive_people} early and {r.advanced_positive_people} advanced positive participants. Removing each early positive participant in turn gave KL 0–1 AUROCs of {r.omit_min:.3f} to {r.omit_max:.3f}."
        )
    lines.extend(
        [
            "",
            "This deletion check removes both knees from the early evaluation if present. It illustrates sensitivity to individual test cases with fixed predictions. It does not measure the effect of adding training patients.",
            "",
            f"Intervals are the 2.5th and 97.5th percentiles of {DRAWS:,} participant bootstrap samples. A shared draw keeps both knees together across bands, methods and outcomes. Participants can contribute to both bands. Estimates condition on one patient-grouped five-fold split and the fitted scores. They omit retraining and model selection uncertainty. An interval spanning zero allows differences in both directions and cannot establish equivalence.",
            "",
            (
                "[Four models](composition_bands.csv) · [Main comparison](band_comparison.md) · [Eligibility](labels.md)"
                if restriction
                else "[Four models](band_comparison.csv) · [Previous tibiofemoral outcome and counts](low_kl_support.md) · [KL alone](grade_mix.md) · [Interactive results](results.html)"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def run(root):
    tables, _, hashes, _ = source.load(root)
    base = root / "outputs/dev07"
    reference = json.loads((base / "evaluation.json").read_bytes())
    require(
        hashes == reference["inputs_sha256"], "Inputs differ from the main analysis."
    )
    data = pd.concat([analyze(tables, m) for m in source.ARMS], ignore_index=True)
    existing = pd.read_csv(base / "contrasts.csv")
    early = existing[existing.group.eq("KL 0-1")].set_index(
        ["target", "metric"], verify_integrity=True
    )
    for r in data[data.pairs.eq("All pairs")].itertuples():
        require(
            np.isclose(early.loc[(r.target, r.model), "auroc"], r.early),
            "KL 0–1 score mismatch.",
        )
    markdown = report(data)
    subset = {}
    for t, d in tables.items():
        use = d.project.isin(["22", "65"])
        require(
            d.loc[~use, "project"].eq("30").all() and not d.loc[~use, "positive"].any(),
            "Unexpected exclusions from the composition projects.",
        )
        subset[t] = d.loc[use].reset_index(drop=True)
    restricted = pd.concat([analyze(subset, m) for m in source.ARMS], ignore_index=True)
    early_n, late_n = (
        int(mask.sum()) for mask in (subset["size"].kl.lt(2), subset["size"].kl.gt(2))
    )
    note = (
        f"Restricting evaluation to projects with composition measurements leaves {early_n:,} KL 0–1 knees "
        f"and {late_n:,} KL 3–4 knees. All positives from the paired analysis remain. Project 30 supplied "
        "only negatives to that analysis. The fitted models and training populations stay fixed."
    )
    sensitivity = report(restricted, note)
    publish(
        root,
        {
            "outputs/dev07/band_comparison.csv": data.to_csv(index=False).encode(),
            "outputs/dev07/band_comparison.md": markdown.encode(),
            "outputs/dev07/composition_bands.csv": restricted.to_csv(
                index=False
            ).encode(),
            "outputs/dev07/composition_bands.md": sensitivity.encode(),
        },
    )
    print("Verified medial KL comparisons and the composition project restriction.")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(cli.parse_args().root)
