"""Count remaining early cases and separate KL mix from same-grade discrimination."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .crop_approval import digest
from .development_folds import publish, require
from .medial_labels import FRACTION, REFERENCE, SIZE, endpoints


def compare_grades(grade, y):
    """Decompose pairs by grade. A tie in the ordinal KL predictor counts as half."""
    grade, y = np.asarray(grade), np.asarray(y)
    require(
        np.isin(grade, range(5)).all() and set(np.unique(y)) == {0, 1},
        "Invalid grade contrast.",
    )
    pos = np.bincount(grade[y == 1], minlength=5)
    neg = np.bincount(grade[y == 0], minlength=5)
    pairs = np.outer(pos, neg)
    same = int(pairs.trace())
    higher = int(np.tril(pairs, -1).sum())
    total = int(pairs.sum())
    area = (higher + 0.5 * same) / total
    require(np.isclose(area, roc_auc_score(y, grade)), "KL concordance mismatch.")
    return {
        "knees": len(y),
        "positive": int(pos.sum()),
        "pairs": total,
        "higher": higher,
        "tied": same,
        "lower": total - higher - same,
        "same_fraction": same / total,
        "auroc": area,
    }


def run(root):
    source = root / "private/baseline04/paired.csv"
    meta = json.loads((root / "outputs/dev01/run.json").read_bytes())
    require(
        digest(source.read_bytes()) == meta["paired_sha256"], "Changed MRI pairing."
    )
    all_rows = pd.read_csv(source, dtype={"id": str, "project": str})
    require(all_rows.kl.isin(range(5)).all(), "Unsupported radiographic grade.")
    all_rows["kl"] = all_rows.kl.astype(int)
    all_rows["size"], all_rows["dominant"] = endpoints(
        all_rows[SIZE], all_rows[FRACTION]
    )
    eligible = (
        all_rows[~all_rows.hold_acquisition]
        .sort_values(["id", "side"])
        .reset_index(drop=True)
    )
    ref = pd.read_csv(
        root / REFERENCE, dtype={"id": str, "project": str, "dominant": "boolean"}
    )
    keys = ["id", "side", "kl", "project", "size", "dominant"]
    require(
        not all_rows.duplicated(["id", "side"]).any()
        and all(eligible[k].equals(ref[k]) for k in keys),
        "Incorrect outcome linkage.",
    )
    matched = eligible[eligible.dominant.notna()]
    measured = matched[matched.project.isin(["22", "65"])]
    records = []
    for name, df in [("Matched", matched), ("Composition projects", measured)]:
        for group, mask in [
            ("All", df.kl.between(0, 4)),
            ("KL 0-1", df.kl.le(1)),
            ("KL 0-2", df.kl.le(2)),
            ("KL 3-4", df.kl.ge(3)),
        ]:
            data = df[mask]
            for t in ("size", "dominant"):
                records.append(
                    {
                        "cohort": name,
                        "group": group,
                        "target": t,
                        "people": data.id.nunique(),
                        **compare_grades(data.kl.to_numpy(int), data[t].to_numpy(int)),
                    }
                )
    scores = pd.DataFrame(records)
    checks = []
    for name, rows in [
        ("Paired before holds", all_rows),
        ("Acquisition hold", all_rows[all_rows.hold_acquisition]),
        ("Original development", eligible),
        ("Both outcomes known", matched),
        ("Projects 22 and 65", measured),
    ]:
        part = rows[rows.kl.le(1)]
        checks.append(
            {
                "group": name,
                "people": part.id.nunique(),
                "knees": len(part),
                "size": int(part["size"].sum()),
                "unknown": int(part.dominant.isna().sum()),
                "noncystic": int(part.dominant.sum()),
            }
        )
    support = pd.DataFrame(checks)
    lines = [
        "# How much can KL grade alone explain?",
        "",
        (
            "This check simply ranks knees by the radiologist-assigned KL grade. A positive knee gets full credit if it has a higher grade than the negative knee and half credit for a tie. "
            "It uses no fitted model. Same-grade pairs give this rule an AUROC of exactly 0.5."
        ),
        "",
        "| Matched group | Outcome | Positive / knees | Opposite-outcome pairs with the same KL grade | AUROC using KL alone |",
        "|---|---|---:|---:|---:|",
    ]
    for row in scores[scores.cohort.eq("Matched")].itertuples():
        t = "BML" if row.target == "size" else "BME proxy"
        lines.append(
            f"| {row.group} | {t} | {row.positive} / {row.knees:,} | {row.same_fraction:.1%} | {row.auroc:.3f} |"
        )
    lines.extend(
        [
            "",
            (
                "A high pooled AUROC can arise from separating severity grades. This comparison cannot determine what the image network learned. "
                "A lower prevalence alone need not lower AUROC. Fewer independent positive patients make the estimate less precise and may limit what a network can learn."
            ),
            "",
            "## Remaining cases in the current paired release",
            "",
            "| KL 0–1 group | Knees | BML positive | Uncertain composition outcome | BME proxy positive |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for r in support.itertuples():
        lines.append(
            f"| {r.group} | {r.knees} | {r.size} | {r.unknown} | {r.noncystic} |"
        )
    lines.extend(
        [
            "",
            (
                "These groups overlap. The acquisition hold row provides an upper bound on additional cases if every original hold could be resolved. "
                "No held knees were added. Only compatible project reads already paired with clinical grades are counted. Composition projects use projects 22 and 65 only. "
                "Project 30 lacks composition scoring, so only its medial size-negative knees are retained in the matched comparison."
            ),
            "",
            "[Grade-only results](grade_mix.csv) · [Available cases](early_cases.csv) · [Patient bootstrap and fold counts](low_kl_support.md)",
            "",
        ]
    )
    publish(
        root,
        {
            "outputs/dev07/grade_mix.md": "\n".join(lines).encode(),
            "outputs/dev07/grade_mix.csv": scores.to_csv(index=False).encode(),
            "outputs/dev07/early_cases.csv": support.to_csv(index=False).encode(),
        },
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    run(cli.parse_args().root)
