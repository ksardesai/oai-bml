"""Verified baseline medial tibial outcomes and grouped patient-split checks."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import component_training as comp
from . import noncystic_verify as native
from .development_folds import publish, require, verify
from .encode_cohort import checked_data
from .repeat_folds import SEEDS

AREAS = ("MTA", "MTC", "MTP")
SIZE = ["size_" + site for site in AREAS]
FRACTION = ["fraction_" + site for site in AREAS]
KEYS = ["id", "side"]
COLUMNS = [*KEYS, "kl", "project", "size", "dominant", "frequent"]
REFERENCE = "private/dev07/reference.csv"


def endpoints(size, fraction):
    """A single region must satisfy both thresholds. Preserve missing fractions."""
    s = np.asarray(size, dtype=float)
    f = np.asarray(fraction, dtype=float)
    require(
        s.ndim == 2
        and s.shape[1] == 3
        and s.shape == f.shape
        and np.isin(s, range(4)).all()
        and (np.isnan(f) | np.isin(f, range(4))).all(),
        "Missing or invalid medial tibial grades.",
    )
    large = s >= 2
    positive = (large & (f == 3)).any(axis=1)
    unresolved = (large & np.isnan(f)).any(axis=1) & ~positive
    composition = pd.array(positive, dtype="boolean")
    composition[unresolved] = pd.NA
    return large.any(axis=1), composition


def labels(root, base):
    """Return one record per existing study knee in the exact activation-cache order."""
    require(
        tuple(native.REGIONS[k] for k in AREAS) == ("TMA", "TMC", "TMP"),
        "Anatomical mismatch.",
    )
    source = native.reconstruct(root)
    paired = comp.labels(root, base)
    comp.confirm(root, base, paired)
    cols = [*KEYS, "project", "kl", "positive"]
    require(
        len(base) == len(paired) == len(source) == 2016
        and source[cols].equals(paired[cols])
        and source.dominant.equals(paired.dominant)
        and base[KEYS].equals(paired[KEYS])
        and paired.frequent.equals(base.frequent)
        and paired.frequent.dropna().isin([0, 1]).all(),
        "Unmatched native or clinical data.",
    )
    size, dominant = endpoints(paired[SIZE], paired[FRACTION])
    out = paired[[*KEYS, "kl", "project", "frequent"]].copy()
    out["size"] = size
    out["dominant"] = dominant
    require(
        out["size"].equals(paired.medial_tibial)
        and out.dominant.isna().equals(out.project.eq("30") & out["size"])
        and (out.dominant.fillna(False) <= paired.dominant.fillna(False)).all(),
        "Inconsistent medial tibial outcomes.",
    )
    return out[COLUMNS]


def partitions(root, base, reference):
    manifest = pd.read_csv(root / "outputs/dev03/repeat_partitions.csv").set_index(
        "seed", verify_integrity=True
    )
    require(base[KEYS].equals(reference[KEYS]), "Cohort order changed.")
    keep = reference.dominant.notna()
    rows = []
    for seed in SEEDS:
        file = root / f"private/dev03/s{seed}/folds.csv"
        require(
            not file.is_symlink()
            and not file.parent.is_symlink()
            and hashlib.sha256(file.read_bytes()).hexdigest()
            == manifest.at[seed, "sha256"],
            "Patient folds changed.",
        )
        folds = pd.read_csv(file, dtype={"id": str})
        verify(base, folds)
        for target in ("size", "dominant"):
            selected = base.loc[keep].copy()
            selected["positive"] = reference.loc[keep, target].astype(bool)
            counts = verify(
                selected.reset_index(drop=True), folds.loc[keep].reset_index(drop=True)
            )
            rows.append(counts.assign(seed=seed, target=target))
    return pd.concat(rows, ignore_index=True)


def summarize(data):
    projects = {
        "All": data,
        "22+65": data[data.project.isin(["22", "65"])],
        **{p: data[data.project == p] for p in native.PROJECTS},
    }
    rows = []
    for project, group in projects.items():
        strata = {
            "All": group,
            **{f"KL {g}": group[group.kl == g] for g in range(5)},
            "KL 0-1": group[group.kl <= 1],
            "KL 0-2": group[group.kl <= 2],
            "Symptomatic KL 0-2": group[group.kl.le(2) & group.frequent.eq(1)],
        }
        for label, subset in strata.items():
            matched = subset[subset.dominant.notna()]
            rows.append(
                {
                    "project": project,
                    "group": label,
                    "people": subset.id.nunique(),
                    "knees": len(subset),
                    "size_positive": int(subset["size"].sum()),
                    "size_positive_people": subset.loc[subset["size"], "id"].nunique(),
                    "size_prevalence": subset["size"].mean(),
                    "unknown": len(subset) - len(matched),
                    "matched_people": matched.id.nunique(),
                    "matched_knees": len(matched),
                    "matched_size_positive": int(matched["size"].sum()),
                    "matched_size_positive_people": matched.loc[
                        matched["size"], "id"
                    ].nunique(),
                    "matched_size_prevalence": matched["size"].mean(),
                    "dominant_positive": int(matched.dominant.sum()),
                    "dominant_positive_people": matched.loc[
                        matched.dominant, "id"
                    ].nunique(),
                    "dominant_prevalence": matched.dominant.astype(bool).mean(),
                    "missing_frequent": int(subset.frequent.isna().sum()),
                }
            )
    return pd.DataFrame(rows)


def describe(coverage, balance):
    summary = coverage.set_index(["project", "group"])
    a = summary.loc[("All", "All")]
    p = summary.loc[("30", "All")]
    rows = [
        "# Medial tibial plateau MRI reference",
        "",
        (
            f"Of {int(a.knees):,} original knees, {int(a.size_positive):,} ({a.size_prevalence:.1%}) had size grade 2 or 3 "
            "in at least one medial tibial subregion. Size includes cysts. The predominantly noncystic proxy requires "
            "fraction grade 3 (above 66%) in the **same qualifying subregion**. It can include cystic tissue."
        ),
        "",
        (
            f"The paired analysis includes {int(a.matched_knees):,} knees from {int(a.matched_people):,} people. "
            f"Among those knees, {int(a.matched_size_positive):,} ({a.matched_size_prevalence:.1%}) meet the size definition and "
            f"{int(a.dominant_positive):,} ({a.dominant_prevalence:.1%}) meet the proxy definition."
        ),
        "",
        "## Coverage by radiographic grade and MRI project",
        "",
        "| Group | All knees | Size ≥2 | Unknown proxy | Paired knees | Paired people | Paired size ≥2 | Paired proxy positive |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in coverage[
        coverage.project.eq("All") | coverage.group.eq("All")
    ].itertuples():
        label = item.group if item.project == "All" else "Project " + item.project
        values = (
            item.knees,
            item.size_positive,
            item.unknown,
            item.matched_knees,
            item.matched_people,
            item.matched_size_positive,
            item.dominant_positive,
        )
        rows.append("| " + label + " | " + " | ".join(f"{k:,}" for k in values) + " |")
    rows.extend(
        [
            "",
            (
                f"Project 30 supplies size only. All {int(p.unknown):,} knees with a qualifying medial tibial lesion from this project have "
                f"unknown composition and leave both matched analyses. The other {int(p.matched_knees):,} knees in project 30 cannot meet "
                "either regional definition because all three size grades are below 2. A large lesion outside the medial tibia does not change "
                "the regional outcome. This selection can alter disease prevalence. Projects 22 and 65 have composition measurements."
            ),
            "",
            (
                f"Symptoms refer to frequent ipsilateral screening symptoms. {int(a.missing_frequent)} original knees had unknown status. "
                "We require a documented positive response to enter the symptomatic subgroup."
            ),
            "",
            "## Source verification",
            "",
            (
                "The baseline kMRI_SQ_MOAKS_BICL00 SAS release 0.3 was rechecked against the Contents dictionary (pp. 9–10), "
                "Stats frequency tables and the BICL manual (Table 2, p. 5 and project sections 2, 3 and 6). The source table, "
                "missing tags, selected whole read, project, side and radiographic grades were compared with the original paired data. "
                "Only projects 22, 30 and 65 enter this analysis. The original cohort required ten complete tibiofemoral size grades."
            ),
            "",
            "| Medial tibia | Size including cysts | Noncystic fraction |",
            "|---|---|---|",
        ]
    )
    for region, name in zip(AREAS, ("Anterior", "Central", "Posterior"), strict=True):
        i = list(native.REGIONS).index(region)
        rows.append(f"| {name} | `{native.SIZES[i]}` | `{native.FRACTIONS[i]}` |")
    rows.extend(["", "## Frozen patient partitions", ""])
    for target, title in [
        ("size", "BML size"),
        ("dominant", "Predominantly noncystic proxy"),
    ]:
        b = balance[balance.target == target]
        test = b.loc[b.role.eq("test"), "positive"]
        inner = b.loc[b.role.eq("validation"), "positive"]
        rows.append(
            f"- {title} had {test.min()}–{test.max()} positive knees per outer test fold and {inner.min()}–{inner.max()} per inner validation fold."
        )
    rows.extend(
        [
            "",
            (
                "All three original patient assignments support both outcome classes at each training and evaluation step for the paired cohort. "
                "Every split preserves participant and film separation. Subgroup event counts are small, especially in KL 0–2. "
                "The counts describe internal OAI cohorts and do not validate region placement on the radiographs."
            ),
            "",
            "[Detailed coverage](label_coverage.csv) · [Partition balance](label_balance.csv)",
            "",
        ]
    )
    return "\n".join(rows)


def run(root):
    base = checked_data(root)
    ref = labels(root, base)
    balance = partitions(root, base, ref)
    coverage = summarize(ref)
    publish(
        root,
        {
            REFERENCE: ref.to_csv(index=False).encode(),
            "outputs/dev07/label_coverage.csv": coverage.to_csv(index=False).encode(),
            "outputs/dev07/label_balance.csv": balance.to_csv(index=False).encode(),
            "outputs/dev07/labels.md": describe(coverage, balance).encode(),
        },
    )
    print("Verified medial tibial reference and all three frozen patient partitions.")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)
