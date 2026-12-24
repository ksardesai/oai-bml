"""Verify lateral and whole tibiofemoral MRI endpoints in the original knee order."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from . import medial_joint as medial
from . import multitask_audit as audit
from . import noncystic_verify as native
from . import regional_fit as fit
from . import regional_labels as source
from .development_folds import publish, require, verify

REGIONS = {
    "lateral": ("LTA", "LTC", "LTP", "LFC", "LFP"),
    "whole": tuple(native.REGIONS),
}
NAMES = {"lateral": "Lateral compartment", "whole": "Whole tibiofemoral knee"}
MANIFEST = "private/dev10/combined_labels.json"
OUT = "outputs/dev10/"


def reference_file(region):
    require(region in REGIONS, "Unknown MRI endpoint.")
    return f"private/dev10/reference_{region}.csv"


def merged(root, region):
    require(region in REGIONS, "Unknown MRI endpoint.")
    lateral = medial.union(source.read(root, "lt"), source.read(root, "lf"))
    return lateral if region == "lateral" else medial.union(medial.read(root), lateral)


def derive(root, base):
    verified = native.reconstruct(root)
    require(
        verified[native.KEYS].equals(base[native.KEYS])
        and verified.kl.equals(base.kl)
        and REGIONS["lateral"] == source.REGIONS["lt"] + source.REGIONS["lf"]
        and set(REGIONS["whole"]) == set(medial.REGIONS["medial"] + REGIONS["lateral"]),
        "Verification cohort or anatomical definitions differ.",
    )
    mri, _ = native.source(
        root,
        "mri",
        native.MRI,
        "kmri_sq_moaks_bicl00",
        "0.3",
        native.SIZES + native.FRACTIONS,
    )
    sel = (
        native.choose(mri)
        .reindex(pd.MultiIndex.from_frame(base[native.KEYS]))
        .reset_index()
    )
    require(
        sel[native.KEYS].equals(base[native.KEYS])
        and sel.project.equals(verified.project)
        and sel.record.eq(base.mri_record.astype(int)).all(),
        "Incorrect source record.",
    )
    _, people = source.expanded.source_tables(root)
    require(
        people.id.is_unique
        and base.site.equals(base.id.map(people.set_index("id").site)),
        "Unexpected enrollment site code.",
    )
    frames = {}
    for label, areas in {**source.REGIONS, **REGIONS}.items():
        cols = [list(native.REGIONS).index(area) for area in areas]
        size = sel[[native.SIZES[j] for j in cols]]
        frac = sel[[native.FRACTIONS[j] for j in cols]]
        d = base[["id", "side", "kl", "frequent"]].copy()
        d["project"] = sel.project
        reduce_grades = native.endpoints if label == "whole" else medial.summarize_raw
        d["size"], d["dominant"] = reduce_grades(size, frac)
        d = d[source.medial.COLUMNS]
        expected = merged(root, label) if label in REGIONS else source.read(root, label)
        require(
            d.equals(expected)
            and d.dominant.isna().equals(d["size"] & d.project.eq("30")),
            "Native outcome or composition missingness mismatch.",
        )
        if label in REGIONS:
            frames[label] = d
    require(
        frames["whole"]["size"].equals(verified.positive)
        and frames["whole"].dominant.equals(verified.dominant),
        "Original ten-subregion reference changed.",
    )
    return frames


def read(root, region):
    """Return all study knees in image order, preserving unknown composition."""
    raw = audit.read(root / reference_file(region))
    record = json.loads(audit.read(root / MANIFEST))[region]
    require(
        record["sha256"] == hashlib.sha256(raw).hexdigest()
        and record["areas"] == list(REGIONS[region]),
        "Changed combined reference.",
    )
    d = merged(root, region)
    require(d.to_csv(index=False).encode() == raw, "Regional reference mismatch.")
    return d


def save(root, frames):
    files, spec = {}, {}
    for region, areas in REGIONS.items():
        payload = frames[region].to_csv(index=False).encode()
        files[reference_file(region)] = payload
        spec[region] = {"areas": areas, "sha256": hashlib.sha256(payload).hexdigest()}
    files[MANIFEST] = (json.dumps(spec, sort_keys=True, indent=2) + "\n").encode()
    publish(root, files)
    for k in REGIONS:
        require(read(root, k).equals(frames[k]), "Reference round trip mismatch.")


def partitions(root, base, frames):
    counts = []
    extra = fit.extra_knees.read(root, base)[0]
    for scheme in fit.SCHEMES:
        folds = fit.assignments(root, base, scheme)
        keys = [*fit.FOLDS, "image_uid", "kl"]
        old = audit.csv(audit.read(root / f"private/dev09/joint/{scheme}/folds.csv"))
        for label, ref in frames.items():
            study = fit.cohort(base, ref, extra, folds)
            audit.check_folds(study[fit.FOLD_KEYS])
            require(
                old[keys].equals(study[keys]),
                "Different participant or film partitions.",
            )
            keep = ref.dominant.notna()
            for t in fit.TARGETS:
                d = base.loc[keep].copy()
                d["positive"] = ref.loc[keep, t].astype(bool)
                balance = verify(
                    d.reset_index(drop=True), folds.loc[keep].reset_index(drop=True)
                )
                counts.append(balance.assign(region=label, target=t, scheme=scheme))
    return pd.concat(counts, ignore_index=True)


def overlap(region, first, second, ref):
    """Count knee intersections only within the matching paired endpoint cohort."""
    require(
        region in REGIONS and medial.union(first, second).equals(ref),
        "Overlap reference mismatch.",
    )
    labels = ("Tibia", "Femur") if region == "lateral" else ("Medial", "Lateral")
    rows = []
    for group, selected in [
        ("All", ref.kl.notna()),
        ("KL 0-1", ref.kl.lt(2)),
        ("KL 2", ref.kl.eq(2)),
        ("KL 0-2", ref.kl.le(2)),
    ]:
        keep = selected & ref.dominant.notna()
        for endpoint in fit.TARGETS:
            a = first.loc[keep, endpoint]
            b = second.loc[keep, endpoint]
            require(
                a.notna().all() and b.notna().all(), "Partial overlap classification."
            )
            for category, mask in [
                (labels[0] + " only", a & ~b),
                (labels[1] + " only", ~a & b),
                ("Both", a & b),
                ("Either", a | b),
                ("Neither", ~a & ~b),
            ]:
                rows.append(
                    {
                        "region": region,
                        "group": group,
                        "target": endpoint,
                        "category": category,
                        "knees": int(mask.sum()),
                        "people": ref.loc[keep].loc[mask, "id"].nunique(),
                    }
                )
    return pd.DataFrame(rows)


def report(coverage, balance, cross):
    overall = coverage[coverage.site.eq("All") & coverage.project.eq("All")]
    main = overall[overall.group.eq("All")].set_index("region", verify_integrity=True)
    lines = [
        "# Lateral and whole tibiofemoral MRI outcomes",
        "",
        "The lateral outcome covers three tibial and two femoral subregions. The whole-knee outcome uses these five and the five corresponding medial subregions. Both exclude the patellofemoral and subspinous regions. Each outcome uses one selected enrollment MRI read for the knee linked to the screening PA film.",
        "",
        "A BML requires a MOAKS size score of 2 or 3 in any included subregion, including cysts. The BME proxy additionally requires a noncystic fraction grade of 3 (above 66%) in that same subregion. It can include cysts. If no lesion meets both conditions but a size-positive lesion lacks composition, the proxy is unknown.",
        "",
        "## Coverage",
        "",
        "| MRI outcome area | KL | Size graded | BML | Unknown proxy | Paired knees (people) | Paired BML knees (people) | Proxy knees (people) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group in ("All", "KL 0-1", "KL 2", "KL 0-2"):
        for r in overall[overall.group.eq(group)].itertuples():
            lines.append(
                f"| {NAMES[r.region]} | {group} | {r.knees:,} | {r.size_positive:,} | {r.unknown:,} | {r.matched_knees:,} ({r.matched_people:,}) | {r.matched_size_positive:,} ({r.matched_size_positive_people:,}) | {r.dominant_positive:,} ({r.dominant_positive_people:,}) |"
            )
    lines.extend(
        [
            "",
            f"Project 30 did not record composition. This leaves {main.loc['lateral', 'unknown']} size-positive knees outside the paired lateral analysis and {main.loc['whole', 'unknown']} outside the paired whole-knee analysis. Their size grades remain available. Project 30 contributes only negatives to these paired analyses, which can affect discrimination and prevalence. Projects 22 and 65 have composition measurements.",
            "",
            "## Where the lesions occurred",
            "",
        ]
    )
    for region, left, right in [
        ("lateral", "Lateral tibia", "Lateral femur"),
        ("whole", "Medial", "Lateral"),
    ]:
        lines.extend(
            [
                f"### {NAMES[region]}",
                "",
                f"| Outcome | {left} only | {right} only | Both | Either | Neither |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for t, name in (("size", "BML"), ("dominant", "BME proxy")):
            d = cross[
                cross.region.eq(region) & cross.group.eq("All") & cross.target.eq(t)
            ]
            lines.append("| " + " | ".join([name, *[f"{v:,}" for v in d.knees]]) + " |")
        lines.append("")
    lines.extend(
        [
            "Each table counts knees within its own paired cohort. A knee meeting the outcome in both locations contributes once to the total. A knee without a qualifying lesion can still have smaller lesions.",
            "",
            "## Release checks",
            "",
            "The native kMRI_SQ_MOAKS_BICL00 v0.3 SAS records were checked with two readers against the release Contents, Stats, missing-value frequencies, embedded field labels and BICL manual Table 2. The chosen record, project, side and four original regional outcomes matched. The lateral grades reproduced the union of the lateral tibial and femoral outcomes. The ten individual grades reproduced the union of the two compartments and the original whole-knee reference, including missing values.",
            "",
            "| Region | Subregion | Size with cysts | Noncystic fraction |",
            "|---|---|---|---|",
        ]
    )
    for key, areas in source.REGIONS.items():
        for area in areas:
            i = list(native.REGIONS).index(area)
            pos = {"A": "Anterior", "C": "Central", "P": "Posterior"}[area[2]]
            lines.append(
                f"| {source.NAMES[key]} | {pos} | `{native.SIZES[i]}` | `{native.FRACTIONS[i]}` |"
            )
    lines.extend(
        [
            "",
            "## Positive knees per outer test fold",
            "",
            "The three five-fold patient assignments and five held-out enrollment codes match the earlier medial models. Both knees and all images from a participant stay together. Each outer training set uses three grouped inner folds. Each overall training, validation and test partition contains both classes, although individual KL strata can have few or no positives.",
            "",
            "| MRI outcome area | Outcome | Patient splits | Held-out enrollment codes |",
            "|---|---|---:|---:|",
        ]
    )
    for key, name in NAMES.items():
        for t, label in (("size", "BML"), ("dominant", "BME proxy")):
            r = balance[
                balance.region.eq(key) & balance.role.eq("test") & balance.target.eq(t)
            ]
            ranges = []
            for mask in (r.scheme.ne("site"), r.scheme.eq("site")):
                vals = r.loc[mask, "positive"]
                ranges.append(f"{vals.min()}–{vals.max()}")
            lines.append("| " + " | ".join([name, label, *ranges]) + " |")
    lines.extend(
        [
            "",
            "[Coverage by site, project and KL](label_coverage.csv) · [Overlap by KL](label_overlap.csv) · [Training and test partitions](label_balance.csv)",
            "",
        ]
    )
    return "\n".join(lines)


def run(root):
    base = fit.checked_data(root)
    frames = derive(root, base)
    counts = partitions(root, base, frames)
    coverage = pd.concat(
        [source.coverage(d, base.site, k) for k, d in frames.items()], ignore_index=True
    )
    cross = pd.concat(
        [
            overlap(
                "lateral",
                source.read(root, "lt"),
                source.read(root, "lf"),
                frames["lateral"],
            ),
            overlap("whole", medial.read(root), frames["lateral"], frames["whole"]),
        ],
        ignore_index=True,
    )
    save(root, frames)
    publish(
        root,
        {
            OUT + "labels.md": report(coverage, counts, cross).encode(),
            OUT + "label_coverage.csv": coverage.to_csv(index=False).encode(),
            OUT + "label_balance.csv": counts.to_csv(index=False).encode(),
            OUT + "label_overlap.csv": cross.to_csv(index=False).encode(),
        },
    )
    print(
        "Verified lateral and whole tibiofemoral outcomes and all patient and site partitions."
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    run(cli.parse_args().root)
