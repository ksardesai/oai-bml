"""Verify compartment and site-specific medial MRI endpoints for paired-crop models."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import multitask_audit as audit
from . import noncystic_verify as native
from . import regional_fit as fit
from . import regional_labels as source
from .development_folds import publish, require, verify

REGIONS = {"mt": ("MTA", "MTC", "MTP"), "mf": ("MFC", "MFP")}
REGIONS["medial"] = REGIONS["mt"] + REGIONS["mf"]
NAMES = {"mt": "Medial tibia", "mf": "Medial femur", "medial": "Either medial bone"}
KEYS = ["id", "side", "kl", "project", "frequent"]
REFERENCE = "private/dev09/reference_medial.csv"
MANIFEST = "private/dev09/medial_joint.json"
OUT = "outputs/dev09/"


def union(tibia, femur):
    """Require a single knee, visit cohort and project. Null OR False remains null."""
    require(
        tibia[KEYS].equals(femur[KEYS]) and not tibia.duplicated(native.KEYS).any(),
        "Incompatible regional references.",
    )
    out = tibia.copy()
    out["size"] = tibia["size"] | femur["size"]
    out["dominant"] = tibia.dominant.astype("boolean") | femur.dominant.astype(
        "boolean"
    )
    return out


def summarize_raw(size, frac):
    """Compare measures within each location first and reduce across locations last."""
    a = np.asarray(size, dtype=float)
    b = np.asarray(frac, dtype=float)
    require(
        a.ndim == 2
        and a.shape == b.shape
        and a.shape[1] in [2, 3, 5]
        and np.isin(a, range(4)).all()
        and (np.isnan(b) | np.isin(b, range(4))).all(),
        "Invalid regional grade.",
    )
    qualifying = a >= 2
    high = (qualifying & (b == 3)).any(axis=1)
    unknown = (qualifying & np.isnan(b)).any(axis=1)
    out = pd.array(high, dtype="boolean")
    out[~high & unknown] = pd.NA
    return qualifying.any(axis=1), out


def derive(root, base):
    prior = {r: source.read(root, r) for r in ("mt", "mf")}
    prior["medial"] = union(prior["mt"], prior["mf"])
    verified = native.reconstruct(root)
    require(
        verified[native.KEYS].equals(base[native.KEYS]) and verified.kl.equals(base.kl),
        "Verification cohort mismatch.",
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
    for label, areas in REGIONS.items():
        cols = [list(native.REGIONS).index(area) for area in areas]
        size = sel[[native.SIZES[j] for j in cols]]
        frac = sel[[native.FRACTIONS[j] for j in cols]]
        d = base[["id", "side", "kl", "frequent"]].copy()
        d["project"] = sel.project
        d["size"], d["dominant"] = summarize_raw(size, frac)
        d = d[source.medial.COLUMNS]
        require(
            d.equals(prior[label])
            and d.dominant.isna().equals(d["size"] & d.project.eq("30")),
            "Native regional outcome or composition missingness mismatch.",
        )
        frames[label] = d
    return frames


def read(root):
    """Return all study knees in image order. A missing dominant value masks both outcomes."""
    raw = audit.read(root / REFERENCE)
    record = json.loads(audit.read(root / MANIFEST))
    require(
        record["sha256"] == hashlib.sha256(raw).hexdigest()
        and record["areas"] == list(REGIONS["medial"]),
        "Changed combined reference.",
    )
    d = union(source.read(root, "mt"), source.read(root, "mf"))
    require(
        d.to_csv(index=False).encode() == raw,
        "Regional inputs differ from the verified five-location outcome.",
    )
    return d


def save(root, frames):
    payload = frames["medial"].to_csv(index=False).encode()
    spec = {"areas": REGIONS["medial"], "sha256": hashlib.sha256(payload).hexdigest()}
    publish(
        root,
        {
            REFERENCE: payload,
            MANIFEST: (json.dumps(spec, sort_keys=True, indent=2) + "\n").encode(),
        },
    )
    require(
        read(root).equals(frames["medial"]), "Medial compartment round trip mismatch."
    )


def partitions(root, base, frames):
    counts = []
    extra = fit.extra_knees.read(root, base)[0]
    for scheme in fit.SCHEMES:
        folds = fit.assignments(root, base, scheme)
        group = None
        for label, ref in frames.items():
            study = fit.cohort(base, ref, extra, folds)
            audit.check_folds(study[fit.FOLD_KEYS])
            shared = study[[*fit.FOLDS, "image_uid", "kl"]]
            if group is None:
                group = shared
            require(group.equals(shared), "Different participant or film partitions.")
            if label != "medial":
                raw = audit.read(root / f"private/dev08/{label}/{scheme}/folds.csv")
                for field in fit.FIELDS:
                    record = json.loads(
                        audit.read(
                            root / f"outputs/dev08/{label}/{scheme}_{field}.json"
                        )
                    )
                    require(
                        record["folds"] == hashlib.sha256(raw).hexdigest(),
                        "Changed dev08 partitions.",
                    )
                require(
                    study[fit.FOLD_KEYS].equals(audit.csv(raw)),
                    "Incorrect split or MRI mask.",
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


def overlap(frames):
    t, f, m = [frames[r] for r in ("mt", "mf", "medial")]
    require(union(t, f).equals(m), "Unexpected overlap.")
    rows = []
    for group, selected in [
        ("All", m.kl.notna()),
        ("KL 0-1", m.kl.lt(2)),
        ("KL 2", m.kl.eq(2)),
        ("KL 0-2", m.kl.le(2)),
    ]:
        for endpoint in fit.TARGETS:
            keep = selected & m.dominant.notna()
            a = t.loc[keep, endpoint].astype(bool)
            b = f.loc[keep, endpoint].astype(bool)
            for category, mask in [
                ("Tibia only", a & ~b),
                ("Femur only", ~a & b),
                ("Both", a & b),
                ("Either", a | b),
                ("Neither", ~a & ~b),
            ]:
                rows.append(
                    {
                        "group": group,
                        "target": endpoint,
                        "category": category,
                        "knees": int(mask.sum()),
                        "people": m.loc[keep].loc[mask, "id"].nunique(),
                    }
                )
    return pd.DataFrame(rows)


def report(table, counts, overlap_table):
    overall = table[table.site.eq("All") & table.project.eq("All")]
    main = overall[(overall.group == "All") & (overall.region == "medial")].iloc[0]
    lines = [
        "# MRI outcomes for the two medial radiograph crops",
        "",
        "Each MRI outcome uses the selected baseline MOAKS reading for the same knee. The regional targets retain their original definitions. A separate compartment target permits a lesion in either medial bone. Combining image features alone does not change which MRI subregions qualify for each target.",
        "",
        "BML requires a size score of 2 or 3, including any cysts. The BME proxy additionally requires a noncystic fraction score of 3 (above 66%) at that same site. It can include cystic tissue. If any qualifying lesion lacks composition and none meets the proxy criterion, the proxy remains unknown. All comparisons for a given target use knees with known status for both outcomes.",
        "",
        "## Coverage",
        "",
        "| Target | KL | Eligible size scores | Size positive | Unknown proxy | Paired knees (people) | Paired BML knees (people) | Proxy knees (people) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("All", "KL 0-1", "KL 2", "KL 0-2"):
        for r in overall[overall.group.eq(name)].itertuples():
            lines.append(
                f"| {NAMES[r.region]} | {name} | {r.knees:,} | {r.size_positive} | {r.unknown} | {r.matched_knees:,} ({r.matched_people:,}) | {r.matched_size_positive} ({r.matched_size_positive_people}) | {r.dominant_positive} ({r.dominant_positive_people}) |"
            )
    lines.extend(
        [
            "",
            f"The compartment analysis excludes {main.unknown} size-positive knees in project 30 because it did not measure composition. Project 30 contributes only negatives in each paired comparison. The three targets have different denominators. The size rule can still be evaluated on all {main.knees:,} original knees.",
            "",
            "## Overlap on the compartment cohort",
            "",
            "| MRI outcome | Tibia only | Femur only | Both | Either | Neither |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for key, label in (("size", "BML"), ("dominant", "BME proxy")):
        rows = overlap_table[
            overlap_table.group.eq("All") & overlap_table.target.eq(key)
        ]
        lines.append("| " + " | ".join([label, *[str(v) for v in rows.knees]]) + " |")
    lines.extend(
        [
            "",
            "These are knee counts. A knee positive in both bones contributes once to the compartment endpoint. People can have knees in different categories.",
            "",
            "## Source checks",
            "",
            "The native SAS baseline release kMRI_SQ_MOAKS_BICL00 v0.3 was read again and checked against its Contents and Stats files, embedded labels, missing tags and BICL manual Table 2. The selected read, side, project and two prior regional endpoints agreed with the stored results. The five-site endpoint calculated from native fields agreed with the three-valued union of both regional endpoints, including missing values.",
            "",
            "| MRI site | Size including cysts | Noncystic share |",
            "|---|---|---|",
        ]
    )
    for area in REGIONS["medial"]:
        j = list(native.REGIONS).index(area)
        name = {"T": "Medial tibia", "F": "Medial femur"}[area[1]]
        pos = {"A": "anterior", "C": "central", "P": "posterior"}[area[2]]
        lines.append(
            f"| {name}, {pos} | `{native.SIZES[j]}` | `{native.FRACTIONS[j]}` |"
        )
    lines.extend(
        [
            "",
            "The screening PA radiograph remains linked to the enrollment MRI assessment at analytic V00. The source grades come from BU project 15 and site codes A–E come from V00SITE. Each patient and film stays in one partition across both input crops and all auxiliary knees. Three five-fold patient assignments and one five-fold site assignment reproduce the prior partitions. Each outer training set contains three participant-grouped validation folds.",
            "",
            "## Positive knees per outer test fold",
            "",
            "| Target | MRI outcome | Patient splits | Held-out enrollment codes |",
            "|---|---|---:|---:|",
        ]
    )
    for key, name in NAMES.items():
        for t, label in (("size", "BML"), ("dominant", "BME proxy")):
            r = counts[
                counts.region.eq(key) & counts.target.eq(t) & counts.role.eq("test")
            ]
            ranges = []
            for mask in (r.scheme.ne("site"), r.scheme.eq("site")):
                vals = r.loc[mask, "positive"]
                ranges.append(f"{vals.min()}–{vals.max()}")
            lines.append("| " + " | ".join([name, label, *ranges]) + " |")
    lines.extend(
        [
            "",
            "Every overall training, validation and test partition contains both outcomes for each binary task. Individual KL groups can have few or no positive cases.",
            "",
            "[Counts by site, project and KL](label_coverage.csv) · [Overlap by KL](label_overlap.csv) · [All training and test partitions](label_balance.csv)",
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
    joint = overlap(frames)
    save(root, frames)
    publish(
        root,
        {
            OUT + "labels.md": report(coverage, counts, joint).encode(),
            OUT + "label_balance.csv": counts.to_csv(index=False).encode(),
            OUT + "label_coverage.csv": coverage.to_csv(index=False).encode(),
            OUT + "label_overlap.csv": joint.to_csv(index=False).encode(),
        },
    )
    print(
        "Verified three medial MRI references, source grades, patient and site partitions."
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)
