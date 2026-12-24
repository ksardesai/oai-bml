"""Verify the four baseline regional MRI references and their patient partitions."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import expanded_data as expanded
from . import medial_labels as medial
from . import noncystic_verify as native
from .development_folds import publish, require

REGIONS = {
    "mt": ("MTA", "MTC", "MTP"),
    "lt": ("LTA", "LTC", "LTP"),
    "mf": ("MFC", "MFP"),
    "lf": ("LFC", "LFP"),
}
NAMES = {
    "mt": "Medial tibial plateau",
    "lt": "Lateral tibial plateau",
    "mf": "Medial femoral condyle",
    "lf": "Lateral femoral condyle",
}
PREFIX = "private/dev08"
MANIFEST = PREFIX + "/regional_references.json"


def endpoints(size, fraction):
    s = np.asarray(size, float)
    f = np.asarray(fraction, float)
    require(
        s.ndim == 2
        and s.shape[1] in (2, 3)
        and s.shape == f.shape
        and np.isin(s, range(4)).all()
        and (np.isnan(f) | np.isin(f, range(4))).all(),
        "Invalid size or composition grade.",
    )
    affected = s >= 2
    positive = (affected & (f == 3)).any(axis=1)
    indeterminate = (affected & np.isnan(f)).any(axis=1) & ~positive
    proxy = pd.array(positive, dtype="boolean")
    proxy[indeterminate] = pd.NA
    return affected.any(axis=1), proxy


def regional(paired, region):
    require(region in REGIONS, "Unknown anatomical region.")
    regions = REGIONS[region]
    sizes = paired[["size_" + r for r in regions]]
    fractions = paired[["fraction_" + r for r in regions]]
    out = paired[["id", "side", "kl", "project", "frequent"]].copy()
    out["size"], out["dominant"] = endpoints(sizes, fractions)
    require(
        out.dominant.isna().equals(out.project.eq("30") & out["size"]),
        "Unexpected composition coverage.",
    )
    return out[medial.COLUMNS]


def validate_union(frames, paired):
    require(
        tuple(k for rs in REGIONS.values() for k in rs) == tuple(native.REGIONS),
        "Regional map differs from the release dictionary.",
    )
    size = pd.concat([f["size"] for f in frames.values()], axis=1).any(axis=1)
    # Three-valued Boolean OR retains unknowns when no subregion qualifies.
    proxy = pd.Series(False, index=paired.index, dtype="boolean")
    for frame in frames.values():
        proxy = proxy | frame.dominant
    require(
        size.equals(paired.positive) and proxy.equals(paired.dominant),
        "Regional union differs from the original ten-subregion outcomes.",
    )


def references(root, base):
    # Reconstruct from the SAS releases with two readers and check the Contents,
    # Stats and BICL manual before accepting the previously matched regional fields.
    mt = medial.labels(root, base)
    require(
        mt.to_csv(index=False).encode() == (root / medial.REFERENCE).read_bytes(),
        "Original medial reference changed.",
    )
    paired = medial.comp.labels(root, base)
    require(paired.site.equals(base.site), "Site mismatch in paired data.")
    _, people = expanded.source_tables(root)
    require(
        people.id.is_unique
        and base.site.isin(expanded.CODES).all()
        and base.site.equals(base.id.map(people.set_index("id").site)),
        "Enrollment site mismatch.",
    )
    frames = {region: regional(paired, region) for region in REGIONS}
    require(frames["mt"].equals(mt), "Medial tibial reference mismatch.")
    validate_union(frames, paired)
    return frames


def reference_file(region):
    require(region in REGIONS, "Unknown anatomical region.")
    return f"{PREFIX}/reference_{region}.csv"


def read(root, region):
    """Load the checked 2,016-knee frame in the original dev07 ordering."""
    path = root / reference_file(region)
    manifest = root / MANIFEST
    for p in (path, manifest, path.parent, path.parent.parent):
        require(
            not p.is_symlink()
            and p.stat().st_uid == os.getuid()
            and not p.stat().st_mode & 0o077,
            "Unsafe regional reference.",
        )
    spec = json.loads(manifest.read_bytes())[region]
    raw = path.read_bytes()
    require(
        hashlib.sha256(raw).hexdigest() == spec["sha256"]
        and spec["areas"] == list(REGIONS[region]),
        "Regional reference digest mismatch.",
    )
    d = pd.read_csv(
        io.BytesIO(raw), dtype={"id": str, "project": str, "dominant": "boolean"}
    )
    require(
        list(d) == medial.COLUMNS
        and len(d) == 2016
        and d.id.nunique() == 1752
        and not d.duplicated(medial.KEYS).any()
        and d["size"].dtype == bool
        and d.project.isin(native.PROJECTS).all()
        and d.dominant.isna().equals(d.project.eq("30") & d["size"])
        and (d["size"] | ~d.dominant.fillna(False)).all(),
        "Invalid regional reference.",
    )
    return d


def coverage(frame, sites, region):
    parts = [medial.summarize(frame).assign(site="All")]
    for site in expanded.CODES:
        rows = medial.summarize(frame.loc[sites.eq(site)])
        parts.append(rows[rows.project.eq("All")].assign(site=site))
    table = pd.concat(parts, ignore_index=True)
    table.insert(0, "region", region)
    return table


def report(summary):
    lines = [
        "# Regional MRI outcomes",
        "",
        "The original 2,016 knees from 1,752 people have complete size scores. In each region a BML requires MOAKS size ≥2, including any cysts. The BME proxy also requires noncystic fraction grade 3 (above 66%) in that same subregion. It may include cysts. The posterior and central femoral scores are included. Anterior femoral scores are outside the tibiofemoral endpoint.",
        "",
        "Each region uses its own paired cohort with known status for both outcomes. Project 30 lacks composition scores. Its size-positive knees are excluded from that region’s paired comparison. Its size-negative knees cannot meet either threshold. This selection can shift apparent disease prevalence. Projects 22 and 65 have composition scores. The regional outcomes overlap and their counts cannot be summed.",
        "",
        "## Regional counts",
        "",
        "| Region | KL | All knees | BML | Unknown proxy | Paired knees | Paired people | Paired BML knees (people) | Proxy knees (people) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    overall = summary[summary.site.eq("All") & summary.project.eq("All")]
    for group in ("All", "KL 0-1", "KL 2", "KL 0-2"):
        for r in overall[overall.group.eq(group)].itertuples():
            lines.append(
                f"| {NAMES[r.region]} | {group} | {r.knees:,} | {r.size_positive:,} | {r.unknown:,} | {r.matched_knees:,} | {r.matched_people:,} | {r.matched_size_positive:,} ({r.matched_size_positive_people:,}) | {r.dominant_positive:,} ({r.dominant_positive_people:,}) |"
            )
    lines.extend(
        [
            "",
            "## Release verification",
            "",
            "We checked baseline kMRI_SQ_MOAKS_BICL00 v0.3 against its SAS metadata, Contents, Stats and the BICL manual, Table 2. The two SAS readers agreed on the numeric fields. The recorded missing tags matched release frequencies. The original choice of one compatible whole read per knee was preserved. The union of the four regional labels reproduces the previous ten-subregion size and composition endpoints, including unknowns. The medial tibial reference matches the earlier experiment exactly.",
            "",
            "Screening PA films are linked to analytic V00. The radiographic grades were checked against kXR_SQ_BU00 v0.9 project 15 and collection codes against V00SITE in Enrollees release 25. The site codes identify internal OAI groups. Both knees of each participant stay together.",
            "",
            "| Region | Subregion | Size with cysts | Noncystic share |",
            "|---|---|---|---|",
        ]
    )
    for region, areas in REGIONS.items():
        for k in areas:
            j = list(native.REGIONS).index(k)
            name = {"A": "Anterior", "C": "Central", "P": "Posterior"}[k[-1]]
            lines.append(
                f"| {NAMES[region]} | {name} | `{native.SIZES[j]}` | `{native.FRACTIONS[j]}` |"
            )
    lines.extend(
        [
            "",
            "## Validation coverage",
            "",
            "All three pre-existing participant assignments have both classes for each outcome in every overall training, validation and test fold. The label coverage table includes separate site and MRI project summaries with all KL grades and symptomatic early knees. Symptoms require frequent ipsilateral screening symptoms. Individual KL strata can be sparse or have no positives even when both classes are represented overall.",
            "",
            "[Coverage by site, project and KL](label_coverage.csv) · [Patient split counts](label_balance.csv)",
            "",
        ]
    )
    return "\n".join(lines)


def run(root):
    base = medial.checked_data(root)
    frames = references(root, base)
    files, entries, counts, checks = {}, {}, [], []
    for region, d in frames.items():
        checks.append(medial.partitions(root, base, d).assign(region=region))
        counts.append(coverage(d, base.site, region))
        raw = d.to_csv(index=False).encode()
        files[reference_file(region)] = raw
        entries[region] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "areas": REGIONS[region],
        }
    summary = pd.concat(counts, ignore_index=True)
    files[MANIFEST] = (json.dumps(entries, sort_keys=True, indent=2) + "\n").encode()
    files["outputs/dev08/label_coverage.csv"] = summary.to_csv(index=False).encode()
    files["outputs/dev08/label_balance.csv"] = (
        pd.concat(checks, ignore_index=True).to_csv(index=False).encode()
    )
    files["outputs/dev08/labels.md"] = report(summary).encode()
    publish(root, files)
    for region, d in frames.items():
        require(read(root, region).equals(d), "Regional reference round-trip failed.")
    print(
        "Verified all four regional outcomes and the three original participant splits."
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)
