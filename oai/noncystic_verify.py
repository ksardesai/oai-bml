"""Independently reconstruct the same-region composition endpoint from native OAI SAS."""

import argparse
import hashlib
import io
import os
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyreadstat

from .development_folds import SEED, publish, require

KEYS = ["id", "side"]
REGIONS = dict(
    zip(
        ["MTA", "MTC", "MTP", "LTA", "LTC", "LTP", "MFC", "MFP", "LFC", "LFP"],
        ["TMA", "TMC", "TMP", "TLA", "TLC", "TLP", "FMC", "FMP", "FLC", "FLP"],
        strict=True,
    )
)
SIZES = ["V00MBMS" + suffix for suffix in REGIONS.values()]
FRACTIONS = ["V00MBMP" + suffix for suffix in REGIONS.values()]
XR = {"kl": "V00XRKL", "jsn_m": "V00XRJSM", "jsn_l": "V00XRJSL"}
PROJECTS = ("22", "30", "65")
MRI = "MR Image Assessment_SAS.zip"
ROOT = Path(__file__).resolve().parent.parent
COLUMNS = ["id", "side", "outer", "project", "kl", "positive", "dominant"]


def csv(path, **kwargs):
    return pd.read_csv(path, dtype=str, keep_default_na=False, **kwargs)


def extract(archive, name):
    found = [
        e for e in archive.infolist() if Path(e.filename).name.lower() == name.lower()
    ]
    require(len(found) == 1, "Expected one native release member.")
    return archive.read(found[0])


def source(root, role, archive, table, version, columns):
    manifest = csv(root / "outputs/baseline04/inputs.csv").set_index("role").loc[role]
    with ZipFile(root / "data/raw" / archive) as z:
        raw = extract(z, table + ".sas7bdat")
    require(
        manifest["release"] == version
        and manifest["table"].lower() == table
        and hashlib.sha256(raw).hexdigest() == manifest["sha256"],
        "Release or digest mismatch.",
    )
    # Pandas is independent of the ReadStat ingestion parser.
    frame = pd.read_sas(io.BytesIO(raw), format="sas7bdat", encoding="cp1252")
    version_name = "version" if role == "mri" else "VERSION"
    require(
        frame.shape == (int(manifest["rows"]), int(manifest["columns"]))
        and frame[version_name].eq(version).all()
        and frame.SIDE.isin([1, 2]).all()
        and frame.ID.str.fullmatch("[0-9]{7}").all(),
        "Unexpected SAS dimensions, laterality, ID or version.",
    )
    selected = frame[columns].copy()
    selected["id"] = frame.ID
    selected["side"] = frame.SIDE.map({1: "R", 2: "L"})
    selected["project"] = frame.READPRJ.str.strip()
    selected["record"] = frame.index + 1
    require(
        not selected.duplicated(KEYS + ["project"]).any(), "Within-project duplicate."
    )
    return selected, raw


def frequencies(stats, field):
    start = field + " Frequency Percent\nCumulative\nFrequency\nCumulative\nPercent\n"
    require(stats.count(start) == 1, "Missing frequency section.")
    result = {}
    for line in stats.split(start)[1].splitlines():
        words = line.split()
        require(len(words) >= 5 and words[-4].isdigit(), "Malformed frequency row.")
        code = words[0].rstrip(":")
        require(code not in result, "Duplicate frequency entry.")
        result[code] = int(words[-4])
        require(sum(result.values()) == int(words[-2]), "Cumulative frequency error.")
        if words[-1] == "100.00":
            return result
    raise ValueError("Incomplete frequency section.")


def verify_dictionary(root, raw, mri):
    documents = {}
    with ZipFile(root / "data/raw" / MRI) as z:
        for name in (
            "kMRI_SQ_MOAKS_BICL_Descrip.pdf",
            "kMRI_SQ_MOAKS_BICL00_Contents.pdf",
            "kMRI_SQ_MOAKS_BICL00_Stats.pdf",
        ):
            local = root / "private/mri_docs" / name
            require(extract(z, name) == local.read_bytes(), "Dictionary copy changed.")
            documents[name] = local.with_suffix(".pdf.txt").read_text()
    manual, contents, stats = documents.values()
    section = " ".join(manual.split("1.6.2 BML Scores")[-1].split("1.6.3")[0].split())
    require(
        all(
            text in section
            for text in (
                "including any associated cysts",
                "% of lesion that is BML (vs cyst)",
                "2: 33-66% of subregional volume",
                "3: >66% of subregional volume",
                "3: > 66%",
            )
        ),
        "Unexpected Table 2.",
    )
    require(
        "OAI 0.3: Contents" in contents
        and "OAI 0.3: Freqs" in stats
        and all(
            tag in stats
            for tag in (
                "1: Right",
                "2: Left",
                ".: Missing Form/Incomplete Workbook",
                ".M: Missing",
                ".U: Unable to examine",
            )
        ),
        "Unexpected release codes.",
    )
    mapping = csv(ROOT / "docs/release_mri.csv")
    mapping = mapping[mapping.role.eq("mri")].set_index(
        "internal_field", verify_integrity=True
    )
    require(
        mapping.release.eq("0.3").all()
        and mapping.loc["project", "raw_name"] == "READPRJ",
        "MRI map changed.",
    )
    # ReadStat preserves distinctions between SAS missing tags in the native release.
    tagged, meta = pyreadstat.read_sas7bdat(
        io.BytesIO(raw), user_missing=True, usecols=SIZES + FRACTIONS
    )
    dictionary = " ".join(contents.split())
    for kind, columns in (("size", SIZES), ("fraction", FRACTIONS)):
        for area, field in zip(REGIONS, columns, strict=True):
            anatomy = " ".join(
                (
                    {"T": "tibia", "F": "femur"}[area[1]],
                    {"M": "medial", "L": "lateral"}[area[0]],
                    {"A": "anterior", "C": "central", "P": "posterior"}[area[2]],
                )
            )
            label = meta.column_names_to_labels[field]
            require(
                label.endswith(anatomy)
                and (field + " Num 8 BMLSZ. " + label) in dictionary
                and mapping.loc[kind + "_" + area, "raw_name"] == field,
                "MRI regional label or mapping mismatch.",
            )
            observed = Counter(
                "." if pd.isna(x) else "." + x if isinstance(x, str) else str(int(x))
                for x in tagged[field]
            )
            require(
                observed == frequencies(stats, field),
                "Frequency or missing-tag mismatch.",
            )
            cleaned = tagged[field].mask(tagged[field].isin(["M", "U"])).astype(float)
            require(cleaned.equals(mri[field]), "Independent SAS values differ.")


def choose(mri):
    eligible = mri[mri.project.isin(PROJECTS)].copy()
    require(
        not eligible.duplicated(KEYS + ["project"]).any()
        and eligible[SIZES + FRACTIONS].stack().isin(range(4)).all(),
        "Within-project duplicate or unrecognized regional grade.",
    )
    require(
        eligible.loc[eligible.project.eq("30"), FRACTIONS].isna().all().all(),
        "Check project 30 composition availability.",
    )
    eligible["size_n"] = eligible[SIZES].count(axis=1)
    eligible["fraction_n"] = eligible[FRACTIONS].count(axis=1)
    eligible["priority"] = eligible.project.astype(int)
    ordered = eligible.sort_values(
        ["size_n", "fraction_n", "priority"], ascending=[False, False, True]
    )
    return (
        ordered.drop_duplicates(KEYS)
        .set_index(KEYS, verify_integrity=True)
        .sort_index()
    )


def endpoints(size, fraction):
    size, fraction = np.asarray(size, float), np.asarray(fraction, float)
    require(
        size.ndim == 2
        and size.shape == fraction.shape
        and size.shape[1] == 10
        and np.isin(size, range(4)).all()
        and (np.isnan(fraction) | np.isin(fraction, range(4))).all(),
        "Incomplete size or invalid regional grade.",
    )
    large = size >= 2
    dominant = pd.array((large & (fraction == 3)).any(axis=1), dtype="boolean")
    unknown = (large & np.isnan(fraction)).any(axis=1) & ~dominant.to_numpy(bool)
    dominant[unknown] = pd.NA
    return large.any(axis=1), dominant


def reconstruct(root):
    mri, raw = source(
        root, "mri", MRI, "kmri_sq_moaks_bicl00", "0.3", SIZES + FRACTIONS
    )
    verify_dictionary(root, raw, mri)
    xr, _ = source(
        root,
        "xr",
        "X-Ray Image Assessments_SAS.zip",
        "kxr_sq_bu00",
        "0.9",
        list(XR.values()),
    )
    dev = root / f"private/dev03/s{SEED}"
    require(
        (dev / "folds.csv").read_bytes()
        == (root / "private/dev01/folds.csv").read_bytes(),
        "Original assignment changed.",
    )
    folds = csv(dev / "folds.csv").set_index(KEYS, verify_integrity=True).sort_index()
    source_keys = (
        csv(dev / "frozen.csv", usecols=KEYS + ["outer", "positive", "kl"])
        .set_index(KEYS, verify_integrity=True)
        .sort_index()
    )
    require(
        len(folds) == 2016
        and folds.index.get_level_values("id").nunique() == 1752
        and folds.outer.equals(source_keys.outer)
        and folds.groupby(level="id").outer.nunique().eq(1).all(),
        "Expected the original participant-grouped cohort.",
    )
    fields = {
        kind + "_" + region: field
        for kind, columns in (("size", SIZES), ("fraction", FRACTIONS))
        for region, field in zip(REGIONS, columns, strict=True)
    }
    paired = csv(
        root / "private/baseline04/paired.csv",
        usecols=[
            *KEYS,
            *fields,
            *XR,
            "visit",
            "project",
            "xr_project",
            "mri_record",
            "xr_record",
            "hold_acquisition",
            "native",
            "pa_ok",
            "positive",
            "dominant",
        ],
    )
    paired = (
        paired[paired.hold_acquisition.eq("False")]
        .set_index(KEYS, verify_integrity=True)
        .sort_index()
    )
    require(
        paired.index.equals(folds.index)
        and paired.visit.eq("V00").all()
        and paired.xr_project.eq("15").all()
        and paired[["native", "pa_ok"]].eq("").all().all(),
        "Baseline cohort, visit, grade project or clinical QC status changed.",
    )
    selected = choose(mri).reindex(folds.index)
    grades = (
        xr[xr.project.eq("15")]
        .set_index(KEYS, verify_integrity=True)
        .reindex(folds.index)
    )
    require(
        selected.project.equals(paired.project)
        and selected.record.eq(paired.mri_record.astype(float)).all()
        and grades.record.eq(paired.xr_record.astype(float)).all(),
        "Selected MRI or X-ray record mismatch.",
    )
    for local, field in fields.items():
        expected = paired[local].replace("", np.nan).astype(float)
        require(selected[field].equals(expected), "Regional score mismatch.")
    for local, field in XR.items():
        require(
            grades[field].isin(range(5 if local == "kl" else 4)).all()
            and grades[field].eq(paired[local].astype(float)).all(),
            "Invalid radiographic grade.",
        )
    positive, dominant = endpoints(selected[SIZES], selected[FRACTIONS])
    result = folds[["outer"]].copy()
    result["project"] = selected.project
    result["kl"] = grades[XR["kl"]].astype(int)
    result["positive"] = positive
    result["dominant"] = dominant
    require(
        result.positive.astype(str).equals(paired.positive)
        and paired.positive.equals(source_keys.positive)
        and result.kl.astype(str).equals(source_keys.kl)
        and result.dominant.astype("string")
        .fillna("")
        .astype(str)
        .equals(paired.dominant),
        "Endpoint or grade mismatch.",
    )
    result["composition_n"] = selected.fraction_n
    result["large_regions"] = (selected[SIZES].to_numpy() >= 2).sum(axis=1)
    result["large_known"] = (
        (selected[SIZES].to_numpy() >= 2) & selected[FRACTIONS].notna().to_numpy()
    ).sum(axis=1)
    result["cross_site_only"] = (
        positive
        & selected[FRACTIONS].eq(3).any(axis=1)
        & ~result.dominant.fillna(False)
    )
    result["qualifying_regions"] = (
        (selected[SIZES].to_numpy() >= 2) & selected[FRACTIONS].eq(3).to_numpy()
    ).sum(axis=1)
    return result.reset_index()


def coverage(group, s, stratum="All"):
    known = s.dominant.notna()
    positive = s.dominant.fillna(False)
    ruling = ~s.positive & known
    require(
        not (positive & ~s.positive).any() and (known | s.positive).all(),
        "Incoherent endpoint status.",
    )
    return {
        "project": group,
        "stratum": stratum,
        "people": s.id.nunique(),
        "knees": len(s),
        "ten_fractions": int(s.composition_n.eq(10).sum()),
        "size_positive": int(s.positive.sum()),
        "size_positive_known": int((known & s.positive).sum()),
        "ruled_out_by_size": int(ruling.sum()),
        "dominant_unknown": int((~known).sum()),
        "dominant_known": int(known.sum()),
        "dominant_positive": int(positive.sum()),
        "dominant_negative": int((known & ~positive).sum()),
        "dominant_positive_people": s.id[positive].nunique(),
        "large_regions": int(s.large_regions.sum()),
        "large_regions_graded": int(s.large_known.sum()),
        "qualifying_regions": int(s.qualifying_regions.sum()),
        "cross_site_only": int(s.cross_site_only.sum()),
    }


def describe(data):
    subsets = {
        "All": data,
        "22+65": data[data.project.isin(["22", "65"])],
        **{p: data[data.project.eq(p)] for p in PROJECTS},
    }
    rows = []
    for label, subset in subsets.items():
        rows.append(coverage(label, subset))
        for k in range(5):
            rows.append(coverage(label, subset[subset.kl.eq(k)], f"KL {k}"))
        rows.append(coverage(label, subset[subset.kl.le(2)], "KL 0-2"))
        for split, part in subset.groupby("outer"):
            rows.append(coverage(label, part, f"Outer {split}"))
    summary = pd.DataFrame(rows)
    totals = summary[summary.stratum.eq("All")].set_index("project")
    scored = totals.loc["22+65"]
    unscored = totals.loc["30"]
    overlap = len(set(subsets["22+65"].id) & set(subsets["30"].id))
    lines = [
        "# MRI reference for predominantly noncystic lesions",
        "",
        (
            f"Projects 22 and 65 have ten composition grades on {scored.ten_fractions:,} knees "
            f"from {scored.people:,} participants. Of these, {scored.size_positive} knees reached the size threshold. "
            f"{scored.dominant_positive} knees in {scored.dominant_positive_people} people met the same-region "
            f"composition endpoint ({scored.dominant_positive / scored.knees:.1%} of all knees in these projects). "
            "Use the same population for the paired size-only comparison."
        ),
        "",
        "## Coverage of the original exploratory cohort",
        "",
        "| Project | People | Knees | Size ≥2 | Large regions graded / total | Endpoint positive | Negative | Unknown |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, r in totals.iterrows():
        lines.append(
            f"| {label} | {r.people:,} | {r.knees:,} | {r.size_positive} | "
            f"{r.large_regions_graded} / {r.large_regions} | {r.dominant_positive} | "
            f"{r.dominant_negative} | {r.dominant_unknown} |"
        )
    lines.extend(
        [
            "",
            (
                f"Project 30 lacks composition scores in all ten sites in the native release. "
                f"The size criterion rules out {unscored.ruled_out_by_size} knees. "
                f"The {unscored.dominant_unknown} size-positive knees remain unknown. "
                "Including the size-negative knees alone would add selectively verified negatives. "
                f"Keep project 30 separate. Across projects, people may contribute both knees. "
                f"{overlap} people have one knee in project 30 and another in the scored projects."
            ),
            "",
            "## Definition and missing data",
            "",
            (
                "The primary size endpoint uses any MOAKS grade 2 or 3 among ten tibiofemoral sites. "
                "Size includes associated cysts. The stricter endpoint also requires a noncystic fraction "
                "grade of 3 (over 66% of the lesion) in the same site. The scores are ordinal. This endpoint "
                "can include some cystic content and cannot establish histologic edema."
            ),
            "",
            (
                f"Among {scored.large_regions} large regions in the two scored projects, "
                f"{scored.qualifying_regions} met the composition threshold. "
                f"Using separate knee-wide maxima would add {scored.cross_site_only} false matches. "
                "A known qualifying site establishes positivity. Otherwise any ungraded large lesion leaves "
                "the result unknown. Grade zero is observed and differs from an absent fraction. "
                "SAS incomplete (.), missing (.M) and unable to examine (.U) remain unscored."
            ),
            "",
            "## Verification",
            "",
            (
                "The source manual kMRI_SQ_MOAKS_BICL_Descrip.pdf, section 1.6.2, Table 2 (page 5), "
                "defines the fraction denominator as lesion volume and the size denominator as subregion volume. "
                "Sections 2, 3 and 6 describe projects 22, 30 and 65. Project 30 missingness is an observation "
                "in SAS 0.3. The local copies of the manual, kMRI_SQ_MOAKS_BICL00_Contents.pdf and "
                "kMRI_SQ_MOAKS_BICL00_Stats.pdf matched the source archive byte for byte. The contents, "
                "embedded labels, docs/release_mri.csv and the complete 20 regional frequency distributions "
                "including missing codes agreed with the original MRI SAS data."
            ),
            "",
            (
                "From all compatible reads, select one by completeness of size, completeness of composition "
                "and lowest numeric project in that order. No regions were combined across reads. "
                "The independent pandas SAS reader confirmed 2,016 baseline knee links, the selected project "
                "and source record, every regional score, and both endpoints. Central KL and both JSN grades "
                "matched BU project 15 in SAS 0.9. Both sides remain in the original participant fold. "
                "This check leaves native status, projection and final image eligibility provisional."
            ),
            "",
            "[Coverage by project, KL and original outer fold](coverage.csv)",
            "",
        ]
    )
    return summary, "\n".join(lines)


def run(root):
    d = reconstruct(root)
    summary, report = describe(d)
    files = {
        "private/dev04/reference.csv": d[COLUMNS].to_csv(index=False).encode(),
        "outputs/dev04/reference.md": report.encode(),
        "outputs/dev04/coverage.csv": summary.to_csv(index=False).encode(),
    }
    publish(root, files)
    print("Source replay and regional checks passed for", len(d), "knees.")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    try:
        run(parser.parse_args().root)
    except Exception as exc:  # noqa: BLE001 - avoid exposing private source rows in errors
        raise SystemExit(
            f"Endpoint verification stopped ({type(exc).__name__})."
        ) from None
