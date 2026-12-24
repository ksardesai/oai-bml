"""Complete-case BU grade comparisons with grouped and center-code validation."""

import argparse
import hashlib
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .component_training import confirm, labels
from .development_folds import INNER, OUTER, SEED, allocate, publish, require, verify
from .encode_cohort import checked_data
from .reader import FIELDS, parse
from .repeat_folds import SEEDS

EXTRA = {
    kind + region: levels
    for kind, levels in (("xros", 4), ("xrsc", 4), ("xrcy", 2))
    for region in ("tm", "tl", "fm", "fl")
}
TARGETS = ("size", "dominant", "matched")
SCHEMES = (*(f"s{seed}" for seed in SEEDS), "site")
CODES = dict(zip("ABCDE", OUTER, strict=True))
FOLDS = ["id", "side", "outer", *[f"inner{i}" for i in OUTER]]
EXPECTED = {
    "size": (1659, 1418, 475),
    "dominant": (1563, 1347, 294),
    "matched": (1563, 1347, 379),
}
ARCHIVES = {
    "xr": (
        "X-Ray Image Assessments_SAS.zip",
        "X-Ray Image Assessments_SAS/XR Knee Semi-Quant/kxr_sq_bu00.sas7bdat",
        "0.9",
    ),
    "people": ("General_ASCII.zip", "Enrollees.txt", "25"),
}


def release_map():
    frames = [
        pd.read_csv(
            FIELDS.with_name(f"release_{f}.csv"), dtype=str, keep_default_na=False
        )
        for f in ("xray", "clinical")
    ]
    spec = pd.concat(frames, ignore_index=True)
    spec = spec[spec.role.isin(ARCHIVES) & spec.raw_name.ne("")].copy()
    for role, (_, _, version) in ARCHIVES.items():
        sub = spec[spec.role.eq(role)]
        require(
            sub.release.eq(version).all()
            and sub.internal_field.is_unique
            and sub.raw_name.is_unique,
            "Release map conflict.",
        )
    xr = spec[spec.role.eq("xr")].set_index("internal_field")
    require(
        all(
            xr.at[k, "raw_name"] == "V00" + k.upper()
            and xr.at[k, "dictionary_range"] == f"0–{n - 1} integers"
            for k, n in EXTRA.items()
        )
        and spec.loc[spec.internal_field.eq("site"), "raw_name"].tolist()
        == ["V00SITE"],
        "Unexpected central grade or site map.",
    )
    return spec


def source_tables(root):
    """Read the original SAS and enrollment members, preserving .A as A."""
    spec = release_map()
    manifest = pd.read_csv(root / "outputs/baseline04/inputs.csv", dtype=str).set_index(
        "role"
    )
    result = []
    for role, (name, member, release) in ARCHIVES.items():
        file = root / "data/raw" / name
        require(
            file.is_file() and not file.is_symlink() and not file.parent.is_symlink(),
            "Check local input.",
        )
        with ZipFile(file) as archive:
            require(
                archive.namelist().count(member) == 1, "Missing or ambiguous source."
            )
            data = archive.read(member)
        require(
            hashlib.sha256(data).hexdigest() == manifest.at[role, "sha256"]
            and release == manifest.at[role, "release"],
            "Source release changed.",
        )
        src, _ = parse(data, Path(member).suffix, {"encoding": "cp1252"})
        cols = spec[spec.role.eq(role)].set_index("raw_name").internal_field.to_dict()
        frame = src[list(cols)].rename(columns=cols).copy()
        for k in frame.select_dtypes("object"):
            frame[k] = frame[k].map(lambda v: v.strip() if isinstance(v, str) else v)
        require(
            frame.version.eq(release).all()
            and len(frame) == int(manifest.at[role, "rows"]),
            "Changed rows.",
        )
        frame["record"] = np.arange(1, len(frame) + 1)
        result.append(frame)
    return result


def grades(rows):
    """Validate before numeric conversion. No model input encodes availability."""
    raw = rows[list(EXTRA)]
    missing = raw.eq("A")
    require(
        missing.all(axis=1).eq(missing.any(axis=1)).all()
        and rows.loc[missing.any(axis=1), "kl"].le(1).all(),
        "Review missing BU grades or a changed skip pattern.",
    )
    values = raw.mask(missing).apply(pd.to_numeric, errors="raise")
    for field, n in EXTRA.items():
        require(
            (values[field].isin(range(n)) | missing[field]).all(),
            "Invalid extra grade.",
        )
    return values


def attach(base, table, xr, people):
    """Require the same participant, side, read, barcode, KL and both JSN grades."""
    ids = ["id", "side"]
    require(
        base[ids].equals(table[ids])
        and base.site.isin(CODES).all()
        and base.groupby("id").site.nunique().eq(1).all()
        and people.id.is_unique
        and base.site.equals(base.id.map(people.set_index("id").site)),
        "Enrollment site or row order changed.",
    )
    src = (
        xr[xr.project.eq("15")]
        .rename(columns={"record": "xr_record", "project": "xr_project"})
        .copy()
    )
    src["side"] = src.side.map({1: "R", 2: "L"})
    keys = [*ids, "xr_record", "xr_project", "xr_barcode", "kl", "jsn_m", "jsn_l"]
    lhs = base[keys].copy()
    rec = pd.to_numeric(lhs.xr_record, errors="raise")
    require(
        rec.gt(0).all()
        and rec.mod(1).eq(0).all()
        and src.side.notna().all()
        and not src.duplicated(ids).any(),
        "Invalid XR record or side.",
    )
    lhs["xr_record"] = rec.astype(int)
    for key in ("kl", "jsn_m", "jsn_l"):
        src[key] = pd.to_numeric(
            src[key].mask(src[key].isin(["T", "P"])), errors="raise"
        )
    paired = lhs.merge(
        src[keys + list(EXTRA)], on=keys, sort=False, validate="one_to_one"
    )
    require(
        paired[ids].equals(base[ids])
        and paired[list(EXTRA)].astype(str).equals(table[list(EXTRA)].astype(str)),
        "Source and paired grades differ.",
    )
    out = base.copy()
    out[list(EXTRA)] = grades(paired)
    out["project"] = table.project
    out["dominant"] = table.dominant
    return out


def center_folds(data):
    """Hold out one literal enrollment code, allocating only the remaining subjects."""
    folds = data[["id", "side"]].copy()
    folds["outer"] = data.site.map(CODES)
    require(
        set(folds.outer) == set(OUTER)
        and data.groupby("id").site.nunique().eq(1).all(),
        "Incomplete or inconsistent site codes.",
    )
    for i in OUTER:
        train = data.loc[folds.outer.ne(i)]
        folds[f"inner{i}"] = allocate(train, len(INNER), SEED + i).reindex(
            data.index, fill_value=0
        )
    return folds


def masks(base):
    complete = base[list(EXTRA)].notna().all(axis=1).to_numpy(dtype=bool)
    known = complete & base.dominant.notna().to_numpy(dtype=bool)
    return {"size": complete, "dominant": known, "matched": known.copy()}


def datasets(root):
    d = checked_data(root)
    table = labels(root, d)
    confirm(root, d, table)
    base = attach(d, table, *source_tables(root))
    chosen = masks(base)
    manifest = pd.read_csv(root / "outputs/dev03/repeat_partitions.csv").set_index(
        "seed"
    )
    repeats = {}
    for seed in SEEDS:
        scheme = f"s{seed}"
        file = root / f"private/dev03/{scheme}/folds.csv"
        require(
            not file.is_symlink()
            and not file.parent.is_symlink()
            and hashlib.sha256(file.read_bytes()).hexdigest()
            == manifest.at[seed, "sha256"],
            "Changed repeated folds.",
        )
        folds = pd.read_csv(file, dtype={"id": str})
        require(
            list(folds) == FOLDS and folds[["id", "side"]].equals(base[["id", "side"]]),
            "Changed source fold order.",
        )
        if seed == SEED:
            require(folds.equals(base[FOLDS]), "Original split changed.")
        repeats[scheme] = folds
    result = {}
    for target in TARGETS:
        mask = chosen[target]
        frame = base.loc[mask].copy().reset_index(drop=True)
        if target == "dominant":
            frame["positive"] = frame.dominant.astype(bool)
        frame[list(EXTRA)] = frame[list(EXTRA)].astype(int)
        require(
            (len(frame), frame.id.nunique(), int(frame.positive.sum()))
            == EXPECTED[target],
            "Unexpected complete cohort.",
        )
        for scheme in SCHEMES:
            if scheme == "site":
                folds = (
                    result["dominant", "site"][0][FOLDS]
                    if target == "matched"
                    else center_folds(frame)
                )
            else:
                folds = repeats[scheme].loc[mask].reset_index(drop=True)
            verify(frame, folds)
            sub = frame.copy()
            sub[FOLDS] = folds
            result[target, scheme] = (sub, mask.copy())
    for scheme in SCHEMES:
        require(
            result["dominant", scheme][0][FOLDS].equals(
                result["matched", scheme][0][FOLDS]
            ),
            "Matched comparisons differ.",
        )
    return base, result


def prepare(root):
    for area in ("private", "outputs"):
        base = root / area / "dev05"
        for path in (base.parent, base, *(base / target for target in TARGETS)):
            path.mkdir(mode=0o700, exist_ok=True)
            require(
                path.is_dir()
                and not path.is_symlink()
                and path.stat().st_uid == os.getuid()
                and not path.stat().st_mode & 0o077,
                "Expected owner-only local directories.",
            )


def eligibility(base):
    complete = base[list(EXTRA)].notna().all(axis=1)
    groups = {
        "all": base,
        "known": base[base.dominant.notna()],
        "measured": base[base.project.isin(["22", "65"])],
    }
    records = []
    for name, g in groups.items():
        for field in ["all", "site", "kl", "project"]:
            for label, part in (
                [("all", g)] if field == "all" else g.groupby(field, sort=True)
            ):
                selected = part.loc[complete.loc[part.index]]
                counts = {
                    "sample": name,
                    "stratum": field,
                    "group": label,
                    "knees": len(part),
                    "people": part.id.nunique(),
                    "positive": int(part.positive.sum()),
                    "dominant_positive": int(part.dominant.sum()),
                    "dominant_unknown": int(part.dominant.isna().sum()),
                    "unscored": len(part) - len(selected),
                    "included_knees": len(selected),
                    "included_people": selected.id.nunique(),
                    "included_positive": int(selected.positive.sum()),
                    "included_dominant_positive": int(selected.dominant.sum()),
                    "included_dominant_unknown": int(selected.dominant.isna().sum()),
                }
                for prefix, feature in (
                    ("xrcy", "cyst"),
                    ("xros", "osteophyte"),
                    ("xrsc", "sclerosis"),
                ):
                    fields = [k for k in EXTRA if k.startswith(prefix)]
                    counts["included_any_" + feature] = int(
                        selected[fields].gt(0).any(axis=1).sum()
                    )
                records.append(counts)
    return pd.DataFrame(records)


def run(root):
    prepare(root)
    base, assignments = datasets(root)
    files, balances, manifests = {}, [], []
    for (target, scheme), (frame, mask) in assignments.items():
        folds = frame[FOLDS]
        block = verify(frame, folds)
        block.insert(0, "scheme", scheme)
        block.insert(0, "target", target)
        balances.append(block)
        raw = folds.to_csv(index=False).encode()
        files[f"private/dev05/{target}/{scheme}/folds.csv"] = raw
        manifests.append(
            {
                "target": target,
                "scheme": scheme,
                "knees": int(mask.sum()),
                "people": frame.id.nunique(),
                "positive": int(frame.positive.sum()),
                "positive_people": frame.loc[frame.positive, "id"].nunique(),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    aggregate = pd.DataFrame(manifests)
    counts = eligibility(base)
    spec = release_map()
    fields = spec[spec.internal_field.isin([*EXTRA, "site"])].copy()
    require(len(fields) == len(EXTRA) + 1, "Unexpected field map.")
    report = [
        "# Eligibility for expanded radiographic comparisons",
        "",
        (
            "The 2,016 planned knees were checked against baseline BU release 0.9 and Enrollees release 25. "
            "The original files matched the intake digests. Every retained record matched by knee, source row, "
            "project 15, barcode, KL and both JSN grades. All 12 additional grades matched the paired release. "
            "The two MRI targets matched the independent reference table."
        ),
        "",
        "| Analysis | Knees | People | Positive knees | Positive people | Prevalence |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    names = {
        "size": "Primary size endpoint",
        "dominant": "Known predominantly noncystic endpoint",
        "matched": "Size endpoint in the same known subset",
    }
    for row in aggregate[aggregate.scheme.eq(SCHEMES[0])].itertuples():
        report.append(
            f"| {names[row.target]} | {row.knees:,} | {row.people:,} | {row.positive:,} | "
            f"{row.positive_people:,} | {row.positive / row.knees:.1%} |"
        )
    total = counts[(counts["sample"] == "all") & (counts["stratum"] == "all")].iloc[0]
    report.extend(
        [
            "",
            (
                f"All 12 grades are absent by design (.A) in {total.unscored:,} knees, all KL 0–1. "
                "The BU manual describes selective grading when either knee showed definite OA at any observed visit. "
                "Availability may reflect follow-up. Compare models on identical scored knees without coding skipped grades "
                "as zero or using availability as a predictor. These estimates describe a selected subset."
            ),
            "",
            (
                f"The primary endpoint includes cysts. The secondary endpoint requires size ≥2 and a noncystic share "
                f"grade of 3 in the same subregion. Of the scored knees, {total.included_dominant_unknown:,} "
                "with indeterminate composition are outside both matched analyses. Project 30 provides size grades only. "
                "Its remaining matched knees are necessarily negative. See measured counts for projects 22 and 65."
            ),
            "",
            (
                "Three participant-grouped repeats retain their original assignments after restriction. For the additional "
                "internal holdout, outer folds 1–5 correspond to V00SITE codes A–E. These codes do not establish "
                "independent geographic sites. Three grouped inner folds were allocated within each outer training set "
                f"using seed {SEED} plus the fold number. The two matched endpoints share identical folds with inner "
                "allocation balanced on the predominantly noncystic endpoint. The larger cohort uses the size endpoint."
            ),
            "",
            (
                "All inner and outer comparisons contain both classes on both sides. No training and held-out records "
                "share a participant or source film. These eligibility checks do not determine clinical or image quality."
            ),
            "",
            (
                "[Field map](expanded_fields.csv) · [Coverage by grade, code and project](eligibility.csv) · "
                "[Partitions](partitions.csv) · [Fold balance](balance.csv)"
            ),
            "",
        ]
    )
    for name, df in (
        ("eligibility", counts),
        ("expanded_fields", fields),
        ("partitions", aggregate),
        ("balance", pd.concat(balances, ignore_index=True)),
    ):
        files[f"outputs/dev05/{name}.csv"] = df.to_csv(index=False).encode()
    files["outputs/dev05/eligibility.md"] = "\n".join(report).encode()
    publish(root, files)
    print(
        "Verified and published",
        len(assignments),
        "cohort partitions. No model fitting.",
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    try:
        run(cli.parse_args().root)
    except Exception as exc:  # noqa: BLE001 - keep private records out of CLI output
        raise SystemExit(
            f"Expanded cohort checks failed ({type(exc).__name__}). Inspect privately."
        ) from None
