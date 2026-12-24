"""Audit potential extra early cases without modifying the frozen OAI training population."""

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyreadstat

from .cohort import GRADES, parts, resolve, sizes
from .development_folds import publish, require
from .noncystic_verify import MRI, REGIONS, extract

XR = "X-Ray Image Assessments_SAS.zip"
META = "X-Ray MetaAnalysis_ASCII.zip"
# Native archive versions, confirmed from the actual tables and their Contents PDFs.
VISITS = {
    "00": (0, "0.3", "0.9", "0.2.3"),
    "01": (12, "1.3", "1.8", "1.2.2"),
    "03": (24, "3.3", "3.7", "3.2.2"),
    "05": (36, "5.2", "5.7", "5.2.2"),
    "06": (48, "6.2", "6.6", "6.2.2"),
    "08": (72, "8.1", "8.3", "8.2.2"),
    "10": (96, "10.1", "10.3", "10.2.2"),
}
KEY = ["id", "side", "visit"]
REGIONAL = {
    "medial tibia": ("MTA", "MTC", "MTP"),
    "lateral tibia": ("LTA", "LTC", "LTP"),
    "medial femur": ("MFC", "MFP"),
    "lateral femur": ("LFC", "LFP"),
    "tibiofemoral": tuple(REGIONS),
}
SPEC = ("22", "30", "65")
GRADES_MRI = [*sizes, *parts]
RELEASE = "outputs/dev08/"


def pdf(z, name):
    """Read documentation directly from the study ZIP, with no extracts on disk."""
    exe = shutil.which("pdftotext")
    require(exe is not None, "Install Poppler and put pdftotext on PATH.")
    text = subprocess.run(
        [exe, "-layout", "-", "-"],
        input=extract(z, name),
        capture_output=True,
        check=True,
        timeout=25,
    ).stdout.decode()
    return " ".join(text.split()).upper()


def contents(z, name, version, columns):
    doc = pdf(z, name + "_Contents.pdf")
    require(
        ("OAI " + version) in doc
        and name.upper() in doc
        and all(re.search(r"\b" + c.upper() + r"\b", doc) is not None for c in columns),
        "Unexpected fields or release in " + name + " Contents.",
    )
    return doc


def read(z, v, mri, log):
    stem = ("kmri_sq_moaks_bicl" if mri else "kxr_sq_bu") + v
    version = VISITS[v][1 if mri else 2]
    raw = extract(z, stem + ".sas7bdat")
    d, meta = pyreadstat.read_sas7bdat(io.BytesIO(raw), user_missing=True)
    names = {c.upper(): c for c in d}
    labels = {k.upper(): s for k, s in meta.column_names_to_labels.items()}
    d.columns = d.columns.str.upper()
    require(
        d.columns.is_unique
        and d.VERSION.eq(version).all()
        and d.SIDE.isin([1, 2]).all()
        and d.ID.str.fullmatch(r"[0-9]{7}").all()
        and not d.duplicated(["ID", "SIDE", "READPRJ"]).any(),
        "Invalid native identifiers, projects, versions or duplicate reads.",
    )
    prefix = "V" + v
    mapping = {"ID": "id", "SIDE": "side", "READPRJ": "project", "VERSION": "version"}
    if mri:
        for area, suffix in REGIONS.items():
            anatomy = " ".join(
                [
                    {"T": "tibia", "F": "femur"}[area[1]],
                    {"M": "medial", "L": "lateral"}[area[0]],
                    {"A": "anterior", "C": "central", "P": "posterior"}[area[2]],
                ]
            )
            for stemcode, kind, term in [
                ("MBMS", "size", "BML size"),
                ("MBMP", "fraction", "% lesion that is edema"),
            ]:
                c = prefix + stemcode + suffix
                require(
                    labels[c].endswith(anatomy) and term in labels[c],
                    "MOAKS variable definition changed.",
                )
                mapping[c] = kind + "_" + area
    else:
        for stemcode, kind, term in [
            ("XRKL", "kl", "Kellgren and Lawrence"),
            ("XRJSM", "jsn_m", "medial compartment"),
            ("XRJSL", "jsn_l", "lateral compartment"),
            ("BARCDBU", "barcode", "barcode of image analyzed"),
        ]:
            c = prefix + stemcode
            require(
                (kind == "barcode" and v in ("06", "08", "10") and labels[c] is None)
                or term in (labels[c] or ""),
                "BU variable definition changed.",
            )
            mapping[c] = kind
    doc = contents(z, stem, version, mapping)
    stats = pdf(z, stem + "_Stats.pdf")
    require(
        ("OAI " + version) in stats
        and all(c in stats for c in list(mapping)[4:] if mapping[c] != "barcode"),
        "Incompatible frequency release for " + stem,
    )
    if mri:
        require(
            all(labels[c].upper() in doc for c in list(mapping)[4:]),
            "MRI anatomy missing from Contents.",
        )
    log.append(
        {
            "visit": prefix,
            "file": stem + ".sas7bdat",
            "release": version,
            "rows": len(d),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "fields": " ".join(names[c] for c in mapping),
        }
    )
    d = d[list(mapping)].rename(columns=mapping).copy()
    d["record"] = np.arange(len(d)) + 1
    d["side"] = d.side.map({1: "R", 2: "L"})
    d["visit"] = prefix
    d["project"] = d.project.str.strip()
    return d


def pa(z, v, log):
    code = "V" + v
    stem = "XRay" + v
    raw = extract(z, stem + ".txt")
    d = pd.read_csv(io.BytesIO(raw), sep="|", dtype=str, keep_default_na=False)
    version = VISITS[v][3]
    fields = {
        "ID": "id",
        "VERSION": "version",
        **{
            code + c: k
            for c, k in [
                ("EXAMTP", "exam"),
                ("XRSIDE", "side"),
                ("XRBARCD", "barcode"),
                ("XRCOMP", "done"),
                ("XRDATE", "date"),
                ("ACCEPT", "quality"),
            ]
        },
    }
    contents(z, stem, version, fields)
    require(d.VERSION.eq(version).all(), "Wrong PA metadata version.")
    log.append(
        {
            "visit": code,
            "file": stem + ".txt",
            "release": version,
            "rows": len(d),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "fields": " ".join(fields),
        }
    )
    d = d[list(fields)].rename(columns=fields)
    d = d[
        d.exam.eq("Bilateral PA Fixed Flexion Knee")
        & d.side.eq("3: Bilateral")
        & d.done.eq("1: Yes")
    ].copy()
    require(
        d.barcode.str.fullmatch(r"[0-9]{12}").all()
        and d.barcode.is_unique
        and pd.to_datetime(d.date, format="%m/%d/%Y", errors="coerce").notna().all(),
        "Unexpected PA linkage or date.",
    )
    d["visit"] = code
    d["listed"] = True
    d["repeat_pa"] = d.duplicated("id", keep=False)
    d["alert_pa"] = ~d.quality.str.startswith(("'Y':", "'YD':"))
    return d[["id", "barcode", "visit", "listed", "repeat_pa", "alert_pa"]]


def restore_grades(reads):
    """Unchanged ordinal grade only when the immediately preceding project read is known."""
    d = reads.reset_index(drop=True).copy()
    key = ["id", "side", "project"]
    require(not d.duplicated(key + ["visit"]).any(), "Repeated same-project MRI read.")
    vals = d[GRADES_MRI].mask(d[GRADES_MRI].isin(["M", "U"])).astype(float)
    require(
        (vals.isna() | vals.isin([0, 1, 2, 3, -0.5, 0.5])).all().all(),
        "Unexpected MOAKS code.",
    )
    require(
        not vals[d.visit.eq("V00")].isin([-0.5, 0.5]).any().any(),
        "Baseline change code.",
    )
    d[GRADES_MRI] = vals
    d["changes"] = 0
    d["unresolved"] = 0
    prev = None
    for suffix in VISITS:
        block = d[d.visit.eq("V" + suffix)]
        if block.empty:
            prev = None
            continue
        grade = block[GRADES_MRI].copy()
        change = grade.isin([-0.5, 0.5])
        if change.any().any():
            if prev is None:
                grade = grade.mask(change)
            else:
                past = block[key].merge(
                    prev, on=key, how="left", sort=False, validate="one_to_one"
                )
                past.index = block.index
                grade = grade.mask(change, past[GRADES_MRI])
        d.loc[block.index, GRADES_MRI] = grade
        d.loc[block.index, "changes"] = change.sum(axis=1)
        d.loc[block.index, "unresolved"] = (change & grade.isna()).sum(axis=1)
        prev = d.loc[block.index, key + GRADES_MRI]
    return d


def xray(xr, meta, projects=("15",)):
    require(xr.project.isin(["15", "37", "42", "43"]).all(), "Unreviewed BU project.")
    d = xr[xr.project.isin(projects)].copy()
    require(not d.duplicated(KEY).any(), "Nonunique BU series.")
    for c in GRADES:
        val = d[c].mask(d[c].isin(["T", "P", "A"])).astype(float)
        valid = range(5) if c == "kl" else np.arange(16) / 5
        require((val.isna() | val.isin(valid)).all(), "Unrecognized grade.")
        d[c] = val
    # Keep actual JSN values including within-grade codes. They are used only for availability.
    return d.dropna(subset=GRADES).merge(
        meta, on=["id", "visit", "barcode"], how="left", validate="many_to_one"
    )


def load(root):
    log = []
    folder = root / "data/raw"
    with (
        ZipFile(folder / MRI) as m,
        ZipFile(folder / XR) as x,
        ZipFile(folder / META) as p,
    ):
        manual = pdf(m, "kMRI_SQ_MOAKS_BICL_Descrip.pdf")
        require(
            all(
                t in manual
                for t in (
                    "WITHIN-GRADE IMPROVEMENT",
                    "WITHIN-GRADE WORSENING",
                    "SIZE OF BML (INCLUDING ANY",
                    "ASSOCIATED CYSTS",
                    "% OF LESION THAT IS BML",
                    "3: > 66%",
                    "PROJECT 65",
                )
            ),
            "Changed scoring manual.",
        )
        mri = pd.concat([read(m, v, True, log) for v in VISITS], ignore_index=True)
        require(
            set(mri.project)
            == set(SPEC) | {"46", "47", "61", *("63" + s for s in "ABCDEF")},
            "Review new or missing MOAKS project.",
        )
        xr = pd.concat([read(x, v, False, log) for v in VISITS], ignore_index=True)
        meta = pd.concat([pa(p, v, log) for v in VISITS], ignore_index=True)
        poma = []
        for study in ["incoa", "tkr"]:
            data, _ = pyreadstat.read_sas7bdat(
                io.BytesIO(extract(m, "kmri_poma_" + study + "_moaks_bicl.sas7bdat"))
            )
            data.columns = data.columns.str.lower()
            require(
                data.side.isin([1, 2]).all() and data.visit.isin([0, 1, 3, 5, 6]).all(),
                "Unexpected POMA codes.",
            )
            poma.append(
                data[KEY].assign(
                    side=data.side.map({1: "R", 2: "L"}),
                    visit=data.visit.map(lambda code: f"V{int(code):02d}"),
                )
            )
        pooled = mri[mri.project.eq("65")][KEY].sort_values(KEY).reset_index(drop=True)
        other = (
            pd.concat(poma, ignore_index=True)
            .drop_duplicates()
            .sort_values(KEY)
            .reset_index(drop=True)
        )
        require(other.equals(pooled), "POMA coverage differs.")
    return mri, xray(xr, meta), xray(xr, meta, ("37", "42")), pd.DataFrame(log)


def series_days(root, held):
    """Independent date-only check across every completed core series in all timing holds."""
    with ZipFile(root / "data/raw/MRI MetaAnalysis_ASCII.zip") as z:
        raw = extract(z, "MRI00.txt")
    manifest = pd.read_csv(root / "outputs/baseline04/inputs.csv").set_index(
        "role", verify_integrity=True
    )
    require(
        hashlib.sha256(raw).hexdigest() == manifest.at["mrmeta", "sha256"],
        "Different baseline MRI metadata.",
    )
    m = pd.read_csv(io.BytesIO(raw), sep="|", dtype=str, keep_default_na=False)
    require(m.VERSION.eq("0.2.4").all(), "Wrong MRI metadata release.")
    terms = ("SAG IW TSE FS", "COR IW TSE", "SAG 3D DESS WE", "AXIAL MPR", "COR MPR")
    m = m.loc[m.V00MRCOMP.eq("1: Yes") & m.V00MEXAMTP.str[2:].isin(terms)].copy()
    m["side"] = m.V00MRSIDE.map({"1: Right": "R", "2: Left": "L"})
    require(
        m.side.eq(m.V00MEXAMTP.str[0]).all() and m.V00MRBARCD.is_unique,
        "Invalid MRI series linkage.",
    )
    m["date"] = pd.to_datetime(m.V00MRDATE, format="%m/%d/%Y", errors="raise")
    m["sag"] = m.V00MEXAMTP.str[2:].eq("SAG IW TSE FS")
    m["bad"] = m.V00QCRESLT.str.startswith(("'NR'", "'NA'", "'N'"))
    dates = (
        m.rename(columns={"ID": "id"})
        .groupby(["id", "side"], as_index=False)
        .agg(
            dates=("date", "nunique"),
            first=("date", "min"),
            rows=("date", "size"),
            types=("V00MEXAMTP", "nunique"),
            sagittal=("sag", "sum"),
            fail=("bad", "any"),
        )
    )
    review = held.merge(dates, on=["id", "side"], how="left", validate="one_to_one")
    require(
        (review.dates == review.mri_date_count).all()
        and (review.types == review.mri_series_types).all()
        and (review.rows == review.series_rows).all()
        and (review.sagittal == review.mri_exams).all()
        and (review.fail == review.mri_source_failure).all(),
        "Core MRI series counts disagree.",
    )
    review["one_day"] = (
        review.dates.eq(1) & review.types.eq(5) & review.rows.gt(review.types)
    )
    review["ordered"] = review.one_day & review["first"].ge(
        pd.to_datetime(review.pa_date)
    )
    return review


def endpoints(d, sites):
    s = d[["size_" + area for area in sites]].to_numpy(dtype=float)
    p = d[["fraction_" + area for area in sites]].to_numpy(dtype=float)
    require(
        np.isin(s, range(4)).all() and (np.isnan(p) | np.isin(p, range(4))).all(),
        "Invalid endpoint grades.",
    )
    large = s >= 2
    bme = pd.array((large & (p == 3)).any(axis=1), dtype="boolean")
    bme[(large & np.isnan(p)).any(axis=1) & ~bme.to_numpy(bool)] = pd.NA
    return d.assign(bml=large.any(axis=1), proxy=bme)


def summarize(d):
    require(not d.duplicated(KEY).any(), "Repeated knee-visit in summary.")
    result = {
        "knee_visits": len(d),
        "knees": len(d.drop_duplicates(["id", "side"])),
        "people": d.id.nunique(),
        "films": len(d.drop_duplicates(["id", "visit"])),
        "unknown_proxy": int(d.proxy.isna().sum()),
    }
    for col in ("bml", "proxy"):
        positive = d.loc[d[col].eq(True)]
        result[col] = len(positive)
        result[col + "_people"] = positive.id.nunique()
        result[col + "_new_people"] = positive.loc[positive.new, "id"].nunique()
    return result


def holds(root, base):
    all_held = series_days(root, base.loc[base.hold_acquisition].copy())
    broad = all_held[
        all_held.ordered
        & all_held.days_to_mri_proxy.isna()
        & ~(
            all_held.technical_flag
            | all_held.pa_failed
            | all_held.mri_source_failure
            | all_held.replacement_flag
            | all_held.xr_replacement.isna()
            | all_held.pa_exams.ne(1)
            | ~all_held.pa_linked
        )
    ]
    h = all_held[all_held.kl.le(1)]
    missing = h.days_to_mri_proxy.isna()
    general = {
        "PA source quality": h.pa_failed,
        "MRI source quality": h.mri_source_failure,
        "MRI technical flag": h.technical_flag,
        "Reversed interval": h.days_to_mri_proxy.lt(0),
        "Unavailable interval": missing,
    }
    flags = pd.DataFrame(general)
    require(
        flags.sum(axis=1).eq(1).all()
        and h.pa_linked.all()
        and h.pa_exams.eq(1).all()
        and not h.replacement_flag.any()
        and h.xr_replacement.notna().all(),
        "Reassess overlapping holds.",
    )
    masks = {
        "All holds": h.hold_acquisition,
        **general,
        "Single date with repeats": missing & h.one_day,
        "Ordered single date with repeats": missing & h.ordered,
        "Single date with one sagittal IW FS": missing & h.one_day & h.sagittal.eq(1),
        "Single date with repeated sagittal IW FS": missing
        & h.one_day
        & h.sagittal.gt(1),
        "Multiple dates": missing & h.dates.gt(1),
    }
    records = []
    for region, sites in REGIONAL.items():
        records.append(
            {
                "region": region,
                "reason": "All grades single ordered day and no other hold",
                "new_people": broad[broad.new].id.nunique(),
                **summarize(endpoints(broad, sites)),
            }
        )
        scored = endpoints(h, sites)
        for name, mask in masks.items():
            subset = scored[mask]
            records.append(
                {
                    "region": region,
                    "reason": name,
                    "new_people": subset[subset.new].id.nunique(),
                    **summarize(subset),
                }
            )
    return pd.DataFrame(records)


def candidates(root, mri, xr, secondary):
    source = root / "private/baseline04/paired.csv"
    digest = json.loads((root / "outputs/dev01/run.json").read_bytes())["paired_sha256"]
    require(
        digest == hashlib.sha256(source.read_bytes()).hexdigest(),
        "Baseline pairing changed.",
    )
    base = pd.read_csv(source, dtype={"id": str, "project": str})
    participants = set(base.loc[~base.hold_acquisition, "id"])
    require(
        len(participants) == 1752
        and len(base) == 2101
        and not base.duplicated(KEY).any(),
        "Baseline frame changed.",
    )
    base["new"] = ~base.id.isin(participants)
    verified = restore_grades(mri[mri.project.isin(SPEC)])
    chosen, logs = resolve(verified, "mri")
    chosen["new"] = ~chosen.id.isin(participants)
    chosen["unseen"] = ~chosen.id.isin(set(base.id))

    def pair(grades):
        j = chosen.merge(
            grades, on=KEY, how="inner", suffixes=("", "_xr"), validate="one_to_one"
        )
        return j[j.listed.eq(True)].reset_index(drop=True)

    combined = pair(xr)
    confirmed = combined.dropna(subset=sizes)
    cols = [*KEY, "project", *GRADES, *GRADES_MRI]
    left = (
        confirmed.loc[confirmed.visit.eq("V00"), cols]
        .sort_values(KEY)
        .reset_index(drop=True)
    )
    right = base[cols].sort_values(KEY).reset_index(drop=True)
    require(
        left.shape == right.shape
        and (left.eq(right) | (left.isna() & right.isna())).all().all(),
        "Original baseline cohort disagrees.",
    )
    alternate = pair(secondary).dropna(subset=sizes)
    added = alternate.merge(
        confirmed[KEY], on=KEY, how="left", indicator=True, validate="one_to_one"
    )
    added = added[added._merge.eq("left_only")]
    follow = confirmed[confirmed.visit.ne("V00")]
    frames = {
        "Baseline before holds": base,
        "Baseline in development": base[~base.hold_acquisition],
        "Baseline held": base[base.hold_acquisition],
        "Later visits": follow,
        "Later visits in development participants": follow[~follow.new],
        "Later visits outside development": follow[follow.new],
        "Later visits outside entire baseline paired sample": follow[follow.unseen],
        "Project 37 or 42 only": added,
        "Project 37 or 42 follow-up": alternate[alternate.visit.ne("V00")],
        **dict(tuple(follow.groupby("visit"))),
    }
    checks = []
    for region, sites in REGIONAL.items():
        for name, d in frames.items():
            for g, mask in (
                ("KL 0–1", d.kl.le(1)),
                ("KL 2", d.kl.eq(2)),
                ("KL 0–2", d.kl.le(2)),
            ):
                u = endpoints(d[mask], sites)
                checks.append(
                    {
                        "region": region,
                        "band": g,
                        "subset": name,
                        "new_people": u[u.new].id.nunique(),
                        "pa_alerts": int(u.alert_pa.sum())
                        if "alert_pa" in u
                        else int(u.pa_failed.sum()),
                        **summarize(u),
                    }
                )
    flow = []
    for v in VISITS:
        code = "V" + v
        recent = verified[verified.visit.eq(code)]
        dup = logs[logs.visit.eq(code)]
        complete = chosen[chosen.visit.eq(code)].dropna(subset=sizes)
        matched = complete.merge(xr, on=KEY, how="inner", validate="one_to_one")
        part = combined[
            combined.visit.eq(code)
            & combined.kl.le(1)
            & combined[sizes].isna().any(axis=1)
        ]
        flow.append(
            {
                "visit": code,
                "months": VISITS[v][0],
                "all_reads": int(mri.visit.eq(code).sum()),
                "supported_reads": len(recent),
                "repeated_knees": len(dup),
                "discordant_knees": int(dup.discrepant_regions.ne("").sum()),
                "bml_discordant_knees": int(dup.threshold_conflict.sum()),
                "change_fields": int(recent.changes.sum()),
                "unresolved_change_fields": int(recent.unresolved.sum()),
                "complete": len(complete),
                "graded": len(matched),
                "PA_linked": int(matched.listed.eq(True).sum()),
                "early_incomplete": len(part),
                "early_incomplete_outside_development": int(part.new.sum()),
            }
        )
    reference = pd.read_csv(root / "outputs/dev07/early_cases.csv").set_index(
        "group", verify_integrity=True
    )
    paired = endpoints(base[base.kl.le(1)], REGIONAL["medial tibia"])
    full = paired[~paired.hold_acquisition]
    for name, d in (
        ("Paired before holds", paired),
        ("Acquisition hold", paired[paired.hold_acquisition]),
        ("Original development", full),
        ("Both outcomes known", full[full.proxy.notna()]),
        ("Projects 22 and 65", full[full.project.isin(["22", "65"])]),
    ):
        observed = [
            d.id.nunique(),
            len(d),
            d.bml.sum(),
            d.proxy.isna().sum(),
            d.proxy.sum(),
        ]
        require(
            reference.loc[
                name, ["people", "knees", "size", "unknown", "noncystic"]
            ].tolist()
            == observed,
            "Original early case audit differs.",
        )
    return pd.DataFrame(checks), pd.DataFrame(flow), holds(root, base), participants


def pending(mri, xr, participants):
    """Tally raw baseline codes in undocumented projects. Do not use for reference labels."""
    studies = []
    for group, projects in (("46", ["46"]), ("47", ["47"]), ("Union", ["46", "47"])):
        d = mri[mri.visit.eq("V00") & mri.project.isin(projects)]
        joins = d.merge(xr, on=KEY, how="inner", validate="many_to_one")
        new = joins[
            ~joins.id.isin(participants)
            & joins.listed.eq(True)
            & joins.kl.le(1)
            & joins[sizes].isin(range(4)).all(axis=1)
        ]
        for region, sites in REGIONAL.items():
            s = new[["size_" + a for a in sites]].to_numpy()
            f = new[["fraction_" + a for a in sites]].to_numpy()
            code = np.isin(s, [2, 3])
            # A knee can have a reading in both projects. Count a code if present in either.
            studies.append(
                {
                    "region": region,
                    "project": group,
                    "baseline_reads": len(d),
                    "all_baseline_people": d.id.nunique(),
                    "eligible_for_code_check": len(new),
                    "distinct_knees": len(new.drop_duplicates(KEY)),
                    "distinct_people": new.id.nunique(),
                    "size_code_2_or_3_people": new.loc[
                        code.any(axis=1), "id"
                    ].nunique(),
                    "same_site_and_fraction_code_3_people": new.loc[
                        (code & (f == 3)).any(axis=1), "id"
                    ].nunique(),
                    "fraction_code_4_fields": int(
                        d[["fraction_" + a for a in sites]].eq(4).sum().sum()
                    ),
                }
            )
    return pd.DataFrame(studies)


def report(visits, flow, reasons, proposals):
    primary = visits[visits.region.eq("medial tibia")].set_index(
        ["band", "subset"], verify_integrity=True
    )
    early = primary.loc["KL 0–1"]
    hold = reasons[reasons.region.eq("medial tibia")].set_index(
        "reason", verify_integrity=True
    )
    total = early.loc["Later visits"]
    outside = early.loc["Later visits outside development"]
    never = early.loc["Later visits outside entire baseline paired sample"]
    tf = visits[visits.region.eq("tibiofemoral") & visits.band.eq("KL 0–1")].set_index(
        "subset", verify_integrity=True
    )
    require(
        outside.bml
        == tf.loc["Later visits outside development", "bml"]
        == never.people
        == 0
        and early.loc["Project 37 or 42 only", "bml_new_people"] == 0
        and early.loc["Project 37 or 42 follow-up", "bml_new_people"] == 0,
        "Reassess newly available positives.",
    )
    require(
        hold.loc["Ordered single date with repeats", "people"]
        == hold.loc["Single date with repeats", "people"]
        == 20
        and hold.loc["Single date with one sagittal IW FS", "proxy_new_people"] == 1
        and hold.loc["MRI technical flag", "bml_new_people"] == 0
        and hold.loc["MRI technical flag", "bml_people"] == 1,
        "Review changed timing or holds.",
    )
    return (
        "# Additional early-grade cases\n\n"
        f"KL 0–1 knee-visits in later visits: {total.knee_visits:,}. "
        f"Outside development: {outside.knee_visits:,}.\n\n"
        "See access_visits.csv, access_flow.csv, access_holds.csv, "
        "access_projects.csv and access_fields.csv for the audit tables.\n"
    )


def run(root):
    mri, xr, secondary, manifest = load(root)
    data, flow, reasons, participants = candidates(root, mri, xr, secondary)
    projects = pending(mri, xr, participants)
    files = {
        RELEASE + "access_" + name + ".csv": d.to_csv(index=False).encode()
        for name, d in (
            ("fields", manifest),
            ("visits", data),
            ("flow", flow),
            ("holds", reasons),
            ("projects", projects),
        )
    }
    files[RELEASE + "access.md"] = report(data, flow, reasons, projects).encode()
    publish(root, files)
    print(
        "Verified local score coverage, PA linkage, early cases, timing holds and project limitations."
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    run(cli.parse_args().root)
