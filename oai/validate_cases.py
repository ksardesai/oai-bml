"""Recheck a frozen review set directly against the seven source tables.

Run with python -m oai.validate_cases --root <authorized-data-root> --run <name>.
No staging code or generated field maps are used. On rerun preserve human notes.
"""

import argparse
import csv
import hashlib
import io
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

# Reviewed baseline members and anatomy in the original SAS dictionaries.
SOURCES = {
    "mri": ("MR Image Assessment_SAS.zip", "kmri_sq_moaks_bicl00.sas7bdat", "0.3"),
    "xr": ("X-Ray Image Assessments_SAS.zip", "kxr_sq_bu00.sas7bdat", "0.9"),
    "clinical": ("AllClinical_ASCII.zip", "AllClinical00.txt", "0.2.3"),
    "people": ("General_ASCII.zip", "Enrollees.txt", "25"),
    "inventory": ("General_ASCII.zip", "MeasInventory.csv", "11"),
    "pa": ("X-Ray MetaAnalysis_ASCII.zip", "XRay00.txt", "0.2.3"),
    "mrmeta": ("MRI MetaAnalysis_ASCII.zip", "MRI00.txt", "0.2.4"),
}
REGIONS = {
    "MTA": "TMA",
    "MTC": "TMC",
    "MTP": "TMP",
    "LTA": "TLA",
    "LTC": "TLC",
    "LTP": "TLP",
    "MFC": "FMC",
    "MFP": "FMP",
    "LFC": "FLC",
    "LFP": "FLP",
}
SERIES = {"SAG IW TSE FS", "COR IW TSE", "SAG 3D DESS WE", "AXIAL MPR", "COR MPR"}
MISSING = ".: Missing Form/Incomplete Workbook"
BINARY = {"1: Yes": 1, "0: No": 0, MISSING: None, "": None}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def key(r):
    return r["id"], r["side"], r["visit"]


def read_private(path, targets=None):
    items = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            k = key(r)
            if targets is None or k in targets:
                require(k not in items, "Duplicate key in " + path.name)
                items[k] = r
    return items


def fetch(root, manifest, people):
    """Read native SAS with pandas instead of the pipeline's ReadStat parser."""
    sources = {}
    for role, (archive, name, ver) in SOURCES.items():
        with ZipFile(root / "data/raw" / archive) as z:
            matches = [e for e in z.infolist() if Path(e.filename).name == name]
            require(len(matches) == 1, "Missing or repeated source " + role)
            payload = z.read(matches[0])
        info = manifest[role]
        require(
            hashlib.sha256(payload).hexdigest() == info["sha256"],
            "Source changed since run for " + role,
        )
        if name.endswith(".sas7bdat"):
            frame = pd.read_sas(
                io.BytesIO(payload), format="sas7bdat", encoding="cp1252"
            )
        else:
            frame = pd.read_csv(
                io.BytesIO(payload),
                encoding="cp1252",
                dtype=str,
                keep_default_na=False,
                sep="," if name.endswith(".csv") else "|",
            )
        require(
            frame.shape == (int(info["rows"]), int(info["columns"])),
            "Source dimensions changed for " + role,
        )
        frame.columns = frame.columns.str.upper()
        require(
            info["release"] == ver and frame.VERSION.str.strip().eq(ver).all(),
            "Unexpected source version for " + role,
        )
        by_person = defaultdict(list)
        sample = frame[frame.ID.str.strip().isin(people)]
        for index, row in sample.iterrows():
            data = {
                k: (None if pd.isna(v) else v.strip() if isinstance(v, str) else v)
                for k, v in row.items()
            }
            data["record"] = index + 1
            by_person[data["ID"]].append(data)
        sources[role] = by_person
    return sources


def one(rows):
    require(len(rows) == 1, "Expected one source record")
    return rows[0]


def date(value):
    if value and value != MISSING:
        return datetime.strptime(value, "%m/%d/%Y").date()
    return None


def case(sources, k):
    person, side, visit = k
    require(side in ("R", "L") and visit == "V00", "Unexpected side or visit")
    code = 1 if side == "R" else 2
    group = {role: table[person] for role, table in sources.items()}
    comp = [r for r in group["mri"] if r["READPRJ"] in {"22", "30", "65"}]
    reads = [r for r in comp if r["SIDE"] == code]
    require(
        bool(reads) and len({r["READPRJ"] for r in reads}) == len(reads),
        "Missing MRI or within-project repeat requires review",
    )

    def scores(r, kind):
        return [r["V00MBM" + kind + suffix] for suffix in REGIONS.values()]

    def rank(r):
        return (
            sum(n in range(4) for n in scores(r, "S")),
            sum(n in range(4) for n in scores(r, "P")),
            -int(r["READPRJ"]),
        )

    m = max(reads, key=rank)
    sizes, parts = scores(m, "S"), scores(m, "P")
    require(
        all(v is None or v in range(4) for v in sizes + parts), "Unexpected MRI grade"
    )
    complete = None not in sizes
    has22 = lambda records: any(r["READPRJ"] == "22" for r in records)
    conflicts = {max(scores(r, "S")) >= 2 for r in reads if rank(r)[0] == 10}
    discrepant = any(
        len(set(col) - {None}) > 1
        for col in zip(*(scores(r, "S") + scores(r, "P") for r in reads))
    )
    expected = {
        "id": person,
        "side": side,
        "visit": visit,
        "project": m["READPRJ"],
        "mri_record": m["record"],
        "technical_flag": (m["V00MTCMNTS"] or "").lower() not in ("", "none"),
        "mri_discordant": discrepant,
        "mri_threshold_conflict": len(conflicts) > 1,
        "has_fnih": has22(reads),
        "person_fnih": has22(comp),
        "mri_source_visit": "enrollment (00 table)",
        "native": None,
        "pa_ok": None,
    }
    for prefix, kind in [("size", "S"), ("fraction", "P"), ("number", "N")]:
        for region, value in zip(REGIONS, scores(m, kind)):
            expected[prefix + "_" + region] = value

    bu = [r for r in group["xr"] if r["SIDE"] == code]
    choices = [r for r in bu if r["READPRJ"] == "15"]
    x = one(choices) if choices else {}
    grades = [x.get(f) for f in ("V00XRKL", "V00XRJSM", "V00XRJSL")]
    kl, medial, lateral = grades
    require(
        all(v is None or v in range(limit) for v, limit in zip(grades, (5, 4, 4))),
        "Unexpected radiographic grade",
    )
    barcode = x.get("V00BARCDBU")
    expected.update(
        xr_record=x.get("record"),
        xr_project=x.get("READPRJ"),
        xr_barcode=barcode,
        kl=kl,
        jsn_m=medial,
        jsn_l=lateral,
        xr_source_visit="screening (00 table)" if x else None,
    )
    if x:
        expected["xr_discordant"] = any(
            len({r[f] for r in bu} - {None}) > 1
            for f in ("V00XRKL", "V00XRJSM", "V00XRJSL")
        )
    for f in (
        "CYTM",
        "CYTL",
        "CYFM",
        "CYFL",
        "OSTM",
        "OSTL",
        "OSFM",
        "OSFL",
        "SCTM",
        "SCTL",
        "SCFM",
        "SCFL",
    ):
        value = x.get("V00XR" + f)
        if value is not None:  # SAS special-missing reasons are unavailable in pandas.
            expected["xr" + f.lower()] = value

    p, c, inv = (one(group[r]) for r in ("people", "clinical", "inventory"))
    expected.update(
        site=p["V00SITE"],
        sex={"1: Male": "M", "2: Female": "F"}[p["P02SEX"]],
        cohort=p["V00COHORT"],
        age=int(c["V00AGE"]),
        bmi=float(c["P01BMI"]) if c["P01BMI"] else None,
        screening_date=date(c["P01SVDATE"]),
        enrollment_date=date(c["V00EVDATE"]),
        ffknee={"Y": 1, "N": 0}[inv["XRAY_BL"]],
    )
    frequent, hist, xrhist, womac, sx = (
        ("P01KPR12CV", "P01KRSR", "P01SVXRRKR", "V00WOMKPR", "P01RKSX")
        if side == "R"
        else ("P01KPL12CV", "P01KRSL", "P01SVXRLKR", "V00WOMKPL", "P01LKSX")
    )
    signals = {BINARY[c[hist]], BINARY[c[xrhist]]} - {None}
    expected.update(
        frequent=BINARY[c[frequent]],
        replacement=BINARY[c[hist]],
        xr_replacement=BINARY[c[xrhist]],
        symptoms=c[sx],
        womac=float(c[womac]) if c[womac] else None,
        replacement_conflict=len(signals) > 1,
    )
    if None not in grades:
        expected.update(
            prosthesis_code=False, technical_code=False, replacement_flag=1 in signals
        )

    films = [
        r for r in group["pa"] if r["V00EXAMTP"] == "Bilateral PA Fixed Flexion Knee"
    ]
    require(all(r["V00XRSIDE"] == "3: Bilateral" for r in films), "PA side mismatch")
    linked = [
        r
        for r in films
        if barcode and r["V00XRBARCD"] == barcode and BINARY[r["V00XRCOMP"]] == 1
    ]
    pa = one(linked) if linked else {}
    filmdate = date(pa.get("V00XRDATE"))
    expected.update(
        pa_exams=len(films) or None,
        pa_barcode=barcode,
        pa_linked=bool(pa),
        pa_available=max((BINARY[r["V00XRCOMP"]] for r in films), default=None),
        barcode_mismatch=bool(barcode and not pa),
        pa_date=filmdate,
        pa_side=pa.get("V00XRSIDE"),
        pa_rating=pa.get("V00ACCEPT"),
        pa_exam=pa.get("V00EXAMTP"),
        pa_complete=1 if pa else None,
    )

    def failed(value):
        return value.split(":")[0].strip("' ") in {"N", "NR", "NA"}

    expected["pa_failed"] = failed(pa["V00ACCEPT"]) if pa else None
    scan = []
    for r in group["mrmeta"]:
        laterality, _, name = r["V00MEXAMTP"].partition(" ")
        if name in SERIES and laterality == side:
            require(
                r["V00MRSIDE"] == ("1: Right" if code == 1 else "2: Left"),
                "MRI side mismatch",
            )
            if BINARY[r["V00MRCOMP"]] == 1:
                scan.append(r)
    dates = {date(r["V00MRDATE"]) for r in scan} - {None}
    kinds = {r["V00MEXAMTP"] for r in scan}
    sagittal = [r for r in scan if r["V00MEXAMTP"] == side + " SAG IW TSE FS"]
    sag = sagittal[0] if len(sagittal) == 1 else {}
    mrdate = date(sag.get("V00MRDATE"))
    days = (
        (mrdate - filmdate).days
        if len(dates) == 1 and len(kinds) == len(scan) == 5 and mrdate and filmdate
        else None
    )
    expected.update(
        mri_exams=len(sagittal) or None,
        mri_date=mrdate,
        mri_barcode=sag.get("V00MRBARCD"),
        mri_rating=sag.get("V00QCRESLT"),
        mri_date_count=len(dates) if scan else None,
        mri_series_types=len(kinds) or None,
        series_rows=len(scan) or None,
        days_to_mri_proxy=days,
        mri_source_failure=any(failed(r["V00QCRESLT"]) for r in scan) if scan else None,
    )
    paired = complete and None not in grades
    if paired:
        expected["hold_acquisition"] = (
            not pa
            or len(films) != 1
            or expected["pa_failed"]
            or expected["replacement_flag"]
            or expected["technical_flag"]
            or not scan
            or expected["mri_source_failure"]
            or days is None
            or days < 0
            or BINARY[c[xrhist]] is None
        )
    large = [fraction for size, fraction in zip(sizes, parts) if size in (2, 3)]
    outcomes = {}
    if complete:
        outcomes = {
            "grade": max(sizes),
            "positive": bool(large),
            "any_bml_size": any(sizes),
            "tibial": max(sizes[:6]) >= 2,
            "medial_tibial": max(sizes[:3]) >= 2,
            "early": kl <= 2 if kl is not None else None,
            "dominant": True if 3 in large else None if None in large else False,
            "missing_covariate": any(
                expected[f] is None for f in ("age", "sex", "bmi")
            ),
        }
    return expected, outcomes, paired, large


def equal(text, expected):
    if expected is None:
        return text == ""
    if isinstance(expected, bool):
        return text == str(expected)
    if isinstance(expected, (float, int)):
        try:
            return float(text) == expected
        except (TypeError, ValueError):
            return False
    return text == str(expected)


def validate(root, run):
    require(run.isidentifier(), "Invalid run name")
    private, outputs = (root / p / run for p in ("private", "outputs"))
    review = read_private(private / "review_20.csv")
    require(len(review) == 20, "Expected exactly 20 distinct review knees")
    with (outputs / "inputs.csv").open() as f:
        manifest = {r["role"]: r for r in csv.DictReader(f)}
    sources = fetch(root, manifest, {k[0] for k in review})
    saved = {
        n: read_private(private / (n + ".csv"), review)
        for n in [
            "selected_knees",
            "labeled",
            "paired",
            "knee_linkage",
            "all_pair_links",
        ]
    }
    checklist, coverage = [], Counter()
    for k in review:
        values, outcomes, paired, large = case(sources, k)
        candidate = paired and not values["hold_acquisition"]
        issues = []

        def check(label, row, fields, expected=values | outcomes, errors=issues):
            for f in fields:
                if f not in row or not equal(row[f], expected[f]):
                    errors.append(label + "." + f)

        check(
            "review",
            review[k],
            ("id", "side", "visit", "project", "mri_record", "xr_record"),
        )
        for table, eligible in [
            ("selected_knees", True),
            ("labeled", bool(outcomes)),
            ("paired", paired),
            ("all_pair_links", paired),
            ("knee_linkage", candidate),
        ]:
            if (k in saved[table]) != eligible:
                issues.append(table + ".membership")
            elif eligible:
                if table == "selected_knees":
                    fields = values
                elif table in ("labeled", "paired"):
                    fields = values | outcomes
                else:
                    fields = saved[table][k].keys()
                check(table, saved[table][k], fields)
        coverage.update(
            {
                "Full size grades": bool(outcomes),
                "Incomplete sizes": not bool(outcomes),
                "Paired grades": paired,
                "Unknown composition at size ≥2": None in large,
                "Zero fraction at size ≥2": 0 in large,
                "Discrepant MRI reads": values["mri_discordant"],
                "MRI technical flag": values["technical_flag"],
                "Timing proxy available": values["days_to_mri_proxy"] is not None,
            }
        )
        checklist.append(
            {
                "id": k[0],
                "side": k[1],
                "visit": k[2],
                "project": values["project"],
                "mri_record": values["mri_record"],
                "xr_record": values["xr_record"],
                "labeled": bool(outcomes),
                "paired": paired,
                "acquisition_candidate": candidate,
                "automated": "CHECK" if issues else "MATCH",
                "mismatches": "|".join(issues),
                "reviewer_1": "",
                "reviewer_1_date": "",
                "reviewer_1_result": "",
                "reviewer_2": "",
                "reviewer_2_date": "",
                "reviewer_2_result": "",
                "resolution": "",
            }
        )
    path = private / "case_validation.csv"
    summary = outputs / "case_validation.md"
    if path.exists():
        with path.open(newline="") as f:
            old = list(csv.DictReader(f))
        require(
            len(old) == len(checklist)
            and all(
                all(
                    str(row[field] if row[field] is not None else "")
                    == previous.get(field)
                    for field in row
                    if not field.startswith("reviewer_") and field != "resolution"
                )
                for row, previous in zip(checklist, old)
            ),
            "Existing checklist differs. Use a new run",
        )
    else:
        with path.open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=checklist[0])
            w.writeheader()
            w.writerows(checklist)
    n = sum(r["automated"] == "MATCH" for r in checklist)
    text = [
        "# Independent source check of 20 selected knees",
        "",
        (
            f"**{n} of 20 matched** the independently reconstructed fields and cohort memberships. "
            "The review set deliberately samples challenging cases. It cannot estimate the error rate in the full cohort."
        ),
        "",
        "The check verified seven input hashes, versions and table dimensions. It reread the original native SAS tables with pandas and the clinical, enrollment, inventory and imaging metadata text files without importing the ingestion code or its field map.",
        "",
        "It reselected whole MRI reads by size completeness, fraction completeness and project priority. It checked regional sizes, fractions and counts, BU project 15 KL and both JSNs, clinical side, site, screening PA linkage, core MRI series and timing proxies. It recomputed primary and secondary labels for complete knees, cohort membership and acquisition linkage. Native and study PA QC fields had to remain blank.",
        "",
        "| Review feature | Knees |",
        "|---|---:|",
        *(f"| {label} | {count} |" for label, count in coverage.items()),
        "",
        "The alternate SAS reader collapses special missing reasons. This check verifies missingness of grades, not the reason for each missing value. A series date remains a proxy because the MOAKS read lacks a series barcode.",
        "",
        "**Two independent human reviews remain pending.** Each reviewer should check source records, laterality, regional mapping, missing codes, cyst composition, discrepant reads and linkage. Record decisions in the private checklist and resolve discrepancies before sign-off. No image review was performed.",
        "",
        "Repeat with the same authorized data root and run name using `python -m oai.validate_cases --root <root> --run "
        + run
        + "`. Existing reviewer entries are retained.",
        "",
    ]
    content = "\n".join(text)
    if summary.exists():
        require(
            summary.read_text() == content,
            "Existing validation report differs. Use a new run",
        )
    else:
        with summary.open("x") as f:
            f.write(content)
    print(f"Automated source checks matched {n}/20 cases.")
    require(n == 20, "See the private comparison checklist for discrepancies")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    validate(args.root, args.run)
