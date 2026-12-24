"""Audit grade coverage and preservation of special missing values in the frozen review sample."""

import argparse
import hashlib
import io
import os
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pyreadstat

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
GROUPS = {
    "MOAKS size": {"size_" + k: "V00MBMS" + v for k, v in REGIONS.items()},
    "MOAKS noncystic fraction": {
        "fraction_" + k: "V00MBMP" + v for k, v in REGIONS.items()
    },
    "MOAKS lesion count": {"number_" + k: "V00MBMN" + v for k, v in REGIONS.items()},
    "Central KL and JSN": {"kl": "V00XRKL", "jsn_m": "V00XRJSM", "jsn_l": "V00XRJSL"},
    "Other radiographic grades": {
        name.lower(): "V00" + name
        for name in [
            "XRCYTM",
            "XRCYTL",
            "XRCYFM",
            "XRCYFL",
            "XROSTM",
            "XROSTL",
            "XROSFM",
            "XROSFL",
            "XRSCTM",
            "XRSCTL",
            "XRSCFM",
            "XRSCFL",
            "XRATTM",
            "XRATTL",
            "XRCHM",
            "XRCHL",
        ]
    },
}


def csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def require(ok):
    if not ok:
        raise ValueError("Review sample, source or tag mismatch. Inspect privately.")


def read_sample(root, private, manifest, sample, role, archive, filename, version):
    with ZipFile(root / "data" / "raw" / archive) as z:
        members = [n for n in z.namelist() if Path(n).name == filename]
        require(len(members) == 1)
        payload = z.read(members[0])
    require(hashlib.sha256(payload).hexdigest() == manifest.loc[role, "sha256"])
    full, _ = pyreadstat.read_sas7bdat(io.BytesIO(payload), user_missing=True)
    records = pd.to_numeric(sample[role + "_record"])
    require(
        records.between(1, len(full)).all()
        and records.mod(1).eq(0).all()
        and records.is_unique
    )
    raw = full.iloc[records.astype(int) - 1].reset_index(drop=True)
    raw.columns = raw.columns.str.upper()
    staged = (
        csv(private / (role + "_source.csv"))
        .set_index("record")
        .loc[records.astype(int).astype(str)]
        .reset_index()
    )
    require(raw.VERSION.str.strip().eq(version).all())
    require(raw.ID.str.strip().eq(sample.id).all() and staged.id.eq(sample.id).all())
    require(raw.SIDE.map({1: "R", 2: "L"}).eq(sample.side).all())
    require(raw.SIDE.eq(pd.to_numeric(staged.side)).all())
    require(raw.READPRJ.str.strip().eq(sample.project if role == "mri" else "15").all())
    require(raw.READPRJ.str.strip().eq(staged.project).all())
    return raw, staged


def run(root, name):
    require(name.isidentifier())
    private, output = (root / p / name for p in ["private", "outputs"])
    manifest = csv(output / "inputs.csv").set_index("role")
    sample = csv(private / "review_20.csv")
    require(
        len(sample) == 20
        and sample.visit.eq("V00").all()
        and not sample.duplicated(["id", "side"]).any()
    )
    mri = read_sample(
        root,
        private,
        manifest,
        sample,
        "mri",
        "MR Image Assessment_SAS.zip",
        "kmri_sq_moaks_bicl00.sas7bdat",
        "0.3",
    )
    xr = read_sample(
        root,
        private,
        manifest,
        sample,
        "xr",
        "X-Ray Image Assessments_SAS.zip",
        "kxr_sq_bu00.sas7bdat",
        "0.9",
    )
    rows = []
    n_checked = 0
    for group, mapping in GROUPS.items():
        raw, staged = mri if group.startswith("MOAKS") else xr
        cells = Counter()
        for field, source in mapping.items():
            for v, recorded in zip(raw[source], staged[field], strict=True):
                if pd.isna(v):
                    require(recorded == "")
                    cells["."] += 1
                elif isinstance(v, str):
                    require(v in {"M", "U", "P", "T"} and v == recorded)
                    cells[v] += 1
                else:
                    require(pd.to_numeric(recorded, errors="coerce") == v)
                    cells["valid"] += 1
                n_checked += 1
        rows.append(
            "| "
            + group
            + " | "
            + " | ".join(str(cells[k]) for k in ["valid", ".", "M", "U", "P", "T"])
            + " |"
        )
    grades = mri[0][list(GROUPS["MOAKS size"].values())]
    require(
        (grades.isin(range(4)) | grades.isin(["M", "U"]) | grades.isna()).all().all()
    )
    maximum = (
        grades.where(grades.isin(range(4))).astype(float).max(axis=1, skipna=False)
    )
    kl = xr[0].V00XRKL
    require(kl.isin(range(5)).all())
    side = mri[0].SIDE
    p30 = mri[0].READPRJ.str.strip().eq("30")
    for group in ("MOAKS noncystic fraction", "MOAKS lesion count"):
        missing = mri[0][list(GROUPS[group].values())].isna()
        require(missing[p30].all().all() and not missing[~p30].any().any())
    lines = [
        "# Grade coverage and SAS missing codes in the review sample",
        "",
        f"All {n_checked:,} sampled grade and count cells matched the restricted source extracts, including the original SAS missing codes. The 20 knees were deliberately selected for review. These counts describe coverage of the validation sample only.",
        "",
        "| Feature | Knees |",
        "|---|---:|",
        f"| Right | {side.eq(1).sum()} |",
        f"| Left | {side.eq(2).sum()} |",
        *(f"| Central KL {g} | {kl.eq(g).sum()} |" for g in range(5)),
        *(
            f"| Ten-site maximum MOAKS size {g} | {maximum.eq(g).sum()} |"
            for g in range(4)
        ),
        f"| Incomplete ten-site size assessment | {maximum.isna().sum()} |",
        "",
        "The maximum requires all ten sizes. The radiographic grades include all review knees, including incomplete MRI assessments.",
        "",
        "| Field group | Numeric | Ordinary missing | .M | .U | .P | .T |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "The table counts cells. The MRI codes .M and .U mean missing and unable to examine, respectively. Project 30 accounts for all ordinary missing fraction and count cells. The radiographic codes .P and .T indicate prosthesis and technical problems. Missing grades remain unknown. See the native MOAKS 0.3 Stats pp. 8–22 and BU 0.9 Stats pp. 1–7.",
        "",
        f"Both native files matched their saved hashes. The check matched ID, side, project and source record using pyreadstat {pyreadstat.__version__} with user_missing=True. This supplements the separate pandas comparison in [case validation](case_validation.md). Human review and image QC remain pending.",
        "",
        f"Rerun with `python -m oai.validate_tags --root <root> --run {name}`.",
        "",
    ]
    report = output / "case_grade_coverage.md"
    text = "\n".join(lines)
    if report.exists():
        require(report.read_text() == text)
    else:
        with report.open("x") as f:
            f.write(text)
    print(f"Verified {n_checked} native SAS cells from 20 review knees.")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run(args.root, args.run)
