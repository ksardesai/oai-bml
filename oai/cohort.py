"""Release-specific baseline preprocessing. Grades and QC are separate."""

import numpy as np
import pandas as pd

from audit.audit import keys, parts, regions, sizes

GRADES = ["kl", "jsn_m", "jsn_l"]
NUMBERS = ["number_" + r for r in regions]
MISSING = ".: Missing Form/Incomplete Workbook"
BINARY = {"1: Yes": 1, "0: No": 0, MISSING: np.nan, "": np.nan}
SIDES = {"1: Right": "R", "2: Left": "L"}
COMPATIBLE = ["22", "30", "65"]


def code(s, mapping):
    if (~s.isin(mapping.keys()) & s.notna()).any():
        raise ValueError(f"Unknown code in {s.name}")
    return s.map(mapping)


def grades(df, cols, missing):
    """Decode ReadStat user-missing tags, never round or clamp."""
    for k in cols:
        s = df[k]
        v = pd.to_numeric(s, errors="coerce")
        high = 4 if k == "kl" else 3
        bad = ~v.isin(range(high + 1)) & s.notna() & ~s.isin(missing)
        if bad.any():
            raise ValueError("Review nonstandard grades in " + k)
        df[k] = v


def resolve(d, role, priority=None):
    """One intact read per knee. Exact ties with discordant scores require review."""
    mri = role == "mri"
    cols = sizes + parts if mri else GRADES
    x = d.copy()
    x["final"] = x.get("adjudicated", False)
    x["n_valid"] = x[sizes if mri else GRADES].notna().sum(axis=1)
    x["n_fraction"] = x[parts].notna().sum(axis=1) if mri else 0
    x["rank"] = (
        pd.to_numeric(x.project, errors="raise")
        if priority is None
        else x.project.map(priority)
    )
    if x["rank"].isna().any():
        raise ValueError("Project without selection rule")
    order = (
        ["final", "n_valid", "n_fraction", "rank"]
        if mri
        else ["final", "rank", "n_valid", "n_fraction"]
    )
    x = x.sort_values(
        keys + order + ["record"],
        ascending=[True] * 3
        + ([False, False, False, True] if mri else [False, True, False, False])
        + [True],
    )
    dup = x.duplicated(keys, keep=False)
    x["discordant"] = False
    x["threshold_conflict"] = False
    logs = []
    for key, g in x[dup].groupby(keys, sort=True):
        chosen = g.iloc[0]
        tie = g[g[order].eq(chosen[order]).all(axis=1)]
        if len(tie[cols].drop_duplicates()) > 1:
            raise ValueError(f"Unresolved within-project {role} conflict")
        unequal = g[cols].nunique().gt(1)
        fields = unequal.index[unequal].tolist()
        conflict = False
        if mri:
            complete = g.dropna(subset=sizes)
            conflict = complete[sizes].ge(2).any(axis=1).nunique() > 1
        x.loc[g.index, "discordant"] = bool(fields)
        x.loc[g.index, "threshold_conflict"] = conflict
        logs.append(
            [
                role,
                *key,
                len(g),
                "|".join(g.project),
                "|".join(g.record.astype(str)),
                "|".join(fields),
                conflict,
                chosen.record,
                chosen.project,
                "adjudicated"
                if chosen.final
                else ("sizes, fractions, project" if mri else "predefined XR priority"),
            ]
        )
    log = pd.DataFrame(
        logs,
        columns=[
            "role",
            "id",
            "side",
            "visit",
            "reads",
            "projects",
            "read_ids",
            "discrepant_regions",
            "threshold_conflict",
            "retained_read",
            "kept_project",
            "reason",
        ],
    )
    return x.drop_duplicates(keys).drop(columns=order).rename(
        columns={
            "record": role + "_record",
            "discordant": role + "_discordant",
            "threshold_conflict": role + "_threshold_conflict",
        }
    ), log


def knee_keys(d):
    d = d.copy()
    d["side"] = code(d.side, {1: "R", 2: "L"})
    if d.side.isna().any() or d.id.isna().any() or d.id.eq("").any():
        raise ValueError("Missing knee key")
    d["visit"] = "V00"
    return d


def mri_reads(source, out):
    d = knee_keys(source)
    d["rule"] = np.select(
        [
            d.project.isin(COMPATIBLE),
            d.project.isin(["46", "47"]),
            d.project.str.fullmatch("63[A-F]"),
        ],
        ["compatible", "unverified", "different size scale"],
        default="unknown",
    )
    if d.rule.eq("unknown").any():
        raise ValueError("Unreviewed MRI project")
    size = d[sizes].isin(range(4)).all(axis=1)
    invalid_fraction = (~d[parts].isin([0, 1, 2, 3, "U", "M"]) & d[parts].notna()).sum(
        axis=1
    )
    d["technical_flag"] = ~d.technical.fillna("").str.lower().isin(["", "none"])
    d.assign(complete_sizes=size, unverified_fraction_cells=invalid_fraction).groupby(
        ["rule", "project"]
    ).agg(
        reads=("id", "size"),
        people=("id", "nunique"),
        complete_size_reads=("complete_sizes", "sum"),
        technical_flags=("technical_flag", "sum"),
        unverified_fraction_cells=("unverified_fraction_cells", "sum"),
    ).to_csv(out / "mri_projects.csv")
    compatible = d[d.rule.eq("compatible")].copy()
    grades(compatible, sizes + parts, ["U", "M"])
    compatible["mri_source_visit"] = "enrollment (00 table)"
    compatible["has_fnih"] = (
        compatible.project.eq("22")
        .groupby([compatible[k] for k in keys])
        .transform("any")
    )
    compatible["person_fnih"] = compatible.id.isin(
        compatible.loc[compatible.project.eq("22"), "id"]
    )
    return d, compatible


def xr_reads(source, out):
    d = knee_keys(source)
    if not d.project.isin(["15", "37", "43"]).all():
        raise ValueError("Unreviewed X-ray project")
    d["prosthesis_code"] = d[GRADES].eq("P").any(axis=1)
    d["technical_code"] = d[GRADES].eq("T").any(axis=1)
    grades(d, GRADES, ["P", "T"])
    d["xr_source_visit"] = "screening (00 table)"
    d.assign(complete=d[GRADES].notna().all(axis=1)).groupby("project").agg(
        reads=("id", "size"),
        people=("id", "nunique"),
        complete=("complete", "sum"),
        prosthetic=("prosthesis_code", "sum"),
        technical=("technical_code", "sum"),
    ).to_csv(out / "xr_projects.csv")
    return d


def link(d, right, on):
    if (
        right.duplicated(on).any()
        or right[on].isna().any().any()
        or right[on].eq("").any().any()
    ):
        raise ValueError("Duplicate or missing linkage key")
    x = d.merge(right, on=on, how="left", validate="many_to_one", sort=False)
    if len(x) != len(d) or x.duplicated(keys).any():
        raise ValueError("Knee expansion")
    return x


def date_series(s):
    return pd.to_datetime(
        s.replace({"": None, MISSING: None}), format="%m/%d/%Y", errors="raise"
    )


def demographics(d, frames):
    for role in ["people", "clinical", "inventory"]:
        if role not in frames:
            continue
        a = frames[role].drop(columns="record").copy()
        if role == "people":
            a["sex"] = code(a.sex, {"1: Male": "M", "2: Female": "F"})
        if role == "inventory":
            a["ffknee"] = code(a.ffknee, {"Y": 1, "N": 0})
        if role == "clinical":
            for k in ["age", "bmi"]:
                a[k] = pd.to_numeric(a[k].replace({"": None}), errors="raise")
                if (a[k].dropna() <= 0).any():
                    raise ValueError(k)
            for k in ["screening_date", "enrollment_date"]:
                a[k] = date_series(a[k])
        d = link(d, a, ["id"])
    if "clinical" in frames:
        for k in ["frequent", "replacement", "xr_replacement", "womac", "symptoms"]:
            s = d.pop(k + "_R").where(d.side.eq("R"), d.pop(k + "_L"))
            if k == "womac":
                s = pd.to_numeric(s.replace({"": None}), errors="raise")
                if not s.dropna().between(0, 20).all():
                    raise ValueError(k)
            elif k != "symptoms":
                s = code(s, BINARY)
            d[k] = s
    for k in [
        "age",
        "bmi",
        "frequent",
        "replacement",
        "xr_replacement",
        "ffknee",
        "womac",
    ]:
        if k not in d:
            d[k] = np.nan
    for k, default in [("sex", ""), ("site", "UNKNOWN")]:
        if k not in d:
            d[k] = default
        d[k] = (
            d[k].fillna(default).replace({"": "UNKNOWN"})
            if k == "site"
            else d[k].fillna(default)
        )
    d["replacement_flag"] = d[["replacement", "xr_replacement"]].eq(1).any(
        axis=1
    ) | d.prosthesis_code.eq(True)
    d["replacement_conflict"] = (
        d[["replacement", "xr_replacement"]].nunique(axis=1).gt(1)
    )
    d["native"] = np.nan
    d["pa_ok"] = np.nan
    return d


def images(d, frames, out):
    """Record screening availability apart from study QC. MRI date is a proxy."""
    d = d.copy()
    d["pa_barcode"] = d.xr_barcode.fillna("")
    if "pa" in frames:
        pa = frames["pa"].copy()
        pa = pa[pa.pa_exam.eq("Bilateral PA Fixed Flexion Knee")].drop(columns="record")
        if not pa.pa_side.eq("3: Bilateral").all():
            raise ValueError("Nonbilateral PA metadata")
        pa["pa_complete"] = code(pa.pa_complete, BINARY)
        pa["pa_date"] = date_series(pa.pa_date)
        pa["pa_failed"] = pa.pa_rating.str.startswith(("'NR'", "'N'", "'NA'"))
        pa["pa_source_visit"] = "screening (protocol)"
        av = pa.groupby("id", as_index=False).agg(
            pa_exams=("id", "size"), pa_available=("pa_complete", "max")
        )
        d = link(d, av, ["id"])
        done = pa[pa.pa_complete.eq(1) & pa.pa_barcode.ne("")].copy()
        if done.pa_barcode.duplicated().any():
            raise ValueError("Nonunique bilateral film barcode")
        pd.DataFrame(
            [
                {
                    "bilateral_rows": len(pa),
                    "completed_people": done.id.nunique(),
                    "repeat_people": av.pa_exams.gt(1).sum(),
                    "potential_sides": 2 * done.id.nunique(),
                    "sides_with_compatible_read": d.id.isin(done.id).sum(),
                }
            ]
        ).to_csv(out / "pa_coverage.csv", index=False)
        d = link(d, done, ["id", "pa_barcode"])
        d["pa_linked"] = d.pa_complete.eq(1)
        d["barcode_mismatch"] = d.pa_barcode.ne("") & ~d.pa_linked
    else:
        for k in [
            "pa_exams",
            "pa_available",
            "pa_failed",
            "pa_linked",
            "barcode_mismatch",
        ]:
            d[k] = np.nan
        d["pa_date"] = pd.NaT
    if "mrmeta" in frames:
        m = frames["mrmeta"].copy()
        series = [
            "SAG IW TSE FS",
            "COR IW TSE",
            "SAG 3D DESS WE",
            "AXIAL MPR",
            "COR MPR",
        ]
        m = m[m.mri_exam.str.slice(2).isin(series)].copy()
        m["side"] = code(m.side, SIDES)
        if not m.side.eq(m.mri_exam.str[0]).all():
            raise ValueError("MRI metadata side conflict")
        m = m[code(m.mri_complete, BINARY).eq(1)].copy()
        m["mri_date"] = date_series(m.mri_date)
        m["visit"] = "V00"
        if m.mri_barcode.eq("").any() or m.mri_barcode.duplicated().any():
            raise ValueError("Missing or duplicate MRI series barcode")
        m["source_failure"] = m.mri_rating.str.startswith(("'NR'", "'N'", "'NA'"))
        evidence = m.groupby(keys, as_index=False).agg(
            mri_date_count=("mri_date", "nunique"),
            mri_source_failure=("source_failure", "any"),
            mri_series_types=("mri_exam", "nunique"),
            series_rows=("mri_exam", "size"),
        )
        d = link(d, evidence, keys)
        m = m[m.mri_exam.str.endswith("SAG IW TSE FS")].copy()
        n = m.groupby(keys, as_index=False).size().rename(columns={"size": "mri_exams"})
        d = link(d, n, keys)
        single = m[~m.duplicated(keys, keep=False)]
        d = link(d, single[keys + ["mri_date", "mri_barcode", "mri_rating"]], keys)
    else:
        d["mri_date"] = pd.NaT
        for k in [
            "mri_exams",
            "mri_date_count",
            "mri_series_types",
            "series_rows",
            "mri_source_failure",
        ]:
            d[k] = np.nan
    d["days_to_mri_proxy"] = (d.mri_date - d.pa_date).dt.days.where(
        d.mri_date_count.eq(1)
        & d.series_rows.eq(d.mri_series_types)
        & d.mri_series_types.eq(5)
    )
    return d
