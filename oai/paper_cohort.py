"""Rebuild the selection cascade and manuscript demographics from the local OAI release."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from . import development_folds as folds
from . import reader, verify
from .development_folds import publish, require
from .run import analyze

PREFIX = "outputs/manuscript01/data/"
KEYS = ["id", "side"]


def replay(root):
    """Repeat all baseline linkage in a temporary private folder, without writing to earlier runs."""
    prior = root / "outputs/baseline04"
    staged = root / "private/baseline04"
    with TemporaryDirectory(dir=root / "private") as tmp:
        private = Path(tmp)
        reports = private / "reports"
        reports.mkdir(mode=0o700)
        frames, _ = reader.load_release(root / "data/raw", private, reports)
        require(
            len(frames) == 7
            and (reports / "inputs.csv").read_bytes()
            == (prior / "inputs.csv").read_bytes(),
            "Expected the seven original release members and hashes.",
        )
        analyze(frames, private, reports)
        verify.crosscheck(root / "data/raw", private, reports)
        for name in ("selected_knees.csv", "labeled.csv", "paired.csv"):
            require(
                (private / name).read_bytes() == (staged / name).read_bytes(),
                "Changed linkage or measurements.",
            )
        for name in ("flow.csv", "checks.csv", "duplicates.csv", "pa_coverage.csv"):
            require(
                (reports / name).read_bytes() == (prior / name).read_bytes(),
                "Changed baseline selection.",
            )
        return pd.read_csv(private / "paired.csv", dtype={"id": str, "project": str})


def select(paired):
    """Report nonoverlapping holds in a stated order and verify the original joint screen."""
    require(
        not paired.duplicated(KEYS).any()
        and paired.visit.eq("V00").all()
        and paired.pa_linked.all()
        and paired.pa_exams.eq(1).all()
        and not paired.replacement_flag.any()
        and paired.xr_replacement.eq(0).all()
        and paired.xr_project.astype(float).eq(15).all()
        and paired[
            [
                "kl",
                "jsn_m",
                "jsn_l",
                "pa_failed",
                "technical_flag",
                "mri_source_failure",
            ]
        ]
        .notna()
        .all()
        .all(),
        "Preacquisition screening rules changed.",
    )
    reasons = {
        "Failed radiograph source quality": paired.pa_failed,
        "Failed MRI source quality": paired.mri_source_failure,
        "MRI technical comment": paired.technical_flag,
        "No unambiguous interval": paired.days_to_mri_proxy.isna(),
        "Negative interval": paired.days_to_mri_proxy.lt(0),
    }
    keep = pd.Series(True, index=paired.index)
    counts = {}
    for name, flag in reasons.items():
        counts[name] = int((keep & flag).sum())
        keep &= ~flag
    require(
        keep.equals(~paired.hold_acquisition), "Recomputed acquisition holds differ."
    )
    d = paired[keep].sort_values(KEYS).reset_index(drop=True)
    days = (pd.to_datetime(d.mri_date) - pd.to_datetime(d.pa_date)).dt.days
    require(
        d.days_to_mri_proxy.eq(days).all()
        and d.series_rows.eq(5).all()
        and d.mri_series_types.eq(5).all()
        and d.mri_date_count.eq(1).all(),
        "Imaging time proxy changed.",
    )
    return d, counts


def align(root, d):
    """Verify both the complete size population and the smaller evaluation population."""
    headers = folds.load(root)
    require(
        d[KEYS].equals(headers[KEYS])
        and d.positive.equals(headers.positive)
        and d.site.equals(headers.site)
        and d.kl.eq(headers.kl).all(),
        "Cohort does not match study screening films.",
    )
    d = d.assign(
        ap=headers["view"].eq("AP"),
        date_conflict=headers["flags"].str.contains(
            "acquisition_date_mismatch", regex=False
        ),
    )
    ref = pd.read_csv(
        root / "private/dev10/reference_whole.csv", dtype={"id": str, "project": str}
    )
    require(
        d[KEYS].equals(ref[KEYS])
        and d.positive.equals(ref["size"])
        and d.project.equals(ref.project)
        and d.dominant.astype("boolean").equals(ref.dominant.astype("boolean"))
        and d.dominant.isna().equals(d.positive & d.project.eq("30")),
        "Mismatched MRI reference or unknown composition.",
    )
    matched = d[d.dominant.notna()].reset_index(drop=True)
    for endpoint, cohort, outcome in [
        ("all_size", d, "positive"),
        ("size", matched, "positive"),
        ("dominant", matched, "dominant"),
    ]:
        src = root / f"private/dev10/whole/site/{endpoint}.csv"
        idx = pd.read_csv(
            src, dtype={"id": str}, usecols=KEYS + ["positive", "site", "kl"]
        )
        require(
            cohort[KEYS].equals(idx[KEYS])
            and cohort.site.equals(idx.site)
            and cohort.kl.eq(idx.kl).all()
            and cohort[outcome].eq(idx.positive).all(),
            "Patient, knee, outcome or radiographic grade differs from frozen evaluation.",
        )
    return d, matched


def flow(root, paired, full, matched, holds):
    table = pd.read_csv(root / "outputs/baseline04/flow.csv")
    stages = [
        ("Baseline BICL MRI reads", 0, "All baseline BICL project reads"),
        ("Compatible MRI projects", 2, "Retain projects 22, 30 and 65"),
        (
            "One selected read per knee",
            3,
            "Resolve repeated reads without mixing projects",
        ),
        ("Complete MRI size grades", 4, "Require all ten tibiofemoral sizes"),
        (
            "Matched radiographic grades",
            8,
            "Require BU project 15 KL and medial and lateral JSN",
        ),
    ]
    rows = []

    def add(stage, n, k, p, reason):
        removed = rows[-1]["knees"] - k if rows else 0
        require(n >= k >= p > 0 and removed >= 0, "Invalid flow.")
        rows.append(
            {
                "stage": stage,
                "records": n,
                "knees": k,
                "people": p,
                "knees_removed": removed,
                "reason": reason,
            }
        )

    for stage, i, reason in stages:
        row = table.iloc[i]
        add(stage, row.rows, row.knees, row.people, reason)
    require(
        (len(paired), paired.id.nunique()) == (rows[-1]["knees"], rows[-1]["people"]),
        "Different source linkage.",
    )
    add(
        "Acquisition cohort",
        len(full),
        len(full),
        full.id.nunique(),
        ", ".join(f"{k} ({v})" for k, v in holds.items()),
    )
    add(
        "All size-graded study knees",
        len(full),
        len(full),
        full.id.nunique(),
        "All planned films retrieved, linked and decoded",
    )
    add(
        "Matched BML and BME proxy",
        len(matched),
        len(matched),
        matched.id.nunique(),
        "Exclude size-positive knees with unknown composition in project 30",
    )
    return pd.DataFrame(rows)


def pct(flags):
    observed = flags.dropna()
    return (
        f"{int(observed.sum()):,} ({100 * observed.mean():.1f})"
        if len(observed)
        else "—"
    )


def mean_sd(x):
    return f"{x.mean():.1f} ({x.std(ddof=1):.1f})" if x.count() > 1 else "—"


def median_iqr(x):
    lo, mid, hi = x.quantile([0.25, 0.5, 0.75])
    return f"{mid:g} [{lo:g}–{hi:g}]"


def describe(d):
    fields = ["age", "sex", "bmi"]
    require(
        len(d) > 0
        and not d.duplicated(KEYS).any()
        and d.groupby("id")[fields].nunique(dropna=False).eq(1).all().all()
        and d.sex.isin(["M", "F"]).all()
        and d.side.isin(["R", "L"]).all()
        and d.frequent.dropna().isin([0, 1]).all()
        and d.kl.isin(range(5)).all()
        and d[["jsn_m", "jsn_l"]].isin(range(4)).all().all()
        and d.womac.between(0, 20).all()
        and d.age.notna().all()
        and d.days_to_mri_proxy.ge(0).all(),
        "Invalid or inconsistent descriptive fields.",
    )
    people = d.drop_duplicates("id")
    return {
        "Participants": f"{len(people):,}",
        "Age, years": mean_sd(people.age),
        "Female sex": pct(people.sex.eq("F")),
        "BMI, kg/m²": mean_sd(people.bmi),
        "Missing BMI": f"{people.bmi.isna().sum():,}",
        "Knees": f"{len(d):,}",
        "Right knee": pct(d.side.eq("R")),
        "Frequent knee symptoms": pct(d.frequent),
        "Missing symptom status": f"{d.frequent.isna().sum():,}",
        "WOMAC pain (0–20)": median_iqr(d.womac),
        **{f"KL grade {grade}": pct(d.kl.eq(grade)) for grade in range(5)},
        "Medial JSN grade ≥1": pct(d.jsn_m.ge(1)),
        "Lateral JSN grade ≥1": pct(d.jsn_l.ge(1)),
        "Radiograph to MRI, days": median_iqr(d.days_to_mri_proxy),
        "Interval ≤30 days": pct(d.days_to_mri_proxy.le(30)),
    }


def summarize(d):
    require(
        d.positive.isin([True, False]).all() and d.positive.nunique() == 2,
        "Missing outcome or stratum.",
    )
    return (
        pd.DataFrame(
            {
                "overall": describe(d),
                "negative": describe(d[~d.positive]),
                "positive": describe(d[d.positive]),
            }
        )
        .rename_axis("characteristic")
        .reset_index()
    )


def verify_qc(root, d):
    headers = pd.read_csv(
        root / "private/cohort01/header_qc.csv",
        keep_default_na=False,
        dtype={"id": str},
    )
    cols = ["decoded", "dynamic_range", "study_date_match", "exact_match"]
    require(
        len(headers) == d.id.nunique()
        and headers.id.is_unique
        and headers[cols].eq(1).all().all()
        and headers["view"].value_counts().to_dict() == {"PA": 1123, "": 569, "AP": 60},
        "Image counts or header quality differ.",
    )
    require(
        len(pd.read_csv(root / "private/cohort01/audit_queue.csv")) == 986,
        "Recheck film sampling plan.",
    )
    evidence = {
        "baseline04/case_validation.md": "20 of 20 matched",
        "pilot02/clinical_review.md": "all 10 preselected films",
        "cohort01/review_progress.md": "40 of 40 films",
        "cohort01/projection_check.md": "Actual projection remains unknown",
        "dev02/crop_signoff.md": "All 635 automatic crop warnings were covered",
        "dev06/extra_signoff.md": "60 of 591",
        "dev08/medial_signoff.md": "287 reviewed medial tibial crops",
        "dev09/regional_signoff.md": "1,201 queued regional views",
    }
    for name, excerpt in evidence.items():
        require(
            excerpt in (root / "outputs" / name).read_text(),
            "Source review documentation differs.",
        )


def notes(full, d):
    return (
        "# Analysis cohort\n\n"
        f"Eligible knees: {len(full):,}. Matched knees: {len(d):,} "
        f"from {d.id.nunique():,} participants.\n\n"
        "See cohort.csv for characteristics and flow.csv for sequential exclusions.\n"
    )


def run(root):
    paired = replay(root)
    full, holds = select(paired)
    full, d = align(root, full)
    verify_qc(root, full)
    require(
        (
            len(full),
            len(d),
            d.id.nunique(),
            int(d.positive.sum()),
            int(d.dominant.sum()),
        )
        == (2016, 1917, 1678, 387, 296),
        "Unexpected analysis population.",
    )
    files = {
        PREFIX + "cohort.csv": summarize(d).to_csv(index=False).encode(),
        PREFIX + "flow.csv": flow(root, paired, full, d, holds)
        .to_csv(index=False)
        .encode(),
        PREFIX + "cohort_notes.md": notes(full, d).encode(),
    }
    publish(root, files)
    print("Verified source linkage and cohort tables for 1,917 matched knees.")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)
