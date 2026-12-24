"""Baseline-only runner. Always keep output and working data local."""

import argparse
import os
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

from audit.audit import keys, outcomes, parts, sizes

from . import cohort as c
from . import report as r
from .reader import TABLES, load_release


def analyze(f, private, out):
    missing = sorted(set(TABLES) - set(f))
    if "xr" in f:
        xr = c.xr_reads(f["xr"], out)
        # Audit all XR projects before restricting to the original series.
        all_x, log_x = c.resolve(xr, "xr", {"15": 0, "37": 1, "43": 2})
        x = all_x[all_x.project.eq("15")].rename(columns={"project": "xr_project"})
        x.to_csv(private / "central_xr.csv", index=False)
        only37 = all_x[all_x.project.eq("37")]
        pd.DataFrame(
            [
                {
                    "people": only37.id.nunique(),
                    "knees": len(only37),
                    "complete": len(only37.dropna(subset=c.GRADES)),
                }
            ]
        ).to_csv(out / "xr37_only.csv", index=False)
    else:
        x = pd.DataFrame(
            columns=keys
            + c.GRADES
            + [
                "xr_project",
                "xr_barcode",
                "prosthesis_code",
                "technical_code",
                "xr_record",
                "xr_discordant",
            ]
        )
        log_x = pd.DataFrame(
            columns=["reads", "discrepant_regions", "threshold_conflict"]
        )
    if "mri" not in f:
        log_x.to_csv(private / "duplicates.csv", index=False)
        (out / "feasibility.md").write_text(
            "# Pending MRI labels\n\nNo verified native MRI table. No prevalence estimate. See inputs.csv and docs/download.md.\n"
        )
        return
    raw, reads = c.mri_reads(f["mri"], out)
    selected, log = c.resolve(reads, "mri")
    dup = r.duplicates([log, log_x], private, out)
    d = c.link(selected, x, keys)
    d = c.demographics(d, f)
    d = c.images(d, f, out)
    d["hold_acquisition"] = (
        ~d.pa_linked.eq(True)
        | d.pa_exams.ne(1)
        | ~d.pa_failed.eq(False)
        | d.replacement_flag
        | d.technical_flag
        | ~d.mri_source_failure.eq(False)
        | ~d.days_to_mri_proxy.ge(0)
        | d.xr_replacement.isna()
    )
    d["opposite_xr_only"] = d.xr_record.isna() & d.id.isin(x.id)
    labeled = outcomes(d.dropna(subset=sizes))
    kl = labeled.dropna(subset=["kl"])
    medial = kl.dropna(subset=["jsn_m"])
    paired = medial.dropna(subset=["jsn_l"])
    r.flow(
        [
            ("All baseline BICL reads", raw),
            (
                "Exclude different project 63 size scale",
                raw[raw.rule.ne("different size scale")],
            ),
            ("Documented projects 22, 30 and 65", reads),
            ("One whole read per knee", d),
            ("Ten valid sizes", labeled),
            ("Project 15 linked", labeled.dropna(subset=["xr_record"])),
            ("Central KL available", kl),
            ("Medial JSN available", medial),
            ("Lateral JSN available", paired),
        ]
    ).to_csv(out / "flow.csv", index=False)
    cohorts = {"labeled": labeled, "paired": paired}
    counts = r.stratify(cohorts)
    counts.to_csv(out / "counts.csv", index=False)
    checks = {
        "unmatched_xr": labeled.xr_record.isna(),
        "opposite_xr_only": labeled.opposite_xr_only,
        "paired_pa_unlinked": ~paired.pa_linked.eq(True),
        "paired_pa_failed": paired.pa_failed.eq(True),
        "paired_pa_default": paired.get("pa_rating", pd.Series("", index=paired.index))
        .fillna("")
        .str.startswith("'YD'"),
        "paired_inventory_disagrees": paired.ffknee.notna()
        & paired.pa_available.notna()
        & paired.ffknee.ne(paired.pa_available),
        "repeated_pa": paired.pa_exams.gt(1),
        "repeated_sagittal": paired.mri_exams.gt(1),
        "mri_source_failures": paired.mri_source_failure.eq(True),
        "any_repeated_mri_series": paired.series_rows.gt(paired.mri_series_types),
        "acquisition_hold": paired.hold_acquisition,
        "multiple_mri_dates": paired.mri_date_count.gt(1),
        "unavailable_interval": paired.days_to_mri_proxy.isna(),
        "negative_interval": paired.days_to_mri_proxy.lt(0),
        "technical_flag": paired.technical_flag,
        "conflicting_replacement": paired.replacement_conflict,
        "replacement_signal": paired.replacement_flag,
        "no_native_qc": paired.native.isna(),
        "no_pa_qc": paired.pa_ok.isna(),
    }
    pd.DataFrame(
        [
            {"check": key, "denominator": len(v), "flagged_knees": int(v.sum())}
            for key, v in checks.items()
        ]
    ).to_csv(out / "checks.csv", index=False)
    miss = []
    for name, frame in [("selected", d), *cohorts.items()]:
        for s, g, z in r.groups(frame):
            for key in (
                sizes
                + parts
                + c.GRADES
                + [
                    "age",
                    "bmi",
                    "sex",
                    "site",
                    "womac",
                    "frequent",
                    "replacement",
                    "xr_replacement",
                    "pa_date",
                    "mri_date",
                    "days_to_mri_proxy",
                ]
            ):
                mask = z[key].isna() | z[key].isin(["", "UNKNOWN"])
                miss.append([name, s, g, key, len(z), int(mask.sum()), mask.mean()])
    pd.DataFrame(
        miss,
        columns=[
            "cohort",
            "stratum",
            "group",
            "field",
            "knees",
            "missing",
            "proportion_missing",
        ],
    ).to_csv(out / "missingness.csv", index=False)
    variants = {
        "primary": paired,
        "exclude_discrepant_mri": paired[~paired.mri_discordant],
        "exclude_discrepant_xr_and_mri": paired[
            ~paired.mri_discordant & ~paired.xr_discordant.eq(True)
        ],
        "exclude_project_22_knees": paired[~paired.has_fnih],
        "exclude_project_22_people": paired[~paired.person_fnih],
        "acquisition_candidates": paired[~paired.hold_acquisition],
        "exclude_mri_technical_flags": paired[~paired.technical_flag],
        "linked_no_known_pa_failure": paired[
            paired.pa_linked.eq(True) & ~paired.pa_failed.eq(True)
        ],
        "recorded_interval_0_to_30_days": paired[
            paired.days_to_mri_proxy.between(0, 30)
        ],
    }
    if "xr" in f:
        alt = (
            xr[xr.project.isin(["37", "15"])]
            .sort_values("project", ascending=False)
            .drop_duplicates(keys)
        )
        only37_grades = pd.concat([x[keys + c.GRADES], only37[keys + c.GRADES]])
        variants["xr15_plus_37_only"] = c.link(
            labeled.drop(columns=c.GRADES), only37_grades, keys
        ).dropna(subset=c.GRADES)
        variants["xr37_first"] = c.link(
            labeled.drop(columns=c.GRADES), alt[keys + c.GRADES], keys
        ).dropna(subset=c.GRADES)
        fallback = reads.sort_values(["project", "record"]).copy()
        fallback["n_valid"] = fallback[sizes].notna().sum(axis=1)
        fallback = fallback.sort_values(
            ["n_valid", "project"], ascending=[False, True]
        ).drop_duplicates(keys)
        replaced = paired.drop(columns=sizes + parts)
        variants["tie_by_project_after_sizes_only"] = outcomes(
            c.link(replaced, fallback[keys + sizes + parts], keys)
        )
    # Alternative read choices change provenance. Compare only the rescored outcomes.
    sens = r.stratify(variants).query("stratum in ['overall','kl','subgroup']")
    sens.loc[:, :"dominant_unknown"].to_csv(out / "sensitivity.csv", index=False)
    d.loc[
        d.hold_acquisition,
        keys
        + [
            "technical_flag",
            "replacement_flag",
            "pa_failed",
            "pa_linked",
            "mri_source_failure",
            "series_rows",
            "mri_date_count",
            "days_to_mri_proxy",
        ],
    ].to_csv(private / "review_flags.csv", index=False)
    coverage = pd.read_csv(out / "pa_coverage.csv") if "pa" in f else None
    if coverage is not None:
        coverage["sides_with_full_labels"] = int(labeled.pa_available.eq(1).sum())
        coverage["sides_with_paired_grades"] = int(paired.pa_linked.eq(True).sum())
        coverage.to_csv(out / "pa_coverage.csv", index=False)

    nids, nk = r.private_lists(d, paired, private)
    labeled.to_csv(private / "labeled.csv", index=False)
    paired.to_csv(private / "paired.csv", index=False)
    (out / "feasibility.md").write_text(
        r.markdown(counts, dup, checks, nids, nk, missing, sens, coverage)
    )


def run(root, run_name):
    if not run_name.isidentifier():
        raise ValueError(
            "Supply a unique run name using letters, underscores and digits"
        )
    private = root / "private" / run_name
    out = root / "outputs" / run_name
    if private.exists() or out.exists():
        raise ValueError("Output exists. Choose a new run name")
    private.mkdir(mode=0o700, parents=True)
    out.mkdir(mode=0o700, parents=True)
    frames, warnings = load_release(root / "data/raw", private, out)
    pd.DataFrame(Counter(warnings).items(), columns=["notice", "members"]).to_csv(
        out / "inventory_notes.csv", index=False
    )
    (out / "environment.txt").write_text(
        f"Python {platform.python_version()}\npandas {pd.__version__}\nnumpy {np.__version__}\npyreadstat {pyreadstat.__version__}\nSeed 20261221\n"
    )
    analyze(frames, private, out)
    if {"mri", "xr"} <= frames.keys():
        from .verify import crosscheck

        crosscheck(root / "data/raw", private, out)
    # Publish the current summary with links to the immutable run.
    import re

    summary = (out / "feasibility.md").read_text()
    (out.parent / "feasibility.md").write_text(
        re.sub(r"\]\(([a-z_]+\.csv)\)", rf"]({run_name}/\1)", summary)
    )
    print("Report saved under outputs/" + run_name + "/feasibility.md")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--run", required=True)
    args = cli.parse_args()
    run(args.root, args.run)
