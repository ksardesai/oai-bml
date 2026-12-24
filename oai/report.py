"""Local aggregate reports. No participant identifiers are written to outputs."""

import pandas as pd

from audit.audit import keys, parts, sizes


def groups(d):
    yield "overall", "all", d
    for kl in range(5):
        yield "kl", str(kl), d[d.kl.eq(kl)]
    yield "kl", "missing", d[d.kl.isna()]
    yield "subgroup", "KL 0-2", d[d.kl.between(0, 2)]
    yield (
        "subgroup",
        "KL 0-2 frequent symptoms",
        d[d.kl.between(0, 2) & d.frequent.eq(1)],
    )
    for c in ["site", "project"]:
        for level, g in d.groupby(c, sort=True):
            yield c, str(level), g


def measures(d):
    positives = d[d.positive]
    return {
        "knees": len(d),
        "people": d.id.nunique(),
        "positives": len(positives),
        "positive_people": positives.id.nunique(),
        "prevalence": d.positive.mean(),
        "any_size": d.any_bml_size.sum(),
        "tibial_ge2": d.tibial.sum(),
        "medial_tibial_ge2": d.medial_tibial.sum(),
        "dominant_ge2": d.dominant.sum(),
        "dominant_unknown": d.dominant.isna().sum(),
        "large_lesion_missing_fraction": (
            (d[sizes].to_numpy() >= 2) & d[parts].isna().to_numpy()
        )
        .any(axis=1)
        .sum(),
        "missing_covariates": d.missing_covariate.sum(),
        "missing_kl": d.kl.isna().sum(),
        "missing_jsn_m": d.jsn_m.isna().sum(),
        "missing_jsn_l": d.jsn_l.isna().sum(),
        "missing_frequent": d.frequent.isna().sum(),
        "missing_womac": d.womac.isna().sum(),
        "missing_replacement_history": d.replacement.isna().sum(),
        "unknown_site": d.site.eq("UNKNOWN").sum(),
        "missing_age": d.age.isna().sum(),
        "missing_sex": d.sex.eq("").sum(),
        "missing_bmi": d.bmi.isna().sum(),
        "technical_flags": d.technical_flag.sum(),
        "replacement_flags": d.replacement_flag.sum(),
        "missing_pa_date": d.pa_date.isna().sum(),
        "missing_mri_date": d.mri_date.isna().sum(),
        "repeat_mri": d.mri_exams.gt(1).sum(),
        "missing_interval": d.days_to_mri_proxy.isna().sum(),
        "reversed_interval": d.days_to_mri_proxy.lt(0).sum(),
        "pa_linked": d.pa_linked.eq(True).sum(),
        "pa_failed": d.pa_failed.eq(True).sum(),
        "pa_unmatched": d.barcode_mismatch.eq(True).sum(),
        "discordant_reads": d.mri_discordant.sum(),
    }


def stratify(cohorts):
    return pd.DataFrame(
        [
            dict(cohort=name, stratum=s, group=g, **measures(x))
            for name, d in cohorts.items()
            for s, g, x in groups(d)
        ]
    )


def flow(rows):
    report = []
    prev = None
    for label, d in rows:
        n = (len(d), len(d.drop_duplicates(keys)), d.id.nunique())
        report.append([label, *n, *(a - b for a, b in zip(prev or n, n))])
        prev = n
    return pd.DataFrame(
        report,
        columns=[
            "retained",
            "rows",
            "knees",
            "people",
            "removed_rows",
            "removed_knees",
            "removed_people",
        ],
    )


def duplicates(logs, private, out):
    pd.concat(logs, ignore_index=True).to_csv(private / "duplicates.csv", index=False)
    result = []
    for role, l in zip(["mri", "xr"], logs):
        x = l.discrepant_regions.ne("")
        result.append(
            {
                "source": role,
                "duplicate_knees": len(l),
                "duplicate_rows": l.reads.sum(),
                "excess_reads": (l.reads - 1).sum(),
                "discrepant_knees": x.sum(),
                "reads_in_discrepant_groups": l.loc[x, "reads"].sum(),
                "size_discrepant_knees": l.discrepant_regions.str.contains(
                    "size_"
                ).sum()
                if len(l)
                else 0,
                "threshold_disagreements": l.threshold_conflict.sum()
                if role == "mri"
                else None,
            }
        )
    df = pd.DataFrame(result)
    df.to_csv(out / "duplicates.csv", index=False)
    return df


def private_lists(all_knees, paired, private):
    all_knees.to_csv(private / "selected_knees.csv", index=False)
    paired[["id"]].drop_duplicates().sort_values("id").to_csv(
        private / "paired_ids.csv", index=False
    )
    paired[keys + ["pa_barcode", "hold_acquisition"]].to_csv(
        private / "all_pair_links.csv", index=False
    )
    candidate = paired[~paired.hold_acquisition].copy()
    ids = candidate[["id"]].drop_duplicates().sort_values("id")
    ids.to_csv(private / "acquisition_ids.csv", index=False)
    cols = keys + [
        "pa_barcode",
        "xr_project",
        "mri_record",
        "xr_record",
        "pa_date",
        "mri_date",
    ]
    candidate[cols].to_csv(private / "knee_linkage.csv", index=False)
    # Sample by person and site without using lesion status or severity for image selection.
    pilot = (
        candidate[["id", "site"]]
        .drop_duplicates()
        .sample(frac=1, random_state=20261221)
    )
    # Aim for one person with both eligible sides and one with a single side per site.
    pilot["bilateral"] = pilot.id.isin(candidate.loc[candidate.id.duplicated(), "id"])
    pilot["within_group"] = pilot.groupby(["site", "bilateral"]).cumcount()
    pilot = pilot.sort_values(["within_group", "bilateral"], kind="stable")
    pilot["order"] = pilot.groupby("site").cumcount()
    pilot.sort_values(["order", "site"]).head(10)[["id"]].to_csv(
        private / "pilot_ids.csv", index=False
    )
    # Review set includes missing and cyst-only composition codes when available.
    reviewed = all_knees.sample(frac=1, random_state=20261221)
    cyst = ((reviewed[sizes].to_numpy() >= 2) & (reviewed[parts].to_numpy() == 0)).any(
        axis=1
    )
    unknown = (
        (reviewed[sizes].to_numpy() >= 2) & reviewed[parts].isna().to_numpy()
    ).any(axis=1)
    mx = reviewed[sizes].max(axis=1)
    samples = [
        reviewed[reviewed[sizes].isna().any(axis=1)],
        reviewed[cyst],
        reviewed[unknown],
        reviewed[reviewed.mri_discordant],
        reviewed[reviewed.technical_flag],
    ]
    samples += [
        reviewed[mx.eq(g) & reviewed.side.eq(s)] for s in "RL" for g in range(4)
    ]
    sample = (
        pd.concat([x.head(2) for x in samples] + [reviewed])
        .drop_duplicates(keys)
        .head(20)
    )
    sample[keys + ["project", "mri_record", "xr_record"]].to_csv(
        private / "review_20.csv", index=False
    )
    return len(ids), len(candidate)


def markdown(counts, dup, flags, nids, nk, missing, sens, coverage):
    lines = [
        "# OAI baseline BML feasibility",
        "",
        "**Provisional, before image QC.** The unit of prevalence is the knee. Project selection and repeat reads limit generalization to the full OAI population. A participant may contribute to more than one stratum.",
        "",
        "A positive knee has MOAKS size ≥2 in at least one of ten tibiofemoral subregions. Size includes cysts. All ten size grades must be valid. The paired subset also requires central KL and both JSN grades. Native status and film quality are unconfirmed.",
        "",
        "| Sample | Knees | People | Positive knees | Positive people | Prevalence |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in counts.itertuples():
        if r.stratum == "overall":
            name = {"labeled": "Complete MRI labels", "paired": "Paired grades"}[
                r.cohort
            ]
        elif r.cohort == "paired" and r.stratum == "kl" and r.group != "missing":
            name = "KL " + r.group
        elif r.cohort == "paired" and r.stratum == "subgroup":
            name = r.group
        else:
            continue
        pct = f"{r.prevalence:.1%}" if r.knees else "—"
        lines.append(
            f"| {name} | {r.knees:,} | {r.people:,} | {r.positives:,} | {r.positive_people:,} | {pct} |"
        )
    a = counts[(counts.cohort == "paired") & (counts.stratum == "overall")].iloc[0]
    m = dup.iloc[0]
    if coverage is not None:
        cov = coverage.iloc[0]
        lines += [
            "",
            f"The screening file lists {cov.completed_people:,} completed bilateral exams ({cov.potential_sides:,} potential knee sides). Of these, {cov.sides_with_full_labels:,} sides had complete compatible MRI scores and {cov.sides_with_paired_grades:,} linked to the paired comparison. Potential sides include knees awaiting native-joint and quality checks.",
        ]
    lines += [
        "",
        "## Sensitivity analyses",
        "",
        "| Subset or alternative reading | Positive knees | Knees | Prevalence |",
        "|---|---:|---:|---:|",
    ]
    for variant, desc in [
        ("exclude_discrepant_mri", "Exclude knees with discrepant MRI reads"),
        ("exclude_project_22_people", "Remove all FNIH project 22 participants"),
        ("xr37_first", "Prefer BU 37, then BU 15"),
        ("recorded_interval_0_to_30_days", "Recorded interval of 0–30 days"),
        ("acquisition_candidates", "Provisional image acquisition candidates"),
    ]:
        row = sens[sens.cohort.eq(variant) & sens.stratum.eq("overall")]
        if not row.empty and row.iloc[0].knees:
            v = row.iloc[0]
            lines.append(
                f"| {desc} | {v.positives:,} | {v.knees:,} | {v.prevalence:.1%} |"
            )
    lines += [
        "",
        "## Read selection and limitations",
        "",
        "- Use native BICL 0.3. The ASCII version 0.2 is older. Projects 22, 30 and 65 use the documented size scale. Project 63 uses different cut points. Projects 46 and 47 need matching methods before pooling. Project 65 already incorporates POMA. Project 22 already includes FNIH.",
        f"- {int(m.duplicate_knees)} compatible knees have repeated reads. {int(m.size_discrepant_knees)} have a size disagreement and {int(m.threshold_disagreements)} cross the primary threshold. Keep one whole read by number of valid sizes, then available fractions, then lowest project number. There is no row-level final-read indicator.",
        "- Use BU project 15 for a consistent central reading series. Project 37 may revise baseline readings using later films. See the 37-first sensitivity. Hold project 43 pending methods. Screening clinic OA scores and future outcomes are excluded.",
        f"- {int(a.dominant_unknown)} paired knees have an indeterminate same-region size ≥2 and noncystic fraction 3 endpoint. Project 30 lacks composition. Missing fractions are unknown.",
        f"- {int(a.pa_linked):,} paired knees link to a completed screening bilateral PA by ID and barcode. {int(a.pa_failed)} have failed source QC. {int(a.technical_flags)} have MRI technical comments. Review these flags before image acquisition.",
        f"- {int(a.repeat_mri)} paired knees have repeat sagittal series, {int(flags['multiple_mri_dates'].sum())} have multiple MRI dates and {int(flags['mri_source_failures'].sum())} have at least one failed source MRI rating. {int(a.missing_interval)} lack an unambiguous five-series interval and {int(a.reversed_interval)} have a negative interval. Flags may overlap.",
        f"- {int(a.missing_bmi)} paired knees lack BMI and {int(a.missing_frequent)} lack symptom status. Screening symptoms include pain, aching or stiffness on most days of at least one month in the prior year. The primary analysis does not require symptoms.",
        "- MRI assessments do not identify a series barcode. The date sensitivity uses a unique completed ipsilateral sagittal IW fat-suppressed series with five concordant series and no repeats. Only recorded intervals of 0–30 days are included. Verify date offsets and reversed dates before clinical interpretation.",
        "- Site, project and missingness appear in [counts](counts.csv) and [missingness](missingness.csv). See [flow](flow.csv), [repeat reads](duplicates.csv), [MRI projects](mri_projects.csv), [sensitivity analyses](sensitivity.csv), [linkage checks](checks.csv), [inputs](inputs.csv) and [mapping](mapping.csv).",
        "",
        "## Interpretation",
        "",
        "The observed grade gradient makes within-grade comparisons important. KL 0 has few positive knees, and KL 4 has few negative knees. Assess precision again after image review. The contributing MRI projects include selected case-control samples, and radiographs were read in longitudinal series. These proportions describe only the selected baseline knees.",
        "",
        "## Before acquisition",
        "",
        f"The provisional acquisition list contains {nids:,} people covering {nk:,} knees after holding technical and replacement flags, repeated or unmatched exams, incomplete or reversed timing and failed source ratings. This is a conservative pilot selection rule. It does not redefine the paired analysis. Start with up to 10 listed people across sites. One bilateral film can serve two knees. At an assumed 15.7 MB per uncompressed film this is about {min(10, nids) * 15.7:.0f} MB for the pilot or {nids * 0.0157:.1f} GB for all candidates. Check actual package sizes before requesting images.",
        "",
        "Reconcile the 20 private review cases with two reviewers. Confirm projection, orientation, hardware, native status, timing, DICOM UIDs and quality. Recount after QC and review participant-grouped splits before training. No training has been performed.",
    ]
    if missing:
        lines += [
            "",
            "**Missing inputs** "
            + ", ".join(missing)
            + ". Associated counts are unavailable.",
        ]
    return "\n".join(lines) + "\n"
