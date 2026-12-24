"""Coverage checks for the proposed design, without fitting new comparator models."""

import argparse
import os
from pathlib import Path

import pandas as pd

from .component_training import confirm, labels
from .development_folds import publish, require
from .encode_cohort import checked_data


def evaluate(d):
    columns = {
        name: [name + site for site in ("tm", "tl", "fm", "fl")]
        for name in ("xros", "xrsc", "xrcy")
    }
    fields = [field for group in columns.values() for field in group]
    source = pd.read_csv(Path(__file__).parents[1] / "docs/release_xray.csv", dtype=str)
    mapped = source.set_index("internal_field")["raw_name"].to_dict()
    require(
        all(mapped[k] == "V00" + k.upper() for k in fields), "Unsupported grade map."
    )
    values = d[fields].apply(pd.to_numeric, errors="coerce")
    complete = values.notna().all(axis=1)
    require(
        d.xr_project.eq(15).all()
        and d.groupby("id").site.nunique().eq(1).all()
        and d.site.isin(list("ABCDE")).all(),
        "Unexpected read or center code.",
    )
    require(
        d.loc[~complete, fields].eq("A").all().all()
        and d.loc[~complete, "kl"].le(1).all(),
        "Unexpected missing grades.",
    )
    for name, cols in columns.items():
        require(
            values.loc[complete, cols]
            .isin(range(2 if name == "xrcy" else 4))
            .all()
            .all(),
            "Unexpected radiographic grade.",
        )
    with_cyst = values[columns["xrcy"]].eq(1).any(axis=1)
    rows = []
    groups = {
        "All": d,
        "Known": d[d.dominant.notna()],
        "Measured": d[d.project.isin(["22", "65"])],
    }
    for sample, group in groups.items():
        for label, g in [
            ("All", group),
            *((f"KL {k}", s) for k, s in group.groupby("kl")),
            *((f"Center {k}", s) for k, s in group.groupby("site")),
        ]:
            eligible = g.loc[complete.loc[g.index]]
            rows.append(
                {
                    "sample": sample,
                    "group": label,
                    "people": g.id.nunique(),
                    "knees": len(g),
                    "positive": int(g.positive.sum()),
                    "dominant": int(g.dominant.sum()),
                    "unknown": int(g.dominant.isna().sum()),
                    "complete_xr": len(eligible),
                    "complete_positive": int(eligible.positive.sum()),
                    "complete_dominant": int(eligible.dominant.sum()),
                    "any_cyst": int(with_cyst.loc[eligible.index].sum()),
                }
            )
    return pd.DataFrame(rows)


def run(root):
    base = checked_data(root)
    d = labels(root, base)
    confirm(root, base, d)
    counts = evaluate(d)
    lines = [
        "# Recommended study sequence",
        "",
        (
            "**Keep the original outcome primary.** The protocol defines a size-based BML outcome. Use the predominantly noncystic endpoint as a secondary analysis. "
            "Preserve unknown composition. Report the fully scored project sensitivity and distinguish lesion detection from composition discrimination."
        ),
        "",
        (
            "**Reconcile review decisions before freezing eligibility.** Check saved crop approvals and rechecks against the original films while blinded to outcomes. "
            "Verify projection, laterality, hardware and native status independently. Preserve the current exploratory run. Rebuild crops and rerun matched comparisons after adjudication."
        ),
        "",
        (
            "**Test a stronger conventional benchmark.** Include the four BU osteophyte scores and four sclerosis scores (0–3) plus four cyst indicators (0–1). Compare nested ridge models with and without the image score on identical participants and knees. "
            "Use KL 2 as a targeted comparison alongside all knees with complete expanded grades. Retain the smaller number of positive knees in interpreting precision. "
            "All unavailable extended grades had SAS .A, unscored by design, and involved KL 0–1. Eligibility for reading can depend on other visits. A missingness indicator could therefore carry future information. Never impute unscored grades as absent."
        ),
        "",
        "| Sample | Knees | All 12 extra grades | BML+ among complete | Noncystic+ among complete | Any visible cyst |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in counts[counts.group.isin(["All", "KL 2"])].itertuples():
        lines.append(
            f"| {r.sample} · {r.group} | {r.knees:,} | {r.complete_xr:,} | {r.complete_positive} | {r.complete_dominant} | {r.any_cyst} |"
        )
    lines.extend(
        [
            "",
            (
                "Known includes either a measured label or a negative established by size. Measured includes only projects 22 and 65. The original full sample includes unknowns. Counts of noncystic positives include confirmed positives only."
            ),
            "",
            (
                "**Then assess internal generalization.** Freeze predictors, preprocessing and endpoint definitions first. Withhold each OAI V00SITE code in turn. Refit imputation, image models, stacking, calibration and thresholds on the remaining centers with grouped inner selection. "
                "Report held-out results for each code and overall. A–E are coded clinical centers. Geographic mapping is unverified. This is internal OAI testing."
            ),
            "",
            "| Held-out center code | People | Known knees | Predominantly noncystic positives |",
            "|---|---:|---:|---:|",
        ]
    )
    for r in counts[
        counts["sample"].eq("Known") & counts.group.str.startswith("Center")
    ].itertuples():
        lines.append(f"| {r.group[-1]} | {r.people} | {r.knees} | {r.dominant} |")
    lines += [
        "",
        "These are proposals and coverage checks. No site-held-out or expanded-grade models are included here. Source documents include the BU knee radiograph manual pp. 8–10, BU version 0.9 Contents and Stats, and Enrollees version 25 Contents p. 4.",
        "",
        "[Coverage details](readiness.csv) · [Matched comparison](comparison.md) · [Composition analysis](specificity.md)",
        "",
    ]
    publish(
        root,
        {
            "outputs/dev04/next_steps.md": "\n".join(lines).encode(),
            "outputs/dev04/readiness.csv": counts.to_csv(index=False).encode(),
        },
    )
    print("Verified extra grade and clinical center coverage.")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    run(cli.parse_args().root)
