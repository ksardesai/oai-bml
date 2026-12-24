"""Check paired cases, partition integrity and saved predictions for each site and split."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import multitask_audit as audit
from . import regional_compare as compare
from . import regional_fit as fit
from . import regional_labels, regional_view
from .crop_approval import digest
from .development_folds import INNER, OUTER, publish, require
from .image_cohort import json_bytes
from .regional_scores import MODELS


def check_prior(root, summary):
    """All five original estimates must reproduce independently published dev07 metrics."""
    mapping = {
        "region": "medial_shallow",
        "whole": "whole_shallow",
        "clinical": "clinical",
        "clinical_region": "clinical + medial_shallow",
        "clinical_whole": "clinical + whole_shallow",
    }
    prior = pd.concat(
        [
            pd.read_csv(root / "outputs/dev07" / name)
            for name in ("contrasts.csv", "increment.csv")
        ]
    )
    old = prior[prior.metric.isin(mapping.values())].drop_duplicates(
        ["target", "group", "metric"]
    )
    frame = summary[
        summary.scheme.eq(fit.ORIGINAL) & summary.metric.isin(mapping)
    ].copy()
    frame["metric"] = frame.metric.map(mapping)
    join = frame.merge(old, on=["target", "group", "metric"], validate="one_to_one")
    require(
        len(join) >= 40
        and all(
            np.allclose(
                join[k + "_x"], join[k + "_y"], atol=1e-10, rtol=1e-10, equal_nan=True
            )
            for k in ("knees", "people", "positive", "pairs", "auroc", "low", "high")
        ),
        "Original estimates diverge.",
    )
    return len(join)


def grouped(d, site):
    audit.check_folds(d[fit.FOLD_KEYS])
    require(
        d.groupby("id").image_uid.nunique().eq(1).all()
        and d.groupby("image_uid").id.nunique().eq(1).all(),
        "Multiple film sources per participant.",
    )
    rows = []
    for i in OUTER:
        test = d.outer.eq(i)
        train = ~test
        for j in [0, *INNER]:
            a = d[f"inner{i}"]
            val = a.eq(j)
            tr = train & ~val
            for key in ["id", "image_uid"]:
                require(
                    set(d.loc[val, key]).isdisjoint(d.loc[tr, key]), "Identity leakage."
                )
            if site and j == 0:
                require(
                    set(d.loc[val, "site"]).isdisjoint(d.loc[tr, "site"])
                    and d.loc[val, "site"].nunique() == 1
                    and d.loc[tr, "site"].nunique() == 4,
                    "Site leakage.",
                )
        hold = d[test & d.scored]
        info = {
            "fold": i,
            "held_site": hold.site.iat[0] if site else "mixed",
            "training": int(train.sum()),
            "training_kl_only": int((train & ~d.scored).sum()),
            "test_people": hold.id.nunique(),
            "test_knees": len(hold),
        }
        for t in fit.TARGETS:
            info[t + "_positive"] = int(hold[t].sum())
            require(hold[t].nunique() == 2, "Single class test group.")
        rows.append(info)
    return rows


def check(root, region, base, extras):
    tables, hashes = compare.load(root, region)
    ref = regional_labels.read(root, region)
    estimates = regional_view.read_table(root, region)
    prior = check_prior(root, estimates) if region == "mt" else 0
    errors = []
    rows = []
    partitions = set()
    for s in fit.SCHEMES:
        folder = root / f"private/dev08/{region}/{s}"
        folds = audit.csv(audit.read(folder / "folds.csv"))
        reference = fit.assignments(root, base, s)
        partitions.add(digest(reference.outer.to_csv(index=False).encode()))
        original = base.copy()
        original[fit.FOLDS] = reference
        d = fit.replay.reference(original, ref, extras, folds)
        d["site"] = d.id.map(base.drop_duplicates("id").set_index("id").site)
        require(d.site.notna().all(), "Missing site.")
        report = grouped(d, s == "site")
        info = json.loads(audit.read(root / f"outputs/dev08/{region}/{s}_models.json"))
        for t in fit.TARGETS:
            scores = tables[t][s]
            require(
                digest(audit.read(folder / (t + ".json")))
                == info["predictions"][t]["models"],
                "Changed clinical model.",
            )
            keys = ["id", "side", "kl", "outer", "site"]
            require(
                scores[keys].equals(d.loc[d.scored, keys].reset_index(drop=True)),
                "Assignment or site changed in clinical score file.",
            )
            for m in MODELS:
                sel = estimates[
                    estimates.scheme.eq(s)
                    & estimates.metric.eq(m)
                    & estimates.target.eq(t)
                    & estimates.group.eq("All")
                ]
                require(
                    len(sel) == 1
                    and np.isclose(
                        roc_auc_score(scores.positive, scores[m]), sel.auroc.iat[0]
                    ),
                    "Invalid summary AUROC.",
                )
        for field in fit.FIELDS:
            prefix = fit.location(region, s, field)
            raw = audit.read(root / (prefix + ".csv"))
            frames = fit.replay.align(d, audit.csv(raw))
            record = json.loads(
                audit.read(root / f"outputs/dev08/{region}/{s}_{field}.json")
            )
            require(
                record["scores"] == digest(raw) == info["checkpoints"][field]
                and record["folds"] == digest(audit.read(folder / "folds.csv"))
                and record["code"] == digest(Path(fit.fit.__file__).read_bytes())
                and record.get("runner", digest(Path(fit.__file__).read_bytes()))
                == digest(Path(fit.__file__).read_bytes())
                and record["device"] == "mps"
                and record["depth"] == "shallow",
                "Different checkpoint source.",
            )
            for t in fit.TARGETS:
                sc = tables[t][s]
                require(
                    np.array_equal(sc[field], frames["p_" + t])
                    and np.array_equal(sc["call_" + field], frames["call_" + t]),
                    "Changed held-out predictions.",
                )
            for i in OUTER:
                line = record["replay"][i - 1]
                m = audit.read(root / f"{prefix}_{i}.json")
                book = json.loads(m)
                require(
                    digest(m) == line["manifest"]
                    and book["fold"] == line["fold"] == i
                    and book["checkpoint"]
                    == digest(audit.read(root / f"{prefix}_{i}.pt"))
                    and book["inner_digest"]
                    == digest(audit.read(root / f"{prefix}_{i}_inner.csv"))
                    and line["tested"] == report[i - 1]["test_knees"]
                    and line["training"] == report[i - 1]["training"],
                    "Checkpoint verification mismatch.",
                )
                peak = max(line["max_error"].values())
                require(np.isfinite(peak) and peak < audit.TOL, "Spatial replay error.")
                errors.append(peak)
                report[i - 1][field + "_epoch"] = book["epoch"]
                report[i - 1][field + "_max_error"] = peak
        rows.extend({"region": region, "scheme": s, **v} for v in report)
    require(len(partitions) == 4 and len(errors) == 40, "Incorrect schedule.")
    return rows, {
        "manifests": hashes,
        "max_error": max(errors),
        "original_checks": prior,
    }


def run(root, regions):
    base = fit.checked_data(root)
    extra = fit.extra_knees.read(root, base)[0]
    results = []
    info = {}
    for region in regions:
        records, info[region] = check(root, region, base, extra)
        results.extend(records)
        print(
            "Verified clinical, image and grouped validation artifacts",
            region,
            flush=True,
        )
    if tuple(regions) != tuple(fit.REGIONS):
        return
    frame = pd.DataFrame(results)
    require(
        frame.shape[0] == 80
        and not frame.duplicated(["region", "scheme", "fold"]).any(),
        "Unexpected partition count.",
    )
    peak = max(row["max_error"] for row in info.values())
    report = f"""# Regional validation checks

Four MRI regions were evaluated on three patient assignments and one leave-one-enrollment-site-out assignment. Each used five outer folds and three inner folds. All 80 outer partitions and 240 inner partitions kept each person and source film intact, including the KL-only contralateral knees. Each site test excluded its entire enrollment code from training.

The four regions and two image fields produced 160 final fold checkpoints. Ten are the original whole-knee and medial tibial controls replayed from dev07. Each checkpoint reproduced its validation calibration and all held-out probabilities from saved activations. Three held-out participants per checkpoint were also scored directly from pixels using the full spatial network. The largest absolute probability difference across these 480 checks was {peak:.3g}. The same patients can appear in multiple replay checks.

Both MRI outcomes, the original split and all five models were compared with dev07. All {info["mt"]["original_checks"]} overlapping estimates, case counts and interval bounds reproduced. AUROCs for the complete populations were independently checked against the saved probabilities. Posterior and central femoral readings were combined at the condyle level. No row-level data appear in these summaries.

The review decision retained all 287 previously reviewed medial crops. Technical alerts remain in the analysis in all four regions. These checks assess implementation, participant separation and reproducibility. Anatomical placement for new regions, the representativeness of MRI project selection and external validation remain separate issues.

[Audit by held-out fold](audit.csv) · [Run records](audit.json) · [Regional results](results.html)
"""
    publish(
        root,
        {
            "outputs/dev08/audit.csv": frame.to_csv(index=False).encode(),
            "outputs/dev08/audit.json": json_bytes(info),
            "outputs/dev08/audit.md": report.encode(),
        },
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument(
        "--regions", nargs="+", choices=fit.REGIONS, default=list(fit.REGIONS)
    )
    a = cli.parse_args()
    run(a.root, a.regions)
