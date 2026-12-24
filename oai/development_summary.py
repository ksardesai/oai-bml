"""Summarize exploratory results without modifying training runs or source forms."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .development import development_data
from .development_folds import publish, require


def run(root):
    private = root / "private/dev01"
    out = root / "outputs/dev01"
    data = development_data(root)

    def table(name):
        return pd.read_csv(private / name, dtype={"id": str}, keep_default_na=False)

    preds = table("ab_oof.csv")
    d = data.merge(preds, on=["id", "side", "positive", "outer"], validate="one_to_one")
    require(len(d) == len(preds) == len(data), "Saved prediction keys changed.")
    crops = table("crop_index.csv")[["id", "side", "flags"]].rename(
        columns={"flags": "crop_warning"}
    )
    checked = crops.merge(d, on=["id", "side"], validate="one_to_one")
    flagged = checked[checked.crop_warning.ne("")]
    clear = checked[checked.crop_warning.eq("")]
    pilot = table("pilot_oof.csv")
    require(
        len(checked) == len(crops) == 63
        and len(pilot)
        == len(clear)
        == len(
            pilot.merge(
                clear, on=["id", "side", "positive", "outer"], validate="one_to_one"
            )
        ),
        "Pilot mismatch.",
    )
    require(
        np.isfinite(pilot[["bml_only", "joint"]]).all().all(),
        "Invalid pilot probabilities.",
    )
    metrics = pd.read_csv(out / "metrics.csv").set_index(["group", "model"])
    lines = [
        "# What the first BML runs tell us",
        "",
        "## The benchmark for the X-rays",
        "",
        "This is internal development on the provisional acquisition list. A uses age, sex and BMI. B adds categorical Kellgren–Lawrence grade and medial and lateral joint-space narrowing. KL alone below ranks knees by the recorded ordinal grade, with ties scored at one half. It has no fitted parameters. A and B use pooled held-out predictions. See the [participant bootstrap intervals](baselines.md) and [group checks](folds.md).",
        "",
        "| Group | Positive knees | KL alone AUROC | A AUROC | B AUROC | B average precision |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group, s in [
        ("All", d),
        ("KL 0-1", d[d.kl <= 1]),
        ("KL 0-2", d[d.kl <= 2]),
        ("KL 2", d[d.kl == 2]),
    ]:
        scores = [roc_auc_score(s.positive, s[k]) for k in ("kl", "A", "B")]
        for k, result in zip(["A", "B"], scores[1:], strict=True):
            require(
                np.isclose(metrics.loc[(group, k), "auroc"], result),
                "Saved metric mismatch.",
            )
        lines.append(
            f"| {group} | {s.positive.sum()} / {len(s):,} | {scores[0]:.3f} | {scores[1]:.3f} | {scores[2]:.3f} | {metrics.loc[(group, 'B'), 'average_precision']:.3f} |"
        )
    pairs = [
        (
            int(s.positive.sum()) * int((~s.positive).sum()),
            roc_auc_score(s.positive, s.B),
        )
        for _, s in d.groupby("kl")
    ]
    same = sum(n for n, _ in pairs)
    fraction = same / (d.positive.sum() * (~d.positive).sum())
    rank = sum(n * v for n, v in pairs) / same
    lines += [
        "",
        f"Only {fraction:.1%} of all BML-positive versus BML-negative knee pairs have the same KL grade. Restricting ranking to those pairs gives B a descriptive concordance of {rank:.3f}, weighted by the number of pairs at each grade. The primary comparison is the added value of image information over B, including checks within KL 2. Strong overall discrimination alone can largely reflect differences in OA severity.",
        "",
        "## What the paper changes",
        "",
        "Alkhatatbeh et al., Frontiers in Physiology, 2026, DOI 10.3389/fphys.2026.1858407. Section 2.3 and Figure 3 describe an ImageNet ConvNeXt-Base trained with KL supervision over 8,260 knees from 4,130 participants. MRI losses were masked to available early-KL labels. The evaluation used 2,561 KL 0–1 knees with both MRI outcomes. The authors used five participant-grouped folds, 224-pixel inputs, and additional sensitivity and calibration analyses.",
        "",
        "Table 5 compares multi-task and single-task training. AUROC rose from 0.662 to 0.733 for cartilage damage and from 0.625 to 0.719 for meniscal damage. The multi-task arm also had access to a substantially larger KL-labeled pool, so the comparison combines two changes. These outcomes differ from BML. The paper does not describe a manual review quota like the one in our study plan.",
        "",
        "Our early-KL group has only 51 positive knees, versus 801 cartilage-positive and 675 meniscal-positive knees in their early-KL evaluation. Keep BML training across KL grades and evaluate early strata separately. Compare BML-only and auxiliary KL heads on identical crops, patients and folds first. If additional KL-only knees are added later, keep all images and both knees from each participant in one partition, and mask missing BML targets.",
        "",
        "Choose checkpoints on inner BML performance. Preserve untouched outer evaluation, examine precision against the subgroup event rate, and compare calibration. The primary question is the paired change in AUROC when the image score is added to B. The stack must use only training-side cross-fitted scores.",
        "",
        "## Why the immediate image checks matter",
        "",
        f"The [image pilot](image_pilot.md) trained both head designs on {len(clear)} crops from {clear.id.nunique()} participants. It establishes that the training and prediction code runs. Neither pilot accuracy nor crop correctness has been validated.",
        "",
        f"The [localizer](crops.md) raised warnings on {len(flagged)} of {len(checked)} candidate crops. These contained {flagged.positive.sum()} of the {checked.positive.sum()} positive knees in this small subset. The other {len(clear)} included {clear.positive.sum()} positive knees. Simply excluding flagged crops at scale could distort the sample. A warning is a request to check placement, not a clinical exclusion. No outcome was used for localization.",
        "",
        "Inspect [crop placement](../../private/dev01/crop_review.html) against the original films, starting with the warnings. Check the retained joint margins, laterality and residual markers. Correct positioning without looking at labels. Keep the planned random and flagged audit separate from the question of whether an exploratory run can start.",
        "",
        "The [60 approvals](../cohort01/projection_check.md) mean satisfactory appearance. Their metadata conflict remains open. All are in the tabular benchmark. No training eligibility flags have been assigned by the models.",
        "",
    ]
    publish(root, {"outputs/dev01/summary.md": "\n".join(lines).encode()})
    print("Reconciled benchmarks, image subset and cohort.")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    run(cli.parse_args().root)
