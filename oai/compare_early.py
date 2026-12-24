"""Test whether masking MRI supervision outside KL 0–1 improves early prediction."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import compare_multitask as cmp
from .compare_images import metrics
from .development import DRAWS
from .development_folds import SEED, publish, require
from .repeat_folds import SEEDS

MODELS = ("T", *cmp.ARMS, "early")
GROUPS = ("KL 0-1", "Within KL 0-1", "KL 0", "KL 1", "Projects 22 and 65")


def restrict(tables, predictions):
    output = {}
    for seed in SEEDS:
        cohort = cmp.reference(tables[seed, "size"], tables[seed, "dominant"])
        index = cohort.index[cohort.kl.le(1)]
        aligned = cmp.align(cohort.loc[index], predictions[seed], "early")
        for t in cmp.TARGETS:
            frame = tables[seed, t].loc[index].reset_index(drop=True).copy()
            require(
                frame[cmp.KEYS].equals(aligned[cmp.KEYS]),
                "Failed early outcome alignment.",
            )
            frame["early"] = aligned["p_" + t].to_numpy()
            frame["call_early"] = aligned["call_" + t].to_numpy()
            output[seed, t] = frame
    return output


def evaluate(data, draws=DRAWS):
    intervals = []
    scores = []
    for t in cmp.TARGETS:
        frame = data[SEED, t]
        subgroups = (
            frame,
            frame,
            frame[frame.kl.eq(0)],
            frame[frame.kl.eq(1)],
            frame[frame.project.isin(["22", "65"])],
        )
        for name, rows in zip(GROUPS, subgroups, strict=True):
            within = name == GROUPS[1]
            parts = {s: data[s, t].loc[rows.index] for s in SEEDS}
            for item in cmp.boot(parts, MODELS, within=within, draws=draws):
                intervals.append({"target": t, "group": name, **item})
                s, m = item["seed"], item["metric"]
                if s != "mean" and m in MODELS and not within:
                    row = metrics(parts[s], m)
                    require(
                        np.isclose(row["auroc"], item["auroc"], equal_nan=True),
                        "Inconsistent early discrimination.",
                    )
                    scores.append({"target": t, "group": name, "seed": s, **row})
    return pd.DataFrame(intervals), pd.DataFrame(scores)


def report(intervals):
    d = intervals[intervals.seed.eq("mean")].set_index(["target", "group", "metric"])
    lines = [
        "# Does restricting MRI training to KL 0–1 help?",
        "",
        (
            "All columns use the same held-out KL 0–1 knees. The single-task models learned one MRI outcome each across KL 0–4. "
            "Both multi-task models learned KL grades from the same pool of 2,607 knees, including 690 knees used only for KL training "
            "in the all-grade comparison. In the restricted model, only 887 knees were eligible to contribute MRI labels. "
            "Every fit excludes its held-out participants and their other knees from every task."
        ),
        "",
        "| Outcome | Evaluation | Positive / knees | Single task | Multi-task, MRI labels at all grades | Multi-task, MRI labels at KL 0–1 | Change with restriction (95% interval) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for t in cmp.TARGETS:
        for group in GROUPS:
            row = d.loc[t, group, "early minus more"]
            values = [cmp.LABELS[t], group, f"{int(row.positive)} / {int(row.knees)}"]
            values.extend(
                f"{d.loc[t, group, k].auroc:.3f}" for k in ("T", "more", "early")
            )
            values.append(f"{row.auroc:+.4f} ({row.low:+.4f} to {row.high:+.4f})")
            lines.append("| " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            (
                "Within KL 0–1 ranks positive–negative pairs sharing the same grade. Projects 22 and 65 have composition scores. "
                "The BME proxy requires size ≥2 and noncystic fraction grade 3 in the same subregion. "
                "The comparison uses reader KL grades to select the training and evaluation groups. Only pixels enter the network at inference."
            ),
            "",
            (
                "These exploratory estimates average three patient-grouped five-fold AUROCs. The paired 95% intervals use 2,000 participant "
                "resamples and condition on fitted predictions. Small positive counts limit precision. The extra 591 contralateral crops "
                "passed automated checks and have no human sign-off. The model uses ConvNeXt-Tiny at 512 pixels, a partially tuned backbone, "
                "and MRI loss for checkpoint selection. It adapts the early-grade supervision strategy and uses different MRI endpoints from the paper."
            ),
            "",
            "[All comparisons](contrasts.csv) · [Metrics by split](metrics.csv) · [Main comparison](../more/comparison.md) · [Additional knees](../extra.md)",
            "",
        ]
    )
    return "\n".join(lines)


def run(root):
    tables, _, digests = cmp.load(root, cmp.ARMS)
    predictions = {}
    for seed in SEEDS:
        key = f"private/dev06/s{seed}/early.csv"
        path = root / key
        require(
            path.is_file()
            and not any(p.is_symlink() for p in [path, *path.parents[:3]]),
            "Missing early predictions.",
        )
        raw = path.read_bytes()
        digests[key.removeprefix("private/")] = hashlib.sha256(raw).hexdigest()
        predictions[seed] = pd.read_csv(
            io.BytesIO(raw), dtype={"id": str}, float_precision="round_trip"
        )
    data = restrict(tables, predictions)
    intervals, measures = evaluate(data)
    meta = {
        "inputs_sha256": digests,
        "draws": DRAWS,
        "seed": SEED,
        "splits": SEEDS,
        "evaluation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    files = {
        "comparison.md": report(intervals),
        "contrasts.csv": intervals.to_csv(index=False),
        "metrics.csv": measures.to_csv(index=False),
        "evaluation.json": json.dumps(meta, indent=2, sort_keys=True) + "\n",
    }
    publish(root, {"outputs/dev06/early/" + k: v.encode() for k, v in files.items()})
    print("Verified matched early-KL analyses.")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    with threadpool_limits(limits=1):
        run(cli.parse_args().root)
