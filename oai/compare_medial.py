"""Compare medial tibial outcomes across two radiographic fields and two tuning depths."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from threadpoolctl import threadpool_limits

from . import extra_knees, medial_crop, medial_labels
from .compare_components import PROJECTS, strata
from .compare_expanded import ranker
from .compare_images import KEYS, WITHIN, matched_auc, metrics
from .compare_multitask import KL, LABELS, TARGETS, align
from .development import DRAWS, nested, weighted_auc
from .development_folds import OUTER, SEED, publish, require, verify
from .encode_cohort import checked_data

ARMS = ("whole_shallow", "whole_deep", "medial_shallow", "medial_deep")
MODELS = (*ARMS, "clinical")
FOLDS = [*KEYS, "outer", *(f"inner{i}" for i in OUTER)]
UNFLAGGED = "Unflagged medial crops"
CHANGES = {
    "medial_shallow minus whole_shallow": "Medial crop at shallow depth",
    "medial_deep minus whole_deep": "Medial crop at greater depth",
    "whole_deep minus whole_shallow": "Deeper tuning on whole knee",
    "medial_deep minus medial_shallow": "Deeper tuning on medial crop",
    "medial_deep minus whole_shallow": "Medial deep versus whole shallow",
}
COMPARISONS = [*CHANGES, *(arm + " minus clinical" for arm in ARMS)]
FIELDS = (*MODELS, *COMPARISONS)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def cohort(base, ref, crops, extras, folds):
    """Match both regional endpoints with the original whole-knee patient assignment."""
    identity = [*KEYS, "image_uid"]
    full = pd.concat([base[identity], extras[identity]], ignore_index=True)
    require(
        base[FOLDS].equals(folds)
        and base[[*KEYS, "kl", "frequent"]].equals(ref[[*KEYS, "kl", "frequent"]])
        and full.equals(crops[identity].reset_index(drop=True))
        and not full.duplicated(KEYS).any()
        and crops.flag.isin([0, 1]).all(),
        "Mismatched crop, assessment or fold record.",
    )
    keep = ref.dominant.notna()
    require(
        ref.project.isin(["22", "30", "65"]).all()
        and ref["size"].isin([0, 1]).all()
        and ref.dominant[keep].isin([0, 1]).all()
        and (~keep).equals(ref.project.eq("30") & ref["size"].astype(bool))
        and (ref["size"].astype(bool) | ~ref.dominant.fillna(False).astype(bool)).all(),
        "Inconsistent medial assessment or missing fraction.",
    )
    frame = base.loc[keep].copy().reset_index(drop=True)
    matched = ref.loc[keep].reset_index(drop=True)
    frame["project"] = matched.project
    frame["flag"] = crops.flag.to_numpy(bool)[: len(base)][keep.to_numpy()]
    for t in TARGETS:
        frame[t] = matched[t].astype(bool)
        verify(frame.assign(positive=frame[t]), frame[FOLDS])
    return frame


def load(root):
    hashes = {}

    def read(name):
        path = root / name
        require(
            path.is_file()
            and not any(p.is_symlink() for p in (path, *path.parents[:3])),
            "Missing or unsafe evaluation input.",
        )
        buf = path.read_bytes()
        hashes[name] = digest(buf)
        return pd.read_csv(
            io.BytesIO(buf), dtype={"id": str}, float_precision="round_trip"
        )

    base = checked_data(root)
    ref = medial_labels.labels(root, base)
    extras = extra_knees.read(root, base)[0]
    crops = medial_crop.read(root, base, extras)
    name = f"private/dev03/s{SEED}/folds.csv"
    folds = read(name)
    manifest = read("outputs/dev03/repeat_partitions.csv").set_index(
        "seed", verify_integrity=True
    )
    require(
        hashes[name] == manifest.at[SEED, "sha256"], "Unrecognized patient assignments."
    )
    frame = cohort(base, ref, crops, extras, folds)
    hashes["reconstructed_reference"] = digest(ref.to_csv(index=False).encode())
    hashes["medial_crop_index"] = digest(crops.to_csv(index=False).encode())
    covars = ["age", "sex", "bmi", "kl", "jsn_m", "jsn_l"]
    hashes["matched_clinical"] = digest(
        frame[[*KEYS, *covars]].to_csv(index=False).encode()
    )
    tables = {t: frame.assign(positive=frame[t]) for t in TARGETS}
    grades = []
    for arm in ARMS:
        raw = read(f"private/dev07/{arm}.csv")
        scores = align(frame, raw, "joint")
        for t, d in tables.items():
            d[arm] = scores["p_" + t]
            d["call_" + arm] = scores["call_" + t]
        choice = scores[KL].to_numpy().argmax(axis=1)
        y = frame.kl.to_numpy()
        grades.append(
            {
                "model": arm,
                "knees": len(y),
                "exact": (choice == y).mean(),
                "quadratic_weighted_kappa": cohen_kappa_score(
                    y, choice, labels=list(range(5)), weights="quadratic"
                ),
            }
        )
    for t, d in tables.items():
        p, call, _, state = nested(d, "B")
        d["clinical"], d["call_clinical"] = p, call
        hashes["fitted_clinical_" + t] = digest(
            json.dumps(state, sort_keys=True).encode()
        )
        hashes["predicted_clinical_" + t] = digest(
            d[[*KEYS, "clinical", "call_clinical"]].to_csv(index=False).encode()
        )
    return tables, pd.DataFrame(grades), hashes, int(ref.dominant.isna().sum())


def boot(d, within=False, draws=DRAWS, chunk=128):
    """Resample whole participants with identical multiplicities for every comparison."""
    y = d.positive.to_numpy(int)
    ids, who = np.unique(d.id, return_inverse=True)
    groups = d.kl.to_numpy() if within else np.zeros(len(y))
    pairs = 0
    for code in np.unique(groups):
        z = y[groups == code]
        pairs += int(z.sum()) * int((1 - z).sum())
    functions = []
    checks = []
    for m in MODELS:
        p = d[m].to_numpy()
        functions.append(ranker(y, p, groups))
        func = matched_auc(y, p, groups) if within else weighted_auc(y, p)
        checks.append(func(np.ones(len(y))))

    def estimate(w):
        scores = {k: f(w) for k, f in zip(MODELS, functions, strict=True)}
        for label in COMPARISONS:
            a, b = label.split(" minus ")
            scores[label] = scores[a] - scores[b]
        return np.stack([scores[name] for name in FIELDS], axis=1)

    point = estimate(np.ones((1, len(y))))[0]
    require(
        np.allclose(
            point[: len(MODELS)], checks, atol=1e-12, rtol=1e-12, equal_nan=True
        ),
        "Medial AUROCs disagree with independently weighted ranks.",
    )
    runs = np.full((draws, len(FIELDS)), np.nan)
    if pairs:
        rng = np.random.default_rng(SEED)
        for start in range(0, draws, chunk):
            n = min(chunk, draws - start)
            sample = (
                rng.integers(len(ids), size=(n, len(ids)))
                + len(ids) * np.arange(n)[:, None]
            )
            weights = np.bincount(sample.ravel(), minlength=n * len(ids)).reshape(n, -1)
            runs[start : start + n] = estimate(weights[:, who])
    good = runs[np.isfinite(runs).all(axis=1)]
    lo, hi = (
        np.percentile(good, [2.5, 97.5], axis=0)
        if len(good)
        else np.full((2, len(FIELDS)), np.nan)
    )
    return [
        {
            "metric": label,
            "people": len(ids),
            "knees": len(y),
            "positive": int(y.sum()),
            "pairs": pairs,
            "auroc": point[i],
            "low": lo[i],
            "high": hi[i],
            "valid_draws": len(good),
        }
        for i, label in enumerate(FIELDS)
    ]


def evaluate(tables, draws=DRAWS):
    first = tables["size"]
    common = [*KEYS, "kl", "outer", "frequent", "project", "flag", "size", "dominant"]
    intervals, metrics_by_group, outer = [], [], []
    for t in TARGETS:
        d = tables[t]
        require(
            first[common].equals(d[common]) and d.positive.equals(d[t]),
            "Changed outcomes or evaluation cohorts.",
        )
        for group, selected in [*strata(d), (WITHIN, d), (UNFLAGGED, d[~d.flag])]:
            if selected.empty:
                continue
            for row in boot(selected, group == WITHIN, draws):
                intervals.append({"target": t, "group": group, **row})
                if group != WITHIN and row["metric"] in MODELS:
                    result = metrics(selected, row["metric"])
                    require(
                        np.isclose(result["auroc"], row["auroc"], equal_nan=True),
                        "AUROC cross-check failed.",
                    )
                    metrics_by_group.append({"target": t, "group": group, **result})
        for fold, held in d.groupby("outer"):
            outer.extend(
                {"target": t, "outer": fold, **metrics(held, m)} for m in MODELS
            )
    return pd.DataFrame(intervals), pd.DataFrame(metrics_by_group), pd.DataFrame(outer)


def report(intervals, excluded, flagged, draws):
    grid = intervals.set_index(["target", "group", "metric"], verify_integrity=True)
    total = grid.loc["size", "All", "clinical"]

    def value(t, g, key, full=False):
        row = grid.loc[t, g, key]
        if not np.isfinite(row.auroc):
            return "—"
        spec = "+.4f" if key in COMPARISONS else ".3f"
        score = format(row.auroc, spec)
        if full and row.valid_draws:
            score += f" ({row.low:{spec}} to {row.high:{spec}})"
        return score

    lines = [
        "# Predicting medial tibial marrow lesions from knee radiographs",
        "",
        (
            f"All four image models and the clinical benchmark were evaluated on the same {int(total.knees):,} knees "
            f"from {int(total.people):,} people in one grouped five-fold split. We omitted {excluded:,} knees with "
            "unknown composition from both comparisons. BML requires MOAKS size ≥2 in the anterior, central or "
            "posterior medial tibia. The BME proxy also requires noncystic fraction grade 3 in the same region. "
            "It allows some cystic content."
        ),
        "",
        (
            "Whole and medial refer to the image field. Shallow and deep refer to how much of the network was fine-tuned. "
            "The clinical benchmark uses age, sex, BMI, KL and both joint-space narrowing grades. Its ridge penalty "
            "was selected by three-fold grouped validation within each training set."
        ),
        "",
        "## AUROC on held-out patients",
        "",
        "| Outcome | Group | Positive / knees | Whole shallow | Whole deep | Medial shallow | Medial deep | Clinical |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for t in TARGETS:
        for g in (
            "All",
            WITHIN,
            "KL 0-1",
            "KL 2",
            "KL 0-2",
            "Symptomatic KL 0-2",
            PROJECTS,
            UNFLAGGED,
        ):
            if (t, g, "clinical") in grid.index:
                row = grid.loc[t, g, "clinical"]
                cells = [LABELS[t], g, f"{int(row.positive):,} / {int(row.knees):,}"]
                cells.extend(value(t, g, m) for m in MODELS)
                lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## Paired change in AUROC with 95% intervals",
            "",
            "| Change | BML | BME proxy | BML within KL | BME proxy within KL |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for metric, label in CHANGES.items():
        cells = [
            label,
            *(value(t, g, metric, True) for g in ("All", WITHIN) for t in TARGETS),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            (
                "Positive changes favor a medial crop, deeper tuning or both, as indicated. Within KL compares only "
                "opposite outcomes at the same grade and gives each eligible pair equal weight. Symptomatic refers to "
                "frequent symptoms in the same knee at screening. Projects 22 and 65 recorded lesion composition. "
                "Project 30 contributes only medial BML-negative knees to the matched comparison."
            ),
            "",
            (
                f"The unflagged analysis excludes {flagged:,} matched knees with automated medial localization warnings "
                "from all models at evaluation. Subgroups do not change training. The radiographic crop covers a "
                "projected neighborhood of the plateau, where anterior and posterior anatomy overlap."
            ),
            "",
            (
                f"Intervals use {draws:,} paired participant bootstrap draws with both knees and all scores kept together. "
                "They omit uncertainty from refitting or changing the split. A dash denotes missing positive or negative pairs. "
                "Sparse subgroups and these multiple unadjusted comparisons are exploratory."
            ),
            "",
            (
                "[AUROCs and differences](contrasts.csv) · [Operating metrics](metrics.csv) · [Fold results](outer_metrics.csv) · "
                "[KL grading](kl.csv) · [Evaluation details](evaluation.json)"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def run(root):
    tables, grades, hashes, excluded = load(root)
    intervals, scores, outer = evaluate(tables, DRAWS)
    flagged = int(tables["size"].flag.sum())
    settings = {
        "inputs_sha256": hashes,
        "evaluation_sha256": digest(Path(__file__).read_bytes()),
        "split_seed": SEED,
        "bootstrap_seed": SEED,
        "draws": DRAWS,
        "excluded_unknown": excluded,
        "matched_flagged": flagged,
        "targets": TARGETS,
        "models": MODELS,
    }
    files = {
        "comparison.md": report(intervals, excluded, flagged, DRAWS),
        "metrics.csv": scores.to_csv(index=False),
        "contrasts.csv": intervals.to_csv(index=False),
        "outer_metrics.csv": outer.to_csv(index=False),
        "kl.csv": grades.to_csv(index=False),
        "evaluation.json": json.dumps(settings, sort_keys=True, indent=2) + "\n",
    }
    publish(root, {"outputs/dev07/" + k: v.encode() for k, v in files.items()})
    print("Verified paired medial tibial results in outputs/dev07.", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(cli.parse_args().root)
