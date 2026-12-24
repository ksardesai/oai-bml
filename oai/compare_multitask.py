"""Paired evaluation of three-output and single-output knee radiograph models."""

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

from . import compare_components as ref
from .compare_expanded import ranker
from .compare_images import KEYS, WITHIN, matched_auc, metrics
from .development import DRAWS, weighted_auc
from .development_folds import OUTER, SEED, publish, require
from .repeat_folds import SEEDS

ARMS = ("joint", "dual", "more")
DEFAULT = ARMS[:2]
TARGETS = ref.TARGETS
LABELS = {"size": "BML", "dominant": "BME proxy"}
KL = [f"p_kl{i}" for i in range(5)]
REFERENCE = [*KEYS, "outer", "kl", *TARGETS]
BML = "BML-positive knees"
BML_WITHIN = "BML-positive knees within KL"


def reference(size, dominant):
    common = [*KEYS, "kl", "outer", "frequent", "project"]
    require(
        size[common].equals(dominant[common])
        and not size.duplicated(KEYS).any()
        and size.groupby("id").outer.nunique().eq(1).all()
        and set(size.outer) == set(OUTER)
        and size.kl.isin(range(5)).all()
        and (size.positive | ~dominant.positive).all(),
        "Unexpected label, participant or assignment in the matched controls.",
    )
    return size[common].assign(size=size.positive, dominant=dominant.positive)


def align(base, raw, arm):
    """Reorder by reference keys, including both true endpoints and the test fold."""
    require(arm in (*ARMS, "early"), "Unknown model.")
    if arm == "early":
        require(base.kl.le(1).all(), "Early evaluation contains higher grades.")
    columns = [*REFERENCE, *(f"{c}_{t}" for t in TARGETS for c in ("p", "call"))]
    if arm != "dual":
        columns.extend(KL)
    require(
        set(columns) <= set(raw)
        and len(raw) == len(base)
        and not raw.duplicated(KEYS).any()
        and not base.duplicated(KEYS).any(),
        "Incomplete predictions or repeated knees.",
    )
    scores = raw[columns].copy()
    require(not scores.isna().any().any(), "Incomplete held-out scores.")
    for t in TARGETS:
        for key in (t, "call_" + t):
            require(scores[key].isin([0, 1]).all(), "Non-binary label or decision.")
            scores[key] = scores[key].astype(bool)
        require(scores["p_" + t].between(0, 1).all(), "Invalid held-out probability.")
        for _, fold in scores.groupby("outer"):
            yes = fold["call_" + t]
            if yes.any() and not yes.all():
                p = fold["p_" + t]
                require(p[yes].min() > p[~yes].max(), "Conflicting threshold calls.")
    if arm != "dual":
        p = scores[KL].to_numpy(float)
        require(
            ((p >= 0) & (p <= 1)).all() and np.allclose(p.sum(1), 1, rtol=0, atol=1e-6),
            "Invalid KL probabilities.",
        )
    joined = base[REFERENCE].merge(scores, on=REFERENCE, validate="one_to_one")
    require(len(joined) == len(base), "Mismatched knee, fold, KL or MRI reference.")
    return joined


def load(root, arms):
    tables, _, hashes = ref.load(root)
    prior = json.loads((root / "outputs/dev04/evaluation.json").read_bytes())
    require(hashes == prior["inputs_sha256"], "The original comparison files changed.")
    grades = []
    for seed in SEEDS:
        base = reference(tables[seed, "size"], tables[seed, "dominant"])
        for arm in arms:
            rel = f"dev06/s{seed}/{arm}.csv"
            path = root / "private" / rel
            require(
                path.is_file()
                and not any(p.is_symlink() for p in (path, *path.parents[:3])),
                "Missing or unsafe held-out file.",
            )
            payload = path.read_bytes()
            hashes[rel] = hashlib.sha256(payload).hexdigest()
            raw = pd.read_csv(
                io.BytesIO(payload), dtype={"id": str}, float_precision="round_trip"
            )
            predictions = align(base, raw, arm)
            for t in TARGETS:
                d = tables[seed, t]
                d[arm] = predictions["p_" + t].to_numpy()
                d["call_" + arm] = predictions["call_" + t].to_numpy()
            if arm != "dual":
                y = base.kl.to_numpy()
                choice = predictions[KL].to_numpy().argmax(axis=1)
                grades.append(
                    {
                        "seed": seed,
                        "model": arm,
                        "knees": len(y),
                        "people": base.id.nunique(),
                        "exact": (y == choice).mean(),
                        "within_one": (abs(y - choice) <= 1).mean(),
                        "quadratic_weighted_kappa": cohen_kappa_score(
                            y, choice, labels=list(range(5)), weights="quadratic"
                        ),
                    }
                )
    return tables, pd.DataFrame(grades), hashes


def boot(tables, models, within=False, draws=DRAWS, chunk=128):
    """All scores for each person stay paired, including across the three splits."""
    first = tables[SEED]
    check = [*KEYS, "kl", "positive", "frequent", "project"]
    require(
        all(tables[s][check].equals(first[check]) for s in SEEDS),
        "Held-out people, knees, outcomes or subgroups changed across splits.",
    )
    ids, who = np.unique(first.id, return_inverse=True)
    y = first.positive.to_numpy(int)
    groups = first.kl.to_numpy() if within else np.zeros(len(first))
    pairs = 0
    for v in np.unique(groups):
        target = y[groups == v]
        pairs += int(target.sum()) * int((1 - target).sum())
    changes = [(arm, "T") for arm in models if arm != "T"] + [("joint", "dual")]
    if "more" in models:
        changes.append(("more", "joint"))
    if "early" in models:
        changes.append(("early", "more"))
    names = [*models, *(a + " minus " + b for a, b in changes)]
    functions, checks = [], []
    for seed in SEEDS:
        for m in models:
            p = tables[seed][m].to_numpy()
            functions.append(ranker(y, p, groups))
            scorer = matched_auc(y, p, groups) if within else weighted_auc(y, p)
            checks.append(scorer(np.ones(len(y))))

    def estimate(w):
        ranks = np.stack([f(w) for f in functions], axis=1).reshape(
            len(w), len(SEEDS), len(models)
        )
        delta = np.stack(
            [
                ranks[:, :, models.index(a)] - ranks[:, :, models.index(b)]
                for a, b in changes
            ],
            axis=2,
        )
        paired = np.concatenate((ranks, delta), axis=2)
        return np.concatenate((paired, paired.mean(axis=1, keepdims=True)), axis=1)

    point = estimate(np.ones((1, len(y))))[0]
    require(
        np.allclose(
            point[:-1, : len(models)].ravel(),
            checks,
            atol=1e-12,
            rtol=1e-12,
            equal_nan=True,
        ),
        "Inconsistent AUROC calculation.",
    )
    simulated = np.full((draws, *point.shape), np.nan)
    if pairs:
        rng = np.random.default_rng(SEED)
        for start in range(0, draws, chunk):
            n = min(chunk, draws - start)
            sample = (
                rng.integers(len(ids), size=(n, len(ids)))
                + len(ids) * np.arange(n)[:, None]
            )
            weights = np.bincount(sample.ravel(), minlength=n * len(ids)).reshape(n, -1)
            simulated[start : start + n] = estimate(weights[:, who])
    valid = simulated[np.isfinite(simulated).all(axis=(1, 2))]
    lower, upper = (
        np.percentile(valid, [2.5, 97.5], axis=0)
        if len(valid)
        else np.full((2, *point.shape), np.nan)
    )
    return [
        {
            "seed": s,
            "metric": m,
            "people": len(ids),
            "knees": len(y),
            "positive": int(y.sum()),
            "pairs": pairs,
            "auroc": point[i, j],
            "low": lower[i, j],
            "high": upper[i, j],
            "valid_draws": len(valid),
        }
        for i, s in enumerate((*SEEDS, "mean"))
        for j, m in enumerate(names)
    ]


def evaluate(tables, arms, draws=DRAWS):
    models = ("T", *arms)
    scores, intervals = [], []
    first = tables[SEED, "size"]
    large = first[first.positive]
    for seed in SEEDS:
        frame = reference(tables[seed, "size"], tables[seed, "dominant"])
        require(
            frame[KEYS + ["size"]].equals(first[KEYS].assign(size=first.positive)),
            "Different BML cases across patient splits.",
        )
    for t in TARGETS:
        groups = [*ref.strata(first), (WITHIN, first)]
        if t == "dominant":
            groups.extend([(BML, large), (BML_WITHIN, large)])
        for label, selected in groups:
            if selected.empty:
                continue
            subset = {s: tables[s, t].loc[selected.index] for s in SEEDS}
            within = label in (WITHIN, BML_WITHIN)
            for item in boot(subset, models, within, draws):
                intervals.append({"target": t, "group": label, **item})
                s, m = item["seed"], item["metric"]
                if not within and s != "mean" and m in models:
                    row = metrics(subset[s], m)
                    require(
                        np.isclose(item["auroc"], row["auroc"], equal_nan=True),
                        "AUROC mismatch.",
                    )
                    scores.append({"target": t, "group": label, "seed": s, **row})
    outer = [
        {"seed": seed, "target": t, "outer": fold, **metrics(held, m)}
        for (seed, t), frame in tables.items()
        for fold, held in frame.groupby("outer")
        for m in models
    ]
    return pd.DataFrame(intervals), pd.DataFrame(scores), pd.DataFrame(outer)


def report(intervals, kl_scores, arms, draws):
    mean = intervals[intervals.seed.eq("mean")].set_index(["target", "group", "metric"])
    counts = mean.loc[("size", "All", "T")]
    more = "more" in arms

    def fmt(row, ci):
        if not np.isfinite(row.auroc):
            return "—"
        if not ci:
            return f"{row.auroc:.3f}"
        return f"{row.auroc:+.4f} ({row.low:+.4f} to {row.high:+.4f})"

    lines = [
        "# Can learning KL grade improve X-ray prediction of MRI lesions?",
        "",
        (
            f"All models were evaluated on the same {int(counts.knees):,} knees from {int(counts.people):,} people. "
            "Each receives only the radiograph at prediction time. The single-task models each learn one MRI target. "
            "The dual model learns both MRI targets together. The joint model adds KL grading as a training target."
        ),
        "",
    ]
    if more:
        lines.extend(
            [
                (
                    "The extended model adds 690 KL-only knees. These comprise 99 with indeterminate composition "
                    "and 591 additional opposite knees from the same films. The new crops passed automated checks "
                    "and await human review. The MRI evaluation sample stays fixed."
                ),
                "",
            ]
        )
    lines.extend(
        [
            (
                "BML requires MOAKS size ≥2 in any of ten tibiofemoral regions and includes cysts. "
                "The BME proxy also requires a noncystic fraction grade of 3 in the same qualifying region. "
                "This label allows some cystic content. Knees with unknown proxy status are excluded from the matched comparison."
            ),
            "",
            "## Mean held-out AUROC over three patient splits",
            "",
        ]
    )
    headings = ["Outcome", "Group", "Positive / knees", "Single", "Dual", "Joint"]
    fields = ["T", "dual", "joint"]
    if more:
        headings.append("Extended")
        fields.append("more")
    headings.append("Joint minus single (95% interval)")
    lines.extend(
        [
            "| " + " | ".join(headings) + " |",
            "|---|---|" + "---:|" * (len(headings) - 2),
        ]
    )
    for t in TARGETS:
        for g in (
            "All",
            WITHIN,
            "KL 0-1",
            "KL 0",
            "KL 1",
            "KL 2",
            "KL 0-2",
            ref.PROJECTS,
            BML,
            BML_WITHIN,
        ):
            if (t, g, "T") not in mean.index:
                continue
            c = mean.loc[t, g, "T"]
            row = [LABELS[t], g, f"{int(c.positive):,} / {int(c.knees):,}"]
            row.extend(fmt(mean.loc[t, g, k], False) for k in fields)
            row.append(fmt(mean.loc[t, g, "joint minus T"], True))
            lines.append("| " + " | ".join(row) + " |")
    lines.extend(["", "## What changed when adding training tasks?", ""])
    for t in TARGETS:
        line = (
            f"- **{LABELS[t]}**. The dual model changed AUROC by {fmt(mean.loc[t, 'All', 'dual minus T'], True)} "
            f"relative to single-task training. Adding KL to the dual model changed AUROC by "
            f"{fmt(mean.loc[t, 'All', 'joint minus dual'], True)}."
        )
        if more:
            line += f" Extra KL training cases changed joint AUROC by {fmt(mean.loc[t, 'All', 'more minus joint'], True)}."
        lines.append(line)
    lines.extend(["", "## KL grading on the same held-out cases", ""])
    for arm, name in (("joint", "Joint"), ("more", "Extended")):
        s = kl_scores[kl_scores.model.eq(arm)]
        if not s.empty:
            lines.append(
                f"- {name} model. Mean exact agreement was {s.exact.mean():.1%}. "
                f"Mean quadratic weighted kappa was {s.quadratic_weighted_kappa.mean():.3f}."
            )
    lines.extend(
        [
            "",
            (
                "Within KL restricts ranking to positive and negative knees with the same KL grade. Each eligible pair contributes equally. "
                "Projects 22 and 65 restrict evaluation to projects recording composition. Project 30 contributes only size-negative cases to the matched sample. "
                "BML-positive analyses ask whether the proxy models can distinguish lesion composition after MRI has established a large lesion. "
                "These restrictions affect evaluation only."
            ),
            "",
            (
                f"Each split has five participant-grouped folds. We average the three AUROCs after ranking within each split. "
                f"Intervals use {draws:,} paired participant resamples, preserving both knees and all model and split predictions. "
                "They condition on the fitted predictions and omit refitting uncertainty. Results are exploratory and sparse groups are imprecise. "
                "A dash denotes an undefined estimate."
            ),
            "",
            (
                "[Paired estimates](contrasts.csv) · [Metrics by split](metrics.csv) · [Metrics by fold](outer_metrics.csv) · "
                "[KL results](kl.csv) · [Input digests](evaluation.json)"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def run(root, arms=DEFAULT):
    require(tuple(arms) in (DEFAULT, ARMS), "Use joint dual with optional more.")
    tables, grades, hashes = load(root, arms)
    intervals, scores, outer = evaluate(tables, arms, DRAWS)
    metadata = {
        "inputs_sha256": hashes,
        "split_seeds": SEEDS,
        "draws": DRAWS,
        "bootstrap_seed": SEED,
        "arms": ["T", *arms],
        "targets": TARGETS,
        "evaluation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    files = {
        "comparison.md": report(intervals, grades, arms, DRAWS),
        "contrasts.csv": intervals.to_csv(index=False),
        "metrics.csv": scores.to_csv(index=False),
        "outer_metrics.csv": outer.to_csv(index=False),
        "kl.csv": grades.to_csv(index=False),
        "evaluation.json": json.dumps(metadata, sort_keys=True, indent=2) + "\n",
    }
    prefix = "outputs/dev06/" + ("more/" if "more" in arms else "main/")
    publish(root, {prefix + k: v.encode() for k, v in files.items()})
    print("Verified paired multitask evaluations under", prefix, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--arms", nargs="+", choices=ARMS, default=DEFAULT)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        run(args.root, tuple(args.arms))
