"""Compare size and predominantly noncystic targets on identical held-out knees."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit.audit import parts, sizes

from . import development_folds as grouped
from .compare_images import KEYS, WITHIN, matched_auc, metrics
from .development import DRAWS, groups, weighted_auc
from .development_folds import SEED, publish, require
from .repeat_folds import SEEDS, partitions

TARGETS = ("size", "dominant")
MODELS = ("B", "T", "U")
DIFFERENCE = "dominant minus size"
ADDED = "U minus B"
PROJECTS = "Projects 22 and 65"
KNOWN = 1917
PRED_KEYS = [*KEYS, "outer", "kl", "positive"]


def references(data, paired):
    """Reconstruct the two labels independently of each model's exported target."""
    keys = [*KEYS, "mri_record"]
    d = data.merge(
        paired[keys + ["project", "frequent", "dominant", *parts]],
        on=keys,
        validate="one_to_one",
    )
    require(
        len(d) == len(data)
        and d[KEYS].equals(data[KEYS])
        and d.project.isin(["22", "30", "65"]).all(),
        "Unexpected assessment or project.",
    )
    s = d[sizes].apply(pd.to_numeric)
    f = d[parts].apply(pd.to_numeric)
    require(
        s.isin(range(4)).all().all()
        and (f.isin(range(4)) | f.isna()).all().all()
        and f[d.project.eq("30")].isna().all().all(),
        "Invalid regional size or composition code.",
    )
    # Pair fractions only with the size from the same anatomical region.
    large = s.ge(2).to_numpy()
    known_positive = (large & f.eq(3).to_numpy()).any(axis=1)
    unknown = (large & f.isna().to_numpy()).any(axis=1) & ~known_positive
    dominant = pd.Series(known_positive, dtype="boolean").mask(unknown)
    require(
        np.array_equal(large.any(axis=1), d.positive)
        and dominant.equals(d.dominant.astype("boolean")),
        "Reconstructed outcome disagrees with baseline.",
    )
    d["dominant"] = dominant
    return d


def strata(d):
    yield from groups(d)
    yield PROJECTS, d[d.project.isin(["22", "65"])]


def coverage(d):
    rows = []
    for name, s in [
        *strata(d),
        *((f"Project {p}", g) for p, g in d.groupby("project")),
    ]:
        matched = s[s.dominant.notna()]
        rows.append(
            {
                "group": name,
                "people": s.id.nunique(),
                "knees": len(s),
                "size_positive": int(s.positive.sum()),
                "dominant_unknown": int(s.dominant.isna().sum()),
                "matched_people": matched.id.nunique(),
                "matched_knees": len(matched),
                "matched_size_positive": int(matched.positive.sum()),
                "matched_dominant_positive": int(matched.dominant.sum()),
                "size_positive_dominant_negative": int(
                    (matched.positive & ~matched.dominant).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def align(ref, folds, source, target):
    require(target in TARGETS, "Unrecognized target.")
    # Keep both the full-cohort and target-restricted split checks.
    mask = ref.dominant.notna()
    d = ref.loc[mask].reset_index(drop=True)
    selected = folds.loc[mask].reset_index(drop=True)
    if target == "dominant":
        d["positive"] = d.dominant.astype(bool)
    grouped.verify(d, selected)
    cols = [*PRED_KEYS, *MODELS, *("call_" + m for m in MODELS)]
    scores = source[cols].copy()
    require(
        len(scores) == len(d)
        and not scores.duplicated(KEYS).any()
        and scores.positive.isin([0, 1]).all(),
        "Missing, duplicated or invalid predictions.",
    )
    scores["positive"] = scores.positive.astype(bool)
    base = d[[*KEYS, "kl", "positive", "frequent", "project"]].assign(
        outer=selected.outer
    )
    joined = base.merge(scores, on=PRED_KEYS, validate="one_to_one")
    require(len(joined) == len(d), "Unexpected evaluation knee, fold, label or grade.")
    for m in MODELS:
        call = "call_" + m
        require(
            joined[m].between(0, 1).all() and joined[call].isin([0, 1]).all(),
            "Expected finite probabilities and binary operating calls.",
        )
        joined[call] = joined[call].astype(bool)
        for _, fold in joined.groupby("outer"):
            yes = fold[call]
            if yes.any() and not yes.all():
                require(
                    fold.loc[yes, m].min() > fold.loc[~yes, m].max(),
                    "Calls conflict with a single threshold per test fold.",
                )
    return joined


def load(root):
    hashes = {}

    def read(name, **options):
        file = root / "private" / name
        require(
            file.is_file() and not file.is_symlink() and not file.parent.is_symlink(),
            "Missing or unsafe input path.",
        )
        raw = file.read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        dtype = {"id": str, **options.pop("dtype", {})}
        return pd.read_csv(
            io.BytesIO(raw), dtype=dtype, float_precision="round_trip", **options
        )

    data = grouped.load(root)
    meta = json.loads((root / "outputs/dev03/evaluation.json").read_bytes())[
        "inputs_sha256"
    ]
    baseline = "baseline04/paired.csv"
    paired = read(
        baseline,
        dtype={"mri_record": str, "project": str, "dominant": "boolean"},
        usecols=[*KEYS, "mri_record", "project", "frequent", "dominant", *parts],
    )
    require(hashes[baseline] == meta[baseline], "Baseline assessment table changed.")
    ref = references(data, paired)
    require(ref.dominant.notna().sum() == KNOWN, "Unexpected common sample size.")
    tables = {}
    for seed in SEEDS:
        key = f"dev03/s{seed}/folds.csv"
        folds = read(key)
        grouped.verify(data, folds)
        require(
            hashes[key] == meta[key] and folds.equals(partitions(data, seed)),
            "Original participant partition changed.",
        )
        restricted = read(f"dev04/s{seed}/folds.csv")
        require(
            restricted.equals(folds.loc[ref.dominant.notna()].reset_index(drop=True)),
            "Target-specific partitions differ from the retained original assignments.",
        )
        for target in TARGETS:
            scores = read(f"dev04/s{seed}/{target}.csv")
            tables[seed, target] = align(ref, folds, scores, target)
    return tables, coverage(ref), hashes


def bootstrap(tables, draws=DRAWS, within=False):
    """Cluster draws shared across labels and splits, with paired differences per draw."""
    first = tables[SEED, "size"]
    people, person = np.unique(first.id, return_inverse=True)
    kl = first.kl.to_numpy()
    funcs = []
    for seed in SEEDS:
        for target in TARGETS:
            d = tables[seed, target]
            require(
                d[KEYS + ["kl"]].equals(first[KEYS + ["kl"]])
                and d.outer.equals(tables[seed, "size"].outer)
                and d.positive.equals(tables[SEED, target].positive),
                "Mismatched participants, outcomes or folds.",
            )
            y = d.positive.to_numpy(int)
            for m in MODELS:
                score = d[m].to_numpy()
                funcs.append(
                    matched_auc(y, score, kl) if within else weighted_auc(y, score)
                )

    def estimates(weights):
        ranks = np.array([fn(weights) for fn in funcs]).reshape(len(SEEDS), 2, 3)
        # Compute U minus B within each target before taking the target difference.
        ranks = np.concatenate((ranks, ranks[:, :, 2:3] - ranks[:, :, :1]), axis=2)
        ranks = np.concatenate((ranks, ranks[:, 1:2] - ranks[:, :1]), axis=1)
        return np.concatenate((ranks, ranks.mean(axis=0, keepdims=True)), axis=0)

    point = estimates(np.ones(len(first)))
    runs = np.empty((draws, *point.shape))
    rng = np.random.default_rng(SEED)
    for i in range(draws):
        counts = np.bincount(
            rng.integers(len(people), size=len(people)), minlength=len(people)
        )
        runs[i] = estimates(counts[person])
    # A missing class for one target invalidates its ranks and paired differences
    # in that draw. Other within-target estimates can remain well-defined.
    rows = []
    for i, seed in enumerate((*SEEDS, "mean")):
        for j, target in enumerate((*TARGETS, DIFFERENCE)):
            for k, metric in enumerate((*MODELS, ADDED)):
                series = runs[:, i, j, k]
                valid = series[np.isfinite(series)]
                lo, hi = (
                    np.percentile(valid, [2.5, 97.5])
                    if len(valid)
                    else (np.nan, np.nan)
                )
                rows.append(
                    {
                        "seed": seed,
                        "target": target,
                        "metric": metric,
                        "auroc": point[i, j, k],
                        "low": lo,
                        "high": hi,
                        "valid_draws": len(valid),
                    }
                )
    return rows


def evaluate(tables, draws=DRAWS):
    first = tables[SEED, "size"]
    scores, intervals = [], []
    for name, s in [*strata(first), (WITHIN, first)]:
        if s.empty:
            continue
        subset = {k: t.loc[s.index] for k, t in tables.items()}
        for item in bootstrap(subset, draws, within=name == WITHIN):
            intervals.append({"group": name, **item})
            seed, target, model = item["seed"], item["target"], item["metric"]
            if (
                name == WITHIN
                or seed == "mean"
                or model == ADDED
                or target == DIFFERENCE
            ):
                continue
            row = metrics(subset[seed, target], model)
            require(
                np.isclose(item["auroc"], row["auroc"], equal_nan=True),
                "Inconsistent ranking calculation.",
            )
            scores.append({"group": name, "seed": seed, "target": target, **row})
    outer = [
        {"seed": seed, "target": target, "outer": fold, **metrics(s, model)}
        for (seed, target), table in tables.items()
        for fold, s in table.groupby("outer")
        for model in MODELS
    ]
    return pd.DataFrame(scores), pd.DataFrame(intervals), pd.DataFrame(outer)


def report(info, intervals, draws):
    counts = info.set_index("group")
    total = counts.loc["All"]
    index = intervals.set_index(["group", "seed", "target", "metric"])

    def interval(group, target, metric, seed="mean"):
        row = index.loc[(group, seed, target, metric)]
        if not np.isfinite(row.auroc):
            return "—"
        precision = "+.4f" if target == DIFFERENCE or metric == ADDED else ".3f"
        return (
            f"{row.auroc:{precision}} ({row.low:{precision}} to {row.high:{precision}})"
        )

    lines = [
        "# Radiograph performance under two MRI definitions",
        "",
        (
            f"We refit the models for each target on the same {total.matched_knees:,} knees from "
            f"{total.matched_people:,} people. Size was positive in {total.matched_size_positive:,} "
            f"knees ({total.matched_size_positive / total.matched_knees:.1%}) and the stricter "
            f"target in {total.matched_dominant_positive:,} "
            f"({total.matched_dominant_positive / total.matched_knees:.1%}). "
            f"Of {total.knees:,} original knees, {total.dominant_unknown:,} had indeterminate "
            "composition status for the stricter endpoint and were excluded from both fits."
        ),
        "",
        (
            "Size requires MOAKS size grade ≥2 in any of ten tibiofemoral regions, including cysts. "
            "Predominantly noncystic also requires noncystic fraction grade 3 (above 66% of the lesion) "
            "in that same region. A confirmed qualifying region suffices. If no region qualifies and "
            "composition is missing for a region of size ≥2, the endpoint is unknown. "
            f"The stricter definition reclassifies {total.size_positive_dominant_negative:,} "
            "matched size positives as negatives. These grades do not establish pure edema."
        ),
        "",
        "## Held-out AUROCs averaged across three participant splits",
        "",
        "| Model | Size | Predominantly noncystic | Stricter minus size |",
        "|---|---:|---:|---:|",
    ]
    for label, m in (
        ("Clinical and radiographic grades (B)", "B"),
        ("Fine-tuned X-ray (T)", "T"),
        ("Grades, clinical and X-ray (U)", "U"),
        ("Added X-ray value (U minus B)", ADDED),
    ):
        values = [interval("All", t, m) for t in (*TARGETS, DIFFERENCE)]
        lines.append("| " + " | ".join([label, *values]) + " |")
    lines.extend(
        [
            "",
            (
                "The last column describes a change in the prediction target. The definitions change "
                "which knees form positive–negative pairs, so a higher AUROC cannot establish that "
                "the model improved. U minus B estimates incremental discrimination within a definition. "
                "B uses age, sex, BMI, KL and both joint-space narrowing grades."
            ),
            "",
            "## Combined model across subgroups",
            "",
            "| Group | Positive knees, size / stricter | Size U | Stricter U | Stricter U minus B |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for group in (WITHIN, "KL 2", "KL 0-2", "Symptomatic KL 0-2", "KL 0-1", PROJECTS):
        if group not in intervals.group.values:
            continue
        c = counts.loc["All" if group == WITHIN else group]
        positives = f"{c.matched_size_positive:,} / {c.matched_dominant_positive:,} of {c.matched_knees:,}"
        lines.append(
            f"| {group} | {positives} | {interval(group, 'size', 'U')} | "
            f"{interval(group, 'dominant', 'U')} | {interval(group, 'dominant', ADDED)} |"
        )
    project = counts.loc["Project 30"]
    lines.extend(
        [
            "",
            (
                "Within KL compares positive and negative knees sharing an identical KL grade. "
                "Each eligible pair has equal weight. Symptomatic denotes ipsilateral frequent screening symptoms. "
                f"Project 30 lacks composition scores. Its {project.size_positive:,} size-positive knees were "
                f"excluded from both fits, while its {project.matched_knees:,} size-negative knees remained. "
                "The projects 22 and 65 sensitivity excludes project 30 from evaluation only."
            ),
            "",
            (
                "Each knee received a held-out probability in each of three five-fold participant splits. "
                f"Parentheses show paired 95% percentile intervals from {draws:,} participant resamples per subgroup. "
                "Each draw keeps knees, definitions, models and splits together. We average AUROCs and differences "
                "across splits after ranking. These intervals condition on the fitted predictions and omit refitting "
                "uncertainty. The same participants contribute to all three evaluations. Results are exploratory. "
                "A dash denotes an undefined estimate."
            ),
            "",
            (
                "[Composition coverage](matched_counts.csv) · [Metrics by target and split](metrics.csv) · "
                "[AUROCs and paired differences](contrasts.csv) · [Fold metrics](outer_metrics.csv) · "
                "[Input digests](evaluation.json)"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def run(root):
    tables, info, hashes = load(root)
    scores, intervals, folds = evaluate(tables)
    metadata = {
        "inputs_sha256": hashes,
        "split_seeds": SEEDS,
        "bootstrap_seed": SEED,
        "draws": DRAWS,
    }
    files = {
        "matched_counts.csv": info.to_csv(index=False),
        "metrics.csv": scores.to_csv(index=False),
        "contrasts.csv": intervals.to_csv(index=False),
        "outer_metrics.csv": folds.to_csv(index=False),
        "evaluation.json": json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        "comparison.md": report(info, intervals, DRAWS),
    }
    publish(
        root,
        {f"outputs/dev04/{name}": content.encode() for name, content in files.items()},
    )
    print("Verified matched size and composition comparisons for", KNOWN, "knees.")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args().root)
