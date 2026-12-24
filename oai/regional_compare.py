"""Matched AUROCs across three patient splits and one enrollment site split."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from . import multitask_audit as audit
from . import regional_labels
from .compare_expanded import ranker
from .compare_images import calibration, matched_auc, metrics
from .crop_approval import digest
from .development import DRAWS
from .development_folds import SEED, publish, require
from .image_cohort import json_bytes
from .regional_fit import CODES, REGIONS, SCHEMES, TARGETS
from .regional_scores import COHORT, MODELS

CONTRASTS = (
    ("region", "whole"),
    ("clinical_region", "clinical"),
    ("clinical_whole", "clinical"),
    ("clinical_region", "clinical_whole"),
    ("region", "clinical"),
)
LABELS = (*MODELS, *(f"{a} minus {b}" for a, b in CONTRASTS))
REF = COHORT[:-1]
MEAN = "patient mean"
SHIFT = "site minus patient mean"
NAMES = {"size": "BML", "dominant": "BME proxy"}


def load(root, region, schemes=SCHEMES):
    ref = regional_labels.read(root, region)
    ref = ref[ref.dominant.notna()].reset_index(drop=True)
    tables = {t: {} for t in TARGETS}
    hashes = {}
    for s in schemes:
        name = f"{region}/{s}"
        doc = audit.read(root / f"outputs/dev08/{name}_models.json")
        info = json.loads(doc)
        require(
            info["region"] == region
            and info["scheme"] == s
            and info["records"] == len(ref),
            "Incompatible model report.",
        )
        hashes[s] = digest(doc)
        for t in TARGETS:
            buf = audit.read(root / f"private/dev08/{name}/{t}.csv")
            require(
                digest(buf) == info["predictions"][t]["table"],
                "Updated test predictions.",
            )
            d = audit.csv(buf)
            d["project"] = d.project.astype(str)
            require(
                d[["id", "side", "kl", "project"]].equals(
                    ref[["id", "side", "kl", "project"]]
                )
                and d.positive.equals(ref[t].astype(bool))
                and d.id.nunique() == info["people"]
                and np.array_equal(d.frequent.fillna(-1), ref.frequent.fillna(-1))
                and not d.duplicated(["id", "side"]).any()
                and d.groupby("id")[["outer", "site"]].nunique().eq(1).all().all()
                and set(d.site) == set(CODES)
                and set(d.outer) == set(CODES.values())
                and (s != "site" or d.site.map(CODES).equals(d.outer))
                and all(d[m].between(0, 1).all() for m in MODELS),
                "Test assignment or endpoint differs from reference.",
            )
            tables[t][s] = d
    return tables, hashes


def eligible(d):
    all_rows = np.ones(len(d), bool)
    projects = d.project.isin(["22", "65"])
    yield "All", all_rows, ()
    yield "Within KL", all_rows, ("kl",)
    yield "Within site", all_rows, ("site",)
    yield "Within site and KL", all_rows, ("site", "kl")
    yield "KL 0-1", d.kl.lt(2), ()
    yield "KL 0-2", d.kl.le(2), ()
    yield "Symptomatic KL 0-2", d.kl.le(2) & d.frequent.eq(1), ()
    yield "Projects 22 and 65", projects, ()
    yield "Projects 22 and 65 within KL", projects, ("kl",)
    for grade in range(5):
        yield f"KL {grade}", d.kl.eq(grade), ()
    for site in CODES:
        yield f"Site {site}", d.site.eq(site), ()


def estimates(values, schemes):
    change = np.stack(
        [
            values[:, :, MODELS.index(a)] - values[:, :, MODELS.index(b)]
            for a, b in CONTRASTS
        ],
        axis=2,
    )
    both = np.concatenate([values, change], axis=2)
    if tuple(schemes) != tuple(SCHEMES):
        return both
    mean = both[:, :-1, :].mean(axis=1, keepdims=True)
    return np.concatenate([both, mean, both[:, -1:, :] - mean], axis=1)


def bootstrap(tables, match, draws=DRAWS):
    """Resample the same patients across schemes and models. Count tied scores as half."""
    schemes = tuple(tables)
    first = tables[schemes[0]]
    require(
        all(first[REF].equals(d[REF]) for d in tables.values()),
        "Cross-split case mismatch.",
    )
    people, who = np.unique(first.id.to_numpy(), return_inverse=True)
    codes = (
        first.groupby(list(match), sort=True).ngroup().to_numpy()
        if match
        else np.zeros(len(first), int)
    )
    y = first.positive.to_numpy(int)
    pairs = sum(
        int(y[codes == k].sum()) * int((1 - y[codes == k]).sum())
        for k in np.unique(codes)
    )
    functions = []
    check = []
    for d in tables.values():
        for m in MODELS:
            p = d[m].to_numpy(float)
            functions.append(ranker(y, p, codes))
            if pairs:
                observed = (
                    matched_auc(y, p, codes)(np.ones(len(y)))
                    if match
                    else roc_auc_score(y, p)
                )
                check.append(observed)

    def score(weights):
        a = np.stack([f(weights) for f in functions], axis=1)
        return estimates(a.reshape(len(a), len(tables), len(MODELS)), schemes)

    point = score(np.ones((1, len(y))))[0]
    if pairs:
        require(
            np.allclose(
                point[: len(tables), : len(MODELS)].ravel(),
                check,
                atol=1e-12,
                rtol=1e-12,
            ),
            "AUROC did not reproduce.",
        )
    rng = np.random.default_rng(SEED)
    sims = np.full((draws, *point.shape), np.nan)
    if pairs:
        for offset in range(0, draws, 128):
            n = min(draws - offset, 128)
            samples = (
                rng.integers(len(people), size=(n, len(people)))
                + len(people) * np.arange(n)[:, None]
            )
            counts = np.bincount(samples.ravel(), minlength=n * len(people)).reshape(
                n, -1
            )
            sims[offset : offset + n] = score(counts[:, who])
    valid = sims[np.isfinite(sims).all(axis=(1, 2))]
    lo, hi = (
        np.percentile(valid, [2.5, 97.5], axis=0)
        if len(valid)
        else np.full((2, *point.shape), np.nan)
    )
    tags = (*schemes, MEAN, SHIFT) if schemes == tuple(SCHEMES) else schemes
    count = first.loc[first.positive, "id"].nunique()
    return [
        {
            "scheme": s,
            "metric": m,
            "positive": int(y.sum()),
            "knees": len(y),
            "people": len(people),
            "positive_people": count,
            "pairs": pairs,
            "valid_draws": len(valid),
            "auroc": point[i, j],
            "low": lo[i, j],
            "high": hi[i, j],
        }
        for i, s in enumerate(tags)
        for j, m in enumerate(LABELS)
    ]


def diagnostics(d, model):
    if "call_" + model in d:
        return metrics(d, model)
    y = d.positive.to_numpy(int)
    p = d[model].to_numpy(float)
    a, b = calibration(y, p)
    return {
        "model": model,
        "people": d.id.nunique(),
        "knees": len(d),
        "positive": int(y.sum()),
        "prevalence": y.mean(),
        "brier": np.mean((y - p) ** 2),
        "auroc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        "average_precision": average_precision_score(y, p) if y.sum() else np.nan,
        "calibration_intercept": a,
        "calibration_slope": b,
    }


def evaluate(tables, draws=DRAWS):
    rows = []
    perf = []
    first = next(iter(tables["size"].values()))
    for t, cohorts in tables.items():
        require(
            all(
                d[[k for k in REF if k != "positive"]].equals(
                    first[[k for k in REF if k != "positive"]]
                )
                for d in cohorts.values()
            ),
            "Outcome cohorts differ.",
        )
        for group, keep, matching in eligible(first):
            selected = {s: d.loc[keep] for s, d in cohorts.items()}
            if not keep.any():
                continue
            meta = {"target": t, "group": group}
            rows.extend({**meta, **u} for u in bootstrap(selected, matching, draws))
            if not matching:
                for scheme, d in selected.items():
                    for m in MODELS:
                        perf.append({**meta, "scheme": scheme, **diagnostics(d, m)})
    a, b = pd.DataFrame(rows), pd.DataFrame(perf)
    keys = ["target", "group", "scheme"]
    linked = b.merge(
        a.rename(columns={"metric": "model"}),
        on=[*keys, "model"],
        validate="one_to_one",
    )
    require(
        len(linked) == len(b)
        and np.allclose(linked.auroc_x, linked.auroc_y, equal_nan=True),
        "Independent performance summary mismatch.",
    )
    return a, b


def run(root, region):
    tables, hashes = load(root, region)
    scores, metrics_table = evaluate(tables)
    prefix = f"outputs/dev08/{region}/"
    files = {
        prefix + "contrasts.csv": scores.to_csv(index=False).encode(),
        prefix + "metrics.csv": metrics_table.to_csv(index=False).encode(),
    }
    summary = {
        "region": region,
        "schemes": list(SCHEMES),
        "bootstrap": DRAWS,
        "seed": SEED,
        "inputs": hashes,
        "outputs": {k: digest(v) for k, v in files.items()},
    }
    files[prefix + "comparison.json"] = json_bytes(summary)
    publish(root, files)
    print("Verified paired patient and site comparisons", region, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--regions", choices=REGIONS, nargs="+", default=list(REGIONS))
    a = cli.parse_args()
    with threadpool_limits(limits=1):
        for region in a.regions:
            run(a.root, region)
