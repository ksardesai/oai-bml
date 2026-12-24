"""Paired evaluation of medial feature fusion on frozen test knees and site holdouts."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from . import multitask_audit as audit
from . import regional_compare as previous
from . import regional_fit, regional_labels
from .compare_expanded import ranker
from .compare_images import matched_auc
from .crop_approval import digest
from .development import DRAWS
from .development_folds import SEED, publish, require
from .image_cohort import json_bytes
from .regional_fit import CODES, SCHEMES, TARGETS
from .regional_scores import COHORT

MEAN, SHIFT, NAMES = previous.MEAN, previous.SHIFT, previous.NAMES
REGIONS = ("mt", "mf", "joint")
SINGLE = ("single", "fusion", "whole", "clinical", "clinical_single", "clinical_fusion")
JOINT = ("tibia", "femur", "fusion", "clinical", "clinical_fusion")
MODELS = {"mt": SINGLE, "mf": SINGLE, "joint": JOINT}
BASE = (
    ("fusion", "single"),
    ("fusion", "whole"),
    ("clinical_fusion", "clinical"),
    ("clinical_fusion", "clinical_single"),
    ("clinical_single", "clinical"),
    ("fusion", "clinical"),
)
CONTRASTS = {
    "mt": BASE,
    "mf": BASE,
    "joint": (
        ("fusion", "tibia"),
        ("fusion", "femur"),
        ("clinical_fusion", "clinical"),
        ("fusion", "clinical"),
    ),
}
LABELS = {
    r: (*MODELS[r], *(f"{a} minus {b}" for a, b in CONTRASTS[r])) for r in REGIONS
}
PRIOR = {
    "single": "region",
    "whole": "whole",
    "clinical": "clinical",
    "clinical_single": "clinical_region",
}
KEYS = ["id", "side"]


def reference(root, region):
    require(region in REGIONS, "Unknown prediction target.")
    if region == "joint":
        from . import medial_joint

        ref = medial_joint.read(root)
    else:
        ref = regional_labels.read(root, region)
    return ref[ref.dominant.notna()].reset_index(drop=True)


def check_scores(d, ref, region, scheme, t, assignment):
    """Verify test keys and calls, including participant and film grouping by design."""
    models = MODELS[region]
    calls = ["call_" + m for m in models if not m.startswith("clinical_")]
    require(
        set(d.columns) == {*COHORT, *models, *calls}
        and not d.duplicated(KEYS).any()
        and d.positive.isin([0, 1]).all()
        and d[calls].isin([0, 1]).all().all()
        and all(
            pd.api.types.is_numeric_dtype(d[m]) and d[m].between(0, 1).all()
            for m in models
        ),
        "Missing, repeated or invalid model scores or calls.",
    )
    d["project"] = d.project.astype(str)
    d["positive"] = d.positive.astype(bool)
    d[calls] = d[calls].astype(bool)
    keys = [*KEYS, "kl", "project"]
    require(
        d[keys].equals(ref[keys])
        and d.positive.equals(ref[t].astype(bool))
        and np.array_equal(
            d.frequent.to_numpy(float), ref.frequent.to_numpy(float), equal_nan=True
        )
        and d[[*KEYS, "site", "outer"]].equals(assignment)
        and d.groupby("id")[["site", "outer"]].nunique().eq(1).all().all()
        and (scheme != "site" or d.site.map(CODES).equals(d.outer)),
        "A held-out knee, site, endpoint or patient assignment has changed.",
    )
    # Calibrated standalone models threshold at a training-selected probability in each fold.
    for _, part in d.groupby("outer"):
        for key in calls:
            yes = part[key]
            m = key.removeprefix("call_")
            if yes.any() and not yes.all():
                require(
                    part.loc[yes, m].min() > part.loc[~yes, m].max(),
                    "Inconsistent calls in a test fold.",
                )


def check_prior(d, prior):
    require(
        d[COHORT].equals(prior[COHORT]), "Original regional test population changed."
    )
    for m, k in PRIOR.items():
        require(
            np.allclose(d[m], prior[k], rtol=1e-10, atol=1e-12),
            "Original comparator scores differ.",
        )
        if not m.startswith("clinical_"):
            require(
                np.array_equal(d["call_" + m], prior["call_" + k]),
                "Original comparator calls differ.",
            )


def load(root, region, schemes=SCHEMES):
    ref = reference(root, region)
    base = regional_fit.checked_data(root)
    old, old_hashes = (
        previous.load(root, region, schemes) if region != "joint" else (None, None)
    )
    tables = {t: {} for t in TARGETS}
    hashes = {}
    for scheme in schemes:
        folds = regional_fit.assignments(root, base, scheme)
        require(base[KEYS].equals(folds[KEYS]), "Original partition order changed.")
        assignment = ref[KEYS].merge(
            base[[*KEYS, "site"]].assign(outer=folds.outer),
            how="left",
            on=KEYS,
            validate="one_to_one",
            sort=False,
        )
        name = f"{region}/{scheme}"
        doc = audit.read(root / f"outputs/dev09/{name}_models.json")
        info = json.loads(doc)
        require(
            info["region"] == region
            and info["scheme"] == scheme
            and info["records"] == len(ref)
            and info["people"] == ref.id.nunique(),
            "Incorrect prediction manifest.",
        )
        if old is not None:
            require(
                info["comparators"] == old_hashes[scheme],
                "Original comparator manifest changed.",
            )
        hashes[scheme] = digest(doc)
        for t in TARGETS:
            raw = audit.read(root / f"private/dev09/{name}/{t}.csv")
            require(
                digest(raw) == info["predictions"][t]["table"], "Changed predictions."
            )
            require(
                digest(audit.read(root / f"private/dev09/{name}/{t}.json"))
                == info["predictions"][t]["models"],
                "Clinical model artifact changed.",
            )
            d = audit.csv(raw)
            check_scores(d, ref, region, scheme, t, assignment)
            if old is not None:
                check_prior(d, old[t][scheme])
            tables[t][scheme] = d
    return tables, hashes


def estimates(a, region, schemes):
    """Form differences within a draw and average the three patient-split AUROCs."""
    models = MODELS[region]
    deltas = np.stack(
        [
            a[:, :, models.index(left)] - a[:, :, models.index(right)]
            for left, right in CONTRASTS[region]
        ],
        axis=2,
    )
    out = np.concatenate([a, deltas], axis=2)
    if schemes != tuple(SCHEMES):
        return out
    require(
        schemes[-1] == "site" and len(schemes) == 4,
        "Unexpected patient and site scheme ordering.",
    )
    mean = out[:, :-1].mean(axis=1, keepdims=True)
    return np.concatenate([out, mean, out[:, -1:] - mean], axis=1)


def bootstrap(tables, region, match=(), draws=DRAWS):
    """Use one participant resample per draw across all model fields and schemes."""
    schemes = tuple(s for s in SCHEMES if s in tables)
    require(
        schemes and len(schemes) == len(tables) and draws > 0,
        "Invalid evaluation schemes or draws.",
    )
    models = MODELS[region]
    first = tables[schemes[0]]
    require(
        len(first) > 0
        and all(d[previous.REF].equals(first[previous.REF]) for d in tables.values()),
        "Cross-split case or outcome mismatch.",
    )
    people, who = np.unique(first.id.to_numpy(), return_inverse=True)
    codes = (
        first.groupby(list(match), sort=True).ngroup().to_numpy()
        if match
        else np.zeros(len(first), int)
    )
    y = first.positive.to_numpy(int)
    pairs = sum(
        int(y[codes == c].sum()) * int((1 - y[codes == c]).sum())
        for c in np.unique(codes)
    )
    scorers = []
    check = []
    for s in schemes:
        for m in models:
            pred = tables[s][m].to_numpy(float)
            scorers.append(ranker(y, pred, codes))
            if pairs:
                check.append(
                    matched_auc(y, pred, codes)(np.ones(len(y)))
                    if match
                    else roc_auc_score(y, pred)
                )

    def score(w):
        values = np.stack([f(w) for f in scorers], axis=1).reshape(
            len(w), len(schemes), len(models)
        )
        return estimates(values, region, schemes)

    point = score(np.ones((1, len(y))))[0]
    samples = np.full((draws, *point.shape), np.nan)
    if pairs:
        require(
            np.allclose(
                point[: len(schemes), : len(models)].ravel(),
                check,
                rtol=1e-12,
                atol=1e-12,
            ),
            "Held-out AUROC failed independent ranking check.",
        )
        rng = np.random.default_rng(SEED)
        for off in range(0, draws, 128):
            n = min(128, draws - off)
            idx = (
                rng.integers(len(people), size=(n, len(people)))
                + len(people) * np.arange(n)[:, None]
            )
            count = np.bincount(idx.ravel(), minlength=n * len(people)).reshape(n, -1)
            samples[off : off + n] = score(count[:, who])
    # If a sparse draw lacks admissible pairs, its AUROC is undefined for every model.
    valid = samples[np.isfinite(samples).all(axis=(1, 2))]
    lo, hi = (
        np.percentile(valid, [2.5, 97.5], axis=0)
        if len(valid)
        else np.full((2, *point.shape), np.nan)
    )
    tags = (*schemes, MEAN, SHIFT) if schemes == tuple(SCHEMES) else schemes
    positive_people = first.loc[first.positive.astype(bool), "id"].nunique()
    return [
        {
            "scheme": s,
            "metric": m,
            "positive": int(y.sum()),
            "knees": len(y),
            "people": len(people),
            "positive_people": positive_people,
            "pairs": pairs,
            "valid_draws": len(valid),
            "auroc": point[i, j],
            "low": lo[i, j],
            "high": hi[i, j],
        }
        for i, s in enumerate(tags)
        for j, m in enumerate(LABELS[region])
    ]


def evaluate(tables, region, draws=DRAWS):
    require(
        set(tables) == set(TARGETS) and set(tables["size"]) == set(tables["dominant"]),
        "Incompatible outcome tables.",
    )
    rows, perf = [], []
    keys = [k for k in COHORT if k != "positive"]
    first = next(iter(tables["size"].values()))
    for s, d in tables["size"].items():
        second = tables["dominant"][s]
        require(
            d[keys].equals(second[keys]) and d.positive.ge(second.positive).all(),
            "Paired cohorts, outcomes or folds disagree.",
        )
    for t in TARGETS:
        for group, mask, match in previous.eligible(first):
            if not mask.any():
                continue
            selected = {s: d.loc[mask] for s, d in tables[t].items()}
            tag = {"target": t, "group": group}
            rows.extend({**tag, **r} for r in bootstrap(selected, region, match, draws))
            if not match:
                for s, d in selected.items():
                    perf.extend(
                        {**tag, "scheme": s, **previous.diagnostics(d, m)}
                        for m in MODELS[region]
                    )
    a, b = pd.DataFrame(rows), pd.DataFrame(perf)
    joined = b.merge(
        a.rename(columns={"metric": "model"}),
        on=["target", "scheme", "group", "model"],
        validate="one_to_one",
    )
    require(
        len(joined) == len(b)
        and np.allclose(joined.auroc_x, joined.auroc_y, equal_nan=True),
        "Independent operating metrics disagree.",
    )
    return a, b


def run(root, region):
    tables, hashes = load(root, region)
    scores, metrics = evaluate(tables, region)
    prefix = f"outputs/dev09/{region}/"
    files = {
        prefix + "contrasts.csv": scores.to_csv(index=False).encode(),
        prefix + "metrics.csv": metrics.to_csv(index=False).encode(),
    }
    settings = {
        "region": region,
        "schemes": list(SCHEMES),
        "bootstrap": DRAWS,
        "seed": SEED,
        "models": MODELS[region],
        "labels": LABELS[region],
        "inputs": hashes,
        "outputs": {k: digest(v) for k, v in files.items()},
    }
    files[prefix + "comparison.json"] = json_bytes(settings)
    publish(root, files)
    print("Verified paired medial feature comparisons", region, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--regions", choices=REGIONS, nargs="+", default=list(REGIONS))
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        for region in args.regions:
            run(args.root, region)
