"""Evaluate the two heads against the same MRI outcome among BML-positive knees."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from . import combined_compare as stats
from .compare_expanded import ranker
from .development import DRAWS
from .development_folds import SEED, publish, require
from .image_cohort import json_bytes
from .regional_scores import COHORT

METRICS = ("BML score", "BME proxy score", "Proxy minus BML score")
OUT = "outputs/dev10/"


def restrict(size, proxy):
    common = [k for k in COHORT if k != "positive"]
    require(
        size[common].equals(proxy[common])
        and not proxy.duplicated(["id", "side"]).any()
        and size.positive.isin([0, 1]).all()
        and proxy.positive.isin([0, 1]).all()
        and (size.positive >= proxy.positive).all(),
        "Different knees, grades, assignments or nested labels.",
    )
    select = size.positive.astype(bool)
    result = proxy[COHORT].loc[select].copy()
    result["size"] = size.loc[select, "fusion"]
    result["dominant"] = proxy.loc[select, "fusion"]
    require(
        result.positive.nunique() == 2
        and result["size"].between(0, 1).all()
        and result.dominant.between(0, 1).all(),
        "Both composition classes and both scores required.",
    )
    return result.reset_index(drop=True)


def compare(tables, draws=DRAWS):
    schemes = tuple(s for s in stats.SCHEMES if s in tables["size"])
    require(
        schemes in [("site",), tuple(stats.SCHEMES)]
        and set(tables["size"]) == set(tables["dominant"]) == set(schemes),
        "Expected site or complete comparison.",
    )
    data = [restrict(tables["size"][s], tables["dominant"][s]) for s in schemes]
    first = data[0]
    require(
        all(first[stats.previous.REF].equals(x[stats.previous.REF]) for x in data),
        "Eligible knees or case status differ across patient splits.",
    )
    people, indices = np.unique(first.id.to_numpy(), return_inverse=True)
    y = first.positive.to_numpy(int)
    scores = [d[k].to_numpy(float) for d in data for k in ("size", "dominant")]
    fns = [ranker(y, p, np.zeros(len(y), int)) for p in scores]

    def evaluate(w):
        v = np.stack([fn(w) for fn in fns], axis=1).reshape(len(w), len(schemes), 2)
        if len(schemes) > 1:
            v = np.concatenate([v, v[:, :-1].mean(axis=1, keepdims=True)], axis=1)
        return np.concatenate([v, v[:, :, 1:] - v[:, :, :1]], axis=2)

    point = evaluate(np.ones((1, len(y))))[0]
    require(
        np.allclose(
            point[: len(schemes), :2].ravel(), [roc_auc_score(y, p) for p in scores]
        ),
        "Independent composition rankings disagree.",
    )
    rng = np.random.default_rng(SEED)

    def draw():
        m = len(people)
        return np.bincount(rng.integers(m, size=m), minlength=m)[indices]

    boot = evaluate(np.stack([draw() for _ in range(draws)]))
    valid = boot[np.isfinite(boot).all(axis=(1, 2))]
    require(len(valid) > 0, "No valid patient resamples.")
    low, high = np.percentile(valid, [2.5, 97.5], axis=0)
    tags = schemes if len(schemes) == 1 else (*schemes, stats.MEAN)
    return pd.DataFrame(
        [
            {
                "scheme": s,
                "metric": k,
                "knees": len(y),
                "people": len(people),
                "positive": int(y.sum()),
                "negative": int(len(y) - y.sum()),
                "valid_draws": len(valid),
                "auroc": point[i, j],
                "low": low[i, j],
                "high": high[i, j],
            }
            for i, s in enumerate(tags)
            for j, k in enumerate(METRICS)
        ]
    )


def report(frame):
    lines = [
        "# Recognizing predominantly noncystic lesions among BML-positive knees",
        "",
        "This exploratory analysis asks whether the X-ray model can distinguish MRI composition among knees that already have a MOAKS size grade of 2 or 3. It uses the lateral two-crop model and the four-crop whole-knee model. Both scores in each row are evaluated against the same noncystic outcome in the same held-out knees.",
        "",
        "Positive knees have at least one qualifying lesion with noncystic fraction above 66% in that subregion. Controls have a qualifying lesion but none meeting that composition threshold. Smaller lesions may be present. Unknown composition is excluded. A positive knee may also have a cystic component.",
        "",
        "| Target | Validation | Proxy positive / all BML | BML score | BME proxy score (95% interval) | Proxy minus BML score (95% interval) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r, label in [("lateral", "Lateral"), ("whole", "Tibiofemoral")]:
        for s, title in [
            ("site", "Held-out sites"),
            (stats.MEAN, "Mean patient splits"),
        ]:
            rows = frame[frame.region.eq(r) & frame.scheme.eq(s)].set_index("metric")
            a, b, d = [rows.loc[k] for k in METRICS]
            lines.append(
                f"| {label} | {title} | {b.positive:.0f} / {b.knees:.0f} | {a.auroc:.3f} | {b.auroc:.3f} ({b.low:.3f} to {b.high:.3f}) | {d.auroc:+.4f} ({d.low:+.4f} to {d.high:+.4f}) |"
            )
    lines.extend(
        [
            "",
            "The general BML score is included as a comparator for composition. The main detection analysis also includes knees without sizable BMLs, so its AUROCs address a different question. MRI determines eligibility for this subgroup. Differences in lesion size, number, site and radiographic severity may still contribute to discrimination.",
            "",
            "No model was refit. The paired intervals resample participants 2,000 times, preserve both knees, and condition on the fitted scores. The three patient splits reuse the same population. Results are exploratory and unadjusted for multiple comparisons.",
            "",
            "[All splits and intervals](composition.csv) · [Primary comparison](comparison.md)",
            "",
        ]
    )
    return "\n".join(lines)


def run(root):
    results = []
    provenance = {}
    for r in stats.REGIONS:
        data, provenance[r] = stats.load(root, r)
        results.append(compare(data).assign(region=r))
    df = pd.concat(results, ignore_index=True)
    publish(
        root,
        {
            OUT + "composition.csv": df.to_csv(index=False).encode(),
            OUT + "composition.md": report(df).encode(),
            OUT + "composition_inputs.json": json_bytes(provenance),
        },
    )
    print("Verified both scores against the same conditional composition reference.")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(cli.parse_args().root)
