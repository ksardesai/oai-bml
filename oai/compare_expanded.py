"""Paired evaluation of additional BU grades and held-out enrollment centers."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .compare_images import KEYS, WITHIN, matched_auc, metrics
from .development import DRAWS, weighted_auc
from .development_folds import SEED, publish, require
from .expanded_data import CODES, SCHEMES, TARGETS, datasets

MODELS = ("B", "E", "T", "U", "V")
CHANGES = (("E", "B"), ("V", "E"), ("V", "U"), ("U", "B"))
LABELS = (*MODELS, *(f"{a} minus {b}" for a, b in CHANGES))
RANDOM = "random mean"
SHIFT = "site minus random"
CENTER = "Within site"
MATCHING = {WITHIN: "kl", CENTER: "site"}
REF = [*KEYS, "site", "kl", "positive"]
HEADINGS = {"size": "BML", "matched": "Matched BML", "dominant": "BME proxy"}
ORDER = ("size", "matched", "dominant")


def align(d, predictions, scheme):
    """One canonical row per knee. Reconcile held-out assignment, outcome and side."""
    keys = [*REF, "outer"]
    require(
        scheme in SCHEMES
        and len(d) == len(predictions)
        and not d.duplicated(KEYS).any()
        and not predictions.duplicated(KEYS).any()
        and set(d.site) == set(CODES)
        and set(d.outer) == set(CODES.values())
        and d.groupby("id")[["site", "outer"]].nunique().eq(1).all().all()
        and predictions.positive.isin([0, 1]).all()
        and (scheme != "site" or d.outer.eq(d.site.map(CODES)).all()),
        "Unexpected center, participant assignment or prediction keys.",
    )
    cols = [*keys, *MODELS, *("call_" + m for m in MODELS)]
    scores = predictions[cols].copy()
    scores["positive"] = scores.positive.astype(bool)
    joined = d[keys].merge(scores, on=keys, validate="one_to_one")
    require(len(joined) == len(d), "Fold, center, grade or reference mismatch.")
    for m in MODELS:
        call = "call_" + m
        require(
            joined[m].between(0, 1).all() and joined[call].isin([0, 1]).all(),
            "Invalid probability or operating call.",
        )
        joined[call] = joined[call].astype(bool)
        for _, held in joined.groupby("outer"):
            yes = held[call]
            if yes.any() and not yes.all():
                require(
                    held.loc[yes, m].min() > held.loc[~yes, m].max(),
                    "Inconsistent operating calls within a test partition.",
                )
    return joined


def load(root, assignments, target):
    tables, hashes = {}, {}
    for scheme in SCHEMES:
        reference, _ = assignments[target, scheme]
        path = root / f"private/dev05/{target}/{scheme}/oof.csv"
        require(
            path.is_file()
            and not path.is_symlink()
            and not path.parent.is_symlink()
            and not path.parent.parent.is_symlink(),
            "Missing or unsafe prediction file.",
        )
        raw = path.read_bytes()
        scores = pd.read_csv(
            io.BytesIO(raw), dtype={"id": str}, float_precision="round_trip"
        )
        frame = align(reference, scores, scheme)
        hashes[scheme] = {
            "predictions_sha256": hashlib.sha256(raw).hexdigest(),
            "reference_sha256": hashlib.sha256(
                frame[[*REF, "outer"]].to_csv(index=False).encode()
            ).hexdigest(),
        }
        tables[scheme] = frame
    return tables, hashes


def strata(d):
    yield "All", d
    yield "KL 0-2", d[d.kl <= 2]
    yield "KL 0-1", d[d.kl <= 1]
    for k in range(5):
        yield f"KL {k}", d[d.kl == k]
    for site in CODES:
        yield f"Site {site}", d[d.site == site]
    for name in MATCHING:
        yield name, d


def ranker(y, p, strata_codes):
    """Precompute tie boundaries among negatives in the same stratum for each positive."""
    positive, negative, lo, hi, start, stop = [], [], [], [], [], []
    for code in np.unique(strata_codes):
        same = strata_codes == code
        ix = np.flatnonzero(same & (y == 1))
        jx = np.flatnonzero(same & (y == 0))
        if not len(ix) or not len(jx):
            continue
        jx = jx[np.argsort(p[jx], kind="stable")]
        base = len(negative)
        positive.extend(ix)
        negative.extend(jx)
        lo.extend(base + np.searchsorted(p[jx], p[ix], side="left"))
        hi.extend(base + np.searchsorted(p[jx], p[ix], side="right"))
        start.extend([base] * len(ix))
        stop.extend([base + len(jx)] * len(ix))
    pos, neg, left, right, a, b = (
        np.asarray(v, dtype=int) for v in (positive, negative, lo, hi, start, stop)
    )

    def evaluate(weights):
        # Prefix sums give weighted negative counts strictly below and at or below.
        prefix = np.empty((len(weights), len(neg) + 1), dtype=np.float64)
        prefix[:, 0] = 0
        np.cumsum(weights[:, neg], axis=1, out=prefix[:, 1:])
        w = weights[:, pos]
        offset = prefix[:, a]
        denom = (w * (prefix[:, b] - offset)).sum(axis=1)
        ranks = 0.5 * (prefix[:, left] + prefix[:, right]) - offset
        numer = (w * ranks).sum(axis=1)
        return np.divide(numer, denom, out=np.full(len(w), np.nan), where=denom > 0)

    return evaluate


def bootstrap(tables, draws=DRAWS, within=None, chunk=128):
    """Shared participant multiplicities across five models and four validation schemes."""
    first = tables["site"]
    require(
        all(tables[s][REF].equals(first[REF]) for s in SCHEMES)
        and SCHEMES[-1] == "site"
        and len(SCHEMES) == 4,
        "Inconsistent cohort or ordering across validation schemes.",
    )
    y = first.positive.to_numpy(int)
    ids, person = np.unique(first.id, return_inverse=True)
    codes = first[within].to_numpy() if within else np.zeros(len(y))
    functions, checks = [], []
    for scheme in SCHEMES:
        for model in MODELS:
            p = tables[scheme][model].to_numpy()
            functions.append(ranker(y, p, codes))
            scorer = matched_auc(y, p, codes) if within else weighted_auc(y, p)
            checks.append(scorer(np.ones(len(y))))

    def estimates(w):
        auc = np.stack([fn(w) for fn in functions], axis=1)
        auc = auc.reshape(len(w), len(SCHEMES), len(MODELS))
        delta = np.stack(
            [
                auc[:, :, MODELS.index(a)] - auc[:, :, MODELS.index(b)]
                for a, b in CHANGES
            ],
            axis=2,
        )
        paired = np.concatenate((auc, delta), axis=2)
        mean = paired[:, :-1].mean(axis=1, keepdims=True)
        return np.concatenate((paired, mean, paired[:, -1:] - mean), axis=1)

    point = estimates(np.ones((1, len(y))))[0]
    require(
        np.allclose(
            point[: len(SCHEMES), : len(MODELS)].ravel(),
            checks,
            equal_nan=True,
            rtol=1e-12,
            atol=1e-12,
        ),
        "Tied rank and independent AUROC calculation disagree.",
    )
    runs = np.full((draws, *point.shape), np.nan)
    rng = np.random.default_rng(SEED)
    if np.isfinite(point).all():
        for begin in range(0, draws, chunk):
            n = min(chunk, draws - begin)
            sample = rng.integers(len(ids), size=(n, len(ids)))
            sample += len(ids) * np.arange(n)[:, None]
            counts = np.bincount(sample.ravel(), minlength=n * len(ids)).reshape(n, -1)
            runs[begin : begin + n] = estimates(counts[:, person])
    valid = runs[np.isfinite(runs).all(axis=(1, 2))]
    lo, hi = (
        np.percentile(valid, [2.5, 97.5], axis=0)
        if len(valid)
        else np.full((2, *point.shape), np.nan)
    )
    pairs = sum(
        int(y[codes == c].sum()) * int((1 - y[codes == c]).sum())
        for c in np.unique(codes)
    )
    return [
        {
            "scheme": scheme,
            "metric": label,
            "people": len(ids),
            "knees": len(y),
            "positive": int(y.sum()),
            "pairs": pairs,
            "auroc": point[i, k],
            "low": lo[i, k],
            "high": hi[i, k],
            "valid_draws": len(valid),
        }
        for i, scheme in enumerate((*SCHEMES, RANDOM, SHIFT))
        for k, label in enumerate(LABELS)
    ]


def evaluate(tables, draws=DRAWS):
    scores, intervals = [], []
    for name, data in strata(tables["site"]):
        if data.empty:
            continue
        subset = {k: t.loc[data.index] for k, t in tables.items()}
        for result in bootstrap(subset, draws, within=MATCHING.get(name)):
            intervals.append({"group": name, **result})
            scheme, model = result["scheme"], result["metric"]
            if name in MATCHING or scheme not in SCHEMES or model not in MODELS:
                continue
            row = metrics(subset[scheme], model)
            require(
                np.isclose(result["auroc"], row["auroc"], equal_nan=True),
                "Subgroup AUROC disagrees with independent evaluation.",
            )
            scores.append({"group": name, "scheme": scheme, **row})
    outer = [
        {"scheme": s, "outer": fold, **metrics(d, m)}
        for s in SCHEMES
        for fold, d in tables[s].groupby("outer")
        for m in MODELS
    ]
    return pd.DataFrame(scores), pd.DataFrame(intervals), pd.DataFrame(outer)


def report(intervals, draws):
    index = intervals.set_index(["target", "group", "scheme", "metric"])
    chosen = [t for t in ORDER if t in intervals.target.unique()]

    def fmt(number, spec=".3f"):
        return format(number, spec) if np.isfinite(number) else "—"

    def estimate(target, group, scheme, key, ci=False):
        if (target, group, scheme, key) not in index.index:
            return "—"
        row = index.loc[(target, group, scheme, key)]
        spec = "+.4f" if scheme == SHIFT or key not in MODELS else ".3f"
        value = fmt(row.auroc, spec)
        if not ci or value == "—":
            return value
        return f"{value} ({fmt(row.low, spec)} to {fmt(row.high, spec)})"

    def table(fields):
        return "| " + " | ".join(fields) + " |"

    lines = [
        "# Additional radiographic grades and held-out OAI enrollment sites",
        "",
        (
            "B uses age, sex, BMI, KL and both joint-space narrowing grades. E adds 12 grades for "
            "osteophytes, sclerosis and cysts in the medial and lateral tibia and femur. T uses a "
            "fine-tuned radiograph model alone. U adds the image score to B and V adds it to E."
        ),
        "",
        (
            "BML requires MOAKS size ≥2 in a tibiofemoral region, including cysts. The BME proxy "
            "also requires noncystic fraction grade 3 in the same region. It cannot establish pure edema. "
            "Matched BML uses the size definition on the knees with known proxy status. "
            "Models are compared on identical complete cases within each target. Missing extra grades "
            "restrict representation of KL 0–1 knees. Grade availability may reflect follow-up."
        ),
        "",
        "## Held-out AUROC",
        "",
        "| Target | Positive / knees | Validation | B | E | T | U | V |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    schemes = ((RANDOM, "Patient splits"), ("site", "Held-out sites"))
    for target in chosen:
        total = index.loc[(target, "All", "site", "B")]
        for scheme, text in schemes:
            lines.append(
                table(
                    [
                        HEADINGS[target],
                        f"{int(total.positive):,} / {int(total.knees):,}",
                        text,
                        *(estimate(target, "All", scheme, m) for m in MODELS),
                    ]
                )
            )
    lines.extend(
        [
            "",
            "## Paired AUROC changes and 95% intervals",
            "",
            "| Target | Validation | Extra grades (E − B) | X-ray beyond E (V − E) | Extra grades beyond U (V − U) | X-ray beyond B (U − B) |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for target in chosen:
        for scheme, text in schemes:
            lines.append(
                table(
                    [
                        HEADINGS[target],
                        text,
                        *(
                            estimate(target, "All", scheme, f"{a} minus {b}", True)
                            for a, b in CHANGES
                        ),
                    ]
                )
            )
    lines.extend(
        [
            "",
            "## Performance across sites and grades",
            "",
            "| Target | Site minus patient splits, E | Site minus patient splits, V | Within-site V | Within-KL V | KL 2 V − E | KL 0–2 V − E |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for target in chosen:
        lines.append(
            table(
                [
                    HEADINGS[target],
                    *(estimate(target, "All", SHIFT, m, True) for m in ("E", "V")),
                    *(estimate(target, g, "site", "V") for g in (CENTER, WITHIN)),
                    *(
                        estimate(target, g, "site", "V minus E", True)
                        for g in ("KL 2", "KL 0-2")
                    ),
                ]
            )
        )
    lines.extend(
        [
            "",
            (
                "The last four columns use held-out sites. Within-site and within-KL AUROCs compare "
                "positive and negative knees in the same center or grade, weighted by the number of "
                "eligible pairs. Pooled AUROC also includes pairs from different centers."
            ),
            "",
            "| Enrollment code | "
            + " | ".join(f"{HEADINGS[t]} E / V" for t in chosen)
            + " |",
            "|---|" + "---:|" * len(chosen),
        ]
    )
    for site in CODES:
        lines.append(
            table(
                [
                    site,
                    *(
                        " / ".join(
                            estimate(t, f"Site {site}", "site", m) for m in ("E", "V")
                        )
                        for t in chosen
                    ),
                ]
            )
        )
    lines.extend(
        [
            "",
            (
                "Patient splits average AUROCs from three grouped five-fold assignments after ranking. "
                "Site validation pools predictions from holding out each enrollment code in turn. "
                "The V00SITE codes do not establish independent geographic sites. Both evaluations are internal to OAI. The same participants contribute to all comparisons "
                "within a target. Site differences can reflect case mix and training composition."
            ),
            "",
            (
                f"Intervals use {draws:,} paired participant bootstrap resamples per subgroup. "
                "Each draw keeps both knees, model scores and split predictions together. "
                "Intervals condition on fitted predictions and sampled sites. They omit refitting and "
                "variation from sampling new centers. Sparse strata may be imprecise. A dash marks "
                "an undefined estimate."
            ),
            "",
            (
                "[AUROCs, changes and intervals](contrasts.csv) · [Subgroup metrics](metrics.csv) · "
                "[Outer folds](outer_metrics.csv) · [Evaluation settings](evaluation.json)"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def run(root, target=None):
    _, assignments = datasets(root)
    selected = TARGETS if target is None else (target,)
    outputs = {"metrics.csv": [], "contrasts.csv": [], "outer_metrics.csv": []}
    hashes = {}
    for name in selected:
        tables, hashes[name] = load(root, assignments, name)
        scores = evaluate(tables)
        for frames, data in zip(outputs.values(), scores, strict=True):
            frames.append(data.assign(target=name))
        print("Verified paired grades and site comparisons for", name, flush=True)
    combined = {k: pd.concat(v, ignore_index=True) for k, v in outputs.items()}
    metadata = {
        "predictions": hashes,
        "bootstrap_seed": SEED,
        "draws": DRAWS,
        "schemes": SCHEMES,
        "targets": selected,
    }
    files = {k: f.to_csv(index=False) for k, f in combined.items()}
    files["comparison.md"] = report(combined["contrasts.csv"], DRAWS)
    files["evaluation.json"] = json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    prefix = "outputs/dev05/" + (target + "/" if target else "")
    publish(root, {prefix + k: v.encode() for k, v in files.items()})


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--target", choices=TARGETS)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.root, args.target)
