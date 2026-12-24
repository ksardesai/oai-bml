"""Whole tibiofemoral site-holdout metrics from frozen scores and existing cutoffs."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from . import combined_compare as stats
from . import combined_fit as ff
from . import multitask_audit as audit
from .crop_approval import digest
from .development import DRAWS, predict
from .development_folds import OUTER, SEED, publish, require
from .regional_compare import diagnostics

OUT = "outputs/manuscript01/data/"
PRE = "outputs/dev10/"
SRC = "private/dev10/whole/site/"
MODELS = ("whole", "fusion", "clinical", "clinical_whole", "clinical_fusion")
STANDALONE = MODELS[:3]
COUNTS = ["tp", "fp", "tn", "fn"]
RATES = ["sensitivity", "specificity", "ppv", "npv"]
CONTINUOUS = [
    "prevalence",
    "auroc",
    "average_precision",
    "brier",
    "calibration_intercept",
    "calibration_slope",
]


def calls(frame, cutoffs, check_saved):
    """Apply one threshold per outer fold. Stacks have no trained decision rules."""
    require(
        set(cutoffs) == set(STANDALONE) and set(frame.outer) == set(OUTER),
        "Unexpected operating model or test partition.",
    )
    result = frame.copy()
    for m, cuts in cutoffs.items():
        require(
            set(cuts) == set(OUTER)
            and all(np.isfinite(v) and 0 <= v <= 1 for v in cuts.values()),
            "Invalid cutoffs.",
        )
        out = frame[m].ge(frame.outer.map(cuts))
        if check_saved:
            require(
                out.equals(frame["call_" + m].astype(bool)), "Prediction call mismatch."
            )
        result["call_" + m] = out
    return result


def verified_inputs(root):
    """Verify source hashes, MRI labels, folds, saved calls and training-only thresholds."""
    tables, hashes = stats.load(root, "whole", ["site"])
    paired = {t: tab["site"] for t, tab in tables.items()}
    summary = json.loads(audit.read(root / (PRE + "whole/comparison.json")))
    require(
        hashes["site"] == summary["inputs"]["site"]
        and summary["seed"] == SEED
        and summary["bootstrap"] == DRAWS
        and all(
            digest(audit.read(root / k)) == v for k, v in summary["outputs"].items()
        ),
        "Changed site manifest, source estimates or bootstrap.",
    )
    meta = json.loads(audit.read(root / (PRE + "whole/site_models.json")))
    folds_raw = audit.read(root / (SRC + "folds.csv"))
    folds = audit.csv(folds_raw)
    audit.check_folds(folds)
    key = ["id", "side", "kl", "outer"]
    for d in paired.values():
        require(
            folds.loc[folds.scored, key].reset_index(drop=True).equals(d[key]),
            "Scored partition differs.",
        )
    cuts = {}
    for t in paired:
        states = json.loads(audit.read(root / (SRC + t + ".json")))
        cuts[t] = {
            "clinical": {i: states["clinical"][str(i)]["threshold"] for i in OUTER}
        }
    for m in ("fusion", "whole"):
        manifest = json.loads(audit.read(root / (PRE + "whole/site_" + m + ".json")))
        require(
            manifest["scores"] == meta["checkpoints"][m]
            and manifest["scores"] == digest(audit.read(root / (SRC + m + ".csv")))
            and manifest["folds"] == digest(folds_raw)
            and manifest["model"] == m
            and manifest["inputs"] == list(ff.inputs_for("whole", m))
            and [r["fold"] for r in manifest["replay"]] == list(OUTER),
            "Unknown image predictor or fold.",
        )
        for i in OUTER:
            stem = SRC + f"{m}_{i}"
            raw = audit.read(root / (stem + ".json"))
            book = json.loads(raw)
            held = audit.read(root / (stem + "_inner.csv"))
            require(
                manifest["replay"][i - 1]["manifest"] == digest(raw)
                and book["fold"] == i
                and book["inner_digest"] == digest(held)
                and all(manifest[k] == v for k, v in book["provenance"].items()),
                "Training manifest changed.",
            )
            inner = audit.csv(held)
            audit.check_inner(folds, inner, i)
            for t, d in paired.items():
                pos = d.loc[d.outer.ne(i), "positive"].to_numpy(bool)
                scores = predict(book["cal"][t], inner[[t]].to_numpy(float))
                cut = book["cut"][t]
                observed = np.sort(scores[pos])
                require(
                    len(observed) > 0
                    and np.isclose(
                        cut, observed[len(observed) // 10], rtol=1e-10, atol=1e-12
                    )
                    and (observed >= cut - 1e-12).mean() >= 0.90,
                    "Training operating point mismatch.",
                )
                cuts[t].setdefault(m, {})[i] = cut

    source = SRC + "all_size.csv"
    info = json.loads(audit.read(root / (PRE + "all_size_inputs.json")))[source]
    payload = audit.read(root / source)
    require(
        info["source"] == hashes["site"] and info["sha256"] == digest(payload),
        "All-size predictions changed.",
    )
    full = audit.csv(payload)
    full["project"] = full.project.astype(str)
    ref = ff.reference(root, "whole")
    keep = ref.dominant.notna()
    shared = ["id", "side", "kl", "project", "frequent"]
    cols = [*shared, "outer", "positive", "site", *MODELS]
    require(
        full[shared].equals(ref[shared])
        and full.positive.equals(ref["size"].astype(bool))
        and full[key].equals(folds.iloc[: len(ref)][key])
        and full.site.map(stats.CODES).equals(full.outer)
        and keep.equals(folds.scored.iloc[: len(full)])
        and full.loc[keep, cols].reset_index(drop=True).equals(paired["size"][cols])
        and full.loc[~keep, "positive"].all()
        and full.loc[~keep, "project"].eq("30").all()
        and int((~keep).sum()) == 99,
        "Mismatch in all-size evaluation.",
    )
    result = {("paired", t): calls(d, cuts[t], True) for t, d in paired.items()}
    result["all_size", "size"] = calls(full, cuts["size"], False)
    return result


def calibration(y, p, w):
    """Joint descriptive logistic intercept and slope per draw, via score equations."""
    x = logit(p)
    a = np.zeros(len(w))
    b = np.ones(len(w))
    for _ in range(20):
        q = expit(a[:, None] + b[:, None] * x)
        score = w * (y - q)
        u, v = score.sum(axis=1), score @ x
        info = w * q * (1 - q)
        ii, ij, jj = info.sum(axis=1), info @ x, info @ (x * x)
        det = ii * jj - ij * ij
        require(np.all(det > 0), "Undefined calibration in bootstrap sample.")
        if max(abs(u).max(), abs(v).max()) < 1e-8:
            return a, b
        a += (jj * u - ij * v) / det
        b += (ii * v - ij * u) / det
    raise ValueError("Diagnostic calibration equations did not converge.")


def evaluate(y, p, w, call=None):
    """One row per patient-cluster resample. Use whole tied blocks for both rankings."""
    require(
        np.isin(y, [0, 1]).all()
        and ((p > 0) & (p < 1)).all()
        and w.shape[1] == len(y)
        and (w >= 0).all(),
        "Invalid outcome, probability or weight.",
    )
    order = np.argsort(-p, kind="stable")
    start = np.r_[0, 1 + np.flatnonzero(np.diff(p[order]))]
    positive = np.add.reduceat(w[:, order] * y[order], start, axis=1)
    negative = np.add.reduceat(w[:, order] * (1 - y[order]), start, axis=1)
    pos, neg = positive.sum(1), negative.sum(1)
    require(((pos > 0) & (neg > 0)).all(), "Single-class evaluation.")
    cum_pos = positive.cumsum(1)
    total = cum_pos + negative.cumsum(1)
    precision = cum_pos / np.maximum(total, 1)
    a, b = calibration(y, p, w)
    out = {
        "prevalence": pos / (pos + neg),
        "auroc": ((cum_pos - 0.5 * positive) * negative).sum(1) / (pos * neg),
        "average_precision": (positive * precision).sum(1) / pos,
        "brier": (w @ ((p - y) ** 2)) / (pos + neg),
        "calibration_intercept": a,
        "calibration_slope": b,
    }
    if call is not None:
        require(np.isin(call, [0, 1]).all(), "Invalid binary calls.")
        tp = w @ (call * y)
        fp = w @ (call * (1 - y))
        tn, fn = neg - fp, pos - tp
        require(
            ((tp + fp) > 0).all() and ((tn + fn) > 0).all(),
            "Undefined predictive value.",
        )
        out.update(
            tp=tp,
            fp=fp,
            tn=tn,
            fn=fn,
            sensitivity=tp / pos,
            specificity=tn / neg,
            ppv=tp / (tp + fp),
            npv=tn / (tn + fn),
        )
    return out


def weights(ids, draws):
    people, idx = np.unique(ids, return_inverse=True)
    rng = np.random.default_rng(SEED)
    for j in range(0, draws, 64):
        rows = min(draws - j, 64)
        sample = rng.integers(len(people), size=(rows, len(people))) + np.arange(rows)[
            :, None
        ] * len(people)
        counts = np.bincount(sample.ravel(), minlength=len(people) * rows).reshape(
            rows, -1
        )
        yield counts[:, idx].astype(float)


def performance(frame, population, target, draws=DRAWS):
    rows = []
    y = frame.positive.to_numpy(int)
    for m in MODELS:
        p = frame[m].to_numpy(float)
        call = frame["call_" + m].to_numpy(int) if m in STANDALONE else None
        point = evaluate(y, p, np.ones((1, len(y))), call)
        check = diagnostics(frame, m)
        require(
            all(
                np.isclose(point[k][0], check[k], rtol=1e-8, atol=1e-8)
                for k in point
                if k not in COUNTS
            ),
            "Independent metric calculation differs.",
        )
        if call is not None:
            tn, fp, fn, tp = confusion_matrix(y, call, labels=[0, 1]).ravel()
            require(
                [point[k][0] for k in COUNTS] == [tp, fp, tn, fn],
                "Incorrect contingency table.",
            )
        rec = {
            "population": population,
            "target": target,
            "model": m,
            "scheme": "site",
            "people": frame.id.nunique(),
            "knees": len(frame),
            "positive": y.sum(),
            "positive_people": frame.loc[y.astype(bool), "id"].nunique(),
            "valid_draws": draws,
        }
        for k in COUNTS:
            rec[k] = int(point[k][0]) if call is not None else None
        samples = [evaluate(y, p, w, call) for w in weights(frame.id, draws)]
        for k in CONTINUOUS + RATES:
            if k not in point:
                rec[k] = rec[k + "_low"] = rec[k + "_high"] = np.nan
                continue
            values = np.concatenate([s[k] for s in samples])
            require(
                len(values) == draws and np.isfinite(values).all(),
                "Incomplete patient bootstrap.",
            )
            rec[k] = point[k][0]
            rec[k + "_low"], rec[k + "_high"] = np.percentile(values, [2.5, 97.5])
        rows.append(rec)
    return pd.DataFrame(rows).astype(dict.fromkeys(COUNTS, "Int64"))


def verify_estimates(root, table):
    path = root / PRE
    metrics = pd.read_csv(path / "whole/metrics.csv")
    site = metrics[metrics.scheme.eq("site") & metrics.group.eq("All")].set_index(
        ["target", "model"], verify_integrity=True
    )
    old = pd.read_csv(path / "whole/contrasts.csv")
    prior = old[old.scheme.eq("site") & old.group.eq("All")].set_index(
        ["target", "metric"], verify_integrity=True
    )
    more = pd.read_csv(path / "all_size.csv")
    full = more[more.scheme.eq("site") & more.region.eq("whole")].set_index(
        "metric", verify_integrity=True
    )
    for row in table.to_dict("records"):
        key = (row["target"], row["model"])
        if row["population"] == "paired":
            cols = ["people", "knees", "positive", *CONTINUOUS, *RATES]
            require(
                np.allclose(
                    [row[k] for k in cols],
                    site.loc[key, cols],
                    equal_nan=True,
                    rtol=1e-8,
                    atol=1e-8,
                ),
                "Point results disagree with original diagnostics.",
            )
            ref = prior.loc[key]
        else:
            ref = full.loc[row["model"]]
        require(
            np.allclose(
                [
                    row[k]
                    for k in [
                        "people",
                        "knees",
                        "positive",
                        "positive_people",
                        "valid_draws",
                        "auroc",
                        "auroc_low",
                        "auroc_high",
                    ]
                ],
                ref[
                    [
                        "people",
                        "knees",
                        "positive",
                        "positive_people",
                        "valid_draws",
                        "auroc",
                        "low",
                        "high",
                    ]
                ].to_numpy(float),
                rtol=1e-11,
                atol=1e-11,
            ),
            "AUROC, sample count or patient bootstrap differs from frozen comparison.",
        )


def run(root):
    inputs = verified_inputs(root)
    results = []
    for (population, t), d in inputs.items():
        results.append(performance(d, population, t))
        print("Computed whole-knee metrics", population, t, flush=True)
    table = pd.concat(results, ignore_index=True)
    verify_estimates(root, table)
    notes = """# Whole-knee performance at held-out OAI sites

Each row pools test predictions from the five held-out enrollment codes. In the paired analysis 1,917 knees had both outcomes known. MRI BML requires a size grade of at least 2 in any of ten tibiofemoral subregions. The predominantly noncystic proxy also requires a noncystic fraction above 66% in the same subregion.

The all-size analysis adds 99 BML-positive knees from project 30 with unknown composition. Their assigned test scores use the same frozen models with the same training cutoffs. This post hoc coverage analysis does not estimate performance after training on the additional MRI labels.

The standard image model (whole) and the four-crop model (fusion) use radiographs alone. The clinical benchmark uses age, sex, BMI, KL and both joint-space narrowing grades. The clinical_whole and clinical_fusion rows add the corresponding image logit to that benchmark.

The three standalone models have separate thresholds per training fold and outcome. A positive call requires a probability at or above the saved cutoff targeting at least 90% sensitivity on inner held-out training predictions. Achieved test sensitivity can differ. Saved image cutoffs were checked against the stored inner scores. The clinical cutoffs were read from the saved coefficients. All three rules reproduced the original paired test calls. The two stacked models had no saved operating points. Their counts and threshold-based measures are blank.

Average precision uses precision weighted by increases in recall. The Brier score is mean squared probability error. Calibration intercept and slope were estimated jointly by logistic regression on the logit of the test probability. These are descriptive checks. No prediction, threshold or fitted model was updated. Positive and negative predictive values reflect the prevalence in these selected cohorts.

The lower and upper limits are the 2.5th and 97.5th percentiles of 2,000 participant bootstrap samples. Both knees and all model scores remain together. Paired outcomes use identical participant draws. Intervals condition on the fitted models and observed OAI sites. No multiplicity adjustment was applied.

[Performance, counts and intervals](performance.csv)
"""
    publish(
        root,
        {
            OUT + "performance.csv": table.to_csv(index=False).encode(),
            OUT + "performance_notes.md": notes.encode(),
        },
    )
    print("Verified frozen estimates, operating rules and 2,000-draw intervals.")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    with threadpool_limits(limits=1):
        run(cli.parse_args().root)
