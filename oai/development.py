"""Exploratory nested development. No changes to the primary cohort or final audit."""

import argparse
import hashlib
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from threadpoolctl import threadpool_limits

from .development_folds import INNER, OUTER, SEED, load, publish, require, split, verify

ALPHAS = (100.0, 10.0, 1.0, 0.1, 0.01)
GRADES = {"kl": 5, "jsn_m": 4, "jsn_l": 4}
DRAWS = 2000


def development_data(root):
    frozen = load(root)
    assigned = pd.read_csv(root / "private/dev01/folds.csv", dtype={"id": str})
    verify(frozen, assigned)
    require(assigned.equals(split(frozen)), "Frozen assignments changed.")
    covars = pd.read_csv(
        root / "private/baseline04/paired.csv",
        dtype={"id": str},
        usecols=["id", "side", "age", "bmi", "sex", "frequent"],
    )
    d = frozen.merge(covars, on=["id", "side"], how="left", validate="one_to_one")
    require(
        d.sex.isin(["F", "M"]).all()
        and d.age.gt(0).all()
        and d.bmi.dropna().gt(0).all(),
        "Check clinical coding.",
    )
    return d.merge(assigned, on=["id", "side"], validate="one_to_one")


def features(d, model):
    require(model in ("A", "B"), "Unexpected feature set.")
    x = d[["age", "bmi"]].astype(float).copy()
    x["sex_M"] = d.sex.eq("M").astype(float)
    if model == "B":
        for k, levels in GRADES.items():
            for g in range(levels):
                x[f"{k}_{g}"] = d[k].eq(g).astype(float)
    return x


def fit(x, y, alpha, continuous=2):
    """Only the age/BMI columns are standardized. Other columns are indicators."""
    median = np.nanmedian(x, axis=0)
    arr = np.where(np.isnan(x), median, x)
    shift = np.zeros(arr.shape[1])
    scale = np.ones(arr.shape[1])
    shift[:continuous] = arr[:, :continuous].mean(axis=0)
    scale[:continuous] = arr[:, :continuous].std(axis=0)
    scale[scale == 0] = 1
    require(np.isfinite(arr).all() and len(np.unique(y)) == 2, "Invalid training data.")
    model = LogisticRegression(
        alpha=alpha, solver="lbfgs", max_iter=1500, tol=1e-8, random_state=SEED
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit((arr - shift) / scale, y)
    state = {
        "alpha": float(alpha),
        "median": median.tolist(),
        "center": shift.tolist(),
        "scale": scale.tolist(),
        "coef": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
    }
    require(
        np.allclose(
            predict(state, x), model.predict_proba((arr - shift) / scale)[:, 1]
        ),
        "Portable coefficients do not match.",
    )
    return state


def predict(state, x):
    z = (np.where(np.isnan(x), state["median"], x) - state["center"]) / state["scale"]
    return expit(z @ state["coef"] + state["intercept"])


def nested(d, model):
    design = features(d, model)
    x = design.to_numpy(float)
    y = d.positive.to_numpy(int)
    oof = np.full(len(y), np.nan)
    pred = np.zeros(len(y), dtype=bool)
    history = []
    saved = {}
    for i in OUTER:
        test = d.outer.eq(i).to_numpy()
        inside = d[f"inner{i}"].to_numpy()
        require(np.array_equal(test, inside == 0), "Invalid inner assignment.")
        best = float("inf")
        for alpha in ALPHAS:
            inner = np.full(len(y), np.nan)
            for j in INNER:
                valid = inside == j
                train = ~(valid | test)
                inner[valid] = predict(fit(x[train], y[train], alpha), x[valid])
            require(
                np.isfinite(inner[~test]).all() and np.isnan(inner[test]).all(),
                "Bad inner prediction coverage.",
            )
            loss = float(log_loss(y[~test], inner[~test]))
            history.append(
                {"model": model, "outer": i, "alpha": alpha, "inner_log_loss": loss}
            )
            if loss < best:
                best, choice, selected = loss, alpha, inner
        # Largest training-only threshold retaining at least 90% of positive knees.
        pos = np.sort(selected[(y == 1) & ~test])
        cutoff = float(pos[len(pos) // 10])
        require((pos >= cutoff).mean() >= 0.9, "Threshold check failed.")
        state = fit(x[~test], y[~test], choice)
        state.update(columns=list(design), threshold=cutoff)
        saved[str(i)] = state
        require(np.isnan(oof[test]).all(), "Duplicate test prediction.")
        oof[test] = predict(state, x[test])
        pred[test] = oof[test] >= cutoff
    require(np.isfinite(oof).all(), "Missing predictions.")
    return oof, pred, history, saved


def measure(d, model):
    y = d.positive.to_numpy(bool)
    scores = d[model].to_numpy()
    pred = d["call_" + model].to_numpy()
    result = {
        "model": model,
        "people": d.id.nunique(),
        "knees": len(y),
        "positive": int(y.sum()),
        "prevalence": y.mean(),
        "brier": brier_score_loss(y, scores),
        "sensitivity": pred[y].mean() if y.any() else np.nan,
        "specificity": (~pred[~y]).mean() if (~y).any() else np.nan,
        "ppv": y[pred].mean() if pred.any() else np.nan,
        "npv": (~y[~pred]).mean() if (~pred).any() else np.nan,
        "auroc": np.nan,
        "average_precision": np.nan,
    }
    if y.any() and (~y).any():
        result.update(
            auroc=roc_auc_score(y, scores),
            average_precision=average_precision_score(y, scores),
        )
    return result


def weighted_auc(y, score):
    """Precompute tie groups for repeated, paired patient cluster bootstrap."""
    _, index = np.unique(score, return_inverse=True)

    def evaluate(w):
        p = np.bincount(index, weights=w * y)
        n = np.bincount(index, weights=w * (1 - y))
        if not p.sum() or not n.sum():
            return np.nan
        return np.dot(p, n.cumsum() - 0.5 * n) / (p.sum() * n.sum())

    return evaluate


def bootstrap(d, draws=DRAWS):
    y = d.positive.to_numpy(int)
    groups, person = np.unique(d.id.to_numpy(), return_inverse=True)
    functions = [weighted_auc(y, d[k].to_numpy()) for k in ("A", "B")]
    rng = np.random.default_rng(SEED)

    def pair(w):
        a, b = [fn(w) for fn in functions]
        return (a, b, b - a)

    point = pair(np.ones(len(d)))
    runs = []
    for _ in range(draws):
        counts = np.bincount(
            rng.integers(len(groups), size=len(groups)), minlength=len(groups)
        )
        runs.append(pair(counts[person]))
    bounds = np.nanpercentile(runs, [2.5, 97.5], axis=0)
    return [
        {
            "metric": label,
            "auroc": point[i],
            "low": bounds[0, i],
            "high": bounds[1, i],
            "valid_draws": int(np.isfinite(np.asarray(runs)[:, i]).sum()),
        }
        for i, label in enumerate(("A", "B", "B minus A"))
    ]


def groups(d):
    yield "All", d
    yield "KL 0-1", d[d.kl <= 1]
    yield "KL 0-2", d[d.kl <= 2]
    yield "Symptomatic KL 0-2", d[(d.kl <= 2) & d.frequent.eq(1)]
    for g in range(5):
        yield f"KL {g}", d[d.kl.eq(g)]


def run(root):
    d = development_data(root)
    saved, history = {}, []
    for model in ["A", "B"]:
        d[model], d["call_" + model], log, saved[model] = nested(d, model)
        history.extend(log)
    metrics = pd.DataFrame(
        [{"group": g, **measure(s, m)} for g, s in groups(d) for m in ["A", "B"]]
    )
    folds = pd.DataFrame(
        [{"outer": i, **measure(d[d.outer == i], m)} for i in OUTER for m in ["A", "B"]]
    )
    ci = pd.DataFrame(
        [
            {"group": g, **item}
            for g, s in groups(d)
            if g in {"All", "KL 2", "KL 0-1", "KL 0-2"}
            for item in bootstrap(s)
        ]
    )
    for m in ("A", "B"):
        for r in ci[ci.metric == m].itertuples():
            ref = metrics[(metrics.model == m) & (metrics.group == r.group)].iloc[0]
            require(np.isclose(r.auroc, ref.auroc), "Bootstrap ranking inconsistency.")
    lines = [
        "# BML development benchmarks",
        "",
        (
            "**Provisional internal results.** These two models use tabular data only. Neither reads image pixels. "
            "The study question is whether adding pixels improves on B. No claim about that comparison follows from A versus B."
        ),
        "",
        (
            f"Analysis includes {len(d):,} acquisition-list knees from {d.id.nunique():,} people, with {d.positive.sum()} positive knees. "
            "The endpoint is at least one MOAKS size grade of 2 or 3 in ten complete tibiofemoral regions, including cysts. "
            "All 60 AP-tagged films remain represented. Clinical eligibility is provisional."
        ),
        "",
        (
            "A uses age, sex and BMI. B also uses categorical KL and both categorical JSN grades. "
            "No MRI features, project, site, identifiers, metadata flags or follow-up records enter either model."
        ),
        "",
        "## Pooled out-of-fold results",
        "",
        "| Subgroup | BML+ / knees | A AUROC | B AUROC | B average precision | B Brier score |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for g, s in metrics.groupby("group", sort=False):
        a, b = s.itertuples(index=False)
        lines.append(
            f"| {g} | {b.positive} / {b.knees:,} | {a.auroc:.3f} | {b.auroc:.3f} | {b.average_precision:.3f} | {b.brier:.3f} |"
        )
    lines.extend(
        [
            "",
            "Average precision is evaluated against each subgroup’s positive fraction. Smaller Brier scores indicate lower probability error. Small strata have considerable uncertainty.",
            "",
            "## Participant bootstrap",
            "",
            "| Subgroup | A AUROC (95% interval) | B AUROC (95% interval) | B minus A (95% interval) |",
            "|---|---:|---:|---:|",
        ]
    )
    for g, s in ci.groupby("group", sort=False):
        line = " | ".join(
            f"{r.auroc:.3f} ({r.low:.3f} to {r.high:.3f})" for r in s.itertuples()
        )
        lines.append(f"| {g} | {line} |")
    lines += [
        "",
        "Each knee has one held-out probability. Intervals use 2,000 paired participant resamples within subgroup, conditional on the predictions. Both sides stay together. These intervals omit model-refitting uncertainty.",
        "",
        "## Training and interpretation",
        "",
        (
            "The [grouped splits](folds.md) have five outer folds and three inner folds per training partition. "
            "Each fit imputes age and BMI by training medians and standardizes them using training means and population standard deviations. Sex is binary. All grade levels receive separate indicators. "
            "Ridge logistic regression selects the penalty by pooled inner log loss. Operating points target at least 90% inner sensitivity and are evaluated unchanged in the outer fold."
        ),
        "",
        f"Missing BMI affected {d.bmi.isna().sum()} knees. [Subgroup metrics](metrics.csv) include sensitivity, specificity, PPV and NPV. See [outer folds](outer_metrics.csv), [selection](selection.csv) and [intervals](intervals.csv).",
        "",
        "The same person and bilateral film are kept in one fold. Final QC, crop review and independent validation are outstanding. Reassess the development cohort before definitive model comparisons.",
        "",
    ]

    def csv(frame):
        return frame.to_csv(index=False).encode()

    def encode(obj):
        return (
            json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode()

    meta = {
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "seed": SEED,
        "ridge_alpha": ALPHAS,
        "draws": DRAWS,
        "folds_sha256": hashlib.sha256(
            (root / "private/dev01/folds.csv").read_bytes()
        ).hexdigest(),
        "paired_sha256": hashlib.sha256(
            (root / "private/baseline04/paired.csv").read_bytes()
        ).hexdigest(),
    }
    publish(
        root,
        {
            "private/dev01/ab_oof.csv": csv(
                d[["id", "side", "outer", "positive", "A", "B", "call_A", "call_B"]]
            ),
            "private/dev01/ab_fits.json": encode(saved),
            "outputs/dev01/baselines.md": "\n".join(lines).encode(),
            "outputs/dev01/selection.csv": csv(pd.DataFrame(history)),
            "outputs/dev01/outer_metrics.csv": csv(folds),
            "outputs/dev01/metrics.csv": csv(metrics),
            "outputs/dev01/intervals.csv": csv(ci),
            "outputs/dev01/run.json": encode(meta),
        },
    )
    print("Verified held-out A and B predictions for", len(d), "knees.")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    with threadpool_limits(limits=1):
        run(cli.parse_args().root)
