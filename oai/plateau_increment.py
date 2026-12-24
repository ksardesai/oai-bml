"""Exploratory addition of a cross-fitted X-ray score to the medial tibial benchmark."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from . import compare_medial as study
from . import multitask_audit as audit
from . import plateau_audit
from .compare_medial import ARMS, LABELS, PROJECTS, TARGETS, WITHIN, digest
from .development import DRAWS, features, fit, nested, predict
from .development_folds import OUTER, SEED, publish, require
from .image_cohort import stack

GROUPS = ("All", WITHIN, "KL 0-1", "KL 2", "KL 0-2", PROJECTS)
PRIVATE = "private/dev07/"
PUBLIC = "outputs/dev07/"


def uncalibrate(p, state):
    """Recover the corresponding raw network logit from a held-out probability."""
    p = np.asarray(p, dtype=float)
    coef, scale, center = (float(state[k][0]) for k in ("coef", "scale", "center"))
    intercept = float(state["intercept"])
    require(
        p.ndim == 1
        and ((p > 0) & (p < 1)).all()
        and all(len(state[k]) == 1 for k in ("coef", "scale", "center"))
        and np.isfinite([coef, scale, center, intercept]).all()
        and abs(coef) > 1e-10
        and scale > 0,
        "The raw image logit cannot be recovered reliably.",
    )
    z = (logit(p) - intercept) * scale / coef + center
    require(
        np.isfinite(z).all()
        and np.allclose(predict(state, z[:, None]), p, rtol=1e-12, atol=1e-14),
        "Image probability round trip failed.",
    )
    return z


def control(d):
    """Recover the already selected clinical penalty for each outer fold."""
    p, _, _, states = nested(d, "B")
    require(np.array_equal(p, d.clinical.to_numpy()), "Clinical benchmark changed.")
    return {i: states[str(i)]["alpha"] for i in OUTER}


def combine(d, arm, t, i, alpha, inner, book):
    """Train on the three inner blocks' image logits. Only the test images supply outer logits."""
    require(arm in ARMS and t in TARGETS and book["fold"] == i, "Wrong training fold.")
    held = d.outer.eq(i)
    require(
        held.equals(d[f"inner{i}"].eq(0))
        and d.groupby("id")[["outer", f"inner{i}"]].nunique().eq(1).all().all()
        and d.groupby("image_uid")[["outer", f"inner{i}"]].nunique().eq(1).all().all(),
        "Participant or film crossed a partition.",
    )
    # The matched table omits all auxiliary KL-only rows.
    audit.check_inner(d.assign(scored=True), inner, i)
    train, test = d.loc[~held], d.loc[held]
    train_x = stack(features(train, "B").to_numpy(float), inner[t].to_numpy(float))
    state = fit(train_x, train[t].to_numpy(int), alpha, continuous=3)
    z = uncalibrate(test[arm].to_numpy(), book["cal"][t])
    test_x = stack(features(test, "B").to_numpy(float), z)
    return predict(state, test_x), state


def train(root, tables, hashes):
    def read(name):
        payload = audit.read(root / name)
        hashes[name] = digest(payload)
        return payload

    folds = audit.csv(read(PRIVATE + "folds.csv"))
    audit.check_folds(folds)
    keys = [*audit.KEY, "image_uid", *audit.PARTITION, "kl"]
    ref = folds.loc[folds.scored.astype(bool), keys].reset_index(drop=True)
    require(
        all(d[keys].equals(ref) and d.positive.equals(d[t]) for t, d in tables.items()),
        "Participant assignments disagree with the original models.",
    )
    penalties = {t: control(d) for t, d in tables.items()}
    scores = {
        t: d[[*keys, "positive", "clinical", "project", "frequent"]].copy()
        for t, d in tables.items()
    }
    states = {}
    records = tables["size"].assign(scored=True)
    for arm in ARMS:
        area, depth = arm.split("_")
        states[arm] = {}
        for i in OUTER:
            prefix = PRIVATE + f"{arm}_{i}"
            book = json.loads(read(prefix + ".json"))
            inner = audit.csv(read(prefix + "_inner.csv"))
            provenance = book["provenance"]
            require(
                book["fold"] == i
                and book["seed"] == SEED + 100 * i
                and book["inner_digest"] == hashes[prefix + "_inner.csv"]
                and provenance["folds"] == hashes[PRIVATE + "folds.csv"]
                and provenance["source"] == hashes["reconstructed_reference"]
                and provenance["arm"] == arm
                and provenance["crop"] == area
                and provenance["depth"] == depth,
                "Image model, training scores or outcome provenance changed.",
            )
            plateau_audit.calibration(records, i, inner, book)
            states[arm][i] = {}
            for t, d in tables.items():
                p, state = combine(d, arm, t, i, penalties[t][i], inner, book)
                scores[t].loc[d.outer.eq(i), arm] = p
                states[arm][i][t] = state
    require(
        all(np.isfinite(d[list(ARMS)].to_numpy()).all() for d in scores.values()),
        "Missing held-out combined scores.",
    )
    return scores, states


def evaluate(scores, prior, draws=DRAWS):
    grid = prior.set_index(["target", "group", "metric"], verify_integrity=True)
    rows = []
    for t, d in scores.items():
        for group, selected in [*study.strata(d), (WITHIN, d)]:
            if group not in GROUPS or selected.empty:
                continue
            # Four image columns here contain predictions of the four combined models.
            for row in study.boot(selected, within=group == WITHIN, draws=draws):
                metric = row["metric"]
                if metric in study.CHANGES:
                    continue
                if metric == "clinical":
                    old = grid.loc[t, group, "clinical"]
                    require(
                        all(
                            row[k] == old[k]
                            for k in (
                                "people",
                                "knees",
                                "positive",
                                "pairs",
                                "valid_draws",
                            )
                        )
                        and all(
                            np.isclose(
                                row[k], old[k], atol=1e-12, rtol=1e-12, equal_nan=True
                            )
                            for k in ("auroc", "low", "high")
                        ),
                        "Clinical estimates differ from the primary evaluation.",
                    )
                elif (
                    metric in ARMS
                    and group != WITHIN
                    and selected.positive.nunique() == 2
                ):
                    require(
                        np.isclose(
                            row["auroc"],
                            roc_auc_score(selected.positive, selected[metric]),
                        ),
                        "Combined model AUROC mismatch.",
                    )
                if metric != "clinical":
                    row["metric"] = "clinical + " + metric
                rows.append({"target": t, "group": group, **row})
    return pd.DataFrame(rows)


def report(df, draws):
    grid = df.set_index(["target", "group", "metric"], verify_integrity=True)
    total = grid.loc["size", "All", "clinical"]

    def show(t, g, key):
        row = grid.loc[t, g, key]
        if not np.isfinite(row.auroc):
            return "—"
        if " minus " in key:
            return f"{row.auroc:+.4f} ({row.low:+.4f} to {row.high:+.4f})"
        return f"{row.auroc:.3f}"

    lines = [
        "# Does an X-ray score add to conventional grading for medial tibial lesions?",
        "",
        (
            f"Exploratory analysis of {int(total.knees):,} knees from {int(total.people):,} participants using the original "
            "five patient folds. The benchmark uses age, sex, BMI, KL and medial and lateral joint-space narrowing. "
            "Each combined model adds one image score for the corresponding MRI outcome. Positive changes favor the combined model."
        ),
        "",
        "| Outcome | Pairs | Clinical | Image added | Combined AUROC | Change (95% interval) |",
        "|---|---|---:|---|---:|---:|",
    ]
    for target in TARGETS:
        for group in ("All", WITHIN):
            for arm in ARMS:
                key = "clinical + " + arm
                row = [
                    LABELS[target],
                    group,
                    show(target, group, "clinical"),
                    arm.replace("_", " ").capitalize(),
                    show(target, group, key),
                    show(target, group, key + " minus clinical"),
                ]
                lines.append("| " + " | ".join(row) + " |")
    lines.extend(
        [
            "",
            (
                "BML denotes size ≥2 in any medial tibial subregion. The BME proxy also requires noncystic fraction grade 3 "
                "in that region. Within KL uses only positive–negative pairs sharing a KL grade. Each pair carries equal weight."
            ),
            "",
            (
                "The combined ridge model used only training knees and their three-fold cross-fitted image logits. Each "
                "inner model excluded the participant it scored. All inner validation scores informed the shared choice of "
                "training epoch within that outer training set. The combined model reused the clinical model’s penalty selected "
                "by inner validation for that outcome. Age, BMI and the image logit were standardized within the training fold. "
                "We recovered each outer image logit from the saved probability and fold parameters, then verified the round trip. "
                "The outer test participants stayed separate throughout selection and fitting."
            ),
            "",
            (
                f"These exploratory comparisons evaluate discrimination only. The {draws:,} paired bootstrap draws resample "
                "participants together with both knees and all held-out scores. Intervals condition on the fitted models, "
                "omit retraining and split variability, and have no adjustment for multiple comparisons. Sparse strata are imprecise."
            ),
            "",
            (
                "[Overall and subgroup estimates](increment.csv) · [Analysis settings](increment.json) · "
                "[Original image-only comparison](comparison.md)"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def run(root):
    tables, _, hashes, _ = study.load(root)
    baseline = json.loads(audit.read(root / (PUBLIC + "evaluation.json")))
    require(
        hashes == baseline["inputs_sha256"]
        and baseline["split_seed"] == SEED
        and baseline["draws"] == DRAWS,
        "Original clinical controls or reference inputs differ.",
    )
    prior = audit.csv(audit.read(root / (PUBLIC + "contrasts.csv")))
    scores, states = train(root, tables, hashes)
    result = evaluate(scores, prior, DRAWS)
    private = {
        PRIVATE + "increment/fits.json": json.dumps(
            states, sort_keys=True, indent=2
        ).encode()
    }
    for t, d in scores.items():
        data = d[[*audit.KEY, "outer", "kl", "positive", "clinical", *ARMS]].rename(
            columns={m: "clinical_" + m for m in ARMS}
        )
        private[PRIVATE + f"increment/{t}.csv"] = data.to_csv(index=False).encode()
    settings = {
        "split_seed": SEED,
        "bootstrap_seed": SEED,
        "draws": DRAWS,
        "penalty": "same as clinical-only inner selection per outer fold and outcome",
        "inputs_sha256": hashes,
        "outputs_sha256": {k: digest(v) for k, v in private.items()},
        "analysis_sha256": digest(Path(__file__).read_bytes()),
    }
    files = {
        PUBLIC + "increment.csv": result.to_csv(index=False).encode(),
        PUBLIC + "increment.md": report(result, DRAWS).encode(),
        PUBLIC + "increment.json": (
            json.dumps(settings, indent=2, sort_keys=True) + "\n"
        ).encode(),
    }
    publish(root, {**private, **files})
    print(
        "Verified supplemental paired AUROCs in outputs/dev07/increment.md.", flush=True
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(cli.parse_args().root)
