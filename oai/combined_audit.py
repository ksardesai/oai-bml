"""Verify feature order, held-out inference, labels, clinical stacks and source separation."""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from . import combined_compare as stats
from . import combined_fit as ff
from . import combined_scores as scores
from . import development as clinical
from . import multitask_audit as audit
from . import regional_audit, regional_fit
from .crop_approval import digest
from .development_folds import OUTER, publish, require
from .fusion_audit import direct
from .image_cohort import json_bytes, stack
from .multitask import FOLD_KEYS, TARGETS


def check_arm(root, r, s, arm, d, ref, features, tables, f, clinical_states):
    sources = {name: features[name] for name in ff.inputs_for(r, arm)}
    out, books, info = scores.load_arm(root, r, s, arm, d, ref)
    keys = ff.cache.KEYS
    require(
        all(
            data[0][keys].equals(d[keys]) and data[3] == info["encodings"][k]
            for k, data in sources.items()
        )
        and info["embedding"] == len(sources) * ff.DIM,
        "Mismatched branch order or features.",
    )
    result = []
    for i in OUTER:
        raw = audit.read(root / f"private/dev10/{r}/{s}/{arm}_{i}.pt")
        state = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
        book, _ = books[i]
        row = info["replay"][i - 1]
        test = d.scored & d.outer.eq(i)
        ix = d.index[test].to_numpy()
        z = direct(state, sources, ix)
        held = out.loc[out.outer.eq(i)]
        require(
            np.array_equal(held.row, ix)
            and len(held) == row["tested"]
            and row["training"] == int(d.outer.ne(i).sum())
            and state["head.shared.0.weight"].shape == (32, ff.DIM * len(sources)),
            "Changed model or test keys.",
        )
        error = np.max(
            np.abs(softmax(z[:, 2:], axis=1) - held[audit.GRADES].to_numpy())
        )
        for n, t in enumerate(TARGETS):
            expected = clinical.predict(book["cal"][t], z[:, n : n + 1])
            a = tables[t][s]
            p = a.loc[a.outer.eq(i), arm].to_numpy()
            require(
                np.array_equal(p, held["p_" + t].to_numpy())
                and np.array_equal(
                    p >= book["cut"][t], a.loc[a.outer.eq(i), "call_" + arm].to_numpy()
                ),
                "Exported prediction or call changed.",
            )
            error = max(error, np.abs(p - expected).max())
            saved = clinical_states[t]
            x = clinical.features(f.loc[f.outer.eq(i)], "B").to_numpy(float)
            for label, data in [
                ("clinical", x),
                ("clinical_" + arm, stack(x, z[:, n])),
            ]:
                pred = clinical.predict(saved[label][str(i)], data)
                error = max(
                    error,
                    np.abs(pred - a.loc[a.outer.eq(i), label].to_numpy()).max(),
                )
        peak = max(row["max_error"].values())
        require(
            error < audit.TOL and peak < audit.TOL,
            "Held-out replay differs from saved estimates.",
        )
        result.append(
            {
                "region": r,
                "scheme": s,
                "model": arm,
                "fold": i,
                "epoch": row["epoch"],
                "tested": len(held),
                "cpu_max_error": error,
                "pixels_max_error": peak,
            }
        )
    return result


def prior_whole(root, scheme, tables):
    """Dev06 used a different optimization schedule. Verify the population and targets."""
    rel = f"dev06/{scheme}/more.csv"
    stored = json.loads(audit.read(root / "outputs/dev06/more/evaluation.json"))
    raw = audit.read(root / "private" / rel)
    require(
        digest(raw) == stored["inputs_sha256"][rel],
        "Historical prediction file changed.",
    )
    data = audit.csv(raw)
    keys = ["id", "side", "outer", "kl"]
    for task in TARGETS:
        before = data[keys + [task]].sort_values(keys).reset_index(drop=True)
        after = tables[task][scheme].sort_values(keys).reset_index(drop=True)
        require(
            before[keys].equals(after[keys])
            and before[task].isin([0, 1]).all()
            and before[task].astype(bool).equals(after.positive.astype(bool)),
            "Whole-knee reference, side, grade or partition differs from dev06.",
        )


def run(root, regions, schemes=ff.SCHEMES):
    torch.set_num_threads(1)
    base = regional_fit.checked_data(root)
    extra, _ = regional_fit.extra_knees.checked(root, base)
    features = {
        k: ff.features(root, k)
        for k in dict.fromkeys(
            name
            for r in regions
            for arm in ff.ARMS[r]
            for name in ff.inputs_for(r, arm)
        )
    }
    all_rows = []
    all_folds = []
    hashes = {}
    schedules = {s: regional_fit.assignments(root, base, s) for s in schemes}
    require(
        len({digest(f.outer.to_csv(index=False).encode()) for f in schedules.values()})
        == len(schemes),
        "Repeated patient split.",
    )
    for r in regions:
        ref = ff.reference(root, r)
        tables, hashes[r] = stats.load(root, r, schemes)
        df = None
        if tuple(schemes) == tuple(ff.SCHEMES):
            doc = json.loads(audit.read(root / f"outputs/dev10/{r}/comparison.json"))
            require(
                hashes[r] == doc["inputs"]
                and all(
                    digest(audit.read(root / key)) == sha
                    for key, sha in doc["outputs"].items()
                ),
                "Aggregate report hashes changed.",
            )
            df = pd.read_csv(root / f"outputs/dev10/{r}/contrasts.csv")
        for s, folds in schedules.items():
            if r == "whole" and s != "site":
                prior_whole(root, s, tables)
            main = base.copy()
            main[regional_fit.FOLDS] = folds
            folder = root / f"private/dev10/{r}/{s}"
            saved = audit.csv(audit.read(folder / "folds.csv"))
            old = audit.csv(audit.read(root / f"private/dev09/joint/{s}/folds.csv"))
            shared = [*regional_fit.FOLDS, "image_uid", "kl"]
            require(
                old[shared].equals(saved[shared]),
                "Partition differs from the medial study.",
            )
            d = regional_fit.replay.reference(main, ref, extra, saved)
            d["site"] = d.id.map(base.drop_duplicates("id").set_index("id").site)
            require(
                d.site.notna().all() and saved.equals(d[FOLD_KEYS]),
                "Unexpected site or split.",
            )
            checks = regional_audit.grouped(d, s == "site")
            all_folds.extend({"region": r, "scheme": s, **row} for row in checks)
            f = scores.rs.design(base, ref, folds, d)
            meta = json.loads(audit.read(root / f"outputs/dev10/{r}/{s}_models.json"))
            require(
                digest(f.to_csv(index=False).encode()) == meta["clinical_input"],
                "Changed clinical design.",
            )
            clinical_states = {}
            for t in TARGETS:
                clinical_states[t] = json.loads(audit.read(folder / (t + ".json")))
                a = tables[t][s]
                if df is None:
                    continue
                for model in stats.MODELS[r]:
                    sel = df[
                        df.scheme.eq(s)
                        & df.group.eq("All")
                        & df.target.eq(t)
                        & df.metric.eq(model)
                    ]
                    require(
                        len(sel) == 1
                        and np.isclose(
                            roc_auc_score(a.positive, a[model]), sel.auroc.iat[0]
                        ),
                        "Different overall AUROC.",
                    )
            for arm in ff.ARMS[r]:
                all_rows.extend(
                    check_arm(
                        root, r, s, arm, d, ref, features, tables, f, clinical_states
                    )
                )
        print("Reproduced feature and clinical predictions", r, flush=True)
    if tuple(regions) != tuple(ff.REGIONS) or tuple(schemes) != tuple(ff.SCHEMES):
        return
    df = pd.DataFrame(all_rows)
    assignments = pd.DataFrame(all_folds)
    require(
        len(df) == 140
        and len(assignments) == 40
        and not df.duplicated(["region", "scheme", "model", "fold"]).any(),
        "Incomplete regional validation.",
    )
    report = f"""# Lateral and whole-knee model verification

All 40 outer and 120 associated inner partitions retained patient and source-film separation, including opposite knees and KL-only training examples. The five enrollment codes were held out in turn without site overlap. All assignments match the preceding medial study. The three repeated whole-knee patient splits also reproduce the knees, sides, KL grades and both outcomes from the earlier whole-knee multitask study.

The 140 final checkpoints cover three lateral input choices and four whole-knee input choices. The one-, two- and four-crop models all use the same optimization protocol. The standard full image was retrained with that protocol. Individual image models receive only the X-ray at prediction. KL grade provides auxiliary training supervision. The clinical combinations add a cross-fitted image score to the demographic and radiographic benchmark.

A separate implementation applied each learned projection and normalization and replayed all {int(df.tested.sum()):,} held-out knee predictions across models and validation rounds. It also verified the saved clinical models, stacked predictions and reported overall AUROCs. The maximum absolute difference in probabilities was {df.cpu_max_error.max():.3g}. Three held-out participants per checkpoint also underwent inference directly from the crop pixels using the complete spatial model. The largest difference across these 420 comparisons was {df.pixels_max_error.max():.3g}.

Samples and patients recur across runs. Held-out OAI sites provide internal validation. No external cohort was evaluated.

[Partition counts](audit_folds.csv) · [Per-model checks](audit_models.csv) · [Crop approvals](../dev09/regional_signoff.md) · [Definitions and denominators](labels.md)
"""
    publish(
        root,
        {
            "outputs/dev10/audit.md": report.encode(),
            "outputs/dev10/audit_models.csv": df.to_csv(index=False).encode(),
            "outputs/dev10/audit_folds.csv": assignments.to_csv(index=False).encode(),
            "outputs/dev10/audit_inputs.json": json_bytes(hashes),
        },
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--regions", choices=ff.REGIONS, nargs="+", default=ff.REGIONS)
    cli.add_argument("--schemes", choices=ff.SCHEMES, nargs="+", default=ff.SCHEMES)
    a = cli.parse_args()
    with threadpool_limits(limits=1):
        run(a.root, a.regions, a.schemes)
