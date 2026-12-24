"""Check feature pairing, within-person grouping, CPU inference and the original controls."""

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

from . import development as clinical
from . import fusion_compare as stats
from . import fusion_fit as ff
from . import fusion_scores as scores
from . import multitask_audit as audit
from . import regional_audit, regional_fit
from .crop_approval import digest
from .development_folds import OUTER, publish, require
from .image_cohort import json_bytes, stack
from .multitask import FOLD_KEYS, TARGETS


@torch.inference_mode()
def direct(state, tensors, ix):
    """Evaluate each branch separately in float32 without the cached-model wrappers."""
    vectors = []

    def linear(x, name):
        return torch.nn.functional.linear(
            x, state[name + ".weight"], state[name + ".bias"]
        )

    for name in tensors:
        x = tensors[name][1][ix, 0]
        y = x[:, : ff.DIM] + linear(x[:, ff.DIM :], "tail.proj") * state["tail.scale"]
        vectors.append(
            torch.nn.functional.layer_norm(
                y,
                (ff.DIM,),
                state["tail.norm.weight"],
                state["tail.norm.bias"],
                eps=1e-6,
            )
        )
    shared = torch.nn.functional.gelu(
        linear(torch.cat(vectors, dim=1), "head.shared.0")
    )
    return (
        torch.cat(
            [
                linear(shared, "head." + name)
                for name in ("lesion", "noncystic", "grade")
            ],
            dim=1,
        )
        .numpy()
        .astype(float)
    )


def check_arm(root, r, s, arm, d, ref, features, tables, f, clinical_states):
    sources = {name: features[name] for name in ff.VIEWS[arm]}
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
        raw = audit.read(root / f"private/dev09/{r}/{s}/{arm}_{i}.pt")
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
            if arm == "fusion":
                saved = clinical_states[t]
                x = clinical.features(f.loc[f.outer.eq(i)], "B").to_numpy(float)
                for label, data in [
                    ("clinical", x),
                    ("clinical_fusion", stack(x, z[:, n])),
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


def check_original(root, r, df):
    if r == "joint":
        return 0
    original = pd.read_csv(root / f"outputs/dev08/{r}/contrasts.csv")
    keys = ["target", "group", "scheme", "metric"]
    probe = df[df.metric.isin(stats.PRIOR)].copy()
    probe["metric"] = probe.metric.map(stats.PRIOR)
    merged = probe.merge(original, on=keys, validate="one_to_one")
    require(
        len(merged) == len(probe) and len(probe) > 0, "Different comparison groups."
    )
    for col in (
        "knees",
        "people",
        "positive",
        "pairs",
        "valid_draws",
        "auroc",
        "low",
        "high",
    ):
        require(
            np.allclose(
                merged[col + "_x"],
                merged[col + "_y"],
                atol=1e-10,
                rtol=1e-10,
                equal_nan=True,
            ),
            "Reference estimates changed.",
        )
    return len(merged)


def run(root, regions):
    torch.set_num_threads(1)
    base = regional_fit.checked_data(root)
    extra, _ = regional_fit.extra_knees.checked(root, base)
    features = {r: regional_fit.inputs(root, r, "region") for r in ("mt", "mf")}
    all_rows = []
    all_folds = []
    n = 0
    hashes = {}
    schedules = {s: regional_fit.assignments(root, base, s) for s in ff.SCHEMES}
    require(
        len({digest(f.outer.to_csv(index=False).encode()) for f in schedules.values()})
        == 4,
        "Repeated patient split.",
    )
    for r in regions:
        ref = ff.reference(root, r)
        tables, hashes[r] = stats.load(root, r)
        doc = json.loads(audit.read(root / f"outputs/dev09/{r}/comparison.json"))
        require(
            hashes[r] == doc["inputs"]
            and all(
                digest(audit.read(root / key)) == sha
                for key, sha in doc["outputs"].items()
            ),
            "Aggregate report hashes changed.",
        )
        df = pd.read_csv(root / f"outputs/dev09/{r}/contrasts.csv")
        n += check_original(root, r, df)
        for s, folds in schedules.items():
            main = base.copy()
            main[regional_fit.FOLDS] = folds
            folder = root / f"private/dev09/{r}/{s}"
            saved = audit.csv(audit.read(folder / "folds.csv"))
            d = regional_fit.replay.reference(main, ref, extra, saved)
            d["site"] = d.id.map(base.drop_duplicates("id").set_index("id").site)
            require(
                d.site.notna().all() and saved.equals(d[FOLD_KEYS]),
                "Unexpected site or split.",
            )
            checks = regional_audit.grouped(d, s == "site")
            all_folds.extend({"region": r, "scheme": s, **row} for row in checks)
            f = scores.rs.design(base, ref, folds, d)
            clinical_states = {}
            for t in TARGETS:
                clinical_states[t] = json.loads(audit.read(folder / (t + ".json")))
                a = tables[t][s]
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
            for arm in list(ff.VIEWS) if r == "joint" else ["fusion"]:
                all_rows.extend(
                    check_arm(
                        root, r, s, arm, d, ref, features, tables, f, clinical_states
                    )
                )
        print("Reproduced feature and clinical predictions", r, flush=True)
    if tuple(regions) != tuple(ff.REGIONS):
        return
    df = pd.DataFrame(all_rows)
    assignments = pd.DataFrame(all_folds)
    require(
        len(df) == 100
        and len(assignments) == 60
        and not df.duplicated(["region", "scheme", "model", "fold"]).any(),
        "Incomplete regional validation.",
    )
    report = f"""# Verification of the two-crop experiment

Each crop pair maps to a single knee and source radiograph. Clinical data, KL grade, MRI scores and site codes were excluded from image-model inputs. KL was used for supervision during training. Clinical models use reader scores and demographic inputs separately.

All 60 endpoint-specific outer partitions and 180 associated inner partitions preserved participant and film separation, including both knees and auxiliary KL-only examples. The three patient assignments and the five held-out enrollment codes are the original dev08 assignments. The held-out site code was absent from each corresponding training set.

The 100 new final models comprise 60 two-crop models and 40 single-crop controls for the endpoint in either medial bone. Each saved checkpoint includes the selected epoch, weights and training-only calibration and operating cutoffs. The comparison uses the same test knees within each endpoint. All {n:,} original comparator estimates and interval bounds reproduced.

The audit independently applied each learned projection and normalization to each input and rebuilt all {int(df.tested.sum()):,} held-out knee predictions, including repeated evaluations. The largest absolute difference in probabilities from this calculation and the clinical replay was {df.cpu_max_error.max():.3g}. During fitting, three held-out participants per checkpoint were also evaluated directly from the original crop pixels through the complete spatial network. The largest absolute discrepancy across these 300 checks was {df.pixels_max_error.max():.3g}.

These checks assess model implementation and separation of the data. Different splits reuse participants. No external dataset was evaluated.

[Fold counts](audit_folds.csv) · [Checkpoint results](audit_models.csv) · [Review record](regional_signoff.md) · [MRI definitions](labels.md)
"""
    publish(
        root,
        {
            "outputs/dev09/audit.md": report.encode(),
            "outputs/dev09/audit_models.csv": df.to_csv(index=False).encode(),
            "outputs/dev09/audit_folds.csv": assignments.to_csv(index=False).encode(),
            "outputs/dev09/audit_inputs.json": json_bytes(hashes),
        },
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--regions", choices=ff.REGIONS, nargs="+", default=ff.REGIONS)
    a = cli.parse_args()
    with threadpool_limits(limits=1):
        run(a.root, a.regions)
