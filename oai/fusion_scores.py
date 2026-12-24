"""Validate held-out image scores and add the fused logit to the grading benchmark."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import development as clinical
from . import fusion_fit as ff
from . import multitask_audit as audit
from . import plateau_audit as replay
from . import regional_compare as prior
from . import regional_scores as rs
from .crop_approval import digest
from .development_folds import OUTER, publish, require
from .image_cohort import json_bytes
from .multitask import FOLD_KEYS, TARGETS

RENAME = {
    "region": "single",
    "call_region": "call_single",
    "clinical_region": "clinical_single",
}


def load_arm(root, region, scheme, model, d, ref):
    prefix = f"private/dev09/{region}/{scheme}/{model}"
    check = json.loads(
        audit.read(root / f"outputs/dev09/{region}/{scheme}_{model}.json")
    )
    scores = audit.read(root / (prefix + ".csv"))
    require(
        check["scores"] == digest(scores)
        and check["folds"] == digest(d[FOLD_KEYS].to_csv(index=False).encode())
        and check["source"] == digest(ref.to_csv(index=False).encode())
        and check["targets"] == digest(d[list(TARGETS)].to_csv(index=False).encode())
        and check["depth"] == "shallow"
        and check["scheme"] == scheme
        and check["region"] == region
        and check["model"] == model
        and check["inputs"] == list(ff.VIEWS[model])
        and check["code"] == digest(Path(ff.__file__).read_bytes())
        and [x["fold"] for x in check["replay"]] == list(OUTER),
        "Different model or partition.",
    )
    aligned = replay.align(d, audit.csv(scores))
    states = {}
    for i in OUTER:
        manifest = audit.read(root / f"{prefix}_{i}.json")
        book = json.loads(manifest)
        inner = audit.read(root / f"{prefix}_{i}_inner.csv")
        require(
            check["replay"][i - 1]["manifest"] == digest(manifest)
            and book["inner_digest"] == digest(inner)
            and book["fold"] == i
            and book["checkpoint"] == digest(audit.read(root / f"{prefix}_{i}.pt"))
            and all(check[k] == v for k, v in book["provenance"].items()),
            "Mismatched fold manifest.",
        )
        train = audit.csv(inner)
        replay.calibration(d, i, train, book)
        states[i] = (book, train)
    return aligned, states, check


def estimate(f, t, arms, original=None):
    f = f.assign(positive=f[t])
    scores = f[rs.COHORT].copy()
    p, call, _, state = clinical.nested(f, "B")
    scores["clinical"], scores["call_clinical"] = p, call
    models = {"clinical": state, "clinical_fusion": {}}
    if original is not None:
        require(
            original[rs.COHORT].equals(f[rs.COHORT])
            and np.allclose(original.clinical, p, atol=1e-12, rtol=1e-12)
            and np.array_equal(original.call_clinical, call),
            "Baseline comparator changed.",
        )
        for name in ("whole", "call_whole", *RENAME):
            scores[RENAME.get(name, name)] = original[name]
    for model, (aligned, _, _) in arms.items():
        require(
            aligned[["id", "side", "outer", "kl"]].equals(
                f[["id", "side", "outer", "kl"]]
            )
            and aligned[t].astype(bool).equals(f[t]),
            "Mismatched predictions.",
        )
        scores[model] = aligned["p_" + t]
        scores["call_" + model] = aligned["call_" + t].astype(bool)
    for i in OUTER:
        book, inner = arms["fusion"][1][i]
        ix = f.outer.eq(i)
        preds, fit = rs.add_image(
            f,
            t,
            i,
            state[str(i)]["alpha"],
            inner,
            book,
            scores.loc[ix, "fusion"].to_numpy(),
        )
        models["clinical_fusion"][str(i)] = fit
        scores.loc[ix, "clinical_fusion"] = preds
    require(
        not scores.duplicated(ff.basefit.KEY).any()
        and all(scores[m].between(0, 1).all() for m in scores if m not in rs.COHORT),
        "Missing or duplicate predictions.",
    )
    return scores, models


def run(root, region, schemes):
    base = ff.basefit.checked_data(root)
    extra, _ = ff.basefit.extra_knees.checked(root, base)
    ref = ff.reference(root, region)
    previous = prior.load(root, region, schemes)[0] if region != "joint" else None
    for scheme in schemes:
        folds = ff.basefit.assignments(root, base, scheme)
        d = ff.basefit.cohort(base, ref, extra, folds)
        f = rs.design(base, ref, folds, d)
        models = list(ff.VIEWS) if region == "joint" else ["fusion"]
        arms = {
            model: load_arm(root, region, scheme, model, d, ref) for model in models
        }
        files = {}
        info = {
            "region": region,
            "scheme": scheme,
            "records": len(f),
            "people": int(f.id.nunique()),
            "checkpoints": {k: a[2]["scores"] for k, a in arms.items()},
            "clinical_input": digest(f.to_csv(index=False).encode()),
            "predictions": {},
        }
        if previous:
            info["comparators"] = digest(
                audit.read(root / f"outputs/dev08/{region}/{scheme}_models.json")
            )
        for t in TARGETS:
            scores, states = estimate(
                f, t, arms, previous[t][scheme] if previous else None
            )
            dest = f"private/dev09/{region}/{scheme}/{t}"
            blob = scores.to_csv(index=False).encode()
            files[dest + ".csv"] = blob
            files[dest + ".json"] = json_bytes(states)
            info["predictions"][t] = {
                "table": digest(blob),
                "models": digest(files[dest + ".json"]),
            }
        files[f"outputs/dev09/{region}/{scheme}_models.json"] = json_bytes(info)
        publish(root, files)
        print("Verified paired feature comparisons", region, scheme, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--regions", choices=ff.REGIONS, nargs="+", default=ff.REGIONS)
    cli.add_argument("--schemes", choices=ff.SCHEMES, nargs="+", default=ff.SCHEMES)
    a = cli.parse_args()
    with threadpool_limits(limits=1):
        for region in a.regions:
            run(a.root, region, a.schemes)
