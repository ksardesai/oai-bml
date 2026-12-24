"""Score each lateral or whole-knee image model alone and with conventional grading."""

import argparse
import json
import os
from pathlib import Path

from threadpoolctl import threadpool_limits

from . import combined_fit as ff
from . import development as clinical
from . import multitask_audit as audit
from . import plateau_audit as replay
from . import regional_scores as rs
from .crop_approval import digest
from .development_folds import OUTER, publish, require
from .image_cohort import json_bytes
from .multitask import FOLD_KEYS, TARGETS


def load_arm(root, region, scheme, model, d, ref):
    prefix = f"private/dev10/{region}/{scheme}/{model}"
    check = json.loads(
        audit.read(root / f"outputs/dev10/{region}/{scheme}_{model}.json")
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
        and check["inputs"] == list(ff.inputs_for(region, model))
        and check["code"] == digest(Path(ff.__file__).read_bytes())
        and check["optimization_code"]
        == digest(Path(ff.fusion_fit.__file__).read_bytes())
        and check["weights"] == ff.cache.CHECKSUM
        and check["embedding"] == ff.DIM * len(ff.inputs_for(region, model))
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


def estimate(f, t, arms):
    """Fit the baseline once and add one cross-fitted image logit at a time.

    Each arm uses the baseline ridge penalty chosen in the corresponding
    training set. There is no threshold for the stacked models.
    """
    keys = ["id", "side", "outer", "kl"]
    require(
        set(arms) in [set(models) for models in ff.ARMS.values()]
        and t in TARGETS
        and not f.duplicated(ff.basefit.KEY).any()
        and f[t].isin([0, 1]).all(),
        "Unexpected models, knee keys or outcome.",
    )
    f = f.assign(positive=f[t])
    scores = f[rs.COHORT].copy()
    p, call, _, state = clinical.nested(f, "B")
    scores["clinical"], scores["call_clinical"] = p, call
    models = {"clinical": state}
    for model, (aligned, trained, manifest) in arms.items():
        require(
            manifest["model"] == model
            and aligned[keys].equals(f[keys])
            and aligned[t].astype(bool).equals(f[t])
            and aligned["call_" + t].isin([0, 1]).all()
            and aligned["p_" + t].between(0, 1).all()
            and set(trained) == set(OUTER),
            "Mismatched image model, held-out scores or folds.",
        )
        scores[model] = aligned["p_" + t]
        scores["call_" + model] = aligned["call_" + t].astype(bool)
        name = "clinical_" + model
        models[name] = {}
        for i in OUTER:
            book, inner = trained[i]
            ix = f.outer.eq(i)
            preds, fit = rs.add_image(
                f,
                t,
                i,
                state[str(i)]["alpha"],
                inner,
                book,
                scores.loc[ix, model].to_numpy(),
            )
            models[name][str(i)] = fit
            scores.loc[ix, name] = preds
    require(
        all(scores[m].between(0, 1).all() for m in scores if m not in rs.COHORT),
        "Incomplete held-out scores.",
    )
    return scores, models


def run(root, region, schemes):
    base = ff.basefit.checked_data(root)
    extra, _ = ff.basefit.extra_knees.checked(root, base)
    ref = ff.reference(root, region)
    for scheme in schemes:
        folds = ff.basefit.assignments(root, base, scheme)
        d = ff.basefit.cohort(base, ref, extra, folds)
        f = rs.design(base, ref, folds, d)
        models = ff.ARMS[region]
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
        for t in TARGETS:
            scores, states = estimate(f, t, arms)
            dest = f"private/dev10/{region}/{scheme}/{t}"
            blob = scores.to_csv(index=False).encode()
            files[dest + ".csv"] = blob
            files[dest + ".json"] = json_bytes(states)
            info["predictions"][t] = {
                "table": digest(blob),
                "models": digest(files[dest + ".json"]),
            }
        files[f"outputs/dev10/{region}/{scheme}_models.json"] = json_bytes(info)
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
