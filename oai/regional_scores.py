"""Lock each held-out regional prediction and estimate the incremental clinical model."""

import argparse
import json
import os
from pathlib import Path

from threadpoolctl import threadpool_limits

from . import development as clinical
from . import multitask_audit as audit
from . import plateau_audit as replay
from . import regional_fit as rf
from . import regional_labels
from .crop_approval import digest
from .development_folds import OUTER, publish, require
from .image_cohort import json_bytes, stack
from .multitask import FOLD_KEYS, TARGETS
from .plateau_increment import uncalibrate

MODELS = ("whole", "region", "clinical", "clinical_whole", "clinical_region")
COHORT = ["id", "side", "site", "kl", "project", "frequent", "positive", "outer"]
COVARS = ["age", "sex", "bmi", "jsn_m", "jsn_l"]


def design(base, ref, folds, d):
    keep = ref.dominant.notna()
    f = base.copy()
    f[rf.FOLDS] = folds
    f["project"] = ref.project
    f = f.loc[
        keep,
        [
            "id",
            "side",
            "image_uid",
            "site",
            "kl",
            "project",
            "frequent",
            *COVARS,
            *rf.FOLDS[2:],
        ],
    ].reset_index(drop=True)
    require(
        f[rf.FOLDS].equals(d.loc[d.scored, rf.FOLDS].reset_index(drop=True))
        and f.frequent.equals(ref.loc[keep, "frequent"].reset_index(drop=True)),
        "Clinical rows misaligned.",
    )
    for t in TARGETS:
        f[t] = ref.loc[keep, t].astype(bool).to_numpy()
    return f


def load_arm(root, region, scheme, field, d, ref):
    prefix = rf.location(region, scheme, field)
    check = json.loads(
        audit.read(root / f"outputs/dev08/{region}/{scheme}_{field}.json")
    )
    scores = audit.read(root / (prefix + ".csv"))
    require(
        check["scores"] == digest(scores)
        and check["folds"] == digest(d[FOLD_KEYS].to_csv(index=False).encode())
        and check["source"] == digest(ref.to_csv(index=False).encode())
        and check["targets"] == digest(d[list(TARGETS)].to_csv(index=False).encode())
        and check["depth"] == "shallow"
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
            and book["fold"] == i,
            "Mismatched fold manifest.",
        )
        train = audit.csv(inner)
        replay.calibration(d, i, train, book)
        states[i] = (book, train)
    return aligned, states, check


def add_image(f, t, i, alpha, inner, book, prob):
    """Use only the inner held-out image logits to train the combined ridge model."""
    test = f.outer.eq(i)
    require(
        book["fold"] == i and test.equals(f[f"inner{i}"].eq(0)), "Mismatched test set."
    )
    audit.check_inner(f.assign(scored=True), inner, i)
    for key in ["id", "image_uid"]:
        require(
            f.groupby(key)[["outer", f"inner{i}"]].nunique().eq(1).all().all(),
            "Patient or film leakage.",
        )
    train = f[~test]
    x = stack(clinical.features(train, "B").to_numpy(float), inner[t].to_numpy(float))
    state = clinical.fit(x, train[t].to_numpy(int), alpha, continuous=3)
    z = uncalibrate(prob, book["cal"][t])
    x = stack(clinical.features(f[test], "B").to_numpy(float), z)
    return clinical.predict(state, x), state


def estimate(f, t, arms):
    f = f.assign(positive=f[t])
    scores = f[COHORT].copy()
    p, call, _, state = clinical.nested(f, "B")
    scores["clinical"], scores["call_clinical"] = p, call
    models = {"clinical": state}
    for field in rf.FIELDS:
        aligned, trained, _ = arms[field]
        require(
            aligned[["id", "side", "outer", "kl"]].equals(
                f[["id", "side", "outer", "kl"]]
            )
            and aligned[t].astype(bool).equals(f[t]),
            "Mismatched predictions.",
        )
        scores[field] = aligned["p_" + t]
        scores["call_" + field] = aligned["call_" + t].astype(bool)
        name = "clinical_" + field
        models[name] = {}
        for i in OUTER:
            book, inner = trained[i]
            ix = f.outer.eq(i)
            preds, fit = add_image(
                f,
                t,
                i,
                state[str(i)]["alpha"],
                inner,
                book,
                scores.loc[ix, field].to_numpy(),
            )
            models[name][str(i)] = fit
            scores.loc[ix, name] = preds
    require(
        not scores.duplicated(rf.KEY).any()
        and all(scores[m].between(0, 1).all() for m in MODELS),
        "Missing or duplicate predictions.",
    )
    return scores, models


def run(root, region, schemes):
    base = rf.checked_data(root)
    extra, _ = rf.extra_knees.checked(root, base)
    ref = rf.reference(root, region, base)
    require(
        ref.to_csv(index=False).encode()
        == audit.read(root / regional_labels.reference_file(region)),
        "Source regional label mismatch.",
    )
    for scheme in schemes:
        folds = rf.assignments(root, base, scheme)
        d = rf.cohort(base, ref, extra, folds)
        f = design(base, ref, folds, d)
        arms = {
            field: load_arm(root, region, scheme, field, d, ref) for field in rf.FIELDS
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
            scores, models = estimate(f, t, arms)
            dest = f"private/dev08/{region}/{scheme}/{t}"
            blob = scores.to_csv(index=False).encode()
            files[dest + ".csv"] = blob
            files[dest + ".json"] = json_bytes(models)
            info["predictions"][t] = {
                "table": digest(blob),
                "models": digest(files[dest + ".json"]),
            }
        files[f"outputs/dev08/{region}/{scheme}_models.json"] = json_bytes(info)
        publish(root, files)
        print("Checked paired models", region, scheme, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument(
        "--regions", choices=rf.REGIONS, nargs="+", default=list(rf.REGIONS)
    )
    cli.add_argument("--schemes", choices=rf.SCHEMES, nargs="+", default=rf.SCHEMES)
    a = cli.parse_args()
    with threadpool_limits(limits=1):
        for region in a.regions:
            run(a.root, region, a.schemes)
