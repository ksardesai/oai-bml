"""Evaluate the frozen BML models on all size-graded knees, without imputing composition."""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from . import combined_compare as stats
from . import combined_fit as ff
from . import combined_scores as scores
from . import development as clinical
from . import multitask_audit as audit
from . import regional_audit
from .crop_approval import digest
from .development_folds import OUTER, publish, require
from .fusion_audit import direct
from .image_cohort import json_bytes, stack

OUT = "outputs/dev10/"
KEYS = scores.rs.COHORT


def population(base, ref, folds, study, paired, region):
    """Extend the size evaluation only. Check the original scored population first."""
    keys = ff.cache.KEYS
    keep = ref.dominant.notna()
    require(
        len(base) == len(ref)
        and ref.index.equals(pd.RangeIndex(len(ref)))
        and base[["id", "side", "kl"]].equals(ref[["id", "side", "kl"]])
        and not base.duplicated(["id", "side"]).any()
        and ref["size"].isin([0, 1]).all()
        and keep.equals(study.scored.iloc[: len(base)])
        and not study.scored.iloc[len(base) :].any()
        and base[keys].equals(study[keys].iloc[: len(base)])
        and folds.equals(study[ff.basefit.FOLDS].iloc[: len(base)])
        and ref.loc[~keep, "project"].eq("30").all()
        and ref.loc[~keep, "size"].eq(1).all(),
        "Incompatible size cohort, scored mask or partition.",
    )
    d = base.assign(
        positive=ref["size"].astype(bool), project=ref.project, outer=folds.outer
    )[KEYS].copy()
    require(
        d[keep].reset_index(drop=True).equals(paired[KEYS]),
        "Changed matched reference.",
    )
    for m in stats.MODELS[region]:
        d[m] = np.nan
        d.loc[keep, m] = paired[m].to_numpy()
    return d, keep


def check_and_extend(d, keep, ix, model, values):
    """Store only new predictions, after replaying this fold's previously scored knees."""
    old = keep.iloc[ix].to_numpy(bool)
    require(
        len(ix) == len(values)
        and len(np.unique(ix)) == len(ix)
        and old.any()
        and np.isfinite(values).all()
        and ((values >= 0) & (values <= 1)).all()
        and d.loc[ix[~old], model].isna().all()
        and np.allclose(d.loc[ix[old], model], values[old], atol=audit.TOL, rtol=0),
        "Overlapping, changed or missing held-out predictions.",
    )
    d.loc[ix[~old], model] = values[~old]


def extend(root, base, extra, ref, features, region, scheme, paired):
    folds = ff.basefit.assignments(root, base, scheme)
    study = ff.basefit.cohort(base, ref, extra, folds)
    folder = root / f"private/dev10/{region}/{scheme}"
    require(
        study[ff.FOLD_KEYS].equals(audit.csv(audit.read(folder / "folds.csv"))),
        "Saved split changed.",
    )
    study["site"] = study.id.map(base.drop_duplicates("id").set_index("id").site)
    regional_audit.grouped(study, scheme == "site")
    d, keep = population(base, ref, folds, study, paired, region)
    states = json.loads(audit.read(folder / "size.json"))
    clinical_x = clinical.features(base, "B").to_numpy(float)
    for i in OUTER:
        ix = d.index[d.outer.eq(i)].to_numpy()
        check_and_extend(
            d,
            keep,
            ix,
            "clinical",
            clinical.predict(states["clinical"][str(i)], clinical_x[ix]),
        )
    for arm in ff.ARMS[region]:
        _, books, manifest = scores.load_arm(root, region, scheme, arm, study, ref)
        images = {name: features[name] for name in ff.inputs_for(region, arm)}
        require(
            all(
                data[0][ff.cache.KEYS].equals(study[ff.cache.KEYS])
                and data[3] == manifest["encodings"][k]
                for k, data in images.items()
            ),
            "Invalid image order or feature provenance.",
        )
        for i in OUTER:
            ix = d.index[d.outer.eq(i)].to_numpy()
            raw = audit.read(folder / f"{arm}_{i}.pt")
            book = books[i][0]
            require(digest(raw) == book["checkpoint"], "Mismatched model.")
            weights = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
            z = direct(weights, images, ix)[:, ff.TARGETS.index("size")]
            name = "clinical_" + arm
            p = clinical.predict(book["cal"]["size"], z[:, None])
            q = clinical.predict(states[name][str(i)], stack(clinical_x[ix], z))
            check_and_extend(d, keep, ix, arm, p)
            check_and_extend(d, keep, ix, name, q)
    require(
        d[list(stats.MODELS[region])].notna().all().all(),
        "Incomplete size predictions.",
    )
    return d


def report(agg):
    lines = [
        "# BML sensitivity analysis using all available size grades",
        "",
        "This post hoc check includes all 2,016 baseline knees from 1,752 people. It restores 67 lateral and 99 whole-knee size-positive knees excluded from their paired analyses because the MRI project lacked cyst composition. The outcomes still require a size grade of 2 or 3. No BME status was inferred.",
        "",
        "Each additional knee was scored by its own held-out model. No training, threshold selection or recalibration was repeated. The held-out participant and film were absent from that model's training, including the auxiliary KL examples. Predictions from the paired analysis were retained after replay. This tests how discrimination changes with coverage. It does not test training on more BML-positive knees.",
        "",
        "The pooled site result uses five enrollment codes held out in turn. The patient result averages three grouped five-fold assignments. The paired 95% intervals resample participants 2,000 times with the scores held fixed.",
    ]
    for r, title, arms in [
        (
            "lateral",
            "Lateral compartment",
            {
                "tibia": "Tibial crop",
                "femur": "Femoral crop",
                "fusion": "Both lateral crops",
            },
        ),
        (
            "whole",
            "Whole tibiofemoral knee",
            {
                "whole": "Standard knee image",
                "medial": "Medial pair",
                "lateral": "Lateral pair",
                "fusion": "All four crops",
            },
        ),
    ]:
        sub = agg[agg.region == r]
        row = sub.iloc[0]
        lines.extend(
            [
                "",
                "## " + title,
                "",
                f"{row.positive} positive knees from {row.positive_people} participants.",
                "",
                "| Input | Site AUROC | Combined crops minus this input (95% interval) | Patient AUROC | Combined crops minus this input (95% interval) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for code, label in [
            *arms.items(),
            ("clinical", "Conventional"),
            ("clinical_fusion", "Conventional plus combined crops"),
        ]:
            fields = [label]
            for s in ["site", stats.MEAN]:
                by = sub[sub.scheme == s].set_index("metric")
                fields.append(f"{by.loc[code, 'auroc']:.3f}")
                delta = "—"
                if code in arms and code != "fusion":
                    z = by.loc["fusion minus " + code]
                    delta = f"{z.auroc:+.4f} ({z.low:+.4f} to {z.high:+.4f})"
                fields.append(delta)
            lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(
        [
            *lines,
            "",
            "[Matched comparisons](comparison.md) · [Extended estimates](all_size.csv) · [Coverage](labels.md)",
            "",
        ]
    )


def run(root, regions, schemes):
    torch.set_num_threads(1)
    base = ff.basefit.checked_data(root)
    extra = ff.basefit.extra_knees.checked(root, base)[0]
    features = {
        name: ff.features(root, name)
        for name in dict.fromkeys(
            k for r in regions for arm in ff.ARMS[r] for k in ff.inputs_for(r, arm)
        )
    }
    rows = []
    artifacts = {}
    for region in regions:
        ref = ff.reference(root, region)
        tables, hashes = stats.load(root, region, schemes)
        extended = {}
        for s in schemes:
            x = extend(root, base, extra, ref, features, region, s, tables["size"][s])
            extended[s] = x
            key = f"private/dev10/{region}/{s}/all_size.csv"
            buf = x.to_csv(index=False).encode()
            artifacts[key] = {"source": hashes[s], "sha256": digest(buf)}
            publish(root, {key: buf})
        result = stats.bootstrap(extended, region)
        rows.extend({"region": region, **z} for z in result)
        print(
            "Restored BML coverage",
            region,
            int(x.positive.sum()),
            "of",
            len(x),
            [
                (z["metric"], round(z["auroc"], 4))
                for z in result
                if z["scheme"] == "site" and z["metric"] in ff.ARMS[region]
            ],
            flush=True,
        )
    if tuple(regions) != tuple(ff.REGIONS) or tuple(schemes) != tuple(ff.SCHEMES):
        return
    agg = pd.DataFrame(rows)
    publish(
        root,
        {
            OUT + "all_size.csv": agg.to_csv(index=False).encode(),
            OUT + "all_size.md": report(agg).encode(),
            OUT + "all_size_inputs.json": json_bytes(artifacts),
        },
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--regions", nargs="+", choices=ff.REGIONS, default=ff.REGIONS)
    cli.add_argument("--schemes", nargs="+", choices=ff.SCHEMES, default=ff.SCHEMES)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        run(args.root, args.regions, args.schemes)
