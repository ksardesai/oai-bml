"""Reproduce whole-knee comparisons from the frozen OAI scores and compute sensitivity checks."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from threadpoolctl import threadpool_limits

from . import combined_compare as comp
from .development_folds import publish, require
from .paper_freeze import NAME, sha, verify

PFX = "outputs/" + NAME + "/data/"
KEY = ["id", "side"]
STUDIES = {
    "bml": ("size", 1917, 387),
    "proxy": ("dominant", 1917, 296),
    "coverage": ("all_size", 2016, 486),
}
SCORES = ("whole", "fusion", "clinical", "clinical_fusion")


def load(root, release):
    manifest = json.loads((release / "manifest.json").read_text())
    require(
        sha(Path(comp.__file__)) == manifest["sha256"]["code/oai/combined_compare.py"],
        "Different comparison code.",
    )
    private = release / "private"
    paired = pd.read_csv(
        private / "baseline04/paired.csv", dtype={"id": str, "project": str}
    )
    paired = paired.loc[~paired.hold_acquisition].reset_index(drop=True)
    hdrpath = root / "private/cohort01/header_qc.csv"
    views = pd.read_csv(
        hdrpath, usecols=["id", "view"], dtype=str, keep_default_na=False
    )
    paired = paired.merge(views, on="id", validate="many_to_one", how="left")
    require(
        len(paired) == 2016
        and paired["view"].isin(["PA", "AP", ""]).all()
        and paired["view"].eq("").sum() == 669
        and paired["view"].eq("AP").sum() == 64
        and not paired.duplicated(KEY).any(),
        "Unexpected image cohort.",
    )
    tables = {}
    for pop, (target, n, k) in STUDIES.items():
        sets = {}
        for s in comp.SCHEMES:
            a = pd.read_csv(
                private / f"dev10/whole/{s}/{target}.csv",
                dtype={"id": str, "project": str},
                float_precision="round_trip",
            )
            x = paired if pop == "coverage" else paired.loc[paired.dominant.notna()]
            data = a.merge(
                x[
                    KEY
                    + [
                        "site",
                        "kl",
                        "project",
                        "positive",
                        "dominant",
                        "jsn_m",
                        "jsn_l",
                        "days_to_mri_proxy",
                        "mri_discordant",
                        "person_fnih",
                        "view",
                    ]
                ].rename(columns={"positive": "observed"}),
                on=KEY + ["site", "kl", "project"],
                how="left",
                sort=False,
                validate="one_to_one",
            )
            require(
                len(data) == len(x) == n
                and data.observed.notna().all()
                and data.positive.sum() == k
                and data.positive.eq(
                    data["dominant" if pop == "proxy" else "observed"]
                ).all()
                and data.groupby("id").outer.nunique().eq(1).all()
                and (s != "site" or data.site.map(comp.CODES).equals(data.outer)),
                "Unexpected reference or allocation.",
            )
            sets[s] = data
        tables[pop] = sets
    return tables, sha(hdrpath)


def masks(d):
    yield from comp.previous.eligible(d)
    for label, yes in [
        ("Interval 0-30 days", d.days_to_mri_proxy.between(0, 30)),
        ("No discrepant size read", ~d.mri_discordant),
        ("Excluding AP tags", ~d["view"].eq("AP")),
        ("PA-tagged only", d["view"].eq("PA")),
        ("No FNIH participant", ~d.person_fnih),
    ]:
        yield label, yes, ()
    yield (
        "Within site, KL and both JSN",
        np.ones(len(d), bool),
        ("site", "kl", "jsn_m", "jsn_l"),
    )


def check_history(df, prior):
    key = ["group", "scheme", "metric"]
    shared = df.merge(prior, on=key, validate="one_to_one", suffixes=("_new", "_old"))
    require(
        len(shared) == len(prior) and len(prior) > 0, "Prior comparisons incomplete."
    )
    for col in [
        "positive",
        "people",
        "knees",
        "positive_people",
        "valid_draws",
        "auroc",
        "low",
        "high",
        "pairs",
    ]:
        require(
            np.allclose(
                shared[col + "_new"],
                shared[col + "_old"],
                equal_nan=True,
                atol=1e-10,
                rtol=0,
            ),
            "Published estimates changed.",
        )


def summaries(release, pop, tables):
    rows = []
    for name, mask, strata in masks(tables["site"]):
        sel = {s: d.loc[mask] for s, d in tables.items()}
        rows.extend(
            dict(population=pop, group=name, **z)
            for z in comp.bootstrap(sel, "whole", strata)
        )
    frame = pd.DataFrame(rows)
    folder = release / "outputs/dev10"
    if pop == "coverage":
        old = (
            pd.read_csv(folder / "all_size.csv")
            .query('region == "whole"')
            .assign(group="All")
        )
    else:
        old = pd.read_csv(folder / "whole/contrasts.csv")
        old = old[old.target.eq(STUDIES[pop][0])]
    check_history(frame, old)
    return frame


def graph_data(d):
    y = d.positive.to_numpy(int)
    points = {}
    bins = []
    for name in SCORES:
        p = d[name].to_numpy(float)
        require(
            np.isfinite(p).all() and np.all((p > 0) & (p < 1)),
            "Invalid risk estimates.",
        )
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        points[name] = {
            "roc": [fpr.tolist(), tpr.tolist()],
            "pr": [recall.tolist(), precision.tolist()],
            "auroc": roc_auc_score(y, p),
            "ap": average_precision_score(y, p),
            "prev": float(y.mean()),
        }
        for k, ix in enumerate(np.array_split(np.argsort(p, kind="stable"), 10)):
            bins.append(
                {
                    "model": name,
                    "decile": k + 1,
                    "knees": len(ix),
                    "positive": int(y[ix].sum()),
                    "expected": p[ix].mean(),
                    "observed": y[ix].mean(),
                }
            )
    return points, bins


def run(root):
    released = verify(root)
    data, hdr = load(root, released)
    summaries_list = []
    calibration = []
    curves = {}
    for p, tables in data.items():
        frame = summaries(released, p, tables)
        summaries_list.append(frame)
        curves[p], bins = graph_data(tables["site"])
        calibration.extend(dict(population=p, **row) for row in bins)
        print(
            "Replicated published AUROCs and paired intervals",
            p,
            len(frame),
            flush=True,
        )
    require(
        data["bml"]["site"][KEY].equals(data["proxy"]["site"][KEY]),
        "Knee mismatch between endpoints.",
    )
    delta = data["proxy"]["site"].fusion - data["bml"]["site"].fusion
    stats = {
        "header_source_sha256": hdr,
        "snapshot_sha256": sha(released / "manifest.json"),
        "knees": len(delta),
        "non_nested_image_probabilities": int((delta > 0).sum()),
        "above_0.01": int((delta > 0.01).sum()),
        "above_0.05": int((delta > 0.05).sum()),
    }
    publish(
        root,
        {
            PFX + "site_and_patient.csv": pd.concat(summaries_list)
            .to_csv(index=False)
            .encode(),
            PFX + "calibration.csv": pd.DataFrame(calibration)
            .to_csv(index=False)
            .encode(),
            PFX + "checks.json": json.dumps(stats, indent=2).encode(),
            "private/paper_work/curves.json": json.dumps(curves).encode(),
        },
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    with threadpool_limits(limits=1):
        run(parser.parse_args().root)
