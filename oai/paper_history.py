"""Replay the original patient split with the archived development predictions only."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from . import compare_images as original
from . import compare_tuning as tuning
from .compare_expanded import ranker
from .development import DRAWS
from .development_folds import SEED, publish, require
from .multitask_audit import read

OUT = "outputs/manuscript01/data/"
MODELS = ("A", *tuning.MODELS)
METRICS = (*MODELS, "D minus B", "U minus B")
KEYS = ["id", "side", "outer", "positive", "kl"]


def combine(early, later):
    """Require the historical A–D and B–U analyses to use identical test knees."""
    require(
        len(early) == len(later) > 0
        and all(
            not t.duplicated(["id", "side"]).any()
            and t.groupby("id").outer.nunique().eq(1).all()
            and t.positive.isin([0, 1]).all()
            and t.kl.isin(range(5)).all()
            for t in [early, later]
        ),
        "Changed patient assignments or knee labels.",
    )
    d = later[KEYS + list(tuning.MODELS)].merge(
        early[KEYS + list("ABCD")],
        on=KEYS,
        suffixes=("", "_earlier"),
        validate="one_to_one",
    )
    require(
        len(d) == len(early)
        and all(d[m].equals(d[m + "_earlier"]) for m in "BCD")
        and all(d[m].between(0, 1).all() for m in MODELS),
        "Original model, label or fold mismatch.",
    )
    return d[KEYS + list(MODELS)]


def authenticated(root):
    """Verify original folds, coefficient replay, scores and archived SHA-256 digests."""
    early, original_hashes = original.load(root)
    repeats, hashes = tuning.load(root)
    manifest = json.loads(read(root / "outputs/dev03/evaluation.json"))
    previous = json.loads(read(root / "outputs/dev02/evaluation.json"))
    locked = json.loads(read(root / "outputs/dev03/repeat_frozen.json"))["hashes"]
    require(
        original_hashes == previous["inputs_sha256"]
        and hashes == manifest["inputs_sha256"]
        and manifest["bootstrap_seed"] == previous["seed"] == SEED
        and manifest["draws"] == previous["draws"] == DRAWS
        and locked["private/dev01/ab_oof.csv"] == original_hashes["tabular"]
        and locked["private/dev01/ab_fits.json"] == original_hashes["coefficients"]
        and locked["private/dev02/image_oof.csv"] == original_hashes["images"]
        and hashes[f"dev03/s{SEED}/folds.csv"] == original_hashes["folds"]
        and locked[f"private/dev03/s{SEED}/frozen.csv"]
        == hashes[f"dev03/s{SEED}/frozen.csv"],
        "Archived validation inputs or settings changed.",
    )
    d = combine(early, repeats[SEED])
    require(
        (len(d), d.id.nunique(), int(d.positive.sum())) == (2016, 1752, 486),
        "Unexpected denominator.",
    )
    return d


def summarize(d, within=False, draws=DRAWS):
    """Rank predictions jointly and draw people with all of their eligible knees."""
    people, who = np.unique(d.id, return_inverse=True)
    y = d.positive.to_numpy(int)
    codes = d.kl.to_numpy(int) if within else np.zeros(len(y), int)
    strata = [codes == k for k in np.unique(codes)]
    pairs = np.array([int(y[g].sum()) * int((1 - y[g]).sum()) for g in strata])
    require(
        pairs.sum() > 0 and draws > 0, "No comparable case-control pairs or resamples."
    )
    scores = d[list(MODELS)].to_numpy(float).T
    scorers = [ranker(y, p, codes) for p in scores]

    def values(weights):
        z = np.column_stack([fn(weights) for fn in scorers])
        return np.column_stack([z, z[:, 3] - z[:, 1], z[:, 5] - z[:, 1]])

    point = values(np.ones((1, len(d))))[0]
    check = [
        sum(
            n * roc_auc_score(y[g], p[g])
            for g, n in zip(strata, pairs, strict=True)
            if n
        )
        / pairs.sum()
        for p in scores
    ]
    require(
        np.allclose(check, point[: len(MODELS)], rtol=0, atol=1e-12),
        "Independent AUROC check failed.",
    )
    rng = np.random.default_rng(SEED)
    boot = np.empty((draws, len(METRICS)))
    for offset in range(0, draws, 100):
        count = min(draws - offset, 100)
        indices = rng.integers(len(people), size=(count, len(people)))
        weights = np.stack([np.bincount(i, minlength=len(people)) for i in indices])
        boot[offset : offset + count] = values(weights[:, who])
    valid = boot[np.isfinite(boot).all(axis=1)]
    require(len(valid) > 0, "No resample had comparable pairs.")
    lo, hi = np.percentile(valid, [2.5, 97.5], axis=0)
    return pd.DataFrame(
        {
            "group": original.WITHIN if within else "All",
            "seed": SEED,
            "metric": METRICS,
            "knees": len(d),
            "people": len(people),
            "positive": int(y.sum()),
            "pairs": int(pairs.sum()),
            "valid_draws": len(valid),
            "auroc": point,
            "low": lo,
            "high": hi,
        }
    )


def verify_history(root, frame):
    fields = ["auroc", "low", "high", "valid_draws"]
    expected = frame.set_index(["group", "metric"], verify_integrity=True)
    for folder, metrics, groups in [
        ("dev01", ("A", "B"), ("All",)),
        ("dev02", ("A", "B", "C", "D", "D minus B"), ("All", original.WITHIN)),
        ("dev03", (*tuning.MODELS, "D minus B", "U minus B"), ("All", original.WITHIN)),
    ]:
        old = pd.read_csv(root / "outputs" / folder / "intervals.csv")
        if folder == "dev03":
            old = old[old.seed.eq(SEED)]
        old = old.set_index(["group", "metric"], verify_integrity=True)
        keys = pd.MultiIndex.from_product([groups, metrics])
        require(
            np.allclose(
                expected.loc[keys, fields], old.loc[keys, fields], rtol=0, atol=1e-12
            ),
            "New estimates disagree with archived development intervals.",
        )


def report(frame):
    index = frame.set_index(["group", "metric"], verify_integrity=True)
    names = {
        "A": "Age, sex and BMI",
        "B": "A plus KL and both joint-space narrowing grades",
        "C": "Image only, frozen encoder",
        "D": "B plus frozen-encoder image score",
        "T": "Image only, fine-tuned encoder",
        "U": "B plus fine-tuned image score",
        "D minus B": "Added value of frozen-encoder score",
        "U minus B": "Added value of fine-tuned score",
    }
    lines = [
        "# Original single-image development analysis",
        "",
        f"The original five-fold split (seed {SEED}) included 2,016 knees from 1,752 participants, of which 486 knees met the MRI definition of a tibiofemoral BML (at least one of ten MOAKS size grades ≥2). Both knees of each participant remained together. Every row uses the same held-out knees. The planned contrast was the change in AUROC after adding an image score to B.",
        "",
        "| Code | Model or paired change | Overall AUROC or change (95% CI) | Within KL (95% CI) |",
        "|---|---|---:|---:|",
    ]
    for m in METRICS:
        fmt = "+.4f" if "minus" in m else ".4f"

        def cell(g, m=m, fmt=fmt):
            a = index.loc[g, m]
            return f"{a.auroc:{fmt}} ({a.low:{fmt}} to {a.high:{fmt}})"

        lines.append(
            f"| {m.replace(' minus ', ' − ')} | {names[m]} | {cell('All')} | {cell(original.WITHIN)} |"
        )
    lines.extend(
        [
            "",
            "Within-KL concordance gives each eligible positive–negative pair sharing the same KL grade equal weight. The percentile intervals use 2,000 paired participant bootstrap samples, including all knees and models for each sampled person. Intervals condition on the fitted scores and exclude variation from retraining or architecture selection.",
            "",
            "These development models used one whole-knee radiograph crop per knee. C used a frozen ImageNet ConvNeXt-Tiny encoder. T fine-tuned its final projection, channel scales and normalization. D and U each combined conventional features with one training-side cross-fitted image score. The later four-crop experiment changed the image inputs and used joint MRI and KL supervision. It used 1,917 knees with known composition-based status for both MRI losses and subsequently extended BML evaluation to all 2,016 knees. The original and later analyses reuse participants and cannot establish independent replication.",
            "",
            "The original predictions and partitions from dev01–03 were checked against archived digests, matched on participant, side, fold, KL and outcome, and rescored without fitting. Original intervals reproduced at numerical tolerance. [Full estimates](history.csv) · [Earlier development report](../../dev03/comparison.md)",
            "",
        ]
    )
    return "\n".join(lines)


def run(root):
    d = authenticated(root)
    result = pd.concat(
        [summarize(d, within) for within in (False, True)], ignore_index=True
    )
    verify_history(root, result)
    publish(
        root,
        {
            OUT + "history.csv": result.to_csv(index=False).encode(),
            OUT + "history.md": report(result).encode(),
        },
    )
    print("Verified historical predictions and original-split AUROCs.")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    with threadpool_limits(limits=1):
        run(parser.parse_args().root)
