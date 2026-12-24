"""Independent partition, calibration and raw-pixel replay of the medial tibial study."""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from . import extra_knees, medial_labels, tune_cache
from . import multitask_audit as audit
from . import plateau_cache as cache
from .crop_approval import digest
from .development import fit, predict
from .development_folds import INNER, OUTER, SEED, publish, require, verify
from .encode_cohort import checked_data
from .image_cohort import json_bytes
from .image_development import CHECKSUM

ARMS = ("whole_shallow", "whole_deep", "medial_shallow", "medial_deep")
DEEP = {"dw": 0, "pre": 2, "expand": 3}
FIELDS = [*cache.KEYS, *audit.PARTITION, "kl", "scored"]
TARGETS = list(audit.TARGETS)
KEY = audit.KEY


def reference(base, ref, extra, folds):
    """Rebuild the assignment of every knee, including paired auxiliary sides."""
    audit.check_folds(folds)
    require(
        base[KEY + ["kl"]].equals(ref[KEY + ["kl"]])
        and len(extra) > 0
        and extra.id.is_unique
        and extra.image_uid.is_unique,
        "Reference or auxiliary knees changed.",
    )
    # Each additional side comes from the same film as a single base knee.
    # Both knees must inherit every inner assignment as well as the outer one.
    other = base.loc[
        ~base.id.duplicated(keep=False), cache.KEYS + audit.PARTITION
    ].copy()
    other["side"] = other.side.map({"L": "R", "R": "L"})
    auxiliary = (
        extra[extra_knees.COLS]
        .merge(other, how="left", on=cache.KEYS, validate="one_to_one", sort=False)
        .assign(scored=False)
    )
    keep = ref.dominant.notna()
    expected = pd.concat(
        [base.assign(scored=keep)[FIELDS], auxiliary[FIELDS]], ignore_index=True
    )
    require(
        expected.equals(folds[FIELDS])
        and expected.groupby("id").image_uid.nunique().eq(1).all()
        and expected.groupby("image_uid").id.nunique().eq(1).all(),
        "Changed knee membership, grade, MRI label mask or grouped assignment.",
    )
    # -1 masks both MRI outcomes for every unscored knee.
    for t in TARGETS:
        expected[t] = -1
        expected.loc[expected.scored, t] = ref.loc[keep, t].to_numpy(int)
    require(
        expected[TARGETS].isin([-1, 0, 1]).all().all()
        and expected["size"].ge(expected.dominant).all(),
        "Invalid medial tibial MRI reference.",
    )
    return expected


def cohort(root):
    folder = root / cache.FOLDER
    base = checked_data(root)
    ref = medial_labels.labels(root, base)
    extra, _ = extra_knees.checked(root, base)
    original = audit.csv(audit.read(root / f"private/dev03/s{SEED}/folds.csv"))
    require(
        base[list(original)].equals(original)
        and ref.to_csv(index=False).encode()
        == audit.read(root / medial_labels.REFERENCE),
        "Original folds or MRI reference changed.",
    )
    verify(base, original)
    raw = audit.read(folder / "folds.csv")
    d = reference(base, ref, extra, audit.csv(raw))
    known = d[d.scored]
    require(
        (
            len(d),
            len(extra),
            len(known),
            known.id.nunique(),
            int(known["size"].sum()),
            int(known.dominant.sum()),
        )
        == (2607, 591, 1981, 1727, 245, 182),
        "Unexpected medial tibial cohort counts.",
    )
    for t in TARGETS:
        check = base.loc[ref.dominant.notna()].reset_index(drop=True)
        check["positive"] = known[t].to_numpy(bool)
        verify(check, known[list(original)].reset_index(drop=True))
    return d, digest(raw)


def align(d, raw):
    """Match the test fold and reference labels before comparing any scores."""
    scored = d.loc[d.scored].copy()
    scored["row"] = scored.index
    keys = KEY + ["outer", "kl", *TARGETS]
    require(
        len(raw) == len(scored)
        and not raw.duplicated(KEY).any()
        and not raw.isna().any().any(),
        "Missing or duplicated held-out predictions.",
    )
    for t in TARGETS:
        require(
            raw[f"p_{t}"].between(0, 1).all() and raw[f"call_{t}"].isin([0, 1]).all(),
            "Invalid lesion probabilities or calls.",
        )
    p = raw[audit.GRADES].to_numpy(float)
    require(
        ((p >= 0) & (p <= 1)).all() and np.allclose(p.sum(1), 1, rtol=0, atol=1e-6),
        "Invalid KL distribution.",
    )
    out = scored[keys + ["row"]].merge(raw, on=keys, validate="one_to_one", sort=False)
    require(
        len(out) == len(scored) and np.array_equal(out.row, scored.index),
        "Prediction key, outcome, grade or fold mismatch.",
    )
    return out


def calibration(d, i, inner, book):
    """Rebuild logistic recalibration and sensitivity cutoffs on the training rows."""
    audit.check_inner(d, inner, i)
    train = d.loc[d.scored & d.outer.ne(i)]
    y = train[TARGETS].to_numpy(int)
    z = inner[TARGETS].to_numpy(float)
    losses = np.asarray(book["losses"], float)
    loss = float(np.mean(np.logaddexp(0.0, z) - y * z))
    require(
        book["epoch"] == np.argmin(losses) + 1
        and np.isfinite(losses).all()
        and np.isclose(loss, losses.min(), rtol=1e-9, atol=1e-10),
        "Inner scores disagree with the selected epoch.",
    )
    for k, target in enumerate(TARGETS):
        x = z[:, k : k + 1]
        state = fit(x, y[:, k], 1e-6, continuous=1)
        saved = book["cal"][target]
        pos = np.sort(predict(state, x)[y[:, k] == 1])
        threshold = pos[len(pos) // 10]
        require(
            state.keys() == saved.keys()
            and all(
                np.allclose(v, saved[n], atol=1e-10, rtol=1e-9)
                for n, v in state.items()
            )
            and np.isclose(book["cut"][target], threshold, rtol=1e-9, atol=1e-10),
            "Training calibration coefficients or cutoffs differ.",
        )


@torch.no_grad()
def prepare(net, state, deep):
    """Insert learned weights into the unmodified spatial torchvision graph."""
    expected = {"tail.scale"} | {
        k + "." + suffix
        for k in (
            "tail.proj",
            "tail.norm",
            "head.shared.0",
            "head.lesion",
            "head.noncystic",
            "head.grade",
        )
        for suffix in ("weight", "bias")
    }
    if deep:
        expected.update(
            f"tail.{k}.{suffix}" for k in DEEP for suffix in ("weight", "bias")
        )
    require(
        set(state) == expected
        and all(torch.isfinite(t).all().item() for t in state.values()),
        "Wrong fine-tuning depth or invalid weights.",
    )
    if deep:
        block = net.features[-1][-1].block
        for name, index in DEEP.items():
            block[index].load_state_dict(
                {k: state[f"tail.{name}.{k}"] for k in ("weight", "bias")}
            )
    audit.prepare(net, state, graded=True)


def replay(root, area, d, source, arm, device, fold_hash, meta_hash):
    folder = root / cache.FOLDER
    blob = audit.read(folder / f"{arm}.csv")
    aligned = align(d, audit.csv(blob))
    provenance = {
        "arm": arm,
        "crop": area,
        "depth": arm.split("_")[1],
        "seed": SEED,
        "weights": CHECKSUM,
        "folds": fold_hash,
        "targets": digest(d[TARGETS].to_csv(index=False).encode()),
        "encodings": meta_hash,
        "source": digest(audit.read(root / medial_labels.REFERENCE)),
        "code": digest(Path(__file__).with_name("plateau_fit.py").read_bytes()),
    }
    # Reset all original layers on each comparison to prevent cross-arm carryover.
    net = tune_cache.pretrained(root).to(device, memory_format=torch.channels_last)
    results = []
    for i in OUTER:
        prefix = f"{arm}_{i}"
        state = audit.read(folder / (prefix + ".pt"))
        metadata = audit.read(folder / (prefix + ".json"))
        inner = audit.read(folder / (prefix + "_inner.csv"))
        book = json.loads(metadata)
        require(
            book["fold"] == i
            and book["seed"] == SEED + 100 * i
            and all(book["provenance"][k] == v for k, v in provenance.items())
            and book["checkpoint"] == digest(state)
            and book["inner_digest"] == digest(inner),
            "Checkpoint or calibration inputs changed.",
        )
        calibration(d, i, audit.csv(inner), book)
        prepare(
            net,
            torch.load(io.BytesIO(state), weights_only=True, map_location="cpu"),
            arm.endswith("_deep"),
        )
        held = aligned[aligned.outer.eq(i)]
        sample = held.drop_duplicates("id").sample(3, random_state=SEED + i)
        idx = sample.row.to_list()
        require(
            sample[KEY]
            .reset_index(drop=True)
            .equals(source.iloc[idx][KEY].reset_index(drop=True)),
            "Misaligned source crop.",
        )
        images = cache.pixels(root, source, area, idx)[:: cache.VIEWS]
        logits = net(
            images.contiguous(memory_format=torch.channels_last).to(device)
        ).cpu()
        errors = audit.verify_predictions(held, sample, logits, book)
        results.append(
            {
                "fold": i,
                "n_test": len(held),
                "n_replayed": len(sample),
                "epoch": book["epoch"],
                "max_error": errors,
                "checkpoint": digest(state),
                "manifest": digest(metadata),
                "inner": digest(inner),
            }
        )
    return {
        "scores": digest(blob),
        "provenance": provenance,
        "folds": fold_hash,
        "activation_manifest": meta_hash,
        "replay": results,
    }


@torch.no_grad()
def run(root, device):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    d, fold_hash = cohort(root)
    results = {}
    for area in cache.AREAS:
        listing = cache.source(root, area)
        raw = audit.read(root / cache.FOLDER / (area + ".json"))
        require(
            listing[cache.KEYS].equals(d[cache.KEYS])
            and json.loads(raw)["inputs"] == cache.input_info(listing, area),
            "Crop order or encoder metadata changed.",
        )
        for arm in ARMS:
            if arm.startswith(area + "_"):
                results[arm] = replay(
                    root, area, d, listing, arm, device, fold_hash, digest(raw)
                )
                print("Verified full pixel replay and calibration for", arm, flush=True)
    records = [x for arm in ARMS for x in results[arm]["replay"]]
    n = len(records)
    maximum = max(max(r["max_error"].values()) for r in records)
    count = sum(r["n_replayed"] for r in records)
    source = (
        "plateau_audit.py",
        "plateau_cache.py",
        "multitask_audit.py",
        "tune_cache.py",
        "medial_labels.py",
        "extra_knees.py",
        "development.py",
        "development_folds.py",
    )
    metadata = {
        "device": device,
        "torch": torch.__version__,
        "pretrained": CHECKSUM,
        "seed": SEED,
        "arms": results,
        "absolute_tolerance": audit.TOL,
        "maximum_error": maximum,
        "evaluations": count,
        "code": {f: digest(Path(__file__).with_name(f).read_bytes()) for f in source},
    }
    report = f"""# Medial tibial model checks

The four models shared the original five patient folds. All {len(OUTER)} outer and {len(OUTER) * len(INNER)} inner comparisons kept each participant and source film in one partition. The paired MRI analysis covered 1,981 knees from 1,727 participants. The other 626 knees provided KL supervision only. Both sides of the same film inherited identical assignments.

Training scores reproduced the selected validation loss, two calibration models and operating cutoffs for all {n} checkpoints. Every held-out prediction matched its reference knee, KL grade, MRI outcomes and test fold. All recorded calls matched their training cutoffs.

For each fold we sampled three distinct held-out participants by seed, using the same knees across comparisons. We reconstructed each complete spatial ConvNeXt-Tiny model and passed the original, unaugmented 224 × 224 inputs through it without cached activations. Over {count} crop evaluations, both calibrated lesion probabilities and all five KL probabilities agreed within {audit.TOL:g}. The largest absolute difference was {maximum:.3g}.

These checks assess implementation and split integrity. They do not assess anatomical crop quality or external validity.

[Replay details and digests](audit.json) · [MRI reference](labels.md)
"""
    publish(
        root,
        {
            "outputs/dev07/audit.md": report.encode(),
            "outputs/dev07/audit.json": json_bytes(metadata),
        },
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        run(args.root, args.device)
