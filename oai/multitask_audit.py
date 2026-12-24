"""Verify multi-task partitions and independently replay held-out grayscale crops."""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch import nn

from .component_training import confirm, labels
from .crop_approval import digest
from .development import predict
from .development_folds import INNER, OUTER, SEED, publish, require
from .encode_cohort import checked_data
from .image_cohort import json_bytes
from .image_development import CHECKSUM
from .repeat_folds import SEEDS
from .tune_audit import pixels
from .tune_cache import pretrained
from .tune_model import loaded

ARMS = ("joint", "dual", "more", "early")
TARGETS = ("size", "dominant")
KEY = ["id", "side"]
PARTITION = ["outer", *(f"inner{i}" for i in OUTER)]
GRADES = [f"p_kl{i}" for i in range(5)]
TOL = 1e-4


def read(path):
    require(
        path.is_file() and not any(p.is_symlink() for p in (path, *path.parents[:3])),
        "Missing or unsafe replay artifact.",
    )
    return path.read_bytes()


def csv(payload):
    return pd.read_csv(
        io.BytesIO(payload),
        dtype={"id": str, "image_uid": str},
        float_precision="round_trip",
    )


def check_folds(folds):
    """Include the KL-only rows when excluding shared participants and source films."""
    require(
        not folds.duplicated(KEY).any()
        and not folds.isna().any().any()
        and folds.scored.isin([True, False]).all()
        and folds.side.isin(["L", "R"]).all()
        and folds.kl.isin(range(5)).all()
        and set(folds.outer) == set(OUTER),
        "Invalid rows in arm partitions.",
    )
    for key in ("id", "image_uid"):
        require(
            folds.groupby(key)[PARTITION].nunique().eq(1).all().all(),
            "Shared participant or image across outer or inner partitions.",
        )
    for i in OUTER:
        test = folds.outer.eq(i)
        inner = folds[f"inner{i}"]
        require(
            inner.eq(0).equals(test)
            and set(inner[~test]) == set(INNER)
            and set(inner[folds.scored.astype(bool)]) == {0, *INNER},
            "Invalid outer holdout or missing inner group.",
        )


def align(full, ref, folds, scores, arm, extra=None):
    check_folds(folds)
    source = full.assign(
        size=ref.positive, dominant=ref.dominant, scored=ref.dominant.notna()
    )
    if arm == "early":
        source["scored"] &= source.kl.isin([0, 1])
    keys = KEY + ["image_uid", *PARTITION, "kl", "scored"]
    expected = source.loc[source.scored, keys]
    if arm in ("more", "early"):
        require(
            extra is not None and not extra.empty, "Missing contralateral membership."
        )
        # Map from the opposite knee by subject, study image and reversed side.
        only = full.loc[
            ~full.id.duplicated(keep=False), KEY + ["image_uid", *PARTITION]
        ].copy()
        only["side"] = only.side.map({"L": "R", "R": "L"})
        extras = extra[KEY + ["image_uid", "kl"]].merge(
            only, on=KEY + ["image_uid"], validate="one_to_one"
        )
        require(len(extras) == len(extra), "Unlinked contralateral row.")
        expected = pd.concat(
            [source[keys], extras.assign(scored=False)], ignore_index=True
        )
    checked = expected[keys].merge(folds[keys], on=keys, validate="one_to_one")
    require(
        len(checked) == len(folds) == len(expected),
        "Multi-task enrollment, film, KL or split assignments differ from reference.",
    )
    matched = source[source.scored].copy()
    matched["dominant"] = matched.dominant.astype(bool)
    counts = (887, 46, 25) if arm == "early" else (1917, 387, 296)
    require(
        (len(matched), int(matched["size"].sum()), int(matched.dominant.sum()))
        == counts
        and len(matched) == len(scores)
        and not scores.duplicated(KEY).any()
        and not scores.isna().any().any(),
        "Incorrect prediction count or key.",
    )
    for t in TARGETS:
        require(
            scores[t].isin([0, 1]).all()
            and scores[f"p_{t}"].between(0, 1).all()
            and scores[f"call_{t}"].isin([0, 1]).all(),
            "Invalid MRI outcome or prediction.",
        )
        scores[t] = scores[t].astype(bool)
    if arm != "dual":
        p = scores[GRADES].to_numpy(float)
        require(
            np.all((p >= 0) & (p <= 1)) and np.allclose(p.sum(1), 1, atol=1e-6, rtol=0),
            "Invalid KL probabilities.",
        )
    else:
        require(not set(GRADES).intersection(scores), "Unexpected KL predictions.")
    fields = KEY + ["outer", "kl", *TARGETS]
    joined = matched[fields + ["path", "sha256"]].merge(
        scores, on=fields, validate="one_to_one"
    )
    require(len(joined) == len(matched), "Score assignments or MRI labels differ.")
    return joined


def target_hash(folds, scored):
    y = folds[KEY].merge(
        scored[KEY + list(TARGETS)], how="left", on=KEY, validate="one_to_one"
    )
    require(
        y[list(TARGETS)].notna().all(axis=1).equals(folds.scored.astype(bool)),
        "Incomplete reference labels or unexpected MRI training labels.",
    )
    # Recover the sentinel mask in model fitting order. Neither lesion target
    # is used on a row reserved for auxiliary KL supervision.
    targets = y[list(TARGETS)].astype("Int64").fillna(-1)
    return digest(targets.to_csv(index=False).encode())


def check_inner(folds, inner, i):
    training = folds.loc[
        folds.scored.astype(bool) & folds.outer.ne(i), KEY + [f"inner{i}"]
    ].rename(columns={f"inner{i}": "inner"})
    require(
        training.reset_index(drop=True).equals(inner[list(training)])
        and np.isfinite(inner[list(TARGETS)].to_numpy(float)).all(),
        "Invalid training predictions, inner assignments or held-out subjects.",
    )


@torch.no_grad()
def prepare(net, state, graded):
    """Insert the saved projection and heads directly into spatial torchvision."""
    block = net.features[-1][-1]
    block.block[5].weight.copy_(state["tail.proj.weight"])
    block.block[5].bias.copy_(state["tail.proj.bias"])
    block.layer_scale.copy_(state["tail.scale"][:, None, None])
    net.classifier[0].weight.copy_(state["tail.norm.weight"])
    net.classifier[0].bias.copy_(state["tail.norm.bias"])
    # Dropout is the identity at inference. Concatenate linear rows to evaluate
    # both lesion logits and the optional five KL logits in one projection.
    names = ["head.lesion", "head.noncystic"]
    if graded:
        names.append("head.grade")
    head = nn.Sequential(
        nn.Linear(768, 32), nn.GELU(), nn.Linear(32, 7 if graded else 2)
    )
    for key in ("weight", "bias"):
        getattr(head[0], key).copy_(state["head.shared.0." + key])
        getattr(head[2], key).copy_(torch.cat([state[n + "." + key] for n in names]))
    net.classifier[-1] = head.to(block.layer_scale.device)
    net.requires_grad_(False).eval()


def verify_predictions(held, sample, logits, book):
    errors = {}
    require(
        logits.shape == (len(sample), 7 if GRADES[0] in held else 2)
        and torch.isfinite(logits).all().item(),
        "Invalid reconstructed output.",
    )
    for k, t in enumerate(TARGETS):
        cut = book["cut"][t]
        require(
            0 <= cut <= 1 and np.array_equal(held["p_" + t] >= cut, held["call_" + t]),
            "Saved calls do not match the training cutoff.",
        )
        p = predict(book["cal"][t], logits[:, k : k + 1].numpy().astype(float))
        errors[t] = np.abs(p - sample["p_" + t].to_numpy())
    if GRADES[0] in held:
        kl = logits[:, 2:].double().softmax(1).numpy()
        errors["kl"] = np.abs(kl - sample[GRADES].to_numpy(float))
    for values in errors.values():
        require(
            np.isfinite(values).all() and values.max() < TOL,
            "Full spatial reconstruction disagrees with stored predictions.",
        )
    return {key: float(err.max()) for key, err in errors.items()}


@torch.no_grad()
def run(root, device, arms, seed=None):
    require(
        arms and len(set(arms)) == len(arms) and set(arms) <= set(ARMS), "Invalid arms."
    )
    selected = tuple(k for k in ARMS if k in arms)
    seeds = SEEDS if seed is None else (seed,)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    base = checked_data(root)
    ref = labels(root, base)
    confirm(root, base, ref)
    extra = None
    if {"early", "more"}.intersection(selected):
        from . import extra_knees

        extra = extra_knees.read(root, base)[0]
    net = pretrained(root).to(device, memory_format=torch.channels_last)
    trace, digests = [], {}
    for s in seeds:
        _, full = loaded(root, base, s)
        folder = root / f"private/dev06/s{s}"
        for arm in selected:
            partition = read(folder / f"{arm}_folds.csv")
            output = read(folder / f"{arm}.csv")
            folds = csv(partition)
            d = align(full, ref, folds, csv(output), arm, extra)
            expected_targets = target_hash(folds, d)
            digests[f"{s}/{arm}"] = {
                "partition": digest(partition),
                "scores": digest(output),
                "targets": expected_targets,
                "kl_only_knees": int((~folds.scored.astype(bool)).sum()),
            }
            for i in OUTER:
                pt = read(folder / f"{arm}_{i}.pt")
                meta = read(folder / f"{arm}_{i}.json")
                inner = read(folder / f"{arm}_{i}_inner.csv")
                book = json.loads(meta)
                provenance = book["provenance"]
                require(
                    digest(pt) == book["checkpoint"]
                    and book["fold"] == i
                    and digest(inner) == book["inner_digest"]
                    and provenance["arm"] == arm
                    and provenance["split"] == s
                    and provenance["weights"] == CHECKSUM
                    and provenance["folds"] == digest(partition)
                    and provenance["targets"] == expected_targets,
                    "Checkpoint digest or fold mismatch.",
                )
                check_inner(folds, csv(inner), i)
                state = torch.load(
                    io.BytesIO(pt), map_location="cpu", weights_only=True
                )
                prepare(net, state, arm != "dual")
                held = d[d.outer.eq(i)]
                sample = held.drop_duplicates("id").sample(3, random_state=s + i)
                logits = net(pixels(root, sample).to(device)).cpu()
                errors = verify_predictions(held, sample, logits, book)
                trace.append(
                    {
                        "arm": arm,
                        "seed": s,
                        "outer": i,
                        "scored_knees": len(held),
                        "pixels_checked": len(sample),
                        "max_error": errors,
                        "checkpoint": digest(pt),
                        "manifest": digest(meta),
                    }
                )
            print("Verified grouped folds and spatial replay for", arm, s, flush=True)
    n = len(trace)
    maximum = max(max(r["max_error"].values()) for r in trace)
    tests = sum(r["pixels_checked"] for r in trace)
    metadata = {
        "device": device,
        "torch": torch.__version__,
        "arms": selected,
        "seeds": seeds,
        "checkpoints": trace,
        "inputs": digests,
        "absolute_tolerance": TOL,
        "max_spatial_abs_error": maximum,
        "code_sha256": {
            p: digest(Path(__file__).with_name(p).read_bytes())
            for p in (
                "multitask_audit.py",
                "tune_audit.py",
                "tune_cache.py",
                "component_training.py",
                "encode_cohort.py",
                "development.py",
                "development_folds.py",
                "repeat_folds.py",
            )
        },
    }
    scope = ""
    if "early" in selected:
        scope = (
            " The early model uses both MRI outcomes on the 887 matched KL 0–1 knees. "
            "Its recorded training labels mask both outcomes on every other knee."
        )
    repetitions = (
        "one patient split" if len(seeds) == 1 else f"{len(seeds)} patient splits"
    )
    report = f"""# Multi-task image replay

The {", ".join(selected)} models passed {n} outer and {n * len(INNER)} inner partition checks across {repetitions}. No participant or source image crossed a training and held-out boundary, including any rows used only for KL supervision. The scored knees, MRI outcomes and KL grades agree with the matched reference. All saved MRI calls agree with the recorded cutoffs.{scope}

Three held-out patients per checkpoint were sampled by split seed and fold, independent of outcome. The full spatial ConvNeXt-Tiny model processed the original grayscale crops without cached features. Across {tests} crop evaluations, both calibrated MRI probabilities and all available KL probabilities matched the saved values within {TOL:g}. The largest absolute difference was {maximum:.3g}. The same crops can recur across models or splits. This checks implementation consistency and does not establish clinical validity.

[Replay details and file digests](audit.json)
"""
    destinations = {ARMS[:2]: "main", ARMS[:3]: "more", ARMS: "all"}
    folder = destinations.get(selected, "audit_" + "_".join(selected))
    if seed is not None:
        folder += f"_s{seed}"
    prefix = f"outputs/dev06/{folder}/"
    publish(
        root,
        {
            prefix + "audit.md": report.encode(),
            prefix + "audit.json": json_bytes(metadata),
        },
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS[:2])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    opts = parser.parse_args()
    with threadpool_limits(limits=1):
        run(opts.root, opts.device, opts.arms, opts.seed)
