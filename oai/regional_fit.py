"""Original-depth ConvNeXt models in four regions with paired X-ray controls."""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from . import extra_knees, medial_labels, multitask, tune_cache
from . import multitask_audit as audit
from . import plateau_audit as replay
from . import plateau_cache as cache
from . import plateau_fit as fit
from .crop_approval import digest
from .development_folds import OUTER, SEED, publish, require, verify
from .encode_cohort import checked_data
from .expanded_data import CODES, FOLDS, SCHEMES, center_folds
from .image_cohort import json_bytes
from .multitask import COLS, FOLD_KEYS, TARGETS
from .repeat_folds import SEEDS

REGIONS = {
    "mt": "Medial tibia",
    "lt": "Lateral tibia",
    "mf": "Medial femur",
    "lf": "Lateral femur",
}
FIELDS = ("region", "whole")
KEY = ["id", "side"]
ORIGINAL = f"s{SEED}"


def assignments(root, base, scheme):
    require(scheme in SCHEMES, "Unknown partition.")
    if scheme == "site":
        folds = center_folds(base)
        require(folds.outer.eq(base.site.map(CODES)).all(), "Enrollment site mismatch.")
    else:
        raw = audit.read(root / f"private/dev03/{scheme}/folds.csv")
        manifest = pd.read_csv(root / "outputs/dev03/repeat_partitions.csv").set_index(
            "seed", verify_integrity=True
        )
        require(
            digest(raw) == manifest.at[int(scheme[1:]), "sha256"],
            "Patient partition changed.",
        )
        folds = audit.csv(raw)
        if scheme == ORIGINAL:
            require(folds.equals(base[FOLDS]), "Original patient split changed.")
    require(list(folds) == FOLDS, "Unexpected split format.")
    verify(base, folds)
    return folds


def cohort(base, ref, extra, folds):
    """All KL-only knees retain their patient's partition in every validation."""
    known = ref.dominant.notna()
    require(
        base[KEY + ["kl"]].equals(ref[KEY + ["kl"]])
        and not ref.duplicated(KEY).any()
        and ref["size"].isin([0, 1]).all()
        and ref.loc[known, "dominant"].isin([0, 1]).all()
        and ref.loc[known, "size"].ge(ref.loc[known, "dominant"]).all(),
        "Invalid regional labels.",
    )
    main = base.copy()
    main[FOLDS] = folds
    for t in TARGETS:
        part = main.loc[known].copy()
        part["positive"] = ref.loc[known, t].astype(bool)
        verify(part.reset_index(drop=True), folds[known].reset_index(drop=True))
    group = ["id", "image_uid", *FOLDS[2:]]
    link = main[group].drop_duplicates()
    more = extra[extra_knees.COLS].merge(
        link, on=["id", "image_uid"], how="left", sort=False, validate="one_to_one"
    )
    split = pd.concat(
        [main.assign(scored=known)[FOLD_KEYS], more.assign(scored=False)[FOLD_KEYS]],
        ignore_index=True,
    )
    d = replay.reference(main, ref, extra, split)
    multitask.validate_folds(d, folds[known].reset_index(drop=True))
    require(
        d.loc[~d.scored, list(TARGETS)].eq(-1).all().all()
        and len(d) == len(base) + len(extra)
        and len(d[d.scored]) == known.sum(),
        "Wrong training label mask.",
    )
    return d


def reference(root, region, base):
    if region == "mt":
        ref = medial_labels.labels(root, base)
        require(
            ref.to_csv(index=False).encode()
            == audit.read(root / medial_labels.REFERENCE),
            "Original reference changed.",
        )
    else:
        from . import regional_labels

        ref = regional_labels.read(root, region)
    return ref


def location(region, scheme, field):
    require(
        region in REGIONS and scheme in SCHEMES and field in FIELDS, "Invalid model."
    )
    if region == "mt" and scheme == ORIGINAL:
        return (
            "private/dev07/" + ("medial" if field == "region" else "whole") + "_shallow"
        )
    return f"private/dev08/{region}/{scheme}/{field}"


def inputs(root, region, field):
    if field == "whole" or region == "mt":
        area = "whole" if field == "whole" else "medial"
        listing = cache.source(root, area)
        _, x, orig = cache.read(root, listing, area)
        meta = audit.read(root / f"private/dev07/{area}.json")
    else:
        from . import regional_cache

        listing, x, orig, meta = regional_cache.read(root, region)
    return listing, x, orig, digest(meta)


@torch.no_grad()
def spatial(root, device, field, net, listing, buf, book, out):
    replay.prepare(
        net, torch.load(io.BytesIO(buf), map_location="cpu", weights_only=True), False
    )
    sample = out.drop_duplicates("id").sample(3, random_state=SEED + book["fold"])
    idx = sample.index.to_list()
    require(sample[KEY].equals(listing.iloc[idx][KEY]), "Image order mismatch.")
    area = "whole" if field == "whole" else "medial"
    images = cache.pixels(root, listing, area, idx)[:: cache.VIEWS]
    z = net(images.contiguous(memory_format=torch.channels_last).to(device)).cpu()
    return audit.verify_predictions(out, sample, z, book)


def train(root, region, scheme, field, d, source, data, tail, net, device, verify_only):
    listing, x, orig, enc = data
    require(listing[cache.KEYS].equals(d[cache.KEYS]), "Mismatched image keys.")
    name = location(region, scheme, field)
    previous = region == "mt" and scheme == ORIGINAL
    folder = f"private/dev08/{region}/{scheme}"
    folds = d[FOLD_KEYS].to_csv(index=False).encode()
    if previous:
        require(
            folds == audit.read(root / "private/dev07/folds.csv"),
            "Prior fold mismatch.",
        )
    if not verify_only:
        publish(root, {folder + "/folds.csv": folds})
    require(
        folds == audit.read(root / folder / "folds.csv"), "Unexpected fold changes."
    )
    signature = {
        "folds": digest(folds),
        "targets": digest(d[list(TARGETS)].to_csv(index=False).encode()),
        "source": source,
        "encodings": enc,
        "weights": cache.CHECKSUM,
        "code": digest(Path(fit.__file__).read_bytes()),
        "depth": "shallow",
        "seed": SEED,
        "device": device,
        "torch": str(torch.__version__),
    }
    if previous:
        signature["arm"] = name.split("/")[-1]
    else:
        signature.update(
            region=region,
            scheme=scheme,
            field=field,
            runner=digest(Path(__file__).read_bytes()),
        )
    outputs = []
    checks = []
    for i in OUTER:
        prefix = name + "_" + str(i)
        meta = prefix + ".json"
        expected = None
        if not (root / meta).exists():
            require(not previous and not verify_only, "Missing checkpoint.")
            train = d.outer.ne(i)
            book, buf, inner, net_fit = fit.fit(tail, orig, x, d.loc[train], i, device)
            expected = fit.logits(
                net_fit, x, d.index[~train & d.scored].to_numpy(), "cpu"
            )
            book.update(
                provenance=signature, checkpoint=digest(buf), inner_digest=digest(inner)
            )
            publish(
                root,
                {
                    prefix + ".pt": buf,
                    prefix + "_inner.csv": inner,
                    meta: json_bytes(book),
                },
            )
        raw = audit.read(root / meta)
        book = json.loads(raw)
        buf = audit.read(root / (prefix + ".pt"))
        inner = audit.read(root / (prefix + "_inner.csv"))
        require(
            book["fold"] == i
            and book["seed"] == SEED + 100 * i
            and book["checkpoint"] == digest(buf)
            and book["inner_digest"] == digest(inner)
            and all(book["provenance"].get(k) == v for k, v in signature.items()),
            "Model provenance mismatch.",
        )
        replay.calibration(d, i, audit.csv(inner), book)
        z, out = fit.restore(tail, x, d, i, book, buf, inner)
        require(
            expected is None or np.allclose(z, expected, atol=1e-5, rtol=1e-5),
            "Restored model mismatch.",
        )
        errors = spatial(root, device, field, net, listing, buf, book, out)
        checks.append(
            dict(
                fold=i,
                epoch=book["epoch"],
                tested=len(out),
                training=int(d.outer.ne(i).sum()),
                manifest=digest(raw),
                max_error=errors,
            )
        )
        outputs.append(out)
        print(
            region,
            scheme,
            field,
            "verified fold",
            i,
            "epoch",
            book["epoch"],
            flush=True,
        )
    scores = pd.concat(outputs).sort_index()
    require(scores[COLS].equals(d.loc[d.scored, COLS]), "Missing test outcomes.")
    payload = scores.to_csv(index=False).encode()
    if not verify_only and not previous:
        publish(root, {name + ".csv": payload})
    require(audit.read(root / (name + ".csv")) == payload, "Test scores changed.")
    check = {**signature, "scores": digest(payload), "replay": checks}
    dest = f"outputs/dev08/{region}/{scheme}_{field}.json"
    if not verify_only:
        publish(root, {dest: json_bytes(check)})
    require(audit.read(root / dest) == json_bytes(check), "Replay report changed.")


def run(root, regions, schemes, fields, device, verify_only=False):
    torch.set_num_threads(1)
    base = checked_data(root)
    extra, _ = extra_knees.checked(root, base)
    partitions = {s: assignments(root, base, s) for s in schemes}
    tail = tune_cache.Tail(tune_cache.pretrained(root))
    require(
        sum(x.numel() for x in tail.parameters() if x.requires_grad) == 2362368,
        "Wrong trainable depth.",
    )
    net = tune_cache.pretrained(root).to(device, memory_format=torch.channels_last)
    for region in regions:
        ref = reference(root, region, base)
        source = digest(ref.to_csv(index=False).encode())
        sets = {s: cohort(base, ref, extra, partitions[s]) for s in schemes}
        for field in fields:
            data = inputs(root, region, field)
            for s, d in sets.items():
                train(
                    root,
                    region,
                    s,
                    field,
                    d,
                    source,
                    data,
                    tail,
                    net,
                    device,
                    verify_only,
                )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--regions", nargs="+", choices=REGIONS, default=list(REGIONS))
    cli.add_argument(
        "--schemes",
        nargs="+",
        choices=SCHEMES,
        default=["site", *(f"s{s}" for s in SEEDS)],
    )
    cli.add_argument("--fields", nargs="+", choices=FIELDS, default=FIELDS)
    cli.add_argument("--device", choices=["mps", "cpu"], required=True)
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    with threadpool_limits(limits=1):
        run(a.root, a.regions, a.schemes, a.fields, a.device, a.verify)
