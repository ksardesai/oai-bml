"""Learn lateral and whole tibiofemoral MRI endpoints from one, two or four crops."""

import argparse
import io
import json
import os
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from . import fusion_fit, tune_cache
from . import multitask_audit as audit
from . import plateau_cache as cache
from . import regional_fit as basefit
from .crop_approval import digest
from .development import predict
from .development_folds import OUTER, SEED, publish, require
from .image_cohort import BATCH, calibrate, json_bytes
from .multitask import COLS, FOLD_KEYS, TARGETS, Model, MultiHead
from .plateau_fit import STEPS, logits
from .tune_model import LR, LR_HEAD, WARM

MEDIAL = ("mt", "mf")
LATERAL = ("lt", "lf")
VIEWS = {
    "lateral": {"fusion": LATERAL, "tibia": ("lt",), "femur": ("lf",)},
    "whole": {
        "fusion": MEDIAL + LATERAL,
        "whole": ("whole",),
        "medial": MEDIAL,
        "lateral": LATERAL,
    },
}
ARMS = {r: tuple(arms) for r, arms in VIEWS.items()}
REGIONS = tuple(ARMS)
SCHEMES = basefit.SCHEMES
DIM = cache.DIM


def inputs_for(region, model):
    require(region in ARMS and model in ARMS[region], "Invalid endpoint or image set.")
    return VIEWS[region][model]


def reference(root, region):
    from . import combined_labels

    require(region in ARMS, "Unknown endpoint.")
    return combined_labels.read(root, region)


def features(root, name):
    require(name in (*MEDIAL, *LATERAL, "whole"), "Invalid image source.")
    if name == "whole":
        return basefit.inputs(root, "mt", "whole")
    return basefit.inputs(root, name, "region")


class SharedTail(tune_cache.Tail):
    """Share the final projection and normalization across anatomically ordered crops."""

    def __init__(self, net, count):
        super().__init__(net)
        require(count in (1, 2, 4), "Unexpected number of branches.")
        self.count = count

    def forward(self, z):
        require(
            z.ndim == 2 and z.shape[1] == self.count * tune_cache.WIDTH,
            "Wrong feature width.",
        )
        h = super().forward(z.reshape(-1, tune_cache.WIDTH))
        return h.reshape(z.shape[0], self.count * DIM)


def align(images, region, model):
    names = inputs_for(region, model)
    require(tuple(images) == names, "Missing or reordered image branches.")
    frames = list(images.values())
    for d, x, h, _ in frames:
        require(
            len(d) > 0
            and not d.duplicated(basefit.KEY).any()
            and d[cache.KEYS].equals(frames[0][0][cache.KEYS])
            and x.shape == (len(d), cache.VIEWS, tune_cache.WIDTH)
            and h.shape == (len(d), cache.VIEWS, DIM),
            "Knee, radiograph, augmentation or encoded dimension mismatch.",
        )
    for a, b in combinations(frames, 2):
        require(a[0].sha256.ne(b[0].sha256).all(), "Repeated crop in one knee.")

    def combine(pos):
        if len(frames) == 1:
            return frames[0][pos]
        return torch.cat([f[pos] for f in frames], dim=2)

    return (
        [f[0] for f in frames],
        combine(1),
        combine(2),
        {r: images[r][3] for r in names},
    )


def restore(tail, x, d, i, book, buf, held_bytes):
    model = Model(tail, MultiHead(tail.count * DIM))
    model.load_state_dict(
        torch.load(io.BytesIO(buf), map_location="cpu", weights_only=True)
    )
    training = d.loc[d.scored & d.outer.ne(i)]
    test = d.loc[d.scored & d.outer.eq(i)]
    held = pd.read_csv(
        io.BytesIO(held_bytes), dtype={"id": str}, float_precision="round_trip"
    )
    key = training[["id", "side", f"inner{i}"]].rename(columns={f"inner{i}": "inner"})
    require(
        key.reset_index(drop=True).equals(held[list(key)]), "Changed inner assignments."
    )
    raw = logits(model, x, test.index.to_numpy(), "cpu")
    result = test[COLS].copy()
    for k, t in enumerate(TARGETS):
        state, cut = calibrate(training[t].to_numpy(int), held[t].to_numpy())
        require(
            np.isclose(book["cut"][t], cut)
            and all(np.allclose(state[q], v) for q, v in book["cal"][t].items()),
            "Calibration mismatch.",
        )
        p = predict(book["cal"][t], raw[:, [k]])
        result["p_" + t] = p
        result["call_" + t] = p >= book["cut"][t]
    result[[f"p_kl{z}" for z in range(5)]] = softmax(raw[:, 2:], axis=1)
    return raw, result


@torch.no_grad()
def spatial(root, device, net, sources, buf, book, out, area):
    """Rebuild the full uncached spatial model directly from the learned parameters."""
    state = torch.load(io.BytesIO(buf), map_location="cpu", weights_only=True)
    parts = net.features[-1][-1]
    parts.block[5].load_state_dict(
        {k: state["tail.proj." + k] for k in ["weight", "bias"]}
    )
    parts.layer_scale.copy_(state["tail.scale"][:, None, None])
    net.classifier[0].load_state_dict(
        {k: state["tail.norm." + k] for k in ["weight", "bias"]}
    )
    head = MultiHead(DIM * len(sources))
    head.load_state_dict({k[5:]: t for k, t in state.items() if k.startswith("head.")})
    head = head.to(device).eval()
    sample = out.drop_duplicates("id").sample(3, random_state=SEED + book["fold"])
    idx = sample.index.to_list()
    vectors = []
    for frame in sources:
        require(
            frame.iloc[idx][basefit.KEY].equals(sample[basefit.KEY]),
            "Spatial sample keys changed.",
        )
        pixels = cache.pixels(root, frame, area, idx)[:: cache.VIEWS]
        vectors.append(
            net(pixels.contiguous(memory_format=torch.channels_last).to(device))
        )
    z = head(torch.cat(vectors, dim=1)).cpu()
    return audit.verify_predictions(out, sample, z, book)


def train(root, region, scheme, model, d, source, data, tail, net, device, verify_only):
    sources, x, h, enc = data
    require(
        all(f[cache.KEYS].equals(d[cache.KEYS]) for f in sources),
        "Feature rows differ from cohort.",
    )
    folder = f"private/dev10/{region}/{scheme}"
    name = folder + "/" + model
    folds = d[FOLD_KEYS].to_csv(index=False).encode()
    if not verify_only:
        publish(root, {folder + "/folds.csv": folds})
    require(audit.read(root / folder / "folds.csv") == folds, "Changed folds.")
    signature = {
        "region": region,
        "scheme": scheme,
        "model": model,
        "inputs": list(inputs_for(region, model)),
        "depth": "shallow",
        "seed": SEED,
        "device": device,
        "torch": str(torch.__version__),
        "folds": digest(folds),
        "targets": digest(d[list(TARGETS)].to_csv(index=False).encode()),
        "source": source,
        "encodings": enc,
        "weights": cache.CHECKSUM,
        "code": digest(Path(__file__).read_bytes()),
        "optimization_code": digest(Path(fusion_fit.__file__).read_bytes()),
        "embedding": h.shape[2],
        "lr": [LR, LR_HEAD],
        "warmup": WARM,
        "steps": STEPS,
        "batch": BATCH,
    }
    outputs, checks = [], []
    for i in OUTER:
        prefix = name + "_" + str(i)
        meta = prefix + ".json"
        expected = None
        if not (root / meta).exists():
            require(not verify_only, "Missing checkpoint.")
            train_index = d.outer.ne(i)
            book, buf, inner, fitted = fusion_fit.fit(
                tail, h, x, d.loc[train_index], i, device
            )
            expected = logits(
                fitted, x, d.index[~train_index & d.scored].to_numpy(), "cpu"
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
            and book["provenance"] == signature,
            "Model provenance mismatch.",
        )
        basefit.replay.calibration(d, i, audit.csv(inner), book)
        z, out = restore(tail, x, d, i, book, buf, inner)
        require(
            expected is None or np.allclose(z, expected, atol=1e-5, rtol=1e-5),
            "Checkpoint replay mismatch.",
        )
        area = "whole" if model == "whole" else "medial"
        errors = spatial(root, device, net, sources, buf, book, out, area)
        checks.append(
            {
                "fold": i,
                "epoch": book["epoch"],
                "tested": len(out),
                "training": int(d.outer.ne(i).sum()),
                "manifest": digest(raw),
                "max_error": errors,
            }
        )
        outputs.append(out)
        print(region, model, scheme, "verified", i, "epoch", book["epoch"], flush=True)
    scores = pd.concat(outputs).sort_index()
    require(scores[COLS].equals(d.loc[d.scored, COLS]), "Missing test outcomes.")
    payload = scores.to_csv(index=False).encode()
    dest = f"outputs/dev10/{region}/{scheme}_{model}.json"
    report = json_bytes({**signature, "scores": digest(payload), "replay": checks})
    files = {name + ".csv": payload, dest: report}
    if not verify_only:
        publish(root, files)
    require(
        all(audit.read(root / k) == v for k, v in files.items()), "Prediction mismatch."
    )


def run(root, regions, schemes, models, device, verify_only=False):
    torch.set_num_threads(1)
    base = basefit.checked_data(root)
    extra, _ = basefit.extra_knees.checked(root, base)
    partitions = {s: basefit.assignments(root, base, s) for s in schemes}
    net = tune_cache.pretrained(root).to(device, memory_format=torch.channels_last)
    net.classifier[-1] = torch.nn.Identity()
    for region in regions:
        ref = reference(root, region)
        source = digest(ref.to_csv(index=False).encode())
        sets = {s: basefit.cohort(base, ref, extra, partitions[s]) for s in schemes}
        selected = models or ARMS[region]
        for model in selected:
            names = inputs_for(region, model)
            data = align({name: features(root, name) for name in names}, region, model)
            tail = SharedTail(tune_cache.pretrained(root), len(names))
            for s, d in sets.items():
                train(
                    root,
                    region,
                    s,
                    model,
                    d,
                    source,
                    data,
                    tail,
                    net,
                    device,
                    verify_only,
                )
            del data, tail


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--regions", nargs="+", choices=REGIONS, default=REGIONS)
    cli.add_argument(
        "--schemes", nargs="+", choices=SCHEMES, default=["site", *SCHEMES[:-1]]
    )
    cli.add_argument(
        "--models", nargs="+", choices=sorted({m for a in ARMS.values() for m in a})
    )
    cli.add_argument("--device", choices=["mps", "cpu"], required=True)
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    with threadpool_limits(limits=1):
        run(a.root, a.regions, a.schemes, a.models, a.device, a.verify)
