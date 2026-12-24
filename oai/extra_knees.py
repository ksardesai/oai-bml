"""Training-only KL targets from the unused side of existing bilateral films."""

import argparse
import io
import json
import logging
import os
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from torchvision.models import ConvNeXt_Tiny_Weights

from . import crop_cohort as crop
from . import tune_cache as tc
from .cohort import demographics
from .crop_approval import digest
from .development_folds import SEED, publish, require
from .encode_cohort import DIM, VIEWS, checked_data, views
from .expanded_data import source_tables
from .image_cohort import json_bytes
from .image_development import CHECKSUM

PREFIX = "private/dev06/extra"
COLS = ["id", "side", "image_uid", "kl"]


def owner(path):
    require(
        not path.is_symlink()
        and path.stat().st_uid == os.getuid()
        and not path.stat().st_mode & 0o077,
        "Unsafe KL auxiliary location.",
    )
    return path


def csv(path):
    require(path.is_file() and not path.is_symlink(), "Unsafe source.")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def eligible(base, xr, paired):
    one = base.loc[
        ~base.id.duplicated(keep=False),
        ["id", "image_uid", "pa_barcode", "side", "flags", "view"],
    ].copy()
    one.side = one.side.map({"L": "R", "R": "L"})
    d = one.merge(xr, on=["id", "side"], how="left", validate="one_to_one")
    require(
        d.side.notna().all()
        and d.image_uid.is_unique
        and d.xr_project.eq("15").all()
        and d.pa_barcode.eq(d.xr_barcode).all()
        and d.visit.eq("V00").all(),
        "Contralateral film mismatch.",
    )
    d = d.merge(
        paired[["id", "side", "hold_acquisition"]],
        on=["id", "side"],
        how="left",
        validate="one_to_one",
    )
    require(
        d.hold_acquisition.dropna().eq("True").all(), "Unexpected overlapping case."
    )
    counts = {"potential": len(d)}
    for k, mask in [
        (
            "grade",
            d.kl.isin(range(5))
            & d.xr_replacement.eq(0)
            & ~d.replacement_flag
            & ~d.technical_code,
        ),
        ("hold", d.hold_acquisition.isna()),
        ("discordant", ~d.xr_discordant),
        ("header", d["flags"].eq("") & d.view.eq("PA")),
    ]:
        counts[k] = int((~mask.loc[d.index]).sum())
        d = d.loc[mask.loc[d.index]].copy()
    d.kl = d.kl.astype(int)
    return d.reset_index(drop=True), counts


def candidates(root, base):
    p = root / "private/baseline04"
    xr = csv(p / "central_xr.csv")
    for k in ["technical_code", "prosthesis_code", "xr_discordant"]:
        require(xr[k].isin(["True", "False"]).all(), "Nonbinary read flag.")
        xr[k] = xr[k].eq("True")
    xr.kl = pd.to_numeric(xr.kl.replace("", np.nan), errors="raise")
    xr = demographics(xr, {"clinical": csv(p / "clinical_source.csv")})
    d, counts = eligible(base, xr, csv(p / "paired.csv"))
    raw, _ = source_tables(root)
    src = raw[raw.project.eq("15")].copy()
    src["side"] = src.side.map({1: "R", 2: "L"})
    src["xr_record"] = src.record.astype(str)
    keys = ["id", "side", "xr_record", "xr_barcode"]
    matched = d[keys].merge(src[keys + ["kl"]], on=keys, validate="one_to_one")
    require(
        len(d) > 0 and matched[keys].equals(d[keys]) and matched.kl.eq(d.kl).all(),
        "Native BU grade mismatch.",
    )
    return d, counts


def prepare(root, base):
    d, counts = candidates(root, base)
    folder = root / PREFIX
    for p in [folder.parent.parent, folder.parent, folder]:
        p.mkdir(mode=0o700, exist_ok=True)
        owner(p)
    if (folder / "crop_index.csv").exists():
        return
    lookup = {
        r["id"]: (path, r, sides, day, mismatch)
        for path, r, sides, day, mismatch in crop.select(root)
    }
    jobs = []
    for row in d.itertuples():
        path, r, sides, day, mismatch = lookup[row.id]
        require(
            row.image_uid == r["image_uid"]
            and r["pa_barcode"] == row.pa_barcode
            and len(sides) == 1
            and row.side != sides
            and not r["flags"]
            and not mismatch,
            "Invalid job.",
        )
        jobs.append((path, r, row.side, day, None))
    print("Validated additional training candidates", len(jobs), flush=True)

    def compute(job):
        try:
            records = crop.generate(job, dest)
        except Exception:  # noqa: BLE001 - keep private source details out of errors
            raise ValueError("Additional crop generation failed.") from None
        require(len(records) == 1, "Unexpected crop count.")
        return records[0]

    with tempfile.TemporaryDirectory(dir=folder) as tmp, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dest = Path(tmp) / "crops"
        dest.mkdir(mode=0o700)
        records = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i, row in enumerate(pool.map(compute, jobs), 1):
                records.append(row)
                if i % 200 == 0:
                    print("Processed", i, "additional sides.", flush=True)
        table = pd.DataFrame(records)
        require(table[COLS[:3]].equals(d[COLS[:3]]), "Crop ordering mismatch.")
        table["kl"] = d.kl
        table["xr_record"] = d.xr_record
        require(
            not (folder / "crops").exists() and not (folder / "crops").is_symlink(),
            "Preserve existing crops.",
        )
        os.rename(dest, folder / "crops")
        publish(root, {PREFIX + "/crop_index.csv": table.to_csv(index=False).encode()})
        print(
            "Cropped",
            len(table),
            "retained",
            sum(table["flags"].eq("")),
            counts,
            flush=True,
        )


def validate(base, d):
    keys = COLS[:3]
    ref = base.loc[~base.id.duplicated(keep=False), keys].copy()
    ref.side = ref.side.map({"L": "R", "R": "L"})
    require(
        len(d) > 0
        and d.id.is_unique
        and d.image_uid.is_unique
        and ref.merge(d[keys], on=keys, validate="one_to_one").shape[0] == len(d)
        and d.kl.isin(range(5)).all()
        and d.sha256.is_unique
        and not d.sha256.isin(base.sha256).any()
        and d.path.is_unique
        and d.path.str.fullmatch(r"crops/C[0-9]{4}_[LR]\.png").all()
        and d.path.str[-5].eq(d.side).all()
        and d.flipped.eq(d.side.eq("L").astype(int).astype(str)).all()
        and d.source_flags.eq("").all(),
        "Invalid additional KL-only rows.",
    )


def checked(root, base):
    folder = root / PREFIX
    for p in [folder.parent.parent, folder.parent, folder, folder / "crops"]:
        owner(p)
    table = csv(owner(folder / "crop_index.csv"))
    table.kl = pd.to_numeric(table.kl, errors="raise")
    d, counts = candidates(root, base)
    keys = COLS + ["xr_record"]
    require(table[keys].equals(d[keys]), "Changed KL labels or source.")
    validate(base, table)
    for r in table.itertuples():
        require(
            digest(owner(folder / r.path).read_bytes()) == r.sha256,
            "Crop checksum mismatch.",
        )
    counts["flagged"] = int(table["flags"].ne("").sum())
    return table[table["flags"].eq("")].reset_index(drop=True), counts


def provenance(root, base, d):
    return {
        "index": digest((root / PREFIX / "crop_index.csv").read_bytes()),
        "order": digest(d[COLS + ["sha256"]].to_csv(index=False).encode()),
        "base": digest(base[COLS + ["sha256"]].to_csv(index=False).encode()),
        "seed": SEED,
        "offset": len(base),
        "weights": CHECKSUM,
        "shape": [len(d), VIEWS, DIM + tc.WIDTH],
    }


def read(root, base):
    d, _ = checked(root, base)
    folder = root / PREFIX
    data = owner(folder / "features.npy").read_bytes()
    meta = json.loads(owner(folder / "features.json").read_bytes())
    require(
        meta["sha256"] == digest(data) and meta["inputs"] == provenance(root, base, d),
        "Changed auxiliary cache.",
    )
    a = np.load(io.BytesIO(data), allow_pickle=False)
    require(
        a.dtype == np.float32
        and a.shape == (len(d), VIEWS, DIM + tc.WIDTH)
        and np.isfinite(a).all()
        and (a[:, :, :DIM].std(axis=-1) > 0).all()
        and np.unique(a[:, 0, :DIM], axis=0).shape[0] == len(d),
        "Invalid auxiliary cache.",
    )
    return (
        d[COLS].copy(),
        torch.from_numpy(a[:, :, :DIM].copy()),
        torch.from_numpy(a[:, :, DIM:].copy()),
    )


@torch.inference_mode()
def encode(root, base, d, device):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    net = tc.pretrained(root).to(memory_format=torch.channels_last)
    net.classifier[-1] = torch.nn.Identity()
    tail = tc.Tail(net).eval()
    norm = ConvNeXt_Tiny_Weights.IMAGENET1K_V1.transforms()
    mean = torch.tensor(norm.mean).view(1, 3, 1, 1)
    sd = torch.tensor(norm.std).view(1, 3, 1, 1)
    data = torch.empty(len(d), VIEWS, DIM + tc.WIDTH)
    cache = {}

    def skip(module, args):
        cache["skip"] = args[0].mean((2, 3))

    def branch(module, args):
        if args[0].ndim == 4:
            cache["branch"] = args[0].mean((1, 2))

    last = net.features[-1][-1]
    last.register_forward_pre_hook(skip)
    last.block[5].register_forward_pre_hook(branch)
    mx = 0.0
    for start in range(0, len(d), 4):
        arrays = []
        for i in range(start, min(start + 4, len(d))):
            blob = owner(root / PREFIX / d.path.iat[i]).read_bytes()
            require(digest(blob) == d.sha256.iat[i], "Changed crop.")
            arrays.append(views(blob, i + len(base)))
        x = torch.from_numpy(np.concatenate(arrays)).float()[:, None, :, :] / 255.0
        z = ((x - mean) / sd).contiguous(memory_format=torch.channels_last)
        if start == 0:
            cpu = net(z[:1])
            net.to(device)
            tail.to(device)
        cache.clear()
        original = net(z.to(device))
        activation = torch.cat((cache["skip"], cache["branch"]), dim=1)
        err = (tail(activation) - original).abs().max().item()
        require(err < 0.002, "Frozen reconstruction error.")
        mx = max(mx, err)
        if start == 0:
            ref = (original[:1].cpu() - cpu).abs().max().item()
            require(ref < 0.001, "CPU mismatch.")
        data[start : start + len(arrays)] = (
            torch.cat((original, activation), dim=1)
            .cpu()
            .reshape(-1, VIEWS, DIM + tc.WIDTH)
        )
        if start % 100 == 0:
            print(
                "Verified features through",
                start + len(arrays),
                "of",
                len(d),
                "auxiliary knees.",
                flush=True,
            )
    buf = io.BytesIO()
    np.save(buf, data.numpy(), allow_pickle=False)
    blob = buf.getvalue()
    meta = {
        "inputs": provenance(root, base, d),
        "device": device,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cpu_error": ref,
        "max_error": mx,
        "sha256": digest(blob),
    }
    publish(
        root,
        {PREFIX + "/features.npy": blob, PREFIX + "/features.json": json_bytes(meta)},
    )


def report(d, c, meta):
    grades = d.kl.value_counts().reindex(range(5), fill_value=0)
    text = " / ".join(str(v) for v in grades)
    return f"""# Additional KL supervision from contralateral knees

The original bilateral screening films yielded **{len(d):,} additional training-only sides** from {d.id.nunique():,} existing participants. KL 0 / 1 / 2 / 3 / 4 counts are {text}. No new participant or radiograph was acquired. These knees add no MRI targets or evaluation cases.

| Selection | Knees |
|---|---:|
| Opposite side available on a film with one original study knee | {c["potential"]:,} |
| Excluded for missing KL, replacement signal or technical failure | {c["grade"]:,} |
| Excluded for prior acquisition hold | {c["hold"]:,} |
| Excluded for discrepant X-ray reads | {c["discordant"]:,} |
| Excluded for any flagged header or missing explicit PA tag | {c["header"]:,} |
| Excluded for any crop warning | {c["flagged"]:,} |
| Retained for exploratory KL supervision | {len(d):,} |

Exclusions are incremental. The source was BU baseline project 15, verified against native SAS release 0.9 by participant, opposite side, source row, screening barcode and grade. The existing algorithm checked DICOM identity, acquisition and study dates, source digest and side, then produced 512-pixel grayscale crops. New sides have no human crop review. The original sign-off does not cover these images. Restricting to unflagged films and crops can change case mix. Header and crop checks alone cannot establish absence of hardware or native status.

An auxiliary side must stay with its original participant and film in every outer and inner split. Only the KL loss may use these cases, and only when the source participant is in training. A frozen ImageNet ConvNeXt-Tiny encoded the original and two seeded augmented views. Maximum absolute CPU versus device difference on the first original was {meta["cpu_error"]:.3g}. Reconstructing the embedding from the pooled features across all {len(d) * VIEWS:,} views had maximum absolute difference {meta["max_error"]:.3g}. Device was {meta["device"]}.
"""


def run(root, device):
    logging.disable(logging.CRITICAL)
    base = checked_data(root)
    prepare(root, base)
    d, counts = checked(root, base)
    if not (root / PREFIX / "features.json").exists():
        encode(root, base, d, device)
    replay, original, x = read(root, base)
    require(
        replay.equals(d[COLS])
        and original.shape == (len(d), VIEWS, DIM)
        and x.shape == (len(d), VIEWS, tc.WIDTH),
        "Auxiliary reload mismatch.",
    )
    meta = json.loads((root / PREFIX / "features.json").read_bytes())
    publish(root, {"outputs/dev06/extra.md": report(d, counts, meta).encode()})
    print("Verified", len(d), "auxiliary sides. Human review pending.")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    args = parser.parse_args()
    run(args.root, args.device)
