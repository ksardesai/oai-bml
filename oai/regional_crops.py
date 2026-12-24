"""Blinded localization of the remaining three tibiofemoral neighborhoods."""

import argparse
import io
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import medial_crop as mt
from .crop_approval import digest
from .development_folds import publish, require

NAMES = {
    "lt": "Lateral tibial plateau",
    "mf": "Medial femoral condyle",
    "lf": "Lateral femoral condyle",
}
VERSION = "regional-v1"


def box(a, region):
    """Reflect only the locator axes, then return half-open bounds on the original knee."""
    require(region in NAMES, "Unknown region.")
    lateral, femur = region[0] == "l", region[1] == "f"
    v = a[:, ::-1] if lateral else a
    v = v[::-1, :] if femur else v
    b = mt.box(v)
    # Landmarks refer to boundaries between pixels, consistent with crop endpoints.
    if lateral:
        b["x0"], b["x1"] = 512 - b["x1"], 512 - b["x0"]
        b["lateral"], b["medial"] = 512 - b["medial"], 512 - b["lateral"]
        b["mid"] = 512 - b["mid"]
    if femur:
        b["y0"], b["y1"] = 512 - b["y1"], 512 - b["y0"]
        b["line"] = 512 - b["line"]
    return b


def prefix(region):
    require(region in NAMES, "Unknown new region.")
    return f"private/dev08/{region}"


def source(root):
    from . import extra_knees
    from .encode_cohort import checked_data

    base = checked_data(root)
    extra = extra_knees.read(root, base)[0]
    require(len(base) == 2016 and len(extra) == 591, "Unexpected original cohort.")
    return base, extra


def verify_frame(df, src, region):
    folder = prefix(region)
    lateral, femur = region[0] == "l", region[1] == "f"
    bound = df.x0 if lateral else df.x1
    opposite = df.y0 if femur else df.y1
    margin = df.lateral - df.x0 if lateral else df.x1 - df.medial
    require(
        df[mt.FIELDS + mt.SOURCE].equals(src[mt.FIELDS + mt.SOURCE])
        and df.sha256.is_unique
        and df.sha256.str.fullmatch("[0-9a-f]{64}").all()
        and df.path.tolist()
        == [
            f"{folder}/crops/{region.upper()}{i:04d}.png" for i in range(1, len(df) + 1)
        ]
        and df.region.eq(region).all()
        and df.version.eq(VERSION).all()
        and df.flag.equals(df.alerts.ne(""))
        and all(set(x.split("|")) <= set(mt.CHECKS) for x in df.alerts if x)
        and df.span.between(125, 191).all()
        and df.span.eq(df.x1 - df.x0).all()
        and df.span.eq(df.y1 - df.y0).all()
        and df.width.eq(df.medial - df.lateral).all()
        and df.mid.eq(df.x1 - 10 if lateral else df.x0 + 10).all()
        and df.line.eq(df.y1 - 32 if femur else df.y0 + 32).all()
        and df.mid.gt(df.lateral).all()
        and df.mid.lt(df.medial).all()
        and df.line.between(229, 283).all()
        and (np.hypot(bound - 256, opposite - 256) <= 249).all()
        and (
            df.x1.le(296) & df.x0.lt(172) if lateral else df.x0.ge(216) & df.x1.gt(340)
        ).all()
        and (
            df.y1.le(315) & df.y0.lt(192) if femur else df.y0.ge(197) & df.y1.gt(320)
        ).all()
        and margin.lt(1).equals(df.alerts.str.contains("margin_limit")),
        "Invalid region index, orientation or source order.",
    )


def load(root, src, region):
    folder = prefix(region)
    for path in ["private", "private/dev08", folder, folder + "/crops"]:
        mt.owned(root / path)
    raw = mt.owned(root / folder / "crops.csv").read_bytes()
    require(
        digest(raw) == mt.owned(root / folder / "crops.csv.sha256").read_text().strip(),
        "Changed regional index.",
    )
    df = pd.read_csv(
        io.BytesIO(raw), dtype={"id": str, "image_uid": str}, keep_default_na=False
    )
    verify_frame(df, src, region)

    def confirm(r):
        require(
            digest(mt.owned(root / r.source_path).read_bytes()) == r.source_sha256
            and digest(mt.owned(root / r.path).read_bytes()) == r.sha256,
            "Regional or original image digest mismatch.",
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(confirm, df.itertuples(index=False)))
    return df


def read(root, region):
    """Recheck orientation, linkage, bounds, digests and original order."""
    require(region in (*NAMES, "mt"), "Unknown region code.")
    base, extra = source(root)
    if region == "mt":
        return mt.read(root, base, extra)
    return load(root, mt.sources(root, base, extra), region)


def prepare(root, src, region):
    folder = prefix(region)
    dest = root / folder
    for p in [dest.parent.parent, dest.parent, dest]:
        p.mkdir(mode=0o700, exist_ok=True)
        mt.owned(p)
    if not (dest / "crops.csv").exists():
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            directory = Path(tmp) / "crops"
            directory.mkdir(mode=0o700)

            def compute(item):
                i, r = item
                a = mt.source_array(root, r)
                b = box(a, region)
                data = mt.resized(a, b)
                name = f"{region.upper()}{i:04d}.png"
                (directory / name).write_bytes(data)
                (directory / name).chmod(0o600)
                return {
                    **r._asdict(),
                    **b,
                    "region": region,
                    "path": f"{folder}/crops/{name}",
                    "sha256": digest(data),
                    "version": VERSION,
                }

            with ThreadPoolExecutor(max_workers=4) as pool:
                df = pd.DataFrame(
                    pool.map(compute, enumerate(src.itertuples(index=False), 1))
                )
            verify_frame(df, src, region)
            raw = df.to_csv(index=False).encode()
            require(
                not (dest / "crops").exists() and not (dest / "crops").is_symlink(),
                "Pre-existing regional directory.",
            )
            directory.rename(dest / "crops")
            publish(
                root,
                {
                    folder + "/crops.csv": raw,
                    folder + "/crops.csv.sha256": (digest(raw) + "\n").encode(),
                },
            )
    df = load(root, src, region)
    print(
        "Verified",
        region,
        "knees",
        len(df),
        "technical alerts",
        int(df.flag.sum()),
        flush=True,
    )
    return df


def run(root, regions):
    src = mt.sources(root, *source(root))
    for region in regions:
        prepare(root, src, region)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--regions", nargs="+", choices=NAMES, default=list(NAMES))
    args = parser.parse_args()
    run(args.root, args.regions)
