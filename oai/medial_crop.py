"""Label-blind localization of a medial tibial plateau neighborhood in normalized films."""

import argparse
import io
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from .crop_approval import digest
from .development_folds import SEED, publish, require

TARGET = 224
PREFIX = "private/dev07"
INDEX = PREFIX + "/medial.csv"
FIELDS = ["id", "side", "image_uid"]
SOURCE = ["source_path", "source_sha256"]
CHECKS = (
    "poor_edge",
    "axis_offset",
    "poor_line",
    "line_offset",
    "width_limit",
    "margin_limit",
)
VERSION = "medial-v1"


def owned(path):
    require(
        not path.is_symlink()
        and path.stat().st_uid == os.getuid()
        and not path.stat().st_mode & 0o077,
        "Unsafe local crop path.",
    )
    return path


def sources(root, base, extra):
    rows = []
    for frame, folder in ((base, "private/dev02"), (extra, "private/dev06/extra")):
        p = owned(root / folder)
        owned(p / "crops")
        idx = pd.read_csv(owned(p / "crop_index.csv"), dtype=str, keep_default_na=False)
        if frame is extra:
            idx = idx.loc[idx["flags"].eq("")]
        m = frame[FIELDS].merge(
            idx, on=FIELDS, how="left", validate="one_to_one", sort=False
        )
        require(
            len(idx) == len(m) == len(frame)
            and m[FIELDS].equals(frame[FIELDS].reset_index(drop=True))
            and m.side.isin(["L", "R"]).all()
            and m.flipped.eq(m.side.eq("L").astype(int).astype(str)).all()
            and m.path.str.fullmatch(r"crops/C[0-9]{4}_[LR]\.png").all()
            and m.path.str[-5].eq(m.side).all()
            and m.sha256.str.fullmatch("[a-f0-9]{64}").all(),
            "Mismatched source identity, orientation or crop geometry.",
        )
        if frame is base:
            require(
                m.sha256.equals(frame.sha256.reset_index(drop=True)),
                "Original knee digests differ.",
            )
        rows.append(
            m[FIELDS].assign(source_path=folder + "/" + m.path, source_sha256=m.sha256)
        )
    all_rows = pd.concat(rows, ignore_index=True)
    require(
        not all_rows.duplicated(["id", "side"]).any()
        and all_rows.source_sha256.is_unique
        and all_rows.groupby("image_uid").id.nunique().eq(1).all()
        and all_rows.groupby("id").image_uid.nunique().eq(1).all(),
        "Repeated or conflicting film.",
    )
    return all_rows


def edge(profile, nominal, sign):
    """Find a sustained outward darkening with a broad physical location prior."""
    xx = np.arange(nominal - 56, nominal + 57)

    def dif(d):
        return profile[xx - d * sign] - profile[xx + d * sign]

    # Discount slow soft-tissue shading relative to narrower bone margins.
    drop = dif(5) + 0.55 * dif(10) - 0.33 * dif(21)
    i = np.argmax(drop - 14 * ((xx - nominal) / 37) ** 2)
    return int(xx[i]), float(dif(10)[i])


def box(a):
    """Locate the projected medial side only. No supervision or grade-dependent rules."""
    require(a.shape == (512, 512) and a.dtype == np.uint8, "Invalid source dimensions.")
    # The original crop is a 140-mm square centered on the joint line.
    profile = gaussian_filter1d(a[278:302].mean(axis=0), 3.0)
    lateral, lo = edge(profile, 133, -1)
    medial, hi = edge(profile, 396, 1)
    width = medial - lateral
    raw = (medial + lateral) / 2
    # Limit the influence of overlapping fibula and off-center soft-tissue edges.
    mid = int(np.clip(round(256 + 0.80 * (raw - 256)), 226, 292))
    band = gaussian_filter1d(a[:, mid + 30 : mid + 97].mean(axis=1), 3.0)
    yy = np.arange(229, 284)
    trough = 0.5 * (band[yy - 18] + band[yy + 18]) - band[yy]
    j = np.argmax(trough - 10 * ((yy - 256) / 25) ** 2)
    line = int(yy[j])
    # Cover a small central margin, the medial half and several mm of peripheral tissue.
    x0 = mid - 10
    y0 = line - 32
    span = int(np.clip(medial - x0 + 20, 150, 191))
    # Exclude the radial masking boundary on the normalized 512-pixel field.
    while np.hypot(x0 + span - 256, y0 + span - 256) > 249:
        span -= 1
    x1 = x0 + span
    y1 = y0 + span
    flags = []
    if min(lo, hi) < 6:
        flags.append("poor_edge")
    if abs(raw - 256) > 43:
        flags.append("axis_offset")
    if trough[j] < 2:
        flags.append("poor_line")
    if abs(line - 256) >= 24:
        flags.append("line_offset")
    if not 205 <= width <= 343:
        flags.append("width_limit")
    if x1 - medial < 1:
        flags.append("margin_limit")
    return {
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "lateral": lateral,
        "medial": medial,
        "mid": mid,
        "line": line,
        "width": width,
        "span": span,
        "edge_response": round(min(lo, hi), 5),
        "line_response": round(float(trough[j]), 5),
        "flag": bool(flags),
        "alerts": "|".join(flags),
    }


def source_array(root, row):
    buf = owned(root / row.source_path).read_bytes()
    require(digest(buf) == row.source_sha256, "Changed input crop.")
    with Image.open(io.BytesIO(buf)) as im:
        require(
            im.format == "PNG" and im.mode == "L" and im.size == (512, 512),
            "Invalid input crop.",
        )
        return np.asarray(im)


def resized(a, loc):
    coords = tuple(loc[k] for k in ("x0", "y0", "x1", "y1"))
    with Image.fromarray(a) as im:
        patch = im.crop(coords).resize((TARGET, TARGET), Image.Resampling.LANCZOS)
    require(patch.getextrema()[1] - patch.getextrema()[0] > 5, "Flat crop.")
    buf = io.BytesIO()
    patch.save(buf, format="PNG", compress_level=2)
    return buf.getvalue()


def verify_frame(df, src):
    require(
        df[FIELDS + SOURCE].equals(src[FIELDS + SOURCE])
        and df.path.is_unique
        and df.sha256.is_unique
        and df.sha256.str.fullmatch("[a-f0-9]{64}").all()
        and df.path.tolist()
        == [f"{PREFIX}/medial/M{i:04d}.png" for i in range(1, len(df) + 1)]
        and df.version.eq(VERSION).all()
        and df.flag.equals(df.alerts.ne(""))
        and df.span.eq(df.x1 - df.x0).all()
        and df.span.eq(df.y1 - df.y0).all()
        and df.span.between(125, 191).all()
        and df.mid.eq(df.x0 + 10).all()
        and df.line.eq(df.y0 + 32).all()
        and df.mid.gt(df.lateral).all()
        and df.mid.lt(df.medial).all()
        and df.line.between(229, 283).all()
        and (np.hypot(df.x1 - 256, df.y1 - 256) <= 249).all()
        and df.x0.ge(216).all()
        and df.x1.gt(340).all()
        and ((df.medial >= df.x1) == df.alerts.str.contains("margin_limit")).all(),
        "Invalid regional crop index.",
    )


def read(root, base, extra):
    src = sources(root, base, extra)
    owned(root / PREFIX)
    owned(root / PREFIX / "medial")
    raw = owned(root / INDEX).read_bytes()
    require(
        digest(raw) == owned(root / (INDEX + ".sha256")).read_text().strip(),
        "Index checksum mismatch.",
    )
    df = pd.read_csv(
        io.BytesIO(raw), dtype={"id": str, "image_uid": str}, keep_default_na=False
    )
    verify_frame(df, src)

    def confirm(r):
        require(
            digest(owned(root / r.source_path).read_bytes()) == r.source_sha256
            and digest(owned(root / r.path).read_bytes()) == r.sha256,
            "Crop digest mismatch.",
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(confirm, df.itertuples(index=False)))
    return df


def report(df):
    lines = [
        "# Medial tibial plateau localization",
        "",
        (
            f"All {len(df):,} source knees from {df.id.nunique():,} bilateral films have an image. The primary set has 2,016 knees. "
            "The remaining 591 opposite knees are for additional KL supervision only. "
            "The new regional crops received automated checks. Earlier reviews cover the parent crops. "
            "All new regions remain exploratory pending review."
        ),
        "",
        (
            "The screening PA convention places the patient's right knee on the viewer's left. "
            "The original process flipped the left knees, so medial lies at image right for both sides. "
            "The pipeline checks the side and reflection flag against the original manifests, matches film identity and verifies the input digests. "
            "The resulting 224 × 224 grayscale region is a projected neighborhood that includes the joint margin and proximal tibia. "
            "A PA radiograph superimposes the anterior, central and posterior subregions."
        ),
        "",
        (
            "A label-blind search estimates the proximal tibial edges from sustained contrast 22–45 pixels below the original center of the 512-pixel, nominally 140 mm field. "
            "The midpoint is regularized toward the original central axis. The local joint-space trough is sought within 27 pixels vertically on the medial half. "
            "The crop starts ten pixels lateral to the estimated axis and 32 pixels above the estimated local joint. "
            "An adaptive square extends beyond the estimated medial margin where possible and stays inside the radial parent mask. "
            "The square is resized with Lanczos sampling. No raw MRI information, grades or outcomes guide the box."
        ),
        "",
        "## Geometry on the 512-pixel parent",
        "",
        "| Measure | 5th percentile | Median | 95th percentile |",
        "|---|---:|---:|---:|",
    ]
    for name, v in (
        ("Estimated midline x", df.mid),
        ("Local joint line y", df.line),
        ("Estimated tibial width, nominal mm", df.width * 140 / 512),
        ("Region side, nominal mm", df.span * 140 / 512),
        ("Medial margin beyond edge, nominal mm", (df.x1 - df.medial) * 140 / 512),
    ):
        vals = v.quantile([0.05, 0.5, 0.95]).to_numpy()
        lines.append("| " + name + " | " + " | ".join(f"{x:.1f}" for x in vals) + " |")
    lines.extend(
        [
            "",
            "## Technical review",
            "",
            (
                f"{int(df.flag.sum()):,} crops have at least one alert. Alerts may overlap. All crops remain in the exploratory set. "
                "Intensity responses use 8-bit gray levels. Thresholds are technical heuristics, and the edge estimates can follow other structures in difficult images."
            ),
            "",
            "| Alert | Knees |",
            "|---|---:|",
        ]
    )
    for key, rule in zip(
        CHECKS,
        (
            "Signed edge drop below 6 over 20 pixels",
            "Estimated axis displaced by over 43 pixels before regularization",
            "Medial trough contrast below 2",
            "Trough offset of at least 24 pixels",
            "Estimated width outside 205–343 pixels",
            "Estimated medial boundary meets or exceeds crop edge",
        ),
        strict=True,
    ):
        lines.append(f"| {rule} | {df.alerts.str.contains(key).sum():,} |")
    lines.extend(
        [
            "",
            "The technical checks cannot establish anatomical accuracy. The private blinded review overlays each box on the source knee.",
            "",
        ]
    )
    return "\n".join(lines)


def prepare(root, base, extra):
    dest = root / PREFIX
    for folder in [dest.parent, dest]:
        folder.mkdir(mode=0o700, exist_ok=True)
        owned(folder)
    if not (root / INDEX).exists():
        src = sources(root, base, extra)
        require(len(src) == 2607, "Unexpected sample count.")
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            directory = Path(tmp) / "medial"
            directory.mkdir(mode=0o700)

            def compute(item):
                i, r = item
                a = source_array(root, r)
                loc = box(a)
                blob = resized(a, loc)
                name = f"M{i:04d}.png"
                (directory / name).write_bytes(blob)
                (directory / name).chmod(0o600)
                return {
                    **r._asdict(),
                    **loc,
                    "path": f"{PREFIX}/medial/{name}",
                    "sha256": digest(blob),
                    "version": VERSION,
                }

            with ThreadPoolExecutor(max_workers=4) as pool:
                df = pd.DataFrame(
                    pool.map(compute, enumerate(src.itertuples(index=False), 1))
                )
            verify_frame(df, src)
            raw = df.to_csv(index=False).encode()
            require(
                not (dest / "medial").exists() and not (dest / "medial").is_symlink(),
                "Existing crop directory.",
            )
            directory.rename(dest / "medial")
            publish(
                root, {INDEX: raw, INDEX + ".sha256": (digest(raw) + "\n").encode()}
            )
    df = read(root, base, extra)
    publish(root, {"outputs/dev07/medial.md": report(df).encode()})
    print("Verified medial crops", len(df), "alerts", int(df.flag.sum()), flush=True)
    return df


PROGRESS = "medial_progress.json"
REASONS = {
    "poor_edge": "Weak outer edge",
    "axis_offset": "Center estimate",
    "poor_line": "Weak joint line",
    "line_offset": "Joint line position",
    "width_limit": "Width estimate",
    "margin_limit": "Outer margin",
}


def queue(df, n=60):
    require(0 < n <= len(df) and df.sha256.is_unique, "Bad sampling frame.")
    rank = sorted(
        df.itertuples(index=False),
        key=lambda r: digest(f"medial-{SEED}-{r.source_sha256}".encode()),
    )
    cards = []
    manifest = []
    for i, r in enumerate(rank):
        if i >= n and not r.flag:
            continue
        code = f"MT{len(cards) + 1:04d}"
        group = "random" if i < n else "warning"
        crop = r.path.removeprefix(PREFIX + "/")
        full = "../" + r.source_path.removeprefix("private/")
        cards.append(
            {
                "code": code,
                "side": r.side,
                "group": group,
                "crop": crop,
                "film": full,
                "box": [v / 512 for v in (r.x0, r.y0, r.span, r.span)],
                "flags": [REASONS[s] for s in r.alerts.split("|") if s],
            }
        )
        manifest.append(
            {
                "code": code,
                "side": r.side,
                "group": group,
                "crop": crop,
                "crop_sha256": r.sha256,
                "source": full,
                "source_sha256": r.source_sha256,
                "x0": r.x0,
                "y0": r.y0,
                "span": r.span,
                "alerts": r.alerts,
            }
        )
    require(
        sum(bool(c["flags"]) for c in cards) == df.flag.sum(),
        "Missing technical alerts.",
    )
    return cards, pd.DataFrame(manifest).to_csv(index=False).encode()


def page(cards, signature):
    from . import crop_queue

    html = crop_queue.PAGE
    start = html.index("const groups=")
    end = html.index("const byCode=", start)
    html = (
        html[:start]
        + """
const groups={random:"Random sample",warning:"Remaining alerts"};
const descriptions={random:"60 randomly sampled knees, including any alerts. After this set, choose Remaining alerts. A accepts, F flags and U undoes. Arrow keys navigate.",
 warning:"All other crops with an automated alert. Check visual placement independently. An alert alone does not require rejection."};
"""
        + html[end:]
    )
    shortcuts = """
 if(e.altKey||e.ctrlKey||e.metaKey||e.shiftKey)return;
 const action=({a:"approve",f:"recheck",u:"undo"})[e.key.toLowerCase()];
 if(action){e.preventDefault();el(action).click();return}
"""
    for old, new in [
        ("Knee crop review", "Medial tibial plateau review"),
        ("Study sample", "Blinded sample"),
        (
            "Compare the crop with the film. Check joint margins, side and residual markers. Approval covers framing only.",
            "Check that the box includes the medial joint margin and the tibial bone immediately below it. Flag wrong locations, major cutoff, obscuring hardware or artifacts. Approval covers crop placement only.",
        ),
        (
            "Film preview · Patient right on viewer left",
            "Whole knee · Medial on viewer right",
        ),
        ("Bilateral film preview", "Oriented whole knee"),
        ("Full study crop", "Medial tibial plateau crop"),
        ('[["outline",0],["circle",1/140]]', '[["outline",0]]'),
        ('<div id="circle"></div>', ""),
        ("grid-template-columns:1.5fr 1fr", "grid-template-columns:1fr 1fr"),
        (
            "Rectangle · 140 mm field. Dashed circle · retained area. Check the original DICOM for details.",
            "The rectangle shows the precise region used by the model. Medial is on the right in both views.",
        ),
        ("Crop · Medial on viewer right", "Medial tibial crop · 224 × 224"),
        (
            "Private checkpoint for all three groups.",
            "Private checkpoint for both sets.",
        ),
        ("OAI_BML_local/private/dev02", "OAI_BML_local/private/dev07"),
        ("crop_decisions.json", PROGRESS),
        ("Recheck &amp; next", "Flag &amp; next [F]"),
        ("Approve &amp; next →", "Accept &amp; next [A]"),
        ('id="undo">Undo', 'id="undo">Undo [U]'),
        (' if(e.key==="ArrowRight"', shortcuts + ' if(e.key==="ArrowRight"'),
        ("__ITEMS__", json.dumps(cards, separators=(",", ":"), sort_keys=True)),
        ("__SHA__", signature),
    ]:
        require(old in html, "Changed local viewer template.")
        html = html.replace(old, new)
    return html.encode()


def viewer(root, df):
    cards, listing = queue(df)
    signature = digest(listing)
    files = {
        PREFIX + "/medial_review.csv": listing,
        PREFIX + "/medial_review.html": page(cards, signature),
    }
    path = root / PREFIX / PROGRESS
    if not path.exists():
        files[PREFIX + "/" + PROGRESS] = json.dumps(
            {"queue": signature, "decisions": {}}
        ).encode()
    publish(root, files)
    state = json.loads(owned(path).read_bytes())
    choices = state.get("decisions")
    require(
        state.get("queue") == signature
        and isinstance(choices, dict)
        and choices.keys() <= {c["code"] for c in cards}
        and set(choices.values()) <= {"approved", "recheck"},
        "Conflicting progress file preserved.",
    )
    print(
        "Verified blinded review queue",
        len(cards),
        "including 60 random cases and all alerts. Decisions",
        len(choices),
        flush=True,
    )


def run(root):
    from . import extra_knees
    from .encode_cohort import checked_data

    base = checked_data(root)
    extra = extra_knees.read(root, base)[0]
    df = prepare(root, base, extra)
    viewer(root, df)
    return df


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    run(cli.parse_args().root)
