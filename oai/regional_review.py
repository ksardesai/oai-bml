"""One private offline viewer for the new lateral tibial and femoral crops."""

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from . import medial_crop as mt
from . import regional_crops as rc
from .crop_approval import digest
from .development_folds import SEED, publish, require

PREFIX = "private/dev08"
FILE = "regional_progress.json"
REASONS = {**mt.REASONS, "poor_edge": "Low edge contrast (either side)"}


def queue(frames, n=60):
    """Share one deterministic random source sample and include all other alerts."""
    require(set(frames) == set(rc.NAMES), "Incomplete region list.")
    reference = frames["lt"]
    require(
        0 < n <= len(reference) and reference.source_sha256.is_unique,
        "Invalid review sample.",
    )
    rank = sorted(
        reference.source_sha256, key=lambda sha: digest(f"dev08-{SEED}-{sha}".encode())
    )
    cards, manifest = [], []
    for region, name in rc.NAMES.items():
        df = frames[region]
        require(
            df[mt.FIELDS + mt.SOURCE].equals(reference[mt.FIELDS + mt.SOURCE])
            and df.region.eq(region).all()
            and df.sha256.is_unique,
            "Different source order.",
        )
        rows = df.set_index("source_sha256", drop=False).loc[rank]
        count = 0
        for i, r in enumerate(rows.itertuples(index=False)):
            if i >= n and not r.flag:
                continue
            count += 1
            code = f"{region.upper()}{count:04d}"
            group = region + ("_sample" if i < n else "_warning")
            crop = r.path.removeprefix(PREFIX + "/")
            full = "../" + r.source_path.removeprefix("private/")
            cards.append(
                {
                    "code": code,
                    "group": group,
                    "side": r.side,
                    "name": name,
                    "crop": crop,
                    "film": full,
                    "box": [v / 512 for v in (r.x0, r.y0, r.span, r.span)],
                    "flags": [REASONS[key] for key in r.alerts.split("|") if key],
                }
            )
            manifest.append(
                {
                    "code": code,
                    "group": group,
                    "side": r.side,
                    "region": region,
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
        require(count == n + rows.flag.iloc[n:].sum(), "Review coverage mismatch.")
    require(
        sum(bool(c["flags"]) for c in cards)
        == sum(df.flag.sum() for df in frames.values()),
        "Missing warnings.",
    )
    return cards, pd.DataFrame(manifest).to_csv(index=False).encode()


def page(cards, signature):
    html = mt.page(cards, signature).decode()
    i = html.index("const groups=")
    j = html.index("const byCode=", i)
    groups = {}
    descriptions = {}
    for code, title in [("sample", "Random sample"), ("warning", "Additional alerts")]:
        for region, name in rc.NAMES.items():
            key = region + "_" + code
            groups[key] = name + " · " + title
            desc = (
                "The same 60 randomly selected knees appear in each region."
                if code == "sample"
                else "All other technical alerts for this region appear here."
            )
            descriptions[key] = (
                desc
                + " Press A to accept, F to flag for follow-up or U to undo. Arrow keys navigate."
            )
    html = (
        html[:i]
        + "const groups="
        + json.dumps(groups)
        + ",descriptions="
        + json.dumps(descriptions)
        + ";\n"
        + html[j:]
    )
    for old, new in [
        ("Medial tibial plateau review", "Regional crop review"),
        (
            "Check that the box includes the medial joint margin and the tibial bone immediately below it. Flag wrong locations, major cutoff, obscuring hardware or artifacts. Approval covers crop placement only.",
            "Check that each box includes the named joint margin and nearby bone. A faint joint line can be acceptable. Flag misplaced or cut-off crops for follow-up. All crops remain included.",
        ),
        ("Medial tibial plateau crop", "Selected regional crop"),
        ('"Medial tibial crop · 224 × 224"', 'r.name+" · 224 × 224"'),
        (
            "Whole knee · Medial on viewer right",
            "Whole knee · Lateral on left · Medial on right",
        ),
        (
            "Medial is on the right in both views.",
            "Lateral lies to the left and medial to the right. The femur is above the joint and the tibia below.",
        ),
        ("OAI_BML_local/private/dev07", "OAI_BML_local/private/dev08"),
        (mt.PROGRESS, FILE),
        (
            "Private checkpoint for both sets.",
            "Private checkpoint for all three regions.",
        ),
        ('r.code+" · "+side(r)', 'r.name+" · "+r.code+" · "+side(r)'),
    ]:
        require(old in html, "Unexpected existing viewer template.")
        html = html.replace(old, new)
    return html.encode()


def report(df, region):
    name = rc.NAMES[region]
    side = "lateral" if region[0] == "l" else "medial"
    femur = region[1] == "f"
    direction = "above" if femur else "below"
    offset = "below" if femur else "above"
    boundary = df.lateral - df.x0 if region[0] == "l" else df.x1 - df.medial
    projection = (
        "A PA view superimposes the central and posterior femoral subregions."
        if femur
        else "A PA view superimposes the anterior, central and posterior tibial subregions."
    )
    lines = [
        "# " + name + " localization",
        "",
        (
            f"All {len(df):,} knees from {df.id.nunique():,} people have a 224 × 224 image. Of these, {int(df.flag.sum()):,} triggered at least one technical alert. "
            "Every crop remains included regardless of visibility or alerts. The MRI outcome definition separately determines which knees contribute to that analysis."
        ),
        "",
        (
            "Each source is an oriented single knee on a nominal 140 mm square. The left knees were reflected during initial whole-knee preparation. "
            "Both sides now have medial on the right. The search axes reverse for the lateral half and for femoral searches. "
            "The original, oriented image supplies the pixels without further reflection. MRI labels, reader grades and site do not guide region selection."
        ),
        "",
        (
            f"The dev07 detector estimates right and left bone margins 22–45 pixels {direction} the center of the original 512 × 512 field. "
            f"It looks for a trough near the joint on the {side} side. The square starts ten pixels across the midline and 32 pixels {offset} the estimated joint level, "
            f"extending {direction} the joint. The field adapts to the estimated outer margin and fits inside the parent mask. Lanczos resampling produces the final square. "
            f"{projection} Each field includes tissue outside the target, including the opposing margin."
        ),
        "",
        "## Geometry on the 512 × 512 image",
        "",
        "| Measure | 5th percentile | Median | 95th percentile |",
        "|---|---:|---:|---:|",
    ]
    for label, series in [
        ("Midline x", df.mid),
        ("Joint line y", df.line),
        ("Width between estimated bone edges, nominal mm", df.width * 140 / 512),
        ("Crop side, nominal mm", df.span * 140 / 512),
        ("Extension past estimated outer edge, nominal mm", boundary * 140 / 512),
    ]:
        quantiles = series.quantile([0.05, 0.5, 0.95])
        lines.append(
            "| " + label + " | " + " | ".join(f"{x:.1f}" for x in quantiles) + " |"
        )
    lines.extend(
        [
            "",
            "## Technical alerts",
            "",
            "Each crop may carry multiple alerts. Intensity units refer to 8-bit gray levels. The checks assess geometry and contrast. The estimated borders can follow other anatomical structures.",
            "",
            "| Rule | Knees |",
            "|---|---:|",
        ]
    )
    for key, rule in zip(
        mt.CHECKS,
        (
            "Either edge drop below 6 over 20 pixels",
            "Unadjusted center displacement above 43 pixels",
            "Local trough contrast below 2",
            "Joint estimate displaced at least 24 pixels",
            "Width outside 205–343 pixels",
            "Outer edge on or beyond crop boundary",
        ),
        strict=True,
    ):
        lines.append(f"| {rule} | {int(df.alerts.str.contains(key).sum()):,} |")
    lines.extend(
        [
            "",
            "The private viewer contains a shared random sample of 60 knees and every additional alert for this region. These are new crops. Approval for the medial tibial review does not cover them.",
            "",
        ]
    )
    return "\n".join(lines)


def viewer(root, frames):
    cards, manifest = queue(frames)
    signature = digest(manifest)
    files = {
        PREFIX + "/regional_review.csv": manifest,
        PREFIX + "/regional_review.html": page(cards, signature),
    }
    path = root / PREFIX / FILE
    if not path.exists():
        files[PREFIX + "/" + FILE] = json.dumps(
            {"queue": signature, "decisions": {}}
        ).encode()
    lines = [
        "# Regional crop review",
        "",
        "The three new regions use the same 60 randomly selected knees. Every other technical alert appears in the corresponding additional group. Alerts do not change inclusion. The original medial tibial review remains separate.",
        "",
        "| Region | Crops | Alerts in random sample | Additional alerts | Total queued |",
        "|---|---:|---:|---:|---:|",
    ]
    for region, name in rc.NAMES.items():
        df = frames[region]
        files[f"outputs/dev08/{region}/crops.md"] = report(df, region).encode()
        sample = sum(
            bool(c["flags"]) and c["group"] == region + "_sample" for c in cards
        )
        other = sum(c["group"] == region + "_warning" for c in cards)
        lines.append(
            f"| [{name}]({region}/crops.md) | {len(df):,} | {sample} | {other} | {60 + other} |"
        )
    lines.extend(
        [
            "",
            (
                f"The queue has {len(cards):,} regions across {len({c['film'] for c in cards}):,} individual whole-knee crops. "
                "Open the private viewer at `private/dev08/regional_review.html`. Use **Connect progress file** and select the adjacent `regional_progress.json` before starting. On browsers without file access, use **Review summary** to save a checkpoint locally before closing."
            ),
            "",
            "Check the joint margin and neighboring bone on the named side. A faint joint line alone can be acceptable. A accepts the placement, F flags a case for follow-up and U undoes the last decision. Use the group selector for additional alerts or other regions. No decision automatically removes an observation.",
            "",
        ]
    )
    files["outputs/dev08/crops.md"] = "\n".join(lines).encode()
    publish(root, files)
    state = json.loads(mt.owned(path).read_bytes())
    d = state.get("decisions")
    require(
        state.get("queue") == signature
        and isinstance(d, dict)
        and d.keys() <= {c["code"] for c in cards}
        and set(d.values()) <= {"approved", "recheck"},
        "Unexpected progress state. Existing decisions preserved.",
    )
    print("Verified", len(cards), "queued regions and", len(d), "saved decisions.")


def run(root):
    src = mt.sources(root, *rc.source(root))
    frames = {r: rc.load(root, src, r) for r in rc.NAMES}
    viewer(root, frames)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)
