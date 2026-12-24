"""Record and verify the study lead's batch approval of the dev08 review queue."""

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from . import medial_crop as crop
from . import regional_crops as regions
from . import regional_review as review
from .crop_approval import digest
from .development_folds import publish, require
from .medial_signoff import approval

CURRENT = review.PREFIX + "/" + review.FILE
BEFORE = "private/dev09/regional_progress_at_signoff.json"
RECORD = "private/dev09/regional_signoff.json"
REPORT = "outputs/dev09/regional_signoff.md"


def snapshot(root):
    """Rebuild the blinded sample and compare original and displayed pixel data."""
    src = crop.sources(root, *regions.source(root))
    frames = {r: regions.load(root, src, r) for r in regions.NAMES}
    cards, manifest = review.queue(frames)
    queue = digest(manifest)
    viewer = review.page(cards, queue)
    folder = root / review.PREFIX
    require(
        crop.owned(folder / "regional_review.csv").read_bytes() == manifest
        and crop.owned(folder / "regional_review.html").read_bytes() == viewer,
        "Regional queue or viewer differs from the source manifest.",
    )
    codes = {c["code"] for c in cards}
    knees = {c["film"] for c in cards}
    paths = {c["crop"] for c in cards}
    require(
        len(codes) == len(paths) == len(cards) == 1201 and len(knees) == 666,
        "Unexpected regional review membership.",
    )
    details = {}
    samples = []
    for region, df in frames.items():
        sample = [c for c in cards if c["group"] == region + "_sample"]
        warning = [c for c in cards if c["group"] == region + "_warning"]
        selected = df.loc[
            df.path.isin({review.PREFIX + "/" + c["crop"] for c in sample + warning})
        ]
        alerts = int(df.flag.sum())
        samples.append({c["film"] for c in sample})
        require(
            len(df) == 2607
            and len(sample) == len(samples[-1]) == 60
            and samples[-1] == samples[0]
            and len(selected) == len(sample) + len(warning)
            and all(c["flags"] for c in warning)
            and int(selected.flag.sum()) == alerts,
            "Wrong sample, missing source crops or incomplete alert coverage.",
        )
        for row in selected.itertuples(index=False):
            source = crop.source_array(root, row)
            box = regions.box(source, region)
            require(
                all(box[key] == getattr(row, key) for key in ("x0", "y0", "x1", "y1"))
                and digest(crop.resized(source, box)) == row.sha256,
                "Regional framing or displayed pixels differ from the original knee.",
            )
        details[region] = {
            "pool": len(df),
            "random": len(sample),
            "additional_alerts": len(warning),
            "reviewed": len(selected),
            "alerts": alerts,
            "index_sha256": digest(
                crop.owned(folder / region / "crops.csv").read_bytes()
            ),
        }
    require(
        sum(x["reviewed"] for x in details.values()) == len(cards),
        "Unexpected region group.",
    )
    return codes, {
        "queue": queue,
        "gallery_sha256": digest(viewer),
        "regions": details,
        "pool": sum(len(df) for df in frames.values()),
        "reviewed": len(cards),
        "knees": len(knees),
        "alerts": sum(x["alerts"] for x in details.values()),
        "decision": "Retain all reviewed regional crops.",
        "source": "Explicit batch confirmation of regional crops.",
        "scope": "Crop placement and usability in the complete dev08 review queue.",
    }


def report(s):
    lines = [
        "# Regional crop approval",
        "",
        f"The confirmation covers {s['reviewed']:,} queued regional views across {s['knees']:,} knees. The separate batch confirmation was recorded at {s['recorded_utc']}. All reviewed views were retained.",
        "",
        "| Region | Shared random sample | Additional alerts | Approved in batch | Total generated |",
        "|---|---:|---:|---:|---:|",
    ]
    for region, name in regions.NAMES.items():
        d = s["regions"][region]
        lines.append(
            f"| {name} | {d['random']} | {d['additional_alerts']} | {d['reviewed']} | {d['pool']:,} |"
        )
    lines.extend(
        [
            "",
            f"The same knees formed the random sample in all three regions. The queue included all {s['alerts']:,} automated alerts, including any in that sample. Another {s['pool'] - s['reviewed']:,} of the {s['pool']:,} generated regional crops were outside the review queue. No individual review is inferred for those crops.",
            "",
            f"The local viewer progress file held {s['saved_individual']:,} individual decisions, including {s['saved_recheck']} marked for recheck. It was archived byte for byte and left unchanged. No individual decisions were generated. Original flags, eligibility criteria, fold assignments and training images remain unchanged.",
            "",
            "The sample, alerts, source images, regional crop digests and viewer were checked. Every queued crop was reconstructed from its source knee and verified against the displayed region. This approval concerns placement and usability only.",
            "",
            "[Selection and technical checks](../dev08/crops.md) · [Earlier medial tibial approval](../dev08/medial_signoff.md)",
            "",
        ]
    )
    return "\n".join(lines)


def run(root, record=False):
    codes, state = snapshot(root)
    live, archive, receipt = (root / name for name in (CURRENT, BEFORE, RECORD))
    for file in (live, archive, receipt, root / REPORT):
        require(
            not file.is_symlink() and not file.parent.is_symlink(),
            "Unsafe review path.",
        )
    current = crop.owned(live).read_bytes()
    if receipt.exists():
        require(archive.exists(), "Previous viewer archive missing.")
        before = crop.owned(archive).read_bytes()
        stamp = json.loads(crop.owned(receipt).read_bytes())["recorded_utc"]
        require(
            current == before,
            "The viewer has changed since confirmation. New decisions were preserved.",
        )
    else:
        require(record, "No recorded regional batch approval.")
        before = current
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
    state = approval(codes, state, before, stamp)
    files = {
        BEFORE: before,
        RECORD: (json.dumps(state, sort_keys=True, indent=2) + "\n").encode(),
        REPORT: report(state).encode(),
    }
    if record:
        publish(root, files)
    require(
        crop.owned(live).read_bytes() == before
        and all(crop.owned(root / k).read_bytes() == v for k, v in files.items()),
        "Changed regional approval record or progress file.",
    )
    print(
        "Verified regional approval for",
        state["reviewed"],
        "views across",
        state["knees"],
        "knees. Original viewer preserved.",
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--record-confirmed-batch", action="store_true")
    args = parser.parse_args()
    run(args.root, args.record_confirmed_batch)
