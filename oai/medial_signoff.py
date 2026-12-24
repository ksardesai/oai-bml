"""Preserve a queue-level approval of the dev07 medial tibial review."""

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from . import extra_knees
from . import medial_crop as crop
from .crop_approval import digest
from .development_folds import publish, require
from .encode_cohort import checked_data

BEFORE = "private/dev08/medial_progress_at_signoff.json"
RECORD = "private/dev08/medial_signoff.json"
REPORT = "outputs/dev08/medial_signoff.md"
CURRENT = f"{crop.PREFIX}/{crop.PROGRESS}"


def snapshot(root):
    base = checked_data(root)
    extra = extra_knees.read(root, base)[0]
    frame = crop.read(root, base, extra)
    cards, listing = crop.queue(frame)
    signature = digest(listing)
    gallery = crop.page(cards, signature)
    folder = crop.owned(root / crop.PREFIX)
    require(
        crop.owned(folder / "medial_review.csv").read_bytes() == listing
        and crop.owned(folder / "medial_review.html").read_bytes() == gallery,
        "Review queue or viewer changed.",
    )
    random = sum(c["group"] == "random" for c in cards)
    alerts = sum(bool(c["flags"]) for c in cards)
    require(
        len(frame) == 2607
        and len(cards) == 287
        and alerts == frame.flag.sum() == 238
        and random == 60
        and len({c["code"] for c in cards}) == len(cards)
        and len({c["crop"] for c in cards}) == len(cards)
        and all(
            c["group"] == "random" or (c["group"] == "warning" and c["flags"])
            for c in cards
        ),
        "Unexpected medial review membership.",
    )
    return {c["code"] for c in cards}, {
        "queue": signature,
        "gallery_sha256": digest(gallery),
        "index_sha256": digest(crop.owned(root / crop.INDEX).read_bytes()),
        "pool": len(frame),
        "reviewed": len(cards),
        "random": random,
        "alerts": alerts,
        "decision": "retain all reviewed medial tibial crops",
        "source": "Explicit batch confirmation.",
        "scope": "Framing and usability of the complete dev07 medial review queue only.",
        "limitations": "The assessment covers crop placement and usability only.",
    }


def approval(codes, state, before, stamp):
    progress = json.loads(before)
    choices = progress.get("decisions")
    require(
        progress.get("queue") == state["queue"]
        and isinstance(choices, dict)
        and choices.keys() <= codes
        and set(choices.values()) <= {"approved", "recheck"},
        "Invalid saved progress for this queue.",
    )
    return {
        **state,
        "saved_individual": len(choices),
        "saved_recheck": sum(choice == "recheck" for choice in choices.values()),
        "progress_sha256": digest(before),
        "recorded_utc": stamp,
    }


def report(s):
    return f"""# Medial tibial crop review

The confirmation covers {s["reviewed"]} reviewed medial tibial crops. The queue contained {s["random"]} random crops plus {s["reviewed"] - s["random"]} additional automated alerts. All {s["alerts"]} flagged crops were included, with {s["alerts"] + s["random"] - s["reviewed"]} in the random sample. The batch decision was recorded at {s["recorded_utc"]}.


The original viewer contained {s["saved_individual"]} saved individual entries at confirmation. The checkpoint was archived byte for byte and left unchanged. The batch approval is recorded separately. No individual decisions were generated. Of the {s["pool"]:,} medial tibial crops, {s["pool"] - s["reviewed"]:,} were outside this queue. Approval applies to the reviewed medial crops only and leaves all original flags, participant assignments, eligibility rules and training images unchanged.

The blinded sample, alert coverage, source and regional image digests, overlay positions and viewer were verified. See the [original localization report](../dev07/medial.md) for the technical criteria before visual review.
"""


def run(root, record=False):
    codes, state = snapshot(root)
    current, copy, receipt, note = (root / p for p in (CURRENT, BEFORE, RECORD, REPORT))
    require(
        not any(p.is_symlink() for p in (current, copy, receipt, note)),
        "Unsafe checkpoint location.",
    )
    live = crop.owned(current).read_bytes()
    if receipt.exists():
        require(copy.exists(), "Original progress archive missing.")
        before = crop.owned(copy).read_bytes()
        stamp = json.loads(crop.owned(receipt).read_bytes())["recorded_utc"]
    else:
        require(record, "No confirmed batch recorded.")
        before = live
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
    require(
        before == live,
        "Viewer progress has changed since sign-off. New decisions are preserved.",
    )
    signed = approval(codes, state, before, stamp)
    files = {
        BEFORE: before,
        RECORD: (json.dumps(signed, sort_keys=True, indent=2) + "\n").encode(),
        REPORT: report(signed).encode(),
    }
    if record:
        publish(root, files)
    require(
        crop.owned(current).read_bytes() == before
        and all(
            crop.owned(root / p).read_bytes() == expected
            for p, expected in files.items()
        ),
        "Batch approval or viewer changed.",
    )
    print(
        "Verified the medial review batch of",
        signed["reviewed"],
        "crops. All retained. Viewer unchanged.",
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--record-confirmed-batch", action="store_true")
    args = parser.parse_args()
    run(args.root, args.record_confirmed_batch)
