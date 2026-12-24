"""Record a confirmed batch review of the exact 60 auxiliary crop sample."""

import argparse
import csv
import io
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from . import extra_review
from .crop_approval import digest
from .crop_signoff import reconcile, save_progress
from .development_folds import publish, require
from .extra_knees import PREFIX, owner
from .extra_review import PROGRESS, N

BEFORE = "auxiliary_progress_before_batch.json"
RECORD = "auxiliary_signoff.json"
REPORT = "outputs/dev06/extra_signoff.md"


def snapshot(root):
    folder = root / PREFIX
    for directory in [
        folder.parent.parent,
        folder.parent,
        folder,
        folder / "review_previews",
    ]:
        owner(directory)
    for name in [
        PROGRESS,
        "review_sample.csv",
        "review.html",
        "features.json",
        "features.npy",
        *(f"review_previews/AX{k:03d}.jpg" for k in range(1, N + 1)),
    ]:
        require(owner(folder / name).is_file(), "Missing viewer or cache artifact.")
    # Rebuild the blinded sample, source-film previews and viewer in memory and
    # temporary storage. Existing files must be identical and are never replaced.
    extra_review.run(root)
    listing = (folder / "review_sample.csv").read_bytes()
    records = list(csv.DictReader(io.StringIO(listing.decode())))
    require(
        len(records)
        == N
        == len({r["code"] for r in records})
        == len({r["film"] for r in records})
        and len({r["crop_sha256"] for r in records}) == N,
        "Unexpected review membership.",
    )
    cards = [{"code": r["code"], "group": "random"} for r in records]
    features = (folder / "features.json").read_bytes()
    require(
        json.loads(features)["sha256"]
        == digest((folder / "features.npy").read_bytes()),
        "Auxiliary features changed.",
    )
    return cards, {
        "queue": digest(listing),
        "gallery_sha256": digest((folder / "review.html").read_bytes()),
        "features_manifest_sha256": digest(features),
        "index_sha256": digest((folder / "crop_index.csv").read_bytes()),
        "preview_sha256": [digest((folder / r["film"]).read_bytes()) for r in records],
        "scope": "Only the 60 sampled contralateral crops, for image framing and usability.",
        "decision": "approved",
        "source": "Explicit batch confirmation for the sampled auxiliary crops.",
    }


def report(state):
    return f"""# Auxiliary crop sample review

The confirmation covers the sampled contralateral crops only. The viewer held {state["saved_before"]} saved individual decisions before the batch confirmation. The original progress file was archived intact. The batch confirmation was recorded at {state["recorded_utc"]}.

The sample covers 60 of 591 additional training-only knees (10.2%). The remaining 531 knees were outside this sample. Approval is limited to these 60 crops. It leaves native status, hardware, projection and clinical eligibility unchanged. The 129 crops withheld for automated warnings remain excluded.

The sample list, viewer, source previews, crop hashes and feature cache were verified. No training input, participant assignment or model result changed. The [original selection report](extra.md) describes the status at cache generation, before this review.
"""


def run(root, record=False):
    folder = root / PREFIX
    current, original, approval = (folder / x for x in (PROGRESS, BEFORE, RECORD))
    require(
        not any(p.is_symlink() for p in (current, original, approval, root / REPORT)),
        "Unsafe review location.",
    )
    cards, state = snapshot(root)
    before = owner(original if original.exists() else current).read_bytes()
    effective = reconcile(cards, state["queue"], before)
    state.update(
        before_sha256=digest(before),
        after_sha256=digest(effective),
        saved_before=len(json.loads(before)["decisions"]),
    )
    if approval.exists():
        require(original.exists(), "Missing pre-confirmation checkpoint.")
        state["recorded_utc"] = json.loads(owner(approval).read_bytes())["recorded_utc"]
    else:
        require(record, "No recorded batch confirmation.")
        state["recorded_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    saved = (json.dumps(state, sort_keys=True, indent=2) + "\n").encode()
    if record:
        require(
            owner(current).read_bytes() in (before, effective),
            "Progress has changed. Preserve new decisions.",
        )
        publish(root, {PREFIX + "/" + BEFORE: before, PREFIX + "/" + RECORD: saved})
        save_progress(current, before, effective)
    require(
        owner(original).read_bytes() == before
        and owner(approval).read_bytes() == saved
        and json.loads(owner(current).read_bytes()) == json.loads(effective),
        "Checkpoint has changed since sign-off.",
    )
    text = report(state).encode()
    if record:
        publish(root, {REPORT: text})
    require(owner(root / REPORT).read_bytes() == text, "Changed sign-off report.")
    print(
        "Verified all 60 sampled auxiliary approvals with",
        state["saved_before"],
        "prior decisions. No training changes.",
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--record-confirmed-batch", action="store_true")
    args = parser.parse_args()
    run(args.root, args.record_confirmed_batch)
