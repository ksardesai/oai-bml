"""Bind a reported batch approval to the two requested review groups, never to metadata."""

import argparse
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from . import crop_approval, crop_queue
from .cohort_archive import read
from .crop_approval import digest
from .crop_cohort import verify_pilot
from .development_folds import publish, require

BASE = "private/dev02/"
REPORT = "outputs/dev02/crop_signoff.md"
REQUESTED = {"random", "warning"}


def reconcile(cards, signature, raw):
    """Return the viewer's effective state. Never silently override a recheck."""
    old = json.loads(raw)
    require(
        set(old) == {"queue", "decisions"}
        and old["queue"] == signature
        and isinstance(old["decisions"], dict),
        "Wrong or invalid checkpoint.",
    )
    codes = {r["code"] for r in cards}
    decisions = old["decisions"].copy()
    require(
        len(codes) == len(cards)
        and set(decisions) <= codes
        and all(v in ("approved", "recheck") for v in decisions.values()),
        "Unrecognized review codes or choices.",
    )
    for row in cards:
        require(row["group"] in crop_queue.GROUPS, "Unrecognized crop group.")
        if row["group"] in REQUESTED:
            key = row["code"]
            require(
                decisions.get(key) != "recheck",
                "A saved recheck requires reconciliation.",
            )
            decisions[key] = "approved"
    return json.dumps(
        {"queue": signature, "decisions": decisions}, separators=(",", ":")
    ).encode()


def snapshot(root):
    private = root / "private"
    base = private / "dev02"
    crop_approval.verify(root)
    prior = {(r["id"], r["side"]) for r in read(private / "dev01/crop_index.csv")}
    rows = read(base / "crop_index.csv")
    require(len(rows) == 2016 and len(prior) == 63, "Changed acquisition cohort.")
    previews, cards = crop_queue.queue(
        base, crop_queue.jobs_for_study(root), crop_queue.frozen(private), rows, prior
    )
    payload = json.dumps(cards, separators=(",", ":"), sort_keys=True)
    index = (base / "crop_index.csv").read_bytes()
    signature = digest(payload.encode() + index)
    gallery = (
        crop_queue.PAGE.replace("__ITEMS__", payload)
        .replace("__SHA__", signature)
        .encode()
    )
    require(
        gallery == (base / "crop_review.html").read_bytes(),
        "Viewer differs from the generated queue.",
    )
    require(len(previews) == 1113 and len(cards) == 1284, "Changed viewer size.")
    for r in rows:
        file = base / r["path"]
        require(
            file.parent == base / "crops"
            and not file.is_symlink()
            and not file.parent.is_symlink()
            and digest(file.read_bytes()) == r["sha256"],
            "Changed model crop.",
        )
    pilot_warnings = verify_pilot(private / "dev01", base, rows)
    groups = {}
    for group in crop_queue.GROUPS:
        items = [c for c in cards if c["group"] == group]
        groups[group] = [
            len({c["film"] for c in items}),
            len(items),
            sum(bool(c["flags"]) for c in items),
        ]
    require(
        [groups[k][:2] for k in crop_queue.GROUPS]
        == [[171, 192], [509, 616], [433, 476]]
        and groups["technical"][2] == 0
        and pilot_warnings == 22,
        "Unexpected group counts.",
    )
    reviewed = {c["crop"] for c in cards if c["group"] in REQUESTED}
    pilot = {r["path"] for r in rows if (r["id"], r["side"]) in prior}
    warnings = {r["path"] for r in rows if r["flags"]}
    require(
        len(reviewed) == 808
        and len(pilot) == 63
        and reviewed.isdisjoint(pilot)
        and len(warnings) == 635
        and warnings <= reviewed | pilot,
        "Review coverage mismatch.",
    )
    for file in (base / "encoder.json", private / "dev03/tail.json"):
        require(
            json.loads(file.read_bytes())["inputs"]["index"] == digest(index),
            "Training crop index differs.",
        )
    return cards, {
        "queue": signature,
        "groups": groups,
        "gallery_sha256": digest(gallery),
        "index_sha256": digest(index),
        "pilot_sha256": digest((private / "dev01/crop_approval.json").read_bytes()),
        "scope": sorted(REQUESTED),
        "decision": "approved",
        "source": "Explicit batch confirmation",
        "assessment": "Crop appearance and framing only. No source eligibility or metadata changes.",
    }


def save_progress(path, original, effective):
    if path.read_bytes() == effective:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(effective)
        tmp.flush()
        os.fsync(tmp.fileno())
        require(
            not path.is_symlink() and path.read_bytes() == original,
            "Progress changed during review.",
        )
        # Keep the saved checkpoint private and replace only the matching prior version.
        with tempfile.TemporaryDirectory(dir=path.parent) as staging:
            dest = Path(staging) / "new"
            os.link(tmp.name, dest)
            os.replace(dest, path)


def run(root, record=False):
    base = root / BASE
    current = base / "crop_decisions.json"
    original = base / "crop_decisions_before_batch.json"
    approval = base / "crop_signoff.json"
    require(
        not any(p.is_symlink() for p in (base, original, current, approval)),
        "Unsafe review path.",
    )
    cards, state = snapshot(root)
    before = original.read_bytes() if original.exists() else current.read_bytes()
    effective = reconcile(cards, state["queue"], before)
    state.update(
        before_sha256=digest(before),
        after_sha256=digest(effective),
        saved_before=len(json.loads(before)["decisions"]),
    )
    if approval.exists():
        state["recorded_utc"] = json.loads(approval.read_bytes())["recorded_utc"]
    else:
        require(record, "No signed batch on disk.")
        state["recorded_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    saved = (json.dumps(state, indent=2, sort_keys=True) + "\n").encode()
    if record:
        require(
            current.read_bytes() in (before, effective),
            "Review file changed. Preserve new decisions.",
        )
        publish(root, {BASE + original.name: before, BASE + approval.name: saved})
        save_progress(current, before, effective)
    require(
        original.read_bytes() == before
        and approval.read_bytes() == saved
        and json.loads(current.read_bytes()) == json.loads(effective),
        "Review has changed since sign-off.",
    )
    groups = state["groups"]
    report = f"""# Crop review complete

The confirmation covers the two verified groups. The viewer had {state["saved_before"]} individual decisions on disk before the batch confirmation. The original checkpoint is preserved. The effective viewer checkpoint reflects the batch confirmation. The approval was recorded at {state["recorded_utc"]}.

| Group | Films | Accepted crops | Crops with warnings |
|---|---:|---:|---:|
| Earlier pilot | 50 | 63 | 22 |
| Random sample | 171 | 192 | {groups["random"][2]} |
| Additional crop warnings | 509 | 616 | {groups["warning"][2]} |
| Total | 730 | 871 | 635 |

All 635 automatic crop warnings were covered. The 476 technical reference crops on 433 other films were outside the two requested groups. They have no crop warnings. No decision was extrapolated to other crops or metadata.

All 2,016 crop files matched the training manifest. No crops changed and no knees were removed. Existing results remain applicable to the same provisional cohorts. This review addresses framing. Original projection, hardware, native status, and eligibility are tracked separately. No clinical flags were assigned.

[Matched results](../dev04/comparison.md) · [Review groups](queue.md) · [Source-film review](../cohort01/review_progress.md)
"""
    if record:
        publish(root, {REPORT: report.encode()})
    require((root / REPORT).read_text() == report, "Inconsistent aggregate report.")
    print(
        "Verified 808 batch approvals, 63 pilot approvals and 635 of 635 warnings. No crop exclusions."
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--record-confirmed-batch", action="store_true")
    args = cli.parse_args()
    run(args.root, args.record_confirmed_batch)
