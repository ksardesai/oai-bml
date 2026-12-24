"""Bind the study lead's explicit crop assessment to the read-only pilot gallery."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from .crop_preview import PAGE, cards
from .development_folds import publish, require


def digest(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(root):
    folder = root / "private/dev01"
    rows = cards(root / "private")
    expected = PAGE.replace(
        "__ITEMS__", json.dumps(rows, separators=(",", ":"))
    ).encode()
    gallery = folder / "crop_review.html"
    require(
        not gallery.is_symlink() and gallery.read_bytes() == expected,
        "Gallery and crop index do not agree.",
    )
    count = sum(bool(r["flags"]) for r in rows)
    require(len(rows) == 63 and count == 22, "Unexpected pilot gallery.")
    return {
        "gallery_sha256": digest(expected),
        "index_sha256": digest((folder / "crop_index.csv").read_bytes()),
        "files": {r["crop"]: digest((folder / r["crop"]).read_bytes()) for r in rows},
        "warnings": count,
        "assessment": "Explicit confirmation of the full pilot crop queue.",
        "scope": "Crop appearance only. Source eligibility and algorithm warnings unchanged.",
    }


def verify(root):
    record = root / "private/dev01/crop_approval.json"
    require(
        record.is_file()
        and not record.is_symlink()
        and json.loads(record.read_bytes()) == snapshot(root),
        "Pilot review or gallery has changed.",
    )


def record_approval(root):
    status = snapshot(root)
    report = """# Pilot crop appearance

This batch confirmation covers the pilot crop gallery only. It leaves the source film assessment unchanged.
"""
    publish(
        root,
        {
            "private/dev01/crop_approval.json": (
                json.dumps(status, sort_keys=True, indent=2) + "\n"
            ).encode(),
            "outputs/dev01/crop_approval.md": report.encode(),
        },
    )
    verify(root)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--record-confirmed-approval", action="store_true")
    args = cli.parse_args()
    if args.record_confirmed_approval:
        record_approval(args.root)
    else:
        verify(args.root)
    print("Confirmed 63 approved pilot crops, including 22 with warnings.")
