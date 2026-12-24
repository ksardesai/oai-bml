"""Compare file-meta references with DICOM data-set UIDs within the local selection."""

import argparse
import csv
import io
import logging
import os
import warnings
from collections import Counter, defaultdict
from pathlib import Path

from pydicom import dcmread
from pydicom.uid import UID

from oai.cohort_archive import atomic, read, require


def compare(rows):
    owners = defaultdict(set)
    media = defaultdict(set)
    for i, r in enumerate(rows):
        for uid in (r["study"], r["series"], r["image"]):
            if uid:
                owners[uid].add(i)
        if r["media"]:
            media[r["media"]].add(i)
    results = []
    for i, r in enumerate(rows):
        ref = r["media"]
        flags = []
        if not ref:
            flags.append("missing_file_uid")
        else:
            if ref != r["image"]:
                flags.append("file_uid_differs")
            if not UID(ref).is_valid:
                flags.append("invalid_file_uid")
            if owners[ref] - {i}:
                flags.append("other_dataset_link")
            if media[ref] - {i}:
                flags.append("reused_file_uid")
        if any(
            owners[uid] - {i} for uid in (r["study"], r["series"], r["image"]) if uid
        ):
            flags.append("shared_dataset_uid")
        if r["file_class"] and r["file_class"] != r["image_class"]:
            flags.append("file_class_differs")
        if flags:
            results.append({"filename": r["filename"], "flags": "|".join(flags)})
    return results


def scan(root):
    folder = root / "private/cohort01"
    plan = {r["filename"]: r for r in read(folder / "plan.csv")}
    headers = read(folder / "header_qc.csv")
    require(len(headers) == len(plan))
    rows = []
    for h in headers:
        if h["state"] != "read":
            continue
        name = h["filename"]
        require(name in plan)
        source = root / "data/raw" / name
        require(
            source.resolve().is_relative_to((root / "data/raw").resolve())
            and not source.is_symlink()
        )
        d = dcmread(
            source,
            force=True,
            stop_before_pixels=True,
            specific_tags=[
                "SOPInstanceUID",
                "SOPClassUID",
                "SeriesInstanceUID",
                "StudyInstanceUID",
            ],
        )
        row = {
            "filename": name,
            "media": str(d.file_meta.get("MediaStorageSOPInstanceUID", "")).strip(),
            "image_class": str(d.get("SOPClassUID", "")).strip(),
            "file_class": str(d.file_meta.get("MediaStorageSOPClassUID", "")).strip(),
        }
        for k, tag in [
            ("image", "SOPInstanceUID"),
            ("series", "SeriesInstanceUID"),
            ("study", "StudyInstanceUID"),
        ]:
            row[k] = str(d.get(tag, "")).strip()
            require(row[k] == h[k + "_uid"])
        rows.append(row)
    flags = compare(rows)
    counts = Counter(k for item in flags for k in item["flags"].split("|"))
    require(
        counts["file_uid_differs"]
        == sum("sop_uid_mismatch" in r["flags"].split("|") for r in headers)
    )
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=["filename", "flags"])
    writer.writeheader()
    writer.writerows(flags)
    atomic(folder / "uid_review.csv", buf.getvalue().encode(), True)
    text = (
        "# File identity checks\n\n"
        f"Checked {len(rows):,} of {len(plan):,} planned files against all study, series and image identifiers in that scan. "
        "Class identifiers describe object types and are excluded from the uniqueness comparisons.\n\n"
        "| Finding | Files |\n|---|---:|\n"
        + "".join(
            f"| {title} | {counts[k]} |\n"
            for k, title in [
                (
                    "file_uid_differs",
                    "File-meta SOP instance differs from dataset SOP instance",
                ),
                (
                    "other_dataset_link",
                    "File-meta SOP instance matches another exam’s dataset identifier",
                ),
                ("reused_file_uid", "File-meta SOP instance reused by another file"),
                (
                    "shared_dataset_uid",
                    "Study, series or image UID shared across exams",
                ),
                ("invalid_file_uid", "Invalid file-meta SOP instance identifier"),
                ("missing_file_uid", "Absent file-meta SOP instance identifier"),
                ("file_class_differs", "Object class mismatch"),
            ]
        )
        + "\nChecks are confined to the scanned studies. Counts may overlap. Keep all source identifiers unchanged and inspect exceptions before using UID-based linkage. A header discrepancy alone does not establish a patient mismatch.\n"
    )
    atomic(root / "outputs/cohort01/uid_audit.md", text.encode(), True)
    print("Examined", len(rows), "films", dict(counts))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    logging.disable(logging.CRITICAL)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scan(args.root)
