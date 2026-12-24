"""Audit a local pilot against the archive and the preselected screening exams."""

import argparse
import csv
import hashlib
import json
import os
import zlib
from collections import Counter
from pathlib import Path

from oai.screening_zip import expected, header, offline


def check(test):
    if not test:
        raise ValueError(
            "Unresolved pilot file, checksum, linkage or provenance. Inspect locally."
        )


def checked_receipts(folder):
    result = {}
    with (folder / "pilot_receipts.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            check(result.setdefault(row["file"], row) == row)
    return result


def verify(root, baseline, run):
    check(baseline.isidentifier() and run.isidentifier())
    folder = root / "private" / baseline
    raw = root / "data/raw/pa"
    pilot = expected(root, baseline)
    selected = offline(folder, pilot)
    rec = checked_receipts(folder)
    check(
        len(rec) == 10
        and set(rec)
        == {
            x.name for x in raw.rglob("*") if x.is_file() and not x.name.startswith(".")
        }
    )
    with (folder / "screening_index.csv").open(newline="") as f:
        index = {int(r["offset"]): r for r in csv.DictReader(f)}
    with (folder / "knee_linkage.csv").open(newline="") as f:
        links = list(csv.DictReader(f))
    compressed = original = 0
    hashes = set()
    hits = Counter()
    for i, (pid, code, m) in enumerate(selected, 1):
        filename = f"screening_{i:02d}.dcm"
        entry = rec[filename]
        file = raw / filename
        check(
            not file.is_symlink()
            and file.stat().st_size == m.file_size == entry["original"]
        )
        data = file.read_bytes()
        idx = index[m.header_offset]
        sha = hashlib.sha256(data).hexdigest()
        check(sha not in hashes and sha == entry["sha256"])
        hashes.add(sha)
        check(idx["member"] == entry["source"] == m.filename)
        check(int(idx["crc32"]) == zlib.crc32(data) == entry["crc"])
        check(m.compress_size == entry["compressed"])
        flags = header(data, pid, code)
        check(
            flags == entry["header"]
            and flags["id"]
            and flags["accession"]
            and flags["xr"]
        )
        hits.update({key: int(v) for key, v in flags.items()})
        compressed += m.compress_size
        original += m.file_size
    keys = {
        (r["id"], r["pa_date"].replace("-", ""), r["pa_barcode"][4:])
        for r in links
        if r["pa_barcode"].startswith("0166")
    }
    paths = [
        r
        for r in index.values()
        if r["member"].endswith("/001") and tuple(r["member"].split("/")[1:4]) in keys
    ]
    linked = len({tuple(r["member"].split("/")[1:4]) for r in paths})
    check(len(paths) == linked == len(keys) == len({r["id"] for r in links}))
    out = root / "outputs" / run
    check((out / "pilot_qc.md").is_file())
    with (out / "checks.csv").open(newline="") as f:
        qc = {r["check"]: int(r["count"]) for r in csv.DictReader(f)}
    check(qc["inputs"] == qc["unique_accessions"] == len(selected))
    # The transfer receipts have a literal historical "SCREENING VISIT" check.
    # The actual received films say "SCREENING" without "VISIT".
    hits["screening_study"] = qc["matched_study_description"]
    hits["exact_study_date"] = qc["review_study_date_matches"]
    hits["exact_acq_date"] = qc["review_acquisition_date_matches"]
    knees = sum(r["id"] in pilot for r in links)
    summary = (
        "# Pilot transfer verification\n\n"
        f"All {len(hashes)} distinct original DICOM files match the screening ZIP directory, CRC-32 values and local SHA-256 receipts. "
        f"Each has the expected participant ID, full accession and radiograph modality. These bilateral exams cover {knees} selected knee sides.\n\n"
        f"Image payload totaled {compressed:,} compressed bytes and {original:,} original bytes. No JPEG previews are in the pilot folder.\n\n"
        "| DICOM header check | Films |\n|---|---:|\n"
        + "".join(
            f"| {title} | {hits[k]} |\n"
            for k, title in [
                ("id", "Expected participant"),
                ("accession", "Full screening barcode"),
                ("xr", "Radiograph modality"),
                ("screening_study", "OAI screening knee study description"),
                ("exact_study_date", "Study date matches XRay00"),
                ("exact_acq_date", "Acquisition date present and matches XRay00"),
                ("series", "Bilateral PA fixed-flexion series description"),
                ("screening", "P01 time point"),
                ("view_pa", "PA view tag"),
            ]
        )
        + "\nThe initial receipt comparison looked for the longer phrase SCREENING VISIT. The observed study description uses SCREENING. The corrected QC check accepts either exact screening description, leaving all raw files and original receipts unchanged. "
        "See the linked [QC checks](pilot_qc.md) and review original images before assigning native status or image eligibility.\n\n"
        "## Storage planning only\n\n"
        f"The local directory lists one matching original for each of {linked:,} candidate participants ({len(links):,} knees). "
        f"These members total {sum(int(x['compressed']) for x in paths):,} compressed bytes and {sum(int(x['bytes']) for x in paths):,} original bytes, including the pilot. "
        "Directory coverage does not establish eligibility. No additional acquisition was requested.\n"
    )
    report = out / "transfer.md"
    if report.exists():
        check(report.read_text() == summary)
    else:
        with report.open("x") as f:
            f.write(summary)
    print(
        "Verified", len(hashes), "unique pilot exams covering", knees, "selected sides"
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--baseline", default="baseline04")
    p.add_argument("--run", default="pilot01")
    args = p.parse_args()
    verify(args.root, args.baseline, args.run)
