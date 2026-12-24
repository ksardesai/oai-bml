"""Reapply the reviewed pilot localizer to all planned screening films, offline."""

import argparse
import hashlib
import logging
import os
import tempfile
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from .cohort_image_qc import PLAN, load_plan
from .crop_pilot import SIZE, process
from .pilot_qc import csv_rows, save_csv


def check(ok, message="Invalid study linkage"):
    if not ok:
        raise ValueError(message)


def by_file(path, expected):
    rows = csv_rows(path)
    keyed = {r["filename"]: r for r in rows}
    check(len(rows) == len(keyed) == expected)
    return keyed


def select(root, people=1752, knees=2016, exceptions=2):
    cohort = root / "private/cohort01"
    plan_path = cohort / "plan.csv"
    planned = load_plan(plan_path)
    details = by_file(plan_path, people)
    headers = by_file(cohort / "header_qc.csv", people)
    verified = by_file(cohort / "verified_files.csv", people)
    check(set(details) == set(headers) == set(verified))
    links = defaultdict(list)
    for row in csv_rows(root / "private/baseline04/knee_linkage.csv"):
        check(row["side"] in ("L", "R") and row["visit"] == "V00")
        links[row["id"]].append(row)
    check(len(links) == people and sum(map(len, links.values())) == knees)
    jobs = []
    for index, record in enumerate(planned, 1):
        name, pid = record["filename"], record["id"]
        p, h, v = details[name], headers[name], verified[name]
        check(all(p[k] == h[k] == v[k] == record[k] for k in PLAN))
        sides = "".join(sorted(r["side"] for r in links[pid]))
        check(sides in ("L", "R", "LR") and p["sides"] == sides == v["sides"])
        check(all(r[k] == p[k] for r in links[pid] for k in ("pa_barcode", "pa_date")))
        day = p["pa_date"].replace("-", "")
        check(
            len(day) == 8
            and h["study_date"] == day
            and h["timepoint_p01"] == "1"
            and h["patient_id"] == pid
            and h["accession"] == p["pa_barcode"]
            and h["state"] == "read"
            and v["state"] == "received"
            and v["decoded"]
            == h["decoded"]
            == v["dynamic_range"]
            == h["dynamic_range"]
            == "1"
            and h["flags"] == v["flags"]
            and h["pixel_spacing_available"] == "1"
            and len(v["sha256"]) == 64
        )
        mismatch = "acquisition_date_mismatch" in h["flags"].split("|")
        check(mismatch == bool(h["acquisition_date"] and h["acquisition_date"] != day))
        entry = dict(h, review_code=f"C{index:04d}", source_sha256=v["sha256"])
        jobs.append(
            (
                root / "data/raw" / name,
                entry,
                sides,
                day,
                h["acquisition_date"] if mismatch else None,
            )
        )
    check(sum(j[4] is not None for j in jobs) == exceptions)
    for k in ["image_uid", "study_uid", "series_uid", "source_sha256"]:
        check(len({j[1][k] for j in jobs if j[1][k]}) == people)
    return jobs


def generate(job, dest):
    path, r, sides, day, mismatch = job
    check(path.is_file() and not path.is_symlink() and not path.parent.is_symlink())
    with path.open("rb") as source:
        check(
            hashlib.file_digest(source, "sha256").hexdigest() == r["source_sha256"],
            "Unexpected source hash",
        )
    found = process(path, r, sides, day, dest, flagged_acquisition=mismatch)
    check("".join(sorted(f["side"] for f in found)) == sides)
    for row in found:
        file = dest.parent / row["path"]
        with Image.open(file) as image:
            check(
                image.size == (SIZE, SIZE)
                and image.mode == "L"
                and image.getextrema()[1] > 0
            )
        row.update(
            image_uid=r["image_uid"],
            source_flags=r["flags"],
            sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        )
    return found


def verify_pilot(pilot, stage, records, n=63):
    originals = csv_rows(pilot / "crop_index.csv")
    by_key = {(r["id"], r["side"]): r for r in records}
    check(len(by_key) == len(records) and len(originals) == n)
    check(len({(r["id"], r["side"]) for r in originals}) == n)
    for previous in originals:
        current = by_key[previous["id"], previous["side"]]
        check(
            all(
                previous[k] == str(current[k])
                for k in previous
                if k not in {"review_code", "path"}
            ),
            "Pilot geometry or warning mismatch",
        )
        ref = pilot / previous["path"]
        check(
            ref.parent == pilot / "crops"
            and not ref.is_symlink()
            and not ref.parent.is_symlink()
        )
        with Image.open(ref) as a, Image.open(stage / current["path"]) as b:
            check(
                a.mode == b.mode and a.size == b.size and a.tobytes() == b.tobytes(),
                "Pilot pixels differ",
            )
    return sum(bool(r["flags"]) for r in originals)


def report(records, prior):
    counts = Counter(f for row in records for f in row["flags"].split("|") if f)
    flagged = [r for r in records if r["flags"]]
    dates = [
        r
        for r in records
        if "acquisition_date_mismatch" in r["source_flags"].split("|")
    ]
    return f"""# Exploratory cohort knee localization

The unchanged pilot localizer produced {len(records):,} grayscale crops from {len({r["id"] for r in records}):,} screening films. Each source matched its transfer digest, participant, accession, study date, series and image identifiers. The first 63 crops matched the pilot pixel for pixel, including {prior} with warnings. No outcome or grade entered localization. No cases were removed.

A nominal 140 mm square based on PixelSpacing was resampled to 512 × 512 with central contrast scaling and a 69 mm radial mask. Patient right is on the original display left. Left knee crops were reflected so the medial aspect appears on the right.

The localizer flagged {len(flagged):,} knees from {len({r["id"] for r in flagged}):,} films. Warnings can overlap and require review. Source header flags stay separate. Study date matched in every case. The provisional series retains {len(dates)} knees on {len({r["id"] for r in dates})} films with previously documented conflicting acquisition dates. Review these exceptions and assess sensitivity to exclusion. No eligibility or native status was inferred.

| Crop warning | Knees |
|---|---:|
""" + "".join(f"| {k} | {v} |\n" for k, v in sorted(counts.items()))


def run(root, workers=4):
    private, outputs = root / "private/dev02", root / "outputs/dev02"
    for folder in (private, outputs):
        check(not folder.parent.is_symlink() and not folder.is_symlink())
        folder.mkdir(mode=0o700, exist_ok=True)
    targets = [private / "crops", outputs / "crops.md", private / "crop_index.csv"]
    check(
        all(not p.exists() and not p.is_symlink() for p in targets),
        "Preserve existing cohort crops",
    )
    jobs = select(root)
    print("Verified inputs for", len(jobs), "films", flush=True)
    records = []
    with tempfile.TemporaryDirectory(dir=private) as tmp, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stage = Path(tmp)
        dest = stage / "crops"
        dest.mkdir(mode=0o700)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, batch in enumerate(pool.map(lambda j: generate(j, dest), jobs), 1):
                records.extend(batch)
                if i % 250 == 0:
                    print("Processed", i, "films", flush=True)
        check(len(records) == len({r["path"] for r in records}) == 2016)
        check(len({r["sha256"] for r in records}) == len(records), "Duplicate crop")
        prior = verify_pilot(root / "private/dev01", stage, records)
        save_csv(stage / "crop_index.csv", list(records[0]), records)
        (stage / "crops.md").write_text(report(records, prior))
        (stage / "crops.md").chmod(0o600)
        for target in targets:
            (stage / target.name).rename(target)
    print("Processed", len(records), "knees. Pilot comparison passed.")


if __name__ == "__main__":
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    options = cli.parse_args()
    try:
        run(options.root, options.workers)
    except Exception as error:  # noqa: BLE001 - do not disclose source records or paths
        raise SystemExit(
            f"Crop generation stopped ({type(error).__name__}). Inspect privately."
        ) from None
