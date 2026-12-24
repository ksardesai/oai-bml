"""Offline archive reconciliation and provisional study counts. Never assign clinical eligibility."""

import argparse
import csv
import hashlib
import io
import json
import os
import zlib
from pathlib import Path

import pandas as pd

from oai.cohort_archive import BASE, RUN, atomic, make_plan, read, require
from oai.report import stratify


def check_bytes(path, row, sha):
    require(not path.is_symlink() and path.is_file(), "Unsafe or missing file.")
    digest = hashlib.sha256()
    crc = 0
    length = 0
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024**2), b""):
            digest.update(block)
            crc = zlib.crc32(block, crc)
            length += len(block)
    require(
        length == row["bytes"] and crc == row["crc32"] and digest.hexdigest() == sha,
        "Stored bytes failed verification.",
    )


def write_csv(path, rows):
    stream = io.StringIO(newline="")
    out = csv.DictWriter(stream, fieldnames=list(rows[0]))
    out.writeheader()
    out.writerows(rows)
    atomic(path, stream.getvalue().encode(), True)


def reconcile(root, plan, full):
    """Return one record per planned study. In-progress files remain pending."""
    private = root / "private" / RUN
    audits = read(private / "header_qc.csv")
    require(len(audits) == len(plan))
    checks = {r["filename"]: r for r in audits}
    require(len(checks) == len(plan))
    pilot = {}
    with (root / "private" / BASE / "pilot_receipts.jsonl").open() as f:
        for line in f:
            saved = json.loads(line)
            require(pilot.setdefault("pa/" + saved["file"], saved) == saved)
    hashes = set()
    rows = []
    for target in plan:
        name = target["filename"]
        file = root / "data/raw" / name
        audit = checks[name]
        require(
            all(
                audit[k] == str(target[k])
                for k in ("id", "pa_barcode", "pa_date", "pilot")
            )
        )
        record = {
            k: target[k]
            for k in ("filename", "id", "pa_barcode", "pa_date", "sides", "pilot")
        }
        record.update(
            state="pending",
            sha256="",
            compressed=target["compressed"],
            original=target["bytes"],
            header_match=0,
            decoded=0,
            dynamic_range=0,
            flags=audit["flags"],
        )
        rows.append(record)
        if target["pilot"]:
            receipt = pilot[name]
            require(
                receipt["source"] == target["member"]
                and receipt["crc"] == target["crc32"]
            )
            require(
                receipt["original"] == target["bytes"]
                and receipt["compressed"] == target["compressed"]
            )
            require(all(receipt["header"][k] for k in ["id", "accession", "xr"]))
        else:
            saved = private / "receipts" / (file.name + ".json")
            if not saved.is_file():
                if full and (file.exists() or (private / "holds" / file.name).exists()):
                    raise ValueError(
                        "An interrupted transfer has a file without a receipt. Reconcile before auditing."
                    )
                continue
            receipt = json.loads(saved.read_bytes())
            require(
                receipt["filename"] == name and receipt["offset"] == target["offset"]
            )
            require(
                receipt["size"] == target["bytes"]
                and receipt["crc32"] == target["crc32"]
            )
            if not receipt["verified_identity"]:
                record["state"] = "held"
                require(not file.exists())
                file = private / "holds" / file.name
        require(not file.is_symlink() and file.stat().st_size == target["bytes"])
        sha = receipt["sha256"]
        require(
            len(sha) == 64 and sha not in hashes,
            "Duplicate content or invalid receipt.",
        )
        hashes.add(sha)
        if full:
            check_bytes(file, target, sha)
        record["sha256"] = sha
        if record["state"] == "held":
            continue
        record["state"] = "received"
        record["header_match"] = int(
            audit["state"] == "read" and audit["exact_match"] == "1"
        )
        record["decoded"] = int(audit["decoded"] == "1")
        record["dynamic_range"] = int(audit["dynamic_range"] == "1")
    return rows


def strata(source, plan):
    """Count only preselected knee sides. Other knees on the film stay excluded."""
    paired = pd.read_csv(source, dtype={"id": str, "pa_barcode": str, "project": str})
    require(paired["id"].notna().all() and paired["side"].isin(["R", "L"]).all())
    require(
        not paired.duplicated(["id", "side"]).any() and paired.visit.eq("V00").all()
    )
    require(paired.hold_acquisition.dtype == bool and paired.positive.dtype == bool)
    kept = paired[~paired.hold_acquisition]
    held = paired[paired.hold_acquisition]
    keys = {
        (r["id"], r["pa_barcode"], r["pa_date"], s) for r in plan for s in r["sides"]
    }
    require(len(keys) == len(kept) == sum(len(r["sides"]) for r in plan))
    require(
        keys
        == set(
            kept[["id", "pa_barcode", "pa_date", "side"]].itertuples(
                index=False, name=None
            )
        )
    )
    summary = stratify({"paired": paired, "acquisition": kept, "held_back": held})
    return summary


def run(root, full=False):
    private, out = root / "private" / RUN, root / "outputs" / RUN
    plan = make_plan(root)
    saved = read(private / "plan.csv")
    require(
        saved == [{k: str(v) for k, v in row.items()} for row in plan],
        "Plan differs from current baseline.",
    )
    rows = reconcile(root, plan, full)
    counts = strata(root / "private" / BASE / "paired.csv", plan)
    write_csv(private / "verified_files.csv", rows)
    atomic(out / "cohort_counts.csv", counts.to_csv(index=False).encode(), True)

    def subset(label):
        return counts[counts.cohort.eq(label)]

    sizes = {
        label: subset(label).iloc[0] for label in ("paired", "acquisition", "held_back")
    }
    p = sizes["paired"]
    a = sizes["acquisition"]
    h = sizes["held_back"]
    received = [r for r in rows if r["state"] == "received"]
    new = [r for r in received if not r["pilot"]]
    holds = sum(r["state"] == "held" for r in rows)
    pending = sum(r["state"] == "pending" for r in rows)
    done = len(received)
    n = sum(len(r["sides"]) for r in received)
    matched = sum(r["header_match"] for r in received)
    decoded = sum(r["decoded"] for r in received)
    dynamic = sum(r["dynamic_range"] for r in received)
    label = (
        "Rechecked stored CRC-32 and SHA-256 against archive entries and local receipts."
        if full
        else "File sizes and transfer receipts checked. A separate full readback is pending."
    )
    text = [
        "# Screening X-ray acquisition",
        "",
        f"**{done:,} of {len(plan):,} planned films retrieved**, including {len(new):,} additional films and the ten pilot exams. {pending:,} pending and {holds:,} held for an identity check. The retrieved films cover {n:,} planned knees.",
        "",
        f"Original DICOMs occupy {sum(r['original'] for r in received):,} bytes. New image payload was {sum(r['compressed'] for r in new):,} compressed bytes, excluding headers, directory and retries. {label}",
        "",
        f"The latest [technical QC scan](header_qc.md) matched participant and full accession on {matched:,} images. {decoded:,} decoded and {dynamic:,} had nonconstant pixels. The scan may trail a running transfer. See the [pilot assessment](../pilot02/clinical_review.md) and [saved review progress](review_progress.md) for visual QC. Clinical eligibility remains provisional.",
        "",
        "## MRI-defined BML among planned knee sides",
        "",
        f"The pre-image comparison includes {p.knees:,} knees with {p.positives:,} positives ({p.prevalence:.1%}). The acquisition list retains {a.knees:,} knees from {a.people:,} people. The {h.knees:,} knees held back before download include {h.positives:,} positives ({h.prevalence:.1%}). The pilot is part of the acquisition list.",
        "",
        "The endpoint requires ten valid tibiofemoral MOAKS size grades with at least one grade ≥2, including cysts. These rates describe the frozen acquisition list, independent of download order. A second knee on a bilateral film contributes only when separately selected. Counts are subject to image review and selection effects.",
        "",
        "| KL | People | Knees | Positive knees | Positive people | Prevalence |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in subset("acquisition").itertuples(index=False):
        if not r.knees or (r.stratum not in ("overall", "kl") and r.group != "KL 0-2"):
            continue
        text.append(
            f"| {r.group} | {r.people:,} | {r.knees:,} | {r.positives:,} | {r.positive_people:,} | {r.prevalence:.1%} |"
        )
    text.extend(
        [
            "",
            "[All counts by KL, site and MRI project](cohort_counts.csv) include both held and retained rows. A person can contribute to different strata. Confirm side markers, projection, framing, image quality, hardware and native status before the final audit. No model training or automatic clinical sign-off.\n",
        ]
    )
    atomic(out / "acquisition.md", "\n".join(text).encode(), True)
    print(
        {
            "received": done,
            "matched": matched,
            "decoded": decoded,
            "nonconstant": dynamic,
            "planned_knees_present": n,
            "held": holds,
            "pending": pending,
        }
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--readback", action="store_true")
    args = parser.parse_args()
    run(args.root, args.readback)
