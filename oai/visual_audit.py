"""Prepare a private audit queue by exam without reviewing or classifying pixels."""

import argparse
import csv
import io
import os
import random
from collections import Counter
from pathlib import Path

from oai.cohort_archive import atomic, read, require

SEED = 20261221


def select(rows, pilot, first):
    files = [r["filename"] for r in rows]
    require(len(set(files)) == len(files))
    require(set(pilot) == {r["filename"] for r in rows if r["pilot"] == "1"})
    new = [r for r in files if r not in pilot]
    require(len(first) == 40 and list(first) == new[:40])
    later = new[40:]
    # Sample the whole remainder before inspecting any flags. Round up to
    # meet or exceed 10% and deduplicate the audit union at film level.
    rng = random.Random(SEED)
    sample = set(rng.sample(later, (len(later) + 9) // 10))
    rng.shuffle(later)
    codes = {
        **pilot,
        **first,
        **{file: f"QA{i:04d}" for i, file in enumerate(later, 1)},
    }
    require(len(set(codes.values())) == len(files))
    return [
        (
            codes[file],
            file,
            "pilot"
            if file in pilot
            else "first40"
            if file in first
            else "random"
            if file in sample
            else "other",
        )
        for file in files
    ]


def encoded(rows):
    stream = io.StringIO(newline="")
    out = csv.DictWriter(stream, fieldnames=list(rows[0]))
    out.writeheader()
    out.writerows(rows)
    return stream.getvalue().encode()


def run(root):
    private = root / "private"
    folder = private / "cohort01"
    out = root / "outputs/cohort01"
    plan = read(folder / "plan.csv")
    pilots = {
        "pa/" + r["source"]: r["review_code"]
        for r in read(private / "pilot02/manifest.csv")
    }
    next40 = {
        "pa_cohort/" + r["source"]: r["review_code"]
        for r in read(private / "review40/manifest.csv")
    }
    require(len(pilots) == 10 and len(next40) == 40 and len(plan) == 1752)
    assignments = select(plan, pilots, next40)
    sample = [
        {"review_code": code, "filename": path, "allocation": allocation}
        for code, path, allocation in assignments
    ]
    path = folder / "audit_allocation.csv"
    frozen = encoded(sample)
    if path.exists():
        require(
            path.read_bytes() == frozen, "Different frozen allocation. Stop for review."
        )
    else:
        atomic(path, frozen)
    headers = read(folder / "header_qc.csv")
    states = {r["filename"]: r for r in headers}
    require(
        len(states) == len(headers) == len(plan)
        and set(states) == {x["filename"] for x in plan}
    )
    queue = []
    extra = folder / "uid_review.csv"
    if extra.is_file():
        for item in read(extra):
            file = item["filename"]
            require(file in states)
            reasons = set(
                filter(None, (states[file]["flags"] + "|" + item["flags"]).split("|"))
            )
            states[file]["flags"] = "|".join(sorted(reasons))
    for code, file, allocation in assignments:
        h = states[file]
        if allocation == "other" and not h["flags"]:
            continue
        queue.append(
            {
                "review_code": code,
                "filename": file,
                "allocation": allocation,
                "state": h["state"],
                "flags": h["flags"],
            }
        )
    queue.sort(key=lambda r: r["review_code"])
    atomic(folder / "audit_queue.csv", encoded(queue), True)
    reasons = Counter(r["allocation"] for r in queue)
    flags = sum(bool(r["flags"]) for r in queue)
    overlap = sum(bool(r["flags"]) and r["allocation"] != "other" for r in queue)
    require(len(queue) == 50 + reasons["random"] + flags - overlap)
    done = sum(h["state"] == "read" for h in headers)
    complete = done == len(plan) and all(r["decoded"] != "" for r in headers)
    status = "Final technical scan" if complete else "Interim technical scan"
    text = (
        "# Visual audit selection\n\n"
        f"{status} covers {done:,} of {len(plan):,} headers. Selected {len(queue):,} distinct films for review so far. A flag or selection is not an exclusion.\n\n"
        "| Reason | Films |\n|---|---:|\n"
        "| Pilot reviewed by study lead | 10 |\n"
        "| Next 40 in the frozen plan | 40 |\n"
        f"| Random sample of remaining 1,702 films | {reasons['random']} |\n"
        f"| Additional flagged films outside these groups | {reasons['other']} |\n"
        f"| **Total unique films** | **{len(queue):,}** |\n\n"
        f"Seed {SEED}. The random sample was drawn without replacement and rounded up to 10% before adding flagged films. "
        f"Of {flags:,} flagged films, {overlap:,} already belong to the pilot, first 40 or random sample. "
        "The review queue includes metadata omissions and conflicts. Resolve these separately from image readability. A prior pilot review covers only the dimensions assessed by the study lead.\n\n"
        "The private allocation and queue are stored separately from reviewer decisions. Clinical grades, BML labels and selected sides are withheld from the queue. Review sides using the patient's anatomical orientation. No new clinical decisions are assigned by this report.\n"
    )
    atomic(out / "visual_audit.md", text.encode(), True)
    print(
        "Selected films",
        len(queue),
        "including random",
        reasons["random"],
        "additional flags",
        reasons["other"],
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    run(p.parse_args().root)
