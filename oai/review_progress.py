"""Read the saved local reviews, verify their linkage, and publish aggregate QC only."""

import argparse
import hashlib
import json
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from .cohort_archive import BASE, RUN, atomic, read, require
from .next_review import AP_FORM, FORM
from .visual_audit import encoded, select

PROJECTIONS = {"PA", "AP", "indeterminate"}
QUALITY_ONLY = "visual_quality_approved_projection_unknown"
CLEAR = {
    "projection": "PA",
    "bilateral": "yes",
    "side_markers": "clear",
    "hardware": "none",
    "pa_ok": "1",
    "native": "1",
}


def unique(rows, *fields):
    keyed = {tuple(r[k] for k in fields): r for r in rows}
    require(len(keyed) == len(rows), "Duplicate review or linkage key.")
    return keyed


def screening_status(pair):
    """Describe the reviewer's responses without adjudicating eligibility."""
    require(
        len(pair) == 2 and {r["side"] for r in pair} == {"R", "L"},
        "Expected both sides.",
    )
    for k in ("projection", "bilateral", "reviewer"):
        if len({r[k].strip() for r in pair if r[k].strip()}) > 1:
            return "conflict"
    for r in pair:
        if (r["native"] == "1" and r["hardware"] == "arthroplasty") or (
            r["pa_ok"] == "1"
            and (
                r["projection"] in {"AP", "indeterminate"}
                or r["hardware"] == "obscuring"
                or r["side_markers"] == "conflicting"
            )
        ):
            return "conflict"
    for r in pair:
        if not r["reviewer"].strip() or not all(
            r[k] for k in ("projection", "bilateral", "side_markers", "hardware")
        ):
            return "incomplete"
        for key, note in (
            ("pa_ok", "[PA usability unresolved]"),
            ("native", "[Native status unresolved]"),
        ):
            if not r[key] and note not in r["notes"].splitlines():
                return "incomplete"
    if all(r[k] == v for r in pair for k, v in CLEAR.items()):
        return "all_clear"
    return "other_or_uncertain"


def check_forms(screen, ap, expected40, expected_ap):
    """Validate stored entries as written. Interpret the AP batch separately."""
    sides = unique(screen, "review_code", "side")
    films = unique(ap, "review_code")
    require(
        set(sides) == {(c, s) for c in expected40 for s in "RL"},
        "Incomplete screening key set.",
    )
    require(set(films) == {(c,) for c in expected_ap}, "Incomplete projection key set.")
    for rows, form in ((screen, FORM), (ap, AP_FORM)):
        for r in rows:
            require(
                tuple(r) == form and None not in r.values(), "Review schema mismatch."
            )
            require(r["projection"] in PROJECTIONS | {""}, "Unexpected projection.")
    for r in screen:
        require(
            r["bilateral"] in {"", "yes", "no", "uncertain"}
            and r["side_markers"]
            in {"", "clear", "missing", "conflicting", "uncertain"}
            and r["hardware"]
            in {"", "none", "nonobscuring", "obscuring", "arthroplasty", "uncertain"}
            and all(r[k] in {"", "1", "0"} for k in ("pa_ok", "native")),
            "Unexpected screening response.",
        )
    status = {c: screening_status([sides[c, s] for s in "RL"]) for c in expected40}
    projections = {
        c: r["projection"] if r["reviewer"].strip() and r["projection"] else "pending"
        for (c,), r in films.items()
    }
    return status, projections


def snapshot_id(forms):
    return hashlib.sha256(
        b"".join(hashlib.sha256(b).digest() for b in forms.values())
    ).hexdigest()


def clarified_status(private, views, form, manifest):
    """Apply the study lead's clarification only to the exact saved AP batch."""
    path = private / "ap60/clarification.json"
    message = "Check the private AP clarification, frozen manifest and saved forms."
    require(path.is_file() and not path.is_symlink(), message)
    data = json.loads(path.read_bytes())
    require(
        data.get("schema") == "ap60-clarification-v1"
        and data.get("source") == "study_lead_clarification"
        and data.get("scope") == "all_films_in_bound_manifest"
        and data.get("recorded_at_utc")
        and data.get("recorded_by")
        and data.get("clarification")
        and data.get("films") == len(views) == 60
        and data.get("original_choice") == "AP"
        and set(views.values()) == {"AP"}
        and data.get("meaning") == "visual_quality_approved"
        and data.get("projection") == "unknown"
        and data.get("manifest_sha256") == hashlib.sha256(manifest).hexdigest()
        and data.get("review_sha256") == hashlib.sha256(form).hexdigest(),
        message,
    )
    # Resolve the original checkpoint independently of any subsequent review40 edits.
    key = data.get("snapshot", "")
    require(
        isinstance(key, str) and len(key) == 64 and set(key) <= set("0123456789abcdef"),
        message,
    )
    folder = private / RUN / "review_snapshots" / key
    require(not folder.is_symlink(), message)
    saved = {}
    for batch in ("review40", "ap60"):
        source = folder / (batch + ".csv")
        require(source.is_file() and not source.is_symlink(), message)
        saved[batch] = source.read_bytes()
    require(snapshot_id(saved) == key and saved["ap60"] == form, message)
    return dict.fromkeys(views, QUALITY_ONLY)


def run(root):
    p = root / "private"
    folder = p / RUN
    out = root / "outputs" / RUN
    plan_rows = read(folder / "plan.csv")
    plan = unique(plan_rows, "filename")
    headers = unique(read(folder / "header_qc.csv"), "filename")
    require(
        set(headers) == set(plan) and len(plan) == 1752, "Expected full header scan."
    )
    links = unique(read(p / BASE / "knee_linkage.csv"), "id", "side")
    keys = {(r["id"], side) for r in plan_rows for side in r["sides"]}
    require(set(links) == keys and len(keys) == sum(len(r["sides"]) for r in plan_rows))
    for r in plan_rows:
        for side in r["sides"]:
            link = links[r["id"], side]
            require(
                link["visit"] == "V00"
                and all(link[k] == r[k] for k in ("pa_date", "pa_barcode"))
            )
    ap_manifest = p / "ap60/manifest.csv"
    original_manifest = ap_manifest.read_bytes()
    manifests = {
        name: read(p / name / "manifest.csv")
        for name in ("pilot02", "review40", "ap60")
    }
    sources = {}
    for name, records in manifests.items():
        sub = "pa/" if name == "pilot02" else "pa_cohort/"
        sources[name] = {sub + r["source"]: r["review_code"] for r in records}
        require(len(records) == len(sources[name]))
    frozen = select(plan_rows, sources["pilot02"], sources["review40"])
    require(
        frozen
        == [
            (r["review_code"], r["filename"], r["allocation"])
            for r in read(folder / "audit_allocation.csv")
        ]
    )
    codes = {file: c for c, file, _ in frozen}
    require(
        {f for (f,), h in headers.items() if h["view"] == "AP"} == set(sources["ap60"])
    )
    queue = unique(read(folder / "audit_queue.csv"), "review_code")
    require(all(codes[r["filename"]] == r["review_code"] for r in queue.values()))
    counts = {}
    for name, expected in (("pilot02", 10), ("review40", 40), ("ap60", 60)):
        require(len(sources[name]) == expected)
        manifest = unique(manifests[name], "review_code")
        counts[name] = {}
        for file, c in sources[name].items():
            h, item, m = headers[file,], plan[file,], manifest[c,]
            require(codes[file] == c and queue[c,]["filename"] == file)
            require(all(m[k] == item[k] for k in ("id", "pa_barcode")))
            require(
                all(
                    h[k] == m[k]
                    for k in (
                        "id",
                        "pa_barcode",
                        "accession",
                        "patient_id",
                        "study_uid",
                        "series_uid",
                        "image_uid",
                        "decoded",
                    )
                )
            )
            require(
                all(
                    h[k] == "1"
                    for k in (
                        "study_date_match",
                        "timepoint_p01",
                        "exact_match",
                        "series_match",
                        "decoded",
                    )
                )
            )
            counts[name][c] = len(item["sides"])
    pilot = unique(
        read(p / "pilot02/clinical_review.csv"),
        "review_code",
        "id",
        "pa_barcode",
        "side",
    )
    require(
        set(pilot)
        == {
            (c, plan[file,]["id"], plan[file,]["pa_barcode"], s)
            for file, c in sources["pilot02"].items()
            for s in plan[file,]["sides"]
        }
    )
    require(
        all(
            r["visit"] == "V00"
            and all(
                r[k]
                for k in (
                    "reported_film_quality",
                    "reported_orientation",
                    "reported_hardware",
                    "reported_replacement",
                )
            )
            for r in pilot.values()
        )
    )
    files = [p / b / "review.csv" for b in ("review40", "ap60")]
    saved = [f.read_bytes() for f in files]
    screen, ap = (read(f) for f in files)
    states, views = check_forms(screen, ap, counts["review40"], counts["ap60"])
    quality = clarified_status(p, views, saved[1], original_manifest)
    require(
        saved == [f.read_bytes() for f in files]
        and original_manifest == ap_manifest.read_bytes(),
        "A review changed during the check. Rerun.",
    )
    n = Counter(states.values())
    rows = []
    for group, statuses, levels in (
        (
            "review40",
            states,
            ["all_clear", "other_or_uncertain", "conflict", "incomplete"],
        ),
        ("ap60", quality, [QUALITY_ONLY]),
    ):
        for level in levels:
            subset = [c for c in statuses if statuses[c] == level]
            rows.append(
                {
                    "set": group,
                    "status": level,
                    "films": len(subset),
                    "study_knees": sum(counts[group][c] for c in subset),
                }
            )
    completed = n["all_clear"] + n["other_or_uncertain"]
    linked = sum(counts["review40"].values())
    flags = Counter(
        flag for c in states for flag in queue[c,]["flags"].split("|") if flag
    )
    random_ap = sum(queue[c,]["allocation"] == "random" for c in quality)
    flagged = [c for c in states if queue[c,]["flags"]]
    flag_knees = sum(counts["review40"][c] for c in flagged)
    summary = f"""# Screening radiograph review

Snapshot from saved forms and the study lead’s clarification at {datetime.now(UTC):%Y-%m-%d %H:%M UTC}. This report leaves forms, technical flags and analysis eligibility unchanged.

| Set | Films | Study knees | Review status |
|---|---:|---:|---|
| [Pilot](../pilot02/clinical_review.md) | 10 | {len(pilot)} | Study lead assessment recorded separately |
| Subsequent screening | 40 | {linked} | {completed} complete, {n["incomplete"]} incomplete, {n["conflict"]} conflicting |
| AP-tagged films | {len(quality)} | {sum(counts["ap60"].values())} | Visual quality approved for all {len(quality)}. Actual projection unknown for all {len(quality)}. |

## First 50 films

The first 50 represent {linked + len(pilot)} preselected study knees. The screening form displays both sides for blinding. Its 80 rows include {80 - linked} sides outside the acquisition list. The frozen review codes, manifest identities, visits, dates, accessions and side links matched. The pilot assessment has separate provenance.

The reviewer confirmed bilateral PA, clear markers, no hardware and usable native knees on both sides for **{n["all_clear"]} of 40 films**. Other or uncertain findings were recorded on {n["other_or_uncertain"]} films. See [aggregate statuses and study knee counts](review_progress.csv). An answered form can include uncertainty.

The [technical audit](header_qc.md) retains source flags on {len(flagged)} of these 40 films ({flag_knees} study knees). All 40 study dates match the expected screening dates. Flags can overlap and do not automatically exclude a film.

| Source flag | Films |
|---|---:|
| Missing view tag | {flags["tag_pa_missing"]} |
| Missing acquisition date | {flags["acquisition_date_missing"]} |
| Empty rescale tags | {flags["empty_rescale_tags"]} |
| [Object class discrepancy](uid_audit.md) | {flags["file_class_differs"]} |

## AP-tagged films

For this verified batch only, the AP selection recorded visual approval. The original choices and private checkpoints are preserved. The clarification applies only to the matching form and manifest. No projection was adjudicated. No side, hardware, native status or PA usability decision follows from this approval.

All 60 films remain in planning. The AP view tag conflicts with the PA series description. See the [tag-based sensitivity analysis](projection_check.md). The [audit queue](visual_audit.md) counts the {random_ap} films also in the random sample once each. Their side-specific checks remain open.

The [acquisition counts](acquisition.md) remain provisional. Complete the random and flagged image checks and resolve exceptions before the final audit.
"""
    atomic(out / "review_progress.csv", encoded(rows), True)
    atomic(out / "review_progress.md", summary.encode(), True)
    print(
        "Screening films complete",
        completed,
        "of 40. AP-tagged films with visual approval and unknown projection",
        len(quality),
    )
    return set(quality)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    run(cli.parse_args().root)
