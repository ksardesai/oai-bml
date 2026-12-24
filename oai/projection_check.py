"""Reconcile quality-only approval and measure sensitivity to DICOM AP tags."""

import argparse
import hashlib
import io
import os
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from audit.audit import sizes
from oai.cohort_archive import BASE, RUN, atomic, read, require
from oai.report import stratify
from oai.review_progress import run as reconcile
from oai.review_progress import snapshot_id
from oai.validate_cases import BINARY, SOURCES, date


def archive_forms(private, forms):
    """Keep a byte-identical, owner-only checkpoint apart from editable CSVs."""
    fingerprint = snapshot_id(forms)
    dest = private / RUN / "review_snapshots" / fingerprint
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    for name, payload in forms.items():
        path = dest / (name + ".csv")
        if not path.exists():
            atomic(path, payload)
        require(
            not path.is_symlink() and path.read_bytes() == payload,
            "Review snapshot verification failed.",
        )


def source_exams(root, targets):
    archive, name, version = SOURCES["pa"]
    provenance = [
        r for r in read(root / "outputs" / BASE / "inputs.csv") if r["role"] == "pa"
    ]
    with ZipFile(root / "data/raw" / archive) as z:
        members = [i for i in z.infolist() if Path(i.filename).name == name]
        require(len(members) == 1)
        data = z.read(members[0])
    require(
        len(provenance) == 1
        and provenance[0]["sha256"] == hashlib.sha256(data).hexdigest()
    )
    frame = pd.read_csv(
        io.BytesIO(data), dtype=str, sep="|", encoding="cp1252", keep_default_na=False
    )
    frame.columns = frame.columns.str.upper()
    require(frame.VERSION.str.strip().eq(version).all())
    found = set()
    acceptance = Counter()
    for r in frame.itertuples(index=False):
        key = (r.ID.strip(), r.V00XRBARCD.strip())
        if key not in targets:
            continue
        require(key not in found and key[1])
        require(str(date(r.V00XRDATE.strip())) == targets[key])
        require(
            r.V00EXAMTP.strip() == "Bilateral PA Fixed Flexion Knee"
            and r.V00XRSIDE.strip() == "3: Bilateral"
            and BINARY[r.V00XRCOMP.strip()] == 1
        )
        found.add(key)
        acceptance[r.V00ACCEPT.split(":")[0].strip("' ")] += 1
    require(found == set(targets), "Missing source examinations.")
    return acceptance


def scenarios(frame, plan, flagged):
    """Use the frozen acquisition sides, without deriving any final eligibility flags."""
    require(not frame.duplicated(["id", "side"]).any() and frame.visit.eq("V00").all())
    require(frame.hold_acquisition.dtype == bool and frame.positive.dtype == bool)
    kept = frame[~frame.hold_acquisition]
    expected = {
        (r["id"], r["pa_barcode"], r["pa_date"], side)
        for r in plan
        for side in r["sides"]
    }
    keys = list(
        kept[["id", "pa_barcode", "pa_date", "side"]].itertuples(index=False, name=None)
    )
    require(len(expected) == len(keys) and set(keys) == expected)
    require(
        kept[sizes].isin(range(4)).all().all()
        and kept[sizes].ge(2).any(axis=1).eq(kept.positive).all()
    )
    exams = [(i, b) for i, b, _, _ in keys]
    require(flagged <= set(exams) and len(flagged) == len({i for i, _ in flagged}))
    mask = pd.Series([exam in flagged for exam in exams], index=kept.index, dtype=bool)
    require(set(kept[mask].id).isdisjoint(kept[~mask].id))
    return {
        "planned": kept,
        "ap_tagged": kept[mask],
        "sensitivity_without_ap_tags": kept[~mask],
    }


def run(root):
    p, out = root / "private", root / "outputs" / RUN
    forms = {b: (p / b / "review.csv").read_bytes() for b in ("review40", "ap60")}
    approved = reconcile(root)
    require(
        all(
            r["reviewer"].strip() and r["projection"]
            for r in read(p / "review40/review.csv")
        )
    )
    plan = read(p / RUN / "plan.csv")
    # Select the sensitivity group from the header tag alone. The clarification
    # describes quality and must never be used as a projection classification.
    files = {
        r["filename"] for r in read(p / RUN / "header_qc.csv") if r["view"] == "AP"
    }
    codes = {
        r["review_code"]
        for r in read(p / RUN / "audit_allocation.csv")
        if r["filename"] in files
    }
    require(codes == approved and len(codes) == 60)
    targets = {
        (r["id"], r["pa_barcode"]): r["pa_date"] for r in plan if r["filename"] in files
    }
    require(len(targets) == len(codes) == len(files))
    accept = source_exams(root, targets)
    require(set(accept) <= {"Y", "YD"})
    paired = pd.read_csv(
        p / BASE / "paired.csv", dtype={"id": str, "pa_barcode": str, "project": str}
    )
    counts = stratify(scenarios(paired, plan, set(targets)))
    queue = read(p / RUN / "audit_queue.csv")
    coverage = Counter((r["allocation"], r["review_code"] in codes) for r in queue)
    random_new, other_new = coverage["random", False], coverage["other", False]
    overlap = coverage["random", True]
    require(len(queue) == 50 + len(codes) + random_new + other_new)
    require(
        all(
            (p / b / "review.csv").read_bytes() == payload
            for b, payload in forms.items()
        ),
        "Forms changed during check.",
    )
    archive_forms(p, forms)
    text = [
        "# AP-tagged films and feasibility",
        "",
        "**All 60 films remain in the planned cohort.** For this verified batch only, the AP selection recorded visual approval. Actual projection remains unknown. No hardware, native status, side-specific usability or eligibility decision follows from this clarification. The [review reconciliation](review_progress.md) verified the original form and checkpoint against the separate clarification.",
        "",
        "The DICOM view tag says AP. All 60 series descriptions and all 60 matching XRay00 records describe bilateral PA fixed flexion. The original screening metadata were rechecked by participant, accession, exam date, completion and side against release 0.2.3.",
        "",
        f"Central QC accepted {accept['Y']} exams after review and {accept['YD']} by default. Acceptance alone does not establish beam direction. The metadata discrepancy remains open for independent assessment against original images and acquisition records.",
        "",
        "## Sensitivity to the DICOM tag",
        "",
        "The planned counts include every preselected knee. The sensitivity analysis alone omits knees on films tagged AP. The AP-tagged column is a subset of the plan. No films were removed and eligibility remains provisional. The outcome requires ten valid size grades with at least one grade of 2 or 3, including cysts.",
        "",
        "| Group | Planned BML+ / knees | Planned prevalence | AP-tagged BML+ / knees | Sensitivity BML+ / knees | Sensitivity people | Sensitivity prevalence |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group in ("all", "0", "1", "2", "3", "4", "KL 0-2"):
        rows = counts[
            (counts.group == group) & counts.stratum.isin(["overall", "kl", "subgroup"])
        ].set_index("cohort")
        planned, held, left = [
            rows.loc[k] for k in ("planned", "ap_tagged", "sensitivity_without_ap_tags")
        ]
        require(
            planned.knees == held.knees + left.knees
            and planned.positives == held.positives + left.positives
            and planned.people == held.people + left.people
            and planned.positive_people == held.positive_people + left.positive_people
        )
        label = (
            "Overall" if group == "all" else "KL " + group if group.isdigit() else group
        )
        text.append(
            f"| {label} | {planned.positives:,} / {planned.knees:,} | {planned.prevalence:.1%} | {held.positives:,} / {held.knees:,} | {left.positives:,} / {left.knees:,} | {left.people:,} | {left.prevalence:.1%} |"
        )
    text += [
        "",
        "[Aggregate counts by KL, site and project](projection_counts.csv). A participant may contribute to multiple grades.",
        "",
        "## Next visual audit",
        "",
        f"The [frozen audit](visual_audit.md) covers {len(queue):,} films. The first 50 and the 60 visual approvals are distinct. Of the {random_new + overlap} random films, {random_new} have no recorded review in these sets and {overlap} have quality approval only. Another {other_new} flagged films have no recorded review here. This leaves {random_new + other_new} films outside the three sets. All 60 AP-tagged films still need projection reconciliation and applicable side checks, including the {overlap} in the random sample. Keep the original sample and avoid substitutions.",
        "",
    ]
    atomic(out / "projection_counts.csv", counts.to_csv(index=False).encode(), True)
    atomic(out / "projection_check.md", "\n".join(text).encode(), True)
    print(
        "Source matches",
        len(targets),
        "Random overlap",
        overlap,
        "Outside the three review sets",
        random_new + other_new,
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)
