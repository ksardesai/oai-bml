"""Prepare the blinded next 40 or the separate AP-tagged screening review."""

import argparse
import json
import logging
import os
import re
import shutil
import tempfile
import warnings
import zlib
from collections import Counter
from pathlib import Path

from pydicom import dcmread

from .cohort_image_qc import KEYS, MAX_BYTES, PLAN, inspect_header, load_plan, table
from .pilot_qc import save_csv
from .pilot_viewer import build as build_viewer

MIB = 1024**2
AP_COHORT_SIZE = 1752
AP_COUNT = 60
AP_FORM = ("review_code", "reviewer", "projection", "notes")
FORM = (
    "review_code",
    "side",
    "reviewer",
    "projection",
    "bilateral",
    "side_markers",
    "hardware",
    "pa_ok",
    "native",
    "notes",
)
MANIFEST = (
    "review_code",
    "source",
    "id",
    "pa_barcode",
    *KEYS,
    "rows",
    "columns",
    "polarity",
    "decoded",
    "flags",
)
# Keep these in the review queue. They require inspection, never substitution.
VISUAL = {
    "tag_pa_missing",
    "tag_pa_conflict",
    "knee_tag_missing",
    "knee_tag_conflict",
    "image_laterality_conflict",
    "spacing_missing",
    "invalid_spacing",
    "acquisition_date_missing",
    "empty_rescale_tags",
}


def planned_files(folder):
    """Freeze positions before considering header quality or file availability."""
    path = folder / "plan.csv"
    rows = load_plan(path)
    order = []
    for row, item in zip(rows, table(path), strict=True):
        if any(item[k] != row[k] for k in PLAN):
            raise ValueError("Acquisition plan changed")
        try:
            row["crc32"] = int(item["crc32"])
            row["bytes"] = int(item["bytes"])
            order.append((row["crc32"], int(item["offset"])))
        except (KeyError, TypeError, ValueError):
            raise ValueError(
                "Expected the archive plan with CRC, size and offset"
            ) from None
        expected = "pa" if row["pilot"] == "1" else "pa_cohort"
        if Path(row["filename"]).parent != Path(expected):
            raise ValueError("Pilot and new source folders must remain separate")
    if order != sorted(order) or len(set(order)) != len(order):
        raise ValueError("Restore the fixed CRC and offset order")
    new = [row for row in rows if row["pilot"] == "0"]
    if len(new) < 40 or len(rows) - len(new) != 10:
        raise ValueError(
            "Expected the ten pilot studies and at least forty new studies"
        )
    return rows


def selection(folder):
    new = [row for row in planned_files(folder) if row["pilot"] == "0"]
    return {f"PA{i:03d}": row for i, row in enumerate(new[:40], 11)}


def ap_selection(folder, raw, headers):
    """Recheck all source views and retain only AP, with the frozen audit codes."""
    rows = planned_files(folder)
    allocation = folder / "audit_allocation.csv"
    if allocation.is_symlink() or not allocation.is_file():
        raise ValueError("Local frozen audit allocation required")
    if len(rows) != AP_COHORT_SIZE or set(headers) != {r["filename"] for r in rows}:
        raise ValueError("Expected complete screening cohort and header scan")
    selected, used = {}, set()
    new = 0
    for row, assigned in zip(rows, table(allocation), strict=True):
        name = row["filename"]
        code = assigned["review_code"]
        if assigned["filename"] != name or code in used:
            raise ValueError("Changed audit allocation or duplicate code")
        used.add(code)
        if row["pilot"] == "0":
            new += 1
        path = raw / name
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            raise ValueError("Missing local screening original")
        try:
            ds = dcmread(
                path,
                stop_before_pixels=True,
                specific_tags=["ViewPosition"],
                force=True,
            )
            view = str(ds.get("ViewPosition", "") or "").strip().upper()
        except Exception:  # noqa: BLE001 - keep DICOM values and paths private
            raise ValueError("Could not verify the source view tag") from None
        if view != headers[name]["view"]:
            raise ValueError("Stale view tag in the header scan")
        if view != "AP":
            continue
        if (
            row["pilot"] != "0"
            or new <= 40
            or assigned["allocation"] not in {"other", "random"}
            or not re.fullmatch(r"QA[0-9]{4}", code)
        ):
            raise ValueError("Check AP overlap and audit assignment")
        selected[code] = row
    if len(selected) != AP_COUNT:
        raise ValueError("AP-tagged count differs from the frozen scan")
    return dict(sorted(selected.items()))


def compare_header(raw, item, qc, uids, verify_crc, *, allowed=VISUAL):
    """Return only fixed reason codes. Never include free text from a header."""
    if not qc or qc.get("state") != "read":
        return {"pending_or_held"}
    if any(item[k] != qc.get(k) for k in PLAN):
        return {"plan_mismatch"}
    if qc.get("decoded") != "1" or qc.get("dynamic_range") != "1":
        return {"decode_or_range"}
    if any(uids[qc.get(k)] != 1 for k in KEYS[2:]):
        return {"duplicate_or_missing_uid"}
    path = raw / item["filename"]
    if (
        path.is_symlink()
        or path.parent.is_symlink()
        or not path.is_file()
        or not 0 < item["bytes"] <= MAX_BYTES
        or path.stat().st_size != item["bytes"]
        or qc.get("bytes") != str(item["bytes"])
    ):
        return {"source_or_size"}
    if verify_crc:
        crc = 0
        with path.open("rb") as f:
            while block := f.read(MIB):
                crc = zlib.crc32(block, crc)
        if crc != item["crc32"]:
            return {"source_crc"}
    observed = {k: item[k] for k in PLAN}
    observed["flags"] = set()
    inspect_header(dcmread(path, stop_before_pixels=True, force=True), observed)
    # Recheck linkage, dates, study and series, dimensions, polarity and UIDs
    # against the source. Unknown QC flags and all structural flags block.
    flags = set(filter(None, qc["flags"].split("|"))) | observed["flags"]
    if any(qc.get(k) != str(value) for k, value in observed.items() if k != "flags"):
        return {"stale_header"}
    # A missing acquisition timestamp is retained for review when the original
    # screening study date, time point and identity match. Never fill the missing date.
    if "acquisition_date_missing" in flags and not all(
        observed[k] for k in ("study_date_match", "timepoint_p01", "exact_match")
    ):
        return {"date_or_visit_unresolved"}
    if flags - allowed:
        return {"structural_or_linkage_flag"}
    return flags


def publish(private, chosen, warnings_by_code, limit, *, ap_tagged=False):
    dest = private / ("ap60" if ap_tagged else "review40")
    with tempfile.TemporaryDirectory(prefix=dest.name + "_", dir=private) as tmp:
        stage = Path(tmp)
        manifest = []
        review = []
        for code, qc in chosen.items():
            record = {
                k: qc[k]
                for k in MANIFEST
                if k not in {"review_code", "source", "flags"}
            }
            manifest.append(
                dict(
                    record,
                    review_code=code,
                    source=Path(qc["filename"]).name,
                    flags="|".join(warnings_by_code.get(code, [])),
                )
            )
            if ap_tagged:
                review.append({"review_code": code})
            else:
                review.extend({"review_code": code, "side": s} for s in "RL")
        save_csv(stage / "manifest.csv", MANIFEST, manifest)
        save_csv(stage / "review.csv", AP_FORM if ap_tagged else FORM, review)
        count = build_viewer(
            private.parent, stage.name, source_subdir="pa_cohort", ap_tagged=ap_tagged
        )
        if count != (AP_COUNT if ap_tagged else 40):
            raise ValueError("Incomplete review set")
        size = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file())
        if size > limit:
            raise ValueError("Viewer exceeds the configured size limit")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Preserve the existing review")
        stage.rename(dest)
    return size


def run(root, *, build=False, max_mib=1024, ap_tagged=False):
    if max_mib <= 0:
        raise ValueError("Positive size limit required")
    private, raw = root / "private", root / "data/raw"
    folder = private / "cohort01"
    dest = private / ("ap60" if ap_tagged else "review40")
    if any(
        p.is_symlink()
        for p in (
            private,
            folder,
            folder / "plan.csv",
            folder / "header_qc.csv",
            root / "data",
            raw,
        )
    ):
        raise ValueError("Local study folders required")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Preserve the existing review")
    headers = {}
    uids = Counter()
    for row in table(folder / "header_qc.csv"):
        if row["filename"] in headers:
            raise ValueError("Duplicate header QC row")
        headers[row["filename"]] = row
        uids.update(row.get(k) for k in KEYS[2:] if row.get(k))
    blocked, flagged, chosen = {}, {}, {}
    # Conservative estimate including 16-bit pixels, row filters, compression
    # overhead, page and CSVs. Verify actual total before publication too.
    estimate = MIB
    old = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plan = (
                ap_selection(folder, raw, headers) if ap_tagged else selection(folder)
            )
            # A conflicting file-meta UID stays flagged for technical review.
            # Only the projection review may display it, after dataset UID,
            # study date, visit, full linkage, series and CRC checks.
            allowed = VISUAL | {"sop_uid_mismatch"} if ap_tagged else VISUAL
            for code, item in plan.items():
                qc = headers.get(item["filename"])
                try:
                    flags = compare_header(raw, item, qc, uids, build, allowed=allowed)
                except Exception:  # noqa: BLE001 - suppress private DICOM paths and tags
                    flags = {"invalid_header_or_source"}
                if flags - allowed:
                    blocked[code] = sorted(flags)
                    continue
                if flags:
                    flagged[code] = sorted(flags)
                chosen[code] = qc
                estimate += (
                    int(qc["rows"]) * (2 * int(qc["columns"]) + 1) * 102 // 100 + 65536
                )
    finally:
        logging.disable(old)
    limit = max_mib * MIB
    free = shutil.disk_usage(private).free
    ready = not blocked and estimate <= min(limit, free)
    result = {
        "selected": len(plan),
        "blocked": blocked,
        "review_flags": flagged,
        "estimated_bytes": None if blocked else estimate,
        "max_bytes": limit,
        "free_bytes": free,
        "ready": ready,
        "built_bytes": 0,
    }
    if build and ready:
        result["built_bytes"] = publish(
            private, chosen, flagged, limit, ap_tagged=ap_tagged
        )
    return result


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument(
        "--build", action="store_true", help="Create a new private review folder"
    )
    cli.add_argument(
        "--ap-tagged", action="store_true", help="Select the separate AP review set"
    )
    cli.add_argument("--max-mib", type=int, default=1024)
    args = cli.parse_args()
    report = run(
        args.root, build=args.build, max_mib=args.max_mib, ap_tagged=args.ap_tagged
    )
    if args.ap_tagged:
        for field in ("review_flags", "blocked"):
            report[field] = Counter(
                f for reasons in report[field].values() for f in reasons
            )
    print(json.dumps(report, sort_keys=True))
    if not report["ready"]:
        raise SystemExit(1)
