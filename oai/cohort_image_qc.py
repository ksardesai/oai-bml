"""Offline, repeatable QC of only the planned screening PA files. No visual decisions."""

import argparse
import csv
import logging
import os
import re
import tempfile
import warnings
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
from pydicom import dcmread
from pydicom.pixels import pixel_array
from pydicom.uid import UID

PLAN = ("filename", "id", "pa_barcode", "pa_date", "pilot")
KEYS = ("patient_id", "accession", "study_uid", "series_uid", "image_uid")
METRICS = (
    "patient_match",
    "accession_match",
    "exact_match",
    "study_date_match",
    "acquisition_date_match",
    "timepoint_p01",
    "study_match",
    "series_match",
    "radiographic",
    "knee_tag",
    "tag_pa",
    "image_bilateral",
    "pixel_spacing_available",
    "imager_spacing_available",
    "monochrome1",
    "monochrome2",
    "decoded",
    "dynamic_range",
)
DETAILS = (
    "state",
    "bytes",
    "knees",
    "study_date",
    "acquisition_date",
    "modality",
    "view",
    "series_laterality",
    "image_laterality",
    "polarity",
    "rows",
    "columns",
    "bits_stored",
    "pixel_spacing_mm",
    "imager_spacing_mm",
    "transfer_syntax",
    "stored_min",
    "stored_max",
)
MAX_BYTES = 128 * 1024**2
MAX_PIXELS = 50_000_000


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def load_plan(plan):
    rows, seen = [], defaultdict(set)
    for r in table(plan):
        row = {k: (r.get(k) or "").strip() for k in PLAN}
        name = row["filename"]
        if not re.fullmatch(
            r"(?:pa|pa_cohort)/[A-Za-z0-9_-]+[.]dcm", name, re.IGNORECASE
        ):
            raise ValueError("Unsafe or unsupported planned path")
        if not (
            re.fullmatch(r"[0-9]{7}", row["id"])
            and re.fullmatch(r"[0-9]{12}", row["pa_barcode"])
            and row["pilot"] in {"0", "1"}
        ):
            raise ValueError("Invalid linkage or pilot field in plan")
        if row["pa_date"]:
            try:
                normalized_date = date.fromisoformat(row["pa_date"]).isoformat()
            except ValueError:
                raise ValueError("Invalid plan date") from None
            if normalized_date != row["pa_date"]:
                raise ValueError("Expected ISO date")
        for key in ("filename", "pa_barcode", "id"):
            value = row[key].casefold()
            if value in seen[key]:
                raise ValueError("Duplicate planned file, barcode or participant")
            seen[key].add(value)
        rows.append({**row, "flags": set()})
    if not rows:
        raise ValueError("Empty acquisition plan")
    return rows


def link_baseline(rows, path):
    linked = defaultdict(list)
    if path.is_file():
        for r in table(path):
            linked[r["id"]].append(
                (r["pa_barcode"], r["pa_date"], r["side"], r["visit"])
            )
    for r in rows:
        refs = linked[r["id"]]
        if not refs:
            r["flags"].add("baseline_link_missing")
        elif len({v[2] for v in refs}) != len(refs) or any(
            b != r["pa_barcode"]
            or d != r["pa_date"]
            or s not in ("R", "L")
            or v != "V00"
            for b, d, s, v in refs
        ):
            r["flags"].add("baseline_conflict")
        else:
            r["knees"] = len(refs)


def spacing(ds, field, flags):
    if field not in ds:
        return ""
    try:
        pair = np.array(ds.get(field), dtype=float)
        if pair.shape == (2,) and np.isfinite(pair).all() and (pair > 0).all():
            return "x".join(str(float(v)) for v in pair)
    except (ValueError, TypeError):
        pass
    flags.add("invalid_spacing")
    return ""


def inspect_header(ds, r):
    def tag(k):
        return str(ds.get(k, "") or "").strip()

    def normalized(k):
        return "".join(tag(k).split()).casefold()

    flags = r["flags"]
    for key, field in zip(
        KEYS,
        (
            "PatientID",
            "AccessionNumber",
            "StudyInstanceUID",
            "SeriesInstanceUID",
            "SOPInstanceUID",
        ),
        strict=True,
    ):
        r[key] = tag(field)
        if key.endswith("_uid") and (not r[key] or not UID(r[key]).is_valid):
            flags.add("invalid_" + key)
    if len({r[k] for k in KEYS[2:] if r[k]}) < 3:
        flags.add("uid_missing_or_reused")
    media_uid = ds.file_meta.get("MediaStorageSOPInstanceUID")
    if media_uid and media_uid != r["image_uid"]:
        flags.add("sop_uid_mismatch")
    r["transfer_syntax"] = str(ds.file_meta.get("TransferSyntaxUID", ""))
    r["patient_match"] = int(r["patient_id"] == r["id"])
    r["accession_match"] = int(r["accession"] == r["pa_barcode"])
    r["exact_match"] = r["patient_match"] * r["accession_match"]
    for field, key in [
        ("patient_id", "patient_match"),
        ("accession", "accession_match"),
    ]:
        if not r[key]:
            flags.add(field + ("_mismatch" if r[field] else "_missing"))
    r["study_date"] = tag("StudyDate")
    r["acquisition_date"] = tag("AcquisitionDate") or tag("AcquisitionDateTime")[:8]
    expected = r["pa_date"].replace("-", "")
    if not expected:
        flags.add("expected_date_missing")
    for k in ("study_date", "acquisition_date"):
        r[k + "_match"] = int(bool(expected) and expected == r[k])
        if not r[k]:
            flags.add(k + "_missing")
        elif expected and expected != r[k]:
            flags.add(k + "_mismatch")
    r["timepoint_p01"] = int(tag("ClinicalTrialTimePointID").upper() == "P01")
    r["study_match"] = int(
        normalized("StudyDescription")
        in {"oai^xray^screening^knee", "oai^xray^screeningvisit^knee"}
    )
    r["series_match"] = int(
        normalized("SeriesDescription") == "bilateralpafixedflexionknee"
    )
    r["modality"] = tag("Modality").upper()
    r["radiographic"] = int(r["modality"] in {"CR", "DX", "RG"})
    r["knee_tag"] = int("KNEE" in tag("BodyPartExamined").upper())
    r["view"] = tag("ViewPosition").upper()
    r["tag_pa"] = int(r["view"] == "PA")
    for field, measure in [
        ("ClinicalTrialTimePointID", "timepoint_p01"),
        ("StudyDescription", "study_match"),
        ("SeriesDescription", "series_match"),
        ("Modality", "radiographic"),
        ("BodyPartExamined", "knee_tag"),
        ("ViewPosition", "tag_pa"),
    ]:
        if not r[measure]:
            flags.add(measure + ("_conflict" if tag(field) else "_missing"))
    # Series laterality cannot identify horizontal order on a bilateral film.
    r["series_laterality"] = tag("Laterality").upper()
    r["image_laterality"] = tag("ImageLaterality").upper()
    r["image_bilateral"] = int(r["image_laterality"] == "B")
    if r["image_laterality"] and not r["image_bilateral"]:
        flags.add("image_laterality_conflict")
    if tag("BurnedInAnnotation").upper() == "YES":
        flags.add("burned_in_annotation")
    for typ, field in [("pixel", "PixelSpacing"), ("imager", "ImagerPixelSpacing")]:
        value = spacing(ds, field, flags)
        r[typ + "_spacing_mm"] = value
        r[typ + "_spacing_available"] = int(bool(value))
    if not (r["pixel_spacing_available"] or r["imager_spacing_available"]):
        flags.add("spacing_missing")
    r["polarity"] = tag("PhotometricInterpretation")
    for value in ("MONOCHROME1", "MONOCHROME2"):
        r[value.lower()] = int(r["polarity"] == value)
    if not (r["monochrome1"] or r["monochrome2"]):
        flags.add("unsupported_polarity")
    r["rows"], r["columns"] = int(ds.get("Rows", 0)), int(ds.get("Columns", 0))
    if not ds.get("ModalityLUTSequence") and (
        "RescaleSlope" in ds or "RescaleIntercept" in ds
    ):
        slope, intercept = ds.get("RescaleSlope"), ds.get("RescaleIntercept")
        if slope is None and intercept is None:
            flags.add("empty_rescale_tags")
        elif (
            slope is None
            or intercept is None
            or not np.isfinite([float(slope), float(intercept)]).all()
            or float(slope) == 0
        ):
            flags.add("invalid_rescale")
    r["bits_stored"] = int(ds.get("BitsStored", 0))
    if (
        min(r["rows"], r["columns"]) < 1
        or r["rows"] * r["columns"] > MAX_PIXELS
        or int(ds.get("SamplesPerPixel", 0)) != 1
        or int(ds.get("NumberOfFrames", 1)) != 1
        or not 0 < r["bits_stored"] <= int(ds.get("BitsAllocated", 0)) <= 16
    ):
        flags.add("unsupported_geometry")


def decode_one(path, ds, r):
    if not r["exact_match"] or r["flags"].intersection(
        {"unsupported_geometry", "unsupported_polarity"}
    ):
        r["flags"].add("decode_held")
        return
    try:
        pixels = pixel_array(path, index=0, raw=True)
        if pixels.shape != (r["rows"], r["columns"]):
            raise ValueError("Unexpected shape")
        r["decoded"] = 1
        lo, hi = None, None
        # Keep one image plus a short strip in memory. Exclude DICOM padding.
        pad = ds.get("PixelPaddingValue")
        end = ds.get("PixelPaddingRangeLimit", pad)
        for i in range(0, len(pixels), 128):
            strip = pixels[i : i + 128]
            if pad is not None:
                strip = strip[(strip < min(pad, end)) | (strip > max(pad, end))]
            if strip.size:
                a, b = int(strip.min()), int(strip.max())
                lo = a if lo is None else min(lo, a)
                hi = b if hi is None else max(hi, b)
        r["stored_min"], r["stored_max"] = lo, hi
        r["dynamic_range"] = int(lo is not None and hi > lo)
        if not r["dynamic_range"]:
            r["flags"].add("empty_or_constant_pixels")
    except Exception:  # noqa: BLE001 - suppress codec errors with private headers or paths
        r["flags"].add("decode_failed")


def check_file(raw, r, decode):
    p = raw / r["filename"]
    r["state"] = "pending"
    if p.is_symlink() or p.parent.is_symlink() or raw.is_symlink():
        r["state"] = "held"
        r["flags"].add("unsafe_path")
        return
    if not p.is_file():
        return
    try:
        start = p.stat()
        r["bytes"] = start.st_size
        if not 0 < start.st_size <= MAX_BYTES:
            r["state"] = "held"
            r["flags"].add("invalid_size")
            return
        ds = dcmread(p, stop_before_pixels=True, force=True)
        if not any(k in ds for k in ("SOPInstanceUID", "AccessionNumber", "Rows")):
            raise ValueError("Unrecognized header")
        inspect_header(ds, r)
        if decode:
            decode_one(p, ds, r)
        end = p.stat()
        if (end.st_size, end.st_mtime_ns, end.st_ino) != (
            start.st_size,
            start.st_mtime_ns,
            start.st_ino,
        ):
            r["flags"].add("changed_during_read")
            return
        r["state"] = "read"
    except Exception:  # noqa: BLE001 - never disclose rejected DICOM fields in logs
        r["flags"].add("unreadable_header")
        r["state"] = "held"


def summarize(rows, decode):
    read = [r for r in rows if r["state"] == "read"]
    counts = {
        "planned": len(rows),
        "planned_pilot": sum(r["pilot"] == "1" for r in rows),
        "header_read": len(read),
        "pending": sum(r["state"] == "pending" for r in rows),
        "held": sum(r["state"] == "held" for r in rows),
        "decode_requested": int(decode),
        "total_bytes_readable_files": sum(r["bytes"] for r in read),
    }
    for key in KEYS:
        values = Counter(r[key] for r in read if r[key])
        counts["unique_" + key] = len(values)
        counts["duplicate_" + key + "_groups"] = sum(n > 1 for n in values.values())
        for r in read:
            if values[r[key]] > 1:
                r["flags"].add("duplicate_" + key)
    for key in METRICS:
        counts[key] = sum(r.get(key, 0) for r in read)
    counts["study_and_series_match"] = sum(
        r["study_match"] and r["series_match"] for r in read
    )
    for modality in ("CR", "DX", "RG"):
        counts["modality_" + modality] = sum(r["modality"] == modality for r in read)
    counts["tag_ap"] = sum(r["view"] == "AP" for r in read)
    counts["planned_linked_knees"] = sum(r.get("knees", 0) for r in rows)
    counts["exact_match_linked_knees"] = sum(
        r.get("knees", 0) for r in read if r["exact_match"]
    )
    counts["image_laterality_blank"] = sum(not r["image_laterality"] for r in read)
    counts["series_laterality_blank"] = sum(not r["series_laterality"] for r in read)
    counts["any_spacing"] = sum(
        bool(r["pixel_spacing_mm"] or r["imager_spacing_mm"]) for r in read
    )
    counts["flagged_rows"] = sum(bool(r["flags"]) for r in rows)
    counts["unflagged_headers"] = sum(not r["flags"] for r in read)
    counts.update(Counter("flag_" + flag for r in rows for flag in r["flags"]))
    return counts


def publish(path, write):
    """Atomically update this QC artifact without touching any reviewer decisions."""
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as stream:
        tmp = Path(stream.name)
        try:
            write(stream)
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def write_csv(stream, cols, rows):
    writer = csv.DictWriter(stream, fieldnames=cols)
    writer.writeheader()
    writer.writerows(rows)


def run(root, baseline="baseline04", decode=False):
    if not baseline.isidentifier():
        raise ValueError("Invalid baseline name")
    private = root / "private/cohort01"
    out = root / "outputs/cohort01"
    if private.is_symlink() or out.is_symlink():
        raise ValueError("Local QC directories required")
    rows = load_plan(private / "plan.csv")
    link_baseline(rows, root / "private" / baseline / "knee_linkage.csv")
    old = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for r in rows:
                check_file(root / "data/raw", r, decode)
    finally:
        logging.disable(old)
    counts = summarize(rows, decode)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    for r in rows:
        r["flags"] = "|".join(sorted(r["flags"]))
    publish(
        private / "header_qc.csv",
        lambda f: write_csv(f, [*PLAN, *DETAILS, *KEYS, *METRICS, "flags"], rows),
    )
    publish(
        out / "header_qc.csv",
        lambda f: write_csv(
            f,
            ["check", "count"],
            [{"check": k, "count": v} for k, v in sorted(counts.items())],
        ),
    )
    status = (
        "Pending" if counts["pending"] or counts["held"] else "All planned headers read"
    )
    marker = (
        "Pixel decoding requested."
        if decode
        else "Header scan only. Pixel decoding is pending."
    )
    report = (
        "# Screening radiograph checks\n\n"
        f"**{status}** · {datetime.now(UTC).isoformat(timespec='seconds')}\n\n"
        f"{counts['header_read']} of {len(rows)} planned headers read, "
        f"{counts['pending']} pending and {counts['held']} held. "
        f"{counts['exact_match']} match both participant ID and accession. {marker}\n\n"
        "Counts are per planned film unless marked as knees, groups, bytes or distinct values. "
        "Knee counts reflect baseline linkage only. "
        "Study and series labels are checked separately from PA view tags. "
        "Series laterality does not indicate the order of knees in the pixels. "
        "Detector spacing and patient pixel spacing are reported separately. "
        "Dynamic range requires more than one stored intensity after excluding padding. "
        "Header and pixel checks do not establish projection, orientation, native status, "
        "hardware or clinical eligibility. Resolve flags on the original images before use.\n\n"
        "| Check | Count |\n|---|---:|\n"
        + "".join(f"| {k} | {v} |\n" for k, v in sorted(counts.items()))
    )
    publish(out / "header_qc.md", lambda f: f.write(report))
    return counts


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--baseline", default="baseline04")
    cli.add_argument("--decode", action="store_true")
    args = cli.parse_args()
    print(run(args.root, args.baseline, args.decode))
