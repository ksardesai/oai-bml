"""Local screening PA pilot. Never infer image QC, native status or side from pixels."""

import argparse
import csv
import gzip
import io
import os
import stat
import tarfile
import warnings
import zlib
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path, PureWindowsPath
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image, ImageDraw
from pydicom import dcmread
from pydicom.pixels import apply_modality_lut
from pydicom.uid import UID

# A pilot is a few single-frame radiographs. Never extract archives to disk.
MAX_MEMBER = 128 * 1024**2
MAX_ARCHIVE = 256 * 1024**2
MAX_ENTRIES = 256
TAR_SUFFIXES = (".tar", ".tar.gz", ".tgz")
ARCHIVE_ERRORS = (
    BadZipFile,
    OSError,
    EOFError,
    RuntimeError,
    tarfile.TarError,
    zlib.error,
)
FIELDS = [
    "review_code",
    "source",
    "id",
    "sides",
    "pa_barcode",
    "accession",
    "patient_id",
    "series_uid",
    "image_uid",
    "study_uid",
    "expected_date",
    "acquisition_date",
    "study_date",
    "modality",
    "view",
    "series_laterality",
    "image_laterality",
    "body_part",
    "rows",
    "columns",
    "polarity",
    "spacing",
    "transfer_syntax",
    "dicom_bytes",
    "decoded",
    "flags",
]


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def save_csv(path, columns, rows):
    with path.open("x", newline="") as dest:
        w = csv.DictWriter(dest, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    path.chmod(0o600)


def targets(folder):
    ids = [r["id"] for r in csv_rows(folder / "pilot_ids.csv")]
    if not ids or len(set(ids)) != len(ids) or not all(ids):
        raise ValueError("Empty or duplicate pilot IDs")
    by_id, by_barcode = {}, {}
    for r in csv_rows(folder / "knee_linkage.csv"):
        pid, code = r["id"], r["pa_barcode"]
        if pid not in ids:
            continue
        if not code or r["side"] not in ("R", "L") or r["visit"] != "V00":
            raise ValueError("Invalid pilot linkage")
        if by_id.setdefault(pid, code) != code:
            raise ValueError("Multiple expected bilateral exams for a pilot ID")
        row = by_barcode.setdefault(
            code,
            {"id": pid, "pa_barcode": code, "sides": "", "expected_date": r["pa_date"]},
        )
        if (
            row["id"] != pid
            or row["expected_date"] != r["pa_date"]
            or r["side"] in row["sides"]
        ):
            raise ValueError("Conflicting pilot linkage or repeated side")
        row["sides"] += r["side"]
    if set(by_id) != set(ids):
        raise ValueError("Pilot ID missing from knee linkage")
    return by_barcode, by_id


def safe_name(name):
    """Reject absolute paths, traversal, hidden metadata and drive-prefixed names."""
    p = PureWindowsPath(name)
    return (
        bool(p.parts)
        and not p.anchor
        and all(not part.startswith(".") and part != "__MACOSX" for part in p.parts)
    )


def tar_entries(source, compressed):
    """Bound decompression before parsing TAR headers, including any extended headers."""
    stream = source.open("rb") if isinstance(source, Path) else io.BytesIO(source)
    with stream:
        if compressed:
            with gzip.GzipFile(fileobj=stream) as gz:
                content = gz.read(MAX_ARCHIVE + 1)
            if len(content) > MAX_ARCHIVE:
                raise ValueError("Expanded archive exceeds pilot limit")
            stream = io.BytesIO(content)
        with tarfile.open(fileobj=stream, mode="r:") as archive:
            for i, m in enumerate(archive):
                if i >= MAX_ENTRIES:
                    raise ValueError("Too many archive entries")
                if not m.isfile() or m.issparse() or not safe_name(m.name):
                    continue
                if not 0 < m.size <= MAX_MEMBER:
                    yield m.name, None
                    continue
                with archive.extractfile(m) as f:
                    yield m.name, f.read(m.size)


def sources(folder):
    """Yield private relative paths and file bytes. Unreadable entries remain visible."""

    def members(source, name, depth):
        try:
            size = source.stat().st_size if isinstance(source, Path) else len(source)
            suffix = name.lower()
            if suffix.endswith((".zip", *TAR_SUFFIXES)) and (
                depth > 1 or size > MAX_ARCHIVE
            ):
                yield name, None
            elif suffix.endswith(TAR_SUFFIXES):
                for entry, data in tar_entries(source, not suffix.endswith(".tar")):
                    key = name + "!" + entry
                    if data is None:
                        yield key, None
                    else:
                        yield from members(data, key, depth + 1)
            elif suffix.endswith(".zip"):
                with ZipFile(
                    source if isinstance(source, Path) else io.BytesIO(source)
                ) as z:
                    entries = z.infolist()
                    if (
                        len(entries) > MAX_ENTRIES
                        or sum(m.file_size for m in entries) > MAX_ARCHIVE
                    ):
                        yield name, None
                        return
                    for m in entries:
                        if (
                            m.is_dir()
                            or stat.S_ISLNK(m.external_attr >> 16)
                            or not safe_name(m.filename)
                        ):
                            continue
                        key = name + "!" + m.filename
                        if m.file_size > MAX_MEMBER:
                            yield key, None
                            continue
                        try:
                            yield from members(z.read(m), key, depth + 1)
                        except ARCHIVE_ERRORS:
                            yield key, None
            elif size > MAX_MEMBER:
                yield name, None
            else:
                yield name, source.read_bytes() if isinstance(source, Path) else source
        except (*ARCHIVE_ERRORS, ValueError):
            yield name, None

    for p in sorted(folder.rglob("*")):
        if not p.is_symlink() and p.is_file() and safe_name(str(p.relative_to(folder))):
            yield from members(p, str(p.relative_to(folder)), 0)


def display_values(raw, ds):
    """For review only. Zero-length attributes contain no scale to apply."""
    if not ds.get("ModalityLUTSequence"):
        slope, intercept = ds.get("RescaleSlope"), ds.get("RescaleIntercept")
        if slope is None and intercept is None:
            return raw
        if (
            slope is None
            or intercept is None
            or not np.isfinite([float(slope), float(intercept)]).all()
            or float(slope) == 0
        ):
            raise ValueError("Incomplete intensity transform. Inspect the original.")
    return apply_modality_lut(raw, ds)


def thumbnail(ds):
    """Robust display window for inspection only. Preserve aspect ratio and side markers."""
    raw = ds.pixel_array
    if raw.shape != (ds.Rows, ds.Columns) or raw.ndim != 2:
        raise ValueError("Unexpected pixel dimensions")
    pixels = np.asarray(display_values(raw, ds), dtype=np.float32)
    valid = np.isfinite(pixels)
    if "PixelPaddingValue" in ds:
        valid &= raw != ds.PixelPaddingValue
    if not valid.any():
        raise ValueError("Empty image")
    lo, hi = np.percentile(pixels[valid], [0.5, 99.5])
    if hi <= lo:
        raise ValueError("No display contrast")
    pixels = np.clip((pixels - lo) * (255 / (hi - lo)), 0, 255)
    if ds.PhotometricInterpretation == "MONOCHROME1":
        pixels = 255 - pixels
    pixels[~valid] = 0
    img = Image.fromarray(np.rint(pixels).astype("uint8"))
    img.thumbnail((750, 536), Image.Resampling.LANCZOS)
    return img


def inspect(ds, expected, ids):
    def tag(key):
        return str(ds.get(key, "") or "").strip()

    barcode, pid = tag("AccessionNumber"), tag("PatientID")
    item = dict(expected.get(barcode, expected.get(ids.get(pid), {})))
    flags = set()
    if not item:
        flags.add("outside_pilot")
    if not barcode or barcode not in expected:
        flags.add("accession_unmatched")
    if not pid:
        flags.add("id_absent")
    elif item and pid != item["id"]:
        flags.add("id_mismatch")
    uids = {
        "study_uid": tag("StudyInstanceUID"),
        "series_uid": tag("SeriesInstanceUID"),
        "image_uid": tag("SOPInstanceUID"),
    }
    for key, uid in uids.items():
        if not uid or not UID(uid).is_valid:
            flags.add("invalid_" + key)
    media_uid = ds.file_meta.get("MediaStorageSOPInstanceUID")
    if media_uid and media_uid != uids["image_uid"]:
        flags.add("sop_uid_mismatch")
    if len(set(uids.values())) != 3:
        flags.add("uid_collision")
    acquisition = tag("AcquisitionDate") or tag("AcquisitionDateTime")[:8]
    study = tag("StudyDate")
    if not acquisition:
        flags.add("acquisition_date_missing")
    if acquisition and study and acquisition != study:
        flags.add("different_study_date")
    if item:
        try:
            if date.fromisoformat(acquisition or study) != date.fromisoformat(
                item["expected_date"]
            ):
                flags.add("date_mismatch")
        except ValueError:
            flags.add("date_unresolved")
    view, part = tag("ViewPosition").upper(), tag("BodyPartExamined").upper()
    # PS3.3 C.7.3 defines only R/L for series laterality. It cannot encode
    # both knees. Neither DICOM field defines the horizontal pixel order.
    series_side = tag("Laterality").upper()
    image_side = tag("ImageLaterality").upper()
    if view != "PA":
        flags.add("view_conflict" if view else "view_missing")
    if image_side and image_side != "B":
        flags.add("image_laterality_not_bilateral")
    if "KNEE" not in part:
        flags.add("knee_unconfirmed")
    if tag("Modality") not in {"DX", "CR", "RG"}:
        flags.add("modality_unconfirmed")
    if tag("BurnedInAnnotation") == "YES":
        flags.add("burned_in_annotation")
    rows, cols = int(ds.get("Rows", 0)), int(ds.get("Columns", 0))
    if min(rows, cols) <= 0 or rows * cols > 50_000_000:
        flags.add("invalid_dimensions")
    if int(ds.get("NumberOfFrames", 1)) != 1 or int(ds.get("SamplesPerPixel", 1)) != 1:
        flags.add("unsupported_frame")
    polarity = tag("PhotometricInterpretation")
    if polarity not in {"MONOCHROME1", "MONOCHROME2"}:
        flags.add("unsupported_polarity")
    item.update(
        **uids,
        accession=barcode,
        patient_id=pid,
        study_date=study,
        acquisition_date=acquisition,
        modality=tag("Modality"),
        view=view,
        series_laterality=series_side,
        image_laterality=image_side,
        body_part=part,
        rows=rows,
        columns=cols,
        polarity=polarity,
        transfer_syntax=str(ds.file_meta.get("TransferSyntaxUID", "")),
        spacing=tag("PixelSpacing") or tag("ImagerPixelSpacing"),
    )
    return item, flags


def write_sheet(folder, images):
    # Blind to clinical information, outcomes and expected knee. Preserve original orientation.
    review = []
    if images:
        sheet = Image.new("L", (1560, 590 * ((len(images) + 1) // 2)), 20)
        draw = ImageDraw.Draw(sheet)
        for i, (code, img) in enumerate(images):
            x, y = (i % 2) * 780, (i // 2) * 590
            draw.text((x + 15, y + 10), code, fill=255, font_size=22)
            sheet.paste(
                img, (x + (780 - img.width) // 2, y + 43 + (536 - img.height) // 2)
            )
            for side in "RL":
                review.append({"review_code": code, "side": side})
        path = folder / "contact_sheet.png"
        sheet.save(path)
        path.chmod(0o600)
    save_csv(
        folder / "review.csv",
        [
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
        ],
        review,
    )


def run(root, baseline="baseline04", run="pilot01"):
    if not baseline.isidentifier() or not run.isidentifier():
        raise ValueError("Invalid run name")
    expected, ids = targets(root / "private" / baseline)
    private, out = root / "private" / run, root / "outputs" / run
    if private.exists() or out.exists():
        raise ValueError("Choose a new pilot run name")
    private.mkdir(mode=0o700, parents=True)
    out.mkdir(mode=0o700, parents=True)
    records, images = [], []
    by_key = defaultdict(list)
    # Compare in memory only. Never copy description text into the review artifacts.
    series_hits, study_hits = set(), set()
    for source, data in sources(root / "data/raw/pa"):
        item, flags = {}, set()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                if data is None:
                    raise ValueError("Unreadable file")
                ds = dcmread(io.BytesIO(data), force=True)
                if not any(
                    k in ds for k in ("SOPInstanceUID", "Rows", "AccessionNumber")
                ):
                    raise ValueError("Unrecognized file")
                series_match = (
                    "".join(str(ds.get("SeriesDescription", "")).split()).casefold()
                    == "bilateralpafixedflexionknee"
                )
                study_match = "".join(
                    str(ds.get("StudyDescription", "")).split()
                ).casefold() in {
                    "oai^xray^screening^knee",
                    "oai^xray^screeningvisit^knee",
                }
                item, flags = inspect(ds, expected, ids)
                if not flags.intersection({"accession_unmatched", "id_mismatch"}):
                    if series_match:
                        series_hits.add(item["accession"])
                    if study_match:
                        study_hits.add(item["accession"])
            except Exception:  # noqa: BLE001 - inputs can be non-DICOM sidecar files
                # Never print untrusted filenames, free text or DICOM exception payloads.
                flags.add("unreadable_input")
            if item and not flags.intersection(
                {
                    "accession_unmatched",
                    "id_mismatch",
                    "invalid_dimensions",
                    "unsupported_frame",
                    "unsupported_polarity",
                    "burned_in_annotation",
                    "outside_pilot",
                }
            ):
                try:
                    image = thumbnail(ds)
                except Exception:  # noqa: BLE001 - external codecs raise varying exceptions
                    flags.add("decode_failed")
                else:
                    item["review_code"] = f"PA{len(images) + 1:03d}"
                    images.append((item["review_code"], image))
        # A different exam on a selected person may have the same *expected*
        # barcode via the ID fallback. Only the observed accession defines a repeat.
        for key in ["accession", "image_uid", "series_uid", "study_uid"]:
            if item.get(key):
                by_key[key, item[key]].append((item.get("accession"), flags))
        item.update(
            source=source,
            dicom_bytes=len(data) if item else 0,
            flags=flags,
            decoded=int("review_code" in item),
        )
        records.append(item)
    for (key, _), group in by_key.items():
        if len(group) < 2:
            continue
        if key in {"study_uid", "series_uid"} and len({x[0] for x in group}) == 1:
            continue
        flag = {"accession": "ambiguous_repeat", "image_uid": "repeated_sop_uid"}.get(
            key, "shared_" + key
        )
        for _, flags in group:
            flags.add(flag)
    matched = {
        r["accession"]
        for r in records
        if r.get("accession") in expected and "id_mismatch" not in r["flags"]
    }
    unique = {a for a in matched if len(by_key["accession", a]) == 1}
    decoded = {r["accession"] for r in records if r["decoded"]}
    unflagged = {r["accession"] for r in records if r["decoded"] and not r["flags"]}
    for barcode in sorted(expected.keys() - matched):
        records.append(dict(**expected[barcode], flags={"pilot_missing"}, decoded=0))
    totals = {
        "expected_people": len(ids),
        "expected_knees": sum(len(x["sides"]) for x in expected.values()),
        "inputs": sum(bool(r.get("source")) for r in records),
        "matched_accessions": len(matched),
        "unique_accessions": len(unique),
        "decoded_accessions": len(decoded),
        "unique_decoded_accessions": len(unique & decoded),
        "unflagged_accessions": len(unflagged),
        "matched_series_description": len(series_hits),
        "matched_study_description": len(study_hits),
        "missing_accessions": len(ids) - len(matched),
        "review_study_date_matches": sum(
            1
            for r in records
            if r["decoded"]
            and r.get("study_date")
            and r["study_date"] == r["expected_date"].replace("-", "")
        ),
        "review_acquisition_date_matches": sum(
            1
            for r in records
            if r["decoded"]
            and r.get("acquisition_date")
            and r["acquisition_date"] == r["expected_date"].replace("-", "")
        ),
        "series_laterality_blank": sum(
            1 for r in records if r["decoded"] and not r["series_laterality"]
        ),
        "series_laterality_left": sum(
            1 for r in records if r["decoded"] and r["series_laterality"] == "L"
        ),
        "series_laterality_right": sum(
            1 for r in records if r["decoded"] and r["series_laterality"] == "R"
        ),
        "image_laterality_blank": sum(
            1 for r in records if r["decoded"] and not r["image_laterality"]
        ),
        "review_images": len(images),
        "review_dicom_bytes": sum(r["dicom_bytes"] for r in records if r["decoded"]),
        "review_tag_pa": sum(r["decoded"] for r in records if r.get("view") == "PA"),
        "review_tag_bilateral": sum(
            r["decoded"] for r in records if r.get("image_laterality") == "B"
        ),
        "review_monochrome1": sum(
            r["decoded"] for r in records if r.get("polarity") == "MONOCHROME1"
        ),
        "flagged_records": sum(bool(r["flags"]) for r in records),
    }
    totals.update(Counter(f for r in records for f in r["flags"]))
    for r in records:
        r["flags"] = "|".join(sorted(r["flags"]))
    save_csv(private / "manifest.csv", FIELDS, records)
    write_sheet(private, images)
    save_csv(
        out / "checks.csv",
        ["check", "count"],
        [{"check": k, "count": v} for k, v in sorted(totals.items())],
    )
    report = out / "pilot_qc.md"
    report.write_text(
        "# Screening PA pilot\n\n"
        f"Matched {len(matched)} of {len(ids)} expected accessions. "
        f"{len(images)} images available for blinded local review.\n\n"
        f"These exams were selected for {totals['expected_knees']} study knees. "
        "The review form lists both sides of each image to keep reviewers blinded to the selected knees. "
        "Do not use the number of review rows as the cohort denominator.\n\n"
        "R and L refer to the patient. In the conventional frontal display the patient’s right appears on the viewer’s left. "
        "Confirm orientation against the film markers before assigning sides. Do not mirror the pixels to compensate for this display convention.\n\n"
        f"Among decoded films, series Laterality was blank on {totals['series_laterality_blank']}, L on {totals['series_laterality_left']} and R on {totals['series_laterality_right']}. "
        f"Image Laterality was blank on {totals['image_laterality_blank']}. "
        "The [DICOM series field](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.3.html) has no bilateral value. "
        "These header counts do not establish visual orientation or wrong-side errors.\n\n"
        "Unique means exactly one input with that accession. Decoded counts distinct "
        "accessions with a preview. Unflagged requires a decoded image and no flags. "
        "Description counts include each matched accession once per field.\n\n"
        "A matching accession is provisional. Check identifiers, conflicting dates, repeats and "
        "missing or contradictory tags in the private manifest. Resolve all flags before scaling. "
        "The private contact sheet preserves side markers and may include text in the pixels. "
        "Confirm standing bilateral PA fixed flexion, framing, laterality, hardware and native status "
        "on the originals. No image or knee passed QC automatically.\n\n"
        "| Check | Count |\n|---|---:|\n"
        + "".join(f"| {k} | {v} |\n" for k, v in sorted(totals.items()))
    )
    report.chmod(0o600)
    return totals


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--baseline", default="baseline04")
    parser.add_argument("--run", default="pilot01")
    args = parser.parse_args()
    print(run(args.root, args.baseline, args.run))
